#include "lifter/expand_function_end_model.h"

#include <cstddef>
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
#include "gcc_harness/shared_corpus_trace_loader.h"
#include "gtest/gtest.h"

namespace rom_nom_nom::lifter::expand_function_end_model {
namespace {

using ::rom_nom_nom::gcc_harness::FunctionCompilationTrace;
using ::rom_nom_nom::gcc_harness::FunctionHooks;
using ::rom_nom_nom::gcc_harness::GccContext;
using ::rom_nom_nom::gcc_harness::SubfunctionBoundarySnapshot;
using ::rom_nom_nom::gcc_harness::SubfunctionId;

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
                           std::string name = "harness_func", bool is_variadic = false) {
  return FunctionDeclaration(std::move(ret_type), std::move(name), std::move(params),
                             std::make_unique<CompoundStatement>(), /*is_static=*/false,
                             FunctionOptimizationMode::kAuto, is_variadic);
}

RtlControlFlowGraph MakeEmptyBodyCfg(int max_regno = kMipsFirstUserPseudoRegister) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kRtl;
  cfg.sideband.max_regno = max_regno;
  return cfg;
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

class ExpandFunctionEndModelDifferentialTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    ctx = new GccContext();
    hooks = new FunctionHooks(ctx);
  }

  static void TearDownTestSuite() {
    delete hooks;
    hooks = nullptr;
    delete ctx;
    ctx = nullptr;
  }

  static void ExpectExactLiveGccParity(const RtlControlFlowGraph& body_cfg,
                                       const FunctionDeclaration& func_decl,
                                       const CompilationProfile& profile, std::string_view label) {
    hooks->ApplyCompilationProfile(profile);
    const RtlControlFlowGraph gcc_post = hooks->RunExpandFunctionEnd(*ctx, body_cfg, func_decl);
    const ExpandFunctionEndPassResult model_res =
        RunExpandFunctionEndPass(body_cfg, func_decl, profile);
    ASSERT_TRUE(model_res.ok) << label << ": model error: " << model_res.error_detail;

    const RtlCfgPassComparison cmp = model_res.post_cfg.CompareAgainst(gcc_post);
    EXPECT_TRUE(cmp.MatchesExactly())
        << label << ":\n  diff: " << cmp.mismatch_detail << "\n  model:\n"
        << model_res.post_cfg.FormatSummary() << "\n  gcc:\n"
        << gcc_post.FormatSummary();

    ASSERT_EQ(model_res.post_cfg.rpo_blocks.size(), gcc_post.rpo_blocks.size()) << label;
    for (size_t b = 0; b < gcc_post.rpo_blocks.size(); ++b) {
      EXPECT_EQ(model_res.post_cfg.rpo_blocks[b].has_label, gcc_post.rpo_blocks[b].has_label)
          << label << " block " << b;
      EXPECT_EQ(model_res.post_cfg.rpo_blocks[b].has_trailing_barrier,
                gcc_post.rpo_blocks[b].has_trailing_barrier)
          << label << " block " << b;
      EXPECT_EQ(model_res.post_cfg.rpo_blocks[b].addr_vec_targets,
                gcc_post.rpo_blocks[b].addr_vec_targets)
          << label << " block " << b;
    }
    EXPECT_EQ(model_res.post_cfg.sideband.max_regno, gcc_post.sideband.max_regno) << label;
    EXPECT_EQ(model_res.post_cfg.sideband.is_variadic, gcc_post.sideband.is_variadic) << label;
    EXPECT_EQ(model_res.post_cfg.sideband.returns_aggregate_in_memory,
              gcc_post.sideband.returns_aggregate_in_memory)
        << label;

    const ExpandFunctionEndReplayResult replay =
        VerifyExpandFunctionEndReplay(body_cfg, func_decl, gcc_post, profile);
    EXPECT_TRUE(replay.exact_match) << label << ": " << replay.first_diff_detail;
    EXPECT_TRUE(replay.mismatched_blocks.empty()) << label;
    EXPECT_TRUE(replay.pointer_regnos_match) << label;
  }

  static GccContext* ctx;
  static FunctionHooks* hooks;
};

GccContext* ExpandFunctionEndModelDifferentialTest::ctx = nullptr;
FunctionHooks* ExpandFunctionEndModelDifferentialTest::hooks = nullptr;

// =============================================================================
// Unit Tests: Config Parsing, AggregateValueP, AssignParms Slots, Replay Errors
// =============================================================================

TEST(ExpandFunctionEndModelUnitTest, FromProfileParsesAllStructReturnAndPackFlagsLeftToRight) {
  const ExpandFunctionEndTargetConfig def = ExpandFunctionEndTargetConfig::FromProfile(
      {.optimize_level = 2, .c_flags = {"-O2", "-mips1"}});
  EXPECT_FALSE(def.obey_regdecls);
  EXPECT_TRUE(def.flag_pcc_struct_return);
  EXPECT_FALSE(def.flag_pack_struct);
  EXPECT_FALSE(def.flag_float_store);
  EXPECT_EQ(def.Pmode(), RtlMachineMode::kSi);
  EXPECT_EQ(def.WordMode(), RtlMachineMode::kSi);

  const ExpandFunctionEndTargetConfig reg_ret = ExpandFunctionEndTargetConfig::FromProfile(
      {.optimize_level = 0,
       .c_flags = {"-O0", "-mips3", "-mlong64", "-fpcc-struct-return", "-freg-struct-return",
                   "-fpack-struct", "-ffloat-store"}});
  EXPECT_TRUE(reg_ret.obey_regdecls);
  EXPECT_FALSE(reg_ret.flag_pcc_struct_return);
  EXPECT_TRUE(reg_ret.flag_pack_struct);
  EXPECT_TRUE(reg_ret.flag_float_store);
  EXPECT_EQ(reg_ret.Pmode(), RtlMachineMode::kDi);
  EXPECT_EQ(reg_ret.WordMode(), RtlMachineMode::kDi);

  const ExpandFunctionEndTargetConfig reenabled = ExpandFunctionEndTargetConfig::FromProfile(
      {.optimize_level = 2,
       .c_flags = {"-O2", "-mips1", "-fno-pcc-struct-return", "-fno-reg-struct-return",
                   "-fpack-struct", "-fno-pack-struct"}});
  EXPECT_TRUE(reenabled.flag_pcc_struct_return);
  EXPECT_FALSE(reenabled.flag_pack_struct);

  const ExpandFunctionEndTargetConfig disabled_again = ExpandFunctionEndTargetConfig::FromProfile(
      {.optimize_level = 2,
       .c_flags = {"-O2", "-mips1", "-fno-reg-struct-return", "-fno-pcc-struct-return"}});
  EXPECT_FALSE(disabled_again.flag_pcc_struct_return);
}

TEST(ExpandFunctionEndModelUnitTest, ComputeAssignParmsObeyRegdeclsSlotsAllCases) {
  const ExpandFunctionEndTargetConfig o2 = ExpandFunctionEndTargetConfig::FromProfile(
      {.optimize_level = 2, .c_flags = {"-O2", "-mips1"}});
  const ExpandFunctionEndTargetConfig o0_m1 = ExpandFunctionEndTargetConfig::FromProfile(
      {.optimize_level = 0, .c_flags = {"-O0", "-mips1"}});
  const ExpandFunctionEndTargetConfig o0_m3 = ExpandFunctionEndTargetConfig::FromProfile(
      {.optimize_level = 0, .c_flags = {"-O0", "-mips3"}});
  const ExpandFunctionEndTargetConfig o0_l64 = ExpandFunctionEndTargetConfig::FromProfile(
      {.optimize_level = 0, .c_flags = {"-O0", "-mips3", "-mlong64"}});

  // At `-O2`, `ComputeAssignParmsObeyRegdeclsSlots` returns empty.
  const CType agg20 = MakeRecord("A20", {
                                            {.name = "f0", .type = CType::S32()},
                                            {.name = "f1", .type = CType::S32()},
                                            {.name = "f2", .type = CType::S32()},
                                            {.name = "f3", .type = CType::S32()},
                                            {.name = "f4", .type = CType::S32()},
                                        });
  EXPECT_TRUE(ComputeAssignParmsObeyRegdeclsSlots(
                  MakeFn(agg20, {{CType::S8(), "a"}, {CType::S16(), "b"}}), o2)
                  .empty());

  // Lone `void`, array param, and function param allocate 0 slots.
  CType arr4 = CType::S8();
  arr4.array_dimensions = {4};
  CType fn_t = CType::Function(CType::S32(), {CType::S32()});
  EXPECT_TRUE(
      ComputeAssignParmsObeyRegdeclsSlots(MakeFn(CType::Void(), {{CType::Void(), ""}}), o0_m1)
          .empty());
  EXPECT_TRUE(
      ComputeAssignParmsObeyRegdeclsSlots(MakeFn(CType::Void(), {{arr4, "a"}, {fn_t, "f"}}), o0_m1)
          .empty());

  // Struct return + subword int + 2-byte BLKmode arg-reg struct on `-mips1` and `-mlong64`.
  const CType s2_blk =
      MakeRecord("S2B", {{.name = "a", .type = CType::S8()}, {.name = "b", .type = CType::S8()}});
  const FunctionDeclaration mixed_fn =
      MakeFn(agg20, {{CType::S8(), "c"}, {s2_blk, "s"}, {CType::U16(), "h"}});

  const std::vector<AssignParmsPseudoSlot> m1_slots =
      ComputeAssignParmsObeyRegdeclsSlots(mixed_fn, o0_m1);
  ASSERT_EQ(m1_slots.size(), 4u);
  EXPECT_EQ(m1_slots[0], (AssignParmsPseudoSlot{72, RtlMachineMode::kSi, true}));
  EXPECT_EQ(m1_slots[1], (AssignParmsPseudoSlot{73, RtlMachineMode::kSi, false}));
  EXPECT_EQ(m1_slots[2], (AssignParmsPseudoSlot{74, RtlMachineMode::kSi, false}));
  EXPECT_EQ(m1_slots[3], (AssignParmsPseudoSlot{75, RtlMachineMode::kSi, false}));

  const std::vector<AssignParmsPseudoSlot> l64_slots =
      ComputeAssignParmsObeyRegdeclsSlots(mixed_fn, o0_l64);
  ASSERT_EQ(l64_slots.size(), 4u);
  EXPECT_EQ(l64_slots[0], (AssignParmsPseudoSlot{72, RtlMachineMode::kDi, true}));
  EXPECT_EQ(l64_slots[1], (AssignParmsPseudoSlot{73, RtlMachineMode::kSi, false}));
  EXPECT_EQ(l64_slots[2], (AssignParmsPseudoSlot{74, RtlMachineMode::kDi, false}));
  EXPECT_EQ(l64_slots[3], (AssignParmsPseudoSlot{75, RtlMachineMode::kSi, false}));

  // 4-byte BLKmode struct (`{s8 a, b, c, d}`) shifts on `-mips3` (4 < 8) but NOT `-mips1` (4 == 4).
  const CType s4_blk = MakeRecord("S4B", {
                                             {.name = "a", .type = CType::S8()},
                                             {.name = "b", .type = CType::S8()},
                                             {.name = "c", .type = CType::S8()},
                                             {.name = "d", .type = CType::S8()},
                                         });
  const FunctionDeclaration s4_fn = MakeFn(CType::Void(), {{s4_blk, "s"}});
  EXPECT_TRUE(ComputeAssignParmsObeyRegdeclsSlots(s4_fn, o0_m1).empty());
  const std::vector<AssignParmsPseudoSlot> m3_s4_slots =
      ComputeAssignParmsObeyRegdeclsSlots(s4_fn, o0_m3);
  ASSERT_EQ(m3_s4_slots.size(), 1u);
  EXPECT_EQ(m3_s4_slots[0], (AssignParmsPseudoSlot{72, RtlMachineMode::kDi, false}));
}

TEST(ExpandFunctionEndModelUnitTest, VerifyReplayRejectsMalformedAndBlamesStructuralDiffs) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const FunctionDeclaration void_fn = MakeFn(CType::Void());

  // 1. Negative: malformed RTL instruction returns `ok = false` / `exact_match = false`.
  const RtlControlFlowGraph malformed = MakeSingleBlockBodyCfg({"(set (reg:SI 72) (unclosed"});
  const ExpandFunctionEndPassResult bad_pass = RunExpandFunctionEndPass(malformed, void_fn, o2);
  EXPECT_FALSE(bad_pass.ok);
  const ExpandFunctionEndReplayResult bad_replay =
      VerifyExpandFunctionEndReplay(malformed, void_fn, malformed, o2);
  EXPECT_FALSE(bad_replay.exact_match);

  // 2. Positive baseline + negative mutations on `has_label`, `has_trailing_barrier`,
  //    `addr_vec_targets`, `call_fusage`, and `pointer_regnos`.
  RtlControlFlowGraph body;
  body.pass = RtlPassKind::kRtl;
  body.sideband.max_regno = 74;
  body.sideband.pointer_regnos = {72};
  body.rpo_blocks.resize(3);
  body.rpo_blocks[0].id = 0;
  body.rpo_blocks[0].AddPatternOnly("(parallel[ (set (pc) (reg:SI 73)) (use (label_ref L10)) ] )");
  body.rpo_blocks[0].successors = {1, 2};
  body.rpo_blocks[0].addr_vec_targets = {1, 2};
  body.rpo_blocks[1].id = 1;
  body.rpo_blocks[1].has_label = true;
  {
    RtlInsn call_insn;
    call_insn.canonical_pattern = "(call (mem:QI (symbol_ref:SI (\"callee\"))) (const_int 0))";
    call_insn.has_explicit_call_fusage = true;
    call_insn.call_fusage = {MustParse("(use (reg:SI 4 a0))")};
    body.rpo_blocks[1].AddInsn(std::move(call_insn));
  }
  body.rpo_blocks[1].successors = {2};
  body.rpo_blocks[2].id = 2;
  body.rpo_blocks[2].has_label = true;
  body.rpo_blocks[2].AddPatternOnly("(set (reg:SI 73) (const_int 1))");

  const ExpandFunctionEndPassResult good_pass = RunExpandFunctionEndPass(body, void_fn, o2);
  ASSERT_TRUE(good_pass.ok);
  ASSERT_TRUE(VerifyExpandFunctionEndReplay(body, void_fn, good_pass.post_cfg, o2).exact_match);

  // Flip `has_label` on trailing block 3.
  RtlControlFlowGraph bad_label = good_pass.post_cfg;
  bad_label.rpo_blocks[3].has_label = false;
  const ExpandFunctionEndReplayResult lbl_res =
      VerifyExpandFunctionEndReplay(body, void_fn, bad_label, o2);
  EXPECT_FALSE(lbl_res.exact_match);
  EXPECT_EQ(lbl_res.mismatched_blocks, (absl::btree_set<size_t>{3}));

  // Flip `has_trailing_barrier` on block 0.
  RtlControlFlowGraph bad_barrier = good_pass.post_cfg;
  bad_barrier.rpo_blocks[0].has_trailing_barrier = false;
  const ExpandFunctionEndReplayResult bar_res =
      VerifyExpandFunctionEndReplay(body, void_fn, bad_barrier, o2);
  EXPECT_FALSE(bar_res.exact_match);
  EXPECT_EQ(bar_res.mismatched_blocks, (absl::btree_set<size_t>{0}));

  // Mutate `addr_vec_targets` on block 0.
  RtlControlFlowGraph bad_av = good_pass.post_cfg;
  bad_av.rpo_blocks[0].addr_vec_targets = {2, 1};
  const ExpandFunctionEndReplayResult av_res =
      VerifyExpandFunctionEndReplay(body, void_fn, bad_av, o2);
  EXPECT_FALSE(av_res.exact_match);
  EXPECT_EQ(av_res.mismatched_blocks, (absl::btree_set<size_t>{0}));

  // Mutate `call_fusage` on block 1.
  RtlControlFlowGraph bad_fu = good_pass.post_cfg;
  bad_fu.rpo_blocks[1].rtl_insns[0].call_fusage = {MustParse("(use (reg:SI 5 a1))")};
  const ExpandFunctionEndReplayResult fu_res =
      VerifyExpandFunctionEndReplay(body, void_fn, bad_fu, o2);
  EXPECT_FALSE(fu_res.exact_match);
  EXPECT_EQ(fu_res.mismatched_blocks, (absl::btree_set<size_t>{1}));

  // Mutate `sideband.pointer_regnos`.
  RtlControlFlowGraph bad_ptr = good_pass.post_cfg;
  bad_ptr.sideband.pointer_regnos = {73};
  const ExpandFunctionEndReplayResult ptr_res =
      VerifyExpandFunctionEndReplay(body, void_fn, bad_ptr, o2);
  EXPECT_FALSE(ptr_res.exact_match);
  EXPECT_FALSE(ptr_res.pointer_regnos_match);
}

// =============================================================================
// Live GCC Differential Parity Tests (All Section 5 Corner Cases)
// =============================================================================

TEST_F(ExpandFunctionEndModelDifferentialTest, ScalarVoidAnd1BTo20BAggregateReturnParity) {
  const std::vector<std::pair<std::string, CompilationProfile>> profiles = {
      {"o2_m1_pcc", {.optimize_level = 2, .c_flags = {"-O2", "-mips1"}}},
      {"o2_m1_reg", {.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-freg-struct-return"}}},
      {"o2_m1_nopcc",
       {.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-fno-pcc-struct-return"}}},
      {"o2_m1_noreg",
       {.optimize_level = 2,
        .c_flags = {"-O2", "-mips1", "-freg-struct-return", "-fno-reg-struct-return"}}},
      {"o2_m1_pcc_override",
       {.optimize_level = 2,
        .c_flags = {"-O2", "-mips1", "-fno-pcc-struct-return", "-fpcc-struct-return"}}},
      {"o2_m1_pack_reg",
       {.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-fpack-struct", "-freg-struct-return"}}},
      {"o2_m3_reg", {.optimize_level = 2, .c_flags = {"-O2", "-mips3", "-freg-struct-return"}}},
      {"o2_l64_pcc", {.optimize_level = 2, .c_flags = {"-O2", "-mips3", "-mlong64"}}},
      {"o2_l64_reg",
       {.optimize_level = 2, .c_flags = {"-O2", "-mips3", "-mlong64", "-freg-struct-return"}}},
  };

  CType arr3 = CType::S8();
  arr3.array_dimensions = {3};
  CType arr4 = CType::S8();
  arr4.array_dimensions = {4};

  const std::vector<std::pair<std::string, CType>> return_types = {
      {"void", CType::Void()},
      {"s8", CType::S8()},
      {"u8", CType::U8()},
      {"s16", CType::S16()},
      {"u16", CType::U16()},
      {"s32", CType::S32()},
      {"u32", CType::U32()},
      {"s64", CType::S64()},
      {"u64", CType::U64()},
      {"f32", CType::F32()},
      {"f64", CType::F64()},
      {"long", CType::Named("long")},
      {"ulong", CType::Named("unsigned long")},
      {"ptr", CType::S32().MakePointer()},
      {"empty_struct", MakeRecord("EmptyS", {})},
      {"empty_union", MakeRecord("EmptyU", {}, /*is_union=*/true)},
      {"struct_1b", MakeRecord("S1", {{.name = "a", .type = CType::S8()}})},
      {"struct_2b_aligned", MakeRecord("S2A", {{.name = "a", .type = CType::S16()}})},
      {"struct_2b_unaligned",
       MakeRecord("S2U", {{.name = "a", .type = CType::S8()}, {.name = "b", .type = CType::S8()}})},
      {"struct_3b", MakeRecord("S3", {{.name = "a", .type = arr3}})},
      {"struct_4b_s32", MakeRecord("S4I", {{.name = "a", .type = CType::S32()}})},
      {"struct_4b_f32", MakeRecord("S4F", {{.name = "a", .type = CType::F32()}})},
      {"struct_4b_2s16", MakeRecord("S4H", {{.name = "a", .type = CType::S16()},
                                            {.name = "b", .type = CType::S16()}})},
      {"struct_4b_packed",
       MakeRecord("S4P", {{.name = "a", .type = CType::S32()}}, /*is_union=*/false,
                  /*is_packed=*/true)},
      {"struct_long", MakeRecord("SLong", {{.name = "a", .type = CType::Named("long")}})},
      {"struct_ptr", MakeRecord("SPtr", {{.name = "p", .type = CType::S32().MakePointer()}})},
      {"struct_s64", MakeRecord("S8I", {{.name = "a", .type = CType::S64()}})},
      {"struct_f64", MakeRecord("S8F", {{.name = "a", .type = CType::F64()}})},
      {"union_s64", MakeRecord("U8I", {{.name = "a", .type = CType::S64()}}, /*is_union=*/true)},
      {"union_f64", MakeRecord("U8F", {{.name = "a", .type = CType::F64()}}, /*is_union=*/true)},
      {"struct_12b", MakeRecord("S12", {{.name = "a", .type = CType::S32()},
                                        {.name = "b", .type = CType::S32()},
                                        {.name = "c", .type = CType::S32()}})},
      {"struct_16b", MakeRecord("S16B", {{.name = "a", .type = CType::S64()},
                                         {.name = "b", .type = CType::S64()}})},
      {"struct_20b", MakeRecord("S20", {{.name = "f0", .type = CType::S32()},
                                        {.name = "f1", .type = CType::S32()},
                                        {.name = "f2", .type = CType::S32()},
                                        {.name = "f3", .type = CType::S32()},
                                        {.name = "f4", .type = CType::S32()}})},
      {"union_arr4_s32",
       MakeRecord("UA4", {{.name = "a", .type = arr4}, {.name = "x", .type = CType::S32()}},
                  /*is_union=*/true)},
      {"union_arr3_s32",
       MakeRecord("UA3", {{.name = "a", .type = arr3}, {.name = "x", .type = CType::S32()}},
                  /*is_union=*/true)},
  };

  const RtlControlFlowGraph body = MakeEmptyBodyCfg();
  for (const auto& [p_name, prof] : profiles) {
    const ExpandFunctionEndTargetConfig cfg = ExpandFunctionEndTargetConfig::FromProfile(prof);
    for (const auto& [t_name, ret_t] : return_types) {
      const std::string lbl = absl::StrCat(p_name, "/", t_name);
      ExpectExactLiveGccParity(body, MakeFn(ret_t), prof, lbl);

      // Verify key documented asymmetries explicitly.
      if (p_name == "o2_m1_reg") {
        if (t_name == "struct_s64" || t_name == "struct_f64") {
          EXPECT_TRUE(AggregateValueP(ret_t, cfg)) << lbl;
        } else if (t_name == "union_s64" || t_name == "union_f64") {
          EXPECT_FALSE(AggregateValueP(ret_t, cfg)) << lbl;
        } else if (t_name == "union_arr4_s32") {
          EXPECT_FALSE(AggregateValueP(ret_t, cfg)) << lbl;
        } else if (t_name == "union_arr3_s32") {
          EXPECT_TRUE(AggregateValueP(ret_t, cfg)) << lbl;
        } else if (t_name == "empty_struct" || t_name == "empty_union") {
          EXPECT_TRUE(AggregateValueP(ret_t, cfg)) << lbl;
        }
      } else if (p_name == "o2_m3_reg") {
        if (t_name == "struct_s64" || t_name == "union_s64") {
          EXPECT_FALSE(AggregateValueP(ret_t, cfg)) << lbl;
        }
      }
    }
  }
}

TEST_F(ExpandFunctionEndModelDifferentialTest,
       TypeNoForceBlkNestedAsymmetryAndBitfieldsAndZeroWidthBitfields) {
  const CompilationProfile m1_reg{.optimize_level = 2,
                                  .c_flags = {"-O2", "-mips1", "-freg-struct-return"}};
  const CompilationProfile m1_pack_reg{
      .optimize_level = 2, .c_flags = {"-O2", "-mips1", "-fpack-struct", "-freg-struct-return"}};
  const CompilationProfile m3_reg{.optimize_level = 2,
                                  .c_flags = {"-O2", "-mips3", "-freg-struct-return"}};
  const CompilationProfile l64_reg{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips3", "-mlong64", "-freg-struct-return"}};

  CType arr2 = CType::S8();
  arr2.array_dimensions = {2};
  const CType unaligned_union =
      MakeRecord("UnalU", {{.name = "a", .type = arr2}}, /*is_union=*/true);
  const CType unaligned_struct =
      MakeRecord("UnalS", {{.name = "a", .type = CType::S8()}, {.name = "b", .type = CType::S8()}});

  // Nested unaligned `union` (`TYPE_NO_FORCE_BLK = 0`) forces enclosing union to `BLKmode`,
  // whereas nested unaligned `struct` (`TYPE_NO_FORCE_BLK = 1`) does NOT!
  const CType outer_with_union = MakeRecord(
      "OuterWithU", {{.name = "u", .type = unaligned_union}, {.name = "x", .type = CType::S32()}},
      /*is_union=*/true);
  const CType outer_with_struct = MakeRecord(
      "OuterWithS", {{.name = "s", .type = unaligned_struct}, {.name = "x", .type = CType::S32()}},
      /*is_union=*/true);

  const ExpandFunctionEndTargetConfig m1_reg_cfg =
      ExpandFunctionEndTargetConfig::FromProfile(m1_reg);
  EXPECT_TRUE(AggregateValueP(outer_with_union, m1_reg_cfg));
  EXPECT_FALSE(AggregateValueP(outer_with_struct, m1_reg_cfg));

  // Bitfields & `: 0` bitfields & `layout_union` unconditional `PCC_BITFIELD_TYPE_MATTERS`:
  const CType bf_named_1 =
      MakeRecord("BfN1", {{.name = "a", .type = CType::S32(), .bitfield_width = 1}});
  const CType bf_named_9 =
      MakeRecord("BfN9", {{.name = "a", .type = CType::S32(), .bitfield_width = 9}});
  const CType bf_unnamed_9 =
      MakeRecord("BfU9", {{.name = "", .type = CType::S32(), .bitfield_width = 9}});
  const CType bf_union_1 = MakeRecord(
      "BfUnion1", {{.name = "a", .type = CType::S32(), .bitfield_width = 1}}, /*is_union=*/true);
  const CType bf_union_unnamed_1 = MakeRecord(
      "BfUnionU1", {{.name = "", .type = CType::S32(), .bitfield_width = 1}}, /*is_union=*/true);
  // `struct { s32 a; s32 : 0; }`: on `-mips1`, `bitpos=32` triggers `32/32 != 31/32` -> `BLKmode`;
  // on `-mips3`, `32/64 == 31/64` -> `SImode`!
  const CType bf_zero_after_word =
      MakeRecord("BfZWord", {{.name = "a", .type = CType::S32()},
                             {.name = "", .type = CType::S32(), .bitfield_width = 0}});
  const CType bf_zero_after_byte =
      MakeRecord("BfZByte", {{.name = "a", .type = CType::S8()},
                             {.name = "", .type = CType::S32(), .bitfield_width = 0}});
  const CType bf_zero_long =
      MakeRecord("BfZLong", {{.name = "a", .type = CType::S8()},
                             {.name = "", .type = CType::Named("long"), .bitfield_width = 0},
                             {.name = "b", .type = CType::S8()}});
  const CType bf_zero_packed = MakeRecord(
      "BfZPacked",
      {{.name = "a", .type = CType::S8()}, {.name = "", .type = CType::S8(), .bitfield_width = 0}},
      /*is_union=*/false, /*is_packed=*/true);
  // Bitfield boundary crossing (20 + 20 bits in `s32` -> advances to next 32-bit unit).
  const CType bf_span =
      MakeRecord("BfSpan", {{.name = "a", .type = CType::S32(), .bitfield_width = 20},
                            {.name = "b", .type = CType::S32(), .bitfield_width = 20}});

  const std::vector<std::pair<std::string, CType>> cases = {
      {"outer_with_union", outer_with_union},
      {"outer_with_struct", outer_with_struct},
      {"bf_named_1", bf_named_1},
      {"bf_named_9", bf_named_9},
      {"bf_unnamed_9", bf_unnamed_9},
      {"bf_union_1", bf_union_1},
      {"bf_union_unnamed_1", bf_union_unnamed_1},
      {"bf_zero_after_word", bf_zero_after_word},
      {"bf_zero_after_byte", bf_zero_after_byte},
      {"bf_zero_long", bf_zero_long},
      {"bf_zero_packed", bf_zero_packed},
      {"bf_span", bf_span},
  };

  EXPECT_TRUE(AggregateValueP(bf_zero_after_word, m1_reg_cfg));
  EXPECT_FALSE(
      AggregateValueP(bf_zero_after_word, ExpandFunctionEndTargetConfig::FromProfile(m3_reg)));

  const RtlControlFlowGraph body = MakeEmptyBodyCfg();
  for (const auto& [name, ret_t] : cases) {
    ExpectExactLiveGccParity(body, MakeFn(ret_t), m1_reg, absl::StrCat("m1_reg/", name));
    ExpectExactLiveGccParity(body, MakeFn(ret_t), m1_pack_reg, absl::StrCat("m1_pack_reg/", name));
    ExpectExactLiveGccParity(body, MakeFn(ret_t), m3_reg, absl::StrCat("m3_reg/", name));
    ExpectExactLiveGccParity(body, MakeFn(ret_t), l64_reg, absl::StrCat("l64_reg/", name));
  }
}

TEST_F(ExpandFunctionEndModelDifferentialTest,
       O0ObeyRegdeclsParamsSmallBlkShiftRestoreRegDataAndFlagMismatch) {
  const CompilationProfile o0_m1{.optimize_level = 0, .c_flags = {"-O0", "-mips1"}};
  const CompilationProfile o0_m3{.optimize_level = 0, .c_flags = {"-O0", "-mips3"}};
  const CompilationProfile o0_l64{.optimize_level = 0, .c_flags = {"-O0", "-mips3", "-mlong64"}};
  const CompilationProfile o0_pack{.optimize_level = 0,
                                   .c_flags = {"-O0", "-mips1", "-fpack-struct"}};

  const CType agg20 = MakeRecord("Ret20", {
                                              {.name = "f0", .type = CType::S32()},
                                              {.name = "f1", .type = CType::S32()},
                                              {.name = "f2", .type = CType::S32()},
                                              {.name = "f3", .type = CType::S32()},
                                              {.name = "f4", .type = CType::S32()},
                                          });
  const CType s2_blk =
      MakeRecord("P2", {{.name = "a", .type = CType::S8()}, {.name = "b", .type = CType::S8()}});
  const CType s4_blk = MakeRecord("P4", {{.name = "a", .type = CType::S8()},
                                         {.name = "b", .type = CType::S8()},
                                         {.name = "c", .type = CType::S8()},
                                         {.name = "d", .type = CType::S8()}});
  const CType s1_qi = MakeRecord("P1Q", {{.name = "a", .type = CType::S8()}});
  const CType s_empty = MakeRecord("PEmp", {});
  const CType s_pack3 = MakeRecord(
      "P3Pack", {{.name = "a", .type = CType::S8()}, {.name = "b", .type = CType::S16()}});

  // 1. Subword int params (including 5th stack arg) + small BLKmode in arg regs vs stack.
  const FunctionDeclaration fn_5_subword = MakeFn(CType::Void(), {{CType::S32(), "a0"},
                                                                  {CType::S32(), "a1"},
                                                                  {CType::S32(), "a2"},
                                                                  {CType::S32(), "a3"},
                                                                  {CType::S8(), "stack_c"},
                                                                  {s2_blk, "stack_s2"}});
  ExpectExactLiveGccParity(MakeEmptyBodyCfg(), fn_5_subword, o0_m1, "o0_stack_s8_and_stack_s2");

  // 2. `returns_struct` consumes `$a0`, pushing 4th explicit arg (`s2_blk`) onto stack vs in `$a3`.
  const FunctionDeclaration fn_ret_push_stack =
      MakeFn(agg20, {{CType::S32(), "a"}, {CType::S32(), "b"}, {CType::S32(), "c"}, {s2_blk, "d"}});
  const FunctionDeclaration fn_ret_fits_reg =
      MakeFn(agg20, {{CType::S32(), "a"}, {CType::S32(), "b"}, {s2_blk, "d"}});
  ExpectExactLiveGccParity(MakeEmptyBodyCfg(), fn_ret_push_stack, o0_m1, "o0_ret_push_s2_stack");
  ExpectExactLiveGccParity(MakeEmptyBodyCfg(), fn_ret_fits_reg, o0_m1, "o0_ret_fits_s2_reg");
  ExpectExactLiveGccParity(MakeEmptyBodyCfg(), fn_ret_fits_reg, o0_l64, "o0_l64_ret_fits_s2_reg");

  // 3. `s64` even-word alignment on `-mips1` advances `arg_words` from 1->2->4, pushing `s2_blk`
  //    to stack; on `-mips3` `s64` takes 1 word so `s2_blk` stays in register!
  const FunctionDeclaration fn_align_s64 =
      MakeFn(CType::Void(), {{CType::S32(), "a"}, {CType::S64(), "b"}, {s2_blk, "c"}});
  ExpectExactLiveGccParity(MakeEmptyBodyCfg(), fn_align_s64, o0_m1, "o0_m1_s64_align_pushes_s2");
  ExpectExactLiveGccParity(MakeEmptyBodyCfg(), fn_align_s64, o0_m3, "o0_m3_s64_keeps_s2_in_reg");

  // 4. `s4_blk` (4B BLKmode), `s1_qi` (1B QImode struct), `s_empty` (0B BLKmode), `s_pack3`.
  const FunctionDeclaration fn_misc_structs =
      MakeFn(CType::Void(), {{s4_blk, "a"}, {s1_qi, "b"}, {s_empty, "c"}, {s_pack3, "d"}});
  ExpectExactLiveGccParity(MakeEmptyBodyCfg(), fn_misc_structs, o0_m1, "o0_m1_misc_structs");
  ExpectExactLiveGccParity(MakeEmptyBodyCfg(), fn_misc_structs, o0_m3, "o0_m3_misc_structs");
  ExpectExactLiveGccParity(MakeEmptyBodyCfg(), fn_misc_structs, o0_pack, "o0_pack_misc_structs");

  // 5. `ParseRtx` / `restore_reg_data` flag propagation & mode update on reg `72`:
  //    a) `returns_struct` with body referencing `(reg/u:SI 72)` (adds `/u` onto `/v`).
  const RtlControlFlowGraph body_reg72_u =
      MakeSingleBlockBodyCfg({"(set (mem:SI (reg/u:SI 72)) (const_int 7))"}, /*has_label=*/false,
                             /*has_trailing_barrier=*/false, /*max_regno=*/73);
  ExpectExactLiveGccParity(body_reg72_u, MakeFn(agg20), o0_m1, "o0_ret_struct_reg72_u_sticky");

  //    b) `returns_struct` with body referencing bare `(reg:SI 72)` (preserves `/v` from
  //       `assign_parms`).
  const RtlControlFlowGraph body_reg72_plain =
      MakeSingleBlockBodyCfg({"(set (mem:SI (reg:SI 72)) (const_int 9))"}, /*has_label=*/false,
                             /*has_trailing_barrier=*/false, /*max_regno=*/73);
  ExpectExactLiveGccParity(body_reg72_plain, MakeFn(agg20), o0_m1, "o0_ret_struct_reg72_plain");

  //    c) `s8` param (no `/v` in `assign_parms`) with body referencing `(reg/v:SI 72)` and
  //       another case referencing `(reg:DI 72)`.
  const FunctionDeclaration fn_s8 = MakeFn(CType::Void(), {{CType::S8(), "c"}});
  const RtlControlFlowGraph body_s8_v =
      MakeSingleBlockBodyCfg({"(set (reg/v:SI 72) (const_int 1))"}, /*has_label=*/false,
                             /*has_trailing_barrier=*/false, /*max_regno=*/73);
  const RtlControlFlowGraph body_s8_di =
      MakeSingleBlockBodyCfg({"(set (reg:DI 72) (const_int 1))"}, /*has_label=*/false,
                             /*has_trailing_barrier=*/false, /*max_regno=*/73);
  ExpectExactLiveGccParity(body_s8_v, fn_s8, o0_m1, "o0_s8_body_adds_volatil");
  ExpectExactLiveGccParity(body_s8_di, fn_s8, o0_m1, "o0_s8_body_changes_mode_di");
}

TEST_F(ExpandFunctionEndModelDifferentialTest,
       CfgShapesCoalescedLabelsTablejumpsLoopNotesBarriersCallsAndEmptyBodies) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const CompilationProfile o0{.optimize_level = 0, .c_flags = {"-O0", "-mips1"}};
  const FunctionDeclaration void_fn = MakeFn(CType::Void());
  const FunctionDeclaration o0_s8_fn = MakeFn(CType::Void(), {{CType::S8(), "c"}});
  const CType agg20 = MakeRecord("AggCfg", {
                                               {.name = "f0", .type = CType::S32()},
                                               {.name = "f1", .type = CType::S32()},
                                               {.name = "f2", .type = CType::S32()},
                                               {.name = "f3", .type = CType::S32()},
                                               {.name = "f4", .type = CType::S32()},
                                           });
  const FunctionDeclaration agg_fn = MakeFn(agg20);

  // 1. Empty bodies: 0 blocks vs 1 empty unlabeled block.
  const RtlControlFlowGraph zero_blks = MakeEmptyBodyCfg();
  const RtlControlFlowGraph one_empty_unlabeled = MakeSingleBlockBodyCfg({});
  ExpectExactLiveGccParity(zero_blks, void_fn, o2, "empty_0_o2_void");
  ExpectExactLiveGccParity(one_empty_unlabeled, void_fn, o2, "empty_1_o2_void");
  ExpectExactLiveGccParity(zero_blks, o0_s8_fn, o0, "empty_0_o0_use");
  ExpectExactLiveGccParity(one_empty_unlabeled, o0_s8_fn, o0, "empty_1_o0_use");
  ExpectExactLiveGccParity(zero_blks, agg_fn, o0, "empty_0_o0_agg");

  // 2. Coalesced trailing empty labeled block (`has_label = true`, `instructions.empty()`).
  RtlControlFlowGraph coalesced_body;
  coalesced_body.pass = RtlPassKind::kRtl;
  coalesced_body.sideband.max_regno = 74;
  coalesced_body.rpo_blocks.resize(3);
  coalesced_body.rpo_blocks[0].id = 0;
  coalesced_body.rpo_blocks[0].AddPatternOnly(
      "(set (pc) (if_then_else (eq (reg:SI 72) (const_int 0)) (label_ref L0) (pc)))");
  coalesced_body.rpo_blocks[0].successors = {2, 1};
  coalesced_body.rpo_blocks[1].id = 1;
  coalesced_body.rpo_blocks[1].AddPatternOnly("(set (reg:SI 73) (const_int 5))");
  coalesced_body.rpo_blocks[1].successors = {2};
  coalesced_body.rpo_blocks[2].id = 2;
  coalesced_body.rpo_blocks[2].has_label = true;
  ExpectExactLiveGccParity(coalesced_body, void_fn, o2, "coalesced_end_label_o2_void");
  ExpectExactLiveGccParity(coalesced_body, agg_fn, o2, "coalesced_end_label_o2_agg");
  ExpectExactLiveGccParity(coalesced_body, o0_s8_fn, o0, "coalesced_end_label_o0_use_splits");

  // 3. Un-emitted early return jump `(set (pc) (label_ref L99))` (`successors = {}`).
  RtlControlFlowGraph early_ret_body;
  early_ret_body.pass = RtlPassKind::kRtl;
  early_ret_body.sideband.max_regno = 74;
  early_ret_body.rpo_blocks.resize(3);
  early_ret_body.rpo_blocks[0].id = 0;
  early_ret_body.rpo_blocks[0].AddPatternOnly(
      "(set (pc) (if_then_else (eq (reg:SI 72) (const_int 0)) (label_ref L0) (pc)))");
  early_ret_body.rpo_blocks[0].successors = {2, 1};
  early_ret_body.rpo_blocks[1].id = 1;
  early_ret_body.rpo_blocks[1].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 1))");
  early_ret_body.rpo_blocks[1].AddPatternOnly("(set (pc) (label_ref L99))");
  early_ret_body.rpo_blocks[1].has_trailing_barrier = true;
  early_ret_body.rpo_blocks[1].successors = {};
  early_ret_body.rpo_blocks[2].id = 2;
  early_ret_body.rpo_blocks[2].has_label = true;
  early_ret_body.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 2))");
  ExpectExactLiveGccParity(early_ret_body, void_fn, o2, "early_ret_o2");
  ExpectExactLiveGccParity(early_ret_body, o0_s8_fn, o0, "early_ret_o0");

  // 4. Tablejump `tbl_lbl` index consumption & non-coalescing, plus ending on conditional jump,
  //    trailing barrier, and `NOTE_INSN_LOOP_END`.
  RtlControlFlowGraph tablejump_body;
  tablejump_body.pass = RtlPassKind::kRtl;
  tablejump_body.sideband.max_regno = 75;
  tablejump_body.rpo_blocks.resize(4);
  tablejump_body.rpo_blocks[0].id = 0;
  tablejump_body.rpo_blocks[0].AddPatternOnly(
      "(parallel[ (set (pc) (reg:SI 73)) (use (label_ref L10)) ] )");
  tablejump_body.rpo_blocks[0].successors = {1, 2};
  tablejump_body.rpo_blocks[0].addr_vec_targets = {1, 2, 1};
  tablejump_body.rpo_blocks[1].id = 1;
  tablejump_body.rpo_blocks[1].has_label = true;
  tablejump_body.rpo_blocks[1].AddPatternOnly("(set (reg:SI 74) (const_int 11))");
  tablejump_body.rpo_blocks[1].successors = {3};
  tablejump_body.rpo_blocks[2].id = 2;
  tablejump_body.rpo_blocks[2].has_label = true;
  tablejump_body.rpo_blocks[2].AddPatternOnly("(set (reg:SI 74) (const_int 22))");
  tablejump_body.rpo_blocks[2].successors = {3};
  tablejump_body.rpo_blocks[3].id = 3;
  tablejump_body.rpo_blocks[3].has_label = true;
  tablejump_body.rpo_blocks[3].AddLoopNote(RtlLoopNoteKind::kLoopEnd);
  ExpectExactLiveGccParity(tablejump_body, void_fn, o2, "tablejump_and_loop_end_o2");
  ExpectExactLiveGccParity(tablejump_body, o0_s8_fn, o0, "tablejump_and_loop_end_o0");

  // 5. Ending directly with conditional jump & trailing barrier at `-O0` (new `B_use` block!).
  RtlControlFlowGraph end_cond_body;
  end_cond_body.pass = RtlPassKind::kRtl;
  end_cond_body.sideband.max_regno = 74;
  end_cond_body.rpo_blocks.resize(2);
  end_cond_body.rpo_blocks[0].id = 0;
  end_cond_body.rpo_blocks[0].has_label = true;
  end_cond_body.rpo_blocks[0].AddLoopNote(RtlLoopNoteKind::kLoopBeg);
  end_cond_body.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 73) (plus:SI (reg:SI 73) (const_int 1)))");
  end_cond_body.rpo_blocks[0].successors = {1};
  end_cond_body.rpo_blocks[1].id = 1;
  end_cond_body.rpo_blocks[1].AddPatternOnly(
      "(set (pc) (if_then_else (ne (reg:SI 73) (const_int 10)) (label_ref L0) (pc)))");
  end_cond_body.rpo_blocks[1].successors = {0};
  ExpectExactLiveGccParity(end_cond_body, void_fn, o2, "end_cond_jump_o2");
  ExpectExactLiveGccParity(end_cond_body, o0_s8_fn, o0, "end_cond_jump_o0_new_b_use");

  const RtlControlFlowGraph end_barrier_body = MakeSingleBlockBodyCfg(
      {"(set (reg:SI 73) (const_int 42))"}, /*has_label=*/false, /*has_trailing_barrier=*/true,
      /*max_regno=*/74);
  ExpectExactLiveGccParity(end_barrier_body, void_fn, o2, "end_barrier_o2");
  ExpectExactLiveGccParity(end_barrier_body, o0_s8_fn, o0, "end_barrier_o0_new_b_use");

  // 6. `CALL_INSN` `REG_NOTES` drop + `call_fusage` preservation + `pointer_regnos` (`/f` +
  //    sideband).
  RtlControlFlowGraph call_body;
  call_body.pass = RtlPassKind::kRtl;
  call_body.sideband.max_regno = 76;
  call_body.sideband.pointer_regnos = {74};
  RtlBasicBlock cblk;
  cblk.id = 0;
  cblk.AddPatternOnly("(set (reg/f:SI 75) (reg:SI 4 a0))");
  {
    RtlInsn call_insn;
    call_insn.canonical_pattern =
        "(set (reg:SI 2 v0) (call (mem:QI (symbol_ref:SI (\"ext_fn\"))) (const_int 16))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))";
    call_insn.has_explicit_call_fusage = true;
    call_insn.call_fusage = {MustParse("(use (reg:SI 4 a0))")};
    cblk.AddInsn(std::move(call_insn));
  }
  call_body.rpo_blocks.push_back(std::move(cblk));
  ExpectExactLiveGccParity(call_body, void_fn, o2, "call_notes_drop_fusage_and_ptrs");
}

TEST_F(ExpandFunctionEndModelDifferentialTest,
       F2RegressionReplayMismatchedBlocksBodyLocalsAndSidebandGating) {
  const CompilationProfile o0{.optimize_level = 0, .c_flags = {"-O0", "-mips1"}};
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const CompilationProfile o2_reg{.optimize_level = 2,
                                  .c_flags = {"-O2", "-mips1", "-freg-struct-return"}};

  // 1a. Block-count mismatch (prefix match, expected has extra block): must blame `common_n`.
  const FunctionDeclaration void_fn = MakeFn(CType::Void());
  const RtlControlFlowGraph one_blk_body =
      MakeSingleBlockBodyCfg({"(set (reg:SI 72) (const_int 1))"}, /*has_label=*/false,
                             /*has_trailing_barrier=*/false, /*max_regno=*/73);
  const ExpandFunctionEndPassResult base_pass = RunExpandFunctionEndPass(one_blk_body, void_fn, o2);
  ASSERT_TRUE(base_pass.ok);
  ASSERT_EQ(base_pass.post_cfg.rpo_blocks.size(), 2u);
  {
    RtlControlFlowGraph extra_exp = base_pass.post_cfg;
    RtlBasicBlock extra_blk;
    extra_blk.id = 2;
    extra_blk.has_label = true;
    extra_exp.rpo_blocks.push_back(std::move(extra_blk));
    const ExpandFunctionEndReplayResult replay =
        VerifyExpandFunctionEndReplay(one_blk_body, void_fn, extra_exp, o2);
    EXPECT_FALSE(replay.exact_match);
    EXPECT_EQ(replay.mismatched_blocks, absl::btree_set<size_t>({2u}));
  }

  // 1b. Block-count mismatch (expected is shorter): must blame minimal diverging block in exp.
  {
    RtlControlFlowGraph shorter_exp = base_pass.post_cfg;
    shorter_exp.rpo_blocks.pop_back();
    const ExpandFunctionEndReplayResult replay =
        VerifyExpandFunctionEndReplay(one_blk_body, void_fn, shorter_exp, o2);
    EXPECT_FALSE(replay.exact_match);
    EXPECT_EQ(replay.mismatched_blocks, absl::btree_set<size_t>({0u}));
  }

  // 1c. Explicit-empty vs implicit `call_fusage`: must fail replay and blame the call block.
  {
    RtlControlFlowGraph call_body;
    call_body.pass = RtlPassKind::kRtl;
    call_body.sideband.max_regno = 73;
    RtlBasicBlock blk;
    blk.id = 0;
    RtlInsn call_insn;
    call_insn.canonical_pattern =
        "(set (reg:SI 2 v0) (call (mem:QI (symbol_ref:SI (\"ext_fn\"))) (const_int 0)))";
    call_insn.has_explicit_call_fusage = true;
    call_insn.call_fusage = {};
    blk.AddInsn(std::move(call_insn));
    call_body.rpo_blocks.push_back(std::move(blk));
    const ExpandFunctionEndPassResult pass_res = RunExpandFunctionEndPass(call_body, void_fn, o2);
    ASSERT_TRUE(pass_res.ok);

    RtlControlFlowGraph implicit_exp = pass_res.post_cfg;
    ASSERT_FALSE(implicit_exp.rpo_blocks[0].rtl_insns.empty());
    implicit_exp.rpo_blocks[0].rtl_insns[0].has_explicit_call_fusage = false;
    implicit_exp.rpo_blocks[0].rtl_insns[0].call_fusage.clear();
    const ExpandFunctionEndReplayResult replay =
        VerifyExpandFunctionEndReplay(call_body, void_fn, implicit_exp, o2);
    EXPECT_FALSE(replay.exact_match);
    EXPECT_EQ(replay.mismatched_blocks, absl::btree_set<size_t>({0u}));
  }

  // 2a. Top-level `register s32 r;` local at `-O0` (unpinned) vs pinned `asm("$16")` vs bad reg.
  auto make_fn_with_locals = [](CType ret_type, std::vector<CParameter> params,
                                std::vector<std::unique_ptr<CStatement>> stmts,
                                bool is_variadic = false) {
    return FunctionDeclaration(std::move(ret_type), "harness_func", std::move(params),
                               std::make_unique<CompoundStatement>(std::move(stmts)),
                               /*is_static=*/false, FunctionOptimizationMode::kAuto, is_variadic);
  };
  {
    std::vector<std::unique_ptr<CStatement>> stmts;
    // Unpinned `register s32 reg_unpinned;` -> allocates 1 pseudo even at `-O0`.
    stmts.push_back(std::make_unique<VariableDeclarationStatement>(
        CType::S32(), "reg_unpinned", /*initializer=*/nullptr, /*array_size=*/std::nullopt,
        /*register_annotation=*/std::string("")));
    // Pinned `register s32 reg_pinned asm("$16");` -> skips `expand_decl` (0 pseudos).
    stmts.push_back(std::make_unique<VariableDeclarationStatement>(
        CType::S32(), "reg_pinned", /*initializer=*/nullptr, /*array_size=*/std::nullopt,
        /*register_annotation=*/std::string("$16")));
    // Plain `s32 plain_local;` -> 0 pseudos at `-O0`, 1 pseudo at `-O2`.
    stmts.push_back(std::make_unique<VariableDeclarationStatement>(CType::S32(), "plain_local",
                                                                   /*initializer=*/nullptr));
    // Single-element array via legacy `ArraySize() == 1` (`SImode`) -> 0 at `-O0`, 1 at `-O2`.
    stmts.push_back(std::make_unique<VariableDeclarationStatement>(
        CType::S32(), "arr1_legacy", /*initializer=*/nullptr, /*array_size=*/1));
    // Two-element array via legacy `ArraySize() == 2` (`BLKmode`) -> 0 at both `-O0` and `-O2`.
    stmts.push_back(std::make_unique<VariableDeclarationStatement>(
        CType::S32(), "arr2_legacy", /*initializer=*/nullptr, /*array_size=*/2));
    const FunctionDeclaration fn = make_fn_with_locals(CType::Void(), {}, std::move(stmts));
    const RtlControlFlowGraph empty_body = MakeEmptyBodyCfg(kMipsFirstUserPseudoRegister);
    ExpectExactLiveGccParity(empty_body, fn, o0, "body_locals_register_and_arr1_o0");
    ExpectExactLiveGccParity(empty_body, fn, o2, "body_locals_register_and_arr1_o2");
  }

  // 2b. `C_TYPE_FIELDS_VOLATILE` struct param & local vs 1-element array of volatile-field struct.
  {
    CType vol_s32 = CType::S32();
    vol_s32.is_volatile = true;
    const CType s_vol = MakeRecord("SVolField", {{.name = "x", .type = vol_s32}});
    CType s_vol_arr1 = s_vol;
    s_vol_arr1.array_dimensions = {1};

    std::vector<std::unique_ptr<CStatement>> stmts;
    // Direct struct with volatile field -> `C_TYPE_FIELDS_VOLATILE` -> `mark_addressable` -> stack.
    stmts.push_back(std::make_unique<VariableDeclarationStatement>(s_vol, "local_svol",
                                                                   /*initializer=*/nullptr));
    // 1-element array of struct with volatile field -> `ARRAY_TYPE` (`SImode`, not marked
    // addressable by `ApplyDeclQualifiers`) -> pseudo at `-O2`!
    stmts.push_back(std::make_unique<VariableDeclarationStatement>(s_vol_arr1, "local_svol_arr1",
                                                                   /*initializer=*/nullptr));
    const FunctionDeclaration fn =
        make_fn_with_locals(CType::Void(), {{s_vol, "p_svol"}}, std::move(stmts));
    const RtlControlFlowGraph empty_body = MakeEmptyBodyCfg(kMipsFirstUserPseudoRegister);
    ExpectExactLiveGccParity(empty_body, fn, o2, "volatile_field_struct_vs_array1_o2");
    ExpectExactLiveGccParity(empty_body, fn, o2_reg, "volatile_field_struct_vs_array1_o2_reg");
  }

  // 3. `sideband.returns_aggregate_in_memory` gating (`is_variadic || has_small_struct_arg`).
  {
    const CType ret20 = MakeRecord("Ret20Gate", {{.name = "a", .type = CType::S32()},
                                                 {.name = "b", .type = CType::S32()},
                                                 {.name = "c", .type = CType::S32()},
                                                 {.name = "d", .type = CType::S32()},
                                                 {.name = "e", .type = CType::S32()}});
    const CType s2 = MakeRecord("SmallArg2", {{.name = "x", .type = CType::S16()}});
    const RtlControlFlowGraph empty_body = MakeEmptyBodyCfg(73);

    // Non-variadic without small struct arg -> `returns_aggregate_in_memory == false`.
    const FunctionDeclaration fn_plain = MakeFn(ret20, {{CType::S32(), "a"}});
    ExpectExactLiveGccParity(empty_body, fn_plain, o2, "sideband_agg_plain");
    EXPECT_FALSE(RunExpandFunctionEndPass(empty_body, fn_plain, o2)
                     .post_cfg.sideband.returns_aggregate_in_memory);

    // Non-variadic WITH 2-byte struct arg -> `returns_aggregate_in_memory == true`.
    const FunctionDeclaration fn_small_arg = MakeFn(ret20, {{s2, "s"}});
    ExpectExactLiveGccParity(empty_body, fn_small_arg, o2, "sideband_agg_small_struct_arg");
    EXPECT_TRUE(RunExpandFunctionEndPass(empty_body, fn_small_arg, o2)
                    .post_cfg.sideband.returns_aggregate_in_memory);

    // Variadic returning aggregate -> `returns_aggregate_in_memory == true`.
    const FunctionDeclaration fn_variadic =
        MakeFn(ret20, {{CType::S32(), "n"}}, "harness_func", /*is_variadic=*/true);
    ExpectExactLiveGccParity(empty_body, fn_variadic, o2, "sideband_agg_variadic");
    EXPECT_TRUE(RunExpandFunctionEndPass(empty_body, fn_variadic, o2)
                    .post_cfg.sideband.returns_aggregate_in_memory);
  }
}

TEST_F(ExpandFunctionEndModelDifferentialTest, DecodeRegNameParityMatchesDefaultMipsTables) {
  const CompilationProfile o0{.optimize_level = 0, .c_flags = {"-O0", "-mips1"}};
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const RtlControlFlowGraph empty_body = MakeEmptyBodyCfg(kMipsFirstUserPseudoRegister);

  struct RegNameCase {
    const char* label;
    const char* reg_spec;
    bool expect_allocates_pseudo;
  };
  const std::vector<RegNameCase> cases = {
      // Non-`-mrnames` `$s0` and `$zero` are rejected by `decode_reg_name` -> allocate pseudo!
      {"dollar_s0_unrecognized", "$s0", true},
      {"dollar_zero_unrecognized", "$zero", true},
      {"dollar_a0_unrecognized", "$a0", true},
      // `ADDITIONAL_REGISTER_NAMES` `s0` / `a0` / `cc` and `mips_reg_names` `$sp` / `$f0` ->
      // pinned (0 pseudos!).
      {"s0_pinned", "s0", false},
      {"a0_pinned", "a0", false},
      {"dollar_sp_pinned", "$sp", false},
      {"dollar_f0_pinned", "$f0", false},
      {"cc_pinned", "cc", false},
      // Leading-zero `$00` / `$f00` fail `strcmp` against tables -> allocate pseudo!
      {"dollar_00_unrecognized", "$00", true},
      {"dollar_f00_unrecognized", "$f00", true},
      // Bare decimal digits `"00"` / `"67"` succeed via `varasm.c:411-418` -> pinned (0 pseudos!).
      {"bare_00_pinned", "00", false},
      {"bare_67_pinned", "67", false},
      {"percent_00_pinned", "%00", false},
      // Out-of-range decimal `"68"` and huge digit string (no signed overflow UB) -> allocate!
      {"bare_68_unrecognized", "68", true},
      {"bare_huge_no_ub", "99999999999999999999", true},
  };

  for (const RegNameCase& tc : cases) {
    std::vector<std::unique_ptr<CStatement>> stmts;
    stmts.push_back(std::make_unique<VariableDeclarationStatement>(
        CType::S32(), "r_var", /*initializer=*/nullptr, /*array_size=*/std::nullopt,
        /*register_annotation=*/std::string(tc.reg_spec)));
    const FunctionDeclaration fn(CType::Void(), "harness_func", {},
                                 std::make_unique<CompoundStatement>(std::move(stmts)));
    const int expected_max_regno =
        kMipsFirstUserPseudoRegister + (tc.expect_allocates_pseudo ? 1 : 0);

    ExpectExactLiveGccParity(empty_body, fn, o0, absl::StrCat("o0_", tc.label));
    ExpectExactLiveGccParity(empty_body, fn, o2, absl::StrCat("o2_", tc.label));
    EXPECT_EQ(RunExpandFunctionEndPass(empty_body, fn, o0).post_cfg.sideband.max_regno,
              expected_max_regno)
        << "o0_" << tc.label;
    EXPECT_EQ(RunExpandFunctionEndPass(empty_body, fn, o2).post_cfg.sideband.max_regno,
              expected_max_regno)
        << "o2_" << tc.label;
  }

  // Body-local pseudo allocated by `stmt.c:3357-3391` carries `REG_USERVAR_P = 1` (`/v`),
  // so referencing `(reg:SI 72)` in `body_cfg` must materialize as `(reg/v:SI 72)`.
  {
    std::vector<std::unique_ptr<CStatement>> stmts;
    stmts.push_back(std::make_unique<VariableDeclarationStatement>(
        CType::S32(), "reg_local", /*initializer=*/nullptr, /*array_size=*/std::nullopt,
        /*register_annotation=*/std::string("")));
    const FunctionDeclaration fn(CType::Void(), "harness_func", {},
                                 std::make_unique<CompoundStatement>(std::move(stmts)));
    const RtlControlFlowGraph body_ref72 =
        MakeSingleBlockBodyCfg({"(set (reg:SI 72) (const_int 123))"}, /*has_label=*/false,
                               /*has_trailing_barrier=*/false, kMipsFirstUserPseudoRegister);
    ExpectExactLiveGccParity(body_ref72, fn, o0, "body_local_uservar_v_flag_o0");
    ExpectExactLiveGccParity(body_ref72, fn, o2, "body_local_uservar_v_flag_o2");
  }
}

TEST_F(ExpandFunctionEndModelDifferentialTest,
       TechnicalReviewExternalDeclsSaturationAndCallFusagePrecedence) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  // 1. Huge multi-dimensional array does not trigger signed int64_t overflow UB
  // and cleanly classifies as BLKmode (`AggregateValueP == true`).
  {
    CType huge_arr = CType::S32();
    huge_arr.array_dimensions = {1 << 30, 1 << 30};
    const ExpandFunctionEndTargetConfig cfg = ExpandFunctionEndTargetConfig::FromProfile(o2);
    EXPECT_TRUE(AggregateValueP(huge_arr, cfg));
  }

  // 2. `ExternalDeclarations()` (both variable and prototyped function) seed
  // `layout_cache` so a tag-only body local `struct ExtBig20` resolves to 20B
  // `BLKmode` (0 body-local pseudos) rather than falling back to `SImode` (1 pseudo).
  {
    const CType ext_big20 = MakeRecord("ExtBig20", {{.name = "a", .type = CType::S32()},
                                                    {.name = "b", .type = CType::S32()},
                                                    {.name = "c", .type = CType::S32()},
                                                    {.name = "d", .type = CType::S32()},
                                                    {.name = "e", .type = CType::S32()}});
    CType ext_fn_type = CType::Void();
    ext_fn_type.function_type = std::make_shared<CFunctionType>(CFunctionType{
        .return_type = CType::Void(),
        .parameter_types = {ext_big20},
        .is_prototyped = true,
        .is_variadic = false,
    });
    CType tag_only_big20;
    tag_only_big20.name = "struct ExtBig20";

    std::vector<std::unique_ptr<CStatement>> stmts;
    stmts.push_back(std::make_unique<VariableDeclarationStatement>(tag_only_big20, "local_ext_big",
                                                                   /*initializer=*/nullptr));
    FunctionDeclaration fn(CType::Void(), "harness_func", {},
                           std::make_unique<CompoundStatement>(std::move(stmts)));
    fn.AddExternalDeclaration("ext_consumer", ext_fn_type);
    const RtlControlFlowGraph empty_body = MakeEmptyBodyCfg(kMipsFirstUserPseudoRegister);
    ExpectExactLiveGccParity(empty_body, fn, o2, "external_decl_fn_tag_only_local_o2");
    EXPECT_EQ(RunExpandFunctionEndPass(empty_body, fn, o2).post_cfg.sideband.max_regno,
              kMipsFirstUserPseudoRegister);
  }

  // 3. Structured `RtlInsn::has_explicit_call_fusage = true` takes unconditional
  // precedence over any inline untyped `(expr_list ...)` `call_fusage` in `instructions[k]`.
  {
    const FunctionDeclaration void_fn = MakeFn(CType::Void());
    auto make_call_body = [](std::vector<RtlExpr> structured_fusage) {
      RtlControlFlowGraph call_body;
      call_body.pass = RtlPassKind::kRtl;
      call_body.sideband.max_regno = 73;
      RtlBasicBlock blk;
      blk.id = 0;
      RtlInsn call_insn;
      call_insn.canonical_pattern =
          "(set (reg:SI 2 v0) (call (mem:QI (symbol_ref:SI (\"ext_fn\"))) (const_int 0))) "
          "(expr_list (use (reg:SI 4 a0)) (nil))";
      call_insn.has_explicit_call_fusage = true;
      call_insn.call_fusage = std::move(structured_fusage);
      blk.AddInsn(std::move(call_insn));
      call_body.rpo_blocks.push_back(std::move(blk));
      return call_body;
    };
    ExpectExactLiveGccParity(make_call_body({MustParse("(use (reg:SI 5 a1))")}), void_fn, o2,
                             "structured_call_fusage_overrides_inline_nonempty");
    ExpectExactLiveGccParity(make_call_body({}), void_fn, o2,
                             "structured_call_fusage_overrides_inline_empty");
  }
}

TEST_F(ExpandFunctionEndModelDifferentialTest,
       AdversarialRound1ImplicitCallFusageMint64RegisterParmsSaveExprRnamesAndDupVolatile) {
  const CompilationProfile o0{.optimize_level = 0, .c_flags = {"-O0", "-mips1"}};
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const CompilationProfile o0_mint64{.optimize_level = 0, .c_flags = {"-O0", "-mips3", "-mint64"}};
  const CompilationProfile o2_mint64_reg{
      .optimize_level = 2, .c_flags = {"-O2", "-mips3", "-mint64", "-freg-struct-return"}};
  const CompilationProfile o0_rnames{.optimize_level = 0, .c_flags = {"-O0", "-mips1", "-mrnames"}};

  // 1. Implicit `CALL_INSN` (`has_explicit_call_fusage == false`) reaching-def reconstruction.
  {
    const FunctionDeclaration void_fn = MakeFn(CType::Void());
    RtlControlFlowGraph body;
    body.pass = RtlPassKind::kRtl;
    body.sideband.max_regno = 73;
    RtlBasicBlock blk;
    blk.id = 0;
    blk.AddPatternOnly("(set (reg:SI 4 a0) (const_int 7))");
    blk.AddPatternOnly("(set (reg:SI 5 a1) (const_int 9))");
    blk.AddPatternOnly("(set (reg:DF 44 $f12) (const_double:DF (cc0) 0 0))");
    blk.AddPatternOnly("(call (mem:QI (symbol_ref:SI (\"callee\"))) (const_int 16))");
    body.rpo_blocks.push_back(std::move(blk));
    ExpectExactLiveGccParity(body, void_fn, o2, "implicit_call_fusage_multi_arg_and_df");
  }

  // 2. `-mint64`: `int` = 64-bit `DImode`, `struct { int a; int b; }` = 16B `BLKmode`,
  //    and `-O0` `s8` parameter promotes to `DImode`.
  {
    const CType pair_int = MakeRecord("PairIntMint64", {{.name = "a", .type = CType::S32()},
                                                        {.name = "b", .type = CType::S32()}});
    const RtlControlFlowGraph empty_body = MakeEmptyBodyCfg(73);
    ExpectExactLiveGccParity(empty_body, MakeFn(pair_int, {{CType::S8(), "c"}}), o0_mint64,
                             "mint64_pair_int_and_s8_o0");
    ExpectExactLiveGccParity(empty_body, MakeFn(pair_int), o2_mint64_reg,
                             "mint64_pair_int_blk_reg_return");
  }

  // 3. `CParameter::is_register` + `save_expr_regnos` live GCC parity.
  {
    RtlControlFlowGraph body = MakeSingleBlockBodyCfg(
        {"(set (reg:SI 73) (const_int 1))", "(set (reg:SI 74) (const_int 2))",
         "(set (reg:SI 75) (const_int 3))"},
        /*has_label=*/false, /*has_trailing_barrier=*/false, /*max_regno=*/76);
    const FunctionDeclaration reg_fn =
        MakeFn(CType::Void(), {{CType::S32(), "x", /*is_register=*/true}});
    const std::vector<int> se_regs = {74, 75};
    hooks->ApplyCompilationProfile(o0);
    const RtlControlFlowGraph live_post =
        hooks->RunExpandFunctionEnd(*ctx, body, reg_fn, se_regs, 1);
    const ExpandFunctionEndPassResult model_res =
        RunExpandFunctionEndPass(body, reg_fn, o0, se_regs, 1);
    ASSERT_TRUE(model_res.ok) << model_res.error_detail;
    const RtlCfgPassComparison cmp = model_res.post_cfg.CompareAgainst(live_post);
    EXPECT_TRUE(cmp.MatchesExactly()) << cmp.mismatch_detail;
  }

  // 4. `-mrnames`: `$s0` is pinned (0 pseudos) under `-mrnames` and unpinned (1 pseudo) without.
  {
    std::vector<std::unique_ptr<CStatement>> stmts;
    stmts.push_back(std::make_unique<VariableDeclarationStatement>(
        CType::S32(), "r_s0", /*initializer=*/nullptr, /*array_size=*/std::nullopt,
        /*register_annotation=*/std::string("$s0")));
    const FunctionDeclaration fn(CType::Void(), "harness_func", {},
                                 std::make_unique<CompoundStatement>(std::move(stmts)));
    const RtlControlFlowGraph empty_body = MakeEmptyBodyCfg(kMipsFirstUserPseudoRegister);
    ExpectExactLiveGccParity(empty_body, fn, o0_rnames, "rnames_dollar_s0_pinned");
    ExpectExactLiveGccParity(empty_body, fn, o0, "non_rnames_dollar_s0_unpinned");
  }

  // 5. Duplicate field name with `volatile` on the second occurrence propagates volatile.
  {
    CType vol_s32 = CType::S32();
    vol_s32.is_volatile = true;
    const CType dup_vol =
        MakeRecord("DupVol", {{.name = "x", .type = CType::S32()}, {.name = "x", .type = vol_s32}});
    const RtlControlFlowGraph empty_body = MakeEmptyBodyCfg(kMipsFirstUserPseudoRegister);
    ExpectExactLiveGccParity(empty_body, MakeFn(CType::Void(), {{dup_vol, "p"}}), o2,
                             "dup_field_second_volatile");
  }
}

TEST_F(ExpandFunctionEndModelDifferentialTest,
       AdversarialRound2SaveExprUnmentionedGapAndVirtualRegParity) {
  const CompilationProfile o0_m1{.optimize_level = 0, .c_flags = {"-O0", "-mips1"}};
  const CompilationProfile o0_m3{.optimize_level = 0, .c_flags = {"-O0", "-mips3"}};
  const CompilationProfile o0_m3_l64{.optimize_level = 0, .c_flags = {"-O0", "-mips3", "-mlong64"}};
  const FunctionDeclaration void_fn = MakeFn(CType::Void(), {});

  auto expect_save_expr_parity =
      [&](const RtlControlFlowGraph& body, const CompilationProfile& prof,
          const std::vector<int>& se_regs, size_t birth_idx, std::string_view label) {
        hooks->ApplyCompilationProfile(prof);
        const RtlControlFlowGraph live_post =
            hooks->RunExpandFunctionEnd(body, void_fn, se_regs, birth_idx);
        const ExpandFunctionEndPassResult model_res =
            RunExpandFunctionEndPass(body, void_fn, prof, se_regs, birth_idx);
        ASSERT_TRUE(model_res.ok) << label << ": " << model_res.error_detail;
        const RtlCfgPassComparison cmp = model_res.post_cfg.CompareAgainst(live_post);
        EXPECT_TRUE(cmp.MatchesExactly()) << label << ": " << cmp.mismatch_detail;
      };

  // 1. Unmentioned pseudo `75` below `sideband.max_regno = 80` defaults to `SImode`,
  //    while out-of-range `99` (`>= max_regno`) is skipped identically on both sides.
  {
    const RtlControlFlowGraph empty_body = MakeEmptyBodyCfg(/*max_regno=*/80);
    expect_save_expr_parity(empty_body, o0_m1, {75, 99}, /*birth_idx=*/0,
                            "unmentioned_si_and_oob_99");
  }

  // 2. Unmentioned gap pseudo `75` before mentioned `(reg:DI 76)` inherits `DImode`
  //    from `GccContext::EnsurePseudoRegsUpTo(76, kDiMode)`.
  {
    const RtlControlFlowGraph body =
        MakeSingleBlockBodyCfg({"(set (reg:DI 76) (const_int 1))"}, /*has_label=*/false,
                               /*has_trailing_barrier=*/false, /*max_regno=*/77);
    expect_save_expr_parity(body, o0_m3, {75}, /*birth_idx=*/0, "unmentioned_di_gap_75");
  }

  // 3. Virtual register `68` (`virtual_incoming_args_rtx`) emits `Pmode` (`SI` on 32-bit,
  //    `DI` on `-mlong64`).
  {
    const RtlControlFlowGraph empty_body = MakeEmptyBodyCfg(kMipsFirstUserPseudoRegister);
    expect_save_expr_parity(empty_body, o0_m1, {68}, /*birth_idx=*/0, "virtual_reg_68_o0_m1");
    expect_save_expr_parity(empty_body, o0_m3_l64, {68}, /*birth_idx=*/0,
                            "virtual_reg_68_o0_m3_l64");
  }
}

// =============================================================================
// Full Shared Corpus Differential Parity Sweep (4,928 Cases, 32 Shards)
// =============================================================================

// Derives a realistic pre-`expand_function_end` `(body_cfg, func_decl)` pair
// from a real compiled `.00.rtl` (`kInstantiateVirtualRegs.pre_state`) CFG.
std::pair<RtlControlFlowGraph, FunctionDeclaration> DeriveBodyAndDeclFromPostExpandCfg(
    const RtlControlFlowGraph& post_cfg, const CompilationProfile& profile) {
  const ExpandFunctionEndTargetConfig cfg = ExpandFunctionEndTargetConfig::FromProfile(profile);
  const RtlMachineMode pmode = cfg.Pmode();

  bool returns_struct = false;
  if (!post_cfg.rpo_blocks.empty()) {
    const RtlBasicBlock& last = post_cfg.rpo_blocks.back();
    if (last.instructions.size() == 2) {
      auto p0 = ParsePatternAndNotes(last.instructions[0]);
      auto p1 = ParsePatternAndNotes(last.instructions[1]);
      if (p0.ok() && p1.ok() && p0->reg_notes.empty() && p1->reg_notes.empty() &&
          p0->pattern.IsSet() && p0->pattern.SetDest().op == RtlOp::kReg &&
          p0->pattern.SetDest().int_val == 2 && p0->pattern.SetDest().mode == pmode &&
          p0->pattern.SetDest().flags.integrated && p0->pattern.SetSrc().op == RtlOp::kReg &&
          p0->pattern.SetSrc().int_val == kMipsFirstUserPseudoRegister &&
          p0->pattern.SetSrc().mode == pmode && p1->pattern.op == RtlOp::kUse &&
          !p1->pattern.children.empty() && p1->pattern.children[0].op == RtlOp::kReg &&
          p1->pattern.children[0].int_val == 2 && p1->pattern.children[0].mode == pmode &&
          p1->pattern.children[0].flags.integrated) {
        returns_struct = true;
      }
    }
  }

  RtlControlFlowGraph body = post_cfg;
  int extra_o0_s8_params = 0;

  if (!body.rpo_blocks.empty()) {
    const size_t last_idx = body.rpo_blocks.size() - 1;
    // Detect whether any earlier block references `last_idx` via tablejump or conditional jump.
    bool must_retain_end_label = false;
    for (size_t b = 0; b < last_idx; ++b) {
      const RtlBasicBlock& blk = body.rpo_blocks[b];
      for (size_t t : blk.addr_vec_targets) {
        if (t == last_idx) {
          must_retain_end_label = true;
          break;
        }
      }
      if (!blk.instructions.empty() && blk.successors.size() >= 2) {
        for (size_t s : blk.successors) {
          if (s == last_idx) {
            must_retain_end_label = true;
            break;
          }
        }
      }
    }

    if (cfg.obey_regdecls && last_idx >= 1) {
      RtlBasicBlock& prev = body.rpo_blocks[last_idx - 1];
      if (!prev.has_trailing_barrier && !prev.instructions.empty()) {
        std::vector<int> use_regnos;
        for (size_t k = prev.instructions.size(); k > 0; --k) {
          auto pn = ParsePatternAndNotes(prev.instructions[k - 1]);
          if (!pn.ok() || !pn->reg_notes.empty() || pn->pattern.op != RtlOp::kUse ||
              pn->pattern.children.size() != 1 || pn->pattern.children[0].op != RtlOp::kReg ||
              pn->pattern.children[0].IsArgPointerReg()) {
            break;
          }
          use_regnos.push_back(static_cast<int>(pn->pattern.children[0].int_val));
        }
        std::reverse(use_regnos.begin(), use_regnos.end());
        size_t match_len = 0;
        for (size_t start = 0; start < use_regnos.size(); ++start) {
          bool ok_seq = true;
          for (size_t j = start; j < use_regnos.size(); ++j) {
            if (use_regnos[j] != kMipsFirstUserPseudoRegister + static_cast<int>(j - start)) {
              ok_seq = false;
              break;
            }
          }
          if (ok_seq) {
            match_len = use_regnos.size() - start;
            break;
          }
        }
        const size_t min_k = returns_struct ? 1u : 0u;
        if (match_len >= min_k && match_len > 0) {
          extra_o0_s8_params = static_cast<int>(match_len - min_k);
          for (size_t p = 0; p < match_len; ++p) {
            prev.instructions.pop_back();
            if (!prev.rtl_insns.empty()) {
              prev.rtl_insns.pop_back();
            }
          }
          must_retain_end_label = false;
        }
      }
    }

    if (must_retain_end_label) {
      if (returns_struct) {
        body.rpo_blocks[last_idx].instructions.clear();
        body.rpo_blocks[last_idx].rtl_insns.clear();
      }
    } else if (body.rpo_blocks.size() == 1) {
      body.rpo_blocks[0].has_label = false;
      body.rpo_blocks[0].instructions.clear();
      body.rpo_blocks[0].rtl_insns.clear();
    } else {
      body.rpo_blocks.pop_back();
      for (RtlBasicBlock& blk : body.rpo_blocks) {
        blk.successors.erase(std::remove_if(blk.successors.begin(), blk.successors.end(),
                                            [&](size_t s) { return s >= body.rpo_blocks.size(); }),
                             blk.successors.end());
      }
    }
    for (RtlBasicBlock& blk : body.rpo_blocks) {
      blk.predecessors.clear();
    }
    for (size_t b = 0; b < body.rpo_blocks.size(); ++b) {
      for (size_t s : body.rpo_blocks[b].successors) {
        if (s < body.rpo_blocks.size()) {
          body.rpo_blocks[s].predecessors.push_back(b);
        }
      }
    }
  }

  CType ret_type = CType::Void();
  if (returns_struct) {
    ret_type = MakeRecord("__ret_agg", {{.name = "f0", .type = CType::S32()},
                                        {.name = "f1", .type = CType::S32()},
                                        {.name = "f2", .type = CType::S32()},
                                        {.name = "f3", .type = CType::S32()},
                                        {.name = "f4", .type = CType::S32()}});
  }
  std::vector<CParameter> params;
  params.reserve(static_cast<size_t>(extra_o0_s8_params));
  for (int i = 0; i < extra_o0_s8_params; ++i) {
    params.push_back(CParameter{CType::S8(), absl::StrCat("p", i)});
  }
  return {std::move(body), MakeFn(std::move(ret_type), std::move(params))};
}

class ExpandFunctionEndModelCorpusParityTest
    : public ExpandFunctionEndModelDifferentialTest,
      public ::testing::WithParamInterface<RoundTripTestCase> {};

TEST_P(ExpandFunctionEndModelCorpusParityTest, MatchesLiveGccExpandFunctionEndBitForBit) {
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

  auto [body_cfg, func_decl] = DeriveBodyAndDeclFromPostExpandCfg(snap->pre_state, profile);
  ExpectExactLiveGccParity(body_cfg, func_decl, profile, tc.test_name);
}

INSTANTIATE_TEST_SUITE_P(AllSharedCorpusCases, ExpandFunctionEndModelCorpusParityTest,
                         ::testing::ValuesIn(GetSharedRoundTripTestCases()),
                         [](const ::testing::TestParamInfo<RoundTripTestCase>& info) {
                           return info.param.test_name;
                         });

}  // namespace
}  // namespace rom_nom_nom::lifter::expand_function_end_model
