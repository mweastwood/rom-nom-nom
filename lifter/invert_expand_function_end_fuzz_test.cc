#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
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
#include "core/c_ast.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "gcc_harness/function_hooks.h"
#include "gcc_harness/gcc_context.h"
#include "gcc_harness/right_inverse_verifier.h"
#include "gcc_harness/subfunction_inverse_provider.h"
#include "gtest/gtest.h"
#include "lifter/expand_function_end_model.h"
#include "lifter/invert_expand_function_end.h"
#include "lifter/pipeline_search.h"

namespace rom_nom_nom::lifter {
namespace {

using ::rom_nom_nom::gcc_harness::ExpandFunctionEndInput;
using ::rom_nom_nom::gcc_harness::FunctionHooks;
using ::rom_nom_nom::gcc_harness::GccContext;
using ::rom_nom_nom::gcc_harness::RightInverseResult;
using ::rom_nom_nom::gcc_harness::RightInverseVerifier;
using ::rom_nom_nom::gcc_harness::SubfunctionInverseProvider;
using ::rom_nom_nom::lifter::expand_function_end_model::AggregateValueP;
using ::rom_nom_nom::lifter::expand_function_end_model::AssignParmsPseudoSlot;
using ::rom_nom_nom::lifter::expand_function_end_model::ComputeAssignParmsObeyRegdeclsSlots;
using ::rom_nom_nom::lifter::expand_function_end_model::ExpandFunctionEndPassResult;
using ::rom_nom_nom::lifter::expand_function_end_model::ExpandFunctionEndReplayResult;
using ::rom_nom_nom::lifter::expand_function_end_model::ExpandFunctionEndTargetConfig;
using ::rom_nom_nom::lifter::expand_function_end_model::RunExpandFunctionEndPass;
using ::rom_nom_nom::lifter::expand_function_end_model::VerifyExpandFunctionEndReplay;

constexpr int kNumFuzzSeeds = 1000;
constexpr uint64_t kEfeFuzzSalt = 0x55D2F0221055ULL;

constexpr uint8_t kExpandFunctionEndChoiceNamespace = 0xD2;
constexpr uint8_t kChoiceKindRetainEndLabel = 1;
constexpr uint8_t kChoiceKindObeyUseCount = 2;

class FuzzExpandFunctionEndProvider final : public SubfunctionInverseProvider {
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

class FixedPreimageExpandFunctionEndProvider final : public SubfunctionInverseProvider {
 public:
  FixedPreimageExpandFunctionEndProvider(RtlControlFlowGraph body_cfg,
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

RtlExpr MustParseExpr(std::string_view sexpr) {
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

// =============================================================================
// 1. 21-Profile Matrix, Return-Type & Param-List Catalogs, 13 CFG/Body Shapes
// =============================================================================

struct ProfileSpec {
  std::string_view label;
  CompilationProfile profile;
};

const std::vector<ProfileSpec>& GetFuzzCompilerProfiles() {
  static const auto* const k_profiles = new std::vector<ProfileSpec>{
      {"O0_mips1", {.optimize_level = 0, .c_flags = {"-O0", "-mips1"}}},
      {"O1_mips1", {.optimize_level = 1, .c_flags = {"-O1", "-mips1"}}},
      {"O2_mips1", {.optimize_level = 2, .c_flags = {"-O2", "-mips1"}}},
      {"O3_mips2", {.optimize_level = 3, .c_flags = {"-O3", "-mips2"}}},
      {"O0_mips3", {.optimize_level = 0, .c_flags = {"-O0", "-mips3"}}},
      {"O2_mips3", {.optimize_level = 2, .c_flags = {"-O2", "-mips3"}}},
      {"O0_mips3_mlong64", {.optimize_level = 0, .c_flags = {"-O0", "-mips3", "-mlong64"}}},
      {"O2_mips3_mlong64", {.optimize_level = 2, .c_flags = {"-O2", "-mips3", "-mlong64"}}},
      {"O0_mips3_mel", {.optimize_level = 0, .c_flags = {"-O0", "-mips3", "-mel"}}},
      {"O2_mips3_mel", {.optimize_level = 2, .c_flags = {"-O2", "-mips3", "-mel"}}},
      {"O2_mips1_msoft_float", {.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-msoft-float"}}},
      {"O2_mips3_msingle_float",
       {.optimize_level = 2, .c_flags = {"-O2", "-mips3", "-msingle-float"}}},
      {"O0_mips1_reg_struct_ret",
       {.optimize_level = 0, .c_flags = {"-O0", "-mips1", "-freg-struct-return"}}},
      {"O2_mips1_reg_struct_ret",
       {.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-freg-struct-return"}}},
      {"O2_mips3_reg_struct_ret",
       {.optimize_level = 2, .c_flags = {"-O2", "-mips3", "-freg-struct-return"}}},
      {"O2_mips1_pcc_struct_ret",
       {.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-fpcc-struct-return"}}},
      {"O0_mips1_no_pcc_struct_ret",
       {.optimize_level = 0, .c_flags = {"-O0", "-mips1", "-fno-pcc-struct-return"}}},
      {"O2_mips1_no_reg_struct_ret",
       {.optimize_level = 2,
        .c_flags = {"-O2", "-mips1", "-freg-struct-return", "-fno-reg-struct-return"}}},
      {"O0_mips1_pack_reg_struct",
       {.optimize_level = 0, .c_flags = {"-O0", "-mips1", "-fpack-struct", "-freg-struct-return"}}},
      {"O2_mips1_nopack_uchar",
       {.optimize_level = 2,
        .c_flags = {"-O2", "-mips1", "-fpack-struct", "-fno-pack-struct", "-funsigned-char"}}},
      {"O0_mips2_uchar_float_store",
       {.optimize_level = 0, .c_flags = {"-O0", "-mips2", "-funsigned-char", "-ffloat-store"}}},
  };
  return *k_profiles;
}

enum class RetTypeCategory : int {
  kVoid = 0,
  kScalarInt = 1,
  kFloat = 2,
  kPointer = 3,
  kStruct = 4,
  kUnion = 5,
  kBitfield = 6,
  kPackedStruct = 7,
  kNestedAggregate = 8,
  kArrayFieldStruct = 9,
};

struct ReturnTypeSpec {
  std::string_view label;
  RetTypeCategory category;
  CType type;
};

const std::vector<ReturnTypeSpec>& GetFuzzReturnTypes() {
  static const auto* const k_types = []() {
    CType arr2 = CType::S8();
    arr2.array_dimensions = {2};
    CType arr3 = CType::S8();
    arr3.array_dimensions = {3};
    CType arr4 = CType::S8();
    arr4.array_dimensions = {4};

    const CType unal_union =
        MakeRecord("FzUnalU", {{.name = "a", .type = arr2}}, /*is_union=*/true);
    const CType unal_struct = MakeRecord(
        "FzUnalS", {{.name = "a", .type = CType::S8()}, {.name = "b", .type = CType::S8()}});

    auto* v = new std::vector<ReturnTypeSpec>{
        {"void", RetTypeCategory::kVoid, CType::Void()},
        {"s8", RetTypeCategory::kScalarInt, CType::S8()},
        {"u8", RetTypeCategory::kScalarInt, CType::U8()},
        {"s16", RetTypeCategory::kScalarInt, CType::S16()},
        {"u16", RetTypeCategory::kScalarInt, CType::U16()},
        {"s32", RetTypeCategory::kScalarInt, CType::S32()},
        {"u32", RetTypeCategory::kScalarInt, CType::U32()},
        {"s64", RetTypeCategory::kScalarInt, CType::S64()},
        {"u64", RetTypeCategory::kScalarInt, CType::U64()},
        {"f32", RetTypeCategory::kFloat, CType::F32()},
        {"f64", RetTypeCategory::kFloat, CType::F64()},
        {"ptr_s32", RetTypeCategory::kPointer, CType::S32().MakePointer()},
        {"struct_1b", RetTypeCategory::kStruct,
         MakeRecord("FzS1", {{.name = "a", .type = CType::S8()}})},
        {"struct_2b_unal", RetTypeCategory::kStruct,
         MakeRecord("FzS2U",
                    {{.name = "a", .type = CType::S8()}, {.name = "b", .type = CType::S8()}})},
        {"struct_3b_arr", RetTypeCategory::kArrayFieldStruct,
         MakeRecord("FzS3Arr", {{.name = "bytes", .type = arr3}})},
        {"struct_4b_s32", RetTypeCategory::kStruct,
         MakeRecord("FzS4", {{.name = "w", .type = CType::S32()}})},
        {"struct_8b_s64", RetTypeCategory::kStruct,
         MakeRecord("FzS8", {{.name = "q", .type = CType::S64()}})},
        {"struct_12b", RetTypeCategory::kStruct,
         MakeRecord("FzS12", {{.name = "a", .type = CType::S32()},
                              {.name = "b", .type = CType::S32()},
                              {.name = "c", .type = CType::S32()}})},
        {"struct_20b", RetTypeCategory::kStruct,
         MakeRecord("FzS20", {{.name = "f0", .type = CType::S32()},
                              {.name = "f1", .type = CType::S32()},
                              {.name = "f2", .type = CType::S32()},
                              {.name = "f3", .type = CType::S32()},
                              {.name = "f4", .type = CType::S32()}})},
        {"union_4b_arr", RetTypeCategory::kUnion,
         MakeRecord("FzU4", {{.name = "a", .type = arr4}, {.name = "x", .type = CType::S32()}},
                    /*is_union=*/true)},
        {"union_8b_s64", RetTypeCategory::kUnion,
         MakeRecord("FzU8",
                    {{.name = "q", .type = CType::S64()}, {.name = "d", .type = CType::F64()}},
                    /*is_union=*/true)},
        {"bf_named_1", RetTypeCategory::kBitfield,
         MakeRecord("FzBf1", {{.name = "a", .type = CType::S32(), .bitfield_width = 1}})},
        {"bf_zero_after_word", RetTypeCategory::kBitfield,
         MakeRecord("FzBfZ", {{.name = "a", .type = CType::S32()},
                              {.name = "", .type = CType::S32(), .bitfield_width = 0}})},
        {"bf_span_20_20", RetTypeCategory::kBitfield,
         MakeRecord("FzBfSpan", {{.name = "a", .type = CType::S32(), .bitfield_width = 20},
                                 {.name = "b", .type = CType::S32(), .bitfield_width = 20}})},
        {"packed_struct_4b", RetTypeCategory::kPackedStruct,
         MakeRecord("FzPack4", {{.name = "a", .type = CType::S32()}}, /*is_union=*/false,
                    /*is_packed=*/true)},
        {"packed_struct_5b", RetTypeCategory::kPackedStruct,
         MakeRecord("FzPack5",
                    {{.name = "a", .type = CType::S8()}, {.name = "b", .type = CType::S32()}},
                    /*is_union=*/false, /*is_packed=*/true)},
        {"nested_union_with_union", RetTypeCategory::kNestedAggregate,
         MakeRecord("FzNestUU",
                    {{.name = "u", .type = unal_union}, {.name = "x", .type = CType::S32()}},
                    /*is_union=*/true)},
        {"nested_union_with_struct", RetTypeCategory::kNestedAggregate,
         MakeRecord("FzNestUS",
                    {{.name = "s", .type = unal_struct}, {.name = "x", .type = CType::S32()}},
                    /*is_union=*/true)},
    };
    return v;
  }();
  return *k_types;
}

enum class ParamPatternKind : int {
  kEmpty = 0,
  kLoneVoid = 1,
  kSubwordMix = 2,
  kSmallBlk1To3 = 3,
  kWideScalarFpPtr = 4,
  kOver4ParamsWithStack = 5,
  kSmallBlkPlusSubword = 6,
  kS64AlignPlusBlk2 = 7,
  kArrayAndFnDecay = 8,
  kVolatileStructAndVariadic = 9,
};

constexpr int kNumParamPatterns = 10;

std::pair<std::vector<CParameter>, bool> BuildParamList(ParamPatternKind kind,
                                                        std::mt19937_64* rng) {
  const CType blk1 = MakeRecord("FzPBlk1", {{.name = "a", .type = CType::S8()}});
  const CType blk2 = MakeRecord(
      "FzPBlk2", {{.name = "a", .type = CType::S8()}, {.name = "b", .type = CType::S8()}});
  const CType blk3 = MakeRecord("FzPBlk3", {{.name = "a", .type = CType::S8()},
                                            {.name = "b", .type = CType::S8()},
                                            {.name = "c", .type = CType::S8()}});
  const CType blk4 = MakeRecord("FzPBlk4", {{.name = "a", .type = CType::S8()},
                                            {.name = "b", .type = CType::S8()},
                                            {.name = "c", .type = CType::S8()},
                                            {.name = "d", .type = CType::S8()}});

  switch (kind) {
    case ParamPatternKind::kEmpty:
      return {{}, false};
    case ParamPatternKind::kLoneVoid:
      return {{{CType::Void(), ""}}, false};
    case ParamPatternKind::kSubwordMix:
      return {{{CType::S8(), "a"}, {CType::U8(), "b"}, {CType::S16(), "c"}, {CType::U16(), "d"}},
              false};
    case ParamPatternKind::kSmallBlk1To3: {
      const uint64_t r = (*rng)() % 3;
      if (r == 0) {
        return {{{blk1, "b1"}, {blk2, "b2"}}, false};
      }
      if (r == 1) {
        return {{{blk3, "b3"}}, false};
      }
      return {{{blk2, "b2"}, {blk3, "b3"}, {blk4, "b4"}}, false};
    }
    case ParamPatternKind::kWideScalarFpPtr:
      return {{{CType::S64(), "w64"},
               {CType::F32(), "f"},
               {CType::F64(), "d"},
               {CType::S32().MakePointer(), "p"}},
              false};
    case ParamPatternKind::kOver4ParamsWithStack:
      return {{{CType::S32(), "p0"},
               {CType::S8(), "p1"},
               {CType::S32().MakePointer(), "p2"},
               {CType::U16(), "p3"},
               {CType::S8(), "p4_stack"},
               {blk2, "p5_stack_blk2"},
               {CType::U8(), "p6_stack"}},
              false};
    case ParamPatternKind::kSmallBlkPlusSubword:
      return {{{CType::S8(), "c"}, {blk3, "s3"}, {CType::U16(), "h"}}, false};
    case ParamPatternKind::kS64AlignPlusBlk2:
      return {{{CType::S32(), "a"}, {CType::S64(), "b"}, {blk2, "s2"}, {CType::S16(), "h"}}, false};
    case ParamPatternKind::kArrayAndFnDecay: {
      CType arr4 = CType::S8();
      arr4.array_dimensions = {4};
      CType fn_t = CType::Function(CType::S32(), {CType::S32()});
      return {{{arr4, "arr"}, {fn_t, "cb"}, {CType::S8(), "tag"}}, false};
    }
    case ParamPatternKind::kVolatileStructAndVariadic: {
      CType vol_s32 = CType::S32();
      vol_s32.is_volatile = true;
      const CType s_vol = MakeRecord("FzPVolS", {{.name = "x", .type = vol_s32}});
      const bool is_var = (((*rng)() & 1U) == 0U);
      return {{{s_vol, "vs"}, {CType::S8(), "c"}}, is_var};
    }
  }
  return {{}, false};
}

enum class EfeBodyShapeKind : int {
  kEmptyBody = 0,
  kStraightLineFallthrough = 1,
  kEarlyReturn = 2,
  kMultipleReturns = 3,
  kCoalescedEndLabel = 4,
  kCondBranchToEnd = 5,
  kTrailingDoWhileFallthrough = 6,
  kSwitchTableJumpToEnd = 7,
  kTrailingWhileLoopEndNote = 8,
  kUnreachableAfterBarrier = 9,
  kCallsFusageAndRegNotes = 10,
  kStickyReg72FlagsAndAmbiguousUses = 11,
  kRegisterBodyLocalsAndMixedCfg = 12,
};

constexpr int kNumBodyShapes = 13;

std::string_view BodyShapeName(EfeBodyShapeKind kind) {
  switch (kind) {
    case EfeBodyShapeKind::kEmptyBody:
      return "EmptyBody";
    case EfeBodyShapeKind::kStraightLineFallthrough:
      return "StraightLine";
    case EfeBodyShapeKind::kEarlyReturn:
      return "EarlyReturn";
    case EfeBodyShapeKind::kMultipleReturns:
      return "MultipleReturns";
    case EfeBodyShapeKind::kCoalescedEndLabel:
      return "CoalescedEndLabel";
    case EfeBodyShapeKind::kCondBranchToEnd:
      return "CondBranchToEnd";
    case EfeBodyShapeKind::kTrailingDoWhileFallthrough:
      return "TrailingDoWhile";
    case EfeBodyShapeKind::kSwitchTableJumpToEnd:
      return "SwitchTableJumpToEnd";
    case EfeBodyShapeKind::kTrailingWhileLoopEndNote:
      return "TrailingWhileLoopEnd";
    case EfeBodyShapeKind::kUnreachableAfterBarrier:
      return "UnreachableBarrier";
    case EfeBodyShapeKind::kCallsFusageAndRegNotes:
      return "CallsFusageRegNotes";
    case EfeBodyShapeKind::kStickyReg72FlagsAndAmbiguousUses:
      return "StickyReg72AndAmbigUses";
    case EfeBodyShapeKind::kRegisterBodyLocalsAndMixedCfg:
      return "RegisterBodyLocals";
  }
  return "Unknown";
}

struct GeneratedEfeFuzzCase {
  int seed = 0;
  size_t profile_idx = 0;
  std::string profile_label;
  CompilationProfile profile;
  size_t ret_type_idx = 0;
  RetTypeCategory ret_category = RetTypeCategory::kVoid;
  ParamPatternKind param_kind = ParamPatternKind::kEmpty;
  EfeBodyShapeKind shape = EfeBodyShapeKind::kEmptyBody;
  std::string source_label;
  RtlControlFlowGraph body_cfg;
  FunctionDeclaration func_decl =
      FunctionDeclaration(CType::Void(), "fuzz_fn", {}, std::make_unique<CompoundStatement>());

  GeneratedEfeFuzzCase Clone() const {
    GeneratedEfeFuzzCase copy;
    copy.seed = seed;
    copy.profile_idx = profile_idx;
    copy.profile_label = profile_label;
    copy.profile = profile;
    copy.ret_type_idx = ret_type_idx;
    copy.ret_category = ret_category;
    copy.param_kind = param_kind;
    copy.shape = shape;
    copy.source_label = source_label;
    copy.body_cfg = body_cfg;
    copy.func_decl = func_decl.Clone();
    return copy;
  }
};

bool HasFlag(const CompilationProfile& profile, std::string_view flag) {
  for (const std::string& f : profile.c_flags) {
    if (f == flag) {
      return true;
    }
  }
  return false;
}

std::string ReturnSetupPatternForScalar(const CType& ret_type,
                                        const ExpandFunctionEndTargetConfig& cfg,
                                        const CompilationProfile& profile, int src_reg) {
  const bool soft_float = HasFlag(profile, "-msoft-float");
  const bool single_float = HasFlag(profile, "-msingle-float");
  if (ret_type.pointer_depth > 0) {
    const char* m = (cfg.Pmode() == RtlMachineMode::kDi) ? "DI" : "SI";
    return absl::StrFormat("(set (reg/i:%s 2 v0) (reg:%s %d))", m, m, src_reg);
  }
  if (ret_type.name == "f32") {
    const char* reg_s = soft_float ? "2 v0" : "32 $f0";
    return absl::StrFormat("(set (reg/i:SF %s) (reg:SF %d))", reg_s, src_reg);
  }
  if (ret_type.name == "f64") {
    const char* reg_s = (soft_float || single_float) ? "2 v0" : "32 $f0";
    return absl::StrFormat("(set (reg/i:DF %s) (reg:DF %d))", reg_s, src_reg);
  }
  if (ret_type.name == "s64" || ret_type.name == "u64") {
    return absl::StrFormat("(set (reg/i:DI 2 v0) (reg:DI %d))", src_reg);
  }
  if (ret_type.name == "s8" || ret_type.name == "u8") {
    return absl::StrFormat("(set (reg/i:QI 2 v0) (const_int 7))");
  }
  if (ret_type.name == "s16" || ret_type.name == "u16") {
    return absl::StrFormat("(set (reg/i:HI 2 v0) (const_int 9))");
  }
  if (ret_type.name == "s32" || ret_type.name == "u32") {
    return absl::StrFormat("(set (reg/i:SI 2 v0) (reg:SI %d))", src_reg);
  }
  return "";
}

std::string ReturnUsePatternForScalar(const CType& ret_type,
                                      const ExpandFunctionEndTargetConfig& cfg,
                                      const CompilationProfile& profile) {
  const bool soft_float = HasFlag(profile, "-msoft-float");
  const bool single_float = HasFlag(profile, "-msingle-float");
  if (ret_type.pointer_depth > 0) {
    const char* m = (cfg.Pmode() == RtlMachineMode::kDi) ? "DI" : "SI";
    return absl::StrFormat("(use (reg/i:%s 2 v0))", m);
  }
  if (ret_type.name == "f32") {
    return soft_float ? "(use (reg/i:SF 2 v0))" : "(use (reg/i:SF 32 $f0))";
  }
  if (ret_type.name == "f64") {
    return (soft_float || single_float) ? "(use (reg/i:DF 2 v0))" : "(use (reg/i:DF 32 $f0))";
  }
  if (ret_type.name == "s64" || ret_type.name == "u64") {
    return "(use (reg/i:DI 2 v0))";
  }
  if (ret_type.name == "s8" || ret_type.name == "u8") {
    return "(use (reg/i:QI 2 v0))";
  }
  if (ret_type.name == "s16" || ret_type.name == "u16") {
    return "(use (reg/i:HI 2 v0))";
  }
  if (ret_type.name == "s32" || ret_type.name == "u32") {
    return "(use (reg/i:SI 2 v0))";
  }
  return "";
}

class ProceduralEfeBuilder {
 public:
  ProceduralEfeBuilder(std::mt19937_64* rng, GeneratedEfeFuzzCase* out)
      : rng_(rng),
        out_(out),
        cfg_(&out->body_cfg),
        tcfg_(ExpandFunctionEndTargetConfig::FromProfile(out->profile)) {
    cfg_->pass = RtlPassKind::kRtl;
  }

  uint64_t NextU64() { return (*rng_)(); }
  int PickRange(int lo, int hi) {
    return lo + static_cast<int>((*rng_)() % static_cast<uint64_t>(hi - lo + 1));
  }

  size_t AddBlock(bool has_label = false) {
    const size_t idx = cfg_->rpo_blocks.size();
    cfg_->rpo_blocks.emplace_back();
    cfg_->rpo_blocks.back().id = static_cast<uint32_t>(idx);
    cfg_->rpo_blocks.back().has_label = has_label;
    return idx;
  }

  const char* PmodeStr() const { return (tcfg_.Pmode() == RtlMachineMode::kDi) ? "DI" : "SI"; }

  void EmitOptionalStructRetInit(size_t b, bool returns_struct, std::string_view sticky = "") {
    if (!returns_struct) {
      return;
    }
    const char* pm = PmodeStr();
    if (sticky.empty()) {
      cfg_->rpo_blocks[b].AddPatternOnly(
          absl::StrFormat("(set (reg/v:%s 72) (reg:%s 4 a0))", pm, pm));
    } else {
      cfg_->rpo_blocks[b].AddPatternOnly(
          absl::StrFormat("(set (reg%s:%s 72) (reg:%s 4 a0))", sticky, pm, pm));
    }
  }

  void EmitOptionalScalarReturnValue(size_t b, bool returns_struct, const CType& ret_type,
                                     int src_reg) {
    if (returns_struct || ret_type.record_type != nullptr) {
      return;
    }
    const std::string setup = ReturnSetupPatternForScalar(ret_type, tcfg_, out_->profile, src_reg);
    const std::string use = ReturnUsePatternForScalar(ret_type, tcfg_, out_->profile);
    if (!setup.empty()) {
      cfg_->rpo_blocks[b].AddPatternOnly(setup);
      cfg_->rpo_blocks[b].AddPatternOnly(use);
    }
  }

  void Build(bool returns_struct, const CType& ret_type,
             const std::vector<AssignParmsPseudoSlot>& o0_slots) {
    // Keep body work pseudos cleanly above `assign_parms` slots so we don't accidentally
    // clobber reg 72's `Pmode` on `-mlong64` struct returns.
    const int base_work =
        std::max(76, kMipsFirstUserPseudoRegister + static_cast<int>(o0_slots.size()) + 1);
    const int r_cond = base_work;
    const int r_val = base_work + 1;
    const int r_ptr = base_work + 2;
    const int r_ret = base_work + 3;
    int max_regno = base_work + 4;

    switch (out_->shape) {
      case EfeBodyShapeKind::kEmptyBody: {
        // Alternate 0-block empty CFG vs 1 empty unlabeled block.
        if ((NextU64() & 1U) == 0U) {
          AddBlock(/*has_label=*/false);
        }
        max_regno = kMipsFirstUserPseudoRegister;
        break;
      }

      case EfeBodyShapeKind::kStraightLineFallthrough: {
        const size_t b0 = AddBlock();
        EmitOptionalStructRetInit(b0, returns_struct);
        cfg_->rpo_blocks[b0].AddPatternOnly(
            absl::StrFormat("(set (reg/f:%s %d) (reg:%s 4 a0))", PmodeStr(), r_ptr, PmodeStr()));
        cfg_->rpo_blocks[b0].AddPatternOnly(
            absl::StrFormat("(set (reg:SI %d) (const_int %d))", r_val, PickRange(1, 50)));
        EmitOptionalScalarReturnValue(b0, returns_struct, ret_type, r_ret);
        if ((NextU64() & 1U) == 0U) {
          cfg_->sideband.pointer_regnos.push_back(r_ptr);
        }
        break;
      }

      case EfeBodyShapeKind::kEarlyReturn: {
        const size_t b0 = AddBlock();
        const size_t b1 = AddBlock();
        const size_t b2 = AddBlock(/*has_label=*/true);
        EmitOptionalStructRetInit(b0, returns_struct);
        cfg_->rpo_blocks[b0].AddPatternOnly(
            absl::StrFormat("(set (pc) (if_then_else (eq (reg:SI %d) (const_int 0)) "
                            "(label_ref L0) (pc)))",
                            r_cond));
        cfg_->rpo_blocks[b0].successors = {b2, b1};

        EmitOptionalScalarReturnValue(b1, returns_struct, ret_type, r_ret);
        cfg_->rpo_blocks[b1].AddPatternOnly("(set (pc) (label_ref L99))");
        cfg_->rpo_blocks[b1].has_trailing_barrier = true;

        cfg_->rpo_blocks[b2].AddPatternOnly(
            absl::StrFormat("(set (reg:SI %d) (const_int 42))", r_val));
        EmitOptionalScalarReturnValue(b2, returns_struct, ret_type, r_ret);
        break;
      }

      case EfeBodyShapeKind::kMultipleReturns: {
        const size_t b0 = AddBlock();
        const size_t b1 = AddBlock();
        const size_t b2 = AddBlock(/*has_label=*/true);
        const size_t b3 = AddBlock();
        const size_t b4 = AddBlock(/*has_label=*/true);
        EmitOptionalStructRetInit(b0, returns_struct);
        cfg_->rpo_blocks[b0].AddPatternOnly(
            absl::StrFormat("(set (pc) (if_then_else (eq (reg:SI %d) (const_int 0)) "
                            "(label_ref L0) (pc)))",
                            r_cond));
        cfg_->rpo_blocks[b0].successors = {b2, b1};

        EmitOptionalScalarReturnValue(b1, returns_struct, ret_type, r_ret);
        cfg_->rpo_blocks[b1].AddPatternOnly("(set (pc) (label_ref L99))");
        cfg_->rpo_blocks[b1].has_trailing_barrier = true;

        cfg_->rpo_blocks[b2].AddPatternOnly(
            absl::StrFormat("(set (pc) (if_then_else (ne (reg:SI %d) (const_int 1)) "
                            "(label_ref L1) (pc)))",
                            r_val));
        cfg_->rpo_blocks[b2].successors = {b4, b3};

        EmitOptionalScalarReturnValue(b3, returns_struct, ret_type, r_ret);
        cfg_->rpo_blocks[b3].AddPatternOnly("(set (pc) (label_ref L99))");
        cfg_->rpo_blocks[b3].has_trailing_barrier = true;

        cfg_->rpo_blocks[b4].AddPatternOnly(
            absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (const_int 3)))", r_val, r_val));
        EmitOptionalScalarReturnValue(b4, returns_struct, ret_type, r_ret);
        break;
      }

      case EfeBodyShapeKind::kCoalescedEndLabel: {
        const size_t b0 = AddBlock();
        const size_t b1 = AddBlock();
        const size_t b2 = AddBlock(/*has_label=*/true);
        EmitOptionalStructRetInit(b0, returns_struct);
        cfg_->rpo_blocks[b0].AddPatternOnly(
            absl::StrFormat("(set (pc) (if_then_else (eq (reg:SI %d) (const_int 0)) "
                            "(label_ref L0) (pc)))",
                            r_cond));
        cfg_->rpo_blocks[b0].successors = {b2, b1};
        cfg_->rpo_blocks[b1].AddPatternOnly(
            absl::StrFormat("(set (reg:SI %d) (const_int 7))", r_val));
        cfg_->rpo_blocks[b1].successors = {b2};
        // `b2` is empty with `has_label = true` -> coalesces with `return_label` when `k == 0`!
        break;
      }

      case EfeBodyShapeKind::kCondBranchToEnd: {
        const size_t b0 = AddBlock();
        const size_t b1 = AddBlock();
        const size_t b2 = AddBlock(/*has_label=*/true);
        EmitOptionalStructRetInit(b0, returns_struct);
        cfg_->rpo_blocks[b0].AddPatternOnly(
            absl::StrFormat("(set (pc) (if_then_else (ne (reg:SI %d) (const_int 0)) "
                            "(label_ref L0) (pc)))",
                            r_cond));
        cfg_->rpo_blocks[b0].successors = {b2, b1};
        cfg_->rpo_blocks[b1].AddPatternOnly(
            absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (const_int 1)))", r_val, r_val));
        EmitOptionalScalarReturnValue(b1, returns_struct, ret_type, r_ret);
        cfg_->rpo_blocks[b1].successors = {b2};
        break;
      }

      case EfeBodyShapeKind::kTrailingDoWhileFallthrough: {
        const size_t b0 = AddBlock(/*has_label=*/false);
        const size_t b1 = AddBlock(/*has_label=*/true);
        EmitOptionalStructRetInit(b0, returns_struct);
        cfg_->rpo_blocks[b0].AddPatternOnly(
            absl::StrFormat("(set (reg:SI %d) (const_int 10))", r_cond));
        cfg_->rpo_blocks[b0].successors = {b1};
        cfg_->rpo_blocks[b1].AddPatternOnly(absl::StrFormat(
            "(set (reg:SI %d) (plus:SI (reg:SI %d) (const_int -1)))", r_cond, r_cond));
        cfg_->rpo_blocks[b1].AddPatternOnly(
            absl::StrFormat("(set (pc) (if_then_else (ne (reg:SI %d) (const_int 0)) "
                            "(label_ref L0) (pc)))",
                            r_cond));
        cfg_->rpo_blocks[b1].successors = {b1};
        break;
      }

      case EfeBodyShapeKind::kSwitchTableJumpToEnd: {
        const size_t b0 = AddBlock();
        const size_t b1 = AddBlock(/*has_label=*/true);
        const size_t b2 = AddBlock(/*has_label=*/true);
        const size_t b3 = AddBlock(/*has_label=*/true);
        // `stmt.c:expand_end_case` always uses a fresh compiler temp of mode `Pmode`
        // (`mips.md:5858-5904`) above `max_parm_reg` for `tablejump`.
        const int r_tbl = 96;
        max_regno = std::max(max_regno, r_tbl + 1);
        EmitOptionalStructRetInit(b0, returns_struct);
        cfg_->rpo_blocks[b0].AddPatternOnly(absl::StrFormat(
            "(parallel[ (set (pc) (reg:%s %d)) (use (label_ref L10)) ] )", PmodeStr(), r_tbl));
        cfg_->rpo_blocks[b0].has_trailing_barrier = true;
        cfg_->rpo_blocks[b0].addr_vec_targets = {b1, b2, b3, b1};
        cfg_->rpo_blocks[b0].successors = {b1, b2, b3};

        cfg_->rpo_blocks[b1].AddPatternOnly(
            absl::StrFormat("(set (reg:SI %d) (const_int 11))", r_val));
        cfg_->rpo_blocks[b1].AddPatternOnly("(set (pc) (label_ref L99))");
        cfg_->rpo_blocks[b1].has_trailing_barrier = true;

        cfg_->rpo_blocks[b2].AddPatternOnly(
            absl::StrFormat("(set (reg:SI %d) (const_int 22))", r_val));
        cfg_->rpo_blocks[b2].successors = {b3};
        // `b3` is empty labeled end block targeted directly by `addr_vec_targets`!
        break;
      }

      case EfeBodyShapeKind::kTrailingWhileLoopEndNote: {
        const size_t b0 = AddBlock(/*has_label=*/true);
        const size_t b1 = AddBlock(/*has_label=*/false);
        EmitOptionalStructRetInit(b0, returns_struct);
        cfg_->rpo_blocks[b0].AddLoopNote(RtlLoopNoteKind::kLoopBeg);
        cfg_->rpo_blocks[b0].AddPatternOnly(
            absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (const_int 1)))", r_val, r_val));
        cfg_->rpo_blocks[b0].AddPatternOnly(
            absl::StrFormat("(set (pc) (if_then_else (ne (reg:SI %d) (const_int 8)) "
                            "(label_ref L0) (pc)))",
                            r_val));
        cfg_->rpo_blocks[b0].successors = {b0, b1};
        cfg_->rpo_blocks[b1].AddLoopNote(RtlLoopNoteKind::kLoopEnd);
        break;
      }

      case EfeBodyShapeKind::kUnreachableAfterBarrier: {
        const size_t b0 = AddBlock();
        EmitOptionalStructRetInit(b0, returns_struct);
        EmitOptionalScalarReturnValue(b0, returns_struct, ret_type, r_ret);
        cfg_->rpo_blocks[b0].AddPatternOnly("(set (pc) (label_ref L99))");
        cfg_->rpo_blocks[b0].has_trailing_barrier = true;
        if ((NextU64() & 1U) == 0U) {
          // Add an unreachable block after the barrier (either labeled or unlabeled).
          const size_t b1 = AddBlock(/*has_label=*/((NextU64() & 1U) == 0U));
          cfg_->rpo_blocks[b1].AddPatternOnly(
              absl::StrFormat("(set (reg:SI %d) (const_int 999))", r_val));
          cfg_->rpo_blocks[b1].has_trailing_barrier = ((NextU64() & 1U) == 0U);
        }
        break;
      }

      case EfeBodyShapeKind::kCallsFusageAndRegNotes: {
        const size_t b0 = AddBlock();
        EmitOptionalStructRetInit(b0, returns_struct);
        // Mention an `assign_parms` slot (if any beyond reg 72 for struct returns) ONLY in
        // `REG_NOTES` or `call_fusage`, exercising Class-B #2 (`CollectMentionedPseudosInBody`).
        int note_or_fu_reg = r_val;
        const size_t first_extra_idx = returns_struct ? 1u : 0u;
        if (o0_slots.size() > first_extra_idx) {
          note_or_fu_reg = o0_slots[first_extra_idx].regno;
        }
        const bool mention_in_note = ((NextU64() & 1U) == 0U);
        if (mention_in_note) {
          cfg_->rpo_blocks[b0].AddPatternOnly(absl::StrFormat(
              "(set (reg:SI %d) (const_int 13)) (expr_list:REG_EQUAL (reg:DI %d) (nil))", r_cond,
              note_or_fu_reg));
        } else {
          cfg_->rpo_blocks[b0].AddPatternOnly(absl::StrFormat(
              "(set (reg:SI %d) (const_int 13)) (expr_list:REG_EQUAL (const_int 13) (nil))",
              r_cond));
        }
        {
          // Call 1: explicit non-empty `call_fusage` + pre-pass `REG_NOTES` (dropped on demat).
          RtlInsn call1;
          call1.canonical_pattern =
              "(set (reg:SI 2 v0) (call (mem:QI (symbol_ref:SI (\"fz_ext_a\"))) (const_int 16))) "
              "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))";
          call1.has_explicit_call_fusage = true;
          call1.call_fusage = {MustParseExpr("(use (reg:SI 4 a0))")};
          if (!mention_in_note) {
            call1.call_fusage.push_back(
                MustParseExpr(absl::StrFormat("(use (reg:DI %d))", note_or_fu_reg)));
          }
          cfg_->rpo_blocks[b0].AddInsn(std::move(call1));
        }
        {
          // Call 2: explicit EMPTY `call_fusage`.
          RtlInsn call2;
          call2.canonical_pattern = "(call (mem:QI (symbol_ref:SI (\"fz_ext_b\"))) (const_int 0))";
          call2.has_explicit_call_fusage = true;
          call2.call_fusage = {};
          cfg_->rpo_blocks[b0].AddInsn(std::move(call2));
        }
        EmitOptionalScalarReturnValue(b0, returns_struct, ret_type, r_ret);
        break;
      }

      case EfeBodyShapeKind::kStickyReg72FlagsAndAmbiguousUses: {
        static constexpr std::string_view kStickyCombos[] = {"/v/u", "/v/s", "/v/i", "/s/v/u/i"};
        const std::string_view sticky = kStickyCombos[NextU64() % std::size(kStickyCombos)];
        const size_t b0 = AddBlock();
        EmitOptionalStructRetInit(b0, returns_struct, sticky);
        cfg_->rpo_blocks[b0].AddPatternOnly(
            absl::StrFormat("(set (reg/f:%s %d) (reg:%s 5 a1))", PmodeStr(), r_ptr, PmodeStr()));
        cfg_->sideband.pointer_regnos = {r_ptr};
        if (!returns_struct) {
          // Trailing `expand_end_bindings`-style `(use (reg:SI 72))` creates genuine Kind 2
          // multi-alternative ambiguity at `-O0`!
          cfg_->rpo_blocks[b0].AddPatternOnly("(set (reg:SI 72) (const_int 5))");
          cfg_->rpo_blocks[b0].AddPatternOnly("(use (reg:SI 72))");
          if ((NextU64() & 1U) == 0U && !o0_slots.empty()) {
            cfg_->rpo_blocks[b0].AddPatternOnly("(use (reg:SI 73))");
          }
        } else {
          // Also exercise trailing `(use (reg/v... 72))` before `expand_function_end` USEs.
          cfg_->rpo_blocks[b0].AddPatternOnly(
              absl::StrFormat("(use (reg%s:%s 72))", sticky, PmodeStr()));
        }
        break;
      }

      case EfeBodyShapeKind::kRegisterBodyLocalsAndMixedCfg: {
        const size_t b0 = AddBlock();
        const size_t b1 = AddBlock(/*has_label=*/true);
        EmitOptionalStructRetInit(b0, returns_struct);
        cfg_->rpo_blocks[b0].AddPatternOnly(
            absl::StrFormat("(set (pc) (if_then_else (eq (reg:SI %d) (const_int 0)) "
                            "(label_ref L0) (pc)))",
                            r_cond));
        cfg_->rpo_blocks[b0].successors = {b1, b1};
        cfg_->rpo_blocks[b1].AddPatternOnly(
            absl::StrFormat("(set (reg:SI %d) (const_int 3))", r_val));
        EmitOptionalScalarReturnValue(b1, returns_struct, ret_type, r_ret);
        // Low `body_cfg.sideband.max_regno` so `BeginFunctionFromAst` body-local allocations
        // visibly raise `post_cfg.sideband.max_regno` and get differential-checked against GCC!
        max_regno = kMipsFirstUserPseudoRegister;
        break;
      }
    }

    cfg_->sideband.max_regno = max_regno;
  }

 private:
  std::mt19937_64* rng_;
  GeneratedEfeFuzzCase* out_;
  RtlControlFlowGraph* cfg_;
  ExpandFunctionEndTargetConfig tcfg_;
};

std::vector<std::unique_ptr<CStatement>> BuildRandomBodyLocals(std::mt19937_64* rng) {
  static constexpr std::string_view kRegSpecs[] = {
      "", "$16", "s0", "$s0", "00", "$00", "$f0", "$f00", "$sp", "$zero", "ra", "16", "68",
  };
  std::vector<std::unique_ptr<CStatement>> stmts;
  const int num_reg_vars = 2 + static_cast<int>((*rng)() % 4);
  for (int i = 0; i < num_reg_vars; ++i) {
    const std::string_view spec = kRegSpecs[(*rng)() % std::size(kRegSpecs)];
    stmts.push_back(std::make_unique<VariableDeclarationStatement>(
        CType::S32(), absl::StrCat("rloc_", i), /*initializer=*/nullptr,
        /*array_size=*/std::nullopt, /*register_annotation=*/std::string(spec)));
  }
  // Plain local + legacy `ArraySize() == 1` & `2` + volatile-field struct & 1-elem array.
  stmts.push_back(std::make_unique<VariableDeclarationStatement>(CType::S32(), "plain_loc",
                                                                 /*initializer=*/nullptr));
  stmts.push_back(std::make_unique<VariableDeclarationStatement>(
      CType::S32(), "arr1_loc", /*initializer=*/nullptr, /*array_size=*/1));
  stmts.push_back(std::make_unique<VariableDeclarationStatement>(
      CType::S32(), "arr2_loc", /*initializer=*/nullptr, /*array_size=*/2));
  CType vol_s32 = CType::S32();
  vol_s32.is_volatile = true;
  const CType s_vol = MakeRecord("FzLocVol", {{.name = "x", .type = vol_s32}});
  CType s_vol_arr1 = s_vol;
  s_vol_arr1.array_dimensions = {1};
  stmts.push_back(std::make_unique<VariableDeclarationStatement>(s_vol, "svol_loc",
                                                                 /*initializer=*/nullptr));
  stmts.push_back(std::make_unique<VariableDeclarationStatement>(s_vol_arr1, "svol_arr1_loc",
                                                                 /*initializer=*/nullptr));
  return stmts;
}

GeneratedEfeFuzzCase GenerateEfeFuzzInput(int seed) {
  const auto& profiles = GetFuzzCompilerProfiles();
  const auto& ret_types = GetFuzzReturnTypes();

  GeneratedEfeFuzzCase out;
  out.seed = seed;
  // `gcd(21, 13) == 1` -> uniform coverage of every `(profile, body_shape)` pair!
  out.profile_idx = static_cast<size_t>(seed) % profiles.size();
  out.profile_label = std::string(profiles[out.profile_idx].label);
  out.profile = profiles[out.profile_idx].profile;
  out.shape = static_cast<EfeBodyShapeKind>(seed % kNumBodyShapes);

  std::mt19937_64 rng(kEfeFuzzSalt + static_cast<uint64_t>(seed));
  // Deterministically cycle return types & param patterns so every category gets dense coverage.
  out.ret_type_idx = static_cast<size_t>(seed) % ret_types.size();
  if (seed >= static_cast<int>(ret_types.size())) {
    out.ret_type_idx = static_cast<size_t>(rng() % ret_types.size());
  }
  out.ret_category = ret_types[out.ret_type_idx].category;
  out.param_kind = static_cast<ParamPatternKind>(
      (seed < kNumParamPatterns) ? seed : static_cast<int>(rng() % kNumParamPatterns));

  auto [params, is_variadic] = BuildParamList(out.param_kind, &rng);
  std::unique_ptr<CompoundStatement> body_stmts =
      (out.shape == EfeBodyShapeKind::kRegisterBodyLocalsAndMixedCfg)
          ? std::make_unique<CompoundStatement>(BuildRandomBodyLocals(&rng))
          : std::make_unique<CompoundStatement>();

  const CType ret_type = ret_types[out.ret_type_idx].type;
  out.func_decl = FunctionDeclaration(
      ret_type, absl::StrFormat("efe_fuzz_%04d", seed), std::move(params), std::move(body_stmts),
      /*is_static=*/false, FunctionOptimizationMode::kAuto, is_variadic);

  const ExpandFunctionEndTargetConfig tcfg =
      ExpandFunctionEndTargetConfig::FromProfile(out.profile);
  const bool returns_struct = AggregateValueP(ret_type, tcfg);
  const std::vector<AssignParmsPseudoSlot> o0_slots =
      ComputeAssignParmsObeyRegdeclsSlots(out.func_decl, tcfg);

  ProceduralEfeBuilder bld(&rng, &out);
  bld.Build(returns_struct, ret_type, o0_slots);

  out.source_label = absl::StrFormat("%s_%s_%s", out.profile_label,
                                     ret_types[out.ret_type_idx].label, BodyShapeName(out.shape));
  return out;
}

// =============================================================================
// 2. Live Differential Oracle Suite & Provenance Validation
// =============================================================================

struct EfeOracleOutcome {
  bool failed = false;
  std::string oracle_name;
  std::string detail;
  bool returns_struct = false;
  int obey_use_count = 0;
  size_t choice_points = 0;
  size_t choice_alts_verified = 0;
  absl::btree_set<uint8_t> seen_choice_kinds;
  bool verified_suppression = false;
};

std::string CheckExactModelVsLiveParity(const RtlControlFlowGraph& body_cfg,
                                        const FunctionDeclaration& func_decl,
                                        const CompilationProfile& profile,
                                        const RtlControlFlowGraph& live_post,
                                        ExpandFunctionEndPassResult* out_model) {
  const ExpandFunctionEndPassResult model_res =
      RunExpandFunctionEndPass(body_cfg, func_decl, profile);
  if (out_model != nullptr) {
    *out_model = model_res;
  }
  if (!model_res.ok) {
    return absl::StrCat("model failed: ", model_res.error_detail);
  }
  const RtlCfgPassComparison cmp = model_res.post_cfg.CompareAgainst(live_post);
  if (!cmp.MatchesExactly()) {
    return absl::StrCat("CompareAgainst mismatch: ", cmp.mismatch_detail);
  }
  if (model_res.post_cfg.rpo_blocks.size() != live_post.rpo_blocks.size()) {
    return absl::StrFormat("block count mismatch: model=%zu live=%zu",
                           model_res.post_cfg.rpo_blocks.size(), live_post.rpo_blocks.size());
  }
  for (size_t b = 0; b < live_post.rpo_blocks.size(); ++b) {
    if (model_res.post_cfg.rpo_blocks[b].has_label != live_post.rpo_blocks[b].has_label) {
      return absl::StrFormat("B%zu has_label mismatch", b);
    }
    if (model_res.post_cfg.rpo_blocks[b].has_trailing_barrier !=
        live_post.rpo_blocks[b].has_trailing_barrier) {
      return absl::StrFormat("B%zu has_trailing_barrier mismatch", b);
    }
    if (model_res.post_cfg.rpo_blocks[b].addr_vec_targets !=
        live_post.rpo_blocks[b].addr_vec_targets) {
      return absl::StrFormat("B%zu addr_vec_targets mismatch", b);
    }
  }
  if (model_res.post_cfg.sideband.max_regno != live_post.sideband.max_regno) {
    return absl::StrFormat("max_regno mismatch: model=%d live=%d",
                           model_res.post_cfg.sideband.max_regno, live_post.sideband.max_regno);
  }
  if (model_res.post_cfg.sideband.pointer_regnos != live_post.sideband.pointer_regnos) {
    return "pointer_regnos mismatch";
  }
  if (model_res.post_cfg.sideband.is_variadic != live_post.sideband.is_variadic) {
    return "sideband.is_variadic mismatch";
  }
  if (model_res.post_cfg.sideband.returns_aggregate_in_memory !=
      live_post.sideband.returns_aggregate_in_memory) {
    return "sideband.returns_aggregate_in_memory mismatch";
  }
  const ExpandFunctionEndReplayResult replay =
      VerifyExpandFunctionEndReplay(body_cfg, func_decl, live_post, profile);
  if (!replay.exact_match) {
    return absl::StrCat("VerifyExpandFunctionEndReplay mismatch: ", replay.first_diff_detail);
  }
  return "";
}

std::string CheckProvenance(const StageStepOutput& step, const RtlControlFlowGraph& post_cfg) {
  const size_t out_n = step.cfg.rpo_blocks.size();
  const size_t in_n = post_cfg.rpo_blocks.size();
  if (out_n == 0 || out_n > in_n) {
    return absl::StrFormat("out_n=%zu invalid for in_n=%zu", out_n, in_n);
  }
  if (step.output_block_to_input_blocks.size() != out_n) {
    return "output_block_to_input_blocks size mismatch";
  }
  if (step.output_insn_to_input_insn.size() != out_n) {
    return "output_insn_to_input_insn size mismatch";
  }
  absl::btree_set<size_t> covered;
  for (size_t b = 0; b < out_n; ++b) {
    for (size_t in_b : step.output_block_to_input_blocks[b]) {
      if (in_b >= in_n) {
        return absl::StrFormat("Out-of-range block provenance %zu at B%zu", in_b, b);
      }
      covered.insert(in_b);
    }
    if (step.output_insn_to_input_insn[b].size() != step.cfg.rpo_blocks[b].instructions.size()) {
      return absl::StrFormat("insn provenance size mismatch at B%zu", b);
    }
    const size_t post_m = post_cfg.rpo_blocks[b].instructions.size();
    for (size_t j = 0; j < step.output_insn_to_input_insn[b].size(); ++j) {
      if (!step.output_insn_to_input_insn[b][j].has_value()) {
        return absl::StrFormat("Missing insn provenance at B%zu j=%zu", b, j);
      }
      const size_t in_j = *step.output_insn_to_input_insn[b][j];
      if (in_j >= post_m) {
        return absl::StrFormat("Out-of-range insn provenance %zu >= %zu at B%zu j=%zu", in_j,
                               post_m, b, j);
      }
      if (b > 0 && in_j != j) {
        return absl::StrFormat("Unexpected non-B0 insn provenance %zu != %zu at B%zu", in_j, j, b);
      }
      if (j > 0 && in_j <= *step.output_insn_to_input_insn[b][j - 1]) {
        return absl::StrFormat("Non-monotone insn provenance at B%zu j=%zu", b, j);
      }
      if (CanonicalizeRtlPattern(step.cfg.rpo_blocks[b].instructions[j]) !=
          CanonicalizeRtlPattern(post_cfg.rpo_blocks[b].instructions[in_j])) {
        return absl::StrFormat("Insn provenance content mismatch at B%zu j=%zu -> in_j=%zu", b, j,
                               in_j);
      }
    }
  }
  if (covered.size() != in_n) {
    return absl::StrFormat("Block provenance covered %zu / %zu input blocks", covered.size(), in_n);
  }
  return "";
}

std::string VerifyPreimageLive(GccContext* ctx, FunctionHooks* hooks,
                               const ExpandFunctionEndPreImage& preimage,
                               const RtlControlFlowGraph& expected_post_cfg,
                               const CompilationProfile& profile, std::string_view tag) {
  hooks->ApplyCompilationProfile(profile);
  FixedPreimageExpandFunctionEndProvider fixed(preimage.body_cfg, preimage.func_decl.Clone(),
                                               preimage.save_expr_regnos,
                                               preimage.save_expr_birth_insn_index);
  RightInverseVerifier fixed_verifier(ctx, hooks, &fixed);
  const RightInverseResult res =
      fixed_verifier.VerifyExpandFunctionEndRightInverse(expected_post_cfg);
  if (!res.matches) {
    return absl::StrCat(tag, " [live_ri]: ", res.diff_detail);
  }
  const RtlControlFlowGraph replayed =
      hooks->RunExpandFunctionEnd(*ctx, preimage.body_cfg, preimage.func_decl,
                                  preimage.save_expr_regnos, preimage.save_expr_birth_insn_index);
  if (replayed.sideband.max_regno != expected_post_cfg.sideband.max_regno) {
    return absl::StrFormat("%s [max_regno]: got=%d exp=%d", tag, replayed.sideband.max_regno,
                           expected_post_cfg.sideband.max_regno);
  }
  const ExpandFunctionEndPassResult model_res =
      RunExpandFunctionEndPass(preimage.body_cfg, preimage.func_decl, profile,
                               preimage.save_expr_regnos, preimage.save_expr_birth_insn_index);
  if (!model_res.ok) {
    return absl::StrCat(tag, " [preimage_model_parity]: ", model_res.error_detail);
  }
  if (const RtlCfgPassComparison cmp = model_res.post_cfg.CompareAgainst(replayed);
      !cmp.MatchesExactly()) {
    return absl::StrCat(tag, " [preimage_model_parity]: ", cmp.mismatch_detail);
  }
  return "";
}

EfeOracleOutcome EvaluateEfeOracles(const GeneratedEfeFuzzCase& gen, GccContext* ctx,
                                    FunctionHooks* hooks, RightInverseVerifier* verifier) {
  EfeOracleOutcome out;

  // 1) Live `hooks->RunExpandFunctionEnd` -> `post_cfg`.
  hooks->ApplyCompilationProfile(gen.profile);
  const RtlControlFlowGraph post_cfg =
      hooks->RunExpandFunctionEnd(*ctx, gen.body_cfg, gen.func_decl);

  // 2) 100% bit-for-bit forward model parity vs live `post_cfg`.
  ExpandFunctionEndPassResult model_res;
  if (std::string err = CheckExactModelVsLiveParity(gen.body_cfg, gen.func_decl, gen.profile,
                                                    post_cfg, &model_res);
      !err.empty()) {
    out.failed = true;
    out.oracle_name = "fwd_model_parity";
    out.detail = err;
    return out;
  }
  out.returns_struct = model_res.returns_struct;
  out.obey_use_count = model_res.obey_regdecls_use_count;

  // 3) Production `RightInverseVerifier::VerifyExpandFunctionEndRightInverse(post_cfg)`.
  hooks->ApplyCompilationProfile(gen.profile);
  const RightInverseResult prod_res = verifier->VerifyExpandFunctionEndRightInverse(post_cfg);
  if (!prod_res.matches) {
    out.failed = true;
    out.oracle_name = "prod_right_inverse";
    out.detail = prod_res.diff_detail;
    return out;
  }

  // 4) `InvertExpandFunctionEndWithChoices`: `ok == true`, valid `0xD2` ChoicePoints,
  //    strictly empty `hard_regs`, `choice_id` invariance, exact provenance maps,
  //    complete pairwise `ChoiceScope::block_indices` coverage, AND live
  //    `RightInverseVerifier` replay on EVERY `alt` in `0..num_alternatives-1`!
  ExpandFunctionEndPreImage base_pre;
  const StageStepOutput step0 = InvertExpandFunctionEndWithChoices(
      post_cfg, gen.profile, /*assignments=*/{}, /*guidance=*/{}, &base_pre);
  if (!step0.ok) {
    out.failed = true;
    out.oracle_name = "with_choices_default";
    out.detail = step0.conflict.reason;
    return out;
  }
  if (std::string prov_err = CheckProvenance(step0, post_cfg); !prov_err.empty()) {
    out.failed = true;
    out.oracle_name = "provenance_default";
    out.detail = prov_err;
    return out;
  }
  if (std::string err =
          VerifyPreimageLive(ctx, hooks, base_pre, post_cfg, gen.profile, "default_alt0");
      !err.empty()) {
    out.failed = true;
    out.oracle_name = "alt0_live_replay";
    out.detail = err;
    return out;
  }

  out.choice_points = step0.choice_points.size();
  for (const ChoicePoint& cp : step0.choice_points) {
    const uint8_t ns = static_cast<uint8_t>(cp.choice_id >> 56);
    const uint8_t kind = static_cast<uint8_t>(cp.choice_id & 0xFFu);
    out.seen_choice_kinds.insert(kind);
    if (cp.stage != PipelineStage::kStage13Expand || ns != kExpandFunctionEndChoiceNamespace ||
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
    std::vector<RtlControlFlowGraph> alt_cfgs;
    std::vector<ChoiceScope> alt_scopes;
    alt_cfgs.reserve(cp.num_alternatives);
    alt_scopes.reserve(cp.num_alternatives);
    for (size_t alt = 0; alt < cp.num_alternatives; ++alt) {
      StageAssignments assign;
      assign[cp.choice_id] = alt;
      ExpandFunctionEndPreImage alt_pre;
      const StageStepOutput step_alt = InvertExpandFunctionEndWithChoices(
          post_cfg, gen.profile, assign, /*guidance=*/{}, &alt_pre);
      if (!step_alt.ok) {
        out.failed = true;
        out.oracle_name = "choice_alt_status";
        out.detail = absl::StrCat(cp.debug_label, " alt=", alt, ": ", step_alt.conflict.reason);
        return out;
      }
      if (std::string prov_err = CheckProvenance(step_alt, post_cfg); !prov_err.empty()) {
        out.failed = true;
        out.oracle_name = "choice_alt_provenance";
        out.detail = absl::StrCat(cp.debug_label, " alt=", alt, ": ", prov_err);
        return out;
      }
      bool saw_same_id = false;
      ChoiceScope alt_scope;
      for (const ChoicePoint& alt_cp : step_alt.choice_points) {
        if (alt_cp.choice_id == cp.choice_id) {
          saw_same_id = true;
          if (alt_cp.num_alternatives != cp.num_alternatives || !alt_cp.scope.hard_regs.empty()) {
            out.failed = true;
            out.oracle_name = "choice_id_metadata_drift";
            out.detail = absl::StrCat(cp.debug_label, " drifted at alt=", alt);
            return out;
          }
          alt_scope = alt_cp.scope;
        }
      }
      if (!saw_same_id) {
        out.failed = true;
        out.oracle_name = "choice_id_not_invariant";
        out.detail = absl::StrCat(cp.debug_label, " disappeared at alt=", alt);
        return out;
      }
      alt_cfgs.push_back(step_alt.cfg);
      alt_scopes.push_back(std::move(alt_scope));
      if (std::string err = VerifyPreimageLive(ctx, hooks, alt_pre, post_cfg, gen.profile,
                                               absl::StrCat(cp.debug_label, "_alt", alt));
          !err.empty()) {
        out.failed = true;
        out.oracle_name = "choice_alt_live_replay";
        out.detail = err;
        return out;
      }
      ++out.choice_alts_verified;
    }

    // Verify every block mutated across any pair of alternatives `(a, b)` is
    // covered by `ChoiceScope::block_indices` on both `a` and `b` (CDBJ soundness).
    for (size_t a = 0; a < alt_cfgs.size(); ++a) {
      for (size_t b = a + 1; b < alt_cfgs.size(); ++b) {
        const size_t na = alt_cfgs[a].rpo_blocks.size();
        const size_t nb = alt_cfgs[b].rpo_blocks.size();
        const size_t common = std::min(na, nb);
        for (size_t i = 0; i < common; ++i) {
          const RtlBasicBlock& ba = alt_cfgs[a].rpo_blocks[i];
          const RtlBasicBlock& bb = alt_cfgs[b].rpo_blocks[i];
          const bool differs = ba.instructions != bb.instructions ||
                               ba.successors != bb.successors || ba.has_label != bb.has_label ||
                               ba.has_trailing_barrier != bb.has_trailing_barrier ||
                               ba.addr_vec_targets != bb.addr_vec_targets;
          if (differs && (!alt_scopes[a].block_indices.contains(i) ||
                          !alt_scopes[b].block_indices.contains(i))) {
            out.failed = true;
            out.oracle_name = "choice_scope_incomplete";
            out.detail = absl::StrFormat("%s alt=%zu vs alt=%zu mutated B%zu missing from scope",
                                         cp.debug_label, a, b, i);
            return out;
          }
        }
        for (size_t i = common; i < na; ++i) {
          if (!alt_scopes[a].block_indices.contains(i)) {
            out.failed = true;
            out.oracle_name = "choice_scope_incomplete";
            out.detail =
                absl::StrFormat("%s alt=%zu extra B%zu missing from scope", cp.debug_label, a, i);
            return out;
          }
        }
        for (size_t i = common; i < nb; ++i) {
          if (!alt_scopes[b].block_indices.contains(i)) {
            out.failed = true;
            out.oracle_name = "choice_scope_incomplete";
            out.detail =
                absl::StrFormat("%s alt=%zu extra B%zu missing from scope", cp.debug_label, b, i);
            return out;
          }
        }
      }
    }

    // Verify `suppress_choice_blocks` hides `cp` when unassigned AND honors explicit `alt = 1`.
    const size_t input_blk = static_cast<size_t>((cp.choice_id >> 32) & 0xFFFFFFULL);
    StageGuidance sup;
    sup.suppress_choice_blocks.insert(input_blk);
    const StageStepOutput step_sup =
        InvertExpandFunctionEndWithChoices(post_cfg, gen.profile, {}, sup);
    if (!step_sup.ok) {
      out.failed = true;
      out.oracle_name = "suppress_choice_status";
      out.detail = step_sup.conflict.reason;
      return out;
    }
    for (const ChoicePoint& sup_cp : step_sup.choice_points) {
      if (sup_cp.choice_id == cp.choice_id) {
        out.failed = true;
        out.oracle_name = "suppress_choice_leak";
        out.detail = absl::StrCat("Suppressed choice leaked: ", cp.debug_label);
        return out;
      }
    }
    StageAssignments override_alt1;
    override_alt1[cp.choice_id] = 1;
    const StageStepOutput step_override =
        InvertExpandFunctionEndWithChoices(post_cfg, gen.profile, override_alt1, sup);
    if (!step_override.ok) {
      out.failed = true;
      out.oracle_name = "suppress_override_status";
      out.detail = step_override.conflict.reason;
      return out;
    }
    bool saw_overridden = false;
    for (const ChoicePoint& ov_cp : step_override.choice_points) {
      if (ov_cp.choice_id == cp.choice_id) {
        saw_overridden = true;
      }
    }
    if (!saw_overridden) {
      out.failed = true;
      out.oracle_name = "suppress_override_missing";
      out.detail = absl::StrCat("Explicit alt=1 did not override suppression: ", cp.debug_label);
      return out;
    }
    out.verified_suppression = true;
  }

  return out;
}

// =============================================================================
// 3. Deterministic Auto-Shrinker for Failing `(body_cfg, func_decl)` Inputs
// =============================================================================

bool IsJumpOrReturnAst(const RtlExpr& pat) {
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

FunctionDeclaration CloneWithParams(const FunctionDeclaration& decl,
                                    std::vector<CParameter> new_params) {
  std::unique_ptr<CompoundStatement> body;
  if (decl.HasBody()) {
    auto cloned_stmt = decl.Body().Clone();
    body =
        std::unique_ptr<CompoundStatement>(static_cast<CompoundStatement*>(cloned_stmt.release()));
  } else {
    body = std::make_unique<CompoundStatement>();
  }
  return FunctionDeclaration(decl.ReturnType(), decl.Name(), std::move(new_params), std::move(body),
                             decl.IsStatic(), decl.OptimizationMode(), decl.IsVariadic());
}

FunctionDeclaration CloneWithBodyStmts(const FunctionDeclaration& decl,
                                       std::vector<std::unique_ptr<CStatement>> stmts) {
  return FunctionDeclaration(decl.ReturnType(), decl.Name(), decl.Parameters(),
                             std::make_unique<CompoundStatement>(std::move(stmts)), decl.IsStatic(),
                             decl.OptimizationMode(), decl.IsVariadic());
}

// Deterministically shrinks a failing `(body_cfg, func_decl)` pair via:
//   1) parameter removal,
//   2) body-local statement removal,
//   3) CFG block collapse / trailing block removal,
//   4) coarse (4-insn) then single (1-insn) instruction deletion.
GeneratedEfeFuzzCase ShrinkFailingEfeInput(
    const GeneratedEfeFuzzCase& failing,
    absl::FunctionRef<bool(const GeneratedEfeFuzzCase&)> still_fails, int max_passes = 6,
    int max_checks = 128) {
  GeneratedEfeFuzzCase best = failing.Clone();
  int checks = 0;

  // 1. Parameter reduction (try dropping all params, then individual params from back to front).
  if (!best.func_decl.Parameters().empty() && checks < max_checks) {
    GeneratedEfeFuzzCase cand = best.Clone();
    cand.func_decl = CloneWithParams(best.func_decl, {});
    ++checks;
    if (still_fails(cand)) {
      best = std::move(cand);
    }
  }
  for (size_t rev = best.func_decl.Parameters().size(); rev > 0 && checks < max_checks; --rev) {
    const size_t drop_idx = rev - 1;
    std::vector<CParameter> next_params;
    next_params.reserve(best.func_decl.Parameters().size() - 1);
    for (size_t i = 0; i < best.func_decl.Parameters().size(); ++i) {
      if (i != drop_idx) {
        next_params.push_back(best.func_decl.Parameters()[i]);
      }
    }
    GeneratedEfeFuzzCase cand = best.Clone();
    cand.func_decl = CloneWithParams(best.func_decl, std::move(next_params));
    ++checks;
    if (still_fails(cand)) {
      best = std::move(cand);
    }
  }

  // 2. Body-local statement reduction.
  if (best.func_decl.HasBody() && !best.func_decl.Body().Statements().empty()) {
    for (size_t rev = best.func_decl.Body().Statements().size(); rev > 0 && checks < max_checks;
         --rev) {
      const size_t drop_idx = rev - 1;
      std::vector<std::unique_ptr<CStatement>> next_stmts;
      for (size_t i = 0; i < best.func_decl.Body().Statements().size(); ++i) {
        if (i != drop_idx && best.func_decl.Body().Statements()[i] != nullptr) {
          next_stmts.push_back(best.func_decl.Body().Statements()[i]->Clone());
        }
      }
      GeneratedEfeFuzzCase cand = best.Clone();
      cand.func_decl = CloneWithBodyStmts(best.func_decl, std::move(next_stmts));
      ++checks;
      if (still_fails(cand)) {
        best = std::move(cand);
      }
    }
  }

  // 3. Block reduction: try single-block collapse, then dropping trailing blocks.
  if (best.body_cfg.rpo_blocks.size() > 1 && checks < max_checks) {
    GeneratedEfeFuzzCase single = best.Clone();
    single.body_cfg.rpo_blocks.resize(1);
    single.body_cfg.rpo_blocks[0].successors.clear();
    single.body_cfg.rpo_blocks[0].predecessors.clear();
    single.body_cfg.rpo_blocks[0].addr_vec_targets.clear();
    if (!single.body_cfg.rpo_blocks[0].instructions.empty() &&
        !ParseRtlLoopNoteKind(single.body_cfg.rpo_blocks[0].instructions.back()).has_value()) {
      auto parsed = ParsePatternAndNotes(single.body_cfg.rpo_blocks[0].instructions.back());
      if (parsed.ok() && IsJumpOrReturnAst(parsed->pattern)) {
        single.body_cfg.rpo_blocks[0].instructions.pop_back();
        if (!single.body_cfg.rpo_blocks[0].rtl_insns.empty()) {
          single.body_cfg.rpo_blocks[0].rtl_insns.pop_back();
        }
      }
    }
    ++checks;
    if (still_fails(single)) {
      best = std::move(single);
    }
  }
  while (best.body_cfg.rpo_blocks.size() > 1 && checks < max_checks) {
    GeneratedEfeFuzzCase cand = best.Clone();
    cand.body_cfg.rpo_blocks.pop_back();
    const size_t n = cand.body_cfg.rpo_blocks.size();
    for (RtlBasicBlock& blk : cand.body_cfg.rpo_blocks) {
      blk.successors.erase(std::remove_if(blk.successors.begin(), blk.successors.end(),
                                          [n](size_t s) { return s >= n; }),
                           blk.successors.end());
      blk.addr_vec_targets.erase(
          std::remove_if(blk.addr_vec_targets.begin(), blk.addr_vec_targets.end(),
                         [n](size_t t) { return t >= n; }),
          blk.addr_vec_targets.end());
      blk.predecessors.clear();
    }
    for (size_t b = 0; b < n; ++b) {
      for (size_t s : cand.body_cfg.rpo_blocks[b].successors) {
        cand.body_cfg.rpo_blocks[s].predecessors.push_back(b);
      }
    }
    ++checks;
    if (still_fails(cand)) {
      best = std::move(cand);
    } else {
      break;
    }
  }

  // 4. Instruction reduction: coarse (4-insn) then single (1-insn) deletion per block.
  for (size_t chunk : {size_t{4}, size_t{1}}) {
    for (int pass = 0;
         pass < max_passes && best.body_cfg.TotalInsnCount() > 1 && checks < max_checks; ++pass) {
      bool shrunk = false;
      for (size_t b = 0; b < best.body_cfg.rpo_blocks.size() && checks < max_checks; ++b) {
        size_t rev = best.body_cfg.rpo_blocks[b].instructions.size();
        while (rev > 0 && checks < max_checks) {
          const size_t del_count = std::min(chunk, rev);
          const size_t start = rev - del_count;
          rev = start;
          bool touches_protected = false;
          for (size_t k = start; k < start + del_count; ++k) {
            if (ParseRtlLoopNoteKind(best.body_cfg.rpo_blocks[b].instructions[k]).has_value()) {
              touches_protected = true;
              break;
            }
            if (best.body_cfg.rpo_blocks.size() > 1) {
              auto parsed = ParsePatternAndNotes(best.body_cfg.rpo_blocks[b].instructions[k]);
              if (parsed.ok() && IsJumpOrReturnAst(parsed->pattern)) {
                touches_protected = true;
                break;
              }
            }
          }
          if (touches_protected) {
            continue;
          }
          GeneratedEfeFuzzCase cand = best.Clone();
          cand.body_cfg.rpo_blocks[b].instructions.erase(
              cand.body_cfg.rpo_blocks[b].instructions.begin() + static_cast<std::ptrdiff_t>(start),
              cand.body_cfg.rpo_blocks[b].instructions.begin() +
                  static_cast<std::ptrdiff_t>(start + del_count));
          if (start + del_count <= cand.body_cfg.rpo_blocks[b].rtl_insns.size()) {
            cand.body_cfg.rpo_blocks[b].rtl_insns.erase(
                cand.body_cfg.rpo_blocks[b].rtl_insns.begin() + static_cast<std::ptrdiff_t>(start),
                cand.body_cfg.rpo_blocks[b].rtl_insns.begin() +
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
// 4. 1,000-Seed Fixed-Seed Differential Fuzz Suite (16 Shards, 0 Skipped)
// =============================================================================

class InvertExpandFunctionEndFuzzTest : public ::testing::TestWithParam<int> {
 protected:
  static void SetUpTestSuite() {
    ctx = new GccContext();
    hooks = new FunctionHooks(ctx);
    provider = new FuzzExpandFunctionEndProvider();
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
  static FuzzExpandFunctionEndProvider* provider;
  static RightInverseVerifier* verifier;
};

GccContext* InvertExpandFunctionEndFuzzTest::ctx = nullptr;
FunctionHooks* InvertExpandFunctionEndFuzzTest::hooks = nullptr;
FuzzExpandFunctionEndProvider* InvertExpandFunctionEndFuzzTest::provider = nullptr;
RightInverseVerifier* InvertExpandFunctionEndFuzzTest::verifier = nullptr;

TEST_P(InvertExpandFunctionEndFuzzTest,
       ExpandFunctionEndForwardModelParityLiveRightInverseAndAllChoices) {
  const int seed = GetParam();
  const GeneratedEfeFuzzCase gen = GenerateEfeFuzzInput(seed);

  const EfeOracleOutcome outcome = EvaluateEfeOracles(gen, ctx, hooks, verifier);
  if (outcome.failed) {
    const GeneratedEfeFuzzCase shrunk =
        ShrinkFailingEfeInput(gen, [&](const GeneratedEfeFuzzCase& cand) {
          const EfeOracleOutcome sub = EvaluateEfeOracles(cand, ctx, hooks, verifier);
          return sub.failed && sub.oracle_name == outcome.oracle_name;
        });
    FAIL() << "seed=" << seed << " (" << gen.source_label << ") failed oracle ["
           << outcome.oracle_name << "]: " << outcome.detail
           << "\n--- Shrunk pre-expand_function_end input (" << shrunk.body_cfg.rpo_blocks.size()
           << " blocks, " << shrunk.body_cfg.TotalInsnCount() << " insns, "
           << shrunk.func_decl.Parameters().size() << " params) ---\n"
           << shrunk.body_cfg.FormatSummary();
  }

  RecordProperty("profile", gen.profile_label);
  RecordProperty("returns_struct", outcome.returns_struct ? 1 : 0);
  RecordProperty("obey_use_count", outcome.obey_use_count);
  RecordProperty("choice_points", static_cast<int>(outcome.choice_points));
  RecordProperty("choice_alts_verified", static_cast<int>(outcome.choice_alts_verified));
  RecordProperty("verified_suppression", outcome.verified_suppression ? 1 : 0);
}

INSTANTIATE_TEST_SUITE_P(InvertExpandFunctionEndFuzz1000Seeds, InvertExpandFunctionEndFuzzTest,
                         ::testing::Range(0, kNumFuzzSeeds),
                         [](const ::testing::TestParamInfo<int>& info) {
                           return absl::StrFormat("Seed%04d", info.param);
                         });

// =============================================================================
// 5. Two Dedicated Meta-Tests: Zero-Skip Seed Coverage & Shrinker Determinism
// =============================================================================

TEST(InvertExpandFunctionEndFuzzMetaTest, SeedDeterminismZeroSkipAndStratifiedCoverage) {
  const auto& profiles = GetFuzzCompilerProfiles();
  const auto& ret_types = GetFuzzReturnTypes();

  absl::btree_map<size_t, int> profile_counts;
  absl::btree_map<int, int> shape_counts;
  absl::btree_map<int, int> ret_cat_counts;
  absl::btree_map<int, int> param_kind_counts;
  int total_seeds = 0;

  for (int seed = 0; seed < kNumFuzzSeeds; ++seed) {
    const GeneratedEfeFuzzCase gen = GenerateEfeFuzzInput(seed);
    ++total_seeds;
    ++profile_counts[gen.profile_idx];
    ++shape_counts[static_cast<int>(gen.shape)];
    ++ret_cat_counts[static_cast<int>(gen.ret_category)];
    ++param_kind_counts[static_cast<int>(gen.param_kind)];

    if (seed % 50 == 0) {
      const GeneratedEfeFuzzCase again = GenerateEfeFuzzInput(seed);
      EXPECT_TRUE(gen.body_cfg.CompareAgainst(again.body_cfg).MatchesExactly())
          << "Non-deterministic body_cfg on seed=" << seed;
      EXPECT_EQ(gen.profile.c_flags, again.profile.c_flags) << "seed=" << seed;
      EXPECT_EQ(gen.func_decl.Parameters().size(), again.func_decl.Parameters().size())
          << "seed=" << seed;
      EXPECT_EQ(gen.func_decl.ReturnType().name, again.func_decl.ReturnType().name)
          << "seed=" << seed;
    }
  }

  EXPECT_EQ(total_seeds, kNumFuzzSeeds);
  for (size_t p = 0; p < profiles.size(); ++p) {
    EXPECT_GE(profile_counts[p], 40) << "Profile " << profiles[p].label << " under-covered";
  }
  for (int s = 0; s < kNumBodyShapes; ++s) {
    EXPECT_GE(shape_counts[s], 70) << "Body shape " << s << " under-covered";
  }
  for (int c = 0; c <= static_cast<int>(RetTypeCategory::kArrayFieldStruct); ++c) {
    EXPECT_GT(ret_cat_counts[c], 0) << "Return type category " << c << " uncovered";
  }
  for (int pk = 0; pk < kNumParamPatterns; ++pk) {
    EXPECT_GE(param_kind_counts[pk], 50) << "Param pattern " << pk << " under-covered";
  }
  EXPECT_GE(ret_types.size(), 25u);

  // Verify live stratified coverage exercises both `returns_struct` branches, `-O0` USEs,
  // BOTH `0xD2` choice kinds (`kRetainCoalescedEndLabel` and `kObeyRegdeclsParmUseCount`),
  // and choice suppression + override.
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  FuzzExpandFunctionEndProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);

  int saw_returns_struct = 0;
  int saw_non_struct = 0;
  int saw_obey_uses = 0;
  int saw_suppression = 0;
  absl::btree_set<uint8_t> seen_kinds;

  // First `21 * 13 = 273` seeds visit every single `(profile, body_shape)` pair!
  for (int seed = 0; seed < 273; ++seed) {
    const GeneratedEfeFuzzCase gen = GenerateEfeFuzzInput(seed);
    const EfeOracleOutcome res = EvaluateEfeOracles(gen, &ctx, &hooks, &verifier);
    ASSERT_FALSE(res.failed) << "seed=" << seed << " [" << res.oracle_name << "]: " << res.detail;
    if (res.returns_struct) {
      ++saw_returns_struct;
    } else {
      ++saw_non_struct;
    }
    if (res.obey_use_count > 0) {
      ++saw_obey_uses;
    }
    if (res.verified_suppression) {
      ++saw_suppression;
    }
    seen_kinds.insert(res.seen_choice_kinds.begin(), res.seen_choice_kinds.end());
  }

  EXPECT_GT(saw_returns_struct, 0);
  EXPECT_GT(saw_non_struct, 0);
  EXPECT_GT(saw_obey_uses, 0);
  EXPECT_GT(saw_suppression, 0);
  EXPECT_EQ(seen_kinds,
            (absl::btree_set<uint8_t>{kChoiceKindRetainEndLabel, kChoiceKindObeyUseCount}));
}

TEST(InvertExpandFunctionEndFuzzMetaTest, ShrinkerDeterministicallyReducesSyntheticFailingInput) {
  // Construct a large multi-block, multi-insn, multi-param, multi-local synthetic failing input
  // where failure depends strictly on (a) parameter `p_trigger`, (b) body local `loc_trigger`,
  // and (c) instruction containing constant `27182` in block 0.
  GeneratedEfeFuzzCase failing;
  failing.seed = 42;
  failing.profile = {.optimize_level = 0, .c_flags = {"-O0", "-mips1"}};

  std::vector<CParameter> params = {
      {CType::S32(), "p0"}, {CType::S8(), "p1"},  {CType::S16(), "p_trigger"},
      {CType::U32(), "p3"}, {CType::S64(), "p4"}, {CType::F32(), "p5"},
  };
  std::vector<std::unique_ptr<CStatement>> stmts;
  stmts.push_back(std::make_unique<VariableDeclarationStatement>(CType::S32(), "loc0", nullptr));
  stmts.push_back(std::make_unique<VariableDeclarationStatement>(
      CType::S32(), "loc_trigger", nullptr, std::nullopt, std::string("$s0")));
  stmts.push_back(std::make_unique<VariableDeclarationStatement>(CType::S32(), "loc2", nullptr));
  stmts.push_back(std::make_unique<VariableDeclarationStatement>(CType::S32(), "loc3", nullptr));
  failing.func_decl = FunctionDeclaration(CType::Void(), "shrink_target", std::move(params),
                                          std::make_unique<CompoundStatement>(std::move(stmts)));

  failing.body_cfg.pass = RtlPassKind::kRtl;
  failing.body_cfg.sideband.max_regno = 90;
  failing.body_cfg.rpo_blocks.resize(3);
  failing.body_cfg.rpo_blocks[0].id = 0;
  failing.body_cfg.rpo_blocks[0].successors = {1};
  for (int i = 0; i < 8; ++i) {
    const int val = (i == 3) ? 27182 : (i + 1);
    failing.body_cfg.rpo_blocks[0].AddPatternOnly(
        absl::StrFormat("(set (reg:SI %d) (const_int %d))", 72 + i, val));
  }
  failing.body_cfg.rpo_blocks[0].AddPatternOnly("(set (pc) (label_ref L0))");

  failing.body_cfg.rpo_blocks[1].id = 1;
  failing.body_cfg.rpo_blocks[1].has_label = true;
  failing.body_cfg.rpo_blocks[1].successors = {2};
  for (int i = 0; i < 5; ++i) {
    failing.body_cfg.rpo_blocks[1].AddPatternOnly(
        absl::StrFormat("(set (reg:SI %d) (const_int %d))", 80 + i, i + 100));
  }
  failing.body_cfg.rpo_blocks[2].id = 2;
  failing.body_cfg.rpo_blocks[2].has_label = true;
  for (int i = 0; i < 4; ++i) {
    failing.body_cfg.rpo_blocks[2].AddPatternOnly(
        absl::StrFormat("(set (reg:SI %d) (const_int %d))", 85 + i, i + 200));
  }

  auto predicate = [](const GeneratedEfeFuzzCase& cand) {
    bool has_param = false;
    for (const CParameter& p : cand.func_decl.Parameters()) {
      if (p.name == "p_trigger") {
        has_param = true;
        break;
      }
    }
    bool has_local = false;
    if (cand.func_decl.HasBody()) {
      for (const auto& st : cand.func_decl.Body().Statements()) {
        if (st != nullptr && st->Kind() == CStatementKind::kVariableDeclarationStatement &&
            static_cast<const VariableDeclarationStatement&>(*st).Name() == "loc_trigger") {
          has_local = true;
          break;
        }
      }
    }
    bool has_const = false;
    for (const RtlBasicBlock& blk : cand.body_cfg.rpo_blocks) {
      for (const std::string& pat : blk.instructions) {
        auto pn = ParsePatternAndNotes(pat);
        if (pn.ok()) {
          pn->pattern.Visit([&](const RtlExpr& e) {
            if (e.IsConstInt() && e.IntVal() == 27182) {
              has_const = true;
            }
          });
        }
      }
    }
    return has_param && has_local && has_const;
  };

  ASSERT_TRUE(predicate(failing));
  const GeneratedEfeFuzzCase shrunk1 = ShrinkFailingEfeInput(failing, predicate);
  const GeneratedEfeFuzzCase shrunk2 = ShrinkFailingEfeInput(failing, predicate);

  EXPECT_TRUE(predicate(shrunk1));
  EXPECT_EQ(shrunk1.body_cfg.rpo_blocks.size(), 1u);
  EXPECT_EQ(shrunk1.body_cfg.TotalInsnCount(), 1u);
  EXPECT_EQ(shrunk1.func_decl.Parameters().size(), 1u);
  EXPECT_EQ(shrunk1.func_decl.Body().Statements().size(), 1u);

  // Strict determinism across repeated runs.
  EXPECT_TRUE(shrunk1.body_cfg.CompareAgainst(shrunk2.body_cfg).MatchesExactly());
  EXPECT_EQ(shrunk1.func_decl.Parameters().size(), shrunk2.func_decl.Parameters().size());
  EXPECT_EQ(shrunk1.func_decl.Body().Statements().size(),
            shrunk2.func_decl.Body().Statements().size());
}

}  // namespace
}  // namespace rom_nom_nom::lifter
