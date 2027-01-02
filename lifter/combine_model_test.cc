#include "lifter/combine_model.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "gcc_harness/function_hooks.h"
#include "gcc_harness/gcc_context.h"
#include "gtest/gtest.h"

namespace rom_nom_nom::lifter::combine_model {
namespace {

using ::rom_nom_nom::gcc_harness::FunctionHooks;
using ::rom_nom_nom::gcc_harness::GccContext;
using ::rom_nom_nom::gcc_harness::Rtx;

// Direct symbol aliases to GCC 2.7.2 backend functions in `libgcc272_harness.a`
// for exact differential verification without breaking Google naming style.
extern "C" {
void GccInitRecogNoVolatile() asm("init_recog_no_volatile");
int GccRecog(rtx_def* pat, rtx_def* insn, int* num_clobbers) asm("recog");
int GccAsmNOperands(rtx_def* body) asm("asm_noperands");
void GccRegScan(rtx_def* f, int nregs, int repeat) asm("reg_scan");
extern int g_rtx_equal_function_value_matters asm("rtx_equal_function_value_matters");
}

RtlExpr MustParseExpr(std::string_view s) {
  absl::StatusOr<RtlExpr> parsed = RtlExpr::Parse(s);
  EXPECT_TRUE(parsed.ok()) << "Failed to parse: " << s << " (" << parsed.status() << ")";
  return parsed.value_or(RtlExpr::MakeNil());
}

RtlControlFlowGraph MakeSingleBlockCfg(absl::Span<const std::string_view> patterns,
                                       int max_regno = 85, std::vector<int> pointer_regnos = {}) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kFlow;
  RtlBasicBlock blk;
  blk.id = 0;
  for (std::string_view p : patterns) {
    blk.AddPatternOnly(std::string(p));
  }
  cfg.rpo_blocks.push_back(std::move(blk));
  cfg.sideband.max_regno = max_regno;
  cfg.sideband.pointer_regnos = std::move(pointer_regnos);
  return cfg;
}

std::vector<CombineInsn> BuildCombineInsnsFromBlock(const RtlBasicBlock& blk, size_t blk_idx = 0) {
  std::vector<CombineInsn> out;
  out.reserve(blk.rtl_insns.size());
  for (size_t i = 0; i < blk.rtl_insns.size(); ++i) {
    CombineInsn ci;
    ci.cuid = static_cast<int>(i + 1);
    ci.block_idx = blk_idx;
    if (blk.rtl_insns[i].loop_note_kind.has_value()) {
      ci.is_loop_note = true;
    } else {
      absl::StatusOr<RtlPatternAndNotes> pn = blk.rtl_insns[i].ParseExprAndNotes();
      EXPECT_TRUE(pn.ok()) << pn.status();
      if (pn.ok()) {
        ci.pattern = std::move(pn->pattern);
        ci.reg_notes = std::move(pn->reg_notes);
        ci.call_fusage = std::move(pn->call_fusage);
        ci.is_call = ci.pattern.IsCallPattern();
      }
    }
    out.push_back(std::move(ci));
  }
  return out;
}

class CombineModelDifferentialTest : public ::testing::Test {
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

  // Runs live GCC 2.7.2 `init_recog_no_volatile()` + `recog(pat, insn, &clobbers)`
  // under `profile` (`reload_completed = 0`).
  static std::pair<int, int> RunGccRecogNoVolatile(std::string_view pat_sexpr,
                                                   const CompilationProfile& profile) {
    hooks->ApplyCompilationProfile(profile);
    reload_completed = 0;
    ctx->BeginFunction("recog_test_fn");
    Rtx pat = ctx->ParseRtx(pat_sexpr);
    EXPECT_NE(pat, nullptr) << "ParseRtx failed for: " << pat_sexpr;
    Rtx insn = emit_insn(pat);
    GccInitRecogNoVolatile();
    int num_clobbers = 0;
    int code = GccRecog(pat, insn, &num_clobbers);
    return {code, num_clobbers};
  }

  // Extracts `LOG_LINKS` per instruction index inside `blk` from live GCC 2.7.2
  // `flow_analysis`.
  static std::vector<std::vector<int>> RunGccFlowLogLinks(const RtlControlFlowGraph& cfg,
                                                          const CompilationProfile& profile) {
    hooks->ApplyCompilationProfile(profile);
    reload_completed = 0;
    ctx->BeginFunction("log_links_test_fn");
    ctx->MaterializeFromCfg(cfg);
    hooks->RunFlowAnalysis();

    absl::btree_map<Rtx, int> insn_to_idx;
    std::vector<Rtx> real_insns;
    for (Rtx r = ctx->GetInsns(); r != nullptr; r = r->fld[2].rtx) {
      if (r->code == kInsn || r->code == kJumpInsn || r->code == kCallInsn) {
        insn_to_idx[r] = static_cast<int>(real_insns.size());
        real_insns.push_back(r);
      }
    }
    std::vector<std::vector<int>> links(real_insns.size());
    for (size_t i = 0; i < real_insns.size(); ++i) {
      for (Rtx l = real_insns[i]->fld[5].rtx; l != nullptr; l = l->fld[1].rtx) {
        auto it = insn_to_idx.find(l->fld[0].rtx);
        if (it != insn_to_idx.end()) {
          links[i].push_back(it->second);
        }
      }
    }
    return links;
  }

  // Runs live GCC 2.7.2 `reg_scan` on `cfg` and returns extracted user-pseudo
  // `sideband.pointer_regnos` (`>= 72`).
  static absl::btree_set<int> RunGccRegScanPointers(const RtlControlFlowGraph& cfg,
                                                    const CompilationProfile& profile) {
    hooks->ApplyCompilationProfile(profile);
    reload_completed = 0;
    ctx->BeginFunction("reg_scan_test_fn");
    ctx->MaterializeFromCfg(cfg);
    GccRegScan(ctx->GetInsns(), max_reg_num(), 0);
    const RtlControlFlowGraph extracted = ctx->DematerializeToCfg(nullptr, RtlPassKind::kFlow);
    return absl::btree_set<int>(extracted.sideband.pointer_regnos.begin(),
                                extracted.sideband.pointer_regnos.end());
  }

  // Runs live GCC 2.7.2 `subst(x, from, to, in_dest, unique_copy)` via `FunctionHooks::RunSubst`.
  static RtlExpr RunGccSubstExpr(std::string_view x_sexpr, std::string_view from_sexpr,
                                 std::string_view to_sexpr, const CompilationProfile& profile,
                                 int in_dest = 0, int unique_copy = 0) {
    hooks->ApplyCompilationProfile(profile);
    reload_completed = 0;
    ctx->BeginFunction("subst_test_fn");
    // Match post-RTL-generation `toplev.c:2779` state during `combine_instructions`.
    g_rtx_equal_function_value_matters = 0;
    Rtx x = ctx->ParseRtx(x_sexpr);
    Rtx from = ctx->ParseRtx(from_sexpr);
    Rtx to = ctx->ParseRtx(to_sexpr);
    EXPECT_NE(x, nullptr) << "ParseRtx failed for x: " << x_sexpr;
    EXPECT_NE(from, nullptr) << "ParseRtx failed for from: " << from_sexpr;
    EXPECT_NE(to, nullptr) << "ParseRtx failed for to: " << to_sexpr;
    Rtx res = hooks->RunSubst(x, from, to, in_dest, unique_copy);
    EXPECT_NE(res, nullptr);
    return MustParseExpr(ctx->FormatRtx(res));
  }

  // Runs live GCC 2.7.2 `simplify_rtx(x, op0_mode, last, in_dest)` via
  // `FunctionHooks::RunSimplifyRtx`.
  static RtlExpr RunGccSimplifyRtxExpr(std::string_view x_sexpr, const CompilationProfile& profile,
                                       int op0_mode = 0, int last = 0, int in_dest = 0) {
    hooks->ApplyCompilationProfile(profile);
    reload_completed = 0;
    ctx->BeginFunction("simplify_rtx_test_fn");
    // Match post-RTL-generation `toplev.c:2779` state during `combine_instructions`.
    g_rtx_equal_function_value_matters = 0;
    Rtx x = ctx->ParseRtx(x_sexpr);
    EXPECT_NE(x, nullptr) << "ParseRtx failed for x: " << x_sexpr;
    Rtx res = hooks->RunSimplifyRtx(x, op0_mode, last, in_dest);
    EXPECT_NE(res, nullptr);
    return MustParseExpr(ctx->FormatRtx(res));
  }

  // Runs live GCC 2.7.2 `ExecuteCombinePassGranular` (`kGranularPass` via
  // `SubfunctionId::kTryCombine`) or `RunCombineInstructions`
  // (`kGccCombineInstructions`) on `pre_cfg`.
  static RtlControlFlowGraph RunGccCombineCfg(const RtlControlFlowGraph& pre_cfg,
                                              const CompilationProfile& profile,
                                              DispatchMode mode) {
    if (mode == DispatchMode::kGranularPass) {
      return hooks
          ->ExecuteSubfunctionBoundary(gcc_harness::SubfunctionId::kTryCombine, pre_cfg, {},
                                       profile.optimize_level, profile.c_flags,
                                       profile.gp_symbol_sizes)
          .post_state;
    }
    hooks->ApplyCompilationProfile(profile);
    reload_completed = 0;
    ctx->BeginFunction("combine_parity_fn");
    ctx->MaterializeFromCfg(pre_cfg);
    if (profile.optimize_level > 0) {
      hooks->RunCombineInstructions();
    }
    return ctx->DematerializeToCfg(nullptr, RtlPassKind::kCombine);
  }

  // Asserts 100% bit-for-bit `CompareAgainst().MatchesExactly()` parity between
  // `combine_model::RunCombinePass` and live GCC 2.7.2 under both dispatch modes.
  static void ExpectFullCombineParity(const RtlControlFlowGraph& pre_cfg,
                                      const CompilationProfile& profile, std::string_view label,
                                      bool expect_merge = false) {
    for (DispatchMode mode : {DispatchMode::kGranularPass, DispatchMode::kGccCombineInstructions}) {
      const char* mode_name =
          (mode == DispatchMode::kGranularPass) ? "kGranularPass" : "kGccCombineInstructions";
      const RtlControlFlowGraph gcc_post = RunGccCombineCfg(pre_cfg, profile, mode);
      const CombineReplayResult replay = VerifyCombineReplay(pre_cfg, gcc_post, profile, mode);
      EXPECT_TRUE(replay.exact_match)
          << "Full-pass combine parity mismatch [" << label << " / " << mode_name << "]\n"
          << "  diff: " << replay.first_diff_detail << "\n"
          << "  mismatched_blocks count: " << replay.mismatched_blocks.size();
      EXPECT_TRUE(replay.mismatched_blocks.empty()) << label << " / " << mode_name;
      EXPECT_TRUE(replay.pointer_regnos_match) << label << " / " << mode_name;
      if (expect_merge && profile.optimize_level > 0) {
        EXPECT_FALSE(replay.successes.empty())
            << "Expected at least one combine merge for [" << label << " / " << mode_name << "]";
      }
    }
  }

  static GccContext* ctx;
  static FunctionHooks* hooks;
};

GccContext* CombineModelDifferentialTest::ctx = nullptr;
FunctionHooks* CombineModelDifferentialTest::hooks = nullptr;

// =============================================================================
// 1. Differential Parity: `RecogMipsInsnForCombine` vs Live GCC `recog()`
// =============================================================================

TEST_F(CombineModelDifferentialTest, RecogParityCoreIntegerAndBoundaryConstants) {
  const CompilationProfile mips1_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const CombineTargetConfig cfg = CombineTargetConfig::FromProfile(mips1_o2);
  EXPECT_EQ(cfg.mips_isa, 1);
  EXPECT_FALSE(cfg.target_64bit);

  struct Case {
    std::string_view pat;
    bool expect_match;
    int expect_added_clobbers;
  };
  const std::vector<Case> cases = {
      // `addsi3_internal` / `subsi3_internal` boundary constants (`mips.md:376, 613`).
      {"(set (reg:SI 72) (plus:SI (reg:SI 73) (const_int 32767)))", true, 0},
      {"(set (reg:SI 72) (plus:SI (reg:SI 73) (const_int -32767)))", true, 0},
      {"(set (reg:SI 72) (plus:SI (reg:SI 73) (const_int -32768)))", false, 0},
      {"(set (reg:SI 72) (plus:SI (reg:SI 73) (const_int 32768)))", false, 0},
      {"(set (reg:SI 72) (minus:SI (reg:SI 73) (const_int -32768)))", false, 0},
      {"(set (reg:SI 72) (minus:SI (const_int 0) (reg:SI 73)))", true, 0},
      // `andsi3` / `iorsi3` / `xorsi3` unsigned 16-bit immediate bounds (`mips.md:1846-1958`).
      {"(set (reg:SI 72) (and:SI (reg:SI 73) (const_int 65535)))", true, 0},
      {"(set (reg:SI 72) (and:SI (reg:SI 73) (const_int 65536)))", false, 0},
      {"(set (reg:SI 72) (and:SI (reg:SI 73) (const_int -1)))", false, 0},
      {"(set (reg:SI 72) (ior:SI (reg:SI 73) (const_int 65535)))", true, 0},
      {"(set (reg:SI 72) (xor:SI (reg:SI 73) (const_int 65535)))", true, 0},
      // `norsi3` accepted vs De Morgan `(and (not a) (not b))` REJECTED (`combine.c:3379`).
      {"(set (reg:SI 72) (not:SI (ior:SI (reg:SI 73) (reg:SI 74))))", true, 0},
      {"(set (reg:SI 72) (and:SI (not:SI (reg:SI 73)) (not:SI (reg:SI 74))))", false, 0},
      // SCC `slt` / `sle_si_const` / `sleu_si_const` / `seq_si_zero` / `sne_si_zero`.
      {"(set (reg:SI 72) (lt:SI (reg:SI 73) (const_int -32768)))", true, 0},
      {"(set (reg:SI 72) (le:SI (reg:SI 73) (const_int 32766)))", true, 0},
      {"(set (reg:SI 72) (le:SI (reg:SI 73) (const_int 32767)))", false, 0},
      {"(set (reg:SI 72) (leu:SI (reg:SI 73) (const_int 32766)))", true, 0},
      {"(set (reg:SI 72) (leu:SI (reg:SI 73) (const_int 32767)))", false, 0},
      {"(set (reg:SI 72) (eq:SI (reg:SI 73) (const_int 0)))", true, 0},
      {"(set (reg:SI 72) (eq:SI (reg:SI 73) (reg:SI 74)))", false, 0},
      {"(set (reg:SI 72) (ne:SI (reg:SI 73) (const_int 0)))", true, 0},
      // Sign/zero extends: `sign_extend` requires MEM, `zero_extend` accepts REG or MEM.
      {"(set (reg:SI 72) (sign_extend:SI (mem:QI (reg:SI 73))))", true, 0},
      {"(set (reg:SI 72) (sign_extend:SI (reg:QI 73)))", false, 0},
      {"(set (reg:HI 72) (sign_extend:HI (mem:QI (reg:SI 73))))", true, 0},
      {"(set (reg:SI 72) (zero_extend:SI (mem:HI (reg:SI 73))))", true, 0},
      {"(set (reg:SI 72) (zero_extend:SI (reg:HI 73)))", true, 0},
      // Moves, store-0 vs store-nonzero, volatile `mem/v` rejection (`volatile_ok = 0`).
      {"(set (mem:SI (reg:SI 72)) (const_int 0))", true, 0},
      {"(set (mem:SI (reg:SI 72)) (const_int 5))", false, 0},
      {"(set (reg:SI 72) (mem/v:SI (reg:SI 73)))", false, 0},
      {"(set (mem/v:SI (reg:SI 72)) (reg:SI 73))", false, 0},
      // `GO_IF_LEGITIMATE_ADDRESS`: `reg+small`, `reg+large`, `reg+sym`.
      {"(set (reg:SI 72) (mem:SI (plus:SI (reg:SI 73) (const_int 16))))", true, 0},
      {"(set (reg:SI 72) (mem:SI (plus:SI (reg:SI 73) (const_int 70000))))", true, 0},
      {"(set (reg:SI 72) (mem:SI (plus:SI (reg:SI 73) (symbol_ref:SI \"g_arr\"))))", true, 0},
      // `add_clobbers` parity (`insn-emit.c:7881-8010`).
      {"(set (reg:SI 72) (mult:SI (reg:SI 73) (reg:SI 74)))", true, 2},
      // Standalone `divsi3` requires `!optimize` (`mips.md:1392`), rejected at `-O2`!
      {"(set (reg:SI 72) (div:SI (reg:SI 73) (reg:SI 74)))", false, 0},
      {"(set (reg:SI 72) (ffs:SI (reg:SI 73)))", true, 2},
      {"(set (mem:SI (reg:SI 72)) (fix:SI (reg:DF 73)))", true, 2},
      {"(set (reg:SI 72) (fix:SI (reg:SF 73)))", true, 2},
      {"(set (reg:DF 72) (float:DF (mem:SI (reg:SI 73))))", true, 0},
      {"(parallel [(set (reg:SI 72) (div:SI (reg:SI 74) (reg:SI 75))) "
       "(set (reg:SI 73) (mod:SI (reg:SI 74) (reg:SI 75)))])",
       true, 3},
      // `TARGET_64BIT`-only patterns must fail under `-mips1`.
      {"(set (reg:DI 72) (sign_extend:DI (plus:SI (reg:SI 73) (reg:SI 74))))", false, 0},
      {"(set (reg:SI 72) (truncate:SI (reg:DI 73)))", false, 0},
      {"(set (reg:DI 72) (zero_extend:DI (mem:SI (reg:SI 73))))", false, 0},
      // `!TARGET_64BIT` `ashldi3_internal{2,3}` require `(clobber:SI ...)` and `(amt & 63) != 0`.
      {"(parallel [(set (reg:DI 72) (ashift:DI (reg:DI 73) (const_int 4))) (clobber (reg:SI 74))])",
       true, 0},
      {"(set (reg:DI 72) (ashift:DI (reg:DI 73) (const_int 4)))", false, 0},
      {"(parallel [(set (reg:DI 72) (ashift:DI (reg:DI 73) (const_int 0))) (clobber (reg:SI 74))])",
       false, 0},
  };

  for (const Case& tc : cases) {
    const RecognizedInsn model = RecogMipsInsnForCombine(MustParseExpr(tc.pat), cfg);
    const auto [gcc_code, gcc_clobbers] = RunGccRecogNoVolatile(tc.pat, mips1_o2);
    EXPECT_EQ(model.insn_code >= 0, tc.expect_match) << "Model mismatch on: " << tc.pat;
    EXPECT_EQ(gcc_code >= 0, tc.expect_match) << "GCC mismatch on: " << tc.pat;
    EXPECT_EQ(model.insn_code >= 0, gcc_code >= 0) << "Parity mismatch on: " << tc.pat;
    if (tc.expect_match) {
      EXPECT_EQ(static_cast<int>(model.added_clobbers.size()), tc.expect_added_clobbers)
          << "Model clobbers mismatch on: " << tc.pat;
      EXPECT_EQ(gcc_clobbers, tc.expect_added_clobbers) << "GCC clobbers mismatch on: " << tc.pat;
    }
  }
}

TEST_F(CombineModelDifferentialTest, RecogParityMips3Target64BitAndR4000) {
  const CompilationProfile mips3_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips3"}};
  const CombineTargetConfig cfg = CombineTargetConfig::FromProfile(mips3_o2);
  EXPECT_EQ(cfg.mips_isa, 3);
  EXPECT_TRUE(cfg.target_64bit);
  EXPECT_TRUE(cfg.is_r4000);

  const std::vector<std::pair<std::string_view, int>> cases = {
      {"(set (reg:DI 72) (sign_extend:DI (plus:SI (reg:SI 73) (const_int 4))))", 0},
      {"(set (reg:DI 72) (sign_extend:DI (minus:SI (reg:SI 73) (reg:SI 74))))", 0},
      {"(set (reg:SI 72) (truncate:SI (ashiftrt:DI (reg:DI 73) (const_int 16))))", 0},
      {"(set (reg:SI 72) (zero_extend:SI (truncate:QI (reg:DI 73))))", 0},
      {"(set (reg:DI 72) (zero_extend:DI (mem:SI (reg:SI 73))))", 0},
      {"(set (reg:DI 72) (sign_extend:DI (mem:SI (reg:SI 73))))", 0},
      {"(set (reg:DI 72) (and:DI (reg:DI 73) (const_int 255)))", 0},
      // R4000 `mulsi3_r4000` / `muldi3_r4000` add 3 scratches (`mips.md:860, 924`).
      {"(set (reg:SI 72) (mult:SI (reg:SI 73) (reg:SI 74)))", 3},
      {"(set (reg:DI 72) (mult:DI (reg:DI 73) (reg:DI 74)))", 3},
  };
  for (const auto& [pat, expect_clobbers] : cases) {
    const RecognizedInsn model = RecogMipsInsnForCombine(MustParseExpr(pat), cfg);
    const auto [gcc_code, gcc_clobbers] = RunGccRecogNoVolatile(pat, mips3_o2);
    EXPECT_GE(model.insn_code, 0) << "Model rejected: " << pat;
    EXPECT_GE(gcc_code, 0) << "GCC rejected: " << pat;
    EXPECT_EQ(static_cast<int>(model.added_clobbers.size()), expect_clobbers) << pat;
    EXPECT_EQ(gcc_clobbers, expect_clobbers) << pat;
  }

  // `iordi3` has NO immediate pattern even under `TARGET_64BIT` (`mips.md:1913-1914`), and
  // `extendsidi2_internal` requires `memory_operand` (`mips.md:2299`).
  const std::string_view iordi_imm = "(set (reg:DI 72) (ior:DI (reg:DI 73) (const_int 255)))";
  EXPECT_LT(RecogMipsInsnForCombine(MustParseExpr(iordi_imm), cfg).insn_code, 0);
  EXPECT_LT(RunGccRecogNoVolatile(iordi_imm, mips3_o2).first, 0);
  const std::string_view sext_reg = "(set (reg:DI 72) (sign_extend:DI (reg:SI 73)))";
  EXPECT_LT(RecogMipsInsnForCombine(MustParseExpr(sext_reg), cfg).insn_code, 0);
  EXPECT_LT(RunGccRecogNoVolatile(sext_reg, mips3_o2).first, 0);

  // Standalone `divsi3` matches at `-O0` (`!optimize`, `mips.md:1392`) with 3 added scratches.
  const CompilationProfile mips1_o0{.optimize_level = 0, .c_flags = {"-O0", "-mips1"}};
  const CombineTargetConfig o0_cfg = CombineTargetConfig::FromProfile(mips1_o0);
  const std::string_view divsi = "(set (reg:SI 72) (div:SI (reg:SI 73) (reg:SI 74)))";
  const RecognizedInsn divsi_model = RecogMipsInsnForCombine(MustParseExpr(divsi), o0_cfg);
  const auto [divsi_gcc, divsi_clobbers] = RunGccRecogNoVolatile(divsi, mips1_o0);
  EXPECT_GE(divsi_model.insn_code, 0);
  EXPECT_GE(divsi_gcc, 0);
  EXPECT_EQ(divsi_model.added_clobbers.size(), 3U);
  EXPECT_EQ(divsi_clobbers, 3);

  // `-mdebuga` rejects `reg + large_int` (`mips.h:2341`).
  const CompilationProfile debuga{.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-mdebuga"}};
  const CombineTargetConfig debuga_cfg = CombineTargetConfig::FromProfile(debuga);
  const std::string_view large_addr =
      "(set (reg:SI 72) (mem:SI (plus:SI (reg:SI 73) (const_int 70000))))";
  EXPECT_LT(RecogMipsInsnForCombine(MustParseExpr(large_addr), debuga_cfg).insn_code, 0);
  EXPECT_LT(RunGccRecogNoVolatile(large_addr, debuga).first, 0);
}

TEST(CombineModelUnitTest, SplitInsnsForCombineLargeIntAndDebugFlags) {
  const CombineTargetConfig def_cfg =
      CombineTargetConfig::FromProfile({.optimize_level = 2, .c_flags = {"-O2", "-mips1"}});
  const CombineTargetConfig debugd_cfg = CombineTargetConfig::FromProfile(
      {.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-mdebugd"}});
  const CombineTargetConfig debugc_cfg = CombineTargetConfig::FromProfile(
      {.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-mdebugc"}});

  // `large_int` `0x12345678` splits into `0x12340000` + `ior 0x5678` (`mips.md:3208-3221`).
  const RtlExpr large_pos = MustParseExpr("(set (reg:SI 72) (const_int 305419896))");
  std::optional<std::vector<RtlExpr>> split = SplitInsnsForCombine(large_pos, def_cfg);
  ASSERT_TRUE(split.has_value());
  ASSERT_EQ(split->size(), 2U);
  EXPECT_EQ((*split)[0], MustParseExpr("(set (reg:SI 72) (const_int 305397760))"));
  EXPECT_EQ((*split)[1], MustParseExpr("(set (reg:SI 72) (ior:SI (reg:SI 72) (const_int 22136)))"));
  // Suppressed by `-mdebugd` (`!TARGET_DEBUG_D_MODE`, `mips.md:3211`).
  EXPECT_FALSE(SplitInsnsForCombine(large_pos, debugd_cfg).has_value());
  // Small / high-only constants do not split (`large_int` `mips.c:416-436`).
  EXPECT_FALSE(SplitInsnsForCombine(MustParseExpr("(set (reg:SI 72) (const_int 65536))"), def_cfg)
                   .has_value());
  EXPECT_FALSE(SplitInsnsForCombine(MustParseExpr("(set (reg:SI 72) (const_int -100))"), def_cfg)
                   .has_value());
  // `TARGET_DEBUG_C_MODE && !TARGET_DEBUG_D_MODE` SCC split (`mips.md:4912`).
  const RtlExpr seq_pat = MustParseExpr("(set (reg:SI 72) (eq:SI (reg:SI 73) (reg:SI 74)))");
  EXPECT_FALSE(SplitInsnsForCombine(seq_pat, def_cfg).has_value());
  std::optional<std::vector<RtlExpr>> scc_split = SplitInsnsForCombine(seq_pat, debugc_cfg);
  ASSERT_TRUE(scc_split.has_value());
  EXPECT_EQ(scc_split->size(), 2U);
}

// =============================================================================
// 2. Differential Parity: `BuildBlockLogLinks` vs Live GCC `flow_analysis`
// =============================================================================

TEST_F(CombineModelDifferentialTest, LogLinksParityPrependOrderRedefKillsAndMultiConsumer) {
  const CompilationProfile prof{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const CombineTargetConfig cfg = CombineTargetConfig::FromProfile(prof);

  // Exercises:
  // - Multi-producer fan-in into insn 3 (earliest producer 0 precedes producer 1)
  // - Redefinition kill: insn 2 overwrites r73 before insn 3, killing link from insn 1 -> 3
  // - Multi-consumer: insn 4 also reads r72, must NOT receive a link from insn 0
  // - `$sp` modification: insn 5 sets `$sp`, insn 6 reads `$sp` -> NO link (`flow.c:2008`)
  const RtlControlFlowGraph rtl_cfg = MakeSingleBlockCfg({
      "(set (reg:SI 72) (reg:SI 4 a0))",
      "(set (reg:SI 73) (reg:SI 5 a1))",
      "(set (reg:SI 73) (plus:SI (reg:SI 73) (const_int 1)))",
      "(set (reg:SI 74) (plus:SI (reg:SI 72) (reg:SI 73)))",
      "(set (reg:SI 75) (xor:SI (reg:SI 72) (reg:SI 74)))",
      "(set (reg:SI 29 $sp) (plus:SI (reg:SI 29 $sp) (const_int -16)))",
      "(set (reg:SI 2 v0) (plus:SI (reg:SI 75) (reg:SI 29 $sp)))",
      "(use (reg:SI 2 v0))",
  });

  const std::vector<CombineInsn> blk_insns = BuildCombineInsnsFromBlock(rtl_cfg.rpo_blocks[0]);
  const std::vector<std::vector<int>> model_links = BuildBlockLogLinks(blk_insns, cfg);
  const std::vector<std::vector<int>> gcc_links = RunGccFlowLogLinks(rtl_cfg, prof);

  ASSERT_EQ(model_links.size(), gcc_links.size());
  for (size_t i = 0; i < model_links.size(); ++i) {
    EXPECT_EQ(model_links[i], gcc_links[i]) << "LOG_LINKS mismatch at insn " << i;
  }
  // Verify exact earliest-producer-first ordering on insn 3: `[0, 2]`.
  EXPECT_EQ(model_links[3], (std::vector<int>{0, 2}));
  // Insn 4 gets link ONLY from insn 3 (`r74`), NOT insn 0 (`r72` already consumed at insn 3).
  EXPECT_EQ(model_links[4], (std::vector<int>{3}));
  // Insn 6 gets link ONLY from insn 4 (`r75`), NOT insn 5 (`$sp` skipped).
  EXPECT_EQ(model_links[6], (std::vector<int>{4}));
}

// =============================================================================
// 3. Differential Parity: `SimulateRegScanPointerRegnos` vs Live GCC `reg_scan`
// =============================================================================

TEST_F(CombineModelDifferentialTest, RegScanPointerRegnosParity) {
  const CompilationProfile prof{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  // Verifies all verbatim `regclass.c:1805-1832` & `emit-rtl.c:3268-3276` cases:
  // - r72 = symbol_ref -> FLAGGED (`1817`)
  // - r73 = base(r80) + r72 (REG + REG) -> NOT flagged!
  // - r74 = large_int (0x12345678) -> NOT flagged
  // - r75 = base(r80) + r74 (REG + REG) -> NOT flagged
  // - r76 = $sp + 16 -> FLAGGED (`$sp` has initial pointer flag, `1811-1815`)
  // - r77 = r76 + 8 -> FLAGGED (chained pointer propagation)
  // - r78 = r80 + 8 (non-pointer base) -> NOT flagged
  // - r79 (/v uservar) = symbol_ref -> NOT flagged (`!REG_USERVAR_P`, `1807`)
  // - r81 = r80 with REG_EQUAL (symbol_ref "g") -> FLAGGED (`1828-1831`)
  const RtlControlFlowGraph rtl_cfg = MakeSingleBlockCfg(
      {
          "(set (reg:SI 72) (symbol_ref:SI \"g_buf\"))",
          "(set (reg:SI 73) (plus:SI (reg:SI 80) (reg:SI 72)))",
          "(set (reg:SI 74) (const_int 305419896))",
          "(set (reg:SI 75) (plus:SI (reg:SI 80) (reg:SI 74)))",
          "(set (reg:SI 76) (plus:SI (reg:SI 29 $sp) (const_int 16)))",
          "(set (reg:SI 77) (plus:SI (reg:SI 76) (const_int 8)))",
          "(set (reg:SI 78) (plus:SI (reg:SI 80) (const_int 8)))",
          "(set (reg/v:SI 79) (symbol_ref:SI \"g_user\"))",
          "(set (reg:SI 81) (reg:SI 80)) (expr_list:REG_EQUAL (symbol_ref:SI \"g_eq\") (nil))",
          "(set (reg:SI 2 v0) (mem:SI (reg:SI 77)))",
      },
      /*max_regno=*/85);

  const absl::btree_set<int> model_ptrs = SimulateRegScanPointerRegnos(rtl_cfg);
  const absl::btree_set<int> gcc_ptrs = RunGccRegScanPointers(rtl_cfg, prof);

  EXPECT_EQ(model_ptrs, gcc_ptrs);
  EXPECT_EQ(model_ptrs, (absl::btree_set<int>{72, 76, 77, 81}));
}

// =============================================================================
// 4. Unit Tests: `CombineValueState` (`HOST_BITS_PER_WIDE_INT == 32`, `$sp`,
//    `LOAD_EXTEND_OP`, `STORE_FLAG_VALUE`, `GetLastValue`, `NumSignBitCopies`)
// =============================================================================

TEST(CombineModelUnitTest, ValueState32BitWideIntAndMipsMacros) {
  const CombineTargetConfig cfg =
      CombineTargetConfig::FromProfile({.optimize_level = 2, .c_flags = {"-O2", "-mips3"}});
  CombineValueState st;

  // `HOST_BITS_PER_WIDE_INT == 32` (`combine.c:6825-6828`): `DImode` short-circuits
  // immediately to `0xffffffffU` regardless of expression!
  EXPECT_EQ(st.NonzeroBits(MustParseExpr("(const_int 1)"), RtlMachineMode::kDi, cfg), 0xffffffffU);
  EXPECT_EQ(
      st.NonzeroBits(MustParseExpr("(and:DI (reg:DI 72) (const_int 7))"), RtlMachineMode::kDi, cfg),
      0xffffffffU);

  // `STACK_BOUNDARY == 64` (`mips.h:1831`, `combine.c:6867-6879`): `$sp` -> `~7U`.
  const UHostWideInt sp_nz =
      st.NonzeroBits(MustParseExpr("(reg:SI 29 $sp)"), RtlMachineMode::kSi, cfg);
  EXPECT_EQ(sp_nz, ~UHostWideInt{7U});
  EXPECT_EQ(sp_nz & 4U, 0U);  // Triggers `PLUS -> IOR` (`combine.c:3623-3626`)!

  // `LOAD_EXTEND_OP == ZERO_EXTEND` (`mips.h:1163`, `combine.c:6940`).
  EXPECT_EQ(st.NonzeroBits(MustParseExpr("(mem:QI (reg:SI 72))"), RtlMachineMode::kSi, cfg), 0xffU);
  EXPECT_EQ(st.NonzeroBits(MustParseExpr("(mem:HI (reg:SI 72))"), RtlMachineMode::kSi, cfg),
            0xffffU);

  // `STORE_FLAG_VALUE == 1` (`mips.h:2606`, `combine.c:6957`).
  EXPECT_EQ(
      st.NonzeroBits(MustParseExpr("(lt:SI (reg:SI 72) (reg:SI 73))"), RtlMachineMode::kSi, cfg),
      1U);

  // `NumSignBitCopies` (`combine.c:7178-7465`).
  EXPECT_EQ(st.NumSignBitCopies(MustParseExpr("(const_int 0)"), RtlMachineMode::kSi, cfg), 32);
  EXPECT_EQ(st.NumSignBitCopies(MustParseExpr("(const_int -1)"), RtlMachineMode::kSi, cfg), 32);
  EXPECT_EQ(st.NumSignBitCopies(MustParseExpr("(const_int 7)"), RtlMachineMode::kSi, cfg), 29);
  EXPECT_EQ(
      st.NumSignBitCopies(MustParseExpr("(sign_extend:SI (reg:QI 72))"), RtlMachineMode::kSi, cfg),
      25);
  EXPECT_EQ(
      st.NumSignBitCopies(MustParseExpr("(plus:SI (lt:SI (reg:SI 72) (reg:SI 73)) (const_int -1))"),
                          RtlMachineMode::kSi, cfg),
      32);

  // `GetLastValue` across `AdvanceLabelTick()` (`combine.c:10033`):
  // Single-set pseudo (`reg_n_sets[72] == 1`) survives label tick; multi-set (`73`) does not.
  st.reg_n_sets[72] = 1;
  st.reg_n_sets[73] = 2;
  const RtlExpr r72 = MustParseExpr("(reg:SI 72)");
  const RtlExpr r73 = MustParseExpr("(reg:SI 73)");
  const RtlExpr val_and = MustParseExpr("(and:SI (reg:SI 4 a0) (const_int 15))");
  st.RecordValueForReg(r72, /*insn_cuid=*/1, &val_and, cfg);
  st.RecordValueForReg(r73, /*insn_cuid=*/2, &val_and, cfg);
  st.subst_low_cuid = 5;
  EXPECT_EQ(st.NonzeroBits(r72, RtlMachineMode::kSi, cfg), 15U);
  EXPECT_EQ(st.NonzeroBits(r73, RtlMachineMode::kSi, cfg), 15U);
  st.AdvanceLabelTick();
  EXPECT_TRUE(st.GetLastValue(r72, cfg).has_value());
  EXPECT_FALSE(st.GetLastValue(r73, cfg).has_value());
  EXPECT_EQ(st.NonzeroBits(r72, RtlMachineMode::kSi, cfg), 15U);
  EXPECT_EQ(st.NonzeroBits(r73, RtlMachineMode::kSi, cfg), 0xffffffffU);
}

// =============================================================================
// 5. Unit & Differential Tests: `CanCombineP` & `CombinableI3Pat` Legality
// =============================================================================

TEST(CombineModelUnitTest, CanCombinePAndCombinableI3PatLegalityGuards) {
  const CombineTargetConfig cfg =
      CombineTargetConfig::FromProfile({.optimize_level = 2, .c_flags = {"-O2", "-mips1"}});

  // 1. Non-adjacent `MEM` load blocked by intervening `MEM` store (`use_crosses_set_p`),
  //    UNLESS `REG_EQUIV` note matches `src` (`combine.c:914-917`).
  {
    const RtlControlFlowGraph blocked_cfg = MakeSingleBlockCfg({
        "(set (reg:SI 72) (mem:SI (reg:SI 4 a0)))",
        "(set (mem:SI (reg:SI 5 a1)) (reg:SI 6 a2))",
        "(set (reg:SI 73) (plus:SI (reg:SI 72) (const_int 1)))",
    });
    EXPECT_FALSE(CanCombinePairInBlock(blocked_cfg.rpo_blocks[0], 0, 2, cfg));

    const RtlControlFlowGraph equiv_cfg = MakeSingleBlockCfg({
        "(set (reg:SI 72) (mem:SI (reg:SI 4 a0))) "
        "(expr_list:REG_EQUIV (mem:SI (reg:SI 4 a0)) (nil))",
        "(set (mem:SI (reg:SI 5 a1)) (reg:SI 6 a2))",
        "(set (reg:SI 73) (plus:SI (reg:SI 72) (const_int 1)))",
    });
    EXPECT_TRUE(CanCombinePairInBlock(equiv_cfg.rpo_blocks[0], 0, 2, cfg));
  }

  // 2. `CALL_INSN` barrier blocks non-constant `src` (`combine.c:929`), allows `CONST_INT`.
  {
    const RtlControlFlowGraph nonconst_call = MakeSingleBlockCfg({
        "(set (reg:SI 72) (plus:SI (reg:SI 74) (const_int 4)))",
        "(call (mem:QI (symbol_ref:SI \"foo\")) (const_int 0))",
        "(set (reg:SI 73) (plus:SI (reg:SI 72) (const_int 8)))",
    });
    EXPECT_FALSE(CanCombinePairInBlock(nonconst_call.rpo_blocks[0], 0, 2, cfg));

    const RtlControlFlowGraph const_call = MakeSingleBlockCfg({
        "(set (reg:SI 72) (const_int 12))",
        "(call (mem:QI (symbol_ref:SI \"foo\")) (const_int 0))",
        "(set (reg:SI 73) (plus:SI (reg:SI 74) (reg:SI 72)))",
    });
    EXPECT_TRUE(CanCombinePairInBlock(const_call.rpo_blocks[0], 0, 2, cfg));
  }

  // 3. `REG_NO_CONFLICT`, `REG_RETVAL`, `dest == $sp`, `PARALLEL` `CLOBBER` overlap,
  //    and intervening `UNSPEC_VOLATILE` (`volatile_insn_p`).
  {
    const RtlControlFlowGraph no_conflict = MakeSingleBlockCfg({
        "(set (reg:SI 72) (const_int 1))",
        "(set (reg:SI 73) (plus:SI (reg:SI 74) (reg:SI 72))) "
        "(expr_list:REG_NO_CONFLICT (reg:SI 72) (nil))",
    });
    EXPECT_FALSE(CanCombinePairInBlock(no_conflict.rpo_blocks[0], 0, 1, cfg));

    const RtlControlFlowGraph retval_blk = MakeSingleBlockCfg({
        "(set (reg:SI 72) (reg:SI 2 v0)) (expr_list:REG_RETVAL (const_int 0) (nil))",
        "(set (reg:SI 73) (plus:SI (reg:SI 72) (const_int 1)))",
    });
    EXPECT_FALSE(CanCombinePairInBlock(retval_blk.rpo_blocks[0], 0, 1, cfg));

    const RtlControlFlowGraph sp_dest = MakeSingleBlockCfg({
        "(set (reg:SI 29 $sp) (plus:SI (reg:SI 29 $sp) (const_int 16)))",
        "(set (reg:SI 73) (mem:SI (reg:SI 29 $sp)))",
    });
    EXPECT_FALSE(CanCombinePairInBlock(sp_dest.rpo_blocks[0], 0, 1, cfg));

    const RtlControlFlowGraph clobber_overlap = MakeSingleBlockCfg({
        "(set (reg:SI 72) (plus:SI (reg:SI 74) (const_int 1)))",
        "(parallel [(set (reg:SI 73) (plus:SI (reg:SI 72) (const_int 2))) "
        "(clobber (reg:SI 74))])",
    });
    EXPECT_FALSE(CanCombinePairInBlock(clobber_overlap.rpo_blocks[0], 0, 1, cfg));

    const RtlControlFlowGraph vol_insn = MakeSingleBlockCfg({
        "(set (reg:SI 72) (const_int 4))",
        "(unspec_volatile [(const_int 0)] 0)",
        "(set (reg:SI 73) (plus:SI (reg:SI 74) (reg:SI 72)))",
    });
    EXPECT_FALSE(CanCombinePairInBlock(vol_insn.rpo_blocks[0], 0, 2, cfg));
  }

  // 4. `CombinableI3Pat` (`combine.c:1073-1175`): `i1_not_in_src` aliasing and
  //    at-most-one `pi3dest_killed`.
  {
    CombineInsn i3;
    i3.pattern = MustParseExpr("(set (reg:SI 72) (plus:SI (reg:SI 72) (reg:SI 73)))");
    const RtlExpr r73 = MustParseExpr("(reg:SI 73)");
    const RtlExpr r72 = MustParseExpr("(reg:SI 72)");
    std::optional<RtlExpr> killed;
    EXPECT_TRUE(CombinableI3Pat(i3, &i3.pattern, r73, nullptr, false, &killed, cfg));
    ASSERT_TRUE(killed.has_value());
    EXPECT_EQ(*killed, r72);

    // Fan-in aliasing (`i1_not_in_src && reg_overlap_mentioned_p(i1dest, src)`).
    EXPECT_FALSE(CombinableI3Pat(i3, &i3.pattern, r73, &r72, /*i1_not_in_src=*/true, &killed, cfg));
  }
}

TEST(CombineModelUnitTest, HasExistingFlowStateCrossBlockNonzeroAndRegDeadAtP) {
  const CombineTargetConfig cfg =
      CombineTargetConfig::FromProfile({.optimize_level = 2, .c_flags = {"-O2", "-mips1"}});

  // 1. `HasExistingFlowState` (`function_hooks.cc:3228-3230`): `has_reg_dead || has_live_lengths`.
  RtlControlFlowGraph plain = MakeSingleBlockCfg({"(set (reg:SI 72) (const_int 1))"});
  EXPECT_FALSE(HasExistingFlowState(plain));
  plain.sideband.reg_live_length[72] = 2;
  EXPECT_TRUE(HasExistingFlowState(plain));

  RtlControlFlowGraph with_dead =
      MakeSingleBlockCfg({"(set (reg:SI 72) (reg:SI 73)) (expr_list:REG_DEAD (reg:SI 73) (nil))"});
  EXPECT_TRUE(HasExistingFlowState(with_dead));

  // 2. Cross-block `SetNonzeroBitsAndSignCopies` (`combine.c:718-790`) + `ResetForMainPass`.
  RtlControlFlowGraph diamond;
  diamond.pass = RtlPassKind::kFlow;
  RtlBasicBlock b0;
  b0.id = 0;
  b0.successors = {1, 2};
  b0.AddPatternOnly("(set (reg:SI 72) (const_int 3))");
  RtlBasicBlock b1;
  b1.id = 1;
  b1.AddPatternOnly("(set (reg:SI 72) (const_int 5))");
  RtlBasicBlock b2;
  b2.id = 2;
  b2.AddPatternOnly("(set (reg:SI 2 v0) (reg:SI 72))");
  diamond.rpo_blocks = {b0, b1, b2};
  CombineValueState st;
  st.InitFromCfg(diamond, cfg);
  st.SetNonzeroBitsAndSignCopies(MustParseExpr("(set (reg:SI 72) (const_int 3))"), cfg);
  st.SetNonzeroBitsAndSignCopies(MustParseExpr("(set (reg:SI 72) (const_int 5))"), cfg);
  st.ResetForMainPass();
  // Cross-block multi-set pseudo `72` unions nonzero bits `3 | 5 == 7`.
  EXPECT_EQ(st.NonzeroBits(MustParseExpr("(reg:SI 72)"), RtlMachineMode::kSi, cfg), 7U);

  // 3. `RegDeadAtP` (`combine.c:10193-10248`): respects `newpat_used_regs`, `CLOBBER`, `SET`,
  //    `REG_DEAD`, and `basic_block_live_at_start`.
  const RtlControlFlowGraph dead_cfg = MakeSingleBlockCfg({
      "(set (reg:SI 2 v0) (const_int 1))",
      "(set (reg:SI 72) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
      "(set (reg:SI 73) (plus:SI (reg:SI 72) (const_int 1)))",
  });
  const std::vector<CombineInsn> insns = BuildCombineInsnsFromBlock(dead_cfg.rpo_blocks[0]);
  const RtlExpr v0 = MustParseExpr("(reg:SI 2 v0)");
  HardRegSet empty_used;
  EXPECT_TRUE(st.RegDeadAtP(v0, insns, /*insn_idx=*/2, empty_used, cfg));
  EXPECT_FALSE(st.RegDeadAtP(v0, insns, /*insn_idx=*/0, empty_used, cfg));
  HardRegSet v0_used;
  v0_used.SetBit(2);
  EXPECT_FALSE(st.RegDeadAtP(v0, insns, /*insn_idx=*/2, v0_used, cfg));

  // 4. `ExpandFieldAssignment` (`combine.c:4959-4969`): moves same-word `SUBREG` to src.
  const RtlExpr subreg_set = MustParseExpr("(set (subreg:QI (reg:SI 72) 0) (reg:QI 73))");
  const RtlExpr expanded = ExpandFieldAssignment(subreg_set, cfg);
  EXPECT_EQ(expanded.SetDest(), MustParseExpr("(reg:SI 72)"));
  EXPECT_EQ(expanded.SetSrc().op, RtlOp::kSubreg);
  EXPECT_EQ(expanded.SetSrc().mode, RtlMachineMode::kSi);
}

TEST_F(CombineModelDifferentialTest, LiveCompiledMultiBlockFlowParity) {
  static constexpr std::string_view kSource = R"c(
extern int helper(int x);
int multi_block_sample(const signed char* a, const unsigned short* b,
                       volatile int* v, int n, float f) {
  int sum = 0;
  if (n > 0) {
    sum = a[n] + b[n] + *v + (int)f;
  } else {
    sum = helper(n + 3);
  }
  return sum;
}
)c";
  const CompilationProfile prof{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const CombineTargetConfig cfg = CombineTargetConfig::FromProfile(prof);
  const auto trace =
      hooks->TraceForwardCompilation(kSource, "multi_block_sample", prof.c_flags, "mb_parity");
  auto flow_it = trace.pass_snapshots.find(RtlPassKind::kFlow);
  ASSERT_NE(flow_it, trace.pass_snapshots.end());
  const RtlControlFlowGraph& flow_cfg = flow_it->second;
  ASSERT_GT(flow_cfg.rpo_blocks.size(), 1U);

  // 1. `SimulateRegScanPointerRegnos` parity vs live GCC `reg_scan` on real `.05.flow` CFG.
  EXPECT_EQ(SimulateRegScanPointerRegnos(flow_cfg), RunGccRegScanPointers(flow_cfg, prof));

  // 2. `RecogMipsInsnForCombine` parity vs live GCC `recog()` (`volatile_ok = 0`) on every
  //    instruction across all blocks (including the `volatile int* v` `mem/v` load!).
  bool saw_volatile_rejection = false;
  for (const RtlBasicBlock& blk : flow_cfg.rpo_blocks) {
    for (const RtlInsn& insn : blk.rtl_insns) {
      if (insn.loop_note_kind.has_value()) {
        continue;
      }
      absl::StatusOr<RtlPatternAndNotes> pn = insn.ParseExprAndNotes();
      ASSERT_TRUE(pn.ok()) << pn.status();
      if (pn->pattern.op == RtlOp::kUse || pn->pattern.op == RtlOp::kClobber ||
          pn->pattern.op == RtlOp::kAddrVec || pn->pattern.op == RtlOp::kAddrDiffVec) {
        continue;
      }
      const RecognizedInsn model = RecogMipsInsnForCombine(pn->pattern, cfg);
      const auto [gcc_code, gcc_clobbers] =
          RunGccRecogNoVolatile(pn->pattern.ToGccPrintRtlString(), prof);
      EXPECT_EQ(model.insn_code >= 0, gcc_code >= 0)
          << "Recog parity mismatch on live insn: " << insn.canonical_pattern;
      if (gcc_code < 0) {
        saw_volatile_rejection = true;
      } else {
        EXPECT_EQ(static_cast<int>(model.added_clobbers.size()), gcc_clobbers)
            << "Clobber parity mismatch on live insn: " << insn.canonical_pattern;
      }
    }
  }
  EXPECT_TRUE(saw_volatile_rejection);

  // 3. `BuildBlockLogLinks` parity vs live GCC `flow_analysis` `LOG_LINKS` across all blocks
  //    (verifying cross-block isolation and exact intra-block prepend order).
  const std::vector<std::vector<int>> gcc_flat_links = RunGccFlowLogLinks(flow_cfg, prof);
  size_t flat_offset = 0;
  for (size_t b = 0; b < flow_cfg.rpo_blocks.size(); ++b) {
    const std::vector<CombineInsn> blk_insns =
        BuildCombineInsnsFromBlock(flow_cfg.rpo_blocks[b], b);
    const std::vector<std::vector<int>> model_blk_links = BuildBlockLogLinks(blk_insns, cfg);
    size_t real_in_blk = 0;
    std::vector<int> local_to_flat(blk_insns.size(), -1);
    for (size_t i = 0; i < blk_insns.size(); ++i) {
      if (blk_insns[i].IsRealInsn()) {
        local_to_flat[i] = static_cast<int>(flat_offset + real_in_blk);
        ++real_in_blk;
      }
    }
    ASSERT_LE(flat_offset + real_in_blk, gcc_flat_links.size());
    for (size_t i = 0; i < blk_insns.size(); ++i) {
      if (!blk_insns[i].IsRealInsn()) {
        continue;
      }
      std::vector<int> expected_flat;
      for (int src_local : model_blk_links[i]) {
        expected_flat.push_back(local_to_flat[src_local]);
      }
      EXPECT_EQ(expected_flat, gcc_flat_links[local_to_flat[i]])
          << "Multi-block LOG_LINKS mismatch in block " << b << " insn " << i << ": "
          << flow_cfg.rpo_blocks[b].rtl_insns[i].canonical_pattern;
    }
    flat_offset += real_in_blk;
  }
}

// =============================================================================
// 6. Regression Tests (Increment 1 F2 Fixes: Recog, Subword Links, Value/Overlap)
// =============================================================================

TEST_F(CombineModelDifferentialTest, RecogMipsInsnForCombineRegressionParity) {
  struct RecogCase {
    std::string_view sexpr;
    std::vector<std::string> flags;
    bool expected_accept;
    int expected_clobbers;
  };
  const std::vector<RecogCase> cases = {
      // `movsi_ulw` & `movsi_usw` (`mips.md:2927-2980`).
      {"(set (reg:SI 72) (unspec [(mem:QI (reg:SI 4 a0))] 0))", {"-O2", "-mips1"}, true, 0},
      {"(set (reg:SI 72) (unspec [(mem:SI (reg:SI 4 a0))] 0))", {"-O2", "-mips1"}, false, 0},
      {"(set (mem:QI (reg:SI 4 a0)) (unspec [(reg:SI 72)] 1))", {"-O2", "-mips1"}, true, 0},
      {"(set (mem:QI (reg:SI 4 a0)) (unspec [(const_int 0)] 1))", {"-O2", "-mips1"}, true, 0},
      {"(set (mem:QI (reg:SI 4 a0)) (unspec [(const_int 5)] 1))", {"-O2", "-mips1"}, false, 0},
      // MIPS4 `nmsub.{s,d}` (`minus(reg, mult)`) & `nmadd.{s,d}` (`neg(plus(mult, reg))`).
      {"(set (reg:DF 72) (minus:DF (reg:DF 73) (mult:DF (reg:DF 74) (reg:DF 75))))",
       {"-O2", "-mips4"},
       true,
       0},
      {"(set (reg:SF 72) (minus:SF (reg:SF 73) (mult:SF (reg:SF 74) (reg:SF 75))))",
       {"-O2", "-mips4"},
       true,
       0},
      {"(set (reg:DF 72) (neg:DF (minus:DF (mult:DF (reg:DF 73) (reg:DF 74)) (reg:DF 75))))",
       {"-O2", "-mips4"},
       false,
       0},
      {"(set (reg:SF 72) (neg:SF (plus:SF (mult:SF (reg:SF 73) (reg:SF 74)) (reg:SF 75))))",
       {"-O2", "-mips4"},
       true,
       0},
      // `madsi` & `maddi` (`mips.md:1082-1151`): `match_dup 0` required!
      {"(set (reg:SI 72) (plus:SI (mult:SI (reg:SI 73) (reg:SI 74)) (reg:SI 72)))",
       {"-O2", "-mips1", "-mmad"},
       true,
       2},
      {"(set (reg:SI 72) (plus:SI (mult:SI (reg:SI 73) (reg:SI 74)) (reg:SI 75)))",
       {"-O2", "-mips1", "-mmad"},
       false,
       0},
      {"(set (reg:DI 72) (plus:DI (mult:DI (sign_extend:DI (reg:SI 73)) "
       "(sign_extend:DI (reg:SI 74))) (reg:DI 72)))",
       {"-O2", "-mips1", "-mmad"},
       true,
       1},
      {"(set (reg:DI 72) (plus:DI (mult:DI (sign_extend:DI (reg:SI 73)) "
       "(sign_extend:DI (reg:SI 74))) (reg:DI 75)))",
       {"-O2", "-mips1", "-mmad"},
       false,
       0},
      // `mulsi3_internal` vs `mulsi3_r4650` precedence under `-mmad` (`!is_r4000`).
      {"(set (reg:SI 72) (mult:SI (reg:SI 73) (reg:SI 74)))", {"-O2", "-mips1", "-mmad"}, true, 2},
      {"(parallel [(set (reg:SI 72) (mult:SI (reg:SI 73) (reg:SI 74))) "
       "(clobber (scratch:SI)) (clobber (scratch:SI)) (clobber (scratch:SI))])",
       {"-O2", "-mips1", "-mmad"},
       true,
       0},
      // `smulsi3_highpart` / `umulsi3_highpart` on 32-bit `-mips1` (all ISAs!).
      {"(set (reg:SI 72) (truncate:SI (lshiftrt:DI (mult:DI (sign_extend:DI (reg:SI 73)) "
       "(sign_extend:DI (reg:SI 74))) (const_int 32))))",
       {"-O2", "-mips1"},
       true,
       2},
      {"(set (reg:SI 72) (truncate:SI (lshiftrt:DI (mult:DI (zero_extend:DI (reg:SI 73)) "
       "(zero_extend:DI (reg:SI 74))) (const_int 32))))",
       {"-O2", "-mips1"},
       true,
       2},
      // Strict `PARALLEL` checks: reject illegal `(parallel [(set (pc) ...) (set ...)])`,
      // bare `(call ...)`, bare `(set dst (call ...))`, bare `(parallel [(return)])`;
      // accept valid 2-elem `tablejump`, `call_internal1`, `call_value_internal1`, `return`.
      {"(parallel [(set (pc) (label_ref 1)) (set (reg:SI 72) (const_int 0))])",
       {"-O2", "-mips1"},
       false,
       0},
      {"(parallel [(set (pc) (reg:SI 72)) (use (label_ref 1))])", {"-O2", "-mips1"}, true, 0},
      {"(call (mem:QI (symbol_ref:SI \"foo\")) (const_int 0))", {"-O2", "-mips1"}, false, 0},
      {"(set (reg:SI 2 v0) (call (mem:QI (symbol_ref:SI \"foo\")) (const_int 0)))",
       {"-O2", "-mips1"},
       false,
       0},
      {"(parallel [(call (mem:QI (symbol_ref:SI \"foo\")) (const_int 0)) (clobber (reg:SI 31))])",
       {"-O2", "-mips1"},
       true,
       0},
      {"(parallel [(set (reg:SI 2 v0) (call (mem:QI (symbol_ref:SI \"foo\")) (const_int 0))) "
       "(clobber (reg:SI 31))])",
       {"-O2", "-mips1"},
       true,
       0},
      {"(parallel [(return)])", {"-O2", "-mips1"}, false, 0},
      {"(parallel [(return) (use (reg:SI 31))])", {"-O2", "-mips1"}, true, 0},
      // `LEGITIMATE_PIC_OPERAND_P` & `mips_const_double_ok` (`recog.c:767-772`).
      {"(set (reg:SI 72) (const:SI (plus:SI (symbol_ref:SI \"g\") (const_int 70000))))",
       {"-O2", "-mips1", "-fpic"},
       false,
       0},
      {"(set (reg:SI 72) (const:SI (plus:SI (symbol_ref:SI \"g\") (const_int 16))))",
       {"-O2", "-mips1", "-fpic"},
       true,
       0},
      {"(set (reg:SF 72) (const_double:SF (cc0) 0 1072693248))", {"-O2", "-mips1"}, true, 0},
      {"(set (reg:SF 72) (const_double:SF (cc0) 0 2146435072))", {"-O2", "-mips1"}, false, 0},
  };

  for (const RecogCase& tc : cases) {
    const CompilationProfile prof{.optimize_level = 2, .c_flags = tc.flags};
    const CombineTargetConfig cfg = CombineTargetConfig::FromProfile(prof);
    const RtlExpr pat = MustParseExpr(tc.sexpr);
    const RecognizedInsn model = RecogMipsInsnForCombine(pat, cfg);
    const auto [gcc_code, gcc_clobbers] = RunGccRecogNoVolatile(tc.sexpr, prof);
    EXPECT_EQ(model.insn_code >= 0, tc.expected_accept) << "Model mismatch on: " << tc.sexpr;
    EXPECT_EQ(gcc_code >= 0, tc.expected_accept) << "GCC expectation mismatch on: " << tc.sexpr;
    EXPECT_EQ(model.insn_code >= 0, gcc_code >= 0) << "Parity mismatch on: " << tc.sexpr;
    if (tc.expected_accept) {
      EXPECT_EQ(static_cast<int>(model.added_clobbers.size()), tc.expected_clobbers)
          << "Model clobbers mismatch on: " << tc.sexpr;
      EXPECT_EQ(static_cast<int>(model.added_clobbers.size()), gcc_clobbers)
          << "GCC clobbers parity mismatch on: " << tc.sexpr;
    }
  }

  // Overflow-free `IsSmallInt` / `IsLargeInt` at 32-bit boundary values (`INT32_MAX`/`INT32_MIN`).
  EXPECT_FALSE(IsSmallInt(0x7fffffff));
  EXPECT_TRUE(IsLargeInt(0x7fffffff));
  EXPECT_FALSE(IsSmallInt(-0x80000000LL));
  EXPECT_FALSE(IsLargeInt(-0x80000000LL));
  EXPECT_TRUE(IsSmallInt(-32768));
  EXPECT_FALSE(IsLargeInt(-32768));
  EXPECT_FALSE(IsSmallInt(-32769));
  EXPECT_TRUE(IsLargeInt(-32769));
  EXPECT_TRUE(IsSmallInt(32767));
  EXPECT_FALSE(IsLargeInt(32767));
  EXPECT_FALSE(IsSmallInt(32768));
  EXPECT_FALSE(IsLargeInt(32768));
  EXPECT_FALSE(IsLargeInt(0x10000));
  EXPECT_TRUE(IsLargeInt(0x10001));
}

TEST_F(CombineModelDifferentialTest, BuildBlockLogLinksSubwordSubregParity) {
  const CompilationProfile prof{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const CombineTargetConfig cfg = CombineTargetConfig::FromProfile(prof);

  // Subword `SUBREG` dest `(set (subreg:QI (reg:SI 72) 0) ...)`: same word count
  // (`1 == 1`), so `flow.c:2585-2606` does NOT mark `r72` used and produces NO
  // `LOG_LINK` from insn 0 to insn 1! Use a volatile load at insn 0 so live GCC
  // `flow_analysis` does not DCE insn 0 when verifying exact link parity.
  {
    const RtlControlFlowGraph rtl_cfg = MakeSingleBlockCfg({
        "(set (reg:SI 72) (mem/v:SI (reg:SI 4 a0)))",
        "(set (subreg:QI (reg:SI 72) 0) (reg:QI 73))",
        "(set (reg:SI 2 v0) (reg:SI 72))",
        "(use (reg:SI 2 v0))",
    });
    const std::vector<CombineInsn> insns = BuildCombineInsnsFromBlock(rtl_cfg.rpo_blocks[0]);
    const std::vector<std::vector<int>> model_links = BuildBlockLogLinks(insns, cfg);
    const std::vector<std::vector<int>> gcc_links = RunGccFlowLogLinks(rtl_cfg, prof);
    ASSERT_EQ(model_links.size(), gcc_links.size());
    EXPECT_TRUE(model_links[1].empty());
    EXPECT_EQ(model_links[2], std::vector<int>({1}));
    for (size_t i = 0; i < model_links.size(); ++i) {
      EXPECT_EQ(model_links[i], gcc_links[i]) << "Subword SUBREG LOG_LINKS mismatch at insn " << i;
    }
  }

  // Multi-word `SUBREG` dest `(set (subreg:SI (reg:DI 74) 0) ...)` on 32-bit MIPS:
  // `RegWordCount(DI) == 2 > RegWordCount(SI) == 1`, so `r74` IS marked used and
  // insn 1 DOES receive a `LOG_LINK` to insn 0!
  {
    const RtlControlFlowGraph rtl_cfg = MakeSingleBlockCfg({
        "(set (reg:DI 74) (const_int 0))",
        "(set (subreg:SI (reg:DI 74) 0) (reg:SI 4 a0))",
        "(set (reg:DI 2 v0) (reg:DI 74))",
        "(use (reg:DI 2 v0))",
    });
    const std::vector<CombineInsn> insns = BuildCombineInsnsFromBlock(rtl_cfg.rpo_blocks[0]);
    const std::vector<std::vector<int>> model_links = BuildBlockLogLinks(insns, cfg);
    const std::vector<std::vector<int>> gcc_links = RunGccFlowLogLinks(rtl_cfg, prof);
    ASSERT_EQ(model_links.size(), gcc_links.size());
    EXPECT_EQ(model_links[1], std::vector<int>({0}));
    EXPECT_EQ(model_links[2], std::vector<int>({1}));
    for (size_t i = 0; i < model_links.size(); ++i) {
      EXPECT_EQ(model_links[i], gcc_links[i])
          << "Multi-word SUBREG LOG_LINKS mismatch at insn " << i;
    }
  }
}

TEST(CombineModelUnitTest, OverlapNoteStoresExpandAndSignCopiesRegressions) {
  const CombineTargetConfig cfg =
      CombineTargetConfig::FromProfile({.optimize_level = 2, .c_flags = {"-O2", "-mips1"}});

  // 1. `RegOverlapMentionedP` hard-reg `SUBREG_WORD` & `MEM` (`rtlanal.c:708-720, 780-820`).
  const RtlExpr sub_a0_w1 = MustParseExpr("(subreg:SI (reg:DI 4 a0) 1)");
  const RtlExpr reg_a0 = MustParseExpr("(reg:SI 4 a0)");
  const RtlExpr reg_a1 = MustParseExpr("(reg:SI 5 a1)");
  EXPECT_FALSE(RegOverlapMentionedP(sub_a0_w1, reg_a0, cfg));
  EXPECT_TRUE(RegOverlapMentionedP(sub_a0_w1, reg_a1, cfg));
  EXPECT_FALSE(RegOverlapMentionedP(reg_a0, sub_a0_w1, cfg));
  EXPECT_TRUE(RegOverlapMentionedP(reg_a1, sub_a0_w1, cfg));
  EXPECT_TRUE(RegOverlapMentionedP(MustParseExpr("(mem:SI (reg:SI 4 a0))"),
                                   MustParseExpr("(set (reg:SI 2 v0) (mem:SI (reg:SI 5 a1)))"),
                                   cfg));
  EXPECT_FALSE(RegOverlapMentionedP(MustParseExpr("(mem:SI (reg:SI 4 a0))"),
                                    MustParseExpr("(set (reg:SI 2 v0) (reg:SI 5 a1))"), cfg));

  // 2. `RegReferencedP` word-count `SUBREG` rule (`rtlanal.c:347-357`).
  const RtlExpr r72 = MustParseExpr("(reg:SI 72)");
  const RtlExpr r73 = MustParseExpr("(reg:QI 73)");
  const RtlExpr subword_set = MustParseExpr("(set (subreg:QI (reg:SI 72) 0) (reg:QI 73))");
  EXPECT_FALSE(RegReferencedP(r72, subword_set, cfg));
  EXPECT_TRUE(RegReferencedP(r73, subword_set, cfg));
  EXPECT_TRUE(RegReferencedP(MustParseExpr("(reg:DI 72)"),
                             MustParseExpr("(set (subreg:SI (reg:DI 72) 0) (reg:SI 73))"), cfg));

  // 3. `NoteStores` pseudo-`SUBREG` unwrapping in `SetNonzeroBitsAndSignCopies`.
  {
    RtlControlFlowGraph diamond;
    diamond.pass = RtlPassKind::kFlow;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1, 2};
    b0.AddPatternOnly("(set (subreg:QI (reg:SI 72) 0) (const_int 3))");
    RtlBasicBlock b1;
    b1.id = 1;
    b1.AddPatternOnly("(set (reg:SI 72) (const_int 5))");
    RtlBasicBlock b2;
    b2.id = 2;
    b2.AddPatternOnly("(set (reg:SI 2 v0) (reg:SI 72))");
    diamond.rpo_blocks = {b0, b1, b2};
    CombineValueState st;
    st.InitFromCfg(diamond, cfg);
    st.SetNonzeroBitsAndSignCopies(MustParseExpr("(set (subreg:QI (reg:SI 72) 0) (const_int 3))"),
                                   cfg);
    st.SetNonzeroBitsAndSignCopies(MustParseExpr("(set (reg:SI 72) (const_int 5))"), cfg);
    st.ResetForMainPass();
    EXPECT_EQ(st.NonzeroBits(r72, RtlMachineMode::kSi, cfg), 7U);
  }

  // 4. `ExpandFieldAssignment` on `STRICT_LOW_PART` and `ZERO_EXTRACT` (`combine.c:4918-5006`),
  //    plus `CombinableI3Pat` `SUBST(*loc, set)` write-back (`combine.c:1090`).
  {
    const RtlExpr slp =
        MustParseExpr("(set (strict_low_part (subreg:QI (reg:SI 72) 0)) (reg:QI 73))");
    const RtlExpr slp_exp = ExpandFieldAssignment(slp, cfg);
    EXPECT_EQ(slp_exp.SetDest(), r72);
    EXPECT_EQ(slp_exp.SetSrc().op, RtlOp::kIor);
    EXPECT_EQ(slp_exp.SetSrc().children[0], MustParseExpr("(and:SI (reg:SI 72) (const_int -256))"));
    EXPECT_EQ(slp_exp.SetSrc().children[1],
              MustParseExpr("(and:SI (subreg:SI (reg:QI 73) 0) (const_int 255))"));

    const RtlExpr zext = MustParseExpr(
        "(set (zero_extract:SI (reg:SI 72) (const_int 8) (const_int 8)) (reg:SI 73))");
    const RtlExpr zext_exp = ExpandFieldAssignment(zext, cfg);
    EXPECT_EQ(zext_exp.SetDest(), r72);
    EXPECT_EQ(zext_exp.SetSrc().op, RtlOp::kIor);
    EXPECT_EQ(zext_exp.SetSrc().children[0],
              MustParseExpr("(and:SI (reg:SI 72) (const_int -65281))"));
    EXPECT_EQ(zext_exp.SetSrc().children[1],
              MustParseExpr("(ashift:SI (and:SI (reg:SI 73) (const_int 255)) (const_int 8))"));

    // Write-back via `CombinableI3Pat` mutates `i3.pattern` AND records `pi3dest_killed = r72`.
    CombineInsn i3;
    i3.pattern = slp;
    std::optional<RtlExpr> killed;
    EXPECT_TRUE(CombinableI3Pat(i3, &i3.pattern, MustParseExpr("(reg:QI 73)"), nullptr, false,
                                &killed, cfg));
    EXPECT_EQ(i3.pattern, slp_exp);
    ASSERT_TRUE(killed.has_value());
    EXPECT_EQ(*killed, r72);
  }

  // 5. `RecordDeadAndSetRegs` lowpart `SUBREG` dest (`combine.c:9878-9885`) &
  //    `GetLastValue` backward fallback scan (`combine.c:10045-10087`).
  {
    CombineValueState st;
    st.reg_n_sets[72] = 2;
    CombineInsn def0;
    def0.cuid = 1;
    def0.pattern = MustParseExpr("(set (reg:SI 72) (const_int 3))");
    CombineInsn use_insn;
    use_insn.cuid = 2;
    use_insn.pattern = MustParseExpr("(use (reg:SI 4 a0))");
    CombineInsn def1;
    def1.cuid = 3;
    def1.pattern = MustParseExpr("(set (subreg:QI (reg:SI 72) 0) (const_int 7))");
    CombineInsn consumer;
    consumer.cuid = 4;
    consumer.pattern = MustParseExpr("(set (reg:SI 74) (plus:SI (reg:SI 72) (const_int 1)))");
    const std::vector<CombineInsn> stream = {def0, use_insn, def1, consumer};

    st.RecordDeadAndSetRegs(def0, cfg);
    st.RecordDeadAndSetRegs(def1, cfg);
    st.subst_low_cuid = 5;
    EXPECT_EQ(st.NonzeroBits(r72, RtlMachineMode::kSi, cfg), 7U);

    // Now simulate `last_cuid (3) >= subst_low_cuid (2)`: backward scan from `consumer` (idx 3)
    // skips `def1` (`cuid 3 >= 2`) and `use_insn` (`USE`), recovering `def0` (`const_int 3`).
    st.subst_low_cuid = 2;
    EXPECT_FALSE(st.GetLastValue(r72, cfg).has_value());
    const std::optional<RtlExpr> recovered =
        st.GetLastValue(r72, cfg, stream, /*subst_insn_idx=*/3, /*subst_prev_insn_absent=*/false);
    ASSERT_TRUE(recovered.has_value());
    EXPECT_EQ(*recovered, MustParseExpr("(const_int 3)"));
    EXPECT_FALSE(
        st.GetLastValue(r72, cfg, stream, /*subst_insn_idx=*/3, /*subst_prev_insn_absent=*/true)
            .has_value());
  }

  // 6. `NumSignBitCopies` for `ROTATE`, `ROTATERT`, `MULT`, `UDIV`, `UMOD`, `DIV`, `MOD`.
  {
    CombineValueState st;
    // `sign_extend:SI (reg:QI 72)` has 25 sign bit copies.
    const std::string sext_qi = "(sign_extend:SI (reg:QI 72))";
    EXPECT_EQ(st.NumSignBitCopies(MustParseExpr("(rotate:SI " + sext_qi + " (const_int 4))"),
                                  RtlMachineMode::kSi, cfg),
              21);
    EXPECT_EQ(st.NumSignBitCopies(MustParseExpr("(rotatert:SI " + sext_qi + " (const_int 28))"),
                                  RtlMachineMode::kSi, cfg),
              21);
    // `MULT`: `bitwidth - (32 - 25) - (32 - 25) = 18`; with `op1` bit 0 set (`sext_qi`),
    // `combine.c:7385-7386` subtracts 1 -> 17; with `op1 = (const_int 4)` (29 copies, bit 0 == 0),
    // `32 - 7 - 3 = 22` without subtracting 1.
    EXPECT_EQ(st.NumSignBitCopies(MustParseExpr("(mult:SI " + sext_qi + " " + sext_qi + ")"),
                                  RtlMachineMode::kSi, cfg),
              17);
    EXPECT_EQ(st.NumSignBitCopies(MustParseExpr("(mult:SI " + sext_qi + " (const_int 4))"),
                                  RtlMachineMode::kSi, cfg),
              22);
    EXPECT_EQ(st.NumSignBitCopies(MustParseExpr("(udiv:SI " + sext_qi + " (reg:SI 73))"),
                                  RtlMachineMode::kSi, cfg),
              25);
    EXPECT_EQ(st.NumSignBitCopies(MustParseExpr("(umod:SI (reg:SI 73) " + sext_qi + ")"),
                                  RtlMachineMode::kSi, cfg),
              25);
    // `DIV`/`MOD` with positive divisor (`const_int 4`) keep exact count; negative/unknown
    // divisor (`reg:SI 73` / `sext_qi`) subtracts 1.
    EXPECT_EQ(st.NumSignBitCopies(MustParseExpr("(div:SI " + sext_qi + " (const_int 4))"),
                                  RtlMachineMode::kSi, cfg),
              25);
    EXPECT_EQ(st.NumSignBitCopies(MustParseExpr("(div:SI " + sext_qi + " (reg:SI 73))"),
                                  RtlMachineMode::kSi, cfg),
              24);
    EXPECT_EQ(st.NumSignBitCopies(MustParseExpr("(mod:SI (reg:SI 73) (const_int 4))"),
                                  RtlMachineMode::kSi, cfg),
              29);
    EXPECT_EQ(st.NumSignBitCopies(MustParseExpr("(mod:SI (reg:SI 73) " + sext_qi + ")"),
                                  RtlMachineMode::kSi, cfg),
              24);
  }
}

// =============================================================================
// 7. Increment 2A Differential & Unit Tests: `Subst`, `SimplifyRtx`,
//    `MakeCompoundOperation`, `MakeExtraction`, `GenLowpartForCombine`, &
//    `FindSplitPoint`
// =============================================================================

TEST_F(CombineModelDifferentialTest, SimplifyRtxLiveGccParity) {
  struct SimplifyCase {
    std::string_view label;
    std::string_view sexpr;
    std::vector<std::string> flags;
  };
  const std::vector<SimplifyCase> cases = {
      // 1. Verbatim De Morgan `combine.c:3379-3404`.
      {"demorgan_not_ior", "(not:SI (ior:SI (reg:SI 72) (reg:SI 73)))", {"-O2", "-mips1"}},
      {"demorgan_not_and", "(not:SI (and:SI (reg:SI 72) (reg:SI 73)))", {"-O2", "-mips1"}},
      {"demorgan_not_ior_not",
       "(not:SI (ior:SI (not:SI (reg:SI 72)) (reg:SI 73)))",
       {"-O2", "-mips1"}},
      // 2. `STACK_BOUNDARY=64` `PLUS -> IOR` (`combine.c:3623-3626`) vs non-disjoint `PLUS`.
      {"sp_plus_4_to_ior", "(plus:SI (reg:SI 29 $sp) (const_int 4))", {"-O2", "-mips1"}},
      {"reg_plus_4_stays_plus", "(plus:SI (reg:SI 72) (const_int 4))", {"-O2", "-mips1"}},
      {"disjoint_and_plus_to_ior",
       "(plus:SI (and:SI (reg:SI 72) (const_int 1)) (and:SI (reg:SI 73) (const_int 2)))",
       {"-O2", "-mips1"}},
      // 3. `LOAD_EXTEND_OP == ZERO_EXTEND` `SimplifySet` (`combine.c:4412-4424`).
      {"load_extend_subreg_mem_qi",
       "(set (reg:SI 72) (subreg:SI (mem:QI (reg:SI 4 a0)) 0))",
       {"-O2", "-mips1"}},
      {"load_extend_subreg_mem_hi",
       "(set (reg:SI 72) (subreg:SI (mem:HI (reg:SI 4 a0)) 0))",
       {"-O2", "-mips1"}},
      // 4. `STORE_FLAG_VALUE == 1` collapses (`3633`, `3713-3760`, `4731`, `9389`).
      {"sfv_xor_eq_1",
       "(xor:SI (eq:SI (reg:SI 72) (const_int 0)) (const_int 1))",
       {"-O2", "-mips1"}},
      {"sfv_eq_lt_0", "(eq:SI (lt:SI (reg:SI 72) (reg:SI 73)) (const_int 0))", {"-O2", "-mips1"}},
      {"sfv_minus_1_lt",
       "(minus:SI (const_int 1) (lt:SI (reg:SI 72) (reg:SI 73)))",
       {"-O2", "-mips1"}},
      {"sfv_ne_bit0_0",
       "(ne:SI (and:SI (reg:SI 72) (const_int 1)) (const_int 0))",
       {"-O2", "-mips1"}},
      {"sfv_eq_bit0_0",
       "(eq:SI (and:SI (reg:SI 72) (const_int 1)) (const_int 0))",
       {"-O2", "-mips1"}},
      // 5. `MakeCompoundOperation` / `MakeExtraction` inside `SimplifySet`.
      {"sign_ext_load_qi",
       "(set (reg:SI 72) (ashiftrt:SI (ashift:SI (subreg:SI (mem:QI (reg:SI 4 a0)) 0) "
       "(const_int 24)) (const_int 24)))",
       {"-O2", "-mips1"}},
      {"sign_ext_reg_qi",
       "(set (reg:SI 72) (ashiftrt:SI (ashift:SI (reg:SI 73) (const_int 24)) (const_int 24)))",
       {"-O2", "-mips1"}},
      {"zero_ext_reg_qi",
       "(set (reg:SI 72) (and:SI (reg:SI 73) (const_int 255)))",
       {"-O2", "-mips1"}},
      // 6. `SimplifyComparison` (`combine.c:8716-9697`).
      {"cmp_ltu_1_to_eq_0", "(ltu:SI (reg:SI 72) (const_int 1))", {"-O2", "-mips1"}},
      {"cmp_lt_5_to_le_4", "(lt:SI (reg:SI 72) (const_int 5))", {"-O2", "-mips1"}},
      {"cmp_eq_xor_0", "(eq:SI (xor:SI (reg:SI 72) (reg:SI 73)) (const_int 0))", {"-O2", "-mips1"}},
      {"cmp_ne_lt_0", "(ne:SI (lt:SI (reg:SI 72) (reg:SI 73)) (const_int 0))", {"-O2", "-mips1"}},
      {"cmp_eq_minus_0",
       "(eq:SI (minus:SI (reg:SI 72) (reg:SI 73)) (const_int 0))",
       {"-O2", "-mips1"}},
      {"cmp_le_0_pos_to_eq_0",
       "(le:SI (and:SI (reg:SI 72) (const_int 255)) (const_int 0))",
       {"-O2", "-mips1"}},
      // 7. `SimplifyShiftConst` (`SHIFT_COUNT_TRUNCATED == 1`, nested shifts & masks).
      {"shift_nested_ashift",
       "(ashift:SI (ashift:SI (reg:SI 72) (const_int 2)) (const_int 3))",
       {"-O2", "-mips1"}},
      {"shift_lshiftrt_and",
       "(lshiftrt:SI (and:SI (reg:SI 72) (const_int 255)) (const_int 4))",
       {"-O2", "-mips1"}},
      {"shift_count_truncated",
       "(ashift:SI (reg:SI 72) (and:SI (reg:SI 73) (const_int 31)))",
       {"-O2", "-mips1"}},
      {"shift_ashiftrt_pos_to_lshiftrt",
       "(ashiftrt:SI (and:SI (reg:SI 72) (const_int 255)) (const_int 2))",
       {"-O2", "-mips1"}},
      // 8. `HOST_BITS_PER_WIDE_INT == 32` `DImode` non-folding parity under `-mips3`.
      {"di_sp_plus_4_no_ior", "(plus:DI (reg:DI 29 $sp) (const_int 4))", {"-O2", "-mips3"}},
      {"di_reg_plus_4", "(plus:DI (reg:DI 72) (const_int 4))", {"-O2", "-mips3"}},
      // 9. `SimplifyIfThenElse`: store-flag, `ABS`, `SMAX`/`SMIN`, single-bit shift, branch swap.
      {"ite_store_flag_true",
       "(if_then_else:SI (eq (reg:SI 72) (const_int 0)) (const_int 1) (const_int 0))",
       {"-O2", "-mips1"}},
      {"ite_store_flag_false",
       "(if_then_else:SI (ne (reg:SI 72) (const_int 0)) (const_int 0) (const_int 1))",
       {"-O2", "-mips1"}},
      {"ite_abs",
       "(if_then_else:SI (ge (reg:SI 72) (const_int 0)) (reg:SI 72) (neg:SI (reg:SI 72)))",
       {"-O2", "-mips1"}},
      {"ite_smax",
       "(if_then_else:SI (ge (reg:SI 72) (reg:SI 73)) (reg:SI 72) (reg:SI 73))",
       {"-O2", "-mips1"}},
      {"ite_smin",
       "(if_then_else:SI (lt (reg:SI 72) (reg:SI 73)) (reg:SI 72) (reg:SI 73))",
       {"-O2", "-mips1"}},
      {"ite_bit_to_shift",
       "(if_then_else:SI (ne (and:SI (reg:SI 72) (const_int 1)) (const_int 0)) (const_int 8) "
       "(const_int 0))",
       {"-O2", "-mips1"}},
      {"ite_branch_pc_canon",
       "(if_then_else (eq (reg:SI 72) (const_int 0)) (pc) (label_ref 0))",
       {"-O2", "-mips1"}},
      // 10. `SimplifyLogical`, `ApplyDistributiveLaw`, & associative constant folding.
      {"logical_and_xor_same",
       "(and:SI (xor:SI (reg:SI 72) (reg:SI 73)) (reg:SI 72))",
       {"-O2", "-mips1"}},
      {"logical_and_ior_absorb",
       "(and:SI (ior:SI (reg:SI 72) (reg:SI 73)) (reg:SI 72))",
       {"-O2", "-mips1"}},
      {"logical_ior_and_absorb",
       "(ior:SI (and:SI (reg:SI 72) (reg:SI 73)) (reg:SI 72))",
       {"-O2", "-mips1"}},
      {"logical_xor_double_not",
       "(xor:SI (not:SI (reg:SI 72)) (not:SI (reg:SI 73)))",
       {"-O2", "-mips1"}},
      {"logical_ior_to_rotate",
       "(ior:SI (ashift:SI (reg:SI 72) (const_int 8)) (lshiftrt:SI (reg:SI 72) (const_int 24)))",
       {"-O2", "-mips1"}},
      {"logical_xor_signbit_1",
       "(xor:SI (lshiftrt:SI (reg:SI 72) (const_int 31)) (const_int 1))",
       {"-O2", "-mips1"}},
      {"dist_ior_and",
       "(ior:SI (and:SI (reg:SI 72) (const_int 15)) (and:SI (reg:SI 73) (const_int 15)))",
       {"-O2", "-mips1"}},
      {"assoc_plus_const",
       "(plus:SI (plus:SI (reg:SI 72) (const_int 4)) (const_int 8))",
       {"-O2", "-mips1"}},
      {"assoc_and_const",
       "(and:SI (and:SI (reg:SI 72) (const_int 255)) (const_int 15))",
       {"-O2", "-mips1"}},
      {"minus_and_negpow2",
       "(minus:SI (reg:SI 72) (and:SI (reg:SI 72) (const_int -16)))",
       {"-O2", "-mips1"}},
      // 11. `SUBREG(MEM)` endian offset (`-meb` vs `-mel`) & `WORD_REGISTER_OPERATIONS`
      // `SimplifySet`.
      {"subreg_mem_qi_be", "(subreg:QI (mem:SI (reg:SI 4 a0)) 0)", {"-O2", "-mips1", "-meb"}},
      {"subreg_mem_qi_le", "(subreg:QI (mem:SI (reg:SI 4 a0)) 0)", {"-O2", "-mips1", "-mel"}},
      {"subreg_mem_hi_be", "(subreg:HI (mem:SI (reg:SI 4 a0)) 0)", {"-O2", "-mips1", "-meb"}},
      {"subreg_mem_hi_le", "(subreg:HI (mem:SI (reg:SI 4 a0)) 0)", {"-O2", "-mips1", "-mel"}},
      {"set_word_reg_ops_subreg",
       "(set (reg:QI 72) (subreg:QI (plus:SI (reg:SI 73) (reg:SI 74)) 0))",
       {"-O2", "-mips1"}},
      {"set_make_field_assign",
       "(set (reg:SI 72) (ior:SI (and:SI (reg:SI 72) (const_int -256)) "
       "(and:SI (reg:SI 73) (const_int 255))))",
       {"-O2", "-mips1"}},
      // 12. Extra `SimplifyComparison` edge cases.
      {"cmp_sign_bit_and",
       "(eq:SI (and:SI (reg:SI 72) (const_int -2147483648)) (const_int 0))",
       {"-O2", "-mips1"}},
      {"cmp_sign_bit_lshiftrt",
       "(ne:SI (lshiftrt:SI (reg:SI 72) (const_int 31)) (const_int 0))",
       {"-O2", "-mips1"}},
      {"cmp_eq_plus_const",
       "(eq:SI (plus:SI (reg:SI 72) (const_int 4)) (const_int 10))",
       {"-O2", "-mips1"}},
      {"cmp_ltu_signbit", "(ltu:SI (reg:SI 72) (const_int -2147483648))", {"-O2", "-mips1"}},
      {"cmp_geu_signbit", "(geu:SI (reg:SI 72) (const_int -2147483648))", {"-O2", "-mips1"}},
      {"cmp_gtu_0", "(gtu:SI (reg:SI 72) (const_int 0))", {"-O2", "-mips1"}},
      {"cmp_leu_0", "(leu:SI (reg:SI 72) (const_int 0))", {"-O2", "-mips1"}},
      {"cmp_ge_5", "(ge:SI (reg:SI 72) (const_int 5))", {"-O2", "-mips1"}},
      {"cmp_eq_not", "(eq:SI (not:SI (reg:SI 72)) (const_int 5))", {"-O2", "-mips1"}},
      {"cmp_eq_neg", "(eq:SI (neg:SI (reg:SI 72)) (const_int 5))", {"-O2", "-mips1"}},
      // 13. Additional fold, shift, force_to_mode, and comparison parity cases.
      {"plus_same_to_ashift_1", "(plus:SI (reg:SI 72) (reg:SI 72))", {"-O2", "-mips1"}},
      {"plus_ashift_neg_cancel",
       "(plus:SI (ashift:SI (reg:SI 72) (const_int 1)) (neg:SI (reg:SI 72)))",
       {"-O2", "-mips1"}},
      {"plus_mult_merge",
       "(plus:SI (mult:SI (reg:SI 72) (const_int 2)) (reg:SI 72))",
       {"-O2", "-mips1"}},
      {"minus_ashift_cancel",
       "(minus:SI (ashift:SI (reg:SI 72) (const_int 1)) (reg:SI 72))",
       {"-O2", "-mips1"}},
      {"mult_pow2_to_ashift", "(mult:SI (reg:SI 72) (const_int 8))", {"-O2", "-mips1"}},
      {"not_subreg_ashift_1",
       "(not:QI (subreg:QI (ashift:SI (const_int 1) (reg:SI 72)) 0))",
       {"-O2", "-mips1"}},
      {"shift_minus_ashiftrt_to_gt",
       "(lshiftrt:SI (minus:SI (ashiftrt:SI (reg:SI 72) (const_int 31)) (reg:SI 72)) (const_int "
       "31))",
       {"-O2", "-mips1"}},
      {"force_to_mode_and_rotate",
       "(and:SI (rotate:SI (reg:SI 72) (const_int 4)) (const_int 15))",
       {"-O2", "-mips1"}},
      {"force_to_mode_not_lshiftrt",
       "(and:SI (not:SI (lshiftrt:SI (reg:SI 72) (const_int 4))) (const_int 15))",
       {"-O2", "-mips1"}},
      {"cmp_and_subreg_mask_qi",
       "(lt:SI (and:SI (subreg:SI (reg:QI 72) 0) (const_int 255)) "
       "(and:SI (subreg:SI (reg:QI 73) 0) (const_int 255)))",
       {"-O2", "-mips1"}},
      {"cmp_and_lshiftrt_cmp_1",
       "(eq:SI (and:SI (lshiftrt:SI (lt:SI (reg:SI 72) (reg:SI 73)) (const_int 0)) (const_int 1)) "
       "(const_int 0))",
       {"-O2", "-mips1"}},
      {"ashift_nested_var_const",
       "(ashift:SI (ashift:SI (reg:SI 72) (reg:SI 73)) (const_int 2))",
       {"-O2", "-mips1"}},
      // 14. F2 regression parity: `SimplifyPlusMinus` (`cse.c:4258-4422`).
      {"plus_minus_cancel_pair",
       "(minus:SI (plus:SI (reg:SI 72) (reg:SI 73)) (plus:SI (reg:SI 72) (reg:SI 73)))",
       {"-O2", "-mips1"}},
      {"plus_minus_not_cancel",
       "(plus:SI (plus:SI (not:SI (reg:SI 72)) (const_int 1)) (reg:SI 72))",
       {"-O2", "-mips1"}},
      {"plus_minus_all_neg_canon",
       "(plus:SI (minus:SI (const_int 0) (reg:SI 72)) (neg:SI (reg:SI 73)))",
       {"-O2", "-mips1"}},
      // 15. F2 regression parity: `SimplifyTernaryOperation` (`cse.c:4690-4753`).
      {"ternary_ite_const_true",
       "(if_then_else:SI (const_int 1) (reg:SI 72) (reg:SI 73))",
       {"-O2", "-mips1"}},
      {"ternary_ite_const_false",
       "(if_then_else:SI (const_int 0) (reg:SI 72) (reg:SI 73))",
       {"-O2", "-mips1"}},
      // 16. F2 regression parity: narrow-mode consts, `FFS`, `UMOD`, negative shifts,
      //     `ROTATE ~0`, `SMAX`, & `SimplifyRelationalOperation`.
      {"narrow_plus_qi_100_50", "(plus:QI (const_int 100) (const_int 50))", {"-O2", "-mips1"}},
      {"narrow_neg_qi_m128", "(neg:QI (const_int -128))", {"-O2", "-mips1"}},
      {"unary_ffs_12", "(ffs:SI (const_int 12))", {"-O2", "-mips1"}},
      {"unary_ffs_0", "(ffs:SI (const_int 0))", {"-O2", "-mips1"}},
      {"binary_umod_pow2_16", "(umod:SI (reg:SI 72) (const_int 16))", {"-O2", "-mips1"}},
      {"binary_mod_by_1", "(mod:SI (reg:SI 72) (const_int 1))", {"-O2", "-mips1"}},
      {"binary_neg_shift_nofold", "(ashift:SI (const_int 4) (const_int -1))", {"-O2", "-mips1"}},
      {"binary_rotate_all_ones", "(rotate:SI (const_int -1) (reg:SI 72))", {"-O2", "-mips1"}},
      {"binary_smax_int_max", "(smax:SI (reg:SI 72) (const_int 2147483647))", {"-O2", "-mips1"}},
      {"rel_geu_zero", "(geu:SI (reg:SI 72) (const_int 0))", {"-O2", "-mips1"}},
      {"rel_ltu_zero", "(ltu:SI (reg:SI 72) (const_int 0))", {"-O2", "-mips1"}},
      {"rel_lt_plus_1_self",
       "(lt:SI (plus:SI (reg:SI 72) (const_int 1)) (reg:SI 72))",
       {"-O2", "-mips1"}},
      {"rel_eq_sp_zero", "(eq:SI (reg:SI 29 $sp) (const_int 0))", {"-O2", "-mips1"}},
      {"rel_leu_mode_mask", "(leu:SI (reg:SI 72) (const_int -1))", {"-O2", "-mips1"}},
      // 17. F2 regression parity: `ForceToMode`, `SimplifyShiftConst` `UDIV`, `KnownCond` `ABS`,
      //     `MergeOuterOps` `XOR + IOR`, `FLOAT_TRUNCATE(SUBREG)`, & `MakeFieldAssignment`.
      {"force_to_mode_lshiftrt_mask_shift",
       "(and:SI (lshiftrt:SI (ashiftrt:SI (reg:SI 72) (const_int 28)) (const_int 4)) (const_int "
       "15))",
       {"-O2", "-mips1"}},
      {"shift_const_udiv_pow2",
       "(lshiftrt:SI (udiv:SI (reg:SI 72) (const_int 4)) (const_int 2))",
       {"-O2", "-mips1"}},
      {"known_cond_abs_ge_zero",
       "(if_then_else:SI (ge (reg:SI 72) (const_int 0)) (abs:SI (reg:SI 72)) (reg:SI 73))",
       {"-O2", "-mips1"}},
      {"known_cond_abs_lt_zero",
       "(if_then_else:SI (lt (reg:SI 72) (const_int 0)) (abs:SI (reg:SI 72)) (reg:SI 73))",
       {"-O2", "-mips1"}},
      {"merge_outer_ops_xor_ior",
       "(ashift:SI (xor:SI (ior:SI (reg:SI 72) (const_int 3)) (const_int 3)) (const_int 2))",
       {"-O2", "-mips1"}},
      {"float_truncate_subreg_float_truncate",
       "(float_truncate:SF (subreg:DF (float_truncate:SF (reg:DF 72)) 0))",
       {"-O2", "-mips1"}},
  };

  for (const SimplifyCase& tc : cases) {
    const CompilationProfile prof{.optimize_level = 2, .c_flags = tc.flags};
    const CombineTargetConfig cfg = CombineTargetConfig::FromProfile(prof);
    const CombineValueState empty_state;
    const RtlExpr input = MustParseExpr(tc.sexpr);
    const RtlExpr model = SimplifyRtx(input, RtlMachineMode::kVoid, /*last=*/false,
                                      /*in_dest=*/false, empty_state, cfg);
    const RtlExpr gcc = RunGccSimplifyRtxExpr(tc.sexpr, prof);
    EXPECT_TRUE(RtxEqualP(model, gcc)) << "SimplifyRtx parity mismatch for [" << tc.label << "]\n"
                                       << "  input: " << tc.sexpr << "\n"
                                       << "  model: " << model.ToSexprString() << "\n"
                                       << "  gcc:   " << gcc.ToSexprString();
  }

  // Constant `ZERO_EXTRACT` / `SIGN_EXTRACT` and `op0_mode`-sensitive relational
  // folds via `SimplifyRtx` with explicit `op0_mode = SImode` (matching `subst` pass 1).
  {
    const CompilationProfile prof{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
    const CombineTargetConfig cfg = CombineTargetConfig::FromProfile(prof);
    const CombineValueState empty_state;
    for (const std::string_view expr_s : {
             "(zero_extract:SI (const_int 4660) (const_int 4) (const_int 8))",
             "(sign_extract:SI (const_int 3840) (const_int 4) (const_int 8))",
             "(zero_extract:QI (const_int 240) (const_int 4) (const_int 4))",
             "(lt:SI (plus:SI (reg:SI 72) (const_int 1)) (reg:SI 72))",
             "(leu:SI (reg:SI 72) (const_int -1))",
             "(gtu:SI (reg:SI 72) (const_int -1))",
         }) {
      const RtlExpr model = SimplifyRtx(MustParseExpr(expr_s), RtlMachineMode::kSi, /*last=*/false,
                                        /*in_dest=*/false, empty_state, cfg);
      const RtlExpr gcc = RunGccSimplifyRtxExpr(expr_s, prof, /*op0_mode=*/::kSiMode);
      EXPECT_TRUE(RtxEqualP(model, gcc))
          << "SimplifyRtx(op0_mode=SI) mismatch for " << expr_s << "\n"
          << "  model: " << model.ToSexprString() << "\n"
          << "  gcc:   " << gcc.ToSexprString();
    }
    // Also verify the exact folded constant values for the key regressions.
    EXPECT_TRUE(RtxEqualP(
        SimplifyRtx(MustParseExpr("(lt:SI (plus:SI (reg:SI 72) (const_int 1)) (reg:SI 72))"),
                    RtlMachineMode::kSi, false, false, empty_state, cfg),
        MustParseExpr("(const_int 0)")));
    EXPECT_TRUE(RtxEqualP(SimplifyRtx(MustParseExpr("(leu:SI (reg:SI 72) (const_int -1))"),
                                      RtlMachineMode::kSi, false, false, empty_state, cfg),
                          MustParseExpr("(const_int 1)")));
  }
}

TEST_F(CombineModelDifferentialTest, SubstLiveGccParity) {
  struct SubstCase {
    std::string_view label;
    std::string_view x_sexpr;
    std::string_view from_sexpr;
    std::string_view to_sexpr;
    std::vector<std::string> flags;
  };
  const std::vector<SubstCase> cases = {
      {"subst_demorgan",
       "(set (reg:SI 75) (not:SI (reg:SI 72)))",
       "(reg:SI 72)",
       "(ior:SI (reg:SI 73) (reg:SI 74))",
       {"-O2", "-mips1"}},
      {"subst_sp_plus_ior",
       "(set (reg:SI 75) (plus:SI (reg:SI 72) (const_int 4)))",
       "(reg:SI 72)",
       "(reg:SI 29 $sp)",
       {"-O2", "-mips1"}},
      {"subst_sign_extend_load",
       "(set (reg:SI 75) (ashiftrt:SI (reg:SI 72) (const_int 24)))",
       "(reg:SI 72)",
       "(ashift:SI (subreg:SI (mem:QI (reg:SI 4 a0)) 0) (const_int 24))",
       {"-O2", "-mips1"}},
      {"subst_const_fold",
       "(set (reg:SI 75) (plus:SI (reg:SI 72) (const_int 4)))",
       "(reg:SI 72)",
       "(const_int 3)",
       {"-O2", "-mips1"}},
      {"subst_modes_untieable_reject",
       "(set (reg:SI 75) (plus:SI (reg:SI 72) (const_int 1)))",
       "(reg:SI 72)",
       "(subreg:SI (reg:SF 73) 0)",
       {"-O2", "-mips1"}},
      {"subst_sfv_cmp_negation",
       "(set (reg:SI 75) (xor:SI (reg:SI 72) (const_int 1)))",
       "(reg:SI 72)",
       "(lt:SI (reg:SI 73) (reg:SI 74))",
       {"-O2", "-mips1"}},
      {"subst_nested_shift_merge",
       "(set (reg:SI 75) (ashift:SI (reg:SI 72) (const_int 3)))",
       "(reg:SI 72)",
       "(ashift:SI (reg:SI 73) (const_int 2))",
       {"-O2", "-mips1"}},
      {"subst_mode_mismatch_clobber",
       "(set (reg:SI 75) (plus:SI (reg:SI 4 a0) (const_int 1)))",
       "(reg:HI 4 a0)",
       "(const_int 5)",
       {"-O2", "-mips1"}},
      {"subst_branch_pc_canon",
       "(set (pc) (if_then_else (eq (reg:SI 72) (const_int 0)) (pc) (label_ref 0)))",
       "(reg:SI 72)",
       "(xor:SI (reg:SI 73) (reg:SI 74))",
       {"-O2", "-mips1"}},
      // F2 regression #1: distinct subexpr of `x` structurally equals `to` (must NOT
      // short-circuit).
      {"subst_structural_eq_to_multi_occ",
       "(set (reg:SI 75) (plus:SI (plus:SI (reg:SI 72) (const_int 1)) (reg:SI 72)))",
       "(reg:SI 72)",
       "(plus:SI (reg:SI 72) (const_int 1))",
       {"-O2", "-mips1"}},
      {"subst_structural_eq_to_demorgan",
       "(set (reg:SI 75) (plus:SI (not:SI (ior:SI (reg:SI 72) (reg:SI 74))) (reg:SI 73)))",
       "(reg:SI 73)",
       "(not:SI (ior:SI (reg:SI 72) (reg:SI 74)))",
       {"-O2", "-mips1"}},
      // F2 regression #3: `Subst` constant propagation into `ZERO_EXTRACT` & `SIGN_EXTRACT`.
      {"subst_const_zero_extract",
       "(set (reg:SI 75) (zero_extract:SI (reg:SI 72) (const_int 4) (const_int 8)))",
       "(reg:SI 72)",
       "(const_int 4660)",
       {"-O2", "-mips1"}},
      {"subst_const_sign_extract",
       "(set (reg:SI 75) (sign_extract:SI (reg:SI 72) (const_int 4) (const_int 8)))",
       "(reg:SI 72)",
       "(const_int 3840)",
       {"-O2", "-mips1"}},
  };

  for (const SubstCase& tc : cases) {
    const CompilationProfile prof{.optimize_level = 2, .c_flags = tc.flags};
    const CombineTargetConfig cfg = CombineTargetConfig::FromProfile(prof);
    const CombineValueState empty_state;
    const RtlExpr x = MustParseExpr(tc.x_sexpr);
    const RtlExpr from = MustParseExpr(tc.from_sexpr);
    const RtlExpr to = MustParseExpr(tc.to_sexpr);
    const RtlExpr model =
        Subst(x, from, to, /*in_dest=*/false, /*unique_copy=*/false, empty_state, cfg);
    const RtlExpr gcc = RunGccSubstExpr(tc.x_sexpr, tc.from_sexpr, tc.to_sexpr, prof);
    EXPECT_TRUE(RtxEqualP(model, gcc)) << "Subst parity mismatch for [" << tc.label << "]\n"
                                       << "  x:     " << tc.x_sexpr << "\n"
                                       << "  from:  " << tc.from_sexpr << "\n"
                                       << "  to:    " << tc.to_sexpr << "\n"
                                       << "  model: " << model.ToSexprString() << "\n"
                                       << "  gcc:   " << gcc.ToSexprString();
  }
}

TEST(CombineModelUnitTest, GenLowpartFindSplitPointAndRefersToRegnoPolish) {
  const CombineTargetConfig cfg_be =
      CombineTargetConfig::FromProfile({.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-meb"}});
  const CombineTargetConfig cfg_le =
      CombineTargetConfig::FromProfile({.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-mel"}});
  const CombineValueState empty_state;

  // 1. `GenLowpartForCombine`: big-endian vs little-endian `MEM` offset & `SUBREG` word.
  const RtlExpr mem_si = MustParseExpr("(mem:SI (reg:SI 4 a0))");
  EXPECT_TRUE(RtxEqualP(GenLowpartForCombine(RtlMachineMode::kQi, mem_si, cfg_be),
                        MustParseExpr("(mem:QI (plus:SI (reg:SI 4 a0) (const_int 3)))")));
  EXPECT_TRUE(RtxEqualP(GenLowpartForCombine(RtlMachineMode::kQi, mem_si, cfg_le),
                        MustParseExpr("(mem:QI (reg:SI 4 a0))")));

  const RtlExpr mem_di = MustParseExpr("(mem:DI (reg:SI 4 a0))");
  EXPECT_TRUE(RtxEqualP(GenLowpartForCombine(RtlMachineMode::kQi, mem_di, cfg_be),
                        MustParseExpr("(mem:QI (plus:SI (reg:SI 4 a0) (const_int 7)))")));
  EXPECT_TRUE(RtxEqualP(GenLowpartForCombine(RtlMachineMode::kSi, mem_di, cfg_be),
                        MustParseExpr("(mem:SI (plus:SI (reg:SI 4 a0) (const_int 4)))")));
  EXPECT_TRUE(RtxEqualP(GenLowpartForCombine(RtlMachineMode::kSi, mem_di, cfg_le),
                        MustParseExpr("(mem:SI (reg:SI 4 a0))")));

  // Paradoxical `MEM` widening -> `(subreg:SI (mem:QI ...) 0)`.
  const RtlExpr mem_qi = MustParseExpr("(mem:QI (reg:SI 4 a0))");
  EXPECT_TRUE(RtxEqualP(GenLowpartForCombine(RtlMachineMode::kSi, mem_qi, cfg_be),
                        MustParseExpr("(subreg:SI (mem:QI (reg:SI 4 a0)) 0)")));

  // Volatile `MEM` rejected via `(clobber (const_int 0))`.
  const RtlExpr vol_mem = MustParseExpr("(mem/v:SI (reg:SI 4 a0))");
  EXPECT_EQ(GenLowpartForCombine(RtlMachineMode::kQi, vol_mem, cfg_be).op, RtlOp::kClobber);

  // `SUBREG` word & hard reg adjustment for `DI -> SI`.
  const RtlExpr pseudo_di = MustParseExpr("(reg:DI 72)");
  EXPECT_TRUE(RtxEqualP(GenLowpartForCombine(RtlMachineMode::kSi, pseudo_di, cfg_be),
                        MustParseExpr("(subreg:SI (reg:DI 72) 1)")));
  EXPECT_TRUE(RtxEqualP(GenLowpartForCombine(RtlMachineMode::kSi, pseudo_di, cfg_le),
                        MustParseExpr("(subreg:SI (reg:DI 72) 0)")));
  const RtlExpr hard_di = MustParseExpr("(reg:DI 4 a0)");
  EXPECT_TRUE(RtxEqualP(GenLowpartForCombine(RtlMachineMode::kSi, hard_di, cfg_be),
                        MustParseExpr("(reg:SI 5)")));
  EXPECT_TRUE(RtxEqualP(GenLowpartForCombine(RtlMachineMode::kSi, hard_di, cfg_le),
                        MustParseExpr("(reg:SI 4)")));

  // 2. `FindSplitPoint`: De Morgan reversal (`combine.c:2704-2713`), `SIGN_EXTEND` rewrite,
  //    complex `MEM` base, and large constant op1.
  {
    RtlExpr pat =
        MustParseExpr("(set (reg:SI 74) (and:SI (not:SI (reg:SI 72)) (not:SI (reg:SI 73))))");
    RtlExpr* split = FindSplitPoint(&pat, empty_state, cfg_be);
    ASSERT_NE(split, nullptr);
    EXPECT_TRUE(RtxEqualP(
        pat, MustParseExpr("(set (reg:SI 74) (not:SI (ior:SI (reg:SI 72) (reg:SI 73))))")));
    EXPECT_TRUE(RtxEqualP(*split, MustParseExpr("(ior:SI (reg:SI 72) (reg:SI 73))")));
  }
  {
    RtlExpr pat = MustParseExpr("(set (reg:SI 74) (sign_extend:SI (reg:QI 72)))");
    RtlExpr* split = FindSplitPoint(&pat, empty_state, cfg_be);
    ASSERT_NE(split, nullptr);
    EXPECT_TRUE(RtxEqualP(
        pat, MustParseExpr("(set (reg:SI 74) (ashiftrt:SI (ashift:SI (subreg:SI (reg:QI 72) 0) "
                           "(const_int 24)) (const_int 24)))")));
    EXPECT_EQ(split->op, RtlOp::kAshift);
  }
  {
    RtlExpr pat = MustParseExpr("(set (reg:SI 74) (plus:SI (reg:SI 72) (const_int 70000)))");
    RtlExpr* split = FindSplitPoint(&pat, empty_state, cfg_be);
    ASSERT_NE(split, nullptr);
    EXPECT_TRUE(RtxEqualP(*split, MustParseExpr("(const_int 70000)")));
  }
  {
    RtlExpr pat = MustParseExpr(
        "(set (reg:SI 74) (mem:SI (plus:SI (ashift:SI (reg:SI 72) (const_int 2)) (const_int "
        "70000))))");
    RtlExpr* split = FindSplitPoint(&pat, empty_state, cfg_be);
    ASSERT_NE(split, nullptr);
    EXPECT_EQ(split->op, RtlOp::kAshift);
  }

  // 3. `RefersToRegnoP` polish (`rtlanal.c:723-743`): skip bare `REG` `SET_DEST` / `CLOBBER`,
  //    but still detect pseudo-`SUBREG` `SET_DEST` and `CLOBBER(MEM(reg))`.
  const RtlExpr r72 = MustParseExpr("(reg:SI 72)");
  EXPECT_FALSE(RegOverlapMentionedP(r72, MustParseExpr("(set (reg:SI 72) (const_int 0))"), cfg_be));
  EXPECT_TRUE(RegOverlapMentionedP(
      r72, MustParseExpr("(set (subreg:QI (reg:SI 72) 0) (const_int 0))"), cfg_be));
  EXPECT_FALSE(RegOverlapMentionedP(r72, MustParseExpr("(clobber (reg:SI 72))"), cfg_be));
  EXPECT_TRUE(RegOverlapMentionedP(r72, MustParseExpr("(clobber (mem:SI (reg:SI 72)))"), cfg_be));
}

// =============================================================================
// 8. Increment 2B Full-Pass Live-GCC Differential Parity Tests:
//    `RunCombinePass`, `VerifyCombineReplay`, `VerifyBlockLocalCombine`,
//    `MoveDeaths`, `DistributeNotes`, `DistributeLinks`, & Carry-Forwards 1A/1B
// =============================================================================

TEST_F(CombineModelDifferentialTest, CombinePassTwoInsnMergesLiveGccParity) {
  const CompilationProfile mips1_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  // 1. Zero-extend load (`mem:QI` -> `zero_extend:SI`).
  {
    const RtlControlFlowGraph cfg = MakeSingleBlockCfg({
        "(set (reg:QI 72) (mem:QI (reg:SI 4 a0))) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(set (reg:SI 2 v0) (zero_extend:SI (reg:QI 72))) (expr_list:REG_DEAD (reg:QI 72) (nil))",
        "(use (reg:SI 2 v0))",
    });
    ExpectFullCombineParity(cfg, mips1_o2, "zero_extend_load_qi", /*expect_merge=*/true);
  }

  // 2. `sle_si_const` (`const 11` + `lt` -> `le 10`).
  {
    const RtlControlFlowGraph cfg = MakeSingleBlockCfg({
        "(set (reg:SI 72) (const_int 11))",
        "(set (reg:SI 2 v0) (lt:SI (reg:SI 4 a0) (reg:SI 72))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 72) (nil)))",
        "(use (reg:SI 2 v0))",
    });
    ExpectFullCombineParity(cfg, mips1_o2, "sle_si_const", /*expect_merge=*/true);
  }

  // 3. `branch_equality` (`xor` + `branch_zero`) across 3 blocks.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kFlow;
    cfg.sideband.max_regno = 85;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {2, 1};
    b0.AddPatternOnly(
        "(set (reg:SI 72) (xor:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))");
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 72) (const_int 0)) (label_ref L0) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 72) (nil))");
    RtlBasicBlock b1;
    b1.id = 1;
    b1.successors = {2};
    b1.AddPatternOnly("(set (mem:SI (reg:SI 6 a2)) (const_int 1))");
    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.AddPatternOnly("(set (reg:SI 2 v0) (const_int 2))");
    b2.AddPatternOnly("(use (reg:SI 2 v0))");
    cfg.rpo_blocks = {b0, b1, b2};
    ExpectFullCombineParity(cfg, mips1_o2, "branch_equality", /*expect_merge=*/true);
  }

  // 4. `branch_zero` (`lt` + `if_then_else (ne:SI t 0)`).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kFlow;
    cfg.sideband.max_regno = 85;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {2, 1};
    b0.AddPatternOnly(
        "(set (reg:SI 72) (lt:SI (reg:SI 4 a0) (const_int 0))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (ne:SI (reg:SI 72) (const_int 0)) (label_ref L0) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 72) (nil))");
    RtlBasicBlock b1;
    b1.id = 1;
    b1.successors = {2};
    b1.AddPatternOnly("(set (mem:SI (reg:SI 6 a2)) (const_int 1))");
    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.AddPatternOnly("(set (reg:SI 2 v0) (const_int 0))");
    b2.AddPatternOnly("(use (reg:SI 2 v0))");
    cfg.rpo_blocks = {b0, b1, b2};
    ExpectFullCombineParity(cfg, mips1_o2, "branch_zero", /*expect_merge=*/true);
  }

  // 5. `mem(plus reg const)`.
  {
    const RtlControlFlowGraph cfg = MakeSingleBlockCfg({
        "(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 16))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(set (reg:SI 2 v0) (mem:SI (reg:SI 72))) (expr_list:REG_DEAD (reg:SI 72) (nil))",
        "(use (reg:SI 2 v0))",
    });
    ExpectFullCombineParity(cfg, mips1_o2, "mem_plus_reg_const", /*expect_merge=*/true);
  }

  // 6. `floatsidf2(mem)`.
  {
    const RtlControlFlowGraph cfg = MakeSingleBlockCfg({
        "(set (reg:SI 72) (mem:SI (reg:SI 4 a0))) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(set (reg:DF 32 $f0) (float:DF (reg:SI 72))) (expr_list:REG_DEAD (reg:SI 72) (nil))",
        "(use (reg:DF 32 $f0))",
    });
    ExpectFullCombineParity(cfg, mips1_o2, "floatsidf2_mem", /*expect_merge=*/true);
  }

  // 7. De Morgan `norsi3` non-merge (`combine.c:3379-3404`): must NOT merge!
  {
    const RtlControlFlowGraph cfg = MakeSingleBlockCfg({
        "(set (reg:SI 72) (ior:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
        "(set (reg:SI 2 v0) (not:SI (reg:SI 72))) (expr_list:REG_DEAD (reg:SI 72) (nil))",
        "(use (reg:SI 2 v0))",
    });
    ExpectFullCombineParity(cfg, mips1_o2, "demorgan_norsi3_nonmerge", /*expect_merge=*/false);
    const CombinePassResult res = RunCombinePass(cfg, mips1_o2);
    EXPECT_TRUE(res.successes.empty());
  }
}

TEST_F(CombineModelDifferentialTest, CombinePassThreeInsnChainsFanInAndSplitsLiveGccParity) {
  const CompilationProfile mips1_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const CompilationProfile mips3_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips3"}};

  // 1. 3-insn chained `sign_extend:SI(mem:QI)`.
  {
    const RtlControlFlowGraph cfg = MakeSingleBlockCfg({
        "(set (reg:QI 72) (mem:QI (reg:SI 4 a0))) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(set (reg:SI 73) (ashift:SI (subreg:SI (reg:QI 72) 0) (const_int 24))) "
        "(expr_list:REG_DEAD (reg:QI 72) (nil))",
        "(set (reg:SI 2 v0) (ashiftrt:SI (reg:SI 73) (const_int 24))) "
        "(expr_list:REG_DEAD (reg:SI 73) (nil))",
        "(use (reg:SI 2 v0))",
    });
    ExpectFullCombineParity(cfg, mips1_o2, "3insn_sign_extend_mem_qi", /*expect_merge=*/true);
  }

  // 2. 3-insn chained `mem(plus base sym)` + verbatim `pointer_regnos` preservation
  //    (`toplev.c:3003-3004`: `combine` never calls `reg_scan` and preserves input
  //    `pointer_regnos`).
  {
    const RtlControlFlowGraph cfg = MakeSingleBlockCfg({
        "(set (reg:SI 72) (symbol_ref:SI (\"g_tbl\")))",
        "(set (reg:SI 73) (plus:SI (reg:SI 4 a0) (reg:SI 72))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 72) (nil)))",
        "(set (reg:SI 2 v0) (mem:SI (reg:SI 73))) (expr_list:REG_DEAD (reg:SI 73) (nil))",
        "(use (reg:SI 2 v0))",
    });
    ExpectFullCombineParity(cfg, mips1_o2, "3insn_mem_plus_base_sym", /*expect_merge=*/true);
    const CombinePassResult res_empty = RunCombinePass(cfg, mips1_o2);
    EXPECT_TRUE(res_empty.post_cfg.sideband.pointer_regnos.empty());
    EXPECT_TRUE(res_empty.added_pointer_regnos.empty());

    RtlControlFlowGraph cfg_with_ptr = cfg;
    cfg_with_ptr.sideband.pointer_regnos = {75};
    ExpectFullCombineParity(cfg_with_ptr, mips1_o2, "3insn_mem_plus_base_sym_preserve_ptr",
                            /*expect_merge=*/true);
    const CombinePassResult res_ptr = RunCombinePass(cfg_with_ptr, mips1_o2);
    EXPECT_EQ(res_ptr.post_cfg.sideband.pointer_regnos, (std::vector<int>{75}));
    EXPECT_TRUE(res_ptr.added_pointer_regnos.empty());
  }

  // 3. 3-insn `zero_extendsidi2` under `-mips3`.
  {
    const RtlControlFlowGraph cfg = MakeSingleBlockCfg({
        "(set (reg:SI 72) (mem:SI (reg:SI 4 a0))) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(set (reg:DI 73) (ashift:DI (subreg:DI (reg:SI 72) 0) (const_int 32))) "
        "(expr_list:REG_DEAD (reg:SI 72) (nil))",
        "(set (reg:DI 2 v0) (lshiftrt:DI (reg:DI 73) (const_int 32))) "
        "(expr_list:REG_DEAD (reg:DI 73) (nil))",
        "(use (reg:DI 2 v0))",
    });
    ExpectFullCombineParity(cfg, mips3_o2, "3insn_zero_extendsidi2", /*expect_merge=*/true);
  }

  // 4. 3->2 `large_int` `movsi` `define_split` (`mips.md:3208-3221`):
  //    `(set r72 0x12340000); (set r73 (ior r72 0x5600)); (set v0 (ior r73 0x78))` ->
  //    folded to `0x12345678`, split back into 2 insns (`0x12340000` + `ior 0x5678`).
  {
    const RtlControlFlowGraph cfg = MakeSingleBlockCfg({
        "(set (reg:SI 72) (const_int 305397760))",
        "(set (reg:SI 73) (ior:SI (reg:SI 72) (const_int 22016))) "
        "(expr_list:REG_DEAD (reg:SI 72) (nil))",
        "(set (reg:SI 2 v0) (ior:SI (reg:SI 73) (const_int 120))) "
        "(expr_list:REG_DEAD (reg:SI 73) (nil))",
        "(use (reg:SI 2 v0))",
    });
    ExpectFullCombineParity(cfg, mips1_o2, "3to2_large_int_movsi_split", /*expect_merge=*/true);
  }

  // 5. 3->2 `FindSplitPoint` single-use bit extraction (`combine.c:2581-2606`,
  //    Carry-Forward 1A): `r72 = 1 << 16 (65536 > 16-bit uns_arith_operand);`
  //    `r73 = a0 & r72; v0 = (r73 != 0)` -> single-use `AND` splits 3->2 via shift!
  {
    const RtlControlFlowGraph cfg = MakeSingleBlockCfg({
        "(set (reg:SI 72) (const_int 65536))",
        "(set (reg:SI 73) (and:SI (reg:SI 4 a0) (reg:SI 72))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 72) (nil)))",
        "(set (reg:SI 2 v0) (ne:SI (reg:SI 73) (const_int 0))) "
        "(expr_list:REG_DEAD (reg:SI 73) (nil))",
        "(use (reg:SI 2 v0))",
    });
    ExpectFullCombineParity(cfg, mips1_o2, "3to2_single_use_bit_extract", /*expect_merge=*/true);
    const CombinePassResult res = RunCombinePass(cfg, mips1_o2);
    ASSERT_FALSE(res.successes.empty());
    EXPECT_TRUE(res.successes[0].produced_newi2);
  }

  // 5b. 3->2 `FindSplitPoint` arithmetic/large-const split (`combine.c:1821-1885`):
  //     `r72 = 65536; r73 = a0 + r72; v0 = r73 + 4` -> `(plus a0 65540)` fails `addsi3`,
  //     splits into `r73 = 65540; v0 = a0 + r73` (`produced_newi2 == true`).
  {
    const RtlControlFlowGraph cfg = MakeSingleBlockCfg({
        "(set (reg:SI 72) (const_int 65536))",
        "(set (reg:SI 73) (plus:SI (reg:SI 4 a0) (reg:SI 72))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 72) (nil)))",
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 73) (const_int 4))) "
        "(expr_list:REG_DEAD (reg:SI 73) (nil))",
        "(use (reg:SI 2 v0))",
    });
    ExpectFullCombineParity(cfg, mips1_o2, "3to2_find_split_point_large_plus",
                            /*expect_merge=*/true);
    const CombinePassResult res = RunCombinePass(cfg, mips1_o2);
    ASSERT_FALSE(res.successes.empty());
    EXPECT_TRUE(res.successes[0].produced_newi2);
  }

  // 6. Fan-in 3-insn (`i1` and `i2` both feed `i3`):
  //    `r72 = 3; r73 = 5; v0 = (r72 + r73)` -> constant folded to `8`.
  {
    const RtlControlFlowGraph cfg = MakeSingleBlockCfg({
        "(set (reg:SI 72) (const_int 3))",
        "(set (reg:SI 73) (const_int 5))",
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 72) (reg:SI 73))) "
        "(expr_list:REG_DEAD (reg:SI 72) (expr_list:REG_DEAD (reg:SI 73) (nil)))",
        "(use (reg:SI 2 v0))",
    });
    ExpectFullCombineParity(cfg, mips1_o2, "fanin_3insn_const_plus", /*expect_merge=*/true);
  }
}

TEST_F(CombineModelDifferentialTest, CombinePassI3SubstIntoI2AndAddedSetsLiveGccParity) {
  const CompilationProfile mips1_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  // 1. `i3_subst_into_i2`: `fix_truncdfsi2` -> `MEM`, verifying exact `REG_UNUSED`
  //    clobber note ordering at head (`combine.c:2134-2160`).
  {
    const RtlControlFlowGraph cfg = MakeSingleBlockCfg({
        "(parallel [(set (reg:SI 72) (fix:SI (reg:DF 44 $f12))) "
        "(clobber (scratch:DF)) (clobber (scratch:SI))]) "
        "(expr_list:REG_DEAD (reg:DF 44 $f12) "
        "(expr_list:REG_UNUSED (scratch:SI) (expr_list:REG_UNUSED (scratch:DF) (nil))))",
        "(set (mem:SI (reg:SI 4 a0)) (reg:SI 72)) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 72) (nil)))",
    });
    ExpectFullCombineParity(cfg, mips1_o2, "i3_subst_into_i2_fix_truncdfsi2_mem",
                            /*expect_merge=*/true);
    const CombinePassResult res = RunCombinePass(cfg, mips1_o2);
    ASSERT_FALSE(res.successes.empty());
    EXPECT_TRUE(res.successes[0].used_i3_subst_into_i2);
  }

  // 2. `i3_subst_into_i2` on `divmodsi4` copy with both quotient & remainder live,
  //    verifying downstream `LOG_LINKS` relocation (`combine.c:2136-2148`).
  {
    const RtlControlFlowGraph cfg = MakeSingleBlockCfg({
        "(parallel [(set (reg:SI 72) (div:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(set (reg:SI 73) (mod:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(clobber (scratch:SI)) (clobber (scratch:SI)) (clobber (scratch:SI))]) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) "
        "(expr_list:REG_UNUSED (scratch:SI) (expr_list:REG_UNUSED (scratch:SI) "
        "(expr_list:REG_UNUSED (scratch:SI) (nil))))))",
        "(set (reg:SI 74) (reg:SI 72)) (expr_list:REG_DEAD (reg:SI 72) (nil))",
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 74) (reg:SI 73))) "
        "(expr_list:REG_DEAD (reg:SI 74) (expr_list:REG_DEAD (reg:SI 73) (nil)))",
        "(use (reg:SI 2 v0))",
    });
    ExpectFullCombineParity(cfg, mips1_o2, "i3_subst_into_i2_divmodsi4", /*expect_merge=*/true);
  }

  // 3. `added_sets_2` live `i2dest` (`i2dest` NOT dead at `i3`) + `PARALLEL` rejection
  //    when no MIPS pattern accepts 2 independent SETs vs 3-insn 2-independent-SET split.
  {
    const RtlControlFlowGraph cfg = MakeSingleBlockCfg({
        "(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 4))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(set (reg:SI 73) (mem:SI (reg:SI 72)))",
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 72) (reg:SI 73))) "
        "(expr_list:REG_DEAD (reg:SI 72) (expr_list:REG_DEAD (reg:SI 73) (nil)))",
        "(use (reg:SI 2 v0))",
    });
    ExpectFullCombineParity(cfg, mips1_o2, "added_sets_2_live_i2dest", /*expect_merge=*/false);
  }
}

TEST_F(CombineModelDifferentialTest, CombinePassDistributeNotesAndDeadDeleteLiveGccParity) {
  const CompilationProfile mips1_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  // 1. Constant `REG_EQUAL` preserved on `i3`, non-constant `REG_EQUAL` stripped,
  //    `REG_WAS_0` unconditionally deleted (`combine.c:10647-10686`).
  {
    const RtlControlFlowGraph cfg = MakeSingleBlockCfg({
        "(set (reg:SI 72) (const_int 5))",
        "(set (reg:SI 73) (plus:SI (reg:SI 4 a0) (reg:SI 72))) "
        "(expr_list:REG_DEAD (reg:SI 72) "
        "(expr_list:REG_EQUAL (plus:SI (reg:SI 4 a0) (const_int 5)) "
        "(insn_list:REG_WAS_0 0 (nil))))",
        "(set (reg:SI 74) (const_int 3))",
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 73) (reg:SI 74))) "
        "(expr_list:REG_DEAD (reg:SI 73) (expr_list:REG_DEAD (reg:SI 74) "
        "(expr_list:REG_EQUAL (const_int 42) (nil))))",
        "(use (reg:SI 2 v0))",
    });
    ExpectFullCombineParity(cfg, mips1_o2, "distribute_notes_reg_equal_and_was0",
                            /*expect_merge=*/true);
  }

  // 2. Dead single-`SET` recursive deletion (`combine.c:10766-10793`):
  //    `r72 = a0 + 1; r73 = 0; v0 = r72 & r73` -> folds to `v0 = 0`, `r72` dies
  //    nowhere in `i3`, backward scan deletes `r72 = a0 + 1`!
  {
    const RtlControlFlowGraph cfg = MakeSingleBlockCfg({
        "(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(set (reg:SI 73) (const_int 0))",
        "(set (reg:SI 2 v0) (and:SI (reg:SI 72) (reg:SI 73))) "
        "(expr_list:REG_DEAD (reg:SI 72) (expr_list:REG_DEAD (reg:SI 73) (nil)))",
        "(use (reg:SI 2 v0))",
    });
    ExpectFullCombineParity(cfg, mips1_o2, "distribute_notes_dead_single_set_delete",
                            /*expect_merge=*/true);
  }

  // 3. `MoveDeaths` across an intervening instruction (`combine.c:10379-10523`).
  {
    const RtlControlFlowGraph cfg = MakeSingleBlockCfg({
        "(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 4)))",
        "(set (reg:SI 73) (plus:SI (reg:SI 4 a0) (const_int 8))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(set (reg:SI 74) (mem:SI (reg:SI 72))) (expr_list:REG_DEAD (reg:SI 72) (nil))",
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 73) (reg:SI 74))) "
        "(expr_list:REG_DEAD (reg:SI 73) (expr_list:REG_DEAD (reg:SI 74) (nil)))",
        "(use (reg:SI 2 v0))",
    });
    ExpectFullCombineParity(cfg, mips1_o2, "move_deaths_across_intervening_insn",
                            /*expect_merge=*/true);
  }
}

TEST_F(CombineModelDifferentialTest, CombinePassNonzeroBitsBarriersAndFlowStateLiveGccParity) {
  const CompilationProfile mips1_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const CompilationProfile mips3_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips3"}};

  // 1. `$sp` `PLUS -> IOR` (`STACK_BOUNDARY == 64`) on 32-bit vs `DImode` short-circuit on
  // `-mips3`.
  {
    const RtlControlFlowGraph cfg_si = MakeSingleBlockCfg({
        "(set (reg:SI 72) (reg:SI 29 sp))",
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 72) (const_int 4))) "
        "(expr_list:REG_DEAD (reg:SI 72) (nil))",
        "(use (reg:SI 2 v0))",
    });
    ExpectFullCombineParity(cfg_si, mips1_o2, "sp_plus_4_to_ior_si", /*expect_merge=*/true);

    const RtlControlFlowGraph cfg_di = MakeSingleBlockCfg({
        "(set (reg:DI 72) (reg:DI 29 sp))",
        "(set (reg:DI 2 v0) (plus:DI (reg:DI 72) (const_int 4))) "
        "(expr_list:REG_DEAD (reg:DI 72) (nil))",
        "(use (reg:DI 2 v0))",
    });
    ExpectFullCombineParity(cfg_di, mips3_o2, "sp_plus_4_no_ior_di", /*expect_merge=*/true);
  }

  // 2. `LOAD_EXTEND_OP == ZERO_EXTEND` + redundant `AND 255` eliminated.
  {
    const RtlControlFlowGraph cfg = MakeSingleBlockCfg({
        "(set (reg:SI 72) (zero_extend:SI (mem:QI (reg:SI 4 a0)))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(set (reg:SI 2 v0) (and:SI (reg:SI 72) (const_int 255))) "
        "(expr_list:REG_DEAD (reg:SI 72) (nil))",
        "(use (reg:SI 2 v0))",
    });
    ExpectFullCombineParity(cfg, mips1_o2, "load_extend_op_and_255", /*expect_merge=*/true);
  }

  // 3. `STORE_FLAG_VALUE == 1`: `(lt a0 a1)` + `(xor t 1)` -> `(ge a0 a1)` or `(ne t 0)` -> `lt`.
  {
    const RtlControlFlowGraph cfg = MakeSingleBlockCfg({
        "(set (reg:SI 72) (lt:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
        "(set (reg:SI 2 v0) (ne:SI (reg:SI 72) (const_int 0))) "
        "(expr_list:REG_DEAD (reg:SI 72) (nil))",
        "(use (reg:SI 2 v0))",
    });
    ExpectFullCombineParity(cfg, mips1_o2, "store_flag_value_ne_0", /*expect_merge=*/true);
  }

  // 4. Barriers: `mem/v`, `CALL_INSN` (blocks non-const, allows const), `mem_last_set`,
  //    `REG_NO_CONFLICT`, and `CaptureExistingFlowState` `valid == false` (no `REG_DEAD` notes!).
  {
    const RtlControlFlowGraph vol_cfg = MakeSingleBlockCfg({
        "(set (reg:QI 72) (mem/v:QI (reg:SI 4 a0))) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(set (reg:SI 2 v0) (zero_extend:SI (reg:QI 72))) (expr_list:REG_DEAD (reg:QI 72) (nil))",
        "(use (reg:SI 2 v0))",
    });
    ExpectFullCombineParity(vol_cfg, mips1_o2, "barrier_mem_volatile", /*expect_merge=*/false);

    const RtlControlFlowGraph mem_store_cfg = MakeSingleBlockCfg({
        "(set (reg:QI 72) (mem:QI (reg:SI 4 a0))) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(set (mem:SI (reg:SI 5 a1)) (reg:SI 6 a2)) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (expr_list:REG_DEAD (reg:SI 6 a2) (nil)))",
        "(set (reg:SI 2 v0) (zero_extend:SI (reg:QI 72))) (expr_list:REG_DEAD (reg:QI 72) (nil))",
        "(use (reg:SI 2 v0))",
    });
    ExpectFullCombineParity(mem_store_cfg, mips1_o2, "barrier_mem_last_set",
                            /*expect_merge=*/false);

    const RtlControlFlowGraph no_conflict_cfg = MakeSingleBlockCfg({
        "(set (reg:SI 72) (const_int 7))",
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 72))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 72) "
        "(expr_list:REG_NO_CONFLICT (reg:SI 72) (nil))))",
        "(use (reg:SI 2 v0))",
    });
    ExpectFullCombineParity(no_conflict_cfg, mips1_o2, "barrier_reg_no_conflict",
                            /*expect_merge=*/false);

    // `CALL_INSN` barrier: blocks non-const load across call, allows const across call.
    {
      const RtlControlFlowGraph call_nonconst = MakeSingleBlockCfg({
          "(set (reg:QI 72) (mem:QI (reg:SI 4 a0)))",
          "(call (mem:QI (symbol_ref:SI (\"ext_bar\"))) (const_int 0))",
          "(set (reg:SI 2 v0) (zero_extend:SI (reg:QI 72)))",
          "(use (reg:SI 2 v0))",
      });
      ExpectFullCombineParity(call_nonconst, mips1_o2, "barrier_call_blocks_nonconst",
                              /*expect_merge=*/false);
      EXPECT_TRUE(RunCombinePass(call_nonconst, mips1_o2).successes.empty());

      const RtlControlFlowGraph call_const = MakeSingleBlockCfg({
          "(set (reg:SI 72) (const_int 11))",
          "(call (mem:QI (symbol_ref:SI (\"ext_bar\"))) (const_int 0))",
          "(set (reg:SI 2 v0) (lt:SI (reg:SI 16 s0) (reg:SI 72)))",
          "(use (reg:SI 2 v0))",
      });
      ExpectFullCombineParity(call_const, mips1_o2, "barrier_call_allows_const",
                              /*expect_merge=*/true);
    }

    // `CaptureExistingFlowState` `valid == false` vs `valid == true`:
    // (a) `valid == false` (no `REG_DEAD` / `basic_block_live_at_start`):
    //     `flow_analysis` computes fresh notes & deletes dead stores before `combine` runs.
    const RtlControlFlowGraph no_flow_state_cfg = MakeSingleBlockCfg({
        "(set (reg:QI 72) (mem:QI (reg:SI 4 a0)))",
        "(set (reg:SI 2 v0) (zero_extend:SI (reg:QI 72)))",
        "(use (reg:SI 2 v0))",
    });
    EXPECT_FALSE(HasExistingFlowState(no_flow_state_cfg));
    ExpectFullCombineParity(no_flow_state_cfg, mips1_o2, "no_existing_flow_state",
                            /*expect_merge=*/true);

    // (b) `valid == true` (populated `basic_block_live_at_start` + `REG_DEAD` notes):
    //     `RestoreExistingFlowState` preserves incoming notes & suppresses dead-store deletion.
    RtlControlFlowGraph existing_flow_cfg = MakeSingleBlockCfg({
        "(set (reg:QI 72) (mem:QI (reg:SI 4 a0))) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(set (reg:SI 2 v0) (zero_extend:SI (reg:QI 72))) (expr_list:REG_DEAD (reg:QI 72) (nil))",
        "(use (reg:SI 2 v0))",
    });
    existing_flow_cfg.sideband.basic_block_live_at_start[0] = {4, 29, 30};
    existing_flow_cfg.sideband.reg_n_sets[72] = 1;
    existing_flow_cfg.sideband.reg_n_sets[2] = 1;
    existing_flow_cfg.sideband.reg_n_deaths[4] = 1;
    existing_flow_cfg.sideband.reg_n_deaths[72] = 1;
    existing_flow_cfg.sideband.reg_live_length[72] = 1;
    EXPECT_TRUE(HasExistingFlowState(existing_flow_cfg));
    ExpectFullCombineParity(existing_flow_cfg, mips1_o2, "existing_flow_state_valid_true",
                            /*expect_merge=*/true);

    // 5. Dispatch-mode sensitivity (`kGranularPass` vs `kGccCombineInstructions`):
    //    In a loop where `b0` reads pseudo `r72` whose single def (`reg_n_sets == 1`) is
    //    in `b1`, `kGccCombineInstructions` runs pre-pass `set_nonzero_bits_and_sign_copies`
    //    and folds `(and r72 255)` in `b0`, whereas `kGranularPass` skips pre-pass nonzero_bits.
    {
      RtlControlFlowGraph loop_cfg;
      loop_cfg.pass = RtlPassKind::kFlow;
      loop_cfg.sideband.max_regno = 85;
      RtlBasicBlock b0;
      b0.id = 0;
      b0.has_label = true;
      b0.successors = {2, 1};
      b0.AddPatternOnly("(set (reg:SI 73) (and:SI (reg:SI 72) (const_int 255)))");
      b0.AddPatternOnly("(set (reg:SI 74) (ne:SI (reg:SI 73) (const_int 0)))");
      b0.AddPatternOnly(
          "(set (pc) (if_then_else (eq:SI (reg:SI 74) (const_int 0)) (label_ref L1) (pc)))");
      RtlBasicBlock b1;
      b1.id = 1;
      b1.successors = {0};
      b1.AddPatternOnly("(set (reg:SI 72) (zero_extend:SI (mem:QI (reg:SI 4 a0))))");
      b1.AddPatternOnly("(set (pc) (label_ref L0))");
      RtlBasicBlock b2;
      b2.id = 2;
      b2.has_label = true;
      b2.AddPatternOnly("(set (reg:SI 2 v0) (reg:SI 73))");
      b2.AddPatternOnly("(use (reg:SI 2 v0))");
      loop_cfg.rpo_blocks = {b0, b1, b2};
      ExpectFullCombineParity(loop_cfg, mips1_o2, "dispatch_mode_prepass_nonzero_loop",
                              /*expect_merge=*/true);
    }
  }
}

TEST(CombineModelUnitTest, CarryForwardCompareSelectCcModeAndVerifyBlockLocal) {
  const CompilationProfile mips1_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const CombineTargetConfig cfg = CombineTargetConfig::FromProfile(mips1_o2);

  // Carry-Forward 1B: `SimplifySet` `COMPARE` / `SELECT_CC_MODE` / `undobuf.other_insn`
  // (`combine.c:4235-4356`). When `(set (reg:CC_FP 67) (compare:CC_FP f0 f1))` has
  // single consumer `(if_then_else (ne (reg:CC_FP 67) (const_int 0)) ...)` and
  // `SELECT_CC_MODE(NE, DF)` selects `CC_REV_FP`, `SimplifySet` updates both `dest`
  // and `pending_other_pat` transactionally without mutating `insns[1]`.
  {
    CombineInsn cmp_insn;
    cmp_insn.cuid = 1;
    cmp_insn.pattern =
        MustParseExpr("(set (reg:CC_FP 67) (compare:CC_FP (reg:DF 72) (reg:DF 73)))");
    CombineInsn br_insn;
    br_insn.cuid = 2;
    br_insn.is_jump = true;
    br_insn.log_links = {0};
    br_insn.pattern = MustParseExpr(
        "(set (pc) (if_then_else (ne (reg:CC_FP 67) (const_int 0)) (label_ref L0) (pc)))");
    RtlRegNote dead_cc;
    dead_cc.kind = RtlMachineMode::kRegDead;
    dead_cc.list_op = RtlOp::kExprList;
    dead_cc.datum = MustParseExpr("(reg:CC_FP 67)");
    br_insn.reg_notes.push_back(dead_cc);

    std::vector<CombineInsn> insns = {cmp_insn, br_insn};
    CombineStreamContext stream_ctx;
    stream_ctx.insns = absl::MakeSpan(insns);
    stream_ctx.subst_insn_idx = 0;
    const CombineValueState state;
    const RtlExpr orig_br_pat = insns[1].pattern;

    const RtlExpr simplified = SimplifySet(insns[0].pattern, state, cfg, &stream_ctx);
    EXPECT_TRUE(IsCcRevFpMode(simplified.SetDest()));
    EXPECT_TRUE(IsCcRevFpMode(simplified.SetSrc()));
    EXPECT_EQ(stream_ctx.other_insn_idx, 1);
    ASSERT_TRUE(stream_ctx.pending_other_pat.has_value());
    EXPECT_TRUE(IsCcRevFpMode(stream_ctx.pending_other_pat->SetSrc().children[0].children[0]));
    // Original `insns[1].pattern` must remain untouched until commit (transactional rollback).
    EXPECT_EQ(insns[1].pattern, orig_br_pat);
  }

  // `VerifyBlockLocalCombine` unit test: exact match vs mismatch reporting.
  {
    RtlBasicBlock pre;
    pre.id = 0;
    pre.AddPatternOnly(
        "(set (reg:QI 72) (mem:QI (reg:SI 4 a0))) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    pre.AddPatternOnly(
        "(set (reg:SI 2 v0) (zero_extend:SI (reg:QI 72))) (expr_list:REG_DEAD (reg:QI 72) (nil))");
    pre.AddPatternOnly("(use (reg:SI 2 v0))");

    RtlBasicBlock exp;
    exp.id = 0;
    exp.AddPatternOnly(
        "(set (reg:SI 2 v0) (zero_extend:SI (mem:QI (reg:SI 4 a0)))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    exp.AddPatternOnly("(use (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))");

    const CombineReplayResult ok = VerifyBlockLocalCombine(pre, exp, mips1_o2);
    EXPECT_TRUE(ok.exact_match) << ok.first_diff_detail;
    EXPECT_TRUE(ok.mismatched_blocks.empty());
    EXPECT_FALSE(ok.successes.empty());

    RtlBasicBlock bad = exp;
    bad.instructions[0] = "(set (reg:SI 2 v0) (const_int 0))";
    bad.SyncRtlInsnsFromInstructions();
    const CombineReplayResult fail = VerifyBlockLocalCombine(pre, bad, mips1_o2);
    EXPECT_FALSE(fail.exact_match);
    EXPECT_EQ(fail.mismatched_blocks, (absl::btree_set<size_t>{0}));
    EXPECT_FALSE(fail.first_diff_detail.empty());
  }
}

TEST_F(CombineModelDifferentialTest, CombinePassLiveCompiledC89MultiProfileParity) {
  static constexpr std::string_view kComplexC89 = R"c(
extern int ext_fn(int x, int y);
int g_arr[64];

struct Pair {
  signed char a;
  unsigned short b;
  int c;
  double d;
};

int combine_showcase(struct Pair* p, const signed char* sbuf, const unsigned char* ubuf,
                     volatile int* vptr, int n, int m, double x, float y) {
  int acc = 0;
  int i;
  if (n <= 10 && m != 0) {
    acc += (int)p->a + (int)p->b + sbuf[n] + (int)ubuf[m];
    acc += g_arr[n & 63];
    acc += *vptr;
  } else if ((n ^ m) == 0) {
    acc = ext_fn(n + 1, m - 1);
  } else {
    int q = n / (m | 1);
    int r = n % (m | 1);
    acc = q * 3 + r;
  }
  for (i = 0; i < (n & 7); ++i) {
    acc ^= ((sbuf[i] << 2) + (int)(x + (double)p->c));
    if (acc & 0x400) {
      acc += (int)y;
    }
  }
  if (x < (double)y) {
    p->c = (int)x;
    p->d = (double)acc;
  }
  return acc;
}
)c";

  static constexpr std::string_view kBitAndInt64C89 = R"c(
long long combine_int64_and_bits(long long a, long long b, int x, unsigned int u) {
  long long res = (a + b) ^ (a - b);
  int mask_flag = ((x & 0x8000) != 0) + (u <= 25U) + (x == 0) + (~(x | (int)u));
  if (x < 0) {
    res += (long long)(x + 5);
  } else {
    res -= (long long)((u >> 3) & 0xffU);
  }
  return res + (long long)mask_flag;
}
)c";

  static constexpr std::string_view kSwitchBitfieldsC89 = R"c(
struct Bits {
  unsigned a : 5;
  int b : 7;
  unsigned c : 11;
  signed char tag;
  short vals[16];
};

int combine_switch_bitfields(struct Bits* bp, int sel, unsigned int u, int* big_arr) {
  int out = (int)bp->a + bp->b + (int)bp->c;
  switch (sel) {
    case 0:
      bp->a = (unsigned)(u & 31U);
      out += big_arr[20000];
      break;
    case 1:
      bp->b = (int)((sel << 25) >> 25);
      out -= (int)(unsigned short)bp->vals[u & 15U];
      break;
    case 2:
      out ^= (int)((u >> 12) & 0x3fU) + ((u & 0x10000U) != 0);
      break;
    case 3:
      out += (int)bp->tag * 17 + (sel <= 0);
      break;
    case 4:
      out = (out << 5) | ((unsigned int)out >> 27);
      break;
    case 5:
      bp->c = (unsigned)((u + 7U) & 0x7ffU);
      out += big_arr[sel + 12345];
      break;
    default:
      out = -out - 1;
      break;
  }
  return out;
}
)c";

  static constexpr std::string_view kFpLibcallAndLoopsC89 = R"c(
extern double ext_dbl(double x);
int combine_fp_libcall_loops(float* fa, double* da, long long* la, int n, long long d) {
  int i;
  int sum = 0;
  double acc = 0.0;
  for (i = 0; i < n; ++i) {
    float f = fa[i];
    double v = da[i];
    if (f < 0.0f) {
      f = -f;
    }
    if (v != (double)f) {
      acc += v * (double)f;
    } else {
      acc -= ext_dbl(v);
    }
    if (i & 1) {
      long long q = la[i] / (d | 1LL);
      long long r = la[i] % (d | 1LL);
      sum += (int)(q + r);
    }
  }
  da[0] = acc;
  fa[0] = (float)acc;
  return sum + (int)acc;
}
)c";

  static constexpr std::string_view kStackSlotsAndCallsC89 = R"c(
extern void ext_sink(int* buf, int n);
int combine_stack_and_calls(int a, int b, unsigned short* us, signed short* ss) {
  int local[8];
  int i;
  int tot = 0;
  for (i = 0; i < 8; ++i) {
    local[i] = (int)us[i] - (int)ss[i] + ((a + i) ^ b);
  }
  ext_sink(local, 8);
  for (i = 0; i < 8; ++i) {
    int v = local[i];
    if ((v & 0x80000000) != 0) {
      tot += (v < b) ? v : b;
    } else if (v <= 100) {
      tot -= v;
    } else {
      tot += (v >> 4) & 0xff;
    }
  }
  return tot;
}
)c";

  const std::vector<CompilationProfile> profiles = {
      {.optimize_level = 0, .c_flags = {"-O0", "-mips1"}},
      {.optimize_level = 1, .c_flags = {"-O1", "-mips1"}},
      {.optimize_level = 2, .c_flags = {"-O2", "-mips1"}},
      {.optimize_level = 3, .c_flags = {"-O3", "-mips1"}},
      {.optimize_level = 2, .c_flags = {"-O2", "-mips3"}},
      {.optimize_level = 2, .c_flags = {"-O2", "-mips3", "-mgp64", "-mfp64"}},
      {.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-mel"}},
  };

  struct C89TestSpec {
    std::string_view src;
    std::string_view fn_name;
    std::string_view tag_prefix;
  };
  const std::vector<C89TestSpec> specs = {
      {kComplexC89, "combine_showcase", "showcase"},
      {kBitAndInt64C89, "combine_int64_and_bits", "int64"},
      {kSwitchBitfieldsC89, "combine_switch_bitfields", "switch_bf"},
      {kFpLibcallAndLoopsC89, "combine_fp_libcall_loops", "fp_libcall"},
      {kStackSlotsAndCallsC89, "combine_stack_and_calls", "stack_calls"},
  };

  for (const CompilationProfile& prof : profiles) {
    const std::string tag =
        absl::StrCat("O", prof.optimize_level, "_", absl::StrJoin(prof.c_flags, "_"));
    for (const C89TestSpec& spec : specs) {
      const auto trace = hooks->TraceForwardCompilation(spec.src, spec.fn_name, prof.c_flags,
                                                        absl::StrCat(spec.tag_prefix, "_", tag));
      auto flow_it = trace.pass_snapshots.find(RtlPassKind::kFlow);
      ASSERT_NE(flow_it, trace.pass_snapshots.end())
          << "Missing .05.flow for " << spec.fn_name << " " << tag;
      ExpectFullCombineParity(flow_it->second, prof, absl::StrCat(spec.fn_name, "_", tag),
                              /*expect_merge=*/prof.optimize_level > 0);
    }
  }
}

TEST_F(CombineModelDifferentialTest, CombinePassF2AuditRegressionsLiveGccParity) {
  const CompilationProfile mips1_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  // 1. Clobber-strip on `-1` enabling 2-`SET` `PARALLEL` `REG_UNUSED` drop
  //    (`combine.c:8399-8451, 1703-1729`) + clean `REG_UNUSED (scratch)` drop:
  //    `r72 = 1; parallel [v0 = div(a0, r72), r73 = mod(a0, r72), 3x clobber(scratch:SI)]`
  //    with `r73` unused -> `div(a0, 1) = a0`, `mod(a0, 1) = 0`, clobbers stripped on `-1`,
  //    then `REG_UNUSED r73` drops the 2nd SET -> `(set (reg:SI 2 v0) (reg:SI 4 a0))`.
  {
    const RtlControlFlowGraph cfg = MakeSingleBlockCfg({
        "(set (reg:SI 72) (const_int 1))",
        "(parallel [(set (reg:SI 2 v0) (div:SI (reg:SI 4 a0) (reg:SI 72))) "
        "(set (reg:SI 73) (mod:SI (reg:SI 4 a0) (reg:SI 72))) "
        "(clobber (scratch:SI)) (clobber (scratch:SI)) (clobber (scratch:SI))])",
        "(use (reg:SI 2 v0))",
    });
    ExpectFullCombineParity(cfg, mips1_o2, "clobber_strip_on_fail_then_2set_unused_drop",
                            /*expect_merge=*/true);
    const CombinePassResult res = RunCombinePass(cfg, mips1_o2);
    ASSERT_FALSE(res.successes.empty());
    ASSERT_EQ(res.post_cfg.rpo_blocks[0].instructions.size(), 2U);
    EXPECT_EQ(res.post_cfg.rpo_blocks[0].instructions[0],
              "(set (reg:SI 2 v0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  }

  // 2. Synthetic `!has_existing_flow` with argument setup `(set (reg:SI 4 a0) ...)`
  //    feeding a `CALL_INSN` (`flow.c:1593-1638`): `$a0` setup must survive dead-insn
  //    elimination and combine with its constant producer identically to live GCC.
  {
    const RtlControlFlowGraph cfg = MakeSingleBlockCfg({
        "(set (reg:SI 72) (const_int 42))",
        "(set (reg:SI 4 a0) (plus:SI (reg:SI 16 s0) (reg:SI 72)))",
        "(call (mem:QI (symbol_ref:SI (\"ext_arg_fn\"))) (const_int 0))",
        "(set (reg:SI 2 v0) (reg:SI 16 s0))",
        "(use (reg:SI 2 v0))",
    });
    EXPECT_FALSE(HasExistingFlowState(cfg));
    ExpectFullCombineParity(cfg, mips1_o2, "no_flow_state_call_arg_setup_survives",
                            /*expect_merge=*/true);
    const CombinePassResult res = RunCombinePass(cfg, mips1_o2);
    ASSERT_EQ(res.post_cfg.rpo_blocks[0].instructions.size(), 4U);
    EXPECT_EQ(res.post_cfg.rpo_blocks[0].instructions[0],
              "(set (reg:SI 4 a0) (plus:SI (reg:SI 16 s0) (const_int 42)))");
  }

  // 3a. Genuine 4-insn `FindSplitPoint` `case AND:` single-use bit extraction
  //     (`combine.c:2581-2606`, `combine_model_compound.cc:2841-2865`):
  //     `r72 = 32768; r73 = r72 << 1; r74 = a0 & r73; v0 = (r74 != 0)` ->
  //     3-insn combine `(r72, r73, r74)` forms `(set r74 (and a0 65536))` (unrecognized),
  //     `FindSplitPoint` `case AND:` finds single use `(ne r74 0)` and splits 3->2 via shift!
  {
    const RtlControlFlowGraph cfg = MakeSingleBlockCfg({
        "(set (reg:SI 72) (const_int 32768))",
        "(set (reg:SI 73) (ashift:SI (reg:SI 72) (const_int 1)))",
        "(set (reg:SI 74) (and:SI (reg:SI 4 a0) (reg:SI 73)))",
        "(set (reg:SI 2 v0) (ne:SI (reg:SI 74) (const_int 0)))",
        "(use (reg:SI 2 v0))",
    });
    ExpectFullCombineParity(cfg, mips1_o2, "4insn_find_split_point_case_and_single_use",
                            /*expect_merge=*/true);
    const CombinePassResult res = RunCombinePass(cfg, mips1_o2);
    ASSERT_FALSE(res.successes.empty());
    bool saw_split = false;
    for (const CombineSuccessEvent& ev : res.successes) {
      if (ev.produced_newi2) {
        saw_split = true;
      }
    }
    EXPECT_TRUE(saw_split);
  }

  // 3b. Empty unlabeled block followed by labeled blocks with combines (`flow.c:447-473`):
  //     verifies `this_basic_block` does not jam at `-1` and `DistributeLinks`/`DistributeNotes`
  //     operate cleanly in blocks after an empty unlabeled note-only block.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kFlow;
    cfg.sideband.max_regno = 85;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {2, 1};
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L0) (pc)))");

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = false;
    b1.successors = {2};
    b1.AddPatternOnly("(note NOTE_INSN_LOOP_BEG)");

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.successors = {3};
    b2.AddPatternOnly("(set (reg:QI 72) (mem:QI (reg:SI 5 a1)))");
    b2.AddPatternOnly("(set (reg:SI 73) (zero_extend:SI (reg:QI 72)))");
    b2.AddPatternOnly("(set (reg:SI 74) (plus:SI (reg:SI 73) (const_int 1)))");
    b2.AddPatternOnly("(set (reg:SI 2 v0) (reg:SI 74))");

    RtlBasicBlock b3;
    b3.id = 3;
    b3.has_label = true;
    b3.AddPatternOnly("(use (reg:SI 2 v0))");

    cfg.rpo_blocks = {b0, b1, b2, b3};
    ExpectFullCombineParity(cfg, mips1_o2, "empty_unlabeled_block_does_not_jam_this_basic_block",
                            /*expect_merge=*/true);
  }

  // 3c. Unreachable block interior insn unlinking (`flow.c:638-688` + `RestoreExistingFlowState`)
  //     and constant-folding conditional jump barrier emission (`combine.c:2357-2360`).
  {
    RtlControlFlowGraph unreach_cfg;
    unreach_cfg.pass = RtlPassKind::kFlow;
    unreach_cfg.sideband.max_regno = 80;
    unreach_cfg.sideband.basic_block_live_at_start[0] = {4};
    unreach_cfg.sideband.basic_block_live_at_start[1] = {4};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {0};
    b0.predecessors = {0};
    b0.has_trailing_barrier = true;
    b0.AddPatternOnly("(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.AddPatternOnly("(set (pc) (label_ref L0))");

    RtlBasicBlock b1;
    b1.id = 1;
    b1.AddPatternOnly("(set (reg:SI 72) (ashift:SI (reg:SI 4 a0) (const_int 1)))");
    b1.AddPatternOnly(
        "(set (reg:SI 73) (plus:SI (reg:SI 72) (const_int 3))) "
        "(expr_list:REG_DEAD (reg:SI 72) (nil))");
    b1.AddPatternOnly(
        "(set (reg:SI 2 v0) (ior:SI (reg:SI 73) (reg:SI 4 a0))) "
        "(expr_list:REG_DEAD (reg:SI 73) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))");
    b1.AddPatternOnly("(use (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))");

    unreach_cfg.rpo_blocks = {b0, b1};
    ExpectFullCombineParity(unreach_cfg, mips1_o2, "unreachable_block_flow_interior_deletion",
                            /*expect_merge=*/false);

    // Now make block 1 reachable via a constant-folding conditional branch in block 0;
    // `flow_analysis` preserves all 4 insns of block 1 and `combine` folds block 0 to
    // `(set (pc) (label_ref L0))` + `BARRIER`.
    RtlControlFlowGraph fold_cfg = unreach_cfg;
    fold_cfg.rpo_blocks[0].has_trailing_barrier = false;
    fold_cfg.rpo_blocks[0].successors = {0, 1};
    fold_cfg.rpo_blocks[1].predecessors = {0};
    fold_cfg.rpo_blocks[0].instructions.clear();
    fold_cfg.rpo_blocks[0].rtl_insns.clear();
    fold_cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    fold_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 75) (const_int 1))");
    fold_cfg.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (ne:SI (reg:SI 75) (const_int 0)) (label_ref L0) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 75) (nil))");
    ExpectFullCombineParity(fold_cfg, mips1_o2, "cond_jump_fold_to_uncond_preserves_successor",
                            /*expect_merge=*/true);
  }
}

TEST_F(CombineModelDifferentialTest, FuzzExposedClassARegressionsLiveGccParity) {
  const CompilationProfile mips1_o1{.optimize_level = 1, .c_flags = {"-O1", "-mips1"}};
  const CompilationProfile mips1_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const CombineTargetConfig cfg_o2 = CombineTargetConfig::FromProfile(mips1_o2);

  // Regression 1 (`mips.md:5574-5785`, `mips.h:3032-3035`): `sgt_{sf,df}` &
  // `sge_{sf,df}` require `CC_FP` (NOT `CC_REV_FP`), while only `sne_{sf,df}`
  // requires `CC_REV_FP`.
  {
    constexpr std::pair<std::string_view, bool> kCases[] = {
        {"(set (reg:CC_FP 67 $fcr31) (gt:CC_FP (reg:DF 72) (reg:DF 73)))", true},
        {"(set (reg:CC_FP 67 $fcr31) (ge:CC_FP (reg:DF 72) (reg:DF 73)))", true},
        {"(set (reg:CC_FP 67 $fcr31) (gt:CC_FP (reg:SF 72) (reg:SF 73)))", true},
        {"(set (reg:CC_FP 67 $fcr31) (ge:CC_FP (reg:SF 72) (reg:SF 73)))", true},
        {"(set (reg:CC_REV_FP 67 $fcr31) (gt:CC_REV_FP (reg:DF 72) (reg:DF 73)))", false},
        {"(set (reg:CC_REV_FP 67 $fcr31) (ge:CC_REV_FP (reg:DF 72) (reg:DF 73)))", false},
        {"(set (reg:CC_REV_FP 67 $fcr31) (ne:CC_REV_FP (reg:DF 72) (reg:DF 73)))", true},
        {"(set (reg:CC_FP 67 $fcr31) (ne:CC_FP (reg:DF 72) (reg:DF 73)))", false},
    };
    for (const auto& [sexpr, expected_ok] : kCases) {
      const auto [gcc_code, _] = RunGccRecogNoVolatile(sexpr, mips1_o2);
      const RecognizedInsn model_res = RecogMipsInsnForCombine(MustParseExpr(sexpr), cfg_o2);
      EXPECT_EQ(gcc_code >= 0, expected_ok) << sexpr;
      EXPECT_EQ(model_res.insn_code >= 0, expected_ok) << sexpr;
    }
  }

  // Regression 2 (`flow.c:1478-1518` + `function_hooks.cc:3264-3273`): when
  // `has_existing_flow` is true and a dead pure insn carries `REG_UNUSED`,
  // `flow_analysis` jumps to `flushed` so it receives no `LOG_LINKS` and never
  // clobbers `reg_next_use`, even though `RestoreExistingFlowState` restores it.
  {
    RtlControlFlowGraph dead_flow_cfg;
    dead_flow_cfg.pass = RtlPassKind::kFlow;
    dead_flow_cfg.sideband.max_regno = 80;
    dead_flow_cfg.sideband.reg_n_sets[72] = 1;
    dead_flow_cfg.sideband.reg_n_sets[73] = 1;
    dead_flow_cfg.sideband.reg_n_sets[74] = 1;
    dead_flow_cfg.sideband.reg_n_sets[75] = 1;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b0.AddPatternOnly(
        "(set (reg:SI 73) (plus:SI (reg:SI 72) (const_int 4))) "
        "(expr_list:REG_UNUSED (reg:SI 73) (nil))");
    b0.AddPatternOnly(
        "(set (reg:QI 74) (mem:QI (reg:SI 72))) (expr_list:REG_DEAD (reg:SI 72) (nil))");
    b0.AddPatternOnly(
        "(set (reg:SI 75) (zero_extend:SI (reg:QI 74))) (expr_list:REG_DEAD (reg:QI 74) (nil))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (reg:SI 75)) (expr_list:REG_DEAD (reg:SI 75) (nil))");
    b0.AddPatternOnly("(use (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    dead_flow_cfg.rpo_blocks = {b0};
    ExpectFullCombineParity(dead_flow_cfg, mips1_o2, "existing_flow_dead_insn_suppresses_log_links",
                            /*expect_merge=*/true);
  }

  // Regression 3 (`gcc_context.cc:3677-3734`): when `!has_existing_flow` and
  // `flow_analysis` deletes all insns of an unlabeled block, the empty unlabeled
  // block is compacted out with remapped CFG edges matching `DematerializeToCfg`.
  {
    RtlControlFlowGraph empty_blk_cfg;
    empty_blk_cfg.pass = RtlPassKind::kFlow;
    empty_blk_cfg.sideband.max_regno = 80;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {2, 1};
    b0.AddPatternOnly("(set (reg:SI 72) (const_int 1))");
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (ne:SI (reg:SI 72) (const_int 0)) (label_ref L0) (pc)))");
    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 4 a0) (const_int 7)))");
    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0, 1};
    b2.AddPatternOnly("(set (reg:SI 2 v0) (reg:SI 4 a0))");
    b2.AddPatternOnly("(use (reg:SI 2 v0))");
    empty_blk_cfg.rpo_blocks = {b0, b1, b2};
    ExpectFullCombineParity(empty_blk_cfg, mips1_o2, "empty_unlabeled_block_compacted_post_flow",
                            /*expect_merge=*/true);
  }

  // Regression 4a (`combine.c:3379-3404` + `cse.c:3930`): De Morgan `(not (ior X X))`
  // allocates two distinct `NOT` nodes (`in1 != in2`), so `simplify_binary_operation(AND)`
  // must NOT fold `(and (not X) (not X))` -> `(not X)` in either 2-insn or 3-insn
  // substitution at `-O1`.
  {
    RtlControlFlowGraph demorgan_self_cfg;
    demorgan_self_cfg.pass = RtlPassKind::kFlow;
    demorgan_self_cfg.sideband.max_regno = 85;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 73) (reg:SI 5 a1))");
    b0.AddPatternOnly("(set (reg:SI 74) (ior:SI (reg:SI 73) (reg:SI 73)))");
    b0.AddPatternOnly("(set (reg:SI 75) (not:SI (reg:SI 74)))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (xor:SI (reg:SI 75) (reg:SI 73)))");
    b0.AddPatternOnly("(use (reg:SI 2 v0))");
    demorgan_self_cfg.rpo_blocks = {b0};
    ExpectFullCombineParity(demorgan_self_cfg, mips1_o1, "demorgan_not_ior_self_nonmerge_o1",
                            /*expect_merge=*/false);
  }

  // Regression 4b (`combine.c:1614, 2897` + `cse.c:3919`): at `-O1`, 3-insn
  // `subst(..., unique_copy=0)` shares `MEM` pointer `M == M` across `(xor M M)`
  // so `(ior (xor M M) M)` folds to `M`.
  {
    RtlControlFlowGraph shared_mem_xor_cfg;
    shared_mem_xor_cfg.pass = RtlPassKind::kFlow;
    shared_mem_xor_cfg.sideband.max_regno = 90;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:DI 76) (mem:DI (plus:SI (reg:SI 4 a0) (const_int 16))))");
    b0.AddPatternOnly("(set (reg:DI 85) (xor:DI (reg:DI 76) (reg:DI 76)))");
    b0.AddPatternOnly("(set (reg:DI 86) (ior:DI (reg:DI 85) (reg:DI 76)))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (subreg:SI (reg:DI 86) 1))");
    b0.AddPatternOnly("(use (reg:SI 2 v0))");
    shared_mem_xor_cfg.rpo_blocks = {b0};
    ExpectFullCombineParity(shared_mem_xor_cfg, mips1_o1, "shared_mem_xor_self_3insn_fold_o1",
                            /*expect_merge=*/true);
  }

  // Regression 4c (`combine.c:2897` + `cse.c:3930` positive `op0 == op1` via
  // `unique_copy = 0`): `r72 = (not a0); v0 = (and r72 r72)` substitutes the
  // same `NOT` pointer into both arms of `AND` and folds to `(not a0)`.
  {
    RtlControlFlowGraph shared_not_and_cfg;
    shared_not_and_cfg.pass = RtlPassKind::kFlow;
    shared_not_and_cfg.sideband.max_regno = 80;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 72) (not:SI (reg:SI 4 a0)))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (and:SI (reg:SI 72) (reg:SI 72)))");
    b0.AddPatternOnly("(use (reg:SI 2 v0))");
    shared_not_and_cfg.rpo_blocks = {b0};
    ExpectFullCombineParity(shared_not_and_cfg, mips1_o2, "shared_not_and_self_unique_copy_0",
                            /*expect_merge=*/true);
  }

  // Regression 4d (`cse.c:3919, 3930` negative `op0 != op1` distinct compound
  // RTX nodes): `r72 = (plus a0 1); r73 = (plus a0 1); v0 = (xor/and r72 r73)`
  // produces two distinct `PLUS` pointers (`op0 != op1`) and must NOT fold.
  for (const std::string_view op : {"xor", "and"}) {
    RtlControlFlowGraph distinct_plus_cfg;
    distinct_plus_cfg.pass = RtlPassKind::kFlow;
    distinct_plus_cfg.sideband.max_regno = 80;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.AddPatternOnly(absl::StrCat("(set (reg:SI 2 v0) (", op, ":SI (reg:SI 72) (reg:SI 73)))"));
    b0.AddPatternOnly("(use (reg:SI 2 v0))");
    distinct_plus_cfg.rpo_blocks = {b0};
    ExpectFullCombineParity(distinct_plus_cfg, mips1_o2,
                            absl::StrCat("distinct_plus_", op, "_nonfold"),
                            /*expect_merge=*/false);
  }

  // Regression 8 (Blind F3 `KernelPacketDecoder` block 25 — `RtlExpr` self-child
  // assignment UB aliasing in `SimplifyShiftConst`): `varop = varop.children[0]`
  // previously corrupted `(xor (xor A B) C)` into `(xor (xor A B) B)` during
  // `ExpandCompoundOperation` -> `SimplifyShiftConst` (`ashift 24` + `lshiftrt 24`).
  {
    RtlControlFlowGraph nested_xor_and_o1;
    nested_xor_and_o1.pass = RtlPassKind::kFlow;
    nested_xor_and_o1.sideband.max_regno = 140;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 109) (zero_extend:SI (mem:QI (reg:SI 4 a0))))");
    b0.AddPatternOnly("(set (reg:SI 113) (lshiftrt:SI (reg:SI 109) (const_int 4)))");
    b0.AddPatternOnly("(set (reg:SI 115) (zero_extend:SI (mem:HI (reg:SI 5 a1))))");
    b0.AddPatternOnly("(set (reg:SI 130) (xor:SI (reg:SI 109) (reg:SI 113)))");
    b0.AddPatternOnly("(set (reg:SI 130) (xor:SI (reg:SI 130) (reg:SI 115)))");
    b0.AddPatternOnly("(set (reg:SI 130) (and:SI (reg:SI 130) (const_int 255)))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 130) (reg:SI 113)))");
    b0.AddPatternOnly("(use (reg:SI 2 v0))");
    nested_xor_and_o1.rpo_blocks = {b0};
    ExpectFullCombineParity(nested_xor_and_o1, mips1_o1, "nested_xor_and_detach_child_o1",
                            /*expect_merge=*/false);

    RtlControlFlowGraph nested_xor_and_o2;
    nested_xor_and_o2.pass = RtlPassKind::kFlow;
    nested_xor_and_o2.sideband.max_regno = 180;
    RtlBasicBlock b1;
    b1.id = 0;
    b1.AddPatternOnly("(set (reg:SI 133) (reg:SI 4 a0))");
    b1.AddPatternOnly("(set (reg:SI 115) (lshiftrt:SI (reg:SI 5 a1) (const_int 4)))");
    b1.AddPatternOnly("(set (reg:SI 117) (zero_extend:SI (mem:HI (reg:SI 6 a2))))");
    b1.AddPatternOnly("(set (reg:SI 170) (xor:SI (reg:SI 133) (reg:SI 115)))");
    b1.AddPatternOnly("(set (reg:SI 171) (xor:SI (reg:SI 170) (reg:SI 117)))");
    b1.AddPatternOnly("(set (reg:SI 133) (and:SI (reg:SI 171) (const_int 255)))");
    b1.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 133) (reg:SI 115)))");
    b1.AddPatternOnly("(use (reg:SI 2 v0))");
    nested_xor_and_o2.rpo_blocks = {b1};
    ExpectFullCombineParity(nested_xor_and_o2, mips1_o2, "nested_xor_and_detach_child_o2",
                            /*expect_merge=*/false);
  }
}

TEST(CombineModelUnitTest, FinalReviewUbAndBoundaryRegressions) {
  const CombineTargetConfig cfg =
      CombineTargetConfig::FromProfile({.optimize_level = 2, .c_flags = {"-O2", "-mips1"}});
  CombineValueState state;

  // Tech #1: `SimplifyPlusMinus` self-child detachment across nested
  // `PLUS`/`MINUS`/`NEG`/`NOT`/`CONST` and post-simplify `NEG` unwrapping.
  // Note: `SimplifyBinaryOperation` invokes `SimplifyPlusMinus` whenever at least one
  // operand is `PLUS` or `MINUS` and `op0 != op1`, so every case below enters it directly.
  {
    const std::optional<RtlExpr> cancel = SimplifyBinaryOperation(
        RtlOp::kMinus, RtlMachineMode::kSi, MustParseExpr("(plus:SI (reg:SI 72) (reg:SI 73))"),
        MustParseExpr("(plus:SI (reg:SI 73) (reg:SI 72))"));
    ASSERT_TRUE(cancel.has_value());
    EXPECT_EQ(cancel->op, RtlOp::kConstInt);
    EXPECT_EQ(cancel->int_val, 0);

    const std::optional<RtlExpr> nested_pm = SimplifyBinaryOperation(
        RtlOp::kPlus, RtlMachineMode::kSi,
        MustParseExpr("(minus:SI (plus:SI (reg:SI 72) (const_int 5)) (reg:SI 73))"),
        MustParseExpr("(minus:SI (reg:SI 73) (const_int 5))"));
    ASSERT_TRUE(nested_pm.has_value());
    EXPECT_EQ(nested_pm->op, RtlOp::kReg);
    EXPECT_EQ(nested_pm->RegNo(), 72);

    const std::optional<RtlExpr> nested_neg = SimplifyBinaryOperation(
        RtlOp::kPlus, RtlMachineMode::kSi,
        MustParseExpr("(plus:SI (neg:SI (reg:SI 72)) (reg:SI 73))"), MustParseExpr("(reg:SI 72)"));
    ASSERT_TRUE(nested_neg.has_value());
    EXPECT_EQ(nested_neg->op, RtlOp::kReg);
    EXPECT_EQ(nested_neg->RegNo(), 73);

    const std::optional<RtlExpr> nested_not = SimplifyBinaryOperation(
        RtlOp::kPlus, RtlMachineMode::kSi, MustParseExpr("(not:SI (reg:SI 72))"),
        MustParseExpr("(plus:SI (reg:SI 72) (const_int 1))"));
    ASSERT_TRUE(nested_not.has_value());
    EXPECT_EQ(nested_not->op, RtlOp::kConstInt);
    EXPECT_EQ(nested_not->int_val, 0);

    const std::optional<RtlExpr> nested_const = SimplifyBinaryOperation(
        RtlOp::kMinus, RtlMachineMode::kSi,
        MustParseExpr("(plus:SI (const:SI (plus:SI (symbol_ref:SI (\"g_sym\")) (const_int 8))) "
                      "(reg:SI 72))"),
        MustParseExpr("(const:SI (plus:SI (symbol_ref:SI (\"g_sym\")) (const_int 4)))"));
    ASSERT_TRUE(nested_const.has_value());
    EXPECT_EQ(nested_const->op, RtlOp::kPlus);
    ASSERT_EQ(nested_const->children.size(), 2u);
    EXPECT_EQ(nested_const->children[0].op, RtlOp::kReg);
    EXPECT_EQ(nested_const->children[0].RegNo(), 72);
    EXPECT_EQ(nested_const->children[1].op, RtlOp::kConstInt);
    EXPECT_EQ(nested_const->children[1].int_val, 4);

    // Triggers post-simplify `ops[i]->op == RtlOp::kNeg` detach (`combine_model_compound.cc:596`):
    // flattening `((0 + r73) - (r72 + r73))` pairs `(minus 0 r72) -> (neg r72)` and unwraps it.
    const std::optional<RtlExpr> post_neg = SimplifyBinaryOperation(
        RtlOp::kMinus, RtlMachineMode::kSi, MustParseExpr("(plus:SI (const_int 0) (reg:SI 73))"),
        MustParseExpr("(plus:SI (reg:SI 72) (reg:SI 73))"));
    ASSERT_TRUE(post_neg.has_value());
    EXPECT_EQ(post_neg->op, RtlOp::kNeg);
    ASSERT_EQ(post_neg->children.size(), 1u);
    EXPECT_EQ(post_neg->children[0].RegNo(), 72);
  }

  // Tech #2: Zero-width `CC_FP` / `CC_REV_FP` modes in `NonzeroBits` &
  // `NumSignBitCopies`, plus huge `ASHIFTRT` shift counts without int overflow.
  {
    for (const std::string_view mode_str : {"CC_FP", "CC_REV_FP"}) {
      const RtlExpr cc_reg = MustParseExpr(absl::StrCat("(reg:", mode_str, " 66)"));
      EXPECT_EQ(state.NonzeroBits(cc_reg, RtlMachineMode::kVoid, cfg), ~UHostWideInt{0});
      EXPECT_EQ(state.NumSignBitCopies(cc_reg, RtlMachineMode::kVoid, cfg), 1);
    }

    const RtlExpr huge_shift_i32 =
        MustParseExpr("(ashiftrt:SI (reg:SI 72) (const_int 2147483647))");
    EXPECT_EQ(state.NumSignBitCopies(huge_shift_i32, RtlMachineMode::kSi, cfg), 32);

    const RtlExpr huge_shift_i64 =
        MustParseExpr("(ashiftrt:SI (reg:SI 72) (const_int 9000000000))");
    EXPECT_EQ(state.NumSignBitCopies(huge_shift_i64, RtlMachineMode::kSi, cfg), 32);

    // `RecordValueForReg` computes `nz`/`sbc` before inserting `reg_last_set_value`.
    CombineValueState self_state;
    const RtlExpr r72 = MustParseExpr("(reg:SI 72)");
    const RtlExpr self_plus = MustParseExpr("(plus:SI (reg:SI 72) (const_int 1))");
    self_state.RecordValueForReg(r72, /*insn_cuid=*/0, &self_plus, cfg);
    EXPECT_EQ(self_state.NonzeroBits(r72, RtlMachineMode::kSi, cfg), ~UHostWideInt{0});
  }

  // Tech #3: Zero-width `mode_width` in `SimplifyComparison` (`CanonicalizeConstComparison` /
  // `StepConstComparisonOp0`), `ForceToMode` `xbits == 0`, and out-of-bounds `MakeExtraction` /
  // `MakeCompoundOperation` shift/rotate counts.
  {
    RtlExpr op0 = MustParseExpr("(eq (reg:SI 72) (reg:SI 73))");
    RtlExpr op1 = RtlExpr::MakeConstInt(0);
    const RtlOp res_le = SimplifyComparison(RtlOp::kLe, &op0, &op1, state, cfg);
    EXPECT_EQ(res_le, RtlOp::kLe);

    for (const RtlOp cmp : {RtlOp::kGt, RtlOp::kLtu, RtlOp::kLeu, RtlOp::kGeu, RtlOp::kGtu}) {
      RtlExpr lhs = MustParseExpr("(reg:CC_FP 66)");
      RtlExpr rhs = RtlExpr::MakeConstInt(cmp == RtlOp::kLeu || cmp == RtlOp::kGtu ? 1 : 0);
      (void)SimplifyComparison(cmp, &lhs, &rhs, state, cfg);
    }
    RtlExpr neg_void = MustParseExpr("(neg (reg:CC_FP 66))");
    RtlExpr zero_op = RtlExpr::MakeConstInt(0);
    (void)SimplifyComparison(RtlOp::kLt, &neg_void, &zero_op, state, cfg);

    RtlExpr and_void = MustParseExpr("(and (reg:CC_FP 66) (const_int 0))");
    zero_op = RtlExpr::MakeConstInt(0);
    (void)SimplifyComparison(RtlOp::kEq, &and_void, &zero_op, state, cfg);

    // `ForceToMode` with `xbits == 0` (`VOID` / `CC_FP`-mode `ASHIFTRT`): must guard
    // `xbits > 0` before computing `1 << (xbits - 1)`.
    const RtlExpr void_ashr = MustParseExpr("(ashiftrt (reg:SI 72) (const_int 4))");
    const RtlExpr forced =
        ForceToMode(void_ashr, RtlMachineMode::kSi, /*mask=*/1U, nullptr, false, state, cfg);
    EXPECT_EQ(forced.op, RtlOp::kSubreg);
    ASSERT_EQ(forced.children.size(), 1u);
    EXPECT_EQ(forced.children[0].op, RtlOp::kLshiftrt);
    const RtlExpr cc_ashr = MustParseExpr("(ashiftrt:CC_FP (reg:SI 72) (const_int 4))");
    const RtlExpr forced_cc =
        ForceToMode(cc_ashr, RtlMachineMode::kSi, /*mask=*/0x10U, nullptr, false, state, cfg);
    EXPECT_EQ(forced_cc.op, RtlOp::kSubreg);
    ASSERT_EQ(forced_cc.children.size(), 1u);
    EXPECT_EQ(forced_cc.children[0].op, RtlOp::kAshiftrt);

    // `MakeExtraction` rejects `len <= 0`, `pos < 0`, and negative constant `pos_rtx`.
    const RtlExpr r72 = MustParseExpr("(reg:SI 72)");
    EXPECT_FALSE(MakeExtraction(RtlMachineMode::kSi, r72, /*pos=*/0, nullptr, /*len=*/0,
                                /*unsignedp=*/true, false, false, state, cfg)
                     .has_value());
    EXPECT_FALSE(MakeExtraction(RtlMachineMode::kSi, r72, /*pos=*/0, nullptr, /*len=*/-4,
                                /*unsignedp=*/true, false, false, state, cfg)
                     .has_value());
    EXPECT_FALSE(MakeExtraction(RtlMachineMode::kSi, r72, /*pos=*/-1, nullptr, /*len=*/8,
                                /*unsignedp=*/true, false, false, state, cfg)
                     .has_value());
    const RtlExpr neg_pos = RtlExpr::MakeConstInt(-3);
    EXPECT_FALSE(MakeExtraction(RtlMachineMode::kSi, r72, /*pos=*/0, &neg_pos, /*len=*/8,
                                /*unsignedp=*/true, false, false, state, cfg)
                     .has_value());

    // `MakeCompoundOperation` guards out-of-range rotate & right-shift counts.
    const RtlExpr bad_rot =
        MustParseExpr("(and:SI (rotate:SI (reg:SI 72) (const_int 40)) (const_int 15))");
    EXPECT_NE(MakeCompoundOperation(bad_rot, RtlOp::kSet, state, cfg).op, RtlOp::kZeroExtract);
    const RtlExpr bad_lshr =
        MustParseExpr("(lshiftrt:SI (ashift:SI (reg:SI 72) (const_int 4)) (const_int 40))");
    EXPECT_EQ(MakeCompoundOperation(bad_lshr, RtlOp::kSet, state, cfg).op, RtlOp::kLshiftrt);
    const RtlExpr bad_ashr =
        MustParseExpr("(ashiftrt:SI (ashift:SI (reg:SI 72) (const_int -2)) (const_int 4))");
    EXPECT_EQ(MakeCompoundOperation(bad_ashr, RtlOp::kSet, state, cfg).op, RtlOp::kAshiftrt);
  }
}

TEST(CombineModelUnitTest, FloatConstDoubleIdentitiesAndDistributiveMult) {
  const CombineTargetConfig cfg =
      CombineTargetConfig::FromProfile({.optimize_level = 2, .c_flags = {"-O2", "-mips2"}});
  const CombineValueState state;
  const RtlExpr r86_df = MustParseExpr("(reg:DF 86)");
  const RtlExpr r86_sf = MustParseExpr("(reg:SF 86)");
  const RtlExpr r108_df = MustParseExpr("(reg:DF 108)");
  const RtlExpr df_zero = MustParseExpr("(const_double:DF (cc0) 0 0)");
  const RtlExpr df_half = MustParseExpr("(const_double:DF (cc0) 0 1071644672)");
  const RtlExpr df_one = MustParseExpr("(const_double:DF (cc0) 0 1072693248)");
  const RtlExpr df_two = MustParseExpr("(const_double:DF (cc0) 0 1073741824)");
  const RtlExpr df_neg_one = MustParseExpr("(const_double:DF (cc0) 0 -1074790400)");
  const RtlExpr sf_one = MustParseExpr("(const_double:SF (cc0) 0 1072693248)");
  const RtlExpr sf_two = MustParseExpr("(const_double:SF (cc0) 0 1073741824)");

  // Positive: verbatim `cse.c:3862-3894, 3951` float `CONST1_RTX` / `2.0` / `-1.0`.
  {
    const std::optional<RtlExpr> m1_df =
        SimplifyBinaryOperation(RtlOp::kMult, RtlMachineMode::kDf, r86_df, df_one);
    ASSERT_TRUE(m1_df.has_value());
    EXPECT_TRUE(RtxEqualP(*m1_df, r86_df));

    const std::optional<RtlExpr> m1_sf =
        SimplifyBinaryOperation(RtlOp::kMult, RtlMachineMode::kSf, r86_sf, sf_one);
    ASSERT_TRUE(m1_sf.has_value());
    EXPECT_TRUE(RtxEqualP(*m1_sf, r86_sf));

    const std::optional<RtlExpr> d1_df =
        SimplifyBinaryOperation(RtlOp::kDiv, RtlMachineMode::kDf, r86_df, df_one);
    ASSERT_TRUE(d1_df.has_value());
    EXPECT_TRUE(RtxEqualP(*d1_df, r86_df));

    const std::optional<RtlExpr> m2_df =
        SimplifyBinaryOperation(RtlOp::kMult, RtlMachineMode::kDf, r86_df, df_two);
    ASSERT_TRUE(m2_df.has_value());
    EXPECT_EQ(m2_df->op, RtlOp::kPlus);
    ASSERT_EQ(m2_df->children.size(), 2u);
    EXPECT_TRUE(RtxEqualP(m2_df->children[0], r86_df));
    EXPECT_TRUE(RtxEqualP(m2_df->children[1], r86_df));

    const std::optional<RtlExpr> m2_sf =
        SimplifyBinaryOperation(RtlOp::kMult, RtlMachineMode::kSf, r86_sf, sf_two);
    ASSERT_TRUE(m2_sf.has_value());
    EXPECT_EQ(m2_sf->op, RtlOp::kPlus);

    const std::optional<RtlExpr> mm1_df =
        SimplifyBinaryOperation(RtlOp::kMult, RtlMachineMode::kDf, r86_df, df_neg_one);
    ASSERT_TRUE(mm1_df.has_value());
    EXPECT_EQ(mm1_df->op, RtlOp::kNeg);
    ASSERT_EQ(mm1_df->children.size(), 1u);
    EXPECT_TRUE(RtxEqualP(mm1_df->children[0], r86_df));

    // Verbatim `combine.c:3664-3675`: `(mult:DF (plus:DF r86 1.0) r108)` distributes
    // to `(plus:DF (mult:DF r86 r108) r108)`.
    const RtlExpr nested = RtlExpr::MakeBinary(
        RtlOp::kMult, RtlMachineMode::kDf,
        RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kDf, r86_df, df_one), r108_df);
    const RtlExpr simp =
        SimplifyRtx(nested, RtlMachineMode::kDf, /*last=*/false, /*in_dest=*/false, state, cfg);
    EXPECT_EQ(simp.op, RtlOp::kPlus);
    ASSERT_EQ(simp.children.size(), 2u);
    EXPECT_EQ(simp.children[0].op, RtlOp::kMult);
    EXPECT_TRUE(RtxEqualP(simp.children[1], r108_df));
  }

  // Negative: IEEE float `* 0.0`, `* 0.5`, and mode-mismatched `CONST_DOUBLE` must NOT fold.
  {
    EXPECT_FALSE(
        SimplifyBinaryOperation(RtlOp::kMult, RtlMachineMode::kDf, r86_df, df_zero).has_value());
    EXPECT_FALSE(
        SimplifyBinaryOperation(RtlOp::kMult, RtlMachineMode::kDf, r86_df, df_half).has_value());
    EXPECT_FALSE(
        SimplifyBinaryOperation(RtlOp::kMult, RtlMachineMode::kDf, r86_df, sf_one).has_value());
    EXPECT_FALSE(
        SimplifyBinaryOperation(RtlOp::kDiv, RtlMachineMode::kDf, r86_df, sf_one).has_value());
    EXPECT_FALSE(
        SimplifyBinaryOperation(RtlOp::kMult, RtlMachineMode::kDf, r86_sf, df_two).has_value());
    EXPECT_FALSE(
        SimplifyBinaryOperation(RtlOp::kMult, RtlMachineMode::kDf, r86_sf, df_neg_one).has_value());
  }
}

TEST_F(CombineModelDifferentialTest, VolatileOkForceMemBlkAddressAndValidateInsnForChange) {
  // 1. `CombineTargetConfig::FromProfile` defaults and `-fforce-mem` / `-fno-force-mem`.
  const CombineTargetConfig o0_cfg =
      CombineTargetConfig::FromProfile({.optimize_level = 0, .c_flags = {"-O0", "-mips1"}});
  const CombineTargetConfig o1_cfg =
      CombineTargetConfig::FromProfile({.optimize_level = 1, .c_flags = {"-O1", "-mips1"}});
  const CombineTargetConfig o2_cfg =
      CombineTargetConfig::FromProfile({.optimize_level = 2, .c_flags = {"-O2", "-mips1"}});
  const CombineTargetConfig o0_force_mem = CombineTargetConfig::FromProfile(
      {.optimize_level = 0, .c_flags = {"-O0", "-mips1", "-fforce-mem"}});
  const CombineTargetConfig o2_no_force_mem = CombineTargetConfig::FromProfile(
      {.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-fno-force-mem"}});
  EXPECT_FALSE(o0_cfg.volatile_ok);
  EXPECT_FALSE(o2_cfg.volatile_ok);
  EXPECT_FALSE(o0_cfg.flag_force_mem);
  EXPECT_FALSE(o1_cfg.flag_force_mem);
  EXPECT_TRUE(o2_cfg.flag_force_mem);
  EXPECT_TRUE(o0_force_mem.flag_force_mem);
  EXPECT_FALSE(o2_no_force_mem.flag_force_mem);

  // 2. `volatile_ok`: `false` rejects `mem/v`, `true` accepts `mem/v`.
  CombineTargetConfig v_cfg = o2_cfg;
  v_cfg.volatile_ok = true;
  RtlExpr vol_load = MustParseExpr("(set (reg:SI 72) (mem/v:SI (reg:SI 30 $fp)))");
  EXPECT_EQ(RecogMipsInsnForCombine(vol_load, o2_cfg).insn_code, -1);
  EXPECT_GE(RecogMipsInsnForCombine(vol_load, v_cfg).insn_code, 0);
  EXPECT_FALSE(ValidateMipsInsnForChange(&vol_load, o2_cfg));
  EXPECT_TRUE(ValidateMipsInsnForChange(&vol_load, v_cfg));

  // 3. `IsLegitimateAddress` `BLKmode` bound (`mips.h:2320`, `GET_MODE_SIZE(BLKmode) == 0`).
  const CombineTargetConfig debuga_cfg = CombineTargetConfig::FromProfile(
      {.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-mdebuga"}});
  EXPECT_TRUE(IsLegitimateAddress(RtlMachineMode::kBlk,
                                  MustParseExpr("(plus:SI (reg:SI 30 $fp) (const_int 32768))"),
                                  debuga_cfg));
  EXPECT_FALSE(IsLegitimateAddress(RtlMachineMode::kBlk,
                                   MustParseExpr("(plus:SI (reg:SI 30 $fp) (const_int 32769))"),
                                   debuga_cfg));
  EXPECT_TRUE(IsLegitimateAddress(RtlMachineMode::kSi,
                                  MustParseExpr("(plus:SI (reg:SI 30 $fp) (const_int 32764))"),
                                  debuga_cfg));
  EXPECT_FALSE(IsLegitimateAddress(RtlMachineMode::kSi,
                                   MustParseExpr("(plus:SI (reg:SI 30 $fp) (const_int 32765))"),
                                   debuga_cfg));

  // 4. `ValidateMipsInsnForChange`: strict pre-reload `recog` (`added_clobbers.empty()`),
  //    `USE`/`CLOBBER`, `ASM_OPERANDS`, and trailing-`CLOBBER` stripping.
  RtlExpr bare_mul = MustParseExpr("(set (reg:SI 72) (mult:SI (reg:SI 73) (reg:SI 74)))");
  EXPECT_GE(RecogMipsInsnForCombine(bare_mul, v_cfg).insn_code, 0);
  EXPECT_FALSE(ValidateMipsInsnForChange(&bare_mul, v_cfg));

  RtlExpr full_mul = MustParseExpr(
      "(parallel[ (set (reg:SI 72) (mult:SI (reg:SI 73) (reg:SI 74))) "
      "(clobber (scratch:SI)) (clobber (scratch:SI)) ] )");
  EXPECT_TRUE(ValidateMipsInsnForChange(&full_mul, v_cfg));

  RtlExpr use_pat = MustParseExpr("(use (reg:SI 72))");
  RtlExpr clob_pat = MustParseExpr("(clobber (reg:SI 72))");
  EXPECT_TRUE(ValidateMipsInsnForChange(&use_pat, v_cfg));
  EXPECT_TRUE(ValidateMipsInsnForChange(&clob_pat, v_cfg));

  // `ASM_OPERANDS` via `check_asm_operands` (`recog.c:108-128, 1137-1345`).
  RtlExpr empty_asm = MustParseExpr("(asm_operands/v (\"\") (\"\") 0[ ] [ ] (\"\") 1)");
  EXPECT_TRUE(ValidateMipsInsnForChange(&empty_asm, v_cfg));

  RtlExpr vol_asm = MustParseExpr(
      "(set (reg:SI 72) (asm_operands:SI (\"nop\") (\"=r\") 0 "
      "[ (mem/v:SI (reg:SI 30 $fp)) ] [ (asm_input:SI (\"m\")) ] (\"t.c\") 1))");
  EXPECT_FALSE(ValidateMipsInsnForChange(&vol_asm, o2_cfg));
  EXPECT_TRUE(ValidateMipsInsnForChange(&vol_asm, v_cfg));

  RtlExpr bad_asm = MustParseExpr(
      "(set (reg:SI 72) (asm_operands:SI (\"nop\") (\"=r\") 0 "
      "[ (plus:SI (reg:SI 30 $fp) (const_int 4)) ] [ (asm_input:SI (\"r\")) ] (\"t.c\") 1))");
  EXPECT_FALSE(ValidateMipsInsnForChange(&bad_asm, v_cfg));

  RtlExpr multi_asm = MustParseExpr(
      "(parallel[ "
      "(set (reg:SI 72) (asm_operands:SI (\"nop\") (\"=r\") 0 "
      "[ (reg:SI 74) ] [ (asm_input:SI (\"r\")) ] (\"t.c\") 1)) "
      "(set (reg:SI 73) (asm_operands:SI (\"nop\") (\"=r\") 1 "
      "[ (reg:SI 74) ] [ (asm_input:SI (\"r\")) ] (\"t.c\") 1)) "
      "(clobber (reg:SI 2 v0)) ] )");
  EXPECT_TRUE(ValidateMipsInsnForChange(&multi_asm, v_cfg));

  // Trailing-`CLOBBER` stripping (`recog.c:251-279`).
  RtlExpr strip_par =
      MustParseExpr("(parallel[ (set (reg:SI 72) (reg:SI 73)) (clobber (reg:SI 74)) ] )");
  EXPECT_TRUE(ValidateMipsInsnForChange(&strip_par, v_cfg));
  EXPECT_EQ(strip_par.op, RtlOp::kSet);
  EXPECT_TRUE(RtxEqualP(strip_par, MustParseExpr("(set (reg:SI 72) (reg:SI 73))")));

  RtlExpr fail_par = MustParseExpr(
      "(parallel[ (set (reg:SI 72) (plus:SI (reg:SI 73) (const_int -32768))) "
      "(clobber (reg:SI 74)) ] )");
  const RtlExpr fail_par_orig = fail_par;
  EXPECT_FALSE(ValidateMipsInsnForChange(&fail_par, v_cfg));
  EXPECT_EQ(fail_par, fail_par_orig);
}

TEST_F(CombineModelDifferentialTest, MalformedMultiOutputParallelAsmOperandsRejected) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  CombineTargetConfig v_cfg = CombineTargetConfig::FromProfile(o2);
  v_cfg.volatile_ok = true;

  struct BadCase {
    const char* label;
    const char* sexpr;
  };
  static constexpr BadCase kCases[] = {
      {
          "mismatched_input_expr_deeper_arm0",
          "(parallel[ "
          "(set (reg:SI 72) (asm_operands/v:SI (\"nop\") (\"=r\") 0 "
          "[ (mem:SI (plus:SI (reg:SI 69) (const_int 4))) ] [ (asm_input:SI (\"m\")) ] (\"t.c\") "
          "1)) "
          "(set (reg:SI 73) (asm_operands/v:SI (\"nop\") (\"=r\") 1 "
          "[ (mem:SI (reg:SI 69)) ] [ (asm_input:SI (\"m\")) ] (\"t.c\") 1)) "
          "] )",
      },
      {
          "mismatched_input_constraint",
          "(parallel[ "
          "(set (reg:SI 72) (asm_operands/v:SI (\"nop\") (\"=r\") 0 "
          "[ (reg:SI 74) ] [ (asm_input:SI (\"m\")) ] (\"t.c\") 1)) "
          "(set (reg:SI 73) (asm_operands/v:SI (\"nop\") (\"=r\") 1 "
          "[ (reg:SI 74) ] [ (asm_input:SI (\"r\")) ] (\"t.c\") 1)) "
          "] )",
      },
      {
          "mismatched_template_string",
          "(parallel[ "
          "(set (reg:SI 72) (asm_operands/v:SI (\"nop\") (\"=r\") 0 "
          "[ (reg:SI 74) ] [ (asm_input:SI (\"r\")) ] (\"t.c\") 1)) "
          "(set (reg:SI 73) (asm_operands/v:SI (\"move %0,%1\") (\"=r\") 1 "
          "[ (reg:SI 74) ] [ (asm_input:SI (\"r\")) ] (\"t.c\") 1)) "
          "] )",
      },
      {
          "argp_vs_zero_input_mismatch",
          "(parallel[ "
          "(set (reg:SI 72) (asm_operands/v:SI (\"nop\") (\"=r\") 0 "
          "[ (mem:SI (reg:SI 0 argp)) ] [ (asm_input:SI (\"m\")) ] (\"t.c\") 1)) "
          "(set (reg:SI 73) (asm_operands/v:SI (\"nop\") (\"=r\") 1 "
          "[ (mem:SI (reg:SI 0 $0)) ] [ (asm_input:SI (\"m\")) ] (\"t.c\") 1)) "
          "] )",
      },
      {
          "mem_volatile_flag_mismatch",
          "(parallel[ "
          "(set (reg:SI 72) (asm_operands/v:SI (\"nop\") (\"=r\") 0 "
          "[ (mem/v:SI (reg:SI 69)) ] [ (asm_input:SI (\"m\")) ] (\"t.c\") 1)) "
          "(set (reg:SI 73) (asm_operands/v:SI (\"nop\") (\"=r\") 1 "
          "[ (mem:SI (reg:SI 69)) ] [ (asm_input:SI (\"m\")) ] (\"t.c\") 1)) "
          "] )",
      },
  };

  hooks->ApplyCompilationProfile(o2);
  for (const BadCase& tc : kCases) {
    RtlExpr pat = MustParseExpr(tc.sexpr);
    ASSERT_EQ(pat.op, RtlOp::kParallel) << tc.label;
    ASSERT_EQ(pat.children.size(), 2u) << tc.label;
    EXPECT_FALSE(SameSharedAsmOperands(pat.children[0].SetSrc(), pat.children[1].SetSrc()))
        << tc.label;
    const RtlExpr orig = pat;
    EXPECT_FALSE(ValidateMipsInsnForChange(&pat, v_cfg)) << tc.label;
    EXPECT_EQ(pat, orig) << tc.label;

    ctx->BeginFunction("asm_noperands_neg_test");
    Rtx gcc_pat = ctx->ParseRtx(tc.sexpr);
    ASSERT_NE(gcc_pat, nullptr) << tc.label;
    EXPECT_EQ(GccAsmNOperands(gcc_pat), -1) << tc.label;
  }
}

TEST(CombineModelUnitTest, StrictRtxEqualPNormalizesVoidAndChecksGenericItemsAndLabelChildren) {
  // `kVoid` vs `kNone` must compare equal on `kUnspec`, `kUnspecVolatile`,
  // `kConstDouble`, `kSymbolRef`, `kConstString`, and `kAsmInput`.
  RtlExpr unspec_none = MustParseExpr("(unspec[ (reg:SI 72) ] 1)");
  unspec_none.mode = RtlMachineMode::kNone;
  RtlExpr unspec_void = unspec_none;
  unspec_void.mode = RtlMachineMode::kVoid;
  EXPECT_TRUE(StrictRtxEqualP(unspec_none, unspec_void));

  RtlExpr uv_none = MustParseExpr("(unspec_volatile[ (reg:SI 72) ] 2)");
  uv_none.mode = RtlMachineMode::kNone;
  RtlExpr uv_void = uv_none;
  uv_void.mode = RtlMachineMode::kVoid;
  EXPECT_TRUE(StrictRtxEqualP(uv_none, uv_void));

  RtlExpr cd_none = MustParseExpr("(const_double 0 1 2)");
  cd_none.mode = RtlMachineMode::kNone;
  RtlExpr cd_void = cd_none;
  cd_void.mode = RtlMachineMode::kVoid;
  EXPECT_TRUE(StrictRtxEqualP(cd_none, cd_void));

  RtlExpr sym_none = MustParseExpr("(symbol_ref (\"g_sym\"))");
  sym_none.mode = RtlMachineMode::kNone;
  RtlExpr sym_void = sym_none;
  sym_void.mode = RtlMachineMode::kVoid;
  EXPECT_TRUE(StrictRtxEqualP(sym_none, sym_void));

  RtlExpr asm_in_none = MustParseExpr("(asm_input (\"m\"))");
  asm_in_none.mode = RtlMachineMode::kNone;
  RtlExpr asm_in_void = asm_in_none;
  asm_in_void.mode = RtlMachineMode::kVoid;
  EXPECT_TRUE(StrictRtxEqualP(asm_in_none, asm_in_void));

  // Distinct `kAsmOperands` templates (same children, different `generic_items`).
  const RtlExpr asm_a = MustParseExpr(
      "(asm_operands/v:SI (\"nop\") (\"=r\") 0 [ (reg:SI 74) ] "
      "[ (asm_input:SI (\"r\")) ] (\"t.c\") 1)");
  const RtlExpr asm_b = MustParseExpr(
      "(asm_operands/v:SI (\"move %0,%1\") (\"=r\") 0 [ (reg:SI 74) ] "
      "[ (asm_input:SI (\"r\")) ] (\"t.c\") 1)");
  EXPECT_TRUE(StrictRtxEqualP(asm_a, asm_a));
  EXPECT_FALSE(StrictRtxEqualP(asm_a, asm_b));

  // Distinct `kLabelRef` children must not compare equal.
  RtlExpr lr_a;
  lr_a.op = RtlOp::kLabelRef;
  lr_a.children.push_back(RtlExpr::MakeConstInt(10));
  RtlExpr lr_b;
  lr_b.op = RtlOp::kLabelRef;
  lr_b.children.push_back(RtlExpr::MakeConstInt(20));
  EXPECT_FALSE(StrictRtxEqualP(lr_a, lr_b));
}

TEST(CombineModelUnitTest, GeneralAndRegisterOperandRejectVoidConstantsForFloatAndTreatNoneAsVoid) {
  const CombineTargetConfig cfg = CombineTargetConfig::FromProfile(
      CompilationProfile{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}});

  RtlExpr void_const_double = MustParseExpr("(const_double 0 0 0)");
  void_const_double.mode = RtlMachineMode::kNone;
  const RtlExpr label_ref = MustParseExpr("(label_ref L0)");
  const RtlExpr void_const_label = MustParseExpr("(const (plus (label_ref L0) (const_int 16)))");
  const RtlExpr sf_const_double = MustParseExpr("(const_double:SF 0 0 0)");
  const RtlExpr reg_si = MustParseExpr("(reg:SI 72)");
  const RtlExpr mem_si = MustParseExpr("(mem:SI (reg:SI 72))");

  // `recog.c:762-765`: `VOIDmode` constants (`CONST_DOUBLE`, `LABEL_REF`, `CONST`)
  // are rejected for floating-point modes (`SF`/`DF`) and accepted for integer
  // modes (`SI`) and wildcard (`kVoid` / `kNone`).
  EXPECT_FALSE(IsGeneralOperand(void_const_double, RtlMachineMode::kSf, cfg));
  EXPECT_FALSE(IsGeneralOperand(void_const_double, RtlMachineMode::kDf, cfg));
  EXPECT_FALSE(IsGeneralOperand(label_ref, RtlMachineMode::kSf, cfg));
  EXPECT_FALSE(IsGeneralOperand(label_ref, RtlMachineMode::kDf, cfg));
  EXPECT_FALSE(IsGeneralOperand(void_const_label, RtlMachineMode::kSf, cfg));
  EXPECT_FALSE(IsGeneralOperand(void_const_label, RtlMachineMode::kDf, cfg));

  EXPECT_TRUE(IsGeneralOperand(void_const_double, RtlMachineMode::kSi, cfg));
  EXPECT_TRUE(IsGeneralOperand(label_ref, RtlMachineMode::kSi, cfg));
  EXPECT_TRUE(IsGeneralOperand(void_const_label, RtlMachineMode::kSi, cfg));
  EXPECT_TRUE(IsGeneralOperand(sf_const_double, RtlMachineMode::kSf, cfg));

  // `mode == kNone` must behave identically to `mode == kVoid`.
  EXPECT_EQ(IsGeneralOperand(void_const_double, RtlMachineMode::kNone, cfg),
            IsGeneralOperand(void_const_double, RtlMachineMode::kVoid, cfg));
  EXPECT_EQ(IsGeneralOperand(label_ref, RtlMachineMode::kNone, cfg),
            IsGeneralOperand(label_ref, RtlMachineMode::kVoid, cfg));
  EXPECT_EQ(IsGeneralOperand(sf_const_double, RtlMachineMode::kNone, cfg),
            IsGeneralOperand(sf_const_double, RtlMachineMode::kVoid, cfg));
  EXPECT_EQ(IsGeneralOperand(reg_si, RtlMachineMode::kNone, cfg),
            IsGeneralOperand(reg_si, RtlMachineMode::kVoid, cfg));
  EXPECT_EQ(IsGeneralOperand(mem_si, RtlMachineMode::kNone, cfg),
            IsGeneralOperand(mem_si, RtlMachineMode::kVoid, cfg));
  EXPECT_TRUE(IsGeneralOperand(reg_si, RtlMachineMode::kNone, cfg));
  EXPECT_TRUE(IsGeneralOperand(mem_si, RtlMachineMode::kNone, cfg));

  EXPECT_TRUE(IsRegisterOperand(reg_si, RtlMachineMode::kVoid, cfg));
  EXPECT_TRUE(IsRegisterOperand(reg_si, RtlMachineMode::kNone, cfg));
  EXPECT_FALSE(IsRegisterOperand(reg_si, RtlMachineMode::kSf, cfg));
}

TEST(CombineModelUnitTest, CombineTargetConfigFromProfileHandlesNoPicFlags) {
  const CombineTargetConfig fpic_then_no_pic = CombineTargetConfig::FromProfile(
      CompilationProfile{.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-fpic", "-fno-pic"}});
  EXPECT_FALSE(fpic_then_no_pic.flag_pic);

  const CombineTargetConfig fpic_upper_then_no_pic_upper = CombineTargetConfig::FromProfile(
      CompilationProfile{.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-fPIC", "-fno-PIC"}});
  EXPECT_FALSE(fpic_upper_then_no_pic_upper.flag_pic);

  const CombineTargetConfig fpic_upper_then_no_pic = CombineTargetConfig::FromProfile(
      CompilationProfile{.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-fPIC", "-fno-pic"}});
  EXPECT_FALSE(fpic_upper_then_no_pic.flag_pic);

  // `-mabicalls` and `-membedded-pic` still force `flag_pic = true` per `mips.c:3317, 3333`.
  const CombineTargetConfig abicalls_no_pic = CombineTargetConfig::FromProfile(CompilationProfile{
      .optimize_level = 2, .c_flags = {"-O2", "-mips1", "-mabicalls", "-fno-pic"}});
  EXPECT_TRUE(abicalls_no_pic.flag_pic);

  const CombineTargetConfig emb_no_pic = CombineTargetConfig::FromProfile(CompilationProfile{
      .optimize_level = 2, .c_flags = {"-O2", "-mips1", "-membedded-pic", "-fno-PIC"}});
  EXPECT_TRUE(emb_no_pic.flag_pic);
}

}  // namespace
}  // namespace rom_nom_nom::lifter::combine_model
