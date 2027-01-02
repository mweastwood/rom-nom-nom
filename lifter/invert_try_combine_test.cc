#include "lifter/invert_try_combine.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/container/btree_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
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
#include "lifter/pipeline_search.h"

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

class ProductionTryCombineProvider final : public SubfunctionInverseProvider {
 public:
  RtlControlFlowGraph InvertTryCombine(const RtlControlFlowGraph& x) const override {
    return lifter::InvertTryCombine(x);
  }

  RtlControlFlowGraph InvertTryCombine(const RtlControlFlowGraph& x,
                                       const CompilationProfile& profile) const override {
    return lifter::InvertTryCombine(x, profile);
  }
};

class InvertTryCombineTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    ctx = new GccContext();
    hooks = new FunctionHooks(ctx);
    provider = new ProductionTryCombineProvider();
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

  static RtlControlFlowGraph MakeSingleBlockCombineCfg(
      const std::vector<std::string>& insns, int max_regno = 80,
      const std::vector<int>& pointer_regnos = {}) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kCombine;
    cfg.sideband.max_regno = max_regno;
    cfg.sideband.pointer_regnos = pointer_regnos;
    RtlBasicBlock blk;
    blk.id = 0;
    for (const std::string& s : insns) {
      blk.AddPatternOnly(s);
    }
    cfg.rpo_blocks.push_back(std::move(blk));
    return cfg;
  }

  static size_t TotalInsnCount(const RtlControlFlowGraph& cfg) {
    size_t n = 0;
    for (const RtlBasicBlock& b : cfg.rpo_blocks) {
      n += b.instructions.size();
    }
    return n;
  }

  static void ExpectStageAndGranularRightInverse(const RtlControlFlowGraph& combine_cfg,
                                                 const CompilationProfile& profile,
                                                 std::string_view label, bool expect_expand) {
    const absl::StatusOr<RtlControlFlowGraph> pre_or = InvertTryCombineCfg(combine_cfg, profile);
    ASSERT_TRUE(pre_or.ok()) << label << ": " << pre_or.status();
    EXPECT_EQ(pre_or->pass, RtlPassKind::kFlow) << label;
    if (expect_expand && profile.optimize_level > 0) {
      EXPECT_GT(TotalInsnCount(*pre_or), TotalInsnCount(combine_cfg))
          << "Expected genuine Tier-1 expansion for [" << label << "]";
      const combine_model::CombinePassResult model_res = combine_model::RunCombinePass(
          *pre_or, profile, combine_model::DispatchMode::kGranularPass);
      EXPECT_FALSE(model_res.successes.empty())
          << "Expected combine_model re-combination for [" << label << "]";
    }

    // Verify against live GCC `ExecuteCombinePassGranular` (`SubfunctionId::kTryCombine`).
    SubfunctionBoundarySnapshot snap;
    snap.subfunction_id = SubfunctionId::kTryCombine;
    snap.optimize_level = profile.optimize_level;
    snap.c_flags = profile.c_flags;
    snap.gp_symbol_sizes = profile.gp_symbol_sizes;
    snap.post_state = combine_cfg;
    const RightInverseResult gran_res = verifier->VerifySubfunctionBoundaryRightInverse(snap);
    EXPECT_TRUE(gran_res.matches) << "kTryCombine boundary replay failed [" << label
                                  << "]: " << gran_res.diff_detail;

    // Verify against live GCC `combine_instructions` (`VerifyCombineStageRightInverse`).
    hooks->ApplyCompilationProfile(profile);
    const RightInverseResult stage_res = verifier->VerifyCombineStageRightInverse(combine_cfg);
    EXPECT_TRUE(stage_res.matches)
        << "VerifyCombineStageRightInverse failed [" << label << "]: " << stage_res.diff_detail;
  }

  void VerifyTryCombineTraceCase(const RoundTripTestCase& tc,
                                 const FunctionCompilationTrace& trace) {
    ASSERT_FALSE(trace.stage0_input.machine_words.empty()) << tc.test_name;

    int verified_snaps = 0;
    for (const SubfunctionBoundarySnapshot& snap : trace.subfunction_snapshots) {
      if (snap.subfunction_id != SubfunctionId::kTryCombine) {
        continue;
      }
      CompilationProfile prof;
      prof.optimize_level = snap.optimize_level;
      prof.c_flags = snap.c_flags;
      prof.gp_symbol_sizes = snap.gp_symbol_sizes;

      const combine_model::CombineReplayResult fwd_gran = combine_model::VerifyCombineReplay(
          snap.pre_state, snap.post_state, prof, combine_model::DispatchMode::kGranularPass);
      EXPECT_TRUE(fwd_gran.exact_match) << "combine_model forward parity failed for "
                                        << tc.test_name << ": " << fwd_gran.first_diff_detail;

      const StageStepOutput step =
          InvertTryCombineWithChoices(snap.post_state, prof, /*assignments=*/{}, /*guidance=*/{});
      EXPECT_TRUE(step.ok) << "InvertTryCombineWithChoices failed for " << tc.test_name << ": "
                           << step.conflict.reason;
      EXPECT_EQ(step.cfg.pass, RtlPassKind::kFlow) << tc.test_name;
      const size_t post_insns = TotalInsnCount(snap.post_state);
      const size_t pre_insns = TotalInsnCount(step.cfg);
      const int expanded_delta = static_cast<int>(pre_insns) - static_cast<int>(post_insns);
      size_t combine_merges = 0;
      if (prof.optimize_level > 0 && pre_insns > post_insns) {
        combine_merges = combine_model::RunCombinePass(step.cfg, prof,
                                                       combine_model::DispatchMode::kGranularPass)
                             .successes.size();
      }

      const RightInverseResult gran_res = verifier->VerifySubfunctionBoundaryRightInverse(snap);
      EXPECT_TRUE(gran_res.matches) << "kTryCombine boundary replay failed for " << tc.test_name
                                    << ": " << gran_res.diff_detail;

      hooks->ApplyCompilationProfile(prof);
      const RightInverseResult stage_res =
          verifier->VerifyCombineStageRightInverse(snap.post_state);
      int dual_mode_diverged = 0;
      if (!stage_res.matches) {
        dual_mode_diverged = 1;
        // `TraceForwardCompilation` populates `kTryCombine` / `RtlPassKind::kCombine` via
        // `ExecuteCombinePassGranular` (which omits `set_nonzero_bits_and_sign_copies` at
        // `function_hooks.cc:4448`). When `combine_instructions(pre_state)` genuinely differs
        // from `snap.post_state`, verify `VerifyCombineStageRightInverse` on the true
        // `combine_instructions` image.
        ctx->BeginFunction(tc.function_name);
        hooks->ApplyCompilationProfile(prof);
        gcc_harness::Rtx pre_head = ctx->MaterializeFromCfg(snap.pre_state);
        ASSERT_NE(pre_head, nullptr);
        if (prof.optimize_level > 0) {
          hooks->RunCombineInstructions(pre_head);
        }
        const RtlControlFlowGraph full_combine_post =
            ctx->DematerializeToCfg(ctx->GetInsns(), RtlPassKind::kCombine);
        EXPECT_FALSE(full_combine_post.CompareAgainst(snap.post_state).MatchesExactly())
            << "VerifyCombineStageRightInverse failed on identical combine_instructions image for "
            << tc.test_name << ": " << stage_res.diff_detail;
        hooks->ApplyCompilationProfile(prof);
        const RightInverseResult full_stage_res =
            verifier->VerifyCombineStageRightInverse(full_combine_post);
        EXPECT_TRUE(full_stage_res.matches)
            << "VerifyCombineStageRightInverse failed on true combine_instructions image for "
            << tc.test_name << ": " << full_stage_res.diff_detail;
      }
      RecordProperty("opt_level", prof.optimize_level);
      RecordProperty("post_insns", static_cast<int>(post_insns));
      RecordProperty("pre_insns", static_cast<int>(pre_insns));
      RecordProperty("expanded_delta", expanded_delta);
      RecordProperty("expanded", pre_insns > post_insns ? 1 : 0);
      RecordProperty("choice_points", static_cast<int>(step.choice_points.size()));
      RecordProperty("combine_merges", static_cast<int>(combine_merges));
      RecordProperty("dual_mode_diverged", dual_mode_diverged);
      ++verified_snaps;
    }
    EXPECT_GT(verified_snaps, 0) << "No kTryCombine snapshot captured for " << tc.test_name;
  }

  static GccContext* ctx;
  static FunctionHooks* hooks;
  static ProductionTryCombineProvider* provider;
  static RightInverseVerifier* verifier;
};

GccContext* InvertTryCombineTest::ctx = nullptr;
FunctionHooks* InvertTryCombineTest::hooks = nullptr;
ProductionTryCombineProvider* InvertTryCombineTest::provider = nullptr;
RightInverseVerifier* InvertTryCombineTest::verifier = nullptr;

// =============================================================================
// 1. Input Validation: Empty & Malformed CFGs
// =============================================================================

TEST_F(InvertTryCombineTest, RejectsEmptyAndMalformedInputCfgs) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  // Empty CFG.
  RtlControlFlowGraph empty;
  EXPECT_FALSE(InvertTryCombineCfg(empty, o2).ok());
  EXPECT_TRUE(InvertTryCombine(empty, o2).rpo_blocks.empty());

  // Single block with 0 instructions.
  RtlControlFlowGraph zero_insns;
  zero_insns.rpo_blocks.push_back(RtlBasicBlock{.id = 0});
  EXPECT_FALSE(InvertTryCombineCfg(zero_insns, o2).ok());

  // Out-of-range successor.
  RtlControlFlowGraph bad_succ = MakeSingleBlockCombineCfg({"(use (reg:SI 2 v0))"});
  bad_succ.rpo_blocks[0].successors = {5};
  EXPECT_FALSE(InvertTryCombineCfg(bad_succ, o2).ok());

  // Out-of-range addr_vec_targets.
  RtlControlFlowGraph bad_addr_vec = MakeSingleBlockCombineCfg({"(use (reg:SI 2 v0))"});
  bad_addr_vec.rpo_blocks[0].addr_vec_targets = {3};
  EXPECT_FALSE(InvertTryCombineCfg(bad_addr_vec, o2).ok());

  // Malformed RTL sexpr.
  RtlControlFlowGraph bad_sexpr = MakeSingleBlockCombineCfg({"(set (reg:SI 2 v0)"});
  EXPECT_FALSE(InvertTryCombineCfg(bad_sexpr, o2).ok());

  // Unknown bogus RTL opcode.
  RtlControlFlowGraph bogus_op = MakeSingleBlockCombineCfg({"(bogus_rtl_op (reg:SI 2 v0))"});
  EXPECT_FALSE(InvertTryCombineCfg(bogus_op, o2).ok());
}

// =============================================================================
// 2. Authentic MIPS Pattern Families (Tier-1 & Tier-2) + Negative Guards
// =============================================================================

TEST_F(InvertTryCombineTest, Tier1PatternFamiliesExpandAndReplayBitExact) {
  const CompilationProfile mips1_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const CompilationProfile mips3_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips3"}};

  // Family 1A: `extendqisi2_insn`, `extendhisi2_insn`, and `extendqihi2_internal` (`QI -> HI`).
  {
    const RtlControlFlowGraph cfg_si = MakeSingleBlockCombineCfg({
        "(set (reg:SI 2 v0) (sign_extend:SI (mem:QI (reg:SI 4 a0)))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(use (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
    });
    ExpectStageAndGranularRightInverse(cfg_si, mips1_o2, "family1a_extendqisi2",
                                       /*expect_expand=*/true);

    const RtlControlFlowGraph cfg_hisi = MakeSingleBlockCombineCfg({
        "(set (reg:SI 2 v0) (sign_extend:SI (mem:HI (reg:SI 4 a0)))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(use (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
    });
    ExpectStageAndGranularRightInverse(cfg_hisi, mips1_o2, "family1a_extendhisi2",
                                       /*expect_expand=*/true);

    // `extendqihi2_internal` (`HI <- QI`, `mips.md:2392`): splits into 2 `recog`-valid MIPS
    // insns (`extendqisi2_insn` + narrowing `movhi`), NEVER unrecognizable
    // `ashift:HI`/`ashiftrt:HI`
    // (`mips.md:3750-3960` only defines `SI`/`DI` shifts), and replays bit-exact on both pseudo
    // and hard-register destinations.
    const combine_model::CombineTargetConfig mips1_cfg =
        combine_model::CombineTargetConfig::FromProfile(mips1_o2);
    auto expect_all_recog_valid = [&](const RtlControlFlowGraph& pre_cfg, std::string_view tag) {
      for (const RtlInsn& insn : pre_cfg.rpo_blocks[0].rtl_insns) {
        const auto pn = insn.ParseExprAndNotes();
        ASSERT_TRUE(pn.ok()) << tag << ": " << pn.status();
        if (pn->pattern.op != RtlOp::kUse) {
          EXPECT_GE(combine_model::RecogMipsInsnForCombine(pn->pattern, mips1_cfg).insn_code, 0)
              << tag << " emitted unrecognizable pre-combine insn: " << insn.canonical_pattern;
          EXPECT_NE(pn->pattern.SetSrc().op, RtlOp::kAshift) << tag;
          EXPECT_NE(pn->pattern.SetSrc().op, RtlOp::kAshiftrt) << tag;
        }
      }
    };

    RtlControlFlowGraph cfg_qihi_pseudo = MakeSingleBlockCombineCfg({
        "(set (reg:HI 72) (sign_extend:HI (mem:QI (reg:SI 4 a0)))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(set (reg:SI 2 v0) (xor:SI (subreg:SI (reg:HI 72) 0) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:HI 72) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
        "(use (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
    });
    cfg_qihi_pseudo.sideband.basic_block_live_at_start[0] = {4, 5};
    const absl::StatusOr<RtlControlFlowGraph> pre_qihi_pseudo =
        InvertTryCombineCfg(cfg_qihi_pseudo, mips1_o2);
    ASSERT_TRUE(pre_qihi_pseudo.ok()) << pre_qihi_pseudo.status();
    EXPECT_EQ(pre_qihi_pseudo->rpo_blocks[0].rtl_insns.size(), 4u);
    expect_all_recog_valid(*pre_qihi_pseudo, "family1a_extendqihi2_pseudo");
    ExpectStageAndGranularRightInverse(cfg_qihi_pseudo, mips1_o2, "family1a_extendqihi2_pseudo",
                                       /*expect_expand=*/true);

    const RtlControlFlowGraph cfg_qihi_hard = MakeSingleBlockCombineCfg({
        "(set (reg:HI 2 v0) (sign_extend:HI (mem:QI (reg:SI 4 a0)))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(use (reg:HI 2 v0)) (expr_list:REG_DEAD (reg:HI 2 v0) (nil))",
    });
    const absl::StatusOr<RtlControlFlowGraph> pre_qihi_hard =
        InvertTryCombineCfg(cfg_qihi_hard, mips1_o2);
    ASSERT_TRUE(pre_qihi_hard.ok()) << pre_qihi_hard.status();
    EXPECT_EQ(pre_qihi_hard->rpo_blocks[0].rtl_insns.size(), 3u);
    expect_all_recog_valid(*pre_qihi_hard, "family1a_extendqihi2_hard");
    ExpectStageAndGranularRightInverse(cfg_qihi_hard, mips1_o2, "family1a_extendqihi2_hard",
                                       /*expect_expand=*/true);
  }

  // Family 1B: `zero_extendqisi2` (2-insn) and `-mips3` `zero_extendsidi2_internal` (3-insn).
  {
    const RtlControlFlowGraph cfg_qi = MakeSingleBlockCombineCfg({
        "(set (reg:SI 2 v0) (zero_extend:SI (mem:QI (reg:SI 4 a0)))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(use (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
    });
    ExpectStageAndGranularRightInverse(cfg_qi, mips1_o2, "family1b_zero_extendqisi2",
                                       /*expect_expand=*/true);

    const RtlControlFlowGraph cfg_di = MakeSingleBlockCombineCfg({
        "(set (reg:DI 2 v0) (zero_extend:DI (mem:SI (reg:SI 4 a0)))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(use (reg:DI 2 v0)) (expr_list:REG_DEAD (reg:DI 2 v0) (nil))",
    });
    ExpectStageAndGranularRightInverse(cfg_di, mips3_o2, "family1b_zero_extendsidi2",
                                       /*expect_expand=*/true);
  }

  // Family 2: Compound memory address fold — prefers phantom pointers when available,
  // falls back to fresh temporaries when `pointer_regnos` is empty (without polluting
  // `pointer_regnos`), and `$sp + 4` respects the `PLUS->IOR` guard!
  {
    const RtlControlFlowGraph cfg_sym_with_phantoms = MakeSingleBlockCombineCfg(
        {
            "(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 4 a0) (symbol_ref:SI (\"g_tbl\"))))) "
            "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
            "(use (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
        },
        /*max_regno=*/80, /*pointer_regnos=*/{72, 73});
    ExpectStageAndGranularRightInverse(cfg_sym_with_phantoms, mips1_o2,
                                       "family2_mem_sym_with_phantoms", /*expect_expand=*/true);
    const RtlControlFlowGraph pre_with_phantoms = InvertTryCombine(cfg_sym_with_phantoms, mips1_o2);
    EXPECT_NE(pre_with_phantoms.FormatSummary().find("(reg:SI 72)"), std::string::npos);
    EXPECT_NE(pre_with_phantoms.FormatSummary().find("(reg:SI 73)"), std::string::npos);
    EXPECT_EQ(pre_with_phantoms.sideband.pointer_regnos, (std::vector<int>{72, 73}));

    const RtlControlFlowGraph cfg_sym_no_phantoms = MakeSingleBlockCombineCfg(
        {
            "(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 4 a0) (symbol_ref:SI (\"g_tbl\"))))) "
            "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
            "(use (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
        },
        /*max_regno=*/80, /*pointer_regnos=*/{});
    ExpectStageAndGranularRightInverse(cfg_sym_no_phantoms, mips1_o2,
                                       "family2_mem_sym_fresh_temp_fallback",
                                       /*expect_expand=*/true);
    EXPECT_TRUE(InvertTryCombine(cfg_sym_no_phantoms, mips1_o2).sideband.pointer_regnos.empty());

    const RtlControlFlowGraph cfg_sp_plus_4 = MakeSingleBlockCombineCfg(
        {
            "(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))))",
            "(use (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
        },
        /*max_regno=*/80, /*pointer_regnos=*/{72});
    ExpectStageAndGranularRightInverse(cfg_sp_plus_4, mips1_o2, "family2_sp_plus_4_plus_ior_guard",
                                       /*expect_expand=*/false);
  }

  // Family 4a (`floatsidf2(mem)`) & Family 4b (`fix_truncdfsi2 -> mem` via `i3_subst_into_i2`).
  {
    const RtlControlFlowGraph cfg_float = MakeSingleBlockCombineCfg({
        "(set (reg:DF 32 $f0) (float:DF (mem:SI (reg:SI 4 a0)))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(use (reg:DF 32 $f0)) (expr_list:REG_DEAD (reg:DF 32 $f0) (nil))",
    });
    ExpectStageAndGranularRightInverse(cfg_float, mips1_o2, "family4a_floatsidf2_mem",
                                       /*expect_expand=*/true);

    RtlControlFlowGraph cfg_fix = MakeSingleBlockCombineCfg({
        "(parallel[ (set (mem:SI (reg:SI 4 a0)) (fix:SI (reg:DF 44 $f12))) "
        "(clobber (scratch:SI)) (clobber (scratch:DF)) ] ) "
        "(expr_list:REG_UNUSED (scratch:SI) (expr_list:REG_UNUSED (scratch:DF) "
        "(expr_list:REG_DEAD (reg:DF 44 $f12) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))))",
    });
    cfg_fix.sideband.basic_block_live_at_start[0] = {4, 44, 45};
    ExpectStageAndGranularRightInverse(cfg_fix, mips1_o2, "family4b_fix_truncdfsi2_mem",
                                       /*expect_expand=*/true);
  }

  // Family 5: MIPS4 `nmsub.d` / `nmsub.s` (`a - b * c`, `mips.md:1222-1242`) and R4650 `madsi`
  // (`PARALLEL`, `mips.md:1082-1093`).
  {
    const CompilationProfile mips4_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips4"}};
    RtlControlFlowGraph cfg_nmsub_d = MakeSingleBlockCombineCfg({
        "(set (reg:DF 32 $f0) (minus:DF (reg:DF 44 $f12) "
        "(mult:DF (reg:DF 46 $f14) (reg:DF 34 $f2)))) "
        "(expr_list:REG_DEAD (reg:DF 34 $f2) (expr_list:REG_DEAD (reg:DF 46 $f14) "
        "(expr_list:REG_DEAD (reg:DF 44 $f12) (nil))))",
        "(use (reg:DF 32 $f0)) (expr_list:REG_DEAD (reg:DF 32 $f0) (nil))",
    });
    cfg_nmsub_d.sideband.basic_block_live_at_start[0] = {34, 44, 46};
    ExpectStageAndGranularRightInverse(cfg_nmsub_d, mips4_o2, "family5_mips4_nmsub_d",
                                       /*expect_expand=*/true);

    RtlControlFlowGraph cfg_nmsub_s = MakeSingleBlockCombineCfg({
        "(set (reg:SF 32 $f0) (minus:SF (reg:SF 44 $f12) "
        "(mult:SF (reg:SF 46 $f14) (reg:SF 34 $f2)))) "
        "(expr_list:REG_DEAD (reg:SF 34 $f2) (expr_list:REG_DEAD (reg:SF 46 $f14) "
        "(expr_list:REG_DEAD (reg:SF 44 $f12) (nil))))",
        "(use (reg:SF 32 $f0)) (expr_list:REG_DEAD (reg:SF 32 $f0) (nil))",
    });
    cfg_nmsub_s.sideband.basic_block_live_at_start[0] = {34, 44, 46};
    ExpectStageAndGranularRightInverse(cfg_nmsub_s, mips4_o2, "family5_mips4_nmsub_s",
                                       /*expect_expand=*/true);

    const CompilationProfile mad_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-mmad"}};
    RtlControlFlowGraph cfg_madsi = MakeSingleBlockCombineCfg({
        "(parallel[ (set (reg:SI 2 v0) (plus:SI (mult:SI (reg:SI 4 a0) (reg:SI 5 a1)) "
        "(reg:SI 2 v0))) (clobber (scratch:SI)) (clobber (scratch:SI)) ] ) "
        "(expr_list:REG_UNUSED (scratch:SI) (expr_list:REG_UNUSED (scratch:SI) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))))",
        "(use (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
    });
    cfg_madsi.sideband.basic_block_live_at_start[0] = {2, 4, 5};
    ExpectStageAndGranularRightInverse(cfg_madsi, mad_o2, "family5_r4650_madsi_parallel",
                                       /*expect_expand=*/true);
  }

  // Family 6: `sle_si_const` (`c == 10`), `sleu_si_const` (`c == 10` splits, `c == 0` guarded!).
  {
    const RtlControlFlowGraph cfg_sle = MakeSingleBlockCombineCfg({
        "(set (reg:SI 2 v0) (le:SI (reg:SI 4 a0) (const_int 10))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(use (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
    });
    ExpectStageAndGranularRightInverse(cfg_sle, mips1_o2, "family6_sle_si_const",
                                       /*expect_expand=*/true);

    const RtlControlFlowGraph cfg_sleu = MakeSingleBlockCombineCfg({
        "(set (reg:SI 2 v0) (leu:SI (reg:SI 4 a0) (const_int 10))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(use (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
    });
    ExpectStageAndGranularRightInverse(cfg_sleu, mips1_o2, "family6_sleu_si_const",
                                       /*expect_expand=*/true);

    const RtlControlFlowGraph cfg_sleu0 = MakeSingleBlockCombineCfg({
        "(set (reg:SI 2 v0) (leu:SI (reg:SI 4 a0) (const_int 0))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(use (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
    });
    ExpectStageAndGranularRightInverse(cfg_sleu0, mips1_o2, "family6_sleu_zero_guarded",
                                       /*expect_expand=*/false);
  }
}

TEST_F(InvertTryCombineTest, UniversalGuardsPreserveVolatileNonConstEqualAndNoDeMorganNorSplit) {
  const CompilationProfile mips1_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  // 1. `mem/v`: volatile load must NEVER be split.
  {
    const RtlControlFlowGraph vol_cfg = MakeSingleBlockCombineCfg({
        "(set (reg:SI 2 v0) (zero_extend:SI (mem/v:QI (reg:SI 4 a0)))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(use (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
    });
    const RtlControlFlowGraph pre = InvertTryCombine(vol_cfg, mips1_o2);
    EXPECT_EQ(TotalInsnCount(pre), TotalInsnCount(vol_cfg));
    ExpectStageAndGranularRightInverse(vol_cfg, mips1_o2, "guard_mem_volatile",
                                       /*expect_expand=*/false);
  }

  // 2. Non-constant `REG_EQUAL`: must NOT split (`combine.c:10661-10663` would drop it).
  {
    RtlControlFlowGraph eq_cfg = MakeSingleBlockCombineCfg({
        "(set (reg:SI 2 v0) (le:SI (reg:SI 4 a0) (const_int 10))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) "
        "(expr_list:REG_EQUAL (le:SI (reg:SI 4 a0) (const_int 10)) (nil)))",
        "(use (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
    });
    eq_cfg.sideband.basic_block_live_at_start[0] = {4, 29, 30};
    eq_cfg.sideband.reg_n_sets[2] = 1;
    eq_cfg.sideband.reg_n_deaths[4] = 1;
    eq_cfg.sideband.reg_n_deaths[2] = 1;
    const RtlControlFlowGraph pre = InvertTryCombine(eq_cfg, mips1_o2);
    EXPECT_EQ(TotalInsnCount(pre), TotalInsnCount(eq_cfg));
    ExpectStageAndGranularRightInverse(eq_cfg, mips1_o2, "guard_nonconst_reg_equal",
                                       /*expect_expand=*/false);
  }

  // 3. `norsi3` `(not (ior a b))`: NEVER 2-insn split (`combine.c:3379-3404` De Morgan).
  {
    const RtlControlFlowGraph nor_cfg = MakeSingleBlockCombineCfg({
        "(set (reg:SI 2 v0) (not:SI (ior:SI (reg:SI 4 a0) (reg:SI 5 a1)))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
        "(use (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
    });
    const StageStepOutput step = InvertTryCombineWithChoices(nor_cfg, mips1_o2, {}, {});
    EXPECT_TRUE(step.ok);
    EXPECT_TRUE(step.choice_points.empty());
    EXPECT_EQ(TotalInsnCount(step.cfg), TotalInsnCount(nor_cfg));
  }
}

// =============================================================================
// 3. Step 37C `PipelineSolver` Contract, Tier-2 Choices, & `VerifyTryCombineRightInverse`
// =============================================================================

TEST_F(InvertTryCombineTest, ChoicePointsProvenanceSuppressionAndHeadLinkReplay) {
  const CompilationProfile mips1_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  // Tier-2 choice (`negsi2`): `alt == 0` stays unsplit; `alt == 1` splits & replays bit-exact!
  {
    const RtlControlFlowGraph cfg = MakeSingleBlockCombineCfg({
        "(set (reg:SI 2 v0) (neg:SI (reg:SI 4 a0))) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(use (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
    });
    const StageStepOutput step0 = InvertTryCombineWithChoices(cfg, mips1_o2, {}, {});
    ASSERT_TRUE(step0.ok);
    ASSERT_EQ(step0.choice_points.size(), 1u);
    EXPECT_EQ(step0.choice_points[0].stage, PipelineStage::kStage7Combine);
    EXPECT_EQ(step0.choice_points[0].scope.block_indices, (absl::btree_set<size_t>{0}));
    // Strict `pipeline_search.cc:229, 270` invariant: empty `pseudo_regs`.
    EXPECT_TRUE(step0.choice_points[0].scope.pseudo_regs.empty());
    EXPECT_EQ(TotalInsnCount(step0.cfg), 2u);

    // Select `alt == 1` -> expands `negsi2` to 2 insns with exact `must_precede` & provenance.
    StageAssignments alt1;
    alt1[step0.choice_points[0].choice_id] = 1;
    const StageStepOutput step1 = InvertTryCombineWithChoices(cfg, mips1_o2, alt1, {});
    ASSERT_TRUE(step1.ok);
    EXPECT_EQ(TotalInsnCount(step1.cfg), 3u);
    ASSERT_EQ(step1.output_insn_to_input_insn.size(), 1u);
    EXPECT_EQ(step1.output_insn_to_input_insn[0].size(), 3u);
    EXPECT_EQ(step1.output_insn_to_input_insn[0][0], 0u);
    EXPECT_EQ(step1.output_insn_to_input_insn[0][1], 0u);
    EXPECT_EQ(step1.output_insn_to_input_insn[0][2], 1u);
    ASSERT_EQ(step1.output_insn_must_precede[0].size(), 1u);
    EXPECT_EQ(step1.output_insn_must_precede[0][0], (std::pair<size_t, size_t>{0, 1}));

    // Verify `alt == 1` replays bit-exact through `combine_model`.
    const combine_model::CombineReplayResult rep =
        combine_model::VerifyCombineReplay(step1.cfg, cfg, mips1_o2);
    EXPECT_TRUE(rep.exact_match) << rep.first_diff_detail;

    // `guidance.suppress_choice_blocks` suppresses Tier-2 choice enumeration on block 0.
    StageGuidance suppressed;
    suppressed.suppress_choice_blocks.insert(0);
    const StageStepOutput step_sup = InvertTryCombineWithChoices(cfg, mips1_o2, {}, suppressed);
    EXPECT_TRUE(step_sup.ok);
    EXPECT_TRUE(step_sup.choice_points.empty());
  }

  // Targeted 2-insn head-link-eligible `VerifyTryCombineRightInverse`:
  // `zero_extendqisi2` expands to 2 insns where `I3`'s head `LOG_LINK` points to `I2`.
  {
    const RtlControlFlowGraph cfg = MakeSingleBlockCombineCfg({
        "(set (reg:SI 2 v0) (zero_extend:SI (mem:QI (reg:SI 4 a0)))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(use (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
    });
    hooks->ApplyCompilationProfile(mips1_o2);
    const RightInverseResult res = verifier->VerifyTryCombineRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST_F(InvertTryCombineTest, Target64AndNonIdempotencyResolversReplayBitExact) {
  const CompilationProfile mips1_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const CompilationProfile mips3_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips3"}};

  // 1. Family 3 (`TARGET_64BIT` `-mips3`): `addsi3_internal_2` (`sign_extend:DI(plus:SI)`),
  //    `truncate_shift_di`, and `zero_extend_truncate`.
  {
    RtlControlFlowGraph cfg_add_sext = MakeSingleBlockCombineCfg({
        "(set (reg:DI 2 v0) (sign_extend:DI (plus:SI (reg:SI 4 a0) (reg:SI 5 a1)))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
        "(use (reg:DI 2 v0)) (expr_list:REG_DEAD (reg:DI 2 v0) (nil))",
    });
    cfg_add_sext.sideband.basic_block_live_at_start[0] = {4, 5};
    ExpectStageAndGranularRightInverse(cfg_add_sext, mips3_o2, "family3_addsi3_internal_2",
                                       /*expect_expand=*/true);

    const RtlControlFlowGraph cfg_trunc_shift = MakeSingleBlockCombineCfg({
        "(set (reg:SI 2 v0) (truncate:SI (ashiftrt:DI (reg:DI 4 a0) (const_int 32)))) "
        "(expr_list:REG_DEAD (reg:DI 4 a0) (nil))",
        "(use (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
    });
    ExpectStageAndGranularRightInverse(cfg_trunc_shift, mips3_o2, "family3_truncate_shift_di",
                                       /*expect_expand=*/true);
  }

  // 2. Decoupled Tier-2 `alloca` 8-byte alignment fold (`((sp + C + 7) >> 3) << 3 -> sp + C`)
  //    and verbatim `pointer_regnos` preservation (no synthetic `xor 0` barriers).
  {
    for (const std::vector<int>& ptrs : std::vector<std::vector<int>>{{72}, {}}) {
      RtlControlFlowGraph cfg_alloca = MakeSingleBlockCombineCfg(
          {
              "(set (reg:SI 73) (plus:SI (reg:SI 29 sp) (const_int 40)))",
              "(set (reg:SI 2 v0) (xor:SI (reg:SI 73) (reg:SI 5 a1))) "
              "(expr_list:REG_DEAD (reg:SI 73) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
              "(use (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
          },
          /*max_regno=*/80, /*pointer_regnos=*/ptrs);
      cfg_alloca.sideband.basic_block_live_at_start[0] = {5, 29};
      // Tier-2 default (`alt == 0`) stays unsplit and preserves `pointer_regnos` verbatim.
      ExpectStageAndGranularRightInverse(cfg_alloca, mips1_o2, "alloca_sp_align8_tier2_default",
                                         /*expect_expand=*/false);
      const StageStepOutput base = InvertTryCombineWithChoices(cfg_alloca, mips1_o2, {}, {});
      ASSERT_TRUE(base.ok) << base.conflict.reason;
      const ChoicePoint* alloca_cp = nullptr;
      for (const ChoicePoint& cp : base.choice_points) {
        if (cp.debug_label.find("alloca_sp_align8_fold") != std::string::npos) {
          alloca_cp = &cp;
          break;
        }
      }
      ASSERT_NE(alloca_cp, nullptr);
      ASSERT_GE(alloca_cp->num_alternatives, 2u);
      StageAssignments pick_alloca;
      pick_alloca[alloca_cp->choice_id] = 1;
      const StageStepOutput expanded =
          InvertTryCombineWithChoices(cfg_alloca, mips1_o2, pick_alloca, {});
      ASSERT_TRUE(expanded.ok) << expanded.conflict.reason;
      EXPECT_EQ(TotalInsnCount(expanded.cfg), TotalInsnCount(cfg_alloca) + 2);
      EXPECT_EQ(expanded.cfg.sideband.pointer_regnos, ptrs);
      if (!ptrs.empty()) {
        EXPECT_NE(expanded.cfg.FormatSummary().find("(reg:SI 72)"), std::string::npos);
      }
      ctx->BeginFunction("alloca_alt1_replay");
      hooks->ApplyCompilationProfile(mips1_o2);
      regclass_init();
      EXPECT_TRUE(verifier->VerifyCombineStageRightInverse(cfg_alloca, expanded.cfg).matches);
    }

    // Non-8-byte-aligned `$sp + 44` stays unsplit with zero synthetic `xor 0` barriers
    // and preserves `pointer_regnos == {}` verbatim under live GCC.
    RtlControlFlowGraph cfg_sp44 = MakeSingleBlockCombineCfg(
        {
            "(set (reg:SI 73) (plus:SI (reg:SI 29 sp) (const_int 44)))",
            "(set (reg:SI 2 v0) (xor:SI (reg:SI 73) (reg:SI 5 a1))) "
            "(expr_list:REG_DEAD (reg:SI 73) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
            "(use (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
        },
        /*max_regno=*/80, /*pointer_regnos=*/{});
    cfg_sp44.sideband.basic_block_live_at_start[0] = {5, 29};
    ExpectStageAndGranularRightInverse(cfg_sp44, mips1_o2, "sp_plus_44_preserves_empty_ptrs",
                                       /*expect_expand=*/false);
  }

  // 3. Hazard #1 distributive bitfield-mask 2->3 un-splitting: non-idempotent `.06.combine`
  //    where `(and r78 0xffffff)` would otherwise be eliminated into `(zero_extend(subreg:HI
  //    r78))`.
  {
    RtlControlFlowGraph cfg_distrib = MakeSingleBlockCombineCfg(
        {
            "(set (reg:SI 80) (ashift:SI (reg:SI 4 a0) (const_int 24))) "
            "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
            "(set (reg:SI 81) (const_int 16777215)) (expr_list:REG_EQUAL (const_int 16777215) "
            "(nil))",
            "(set (reg/v:SI 78) (and:SI (reg/v:SI 78) (reg:SI 81))) "
            "(expr_list:REG_DEAD (reg:SI 81) (nil))",
            "(set (reg:SI 82) (ashift:SI (reg:SI 5 a1) (const_int 16))) "
            "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
            "(set (reg:SI 84) (zero_extend:SI (subreg:HI (reg/v:SI 78) 0))) "
            "(expr_list:REG_DEAD (reg/v:SI 78) (nil))",
            "(set (reg/v:SI 78) (ior:SI (reg:SI 84) (reg:SI 80))) "
            "(expr_list:REG_DEAD (reg:SI 80) (expr_list:REG_DEAD (reg:SI 84) (nil)))",
            "(set (reg/i:SI 2 v0) (ior:SI (reg/v:SI 78) (reg:SI 82))) "
            "(expr_list:REG_DEAD (reg/v:SI 78) (expr_list:REG_DEAD (reg:SI 82) (nil)))",
            "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))",
        },
        /*max_regno=*/90, /*pointer_regnos=*/{});
    cfg_distrib.sideband.basic_block_live_at_start[0] = {4, 5, 78};
    cfg_distrib.sideband.reg_n_sets[78] = 2;
    const absl::StatusOr<RtlControlFlowGraph> pre_distrib =
        InvertTryCombineCfg(cfg_distrib, mips1_o2);
    ASSERT_TRUE(pre_distrib.ok()) << pre_distrib.status();
    // Verifies `extra_set_regs` incremented `reg_n_sets[78]` for the hoisted `I1` SET.
    ASSERT_TRUE(pre_distrib->sideband.reg_n_sets.contains(78));
    EXPECT_EQ(pre_distrib->sideband.reg_n_sets.at(78), 3);
    ExpectStageAndGranularRightInverse(cfg_distrib, mips1_o2, "hazard1_distributive_bitfield_2to3",
                                       /*expect_expand=*/true);
  }

  // 3b. Negative contrast: `reg/v` dest (`REG_USERVAR_P`), `(minus sp x)`, `(plus ptr reg)`,
  //     and reversed `(plus reg ptr)` are already idempotent under `combine` (which preserves
  //     `regno_pointer_flag` verbatim without running `reg_scan`) and must NOT trigger any
  //     spurious instruction expansion or synthetic barrier choice.
  {
    const std::vector<std::pair<std::string, RtlControlFlowGraph>> neg_cases = {
        {"uservar_reg_v_dest",
         MakeSingleBlockCombineCfg(
             {
                 "(set (reg/v:SI 73) (plus:SI (reg:SI 29 sp) (const_int 44)))",
                 "(set (reg:SI 2 v0) (xor:SI (reg/v:SI 73) (reg:SI 5 a1))) "
                 "(expr_list:REG_DEAD (reg/v:SI 73) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
                 "(use (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
             },
             /*max_regno=*/80, /*pointer_regnos=*/{})},
        {"minus_sp_reg",
         MakeSingleBlockCombineCfg(
             {
                 "(set (reg:SI 73) (minus:SI (reg:SI 29 sp) (reg:SI 4 a0))) "
                 "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                 "(set (reg:SI 2 v0) (xor:SI (reg:SI 73) (reg:SI 5 a1))) "
                 "(expr_list:REG_DEAD (reg:SI 73) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
                 "(use (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
             },
             /*max_regno=*/80, /*pointer_regnos=*/{})},
        {"plus_ptr_nonconst_reg",
         MakeSingleBlockCombineCfg(
             {
                 "(set (reg:SI 73) (plus:SI (reg:SI 72) (reg:SI 4 a0))) "
                 "(expr_list:REG_DEAD (reg:SI 72) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))",
                 "(set (reg:SI 2 v0) (xor:SI (reg:SI 73) (reg:SI 5 a1))) "
                 "(expr_list:REG_DEAD (reg:SI 73) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
                 "(use (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
             },
             /*max_regno=*/80, /*pointer_regnos=*/{72})},
        {"plus_reversed_reg_ptr",
         MakeSingleBlockCombineCfg(
             {
                 "(set (reg:SI 73) (plus:SI (reg:SI 4 a0) (reg:SI 72))) "
                 "(expr_list:REG_DEAD (reg:SI 72) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))",
                 "(set (reg:SI 2 v0) (xor:SI (reg:SI 73) (reg:SI 5 a1))) "
                 "(expr_list:REG_DEAD (reg:SI 73) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
                 "(use (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
             },
             /*max_regno=*/80, /*pointer_regnos=*/{72})},
    };
    for (const auto& [label, base_cfg] : neg_cases) {
      RtlControlFlowGraph cfg = base_cfg;
      cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 72};
      const StageStepOutput step = InvertTryCombineWithChoices(cfg, mips1_o2, {}, {});
      ASSERT_TRUE(step.ok) << label << ": " << step.conflict.reason;
      EXPECT_EQ(TotalInsnCount(step.cfg), TotalInsnCount(cfg))
          << "Unexpected pointer-barrier expansion for " << label;
      for (const ChoicePoint& cp : step.choice_points) {
        EXPECT_EQ(cp.debug_label.find("ptr_nonprop"), std::string::npos)
            << "Unexpected pointer-barrier choice on " << label << ": " << cp.debug_label;
      }
      ExpectStageAndGranularRightInverse(cfg, mips1_o2, "neg_ptr_nonprop_" + label,
                                         /*expect_expand=*/false);
    }
  }

  // 4. Unreachable-block predecessor constant-branch reachability guard
  //    (`combine.c:2357-2360` + `flow.c:638-688`): block 0 ends with an unconditional
  //    folded jump `(set (pc) (label_ref L0))` + `has_trailing_barrier`, leaving block 1
  //    unreachable; expanding block 0's jump to a constant-folding branch preserves block 1.
  {
    RtlControlFlowGraph cfg_unreach;
    cfg_unreach.pass = RtlPassKind::kCombine;
    cfg_unreach.sideband.max_regno = 80;
    cfg_unreach.sideband.basic_block_live_at_start[0] = {4};
    cfg_unreach.sideband.basic_block_live_at_start[1] = {4};
    cfg_unreach.rpo_blocks.resize(2);
    cfg_unreach.rpo_blocks[0].id = 0;
    cfg_unreach.rpo_blocks[0].successors = {0};
    cfg_unreach.rpo_blocks[0].predecessors = {0};
    cfg_unreach.rpo_blocks[0].has_trailing_barrier = true;
    cfg_unreach.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    cfg_unreach.rpo_blocks[0].AddPatternOnly("(set (pc) (label_ref L0))");

    cfg_unreach.rpo_blocks[1].id = 1;
    cfg_unreach.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 72) (ashift:SI (reg:SI 4 a0) (const_int 1)))");
    cfg_unreach.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 73) (plus:SI (reg:SI 72) (const_int 3))) "
        "(expr_list:REG_DEAD (reg:SI 72) (nil))");
    cfg_unreach.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 2 v0) (ior:SI (reg:SI 73) (reg:SI 4 a0))) "
        "(expr_list:REG_DEAD (reg:SI 73) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))");
    cfg_unreach.rpo_blocks[1].AddPatternOnly(
        "(use (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    ExpectStageAndGranularRightInverse(cfg_unreach, mips1_o2,
                                       "unreachable_successor_reachability_guard",
                                       /*expect_expand=*/true);

    // 4b. Phase 3 rollback inside a jump-guard block (pins ONLY the jump guard insn,
    //     NOT the whole block): insn 0 (`mem_plus_sym` with `const(plus sym 70000)` under
    //     `-mabicalls`) fails `pic_address_needs_scratch` recog when split and must roll
    //     back while preserving insn 1's jump guard.
    const CompilationProfile abicalls_o2{.optimize_level = 2,
                                         .c_flags = {"-O2", "-mips1", "-mabicalls"}};
    RtlControlFlowGraph cfg_unreach_rb = cfg_unreach;
    cfg_unreach_rb.sideband.pointer_regnos = {76, 77};
    cfg_unreach_rb.rpo_blocks[0].instructions.clear();
    cfg_unreach_rb.rpo_blocks[0].rtl_insns.clear();
    cfg_unreach_rb.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 4 a0) (mem:SI (plus:SI (reg:SI 4 a0) "
        "(const:SI (plus:SI (symbol_ref:SI (\"g_sym\")) (const_int 70000))))))");
    cfg_unreach_rb.rpo_blocks[0].AddPatternOnly("(set (pc) (label_ref L0))");
    const absl::StatusOr<RtlControlFlowGraph> pre_unreach_rb =
        InvertTryCombineCfg(cfg_unreach_rb, abicalls_o2);
    ASSERT_TRUE(pre_unreach_rb.ok()) << pre_unreach_rb.status();
    // Insn 0 rolled back (1 insn) + pinned insn 1 jump guard (2 insns) = 3 insns in block 0.
    EXPECT_EQ(pre_unreach_rb->rpo_blocks[0].instructions.size(), 3u);
    ExpectStageAndGranularRightInverse(cfg_unreach_rb, abicalls_o2,
                                       "rollback_earlier_split_in_jump_guard_block",
                                       /*expect_expand=*/true);

    // 4c. Block 0 (`mem_plus_sym` rejected under `-mabicalls`) must NOT claim phantoms
    //     (`72, 73`), leaving them available for block 1's `mem_plus_sym` expansion.
    RtlControlFlowGraph cfg_phantom_rel;
    cfg_phantom_rel.pass = RtlPassKind::kCombine;
    cfg_phantom_rel.sideband.max_regno = 80;
    cfg_phantom_rel.sideband.pointer_regnos = {72, 73};
    cfg_phantom_rel.sideband.basic_block_live_at_start[0] = {4, 5};
    cfg_phantom_rel.sideband.basic_block_live_at_start[1] = {5};
    cfg_phantom_rel.sideband.basic_block_live_at_start[2] = {2};
    cfg_phantom_rel.rpo_blocks.resize(3);
    cfg_phantom_rel.rpo_blocks[0].id = 0;
    cfg_phantom_rel.rpo_blocks[0].successors = {2, 1};
    cfg_phantom_rel.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 4 a0) "
        "(const:SI (plus:SI (symbol_ref:SI (\"g_sym\")) (const_int 70000))))))");
    cfg_phantom_rel.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq (reg:SI 4 a0) (const_int 0)) (label_ref L0) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    cfg_phantom_rel.rpo_blocks[1].id = 1;
    cfg_phantom_rel.rpo_blocks[1].predecessors = {0};
    cfg_phantom_rel.rpo_blocks[1].successors = {2};
    cfg_phantom_rel.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 5 a1) (symbol_ref:SI (\"g_sym\"))))) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    cfg_phantom_rel.rpo_blocks[2].id = 2;
    cfg_phantom_rel.rpo_blocks[2].predecessors = {0, 1};
    cfg_phantom_rel.rpo_blocks[2].AddPatternOnly(
        "(use (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    const absl::StatusOr<RtlControlFlowGraph> pre_phantom_rel =
        InvertTryCombineCfg(cfg_phantom_rel, abicalls_o2);
    ASSERT_TRUE(pre_phantom_rel.ok()) << pre_phantom_rel.status();
    // Block 0 rolled back (2 insns), releasing phantoms `72, 73` for block 1 (1 -> 3 insns).
    EXPECT_EQ(pre_phantom_rel->rpo_blocks[0].instructions.size(), 2u);
    EXPECT_EQ(pre_phantom_rel->rpo_blocks[1].instructions.size(), 3u);
    EXPECT_NE(pre_phantom_rel->rpo_blocks[1].instructions[0].find("(reg:SI 72)"),
              std::string::npos);
    EXPECT_NE(pre_phantom_rel->rpo_blocks[1].instructions[1].find("(reg:SI 73)"),
              std::string::npos);
    ExpectStageAndGranularRightInverse(cfg_phantom_rel, abicalls_o2,
                                       "rollback_releases_claimed_phantom_for_later_block",
                                       /*expect_expand=*/true);
  }

  // 5. Unresolvable non-idempotent block emits a minimal 1-block `ConflictWitness`
  //    at `PipelineStage::kStage7Combine` and respects `guidance.skip_order_guidance_blocks`.
  {
    RtlControlFlowGraph unresolvable = MakeSingleBlockCombineCfg(
        {
            "(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1))) "
            "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
            "(set (reg:SI 2 v0) (plus:SI (reg:SI 72) (const_int 2))) "
            "(expr_list:REG_DEAD (reg:SI 72) (nil))",
            "(use (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
        },
        /*max_regno=*/80, /*pointer_regnos=*/{});
    unresolvable.sideband.basic_block_live_at_start[0] = {4};
    const StageStepOutput step = InvertTryCombineWithChoices(unresolvable, mips1_o2, {}, {});
    EXPECT_FALSE(step.ok);
    EXPECT_EQ(step.cfg.pass, RtlPassKind::kFlow);
    EXPECT_EQ(step.conflict.failing_stage, PipelineStage::kStage7Combine);
    EXPECT_EQ(step.conflict.blamed_blocks, (absl::btree_set<size_t>{0}));
    EXPECT_FALSE(step.conflict.reason.empty());

    StageGuidance skip_order;
    skip_order.skip_order_guidance_blocks.insert(0);
    const StageStepOutput step_skip =
        InvertTryCombineWithChoices(unresolvable, mips1_o2, {}, skip_order);
    EXPECT_FALSE(step_skip.ok);
    EXPECT_EQ(step_skip.cfg.pass, RtlPassKind::kFlow);
    EXPECT_TRUE(step_skip.conflict.preferred_block_insn_orders.empty());
  }
}

// =============================================================================
// 4. Multi-Profile Live-Compiled C89 Right-Inverse & Non-Triviality Matrix
// =============================================================================

TEST_F(InvertTryCombineTest, LiveCompiledC89MultiProfileRightInverseAndNonTriviality) {
  static constexpr std::string_view kSrc = R"c(
int g_vals[32];
int combine_inv_showcase(const signed char* sb, const unsigned char* ub, int n, int m,
                         double x, int* out_i) {
  int acc = (int)sb[0] + (int)ub[0] + (n <= 10) + ((unsigned)m <= 20U);
  acc += g_vals[n & 31];
  *out_i = (int)x;
  return acc;
}
)c";

  const std::vector<CompilationProfile> profiles = {
      {.optimize_level = 0, .c_flags = {"-O0", "-mips1"}},
      {.optimize_level = 1, .c_flags = {"-O1", "-mips1"}},
      {.optimize_level = 2, .c_flags = {"-O2", "-mips1"}},
      {.optimize_level = 3, .c_flags = {"-O3", "-mips1"}},
      {.optimize_level = 2, .c_flags = {"-O2", "-mips3"}},
  };

  for (const CompilationProfile& prof : profiles) {
    const std::string tag = absl::StrCat("O", prof.optimize_level, "_", prof.c_flags.back());
    const FunctionCompilationTrace trace = hooks->TraceForwardCompilation(
        kSrc, "combine_inv_showcase", prof.c_flags, "inv_showcase_" + tag);
    const SubfunctionBoundarySnapshot* snap = nullptr;
    for (const SubfunctionBoundarySnapshot& s : trace.subfunction_snapshots) {
      if (s.subfunction_id == SubfunctionId::kTryCombine) {
        snap = &s;
        break;
      }
    }
    ASSERT_NE(snap, nullptr) << "Missing kTryCombine snapshot for " << tag;
    ExpectStageAndGranularRightInverse(snap->post_state, prof, "c89_" + tag,
                                       /*expect_expand=*/prof.optimize_level > 0);
  }
}

// =============================================================================
// 5. Full Shared Corpus Round-Trip Suite (4,823 Cases, 32 Shards)
// =============================================================================

class InvertTryCombineRoundTripTest : public InvertTryCombineTest,
                                      public ::testing::WithParamInterface<RoundTripTestCase> {};

TEST_P(InvertTryCombineRoundTripTest, FullSharedCorpusTryCombineBoundaryAndStageRightInverse) {
  const RoundTripTestCase& tc = GetParam();
  const absl::StatusOr<const FunctionCompilationTrace*> cached_trace =
      gcc_harness::GetCachedSharedCorpusTrace(tc.test_name);
  ASSERT_TRUE(cached_trace.ok()) << tc.test_name << ": " << cached_trace.status();
  VerifyTryCombineTraceCase(tc, **cached_trace);
}

INSTANTIATE_TEST_SUITE_P(AllRoundTripCases, InvertTryCombineRoundTripTest,
                         ::testing::ValuesIn(GetSharedRoundTripTestCases()),
                         [](const ::testing::TestParamInfo<RoundTripTestCase>& info) {
                           return info.param.test_name;
                         });

// =============================================================================
// 6. Checkpoint F3 Blind Held-Out Combine Corpus (24 Functions x 7 = 168 Cases)
// =============================================================================

void AppendBlindCombineF3Part1(std::vector<RoundTripTestCase>* out) {
  out->push_back(RoundTripTestCase{
      .test_name = "BlindCombineF3_NarrowLoadsWideningStores",
      .function_name = "BlindCombineF3_NarrowLoadsWideningStores",
      .original_c = R"(
signed char BlindCombineF3_NarrowS8Tab[64] = {
    1, -2, 3, -4, 5, -6, 7, -8, 9, -10, 11, -12, 13, -14, 15, -16
};
unsigned short BlindCombineF3_NarrowU16Tab[32] = {
    100, 200, 300, 400, 500, 600, 700, 800
};

int BlindCombineF3_NarrowLoadsWideningStores(const signed char* sc_in,
                                             const unsigned char* uc_in,
                                             const short* s16_in,
                                             const unsigned short* u16_in,
                                             const char* ch_in,
                                             const int* i32_in,
                                             short* s16_out,
                                             unsigned char* u8_out,
                                             long long* i64_out,
                                             int n) {
    int i;
    int sum = 0;
    long long acc64 = 0LL;
    if (n < 0) {
        n = 0;
    } else if (n > 16) {
        n = 16;
    }
    if (n > 0) {
        short* q = s16_out;
        const int* p = i32_in;
        *q = (short)*p;
    }
    for (i = 0; i < n; i++) {
        int a = sc_in[i];
        int b = uc_in[i];
        int c = s16_in[i];
        int d = u16_in[i];
        int e = ch_in[i];
        int g1 = BlindCombineF3_NarrowS8Tab[(i * 3 + 1) & 63];
        int g2 = BlindCombineF3_NarrowU16Tab[(i + 5) & 31];
        int m1 = (b & 0xff) + (a & 0xff);
        int tmp_u16 = (int)u16_in[i];
        int tmp_u8 = (int)uc_in[i];
        int m2 = (c & 0xffff) + ((tmp_u16 << 16) >> 16);
        int m3 = ((tmp_u8 << 24) >> 24) + ((d & 0xffff) >> 3);
        acc64 += (long long)sc_in[i] + (long long)u16_in[i] +
                 ((long long)s16_in[i] << 8) + (long long)uc_in[i];
        s16_out[i] = (short)i32_in[i];
        u8_out[i] = (unsigned char)((m1 + m2 + e) & 0xff);
        sum += a + b + c + d + e + g1 + g2 + m1 + m2 + m3;
    }
    *i64_out = acc64;
    return sum + (int)(acc64 >> 16);
}
)",
  });
  out->push_back(RoundTripTestCase{
      .test_name = "BlindCombineF3_ShiftMaskRotateNor",
      .function_name = "BlindCombineF3_ShiftMaskRotateNor",
      .original_c = R"(
int BlindCombineF3_ShiftMaskRotateNor(unsigned int x, unsigned int y,
                                      int z, int shift,
                                      unsigned int* out_arr) {
    int k = (shift & 30) + 1;
    unsigned int f1 = (x >> 4) & 0xfu;
    unsigned int f2 = (x >> 8) & 0xffu;
    unsigned int f3 = (x >> 12) & 0x3ffu;
    unsigned int f4 = (x >> 5) & 0x1ffffu;
    unsigned int f5 = (y >> 31) & 1u;
    int z_sh24 = z << 24;
    int s1 = z_sh24 >> 24;
    int z_sh16 = z << 16;
    int s2 = z_sh16 >> 16;
    int s3 = (z << 19) >> 25;
    unsigned int u1 = (x << 10) >> 22;
    int b0 = (x & (1u << 0)) != 0u;
    int b7 = (x & (1u << 7)) != 0u;
    int b16 = (x & (1u << 16)) != 0u;
    int b31 = (x & (1u << 31)) != 0u;
    unsigned int n1 = ~(x | y);
    unsigned int nx = ~x;
    unsigned int ny = ~y;
    unsigned int n2 = nx & ny;
    unsigned int n3 = ~(n1 | f2);
    unsigned int sh1_a = x << 3;
    unsigned int sh1 = sh1_a << 4;
    unsigned int sh2_a = y >> 5;
    unsigned int sh2 = sh2_a >> 6;
    unsigned int sh3_a = x << 8;
    unsigned int sh3 = sh3_a >> 4;
    unsigned int sh4 = ((x & 0xffu) << 8) | (y & 0xffu);
    unsigned int r1_l = x << 13;
    unsigned int r1_r = x >> 19;
    unsigned int r1 = r1_l | r1_r;
    unsigned int r2 = (y << 24) | (y >> 8);
    unsigned int r3 = (x << k) | (x >> (32 - k));
    unsigned int r4 = (r1 << 7) | (r1 >> 25);
    unsigned int live_t = x >> 6;
    unsigned int live_m = live_t & 0x3fu;
    out_arr[0] = live_t;
    out_arr[1] = live_m ^ n1;
    out_arr[2] = r3 ^ r4;
    out_arr[3] = sh1 + sh2 + sh3 + sh4;
    return (int)(f1 + f2 + f3 + f4 + f5 + u1 + n2 + n3 + r2) +
           s1 + s2 + s3 + b0 + b7 + b16 + b31;
}
)",
  });
  out->push_back(RoundTripTestCase{
      .test_name = "BlindCombineF3_BitfieldStructOps",
      .function_name = "BlindCombineF3_BitfieldStructOps",
      .original_c = R"(
struct BlindCombineF3_BfSub {
    short arr[8];
    unsigned char scale;
    signed char offset;
};

struct BlindCombineF3_BfNode {
    unsigned int active : 1;
    signed int delta : 7;
    unsigned int tag : 10;
    signed int bias : 6;
    unsigned int level : 8;
    struct BlindCombineF3_BfSub sub;
};

int BlindCombineF3_BitfieldStructOps(struct BlindCombineF3_BfNode* nodes,
                                     int count, int mask_arg) {
    int single_def_mask = (mask_arg >> 2) & 0x7f;
    int acc = 0;
    int i;
    if (count < 0) {
        count = 0;
    } else if (count > 16) {
        count = 16;
    }
    for (i = 0; i < count; i++) {
        struct BlindCombineF3_BfNode* p = &nodes[i];
        int d = p->delta;
        unsigned int t = p->tag;
        int b = p->bias;
        int idx = (int)(t & 7u);
        int v = (int)p->sub.arr[idx] + (int)p->sub.offset;
        int adj;
        if (p->active != 0u && d < 0) {
            adj = (v + d) ^ single_def_mask;
            p->level = (unsigned int)((p->level + 3u) & 0xffu);
        } else {
            adj = (v - b) + (int)p->sub.scale;
            p->active = 1u;
        }
        p->delta = (adj + b) & 0x3f;
        p->tag = (t + 5u) & 0x3ffu;
        p->bias = d - 1;
        p->sub.arr[idx] = (short)adj;
        acc += adj + d + b + (int)p->level + (single_def_mask & 0x7f);
    }
    return acc + single_def_mask;
}
)",
  });
  out->push_back(RoundTripTestCase{
      .test_name = "BlindCombineF3_CompareBranchSccFolds",
      .function_name = "BlindCombineF3_CompareBranchSccFolds",
      .original_c = R"(
int BlindCombineF3_CompareBranchSccFolds(int x, int y,
                                         unsigned int u, unsigned int v,
                                         int* out_flags) {
    int c_le10 = (x <= 10);
    int c_le0 = (x <= 0);
    int c_le_max16 = (x <= 32767);
    int c_le_min16 = (x <= -32768);
    int u_le10 = (u <= 10u);
    int u_le0 = (u <= 0u);
    int u_gt0 = (u > 0u);
    int u_le_7fff = (u <= 0x7fffu);
    int u_le_8000 = (u <= 0x8000u);
    int eq0 = (x == 0);
    int ne0 = (y != 0);
    int xab = x ^ y;
    int dab = x - y;
    int xor_eq0 = (xab == 0);
    int sub_eq0 = (dab == 0);
    int sub_ne0 = (dab != 0);
    int sign_bit = ((u & 0x80000000u) != 0u);
    int lt0 = (x < 0);
    int opp_sign = (xab < 0);
    int sgn = (x > y) - (x < y);
    int xored = (c_le10 ^ u_le10) ^ (eq0 ^ 1);
    int mask01 = -(u_le0 ? 1 : 0);
    int sel = ((x <= 10) ? 1 : 0) - ((y == 0) ? 1 : 0);
    int res = sgn + xored + mask01 + sel + c_le0 + c_le_max16 +
              c_le_min16 + u_gt0 + u_le_7fff + u_le_8000 + ne0 +
              xor_eq0 + sub_eq0 + sub_ne0 + sign_bit + lt0 + opp_sign;
    if (xab == 0) {
        res += 101;
    }
    if (dab != 0 && (u & 0x80000000u) != 0u) {
        res ^= 0x55aa;
    }
    if (x <= 10 && u <= 10u) {
        res += 17;
    }
    if (x <= 0 || u <= 0u) {
        res -= 9;
    }
    if ((x < 0) ^ (y <= 10)) {
        res += 33;
    }
    if (u == v) {
        res ^= 7;
    }
    out_flags[0] = xored;
    out_flags[1] = sgn;
    return res;
}
)",
  });
  out->push_back(RoundTripTestCase{
      .test_name = "BlindCombineF3_Int64BitwiseShiftLoop",
      .function_name = "BlindCombineF3_Int64BitwiseShiftLoop",
      .original_c = R"(
int BlindCombineF3_Int64BitwiseShiftLoop(const signed char* s8_arr,
                                         const unsigned short* u16_arr,
                                         const int* i32_arr,
                                         long long init_s,
                                         unsigned long long init_u,
                                         int count, int shift,
                                         long long* out_s,
                                         unsigned long long* out_u) {
    long long sa = init_s;
    unsigned long long ua = init_u;
    int sh_v = shift & 63;
    int i;
    if (count < 0) {
        count = 0;
    } else if (count > 16) {
        count = 16;
    }
    for (i = 0; i < count; i++) {
        long long w1 = (long long)s8_arr[i];
        long long w2 = (long long)u16_arr[i];
        long long w3 = (long long)i32_arr[i];
        long long prod = (long long)i32_arr[i] *
                         (long long)((int)u16_arr[i] - 128);
        sa = (sa + prod + (w1 << 5)) - (w2 << 32);
        sa ^= (w3 << 37) + (sa >> 41);
        ua = (ua + ((unsigned long long)u16_arr[i] << 17)) ^
             0x123456789abcdef0ULL;
        ua = (ua >> 7) | (ua << 57);
        ua ^= (ua >> 32) & 0x00000000ffffffffULL;
        ua += (~ua) & 0x00ff00ff00ff00ffULL;
        sa += (long long)(ua >> sh_v);
        if (sa < 0LL) {
            sa = -(sa >> 1);
        }
        if (sa <= 1000LL) {
            sa += 0x0000000100000005LL;
        }
        if (ua > 0x0000000200000000ULL) {
            ua -= 0x0000000080000000ULL;
        }
        if (sa == (long long)ua) {
            sa ^= 0x55aaLL;
        }
    }
    *out_s = sa;
    *out_u = ua;
    return (int)(sa ^ (sa >> 32)) + (int)(ua & 0xffffULL);
}
)",
  });
}

void AppendBlindCombineF3Part2(std::vector<RoundTripTestCase>* out) {
  out->push_back(RoundTripTestCase{
      .test_name = "BlindCombineF3_DivModMulRegUnused",
      .function_name = "BlindCombineF3_DivModMulRegUnused",
      .original_c = R"(
int BlindCombineF3_DivModMulRegUnused(const int* a_arr, const int* b_arr,
                                      int a, int b,
                                      unsigned int ua, unsigned int ub,
                                      int n, int* out_q, int* out_r) {
    int sb = (b == 0 || b == -1) ? 3 : b;
    unsigned int sub = (ub == 0u) ? 5u : ub;
    int q_only = (a + 7) / sb;
    int r_only = (a ^ 0x1234) % sb;
    int q_both = a / sb;
    int r_both = a % sb;
    unsigned int uq_only = (ua + 11u) / sub;
    unsigned int ur_only = (ua ^ 0x5555u) % sub;
    unsigned int uq_both = ua / sub;
    unsigned int ur_both = ua % sub;
    int c_div = (a / 7) + (a % 10) + (a / 16) +
                (int)(ua / 3u) + (int)(ua % 5u);
    int hi_s = (int)(((long long)a * (long long)b) >> 32);
    unsigned int hi_u =
        (unsigned int)(((unsigned long long)ua * (unsigned long long)ub) >> 32);
    int mac = 0;
    int i;
    if (n < 0) {
        n = 0;
    } else if (n > 16) {
        n = 16;
    }
    for (i = 0; i < n; i++) {
        int av = a_arr[i];
        int bv = b_arr[i];
        mac += av * bv;
        mac ^= (av * 13) + 0x12345678;
        if ((mac & 0x7fff8000) != 0) {
            mac -= bv * 7;
        }
    }
    *out_q = q_both + (int)uq_both;
    *out_r = r_both + (int)ur_both;
    return q_only + r_only + (int)(uq_only + ur_only) +
           c_div + hi_s + (int)hi_u + mac;
}
)",
  });
  out->push_back(RoundTripTestCase{
      .test_name = "BlindCombineF3_VolatileCallStoreBarriers",
      .function_name = "BlindCombineF3_VolatileCallStoreBarriers",
      .original_c = R"(
extern int BlindCombineF3_BarrierHelper(int a, int b);

int BlindCombineF3_VolatileCallStoreBarriers(volatile unsigned int* mmio32,
                                             volatile short* mmio16,
                                             volatile signed char* mmio8,
                                             int* p, int* q, int x) {
    unsigned int v1 = *mmio32;
    unsigned int bits1 = (v1 >> 4) & 0xffu;
    unsigned int v2;
    int h1;
    int h2;
    int b1;
    int kconst = 0x12345678;
    int nonconst;
    int pre_load;
    int call1;
    int post_use;
    int p_before;
    int p_after;
    int call2;
    *mmio32 = (v1 & 0xffff00ffu) | ((bits1 ^ 0x5au) << 8);
    v2 = *mmio32;
    h1 = (int)*mmio16;
    *mmio16 = (short)(h1 + 3);
    h2 = (int)*mmio16;
    b1 = (int)*mmio8;
    *mmio8 = (signed char)((b1 << 1) ^ 0x15);
    nonconst = (x >> 3) + (int)v2;
    pre_load = *p;
    call1 = BlindCombineF3_BarrierHelper(nonconst ^ kconst, h2 + b1);
    post_use = (nonconst + kconst) ^ call1;
    p_before = (*p >> 2) & 0x3ff;
    *q = post_use + (int)v1;
    p_after = (*p >> 2) & 0x3ff;
    call2 = BlindCombineF3_BarrierHelper(p_before + p_after, kconst);
    return pre_load + post_use + p_before + p_after + call2 + h1 + b1;
}
)",
  });
  out->push_back(RoundTripTestCase{
      .test_name = "BlindCombineF3_SwitchJumpTableCombine",
      .function_name = "BlindCombineF3_SwitchJumpTableCombine",
      .original_c = R"(
signed char BlindCombineF3_SwitchLut[32] = {
    3, -5, 7, -9, 11, -13, 15, -17, 19, -21, 23, -25, 27, -29, 31, -33
};

int BlindCombineF3_SwitchJumpTableCombine(int code, unsigned int x,
                                          unsigned int y, int* out_val) {
    int single_def = (int)((x >> 4) & 0xffu);
    int multi_def = (int)y;
    int acc = 0;
    switch (code) {
        case 4:
            multi_def = (int)(~(x | y));
            acc = single_def + 0x12345678;
            break;
        case 5:
            multi_def = ((int)x << 24) >> 24;
            acc = multi_def ^ single_def;
            break;
        case 6:
            multi_def = ((int)y << 16) >> 16;
            acc = (multi_def <= 10) ? 100 : -100;
            break;
        case 7:
            multi_def = (int)((x << 11) | (x >> 21));
            acc = multi_def & 0x7fff8000;
            break;
        case 8:
            acc += 19;
        case 9:
            multi_def = (int)BlindCombineF3_SwitchLut[x & 31u];
            acc += multi_def + single_def;
            break;
        case 10:
            multi_def = ((x ^ y) == 0u) ? 1 : 0;
            acc = (multi_def ^ 1) - (y <= 10u);
            break;
        case 11:
            multi_def = (int)((x & 0x00ff0000u) >> 16);
            acc = multi_def * 5;
            break;
        case 12:
            multi_def = (int)(x + 0x87654321u);
            acc = multi_def ^ (single_def << 3);
            break;
        case 13:
            multi_def = ((x & 0x80000000u) != 0u) ? -1 : 1;
            acc = multi_def + (int)(y >> 2);
            break;
        case 14:
            multi_def = (int)((~x) & (~y));
            acc = multi_def - single_def;
            break;
        case 15:
            multi_def = (int)((y >> 3) & 0x1ffu);
            acc = (multi_def <= 0) ? 7 : multi_def;
            break;
        default:
            multi_def = single_def ^ 0x5a;
            acc = -single_def;
            break;
    }
    *out_val = (multi_def & 0xff) + (single_def & 0xff);
    return acc + multi_def + single_def;
}
)",
  });
  out->push_back(RoundTripTestCase{
      .test_name = "BlindCombineF3_LiveI2DiamondTracking",
      .function_name = "BlindCombineF3_LiveI2DiamondTracking",
      .original_c = R"(
int BlindCombineF3_LiveI2DiamondTracking(const int* arr, int x, int y,
                                         int cond, int n, int* out) {
    int t1 = x >> 4;
    int m1 = t1 & 0xff;
    int t2 = (x + y) & 15;
    int v2 = arr[t2];
    int t3 = x ^ y;
    int c3 = (t3 == 0);
    int t4 = x << 16;
    int s4 = t4 >> 16;
    int fixed_mask = (y >> 2) & 0x3f;
    int dyn_val;
    int acc;
    int i;
    if (cond < 0) {
        dyn_val = (x & 0x3f) + fixed_mask;
    } else {
        dyn_val = (y & 0x3f) ^ fixed_mask;
    }
    acc = dyn_val + v2 + c3 + s4;
    if ((cond & 1) != 0) {
        int u = acc << 3;
        int w = u + 0x12345678;
        out[2] = u;
        acc = w ^ fixed_mask;
    } else {
        int u = acc >> 2;
        int w = u & 0x7ff;
        out[2] = u;
        acc = w + dyn_val;
    }
    if (n < 0) {
        n = 0;
    } else if (n > 12) {
        n = 12;
    }
    for (i = 0; i < n; i++) {
        int step = arr[i] + dyn_val;
        int lo = step & 0xff;
        dyn_val = (dyn_val >> 1) ^ lo ^ fixed_mask;
        acc += step + (fixed_mask & 0x3f);
    }
    out[0] = t1 + t2;
    out[1] = m1 + t3;
    out[3] = t4 ^ dyn_val;
    return acc + dyn_val;
}
)",
  });
  out->push_back(RoundTripTestCase{
      .test_name = "BlindCombineF3_FpCompareSelectAccum",
      .function_name = "BlindCombineF3_FpCompareSelectAccum",
      .original_c = R"(
struct BlindCombineF3_FpPair {
    float fval;
    double dval;
    int iv;
    short sv;
};

int BlindCombineF3_FpCompareSelectAccum(struct BlindCombineF3_FpPair* items,
                                        int n, float fref, double dref) {
    int score = 0;
    double total = 0.0;
    int i;
    if (n < 0) {
        n = 0;
    } else if (n > 12) {
        n = 12;
    }
    for (i = 0; i < n; i++) {
        float fi = (float)items[i].iv;
        double di = (double)items[i].iv;
        float fx = items[i].fval;
        double dx = items[i].dval;
        float af = (fx < 0.0f) ? -fx : fx;
        double ad = (dx < 0.0) ? -dx : dx;
        int c1 = (fx < fref);
        int c2 = (fx <= fref);
        int c3 = (fx == fref);
        int c4 = (fx != fi);
        int d1 = (dx < dref);
        int d2 = (dx <= dref);
        int d3 = (dx == di);
        int d4 = (dx != dref);
        int sel = (c1 ^ d1) + ((c2 - c3) << 1) + (c4 ^ d4) - (d2 - d3);
        float mixf = -(af * 0.25f + fi);
        double mixd = (double)mixf + (ad * 0.5 - di);
        if (mixd >= -10000.0 && mixd <= 10000.0) {
            items[i].iv = (int)mixd;
        } else {
            items[i].iv = 0;
        }
        items[i].sv = (short)(sel + (int)items[i].sv);
        total += mixd;
        score += sel;
    }
    if (total > dref) {
        score += 50;
    } else if (total == dref) {
        score += 25;
    } else {
        score -= 10;
    }
    return score;
}
)",
  });
}

void AppendBlindCombineF3Part3(std::vector<RoundTripTestCase>* out) {
  out->push_back(RoundTripTestCase{
      .test_name = "BlindCombineF3_KernelFixedPointDsp64",
      .function_name = "BlindCombineF3_KernelFixedPointDsp64",
      .original_c = R"(
signed char BlindCombineF3_DspGain[32] = {
    64, 48, 32, 16, 8, -4, -8, -16, 24, 40, 56, 72, -32, -24, -12, 12
};

extern int BlindCombineF3_DspSync(int ch, int level, int err);

int BlindCombineF3_KernelFixedPointDsp64(const short* pcm_in,
                                         const short* coeffs,
                                         short* pcm_out,
                                         int count, int divisor,
                                         volatile unsigned int* dsp_stat,
                                         int channel) {
    int div_s = (divisor == 0 || divisor == -1) ? 7 : divisor;
    unsigned int div_u = (divisor == 0) ? 5u : (((unsigned int)divisor & 0x7fffu) | 1u);
    long long energy = 0LL;
    int peak = 0;
    int i;
    unsigned int st = *dsp_stat;
    if (count < 0) {
        count = 0;
    } else if (count > 32) {
        count = 32;
    }
    if ((st & 0x80000000u) != 0u) {
        peak = BlindCombineF3_DspSync(channel, count, (int)(st & 0xffffu));
    }
    for (i = 0; i < count; i++) {
        long long mac = 0LL;
        long long scaled;
        int t;
        int samp;
        int q;
        int r;
        unsigned int ur;
        int abs_s;
        for (t = 0; t < 4; t++) {
            int s = (int)pcm_in[(i + t) & 31];
            int c = (int)coeffs[t];
            mac += (long long)s * (long long)c;
        }
        mac += ((long long)BlindCombineF3_DspGain[(i + channel) & 31] << 10);
        scaled = (mac >> 14) + ((mac & 0x7fLL) << 3);
        if (scaled > 32767LL) {
            scaled = 32767LL;
        } else if (scaled < -32768LL) {
            scaled = -32768LL;
        }
        samp = (int)scaled;
        q = samp / div_s;
        r = samp % div_s;
        ur = ((unsigned int)(samp & 0xffff)) % div_u;
        pcm_out[i] = (short)(q + r + (int)ur);
        energy += (long long)samp * (long long)samp;
        abs_s = (samp < 0) ? -samp : samp;
        if (abs_s > peak) {
            peak = abs_s;
        }
        if ((i & 7) == 7) {
            unsigned int st2 = *dsp_stat;
            if ((st2 & 0x7fff8000u) == 0x12345678u) {
                peak += BlindCombineF3_DspSync(channel, i, peak);
            }
        }
    }
    if (energy < 0LL) {
        energy = 0LL;
    }
    return (int)(energy >> 16) ^ (int)(energy >> 32) ^ peak;
}
)",
  });
  out->push_back(RoundTripTestCase{
      .test_name = "BlindCombineF3_KernelBitfieldTileBlitter",
      .function_name = "BlindCombineF3_KernelBitfieldTileBlitter",
      .original_c = R"(
unsigned short BlindCombineF3_TilePal[64] = {
    0x0001, 0x7c01, 0x03e1, 0x003f, 0x7fe1, 0x7c3f, 0x03ff, 0xffff
};

struct BlindCombineF3_TileDesc {
    unsigned int pal_idx : 6;
    signed int dx : 5;
    signed int dy : 5;
    unsigned int flip_x : 1;
    unsigned int flip_y : 1;
    unsigned int blend : 2;
    unsigned int tile_id : 12;
};

int BlindCombineF3_KernelBitfieldTileBlitter(
    const struct BlindCombineF3_TileDesc* tiles,
    int count, int stride,
    unsigned short* fb, unsigned char* alpha_out,
    const int* far_lut, int mode) {
    int safe_stride = (stride <= 0 || stride > 64) ? 8 : stride;
    int checksum = 0;
    int i;
    if (count < 0) {
        count = 0;
    } else if (count > 24) {
        count = 24;
    }
    for (i = 0; i < count; i++) {
        int ty = i / safe_stride;
        int tx = i % safe_stride;
        int blk = (i + 3) / safe_stride;
        unsigned int pal = tiles[i].pal_idx;
        int dx = tiles[i].dx;
        int dy = tiles[i].dy;
        unsigned int tid = tiles[i].tile_id;
        unsigned int hi = tid >> 4;
        unsigned int lo = hi & 0x3fu;
        unsigned int mix_mask = ~((unsigned int)tx | (unsigned int)ty);
        unsigned int rot = ((tid << 11) | (tid >> 21)) ^ mix_mask;
        int s8 = ((int)rot << 24) >> 24;
        int s16 = ((int)rot << 16) >> 16;
        unsigned short color = BlindCombineF3_TilePal[(pal ^ lo) & 63u];
        unsigned short* dst;
        int x_coord = (tiles[i].flip_x != 0u) ? (7 - (tx & 7)) : (tx & 7);
        int y_coord = (tiles[i].flip_y != 0u) ? (7 - (ty & 7)) : (ty & 7);
        dst = fb + ((y_coord * 8 + x_coord) & 63);
        if (tiles[i].blend == 0u) {
            *dst = color;
        } else if (tiles[i].blend == 1u) {
            *dst = (unsigned short)(color ^ (unsigned short)(dx + dy));
        } else {
            *dst = (unsigned short)((color & 0x7fffu) + (unsigned short)(s8 & 0x1f));
        }
        alpha_out[i] = (unsigned char)((hi + tiles[i].blend + (unsigned int)blk) & 0xffu);
        checksum += (int)color + s8 + s16 + (int)hi + blk;
    }
    if (mode == 0x6b2d4e91) {
        checksum += far_lut[20000] ^ far_lut[-18000];
    }
    return checksum;
}
)",
  });
  out->push_back(RoundTripTestCase{
      .test_name = "BlindCombineF3_KernelBytecodeVmStep",
      .function_name = "BlindCombineF3_KernelBytecodeVmStep",
      .original_c = R"(
extern int BlindCombineF3_VmSyscall(int code, int arg0, int arg1);

struct BlindCombineF3_VmState {
    int regs[8];
    long long acc64;
    unsigned int pc;
    unsigned int flags;
};

int BlindCombineF3_KernelBytecodeVmStep(struct BlindCombineF3_VmState* vm,
                                        const unsigned int* code,
                                        int max_steps,
                                        volatile unsigned int* irq_reg) {
    int step;
    int single_seed = (int)(vm->flags & 0xffu);
    if (max_steps < 0) {
        max_steps = 0;
    } else if (max_steps > 24) {
        max_steps = 24;
    }
    for (step = 0; step < max_steps; step++) {
        unsigned int irq = *irq_reg;
        unsigned int insn;
        unsigned int op_hi;
        unsigned int op;
        int rd;
        int rs;
        int imm16;
        int imm8;
        int a;
        int b;
        int dv;
        unsigned int udv;
        int tmp;
        if ((irq & 0x80000000u) != 0u) {
            break;
        }
        insn = code[vm->pc & 31u];
        vm->pc++;
        op_hi = insn >> 24;
        op = op_hi & 0x0fu;
        rd = (int)((insn >> 20) & 7u);
        rs = (int)((insn >> 16) & 7u);
        imm16 = ((int)insn << 16) >> 16;
        imm8 = ((int)insn << 24) >> 24;
        a = vm->regs[rd];
        b = vm->regs[rs];
        switch (op) {
            case 0:
                vm->regs[rd] = (a + b + 0x12345678) ^ single_seed;
                break;
            case 1:
                vm->regs[rd] = (int)(~((unsigned int)a | (unsigned int)b));
                break;
            case 2:
                vm->regs[rd] = (int)(((unsigned int)a << 9) |
                                     ((unsigned int)a >> 23));
                break;
            case 3:
                dv = (b == 0 || b == -1) ? 3 : b;
                vm->regs[rd] = a / dv;
                vm->regs[rd ^ 1] = a % dv;
                break;
            case 4:
                udv = (b == 0) ? 5u : (unsigned int)b;
                vm->regs[rd] = (int)((unsigned int)a / udv);
                vm->regs[rd ^ 1] = (int)((unsigned int)a % udv);
                break;
            case 5:
                vm->acc64 += (long long)a * (long long)b;
                vm->acc64 ^= (vm->acc64 >> 32);
                break;
            case 6:
                if (vm->acc64 <= 0LL) {
                    vm->acc64 += 0x0000000100000001LL;
                } else {
                    vm->acc64 = (vm->acc64 >> 5) + (long long)imm16;
                }
                break;
            case 7:
                tmp = ((a <= 10) ^ (b == 0)) +
                      (((a - b) == 0) ? 1 : 0) -
                      (((unsigned int)b <= 0u) ? 1 : 0);
                vm->regs[rd] = tmp;
                break;
            case 8:
                if (((a ^ b) == 0) || ((unsigned int)a & 0x80000000u) != 0u) {
                    vm->flags ^= 0x87654321u;
                }
                vm->regs[rd] = (a >> 3) & 0x3ff;
                break;
            case 9:
                vm->regs[rd] = (int)(((long long)a * (long long)imm16) >> 32);
                break;
            case 10:
                vm->regs[rd] = BlindCombineF3_VmSyscall(imm8, a, b);
                break;
            case 11:
                tmp = vm->regs[0] & 0x7fff8000;
                vm->regs[rs] = imm16 + single_seed;
                vm->regs[rd] = tmp ^ vm->regs[0];
                break;
            default:
                vm->regs[rd] = (a >> 3) & 0x3ff;
                break;
        }
        vm->flags ^= op_hi + (unsigned int)imm8;
    }
    return vm->regs[0] ^ (int)vm->acc64 ^ (int)(vm->acc64 >> 32) ^ single_seed;
}
)",
  });
  out->push_back(RoundTripTestCase{
      .test_name = "BlindCombineF3_KernelAllocaRadixHistogram",
      .function_name = "BlindCombineF3_KernelAllocaRadixHistogram",
      .original_c = R"(
short BlindCombineF3_RadixWeights[64] = {
    1, -2, 3, -4, 5, -6, 7, -8, 9, -10, 11, -12, 13, -14, 15, -16
};

extern int BlindCombineF3_RadixFlush(int* hist, int buckets, int total);

int BlindCombineF3_KernelAllocaRadixHistogram(const unsigned int* keys,
                                              int count, int shift,
                                              int buckets,
                                              int* out_top, int* alias_p) {
    int raw_b;
    int aligned_b;
    int* hist;
    int sh = shift & 24;
    int total = 0;
    int best_idx = 0;
    int best_val = -1000000;
    int i;
    if (count < 0) {
        count = 0;
    } else if (count > 32) {
        count = 32;
    }
    if (buckets < 4) {
        buckets = 4;
    } else if (buckets > 32) {
        buckets = 32;
    }
    raw_b = buckets * 4 + (shift & 7);
    aligned_b = (raw_b + 7) & ~7;
    hist = (int*)__builtin_alloca((unsigned int)aligned_b);
    for (i = 0; i < buckets; i++) {
        hist[i] = 0;
    }
    for (i = 0; i < count; i++) {
        unsigned int k = keys[i];
        unsigned int h =
            (unsigned int)(((unsigned long long)k * 0x9e3779b9ULL) >> 32);
        unsigned int shifted = h >> sh;
        unsigned int dig = shifted & 31u;
        int b_idx = (int)(dig % (unsigned int)buckets);
        int w = (int)BlindCombineF3_RadixWeights[(i + b_idx) & 63];
        int bump = ((k & 0x7fff8000u) != 0u) ? 2 : 1;
        hist[b_idx] += w + bump + (int)(shifted & 7u);
        *alias_p = hist[b_idx];
        total += *out_top ^ 0x12345678;
    }
    total += BlindCombineF3_RadixFlush(hist, buckets, total);
    for (i = 0; i < buckets; i++) {
        int val = hist[i];
        int clamped = (val <= 10) ? (val + 10) : val;
        if (clamped > best_val) {
            best_val = clamped;
            best_idx = i;
        }
    }
    *out_top = best_val;
    return total + best_idx + sh;
}
)",
  });
}

void AppendBlindCombineF3Part4(std::vector<RoundTripTestCase>* out) {
  out->push_back(RoundTripTestCase{
      .test_name = "BlindCombineF3_KernelMixedFpIntMatrixEval",
      .function_name = "BlindCombineF3_KernelMixedFpIntMatrixEval",
      .original_c = R"(
struct BlindCombineF3_MatRow {
    float m[4];
    double bias;
    short quant[4];
};

int BlindCombineF3_KernelMixedFpIntMatrixEval(
    const struct BlindCombineF3_MatRow* rows,
    const int* vec_i,
    int* out_i, short* out_s,
    long long* out_hash, int n_rows) {
    float vf0 = (float)vec_i[0];
    float vf1 = (float)vec_i[1];
    double vd2 = (double)vec_i[2];
    double vd3 = (double)vec_i[3];
    long long hash64 = 0x123456789abcdef0LL;
    int r;
    if (n_rows < 0) {
        n_rows = 0;
    } else if (n_rows > 8) {
        n_rows = 8;
    }
    for (r = 0; r < n_rows; r++) {
        const struct BlindCombineF3_MatRow* row = &rows[r];
        float fdot = -(row->m[0] * vf0 + row->m[1] * vf1);
        double ddot = (double)fdot + (double)row->m[2] * vd2 +
                      (double)row->m[3] * vd3 - row->bias;
        float clamped_f = (float)ddot;
        double abs_d = (ddot < 0.0) ? -ddot : ddot;
        int qsum = (int)row->quant[0] + (int)row->quant[1] +
                   (int)row->quant[2] + (int)row->quant[3];
        int oct = ((fdot < 0.0f) ^ (qsum <= 10)) +
                  ((ddot <= row->bias) ? 2 : 0) +
                  ((abs_d != 0.0) ? 4 : 0) +
                  ((fdot == 0.0f) ? 8 : 0);
        double sd = ddot;
        float sf = clamped_f;
        if (!(sd >= -30000.0 && sd <= 30000.0)) {
            sd = 0.0;
        }
        if (!(sf >= -30000.0f && sf <= 30000.0f)) {
            sf = 0.0f;
        }
        out_i[r] = (int)sd;
        out_s[r] = (short)((int)sf + oct);
        hash64 = (hash64 << 5) - hash64 + (long long)out_i[r] +
                 ((long long)qsum << 16);
        hash64 ^= (hash64 >> 32) + (long long)oct;
        if (hash64 < 0LL) {
            hash64 ^= 0x0000ffff0000ffffLL;
        }
    }
    *out_hash = hash64;
    return (int)(hash64 ^ (hash64 >> 32));
}
)",
  });
  out->push_back(RoundTripTestCase{
      .test_name = "BlindCombineF3_KernelMmioDmaScheduler",
      .function_name = "BlindCombineF3_KernelMmioDmaScheduler",
      .original_c = R"(
extern int BlindCombineF3_DmaKick(int desc_idx, unsigned int addr, int bursts);

struct BlindCombineF3_DmaSub {
    unsigned int addr;
    unsigned short len;
    signed char prio;
    unsigned char state;
    int chunks[4];
};

struct BlindCombineF3_DmaDesc {
    int id;
    struct BlindCombineF3_DmaSub sub;
};

int BlindCombineF3_KernelMmioDmaScheduler(struct BlindCombineF3_DmaDesc* descs,
                                          int count, int burst_sz,
                                          volatile unsigned int* dma_stat,
                                          volatile unsigned short* dma_cfg,
                                          volatile signed char* dma_err,
                                          int* summary) {
    int burst = (burst_sz <= 0 || burst_sz > 256) ? 16 : burst_sz;
    int cfg_base = (int)(*dma_cfg & 0x0fffu);
    int const_tag = 0x12345678;
    int total = 0;
    int i;
    if (count < 0) {
        count = 0;
    } else if (count > 12) {
        count = 12;
    }
    for (i = 0; i < count; i++) {
        struct BlindCombineF3_DmaDesc* d = &descs[i];
        unsigned int st = *dma_stat;
        int busy;
        int low_fifo;
        int len_i;
        int full_bursts;
        int rem_bytes;
        unsigned int u_chunks;
        int action_val = 0;
        int c0_before;
        int c0_after;
        if ((st & 0x80000000u) != 0u) {
            *dma_err = (signed char)(-1);
            break;
        }
        busy = ((st & (1u << 16)) != 0u);
        low_fifo = ((st & 0xffu) <= 10u);
        len_i = (int)d->sub.len;
        full_bursts = len_i / burst;
        rem_bytes = len_i % burst;
        u_chunks = (unsigned int)len_i / (unsigned int)burst;
        switch (d->sub.state & 15u) {
            case 0:
                action_val = cfg_base + full_bursts;
                break;
            case 1:
                action_val = (int)(~(st | d->sub.addr));
                break;
            case 2:
                action_val = ((d->id ^ cfg_base) == 0) ? 10 : -10;
                break;
            case 3:
                action_val = ((d->id - full_bursts) == 0) ? 20 : rem_bytes;
                break;
            case 4:
                *dma_cfg = (unsigned short)((cfg_base + rem_bytes) & 0xffff);
                action_val = (int)d->sub.prio;
                break;
            case 5:
                *dma_stat = (st & 0x7fff8000u) | (unsigned int)(i & 15);
                action_val = full_bursts << 2;
                break;
            case 6:
                action_val = (int)((d->sub.addr >> 8) & 0x3ffu);
                break;
            case 7:
                action_val = (d->sub.prio <= 0) ? 1 : (int)d->sub.prio;
                break;
            case 8:
                action_val = d->sub.chunks[i & 3] ^ 0x7fff8000;
                break;
            default:
                action_val = cfg_base ^ rem_bytes;
                break;
        }
        if (!busy && low_fifo) {
            int k = BlindCombineF3_DmaKick(d->id, d->sub.addr, full_bursts);
            *summary += k ^ const_tag;
        }
        c0_before = d->sub.chunks[0];
        *summary ^= action_val;
        c0_after = d->sub.chunks[0];
        d->sub.chunks[i & 3] = c0_before + c0_after + action_val;
        d->sub.prio = (signed char)((d->sub.prio + rem_bytes) & 0x7f);
        total += full_bursts + rem_bytes + (int)u_chunks +
                 cfg_base + action_val + (int)(*dma_err);
    }
    return total ^ const_tag;
}
)",
  });
  out->push_back(RoundTripTestCase{
      .test_name = "BlindCombineF3_KernelHashLzCompressor",
      .function_name = "BlindCombineF3_KernelHashLzCompressor",
      .original_c = R"(
int BlindCombineF3_LzSmallSalt = 0x1357;
unsigned short BlindCombineF3_LzSeedTab[64] = {
    0x1111, 0x2222, 0x3333, 0x4444, 0x5555, 0x6666, 0x7777, 0x8888
};

struct BlindCombineF3_LzWin {
    unsigned short head[32];
    signed char delta[32];
};

struct BlindCombineF3_LzCtx {
    struct BlindCombineF3_LzWin sub;
    unsigned long long sig64;
    int emitted;
};

int BlindCombineF3_KernelHashLzCompressor(const unsigned char* src,
                                          const char* plain_src,
                                          int len,
                                          struct BlindCombineF3_LzCtx* ctx,
                                          unsigned char* dst_tok,
                                          short* dst_off) {
    unsigned int h = (unsigned int)BlindCombineF3_LzSmallSalt ^ 0x12345678u;
    unsigned long long sig = ctx->sig64;
    unsigned char* wp = dst_tok;
    short* op = dst_off;
    int emitted = 0;
    int i;
    int denom;
    int em;
    int ratio_q;
    int ratio_r;
    if (len < 0) {
        len = 0;
    } else if (len > 28) {
        len = 28;
    }
    for (i = 0; i < len; i++) {
        unsigned char b0 = src[i];
        signed char b1 = (signed char)src[i];
        int p_ch = plain_src[i];
        unsigned int rot = (h << 7) | (h >> 25);
        unsigned int shifted;
        unsigned int slot;
        unsigned short prev_pos;
        unsigned short lut_v;
        int dist;
        h = (rot ^ ~(h | (unsigned int)b0)) + 0x87654321u;
        shifted = h >> 10;
        slot = shifted & 31u;
        prev_pos = ctx->sub.head[slot];
        lut_v = BlindCombineF3_LzSeedTab[(slot + (unsigned int)i) & 63u];
        ctx->sub.head[slot] = (unsigned short)i;
        ctx->sub.delta[slot] = (signed char)((int)b1 ^ p_ch);
        dist = i - (int)prev_pos;
        if (dist > 0 && dist <= 10) {
            *wp++ = (unsigned char)((b0 ^ (unsigned char)lut_v) & 0xffu);
            *op++ = (short)dist;
            emitted++;
        } else if (((int)b0 ^ p_ch) == 0 || b1 < 0) {
            *wp++ = (unsigned char)((shifted ^ (unsigned int)b0) & 0xffu);
            *op++ = (short)(-1);
            emitted++;
        } else {
            *wp++ = b0;
            *op++ = (short)0;
        }
        sig = ((sig << 13) ^ (sig >> 41)) + ((unsigned long long)h << 1) +
              (unsigned long long)(b0 & 0xffu);
        if (sig > 0x7fffffffffffffffULL) {
            sig ^= 0x0000000100000001ULL;
        }
    }
    ctx->sig64 = sig;
    ctx->emitted += emitted;
    denom = (len <= 0) ? 1 : len;
    em = ctx->emitted & 0xffff;
    ratio_q = (em * 100) / denom;
    ratio_r = (em * 100) % denom;
    return (int)(sig ^ (sig >> 32)) + ratio_q + ratio_r +
           (int)(h & 0x7fff8000u);
}
)",
  });
  out->push_back(RoundTripTestCase{
      .test_name = "BlindCombineF3_KernelAudioSynthVoiceMix",
      .function_name = "BlindCombineF3_KernelAudioSynthVoiceMix",
      .original_c = R"(
extern int BlindCombineF3_SynthVoiceSteal(int voice_id, float level, int mode);

struct BlindCombineF3_EnvState {
    short env[4];
    int target_i;
};

struct BlindCombineF3_Voice {
    unsigned int active : 1;
    unsigned int wave : 3;
    signed int pan : 6;
    unsigned int gain : 6;
    unsigned int age : 16;
    float phase;
    float inc;
    double lp_state;
    struct BlindCombineF3_EnvState sub;
};

int BlindCombineF3_KernelAudioSynthVoiceMix(struct BlindCombineF3_Voice* voices,
                                            int n_voices, int n_samples,
                                            short* pcm_out,
                                            volatile unsigned int* dac_stat) {
    int mix_bytes;
    int* mix_buf;
    long long total_energy = 0LL;
    int global_clip = 0;
    int v;
    int s;
    int vdiv;
    if (n_voices < 0) {
        n_voices = 0;
    } else if (n_voices > 8) {
        n_voices = 8;
    }
    if (n_samples < 1) {
        n_samples = 1;
    } else if (n_samples > 16) {
        n_samples = 16;
    }
    mix_bytes = ((n_samples * 4 + 3) + 7) & ~7;
    mix_buf = (int*)__builtin_alloca((unsigned int)mix_bytes);
    for (s = 0; s < n_samples; s++) {
        mix_buf[s] = 0;
    }
    for (v = 0; v < n_voices; v++) {
        struct BlindCombineF3_Voice* vc = &voices[v];
        unsigned int dstat;
        float env_f;
        double env_d;
        float base_f = 0.0f;
        if (vc->active == 0u) {
            continue;
        }
        dstat = *dac_stat;
        if ((dstat & 0x80000000u) != 0u) {
            break;
        }
        env_f = (float)vc->sub.target_i;
        env_d = (double)vc->sub.target_i;
        if (!(vc->lp_state >= -10000.0 && vc->lp_state <= 10000.0)) {
            vc->lp_state = 0.0;
        }
        switch (vc->wave) {
            case 0:
                base_f = -(vc->phase * vc->inc + 0.25f);
                break;
            case 1:
                base_f = (vc->phase < 0.0f) ? -vc->phase : vc->phase;
                break;
            case 2:
                base_f = (float)((double)vc->phase * 0.5 + env_d * 0.01);
                break;
            case 3:
                base_f = (float)vc->sub.env[v & 3] * 0.001f;
                break;
            case 4:
                base_f = (vc->phase <= 0.0f) ? -1.0f : 1.0f;
                break;
            case 5:
                base_f = -(vc->inc * (float)vc->gain - 0.5f);
                break;
            case 6:
                base_f = (float)(vc->lp_state * 0.25);
                break;
            default:
                base_f = vc->phase * 0.5f + (float)vc->pan * 0.01f;
                break;
        }
        for (s = 0; s < n_samples; s++) {
            double filt;
            double abs_filt;
            int over;
            float out_f;
            int isamp;
            vc->phase += vc->inc;
            if (vc->phase >= 1.0f) {
                vc->phase -= 2.0f;
            }
            filt = vc->lp_state * 0.75 + (double)(base_f * env_f) * 0.25;
            abs_filt = (filt < 0.0) ? -filt : filt;
            vc->lp_state = filt;
            over = (abs_filt > 1000.0) + (vc->phase <= 0.0f) +
                   (filt == env_d);
            out_f = (float)(-(filt * 0.5 + 1.0));
            if (!(out_f >= -20000.0f && out_f <= 20000.0f)) {
                out_f = 0.0f;
            }
            isamp = (int)out_f + vc->pan;
            mix_buf[s] += isamp + over;
            total_energy += (long long)isamp * (long long)isamp;
        }
        vc->age = (unsigned int)((vc->age + 1u) & 0xffffu);
        if (vc->age > 1000u || (dstat & 0xffu) <= 10u) {
            global_clip += BlindCombineF3_SynthVoiceSteal(v, base_f, (int)vc->wave);
        }
    }
    vdiv = (n_voices <= 0) ? 1 : n_voices;
    for (s = 0; s < n_samples; s++) {
        int raw_m = mix_buf[s];
        int q = raw_m / vdiv;
        int r = raw_m % vdiv;
        int adj = ((raw_m <= 10) ^ (((unsigned int)s) <= 0u)) +
                  (((q ^ r) == 0) ? 1 : 0);
        int out_v = q + r + adj;
        if (out_v > 32767) {
            out_v = 32767;
        } else if (out_v < -32768) {
            out_v = -32768;
        }
        pcm_out[s] = (short)out_v;
        global_clip += (raw_m >> 4) + (out_v & 0xff);
    }
    return (int)(total_energy ^ (total_energy >> 32)) + global_clip;
}
)",
  });
}

void AppendBlindCombineF3Part5(std::vector<RoundTripTestCase>* out) {
  out->push_back(RoundTripTestCase{
      .test_name = "BlindCombineF3_CompoundAddrLargeOffsets",
      .function_name = "BlindCombineF3_CompoundAddrLargeOffsets",
      .original_c = R"(
int BlindCombineF3_AddrSmallBias = 29;
int BlindCombineF3_AddrGlobArr[64] = {
    10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120
};
int BlindCombineF3_AddrScratch[64];

struct BlindCombineF3_InnerArr {
    int vals[16];
    short tags[16];
};

struct BlindCombineF3_OuterRec {
    int header;
    struct BlindCombineF3_InnerArr sub;
};

int BlindCombineF3_CompoundAddrLargeOffsets(struct BlindCombineF3_OuterRec* rec,
                                            int* p, short* q, signed char* b,
                                            int idx, int mode) {
    int safe_i = idx & 15;
    int g_i = idx & 59;
    int acc = BlindCombineF3_AddrGlobArr[g_i] +
              BlindCombineF3_AddrGlobArr[g_i + 3] +
              BlindCombineF3_AddrSmallBias;
    int* dp = rec->sub.vals;
    const int* sp = p;
    int k;
    acc += rec->sub.vals[safe_i] + (int)rec->sub.tags[safe_i];
    for (k = 0; k < 4; k++) {
        int tmp = *sp++;
        *dp++ = tmp + acc;
        acc ^= tmp;
    }
    BlindCombineF3_AddrScratch[g_i] = acc ^ 0x1357;
    acc += BlindCombineF3_AddrScratch[g_i];
    acc += *(const int*)((const char*)p + ((idx & 7) << 2));
    *(p + (idx & 7)) = acc;
    if (mode == 0x5a3c7e11) {
        int far_w = p[20000] + p[-18000] + p[8191] + p[8192] +
                    p[-8192] + p[-8193];
        int far_h = (int)q[20000] + (int)q[-18000];
        int far_b = (int)b[20000] + (int)b[-18000];
        p[20000] = far_w ^ far_h;
        p[-18000] = far_w + far_b;
        q[-18000] = (short)(far_h + far_b);
        b[20000] = (signed char)far_b;
        acc += far_w + far_h + far_b;
    }
    return acc;
}
)",
  });
  out->push_back(RoundTripTestCase{
      .test_name = "BlindCombineF3_AllocaAlignedScratch",
      .function_name = "BlindCombineF3_AllocaAlignedScratch",
      .original_c = R"(
extern int BlindCombineF3_AllocaSink(int* buf, int count, int tag);

int BlindCombineF3_AllocaAlignedScratch(const int* in_data, int n, int seed) {
    int count = (n & 31) + 4;
    int raw_bytes = count * 4 + (seed & 7);
    int aligned_bytes = (raw_bytes + 7) & ~7;
    int* buf;
    int i;
    int acc = seed ^ 0x12345678;
    buf = (int*)__builtin_alloca((unsigned int)aligned_bytes);
    for (i = 0; i < count; i++) {
        int v = in_data[i & 15];
        buf[i] = (v + 0x7fff8000) ^ (int)0x87654321u;
        acc += buf[i];
    }
    acc ^= BlindCombineF3_AllocaSink(buf, count, acc);
    for (i = 0; i < count; i++) {
        int r = buf[i];
        acc += (r >> 3) ^ ((r & 0xff) << 5);
    }
    return acc;
}
)",
  });
  out->push_back(RoundTripTestCase{
      .test_name = "BlindCombineF3_ThreeInsnChainsLargeConst",
      .function_name = "BlindCombineF3_ThreeInsnChainsLargeConst",
      .original_c = R"(
signed char BlindCombineF3_ChainS8[64] = {
    -120, 45, -1, 127, -64, 32, -16, 8, -4, 2, -128, 63
};
short BlindCombineF3_ChainS16[64] = {
    -30000, 12345, -1, 32767, -16384, 8192, -512, 256
};

int BlindCombineF3_ThreeInsnChainsLargeConst(const signed char* sb,
                                             const unsigned char* ub,
                                             const short* sh,
                                             unsigned int a, unsigned int b,
                                             int idx) {
    int i = idx & 63;
    int j = idx & 7;
    int s1 = BlindCombineF3_ChainS8[i];
    int s2 = BlindCombineF3_ChainS16[i];
    int s3 = sb[j + 3];
    int s4 = sh[j + 2];
    unsigned int c1 = (a + 0x12345678u) ^ 0x87654321u;
    int add_c = (int)a + 0x12345678;
    int mask_c = add_c & 0x7fff8000;
    int c2 = mask_c >> 15;
    unsigned int c3 = ((a & 0x00ff0000u) >> 8) | ((b & 0x0000ff00u) << 8);
    unsigned int c4 = (b & 0x00ff00ffu) + 0x7fff8000u;
    unsigned int sh_a = a >> 5;
    unsigned int ex_a = sh_a & 0x3fu;
    unsigned int mask_b = b & 0x00ff0000u;
    unsigned int hi_b = mask_b >> 16;
    int tmp_ub = (int)ub[j];
    int se_ub = (tmp_ub << 24) >> 24;
    int tmp_sh = (int)a;
    int se_sh = (tmp_sh << 16) >> 16;
    int acc = s1 + s2 + s3 + s4 + c2;
    if (ex_a == 0x15u) {
        acc += 0x12345678;
    }
    if (hi_b < 42u) {
        acc ^= (int)0x87654321u;
    }
    if (se_ub < 0) {
        acc -= 0x7fff8000;
    }
    if (se_sh <= 10) {
        acc += (int)c1;
    }
    if (((a ^ b) & 0x0000f000u) == 0u) {
        acc += (int)(c3 ^ c4);
    }
    return acc;
}
)",
  });
  out->push_back(RoundTripTestCase{
      .test_name = "BlindCombineF3_FpMemConvertNegFma",
      .function_name = "BlindCombineF3_FpMemConvertNegFma",
      .original_c = R"(
int BlindCombineF3_FpMemConvertNegFma(const int* ip_in, int* ip_out,
                                      const float* fa, const double* da,
                                      float scale, double bias) {
    double d0 = (double)ip_in[0];
    float f0 = (float)ip_in[1];
    double d1 = (double)ip_in[2];
    float f1 = (float)ip_in[3];
    float fn1 = -(f0 * scale + fa[0]);
    float fn2 = -(f1 * fa[1] - fa[2]);
    double dp = d0 * bias;
    double ds = dp + da[0];
    double dn1 = -ds;
    double dn2 = -(d1 * da[1] - da[2]);
    float fabs1 = (fn1 < 0.0f) ? -fn1 : fn1;
    double dabs1 = (dn1 < 0.0) ? -dn1 : dn1;
    float fchain = (float)((double)f0 * (double)fa[0] + (double)f1 - bias);
    double dchain = (double)(fn1 + fn2) * 0.5 + dabs1;
    int flags = 0;
    flags += (fn1 < fn2) ? 1 : 0;
    flags += (fabs1 <= 10.5f) ? 2 : 0;
    flags += (dn1 == dn2) ? 4 : 0;
    flags += (dabs1 != 0.0) ? 8 : 0;
    if (fchain > 1.25f && dn2 <= bias) {
        dchain = -dchain;
        flags ^= 16;
    }
    if (dchain < -5.0 || f0 == f1) {
        fchain += 2.0f;
        flags |= 32;
    }
    if (!(dchain >= -100000.0 && dchain <= 100000.0)) {
        dchain = 0.0;
    }
    if (!(fchain >= -100000.0f && fchain <= 100000.0f)) {
        fchain = 0.0f;
    }
    if (!(dn1 >= -100000.0 && dn1 <= 100000.0)) {
        dn1 = 0.0;
    }
    if (!(fabs1 >= -100000.0f && fabs1 <= 100000.0f)) {
        fabs1 = 0.0f;
    }
    ip_out[0] = (int)dchain;
    ip_out[1] = (int)fchain;
    ip_out[2] = (int)dn1;
    ip_out[3] = (int)fabs1;
    return flags + ip_out[0] + ip_out[1];
}
)",
  });
}

void AppendBlindCombineF3Part6(std::vector<RoundTripTestCase>* out) {
  out->push_back(RoundTripTestCase{
      .test_name = "BlindCombineF3_KernelPacketDecoder",
      .function_name = "BlindCombineF3_KernelPacketDecoder",
      .original_c = R"(
unsigned short BlindCombineF3_PktLut[32] = {
    0x1021, 0x2042, 0x3063, 0x4084, 0x50a5, 0x60c6, 0x70e7, 0x8108,
    0x9129, 0xa14a, 0xb16b, 0xc18c, 0xd1ad, 0xe1ce, 0xf1ef, 0x0210
};

extern int BlindCombineF3_PktEmit(const unsigned char* buf, int len,
                                  unsigned int crc);

struct BlindCombineF3_PktMeta {
    unsigned int flags : 4;
    signed int priority : 6;
    unsigned int channel : 6;
    unsigned int seq : 16;
};

struct BlindCombineF3_PktState {
    struct BlindCombineF3_PktMeta meta;
    short history[8];
    unsigned int running_crc;
};

int BlindCombineF3_KernelPacketDecoder(const unsigned char* stream,
                                       int pkt_len,
                                       struct BlindCombineF3_PktState* st,
                                       volatile unsigned int* hw_ctrl,
                                       unsigned char* out_hdr) {
    int len = pkt_len;
    int aligned_bytes;
    unsigned char* scratch;
    unsigned int ctrl;
    unsigned int crc = st->running_crc ^ 0x12345678u;
    unsigned int key_const = 0x12345678u;
    int base_pri = st->meta.priority;
    int i;
    int emit_rc;
    int checksum = 0;
    if (len < 4) {
        len = 4;
    } else if (len > 48) {
        len = 48;
    }
    aligned_bytes = (len + 7) & ~7;
    scratch = (unsigned char*)__builtin_alloca((unsigned int)aligned_bytes);
    ctrl = *hw_ctrl;
    if ((ctrl & 0x80000000u) != 0u) {
        *hw_ctrl = ctrl & 0x7fffffffu;
        crc ^= 0x7fff8000u;
    }
    for (i = 0; i < len; i++) {
        unsigned int raw = (unsigned int)stream[i];
        int sraw = ((int)raw << 24) >> 24;
        unsigned int hi_nib = raw >> 4;
        unsigned int op = hi_nib & 0x0fu;
        unsigned int lut_v = (unsigned int)BlindCombineF3_PktLut[(raw ^ (unsigned int)i) & 31u];
        int hslot = i & 7;
        int hist = (int)st->history[hslot];
        unsigned int out_b = raw;
        switch (op) {
            case 0:
                out_b = (~(raw | lut_v)) & 0xffu;
                break;
            case 1:
                out_b = ((crc << 7) | (crc >> 25)) & 0xffu;
                break;
            case 2:
                out_b = (raw + 0x87654321u) ^ (unsigned int)base_pri;
                break;
            case 3:
                out_b = (unsigned int)((sraw <= 10) ? (hist + 5) : (hist - 5));
                break;
            case 4:
                out_b = (unsigned int)((((int)raw ^ hist) == 0) ? 0xa5 : (sraw ^ hist));
                break;
            case 5:
                out_b = (lut_v >> 3) & 0xffu;
                st->meta.flags = (st->meta.flags + 1u) & 0xfu;
                break;
            case 6:
                out_b = ((raw & 0x0fu) <= 10u) ? (raw << 1) : (raw >> 1);
                break;
            case 7:
                out_b = (unsigned int)(hist + base_pri + (int)st->meta.channel);
                break;
            case 8:
                out_b = ((crc & 0x00ff0000u) >> 16) ^ raw;
                break;
            case 9:
                out_b = (unsigned int)(((hist + 0x7fff8000) >> 15) & 0xff);
                break;
            default:
                out_b = (raw ^ hi_nib ^ lut_v) & 0xffu;
                break;
        }
        scratch[i] = (unsigned char)(out_b & 0xffu);
        st->history[hslot] = (short)(sraw + (int)hi_nib);
        crc = ((crc << 7) | (crc >> 25)) ^
              (unsigned int)BlindCombineF3_PktLut[(crc ^ out_b) & 31u];
        checksum += (int)hi_nib + (int)(out_b & 0xffu);
        if ((i & 7) == 7) {
            unsigned int poll = *hw_ctrl;
            if ((poll & (1u << 16)) != 0u) {
                crc ^= poll;
            }
        }
    }
    emit_rc = BlindCombineF3_PktEmit(scratch, len, crc ^ key_const);
    st->running_crc = crc ^ (unsigned int)emit_rc;
    st->meta.seq = (unsigned int)((st->meta.seq + 1u) & 0xffffu);
    out_hdr[0] = scratch[0];
    out_hdr[1] = scratch[1];
    out_hdr[2] = scratch[2];
    out_hdr[3] = (unsigned char)((scratch[3] ^ key_const) & 0xffu);
    return checksum + emit_rc + base_pri;
}
)",
  });
  out->push_back(RoundTripTestCase{
      .test_name = "BlindCombineF3_KernelPhysicsSolverFp",
      .function_name = "BlindCombineF3_KernelPhysicsSolverFp",
      .original_c = R"(
extern int BlindCombineF3_PhysCollide(int body_id, float py, int flags);

struct BlindCombineF3_Bounds {
    float min_v[4];
    int tag_i[4];
};

struct BlindCombineF3_Body {
    unsigned int active : 1;
    unsigned int sleeping : 1;
    signed int layer : 6;
    unsigned int mat_id : 8;
    unsigned int mask : 16;
    int id;
    float px;
    float py;
    float vx;
    float vy;
    double energy;
    struct BlindCombineF3_Bounds sub;
};

int BlindCombineF3_KernelPhysicsSolverFp(struct BlindCombineF3_Body* bodies,
                                         int count, float dt, float drag,
                                         double grav, int* grid_out) {
    int total_score = 0;
    int i;
    if (count < 0) {
        count = 0;
    } else if (count > 16) {
        count = 16;
    }
    for (i = 0; i < count; i++) {
        struct BlindCombineF3_Body* b = &bodies[i];
        double mass_d;
        float factor_f;
        float ax;
        double ay;
        float speed_x;
        double d_abs;
        int hit;
        double qd;
        float qf;
        if (b->active == 0u || b->sleeping != 0u) {
            grid_out[i] = 0;
            continue;
        }
        mass_d = (double)b->sub.tag_i[0];
        factor_f = (float)b->sub.tag_i[1];
        ax = -(b->vx * drag + factor_f);
        ay = -(grav * (double)dt + mass_d * 0.01);
        b->vy = (float)((double)b->vy + ay * (double)dt);
        b->vx += ax * dt;
        b->px += b->vx * dt;
        b->py += b->vy * dt;
        speed_x = (b->vx < 0.0f) ? -b->vx : b->vx;
        d_abs = (b->energy < 0.0) ? -b->energy : b->energy;
        b->energy = d_abs + 0.5 * ((double)b->vx * (double)b->vx +
                                   (double)b->vy * (double)b->vy);
        hit = (b->py < b->sub.min_v[1]) +
              (speed_x <= 0.01f) +
              (b->px != b->sub.min_v[0]) +
              (b->energy == 0.0);
        if (b->py < 0.0f) {
            b->py = 0.0f;
            b->vy = -b->vy * 0.6f;
            hit += BlindCombineF3_PhysCollide(b->id, b->px, (int)b->layer);
        }
        qd = b->energy;
        if (!(qd >= -50000.0 && qd <= 50000.0)) {
            qd = 0.0;
        }
        qf = b->px;
        if (!(qf >= -50000.0f && qf <= 50000.0f)) {
            qf = 0.0f;
        }
        b->sub.tag_i[2] = (int)qd;
        grid_out[i] = (int)qf;
        if (speed_x <= 0.01f && b->layer <= 10) {
            b->sleeping = 1u;
        }
        total_score += hit + b->sub.tag_i[2] + (int)b->mat_id;
    }
    return total_score;
}
)",
  });
}

const std::vector<RoundTripTestCase>& GetBlindHeldOutCombineF3Cases() {
  static const auto* const k_expanded_cases = []() {
    std::vector<RoundTripTestCase> base_cases;
    base_cases.reserve(24);
    AppendBlindCombineF3Part1(&base_cases);
    AppendBlindCombineF3Part2(&base_cases);
    AppendBlindCombineF3Part3(&base_cases);
    AppendBlindCombineF3Part4(&base_cases);
    AppendBlindCombineF3Part5(&base_cases);
    AppendBlindCombineF3Part6(&base_cases);
    const auto& profiles = GetRoundTripCompilerFlagProfiles();
    auto* expanded = new std::vector<RoundTripTestCase>();
    expanded->reserve(base_cases.size() * profiles.size());
    for (const RoundTripTestCase& base_case : base_cases) {
      for (const RoundTripCompilerFlagProfile& profile : profiles) {
        RoundTripTestCase tc = base_case;
        tc.test_name = absl::StrCat(base_case.test_name, "_", profile.suffix);
        tc.options.c_flags = profile.c_flags;
        expanded->push_back(std::move(tc));
      }
    }
    return expanded;
  }();
  return *k_expanded_cases;
}

class InvertTryCombineBlindHeldOutF3Test : public InvertTryCombineTest,
                                           public ::testing::WithParamInterface<RoundTripTestCase> {
};

TEST_P(InvertTryCombineBlindHeldOutF3Test, BlindHeldOutF3ForwardParityAndRightInverse) {
  const RoundTripTestCase& tc = GetParam();
  ctx->BeginFunction("harness_init");
  hooks->ApplyCompilationProfile({2, tc.options.c_flags, {}});
  regclass_init();
  const FunctionCompilationTrace trace = hooks->TraceForwardCompilation(tc);
  VerifyTryCombineTraceCase(tc, trace);
}

INSTANTIATE_TEST_SUITE_P(BlindCombineF3HeldOut24, InvertTryCombineBlindHeldOutF3Test,
                         ::testing::ValuesIn(GetBlindHeldOutCombineF3Cases()),
                         [](const ::testing::TestParamInfo<RoundTripTestCase>& info) {
                           return info.param.test_name;
                         });

TEST_F(InvertTryCombineTest, FuzzExposedClassARegressionsRecogAndLiveGccReplay) {
  const CompilationProfile mips3_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips3"}};
  const CompilationProfile mips1_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  auto expect_recog_valid = [&](const RtlControlFlowGraph& pre_cfg, const CompilationProfile& prof,
                                std::string_view label) {
    ctx->BeginFunction("invert_try_combine_reg_recog");
    hooks->ApplyCompilationProfile(prof);
    ctx->MaterializeFromCfg(pre_cfg);
    std::string bad;
    EXPECT_TRUE(hooks->ValidateMaterializedInsnsRecognizable(&bad))
        << label << ": live GCC recog rejected: " << bad << "\nCFG:\n"
        << pre_cfg.FormatSummary();
  };

  // Regression 5 (`mips.md:2276-2304`): `addsi3_internal_2` & `subsi3_internal_2`
  // must split into the 3-insn `recog`-valid `extendsidi2` sequence (`add/sub:SI` +
  // `ashift:DI (subreg:DI 0) 32` + `ashiftrt:DI 32`), never emitting unrecognized
  // `(set (reg:DI ...) (sign_extend:DI (reg:SI ...)))`.
  for (const std::string_view op : {"plus", "minus"}) {
    const RtlControlFlowGraph addsub_cfg = MakeSingleBlockCombineCfg(
        {
            absl::StrCat("(set (reg:DI 2 v0) (sign_extend:DI (", op,
                         ":SI (reg:SI 4 a0) (reg:SI 5 a1)))) "
                         "(expr_list:REG_DEAD (reg:SI 5 a1) (expr_list:REG_DEAD (reg:SI 4 a0) "
                         "(nil)))"),
            "(use (reg:DI 2 v0)) (expr_list:REG_DEAD (reg:DI 2 v0) (nil))",
        },
        80);
    const absl::StatusOr<RtlControlFlowGraph> pre = InvertTryCombineCfg(addsub_cfg, mips3_o2);
    ASSERT_TRUE(pre.ok()) << op << ": " << pre.status();
    EXPECT_GE(TotalInsnCount(*pre), TotalInsnCount(addsub_cfg) + 2) << op;
    expect_recog_valid(*pre, mips3_o2, absl::StrCat(op, "si3_internal_2_recog_valid_3insn"));
    ExpectStageAndGranularRightInverse(addsub_cfg, mips3_o2, absl::StrCat(op, "si3_internal_2"),
                                       /*expect_expand=*/true);
  }

  // Regression 6 (`combine.c:2345` cross-block `reg_nonzero_bits` poisoning):
  // Splitting B1's `(set r82 (leu r73 1))` while B2 sets `r82 = (xor r98 r97)`
  // causes `kGranularPass` to record `reg_nonzero_bits[82] = 1` and mis-fold B3's
  // `(and r82 255)`. Phase 3a must roll back B1's poisoning split cleanly.
  {
    RtlControlFlowGraph diamond_cfg;
    diamond_cfg.pass = RtlPassKind::kCombine;
    diamond_cfg.sideband.max_regno = 105;
    diamond_cfg.sideband.reg_n_sets[73] = 1;
    diamond_cfg.sideband.reg_n_sets[74] = 1;
    diamond_cfg.sideband.reg_n_sets[75] = 1;
    diamond_cfg.sideband.reg_n_sets[82] = 2;
    diamond_cfg.sideband.reg_n_sets[100] = 1;
    diamond_cfg.sideband.reg_n_sets[2] = 1;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {2, 1};
    b0.AddPatternOnly("(set (reg:SI 73) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b0.AddPatternOnly("(set (reg:SI 74) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    b0.AddPatternOnly("(set (reg:SI 75) (reg:SI 6 a2)) (expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (ne:SI (reg:SI 73) (reg:SI 75)) (label_ref L0) (pc)))");
    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    b1.successors = {3};
    b1.has_trailing_barrier = true;
    b1.AddPatternOnly(
        "(set (reg:SI 82) (leu:SI (reg:SI 73) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 73) (nil))");
    b1.AddPatternOnly("(set (pc) (label_ref L1))");
    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0};
    b2.successors = {3};
    b2.AddPatternOnly(
        "(set (reg:SI 82) (xor:SI (reg:SI 74) (reg:SI 75))) "
        "(expr_list:REG_DEAD (reg:SI 74) (nil))");
    RtlBasicBlock b3;
    b3.id = 3;
    b3.has_label = true;
    b3.predecessors = {1, 2};
    b3.AddPatternOnly(
        "(set (reg:SI 100) (and:SI (reg:SI 82) (const_int 255))) "
        "(expr_list:REG_DEAD (reg:SI 82) (nil))");
    b3.AddPatternOnly(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 100) (reg:SI 75))) "
        "(expr_list:REG_DEAD (reg:SI 100) (expr_list:REG_DEAD (reg:SI 75) (nil)))");
    b3.AddPatternOnly("(use (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    diamond_cfg.rpo_blocks = {b0, b1, b2, b3};
    const combine_model::CombineReplayResult base_gran = combine_model::VerifyCombineReplay(
        diamond_cfg, diamond_cfg, mips1_o2, combine_model::DispatchMode::kGranularPass);
    EXPECT_TRUE(base_gran.exact_match) << "base_gran: " << base_gran.first_diff_detail;
    const combine_model::CombineReplayResult base_full = combine_model::VerifyCombineReplay(
        diamond_cfg, diamond_cfg, mips1_o2, combine_model::DispatchMode::kGccCombineInstructions);
    EXPECT_TRUE(base_full.exact_match) << "base_full: " << base_full.first_diff_detail;
    const absl::StatusOr<RtlControlFlowGraph> pre = InvertTryCombineCfg(diamond_cfg, mips1_o2);
    ASSERT_TRUE(pre.ok()) << pre.status();
    expect_recog_valid(*pre, mips1_o2, "cross_block_nonzero_bits_rollback");
    ExpectStageAndGranularRightInverse(diamond_cfg, mips1_o2, "cross_block_nonzero_bits_rollback",
                                       /*expect_expand=*/false);
  }

  // Regression 7 (`combine.c:3143-3182, 10620` delayed-death XOR-cancellation guard):
  // Dead-insn-free non-idempotent `.06.combine` where pass 1 folded a later consumer
  // and moved `REG_DEAD r75` backward onto `divmodsi4`, so `(set r75 a3)` freshly
  // combines into `divmodsi4` on replay unless Step 4 extends `r75`'s lifetime via
  // a `recog`-valid 3-insn XOR guard on a subsequent `SET`.
  {
    const RtlControlFlowGraph delayed_death_cfg = MakeSingleBlockCombineCfg(
        {
            "(set (reg:SI 74) (reg:SI 6 a2)) (expr_list:REG_DEAD (reg:SI 6 a2) (nil))",
            "(set (reg:SI 75) (reg:SI 7 a3)) (expr_list:REG_DEAD (reg:SI 7 a3) (nil))",
            "(parallel[ (set (reg:SI 83) (div:SI (reg:SI 74) (reg:SI 75))) "
            "(set (reg:SI 84) (mod:SI (reg:SI 74) (reg:SI 75))) "
            "(clobber (scratch:SI)) (clobber (scratch:SI)) (clobber (scratch:SI)) ] ) "
            "(expr_list:REG_DEAD (reg:SI 75) (expr_list:REG_UNUSED (scratch:SI) "
            "(expr_list:REG_UNUSED (scratch:SI) (expr_list:REG_UNUSED (scratch:SI) (nil)))))",
            "(set (reg:SI 86) (leu:SI (reg:SI 74) (const_int 30))) "
            "(expr_list:REG_DEAD (reg:SI 74) (nil))",
            "(set (reg:SI 87) (plus:SI (reg:SI 83) (reg:SI 84))) "
            "(expr_list:REG_DEAD (reg:SI 84) (expr_list:REG_DEAD (reg:SI 83) (nil)))",
            "(set (reg:SI 2 v0) (xor:SI (reg:SI 87) (reg:SI 86))) "
            "(expr_list:REG_DEAD (reg:SI 87) (expr_list:REG_DEAD (reg:SI 86) (nil)))",
            "(use (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
        },
        95);
    // Confirm the input truly is non-idempotent on naive replay!
    EXPECT_FALSE(combine_model::VerifyCombineReplay(delayed_death_cfg, delayed_death_cfg, mips1_o2,
                                                    combine_model::DispatchMode::kGranularPass)
                     .exact_match);
    const absl::StatusOr<RtlControlFlowGraph> pre =
        InvertTryCombineCfg(delayed_death_cfg, mips1_o2);
    ASSERT_TRUE(pre.ok()) << pre.status();
    expect_recog_valid(*pre, mips1_o2, "delayed_death_xor_guard");
    ExpectStageAndGranularRightInverse(delayed_death_cfg, mips1_o2, "delayed_death_xor_guard",
                                       /*expect_expand=*/true);
  }

  // Regression 7b (F4 audit — multi-`REG_DEAD` candidate in Step 4 XOR guard):
  // The first eligible post-`i3` `SET` (`plus r83 r84`) carries two `REG_DEAD`
  // notes (`r84`, `r83`); reversing `g1_notes` restores the exact note order
  // after `combine.c:distribute_notes` prepends them on live GCC replay.
  {
    const RtlControlFlowGraph multi_dead_guard_cfg = MakeSingleBlockCombineCfg(
        {
            "(set (reg:SI 74) (reg:SI 6 a2)) (expr_list:REG_DEAD (reg:SI 6 a2) (nil))",
            "(set (reg:SI 75) (reg:SI 7 a3)) (expr_list:REG_DEAD (reg:SI 7 a3) (nil))",
            "(parallel[ (set (reg:SI 83) (div:SI (reg:SI 74) (reg:SI 75))) "
            "(set (reg:SI 84) (mod:SI (reg:SI 74) (reg:SI 75))) "
            "(clobber (scratch:SI)) (clobber (scratch:SI)) (clobber (scratch:SI)) ] ) "
            "(expr_list:REG_DEAD (reg:SI 75) (expr_list:REG_UNUSED (scratch:SI) "
            "(expr_list:REG_UNUSED (scratch:SI) (expr_list:REG_UNUSED (scratch:SI) (nil)))))",
            "(set (reg:SI 87) (plus:SI (reg:SI 83) (reg:SI 84))) "
            "(expr_list:REG_DEAD (reg:SI 84) (expr_list:REG_DEAD (reg:SI 83) (nil)))",
            "(set (reg:SI 2 v0) (xor:SI (reg:SI 87) (reg:SI 74))) "
            "(expr_list:REG_DEAD (reg:SI 87) (expr_list:REG_DEAD (reg:SI 74) (nil)))",
            "(use (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
        },
        95);
    EXPECT_FALSE(combine_model::VerifyCombineReplay(multi_dead_guard_cfg, multi_dead_guard_cfg,
                                                    mips1_o2,
                                                    combine_model::DispatchMode::kGranularPass)
                     .exact_match);
    const absl::StatusOr<RtlControlFlowGraph> pre =
        InvertTryCombineCfg(multi_dead_guard_cfg, mips1_o2);
    ASSERT_TRUE(pre.ok()) << pre.status();
    expect_recog_valid(*pre, mips1_o2, "delayed_death_multi_reg_dead_guard");
    ExpectStageAndGranularRightInverse(multi_dead_guard_cfg, mips1_o2,
                                       "delayed_death_multi_reg_dead_guard",
                                       /*expect_expand=*/true);
  }
}

TEST_F(InvertTryCombineTest, ChoicePointAlternativesAllRecogValidAcrossProfiles) {
  const CompilationProfile mips1_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const CompilationProfile mips3_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips3"}};
  const CompilationProfile mips1_mad_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-mmad"}};
  const CompilationProfile mips4_sf_o2{.optimize_level = 2,
                                       .c_flags = {"-O2", "-mips4", "-msingle-float"}};

  auto expect_recog_valid = [&](const RtlControlFlowGraph& pre_cfg, const CompilationProfile& prof,
                                std::string_view label) {
    ctx->BeginFunction("invert_try_combine_cp_recog");
    hooks->ApplyCompilationProfile(prof);
    ctx->MaterializeFromCfg(pre_cfg);
    std::string bad;
    EXPECT_TRUE(hooks->ValidateMaterializedInsnsRecognizable(&bad))
        << label << ": live GCC recog rejected: " << bad << "\nCFG:\n"
        << pre_cfg.FormatSummary();
  };

  auto verify_all_cp_alternatives = [&](const RtlControlFlowGraph& combine_cfg,
                                        const CompilationProfile& prof,
                                        std::string_view label) -> StageStepOutput {
    const StageStepOutput base = InvertTryCombineWithChoices(combine_cfg, prof, {}, {});
    EXPECT_TRUE(base.ok) << label << ": " << base.conflict.reason;
    expect_recog_valid(base.cfg, prof, absl::StrCat(label, "_base"));
    for (const ChoicePoint& cp : base.choice_points) {
      for (size_t alt = 0; alt < cp.num_alternatives; ++alt) {
        StageAssignments assign;
        assign[cp.choice_id] = alt;
        const StageStepOutput step = InvertTryCombineWithChoices(combine_cfg, prof, assign, {});
        if (!step.cfg.rpo_blocks.empty()) {
          expect_recog_valid(step.cfg, prof, absl::StrCat(label, "_", cp.debug_label, "_alt", alt));
        }
      }
    }
    return base;
  };

  // 1. `DImode` (`-O2 -mips3`) pointer arithmetic preserves `pointer_regnos = {72}`
  //    verbatim with zero synthetic `xor 0` barriers, and `alloca_sp_align8_fold`
  //    Tier-2 choice passes live `recog` across all advertised ChoicePoint alternatives.
  {
    RtlControlFlowGraph di_ptr_cfg = MakeSingleBlockCombineCfg(
        {
            "(set (reg:DI 73) (plus:DI (reg:DI 72) (const_int 44))) "
            "(expr_list:REG_DEAD (reg:DI 72) (nil))",
            "(set (reg:DI 2 v0) (xor:DI (reg:DI 73) (reg:DI 5 a1))) "
            "(expr_list:REG_DEAD (reg:DI 73) (expr_list:REG_DEAD (reg:DI 5 a1) (nil)))",
            "(use (reg:DI 2 v0)) (expr_list:REG_DEAD (reg:DI 2 v0) (nil))",
        },
        /*max_regno=*/80, /*pointer_regnos=*/{72});
    di_ptr_cfg.sideband.basic_block_live_at_start[0] = {5, 72};
    const StageStepOutput base =
        verify_all_cp_alternatives(di_ptr_cfg, mips3_o2, "dimode_ptr_preserves_flags");
    EXPECT_EQ(TotalInsnCount(base.cfg), TotalInsnCount(di_ptr_cfg));
    for (const ChoicePoint& cp : base.choice_points) {
      EXPECT_EQ(cp.debug_label.find("ptr_nonprop_xor0_barrier"), std::string::npos);
    }
    ExpectStageAndGranularRightInverse(di_ptr_cfg, mips3_o2, "dimode_ptr_preserves_flags",
                                       /*expect_expand=*/false);

    RtlControlFlowGraph alloca_fresh_cfg = MakeSingleBlockCombineCfg(
        {
            "(set (reg:SI 73) (plus:SI (reg:SI 29 sp) (const_int 40)))",
            "(set (reg:SI 2 v0) (xor:SI (reg:SI 73) (reg:SI 5 a1))) "
            "(expr_list:REG_DEAD (reg:SI 73) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
            "(use (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
        },
        /*max_regno=*/80, /*pointer_regnos=*/{});
    alloca_fresh_cfg.sideband.basic_block_live_at_start[0] = {5, 29};
    const StageStepOutput alloca_base =
        verify_all_cp_alternatives(alloca_fresh_cfg, mips1_o2, "alloca_sp_align8_fresh_recog");
    bool found_alloca_cp = false;
    for (const ChoicePoint& cp : alloca_base.choice_points) {
      if (cp.debug_label.find("alloca_sp_align8_fold") != std::string::npos) {
        found_alloca_cp = true;
      }
    }
    EXPECT_TRUE(found_alloca_cp);
  }

  // 2. `bgez` (`(ge:SI r 0)`) under `-O2 -mips1`: unified `recog` post-filter drops
  //    unrecognizable `branch_zero_scc` (`sge` with const 0 has no MIPS `define_insn`
  //    without `-mdebugc`) so NO unrecognizable ChoicePoint alternative is advertised.
  {
    RtlControlFlowGraph bgez_cfg;
    bgez_cfg.pass = RtlPassKind::kCombine;
    bgez_cfg.sideband.max_regno = 80;
    bgez_cfg.sideband.basic_block_live_at_start[0] = {4};
    bgez_cfg.rpo_blocks.resize(2);
    bgez_cfg.rpo_blocks[0].id = 0;
    bgez_cfg.rpo_blocks[0].successors = {1, 1};
    bgez_cfg.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (ge:SI (reg:SI 4 a0) (const_int 0)) (label_ref L0) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    bgez_cfg.rpo_blocks[1].id = 1;
    bgez_cfg.rpo_blocks[1].has_label = true;
    bgez_cfg.rpo_blocks[1].predecessors = {0};
    bgez_cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 2 v0) (const_int 0))");
    bgez_cfg.rpo_blocks[1].AddPatternOnly(
        "(use (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    const StageStepOutput base = verify_all_cp_alternatives(bgez_cfg, mips1_o2, "bgez_mips1");
    for (const ChoicePoint& cp : base.choice_points) {
      EXPECT_EQ(cp.debug_label.find("branch_zero_scc"), std::string::npos)
          << "Unexpected unrecognizable branch_zero_scc CP: " << cp.debug_label;
    }
    ExpectStageAndGranularRightInverse(bgez_cfg, mips1_o2, "bgez_mips1",
                                       /*expect_expand=*/false);
  }

  // 3. Cross-mode `zext_subreg_and`: `(zero_extend:DI (subreg:QI (reg:SI 4) 0))` must NOT
  //    advertise a cross-mode `(set (reg:DI t1) (reg:SI 4))` split.
  {
    RtlControlFlowGraph cross_zext_cfg = MakeSingleBlockCombineCfg(
        {
            "(set (reg:DI 2 v0) (zero_extend:DI (subreg:QI (reg:SI 4 a0) 0))) "
            "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
            "(use (reg:DI 2 v0)) (expr_list:REG_DEAD (reg:DI 2 v0) (nil))",
        },
        /*max_regno=*/80);
    cross_zext_cfg.sideband.basic_block_live_at_start[0] = {4};
    const StageStepOutput base =
        verify_all_cp_alternatives(cross_zext_cfg, mips3_o2, "cross_mode_zext_subreg_and");
    for (const ChoicePoint& cp : base.choice_points) {
      EXPECT_EQ(cp.debug_label.find("zext_subreg_and"), std::string::npos)
          << "Unexpected cross-mode zext_subreg_and CP: " << cp.debug_label;
    }
  }

  // 4. `-mips1 -mmad` `maddi` (`PARALLEL` `DImode` multiply-accumulate): splitting into bare
  //    `(set dst:DI (plus:DI t1:DI dst:DI))` without `(clobber (reg:SI ...))` fails `recog`
  //    under `!TARGET_64BIT`, so the unified post-filter drops `r4650_mad_parallel_split`.
  {
    RtlControlFlowGraph maddi_cfg = MakeSingleBlockCombineCfg(
        {
            "(parallel[ (set (reg:DI 72) (plus:DI (mult:DI (sign_extend:DI (reg:SI 4 a0)) "
            "(sign_extend:DI (reg:SI 5 a1))) (reg:DI 72))) (clobber (scratch:SI)) ] ) "
            "(expr_list:REG_UNUSED (scratch:SI) (expr_list:REG_DEAD (reg:SI 5 a1) "
            "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))))",
            "(set (reg:DI 2 v0) (reg:DI 72)) (expr_list:REG_DEAD (reg:DI 72) (nil))",
            "(use (reg:DI 2 v0)) (expr_list:REG_DEAD (reg:DI 2 v0) (nil))",
        },
        /*max_regno=*/80);
    maddi_cfg.sideband.basic_block_live_at_start[0] = {4, 5, 72};
    const StageStepOutput base =
        verify_all_cp_alternatives(maddi_cfg, mips1_mad_o2, "mips1_mmad_maddi");
    for (const ChoicePoint& cp : base.choice_points) {
      EXPECT_EQ(cp.debug_label.find("r4650_mad_parallel_split"), std::string::npos)
          << "Unexpected unrecognizable maddi split CP: " << cp.debug_label;
    }
    ExpectStageAndGranularRightInverse(maddi_cfg, mips1_mad_o2, "mips1_mmad_maddi",
                                       /*expect_expand=*/false);
  }

  // 5. `-mips4 -msingle-float` `madd.d`: `madd.d` itself only checks `mips_isa >= 4 &&
  //    TARGET_HARD_FLOAT`, whereas `muldf3`/`adddf3` require `TARGET_DOUBLE_FLOAT`; the unified
  //    post-filter drops `fmadd_split` so no unrecognizable `DF` split is advertised.
  {
    RtlControlFlowGraph madd_d_cfg = MakeSingleBlockCombineCfg(
        {
            "(set (reg:DF 32 $f0) (plus:DF (mult:DF (reg:DF 44 $f12) (reg:DF 46 $f14)) "
            "(reg:DF 34 $f2))) "
            "(expr_list:REG_DEAD (reg:DF 34 $f2) (expr_list:REG_DEAD (reg:DF 46 $f14) "
            "(expr_list:REG_DEAD (reg:DF 44 $f12) (nil))))",
            "(use (reg:DF 32 $f0)) (expr_list:REG_DEAD (reg:DF 32 $f0) (nil))",
        },
        /*max_regno=*/80);
    madd_d_cfg.sideband.basic_block_live_at_start[0] = {34, 44, 46};
    const StageStepOutput base =
        verify_all_cp_alternatives(madd_d_cfg, mips4_sf_o2, "mips4_single_float_madd_d");
    for (const ChoicePoint& cp : base.choice_points) {
      EXPECT_EQ(cp.debug_label.find("fmadd_split"), std::string::npos)
          << "Unexpected unrecognizable DF fmadd_split CP: " << cp.debug_label;
    }
    ExpectStageAndGranularRightInverse(madd_d_cfg, mips4_sf_o2, "mips4_single_float_madd_d",
                                       /*expect_expand=*/false);
  }
}

TEST_F(InvertTryCombineTest, RequireBothDispatchModesGatesFullModeMismatchAndBlamesBlock) {
  const CompilationProfile mips1_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  // Diamond CFG in `Im(kGranularPass) \ Im(kGccCombineInstructions)`:
  // Multi-set cross-block pseudo `r72` (`reg_n_sets[72] == 2`, not live at
  // entry Block 0) is assigned `a0 & 0xff` in Block 1 and `a1 & 0xff` in Block 2.
  // Under `kGranularPass` (which omits `combine.c:724-732`
  // `set_nonzero_bits_and_sign_copies`), `reg_nonzero_bits[72]` is unknown in
  // Block 3 so `(r73 = r72 & 0xff; v0 = r73 + a2)` stays uncombined. Under
  // `kGccCombineInstructions`, the pre-pass scan ORs both arms to
  // `reg_nonzero_bits[72] == 0xff`, stripping `& 0xff` and folding `v0 = r72 + a2`
  // in Block 3.
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kCombine;
  cfg.sideband.max_regno = 80;
  cfg.sideband.reg_n_sets[72] = 2;
  cfg.sideband.reg_n_sets[73] = 1;
  cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6};
  cfg.sideband.basic_block_live_at_start[1] = {4, 6};
  cfg.sideband.basic_block_live_at_start[2] = {5, 6};
  cfg.sideband.basic_block_live_at_start[3] = {6, 72};
  cfg.rpo_blocks.resize(4);
  cfg.rpo_blocks[0].id = 0;
  cfg.rpo_blocks[0].successors = {2, 1};
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (pc) (if_then_else (eq:SI (reg:SI 6 a2) (const_int 0)) (label_ref L0) (pc)))");
  cfg.rpo_blocks[1].id = 1;
  cfg.rpo_blocks[1].predecessors = {0};
  cfg.rpo_blocks[1].successors = {3};
  cfg.rpo_blocks[1].has_trailing_barrier = true;
  cfg.rpo_blocks[1].AddPatternOnly(
      "(set (reg:SI 72) (and:SI (reg:SI 4 a0) (const_int 255))) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  cfg.rpo_blocks[1].AddPatternOnly("(set (pc) (label_ref L1))");
  cfg.rpo_blocks[2].id = 2;
  cfg.rpo_blocks[2].has_label = true;
  cfg.rpo_blocks[2].predecessors = {0};
  cfg.rpo_blocks[2].successors = {3};
  cfg.rpo_blocks[2].AddPatternOnly(
      "(set (reg:SI 72) (and:SI (reg:SI 5 a1) (const_int 255))) "
      "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
  cfg.rpo_blocks[3].id = 3;
  cfg.rpo_blocks[3].has_label = true;
  cfg.rpo_blocks[3].predecessors = {1, 2};
  cfg.rpo_blocks[3].AddPatternOnly(
      "(set (reg:SI 73) (and:SI (reg:SI 72) (const_int 255))) "
      "(expr_list:REG_DEAD (reg:SI 72) (nil))");
  cfg.rpo_blocks[3].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 73) (reg:SI 6 a2))) "
      "(expr_list:REG_DEAD (reg:SI 73) (expr_list:REG_DEAD (reg:SI 6 a2) (nil)))");
  cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:SI 2 v0))");

  // Adaptive default (`require_both_dispatch_modes = false`): accepts `kGranularPass` preimage.
  const StageStepOutput adaptive_step = InvertTryCombineWithChoices(
      cfg, mips1_o2, /*assignments=*/{}, /*guidance=*/{}, /*require_both_dispatch_modes=*/false);
  EXPECT_TRUE(adaptive_step.ok) << adaptive_step.conflict.reason;
  EXPECT_EQ(adaptive_step.cfg.pass, RtlPassKind::kFlow);

  // Strict dual-mode (`require_both_dispatch_modes = true`): rejects with block-3 witness
  // and still marks the fallback candidate CFG as `RtlPassKind::kFlow`.
  const StageStepOutput strict_step = InvertTryCombineWithChoices(
      cfg, mips1_o2, /*assignments=*/{}, /*guidance=*/{}, /*require_both_dispatch_modes=*/true);
  EXPECT_FALSE(strict_step.ok);
  EXPECT_EQ(strict_step.cfg.pass, RtlPassKind::kFlow);
  EXPECT_EQ(strict_step.conflict.failing_stage, PipelineStage::kStage7Combine);
  EXPECT_EQ(strict_step.conflict.blamed_blocks, (absl::btree_set<size_t>{3}));
}

TEST_F(InvertTryCombineTest,
       NonAdjacentDistributiveBitfieldDeadNoteOrderAndDisjointMemHoistPositiveAndNegative) {
  const CompilationProfile mips1_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  // 1. Disjoint same-base+const `MEM` hoisting in `ComputePreferredOrdersForBlock`
  //    (`sched.c:632-693` + `combine.c:917` `mem_last_set`):
  //    Positive: `[0] mem:SI ($fp+8) = a0`, `[1] r72 = mem:SI ($fp+12)`,
  //    `[2] r73 = and r72 65535 (REG_DEAD r72)` combines `[1]+[2]` into
  //    `lhu ($fp+14)` on replay; hoisting `[1]` ahead of the disjoint store
  //    `[0]` (`[1, 0, 2, ...]`) is dataflow-legal and blocks combining via
  //    `mem_last_set`.
  //    Negative: when `[0]` writes `mem:SI ($fp+12)` (aliasing `[1]`) or
  //    `mem:DF ($fp+8)` (overlapping `[12..15]`), NO illegal permutation
  //    hoisting `[1]` before `[0]` is emitted.
  auto make_mem_hoist_cfg = [](const std::string& store_insn) {
    RtlControlFlowGraph cfg = MakeSingleBlockCombineCfg(
        {
            store_insn,
            "(set (reg:SI 72) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 12))))",
            "(set (reg/i:SI 2 v0) (and:SI (reg:SI 72) (const_int 65535))) "
            "(expr_list:REG_DEAD (reg:SI 72) (nil))",
            "(use (reg/i:SI 2 v0))",
        },
        /*max_regno=*/80);
    cfg.sideband.basic_block_live_at_start[0] = {4, 30, 44};
    return cfg;
  };
  {
    const RtlControlFlowGraph pos_cfg = make_mem_hoist_cfg(
        "(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 8))) (reg:SI 4 a0)) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    const StageStepOutput step = InvertTryCombineWithChoices(pos_cfg, mips1_o2, {}, {});
    ASSERT_FALSE(step.ok);
    const auto it = step.conflict.preferred_block_insn_orders.find(0);
    ASSERT_NE(it, step.conflict.preferred_block_insn_orders.end());
    const std::vector<size_t> expected_hoist = {1, 0, 2, 3};
    EXPECT_NE(std::find(it->second.begin(), it->second.end(), expected_hoist), it->second.end());
  }
  {
    const RtlControlFlowGraph neg_alias_cfg = make_mem_hoist_cfg(
        "(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 12))) (reg:SI 4 a0)) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    const StageStepOutput step = InvertTryCombineWithChoices(neg_alias_cfg, mips1_o2, {}, {});
    ASSERT_FALSE(step.ok);
    const auto it = step.conflict.preferred_block_insn_orders.find(0);
    if (it != step.conflict.preferred_block_insn_orders.end()) {
      const std::vector<size_t> illegal_hoist = {1, 0, 2, 3};
      EXPECT_EQ(std::find(it->second.begin(), it->second.end(), illegal_hoist), it->second.end());
    }
  }
  {
    const RtlControlFlowGraph neg_wide_overlap_cfg = make_mem_hoist_cfg(
        "(set (mem:DF (plus:SI (reg:SI 30 $fp) (const_int 8))) (reg:DF 44 $f12)) "
        "(expr_list:REG_DEAD (reg:DF 44 $f12) (nil))");
    const StageStepOutput step =
        InvertTryCombineWithChoices(neg_wide_overlap_cfg, mips1_o2, {}, {});
    ASSERT_FALSE(step.ok);
    const auto it = step.conflict.preferred_block_insn_orders.find(0);
    if (it != step.conflict.preferred_block_insn_orders.end()) {
      const std::vector<size_t> illegal_hoist = {1, 0, 2, 3};
      EXPECT_EQ(std::find(it->second.begin(), it->second.end(), illegal_hoist), it->second.end());
    }
  }

  // 2. Non-adjacent `TryResolveDistributiveBitfieldPair` (`k + 1 < u`) and
  //    `CollectDistributiveHoistOrdersForBlock` (`k < def_y < u`):
  //    Positive A: when `def_y` (`r74 = a1 << 16`) precedes `M` (`r73 = r72 & 0xff`),
  //    and an independent insn separates `M` from `U` (`r75 = r73 | r74`),
  //    `InvertTryCombineWithChoices` resolves the non-adjacent distributive pair
  //    and passes live GCC replay.
  //    Positive B: when `def_y` is scheduled between `M` and `U`,
  //    `CollectDistributiveHoistOrdersForBlock` emits a permutation hoisting
  //    `def_y` ahead of `M`.
  //    Positive C (`ExtractDeadNoteOrderDiffForBlock`): reversing `REG_DEAD` note
  //    order on `U` (`[74, 73]` vs `[73, 74]`) causes `InvertTryCombineWithChoices`
  //    to populate `conflict.preferred_block_dead_note_orders[0][5] = {73, 74}`
  //    (whereas a pattern-level mismatch leaves `preferred_block_dead_note_orders`
  //    empty, negative).
  {
    auto make_non_adj_dist = [](const std::string& op_name, const std::string& u_dead_notes) {
      RtlControlFlowGraph cfg = MakeSingleBlockCombineCfg(
          {
              "(set (reg:SI 74) (ashift:SI (reg:SI 5 a1) (const_int 24))) "
              "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
              "(set (reg:SI 72) (zero_extend:SI (mem:HI (reg:SI 4 a0)))) "
              "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
              "(set (reg:SI 76) (plus:SI (reg:SI 6 a2) (const_int 7)))",
              "(set (reg:SI 73) (zero_extend:SI (subreg:QI (reg:SI 72) 0))) "
              "(expr_list:REG_DEAD (reg:SI 72) (nil))",
              "(set (mem:SI (reg:SI 6 a2)) (reg:SI 76)) "
              "(expr_list:REG_DEAD (reg:SI 76) (expr_list:REG_DEAD (reg:SI 6 a2) (nil)))",
              "(set (reg:SI 72) (" + op_name + ":SI (reg:SI 73) (reg:SI 74))) " + u_dead_notes,
              "(set (mem:SI (reg:SI 7 a3)) (reg:SI 72)) "
              "(expr_list:REG_DEAD (reg:SI 72) (expr_list:REG_DEAD (reg:SI 7 a3) (nil)))",
              "(set (reg/i:SI 2 v0) (const_int 0))",
              "(use (reg/i:SI 2 v0))",
          },
          /*max_regno=*/80);
      cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 7};
      return cfg;
    };
    for (const char* op_name : {"ior", "xor"}) {
      const RtlControlFlowGraph non_adj_dist = make_non_adj_dist(
          op_name, "(expr_list:REG_DEAD (reg:SI 74) (expr_list:REG_DEAD (reg:SI 73) (nil)))");
      const StageStepOutput step = InvertTryCombineWithChoices(non_adj_dist, mips1_o2, {}, {});
      ASSERT_TRUE(step.ok) << op_name << ": " << step.conflict.reason;
      ExpectStageAndGranularRightInverse(non_adj_dist, mips1_o2,
                                         absl::StrCat("non_adj_dist_bitfield_", op_name),
                                         /*expect_expand=*/true);
    }

    // Positive C: swapped `REG_DEAD` order on `U` (`[73, 74]`) triggers
    // `preferred_block_dead_note_orders[0][5] = {74, 73}`.
    const RtlControlFlowGraph swapped_dead_dist = make_non_adj_dist(
        "ior", "(expr_list:REG_DEAD (reg:SI 73) (expr_list:REG_DEAD (reg:SI 74) (nil)))");
    const StageStepOutput dead_step =
        InvertTryCombineWithChoices(swapped_dead_dist, mips1_o2, {}, {});
    ASSERT_FALSE(dead_step.ok);
    const auto dit = dead_step.conflict.preferred_block_dead_note_orders.find(0);
    ASSERT_NE(dit, dead_step.conflict.preferred_block_dead_note_orders.end());
    ASSERT_TRUE(dit->second.contains(5));
    EXPECT_EQ(dit->second.at(5), (std::vector<int>{74, 73}));
  }
  for (const char* op_name : {"ior", "xor"}) {
    RtlControlFlowGraph late_def_y = MakeSingleBlockCombineCfg(
        {
            "(set (reg:SI 72) (mem:SI (reg:SI 4 a0))) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
            "(set (reg:SI 73) (and:SI (reg:SI 72) (const_int 255))) "
            "(expr_list:REG_DEAD (reg:SI 72) (nil))",
            "(set (reg:SI 74) (ashift:SI (reg:SI 5 a1) (const_int 16))) "
            "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
            absl::StrCat("(set (reg:SI 75) (", op_name,
                         ":SI (reg:SI 73) (reg:SI 74))) "
                         "(expr_list:REG_DEAD (reg:SI 73) (expr_list:REG_DEAD (reg:SI 74) (nil)))"),
            "(set (reg/i:SI 2 v0) (reg:SI 75)) (expr_list:REG_DEAD (reg:SI 75) (nil))",
            "(use (reg/i:SI 2 v0))",
        },
        /*max_regno=*/80);
    late_def_y.sideband.basic_block_live_at_start[0] = {4, 5};
    const StageStepOutput step = InvertTryCombineWithChoices(late_def_y, mips1_o2, {}, {});
    ASSERT_FALSE(step.ok) << op_name;
    const auto it = step.conflict.preferred_block_insn_orders.find(0);
    ASSERT_NE(it, step.conflict.preferred_block_insn_orders.end()) << op_name;
    const std::vector<size_t> expected_hoist = {0, 2, 1, 3, 4, 5};
    EXPECT_NE(std::find(it->second.begin(), it->second.end(), expected_hoist), it->second.end())
        << op_name;
  }
  // Negative for `ExtractDeadNoteOrderDiffForBlock`: pattern mismatch yields
  // empty `preferred_block_dead_note_orders`.
  {
    const RtlControlFlowGraph pat_mismatch = make_mem_hoist_cfg(
        "(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 12))) (reg:SI 4 a0)) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    const StageStepOutput step = InvertTryCombineWithChoices(pat_mismatch, mips1_o2, {}, {});
    ASSERT_FALSE(step.ok);
    EXPECT_TRUE(step.conflict.preferred_block_dead_note_orders.empty());
  }
}

TEST_F(InvertTryCombineTest, CrossBlockNonzeroMaskWideningPositiveAndNegative) {
  const CompilationProfile mips1_o1{.optimize_level = 1, .c_flags = {"-O1", "-mips1"}};

  // Positive (`combine.c:528-544, 718-789, 3726-3730, 10580`): multi-set
  // cross-block pseudos `r77` and `r79` each set to `0` in a non-entry block
  // (`B1`, `B3`) and `(eq:SI ... 0)` in another (`B2`, `B4`) narrow
  // `reg_nonzero_bits` to `1` under `kGccCombineInstructions`, causing
  // `(ior r77 r79)` + `(ne r80 0)` in `B5` to collapse unless one `(set R 0)`
  // is pre-combine split via a fresh temp `T` into `(set R C_mask);
  // (set T (and R 0)) [REG_DEAD R]; (set R T) [REG_DEAD T]` (avoiding
  // `i3dest_killed` `(use R)` synthesis in non-entry blocks).
  auto build_diamond = [](bool use_zero_init, bool operands_die_at_ior = true) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kCombine;
    cfg.sideband.max_regno = 85;
    cfg.sideband.reg_n_sets[77] = 2;
    cfg.sideband.reg_n_sets[79] = 2;
    cfg.sideband.reg_n_sets[80] = 1;
    cfg.sideband.reg_n_sets[81] = 1;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6};
    cfg.sideband.basic_block_live_at_start[1] = {4, 5, 6};
    cfg.sideband.basic_block_live_at_start[2] = {4, 5, 6};
    cfg.sideband.basic_block_live_at_start[3] = {4, 6, 77};
    cfg.sideband.basic_block_live_at_start[4] = {6, 77};
    cfg.sideband.basic_block_live_at_start[5] = {77, 79};
    cfg.rpo_blocks.resize(6);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 5 a1))");
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].has_label = true;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].successors = {3, 2};
    cfg.rpo_blocks[1].AddPatternOnly(use_zero_init
                                         ? "(set (reg:SI 77) (const_int 0))"
                                         : "(set (reg:SI 77) (eq:SI (reg:SI 4 a0) (const_int 0)))");
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (pc) (if_then_else (ne:SI (reg:SI 4 a0) (const_int 0)) (label_ref L1) (pc)))");
    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].predecessors = {1};
    cfg.rpo_blocks[2].successors = {3};
    cfg.rpo_blocks[2].AddPatternOnly(
        "(set (reg:SI 77) (eq:SI (reg:SI 72) (const_int 0))) "
        "(expr_list:REG_DEAD (reg:SI 72) (nil))");
    cfg.rpo_blocks[3].id = 3;
    cfg.rpo_blocks[3].has_label = true;
    cfg.rpo_blocks[3].predecessors = {1, 2};
    cfg.rpo_blocks[3].successors = {5, 4};
    cfg.rpo_blocks[3].AddPatternOnly(use_zero_init
                                         ? "(set (reg:SI 79) (const_int 0))"
                                         : "(set (reg:SI 79) (eq:SI (reg:SI 6 a2) (const_int 0)))");
    cfg.rpo_blocks[3].AddPatternOnly(
        "(set (pc) (if_then_else (ne:SI (reg:SI 4 a0) (const_int 0)) (label_ref L2) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    cfg.rpo_blocks[4].id = 4;
    cfg.rpo_blocks[4].predecessors = {3};
    cfg.rpo_blocks[4].successors = {5};
    cfg.rpo_blocks[4].AddPatternOnly(
        "(set (reg:SI 79) (eq:SI (reg:SI 6 a2) (const_int 0))) "
        "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
    cfg.rpo_blocks[5].id = 5;
    cfg.rpo_blocks[5].has_label = true;
    cfg.rpo_blocks[5].predecessors = {3, 4};
    if (operands_die_at_ior) {
      cfg.rpo_blocks[5].AddPatternOnly(
          "(set (reg:SI 80) (ior:SI (reg:SI 77) (reg:SI 79))) "
          "(expr_list:REG_DEAD (reg:SI 77) (expr_list:REG_DEAD (reg:SI 79) (nil)))");
      cfg.rpo_blocks[5].AddPatternOnly(
          "(set (reg:SI 81) (ne:SI (reg:SI 80) (const_int 0))) "
          "(expr_list:REG_DEAD (reg:SI 80) (nil))");
      cfg.rpo_blocks[5].AddPatternOnly(
          "(set (reg/i:SI 2 v0) (ashift:SI (reg:SI 81) (const_int 1))) "
          "(expr_list:REG_DEAD (reg:SI 81) (nil))");
    } else {
      cfg.rpo_blocks[5].AddPatternOnly("(set (reg:SI 80) (ior:SI (reg:SI 77) (reg:SI 79)))");
      cfg.rpo_blocks[5].AddPatternOnly(
          "(set (reg:SI 81) (ne:SI (reg:SI 80) (const_int 0))) "
          "(expr_list:REG_DEAD (reg:SI 80) (nil))");
      cfg.rpo_blocks[5].AddPatternOnly(
          "(set (mem:SI (reg:SI 29 sp)) (reg:SI 77)) (expr_list:REG_DEAD (reg:SI 77) (nil))");
      cfg.rpo_blocks[5].AddPatternOnly(
          "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))) (reg:SI 79)) "
          "(expr_list:REG_DEAD (reg:SI 79) (nil))");
      cfg.rpo_blocks[5].AddPatternOnly(
          "(set (reg/i:SI 2 v0) (ashift:SI (reg:SI 81) (const_int 1))) "
          "(expr_list:REG_DEAD (reg:SI 81) (nil))");
    }
    cfg.rpo_blocks[5].AddPatternOnly("(use (reg/i:SI 2 v0))");
    return cfg;
  };

  {
    const RtlControlFlowGraph pos = build_diamond(/*use_zero_init=*/true);
    const StageStepOutput step = InvertTryCombineWithChoices(
        pos, mips1_o1, /*assignments=*/{}, /*guidance=*/{}, /*require_both_dispatch_modes=*/true);
    EXPECT_TRUE(step.ok) << step.conflict.reason << "\ncfg:\n" << step.cfg.FormatSummary();
    if (step.ok) {
      EXPECT_TRUE(combine_model::VerifyCombineReplay(step.cfg, pos, mips1_o1,
                                                     combine_model::DispatchMode::kGranularPass)
                      .exact_match);
      EXPECT_TRUE(combine_model::VerifyCombineReplay(
                      step.cfg, pos, mips1_o1, combine_model::DispatchMode::kGccCombineInstructions)
                      .exact_match);
      hooks->ApplyCompilationProfile(mips1_o1);
      const RightInverseResult gcc_res = verifier->VerifyCombineStageRightInverse(pos, step.cfg);
      EXPECT_TRUE(gcc_res.matches) << gcc_res.diff_detail;
    }
  }
  // Positive 2 (Strategy 2): even when neither arm defines `(const_int 0)`,
  // dying operands at `B5[0]` (including `>= 2` notes verifying exact
  // `distribute_notes` reversal parity in 2-insn form) are soundly resolved by
  // the in-block dying consumer split (`combine.c:718-789, 2196-2204, 2302-2306`).
  {
    const RtlControlFlowGraph pos2 =
        build_diamond(/*use_zero_init=*/false, /*operands_die_at_ior=*/true);
    const StageStepOutput step = InvertTryCombineWithChoices(
        pos2, mips1_o1, /*assignments=*/{}, /*guidance=*/{}, /*require_both_dispatch_modes=*/true);
    EXPECT_TRUE(step.ok) << step.conflict.reason << "\ncfg:\n" << step.cfg.FormatSummary();
    if (step.ok) {
      EXPECT_TRUE(combine_model::VerifyCombineReplay(step.cfg, pos2, mips1_o1,
                                                     combine_model::DispatchMode::kGranularPass)
                      .exact_match);
      EXPECT_TRUE(
          combine_model::VerifyCombineReplay(step.cfg, pos2, mips1_o1,
                                             combine_model::DispatchMode::kGccCombineInstructions)
              .exact_match);
      hooks->ApplyCompilationProfile(mips1_o1);
      const RightInverseResult gcc_res = verifier->VerifyCombineStageRightInverse(pos2, step.cfg);
      EXPECT_TRUE(gcc_res.matches) << gcc_res.diff_detail;
    }
  }
  // Positive 3 (2-insn Strategy 2 with `>= 2` notes on `s1_notes`: `REG_DEAD`
  // + `REG_EQUAL` constant, proving `s1_notes` pre-reversal replays exact order).
  {
    RtlControlFlowGraph pos3 = build_diamond(/*use_zero_init=*/false, /*operands_die_at_ior=*/true);
    pos3.rpo_blocks[5].instructions[0] =
        "(set (reg:SI 80) (ior:SI (reg:SI 77) (reg:SI 79))) "
        "(expr_list:REG_DEAD (reg:SI 77) (expr_list:REG_DEAD (reg:SI 79) "
        "(expr_list:REG_EQUAL (const_int 1) (nil))))";
    pos3.rpo_blocks[5].SyncRtlInsnsFromInstructions();
    const StageStepOutput step = InvertTryCombineWithChoices(
        pos3, mips1_o1, /*assignments=*/{}, /*guidance=*/{}, /*require_both_dispatch_modes=*/true);
    EXPECT_TRUE(step.ok) << step.conflict.reason << "\ncfg:\n" << step.cfg.FormatSummary();
    if (step.ok) {
      EXPECT_TRUE(combine_model::VerifyCombineReplay(step.cfg, pos3, mips1_o1,
                                                     combine_model::DispatchMode::kGranularPass)
                      .exact_match);
      EXPECT_TRUE(
          combine_model::VerifyCombineReplay(step.cfg, pos3, mips1_o1,
                                             combine_model::DispatchMode::kGccCombineInstructions)
              .exact_match);
      hooks->ApplyCompilationProfile(mips1_o1);
      const RightInverseResult gcc_res = verifier->VerifyCombineStageRightInverse(pos3, step.cfg);
      EXPECT_TRUE(gcc_res.matches) << gcc_res.diff_detail;
    }
  }
  // Negative: when neither arm defines `(const_int 0)` AND `r77`/`r79` remain
  // live past `B5[0]`, neither Strategy 1 nor Strategy 2 applies.
  {
    const RtlControlFlowGraph neg =
        build_diamond(/*use_zero_init=*/false, /*operands_die_at_ior=*/false);
    const StageStepOutput step = InvertTryCombineWithChoices(
        neg, mips1_o1, /*assignments=*/{}, /*guidance=*/{}, /*require_both_dispatch_modes=*/true);
    EXPECT_FALSE(step.ok);
    EXPECT_EQ(step.conflict.blamed_blocks, (absl::btree_set<size_t>{5}));
  }
}

TEST_F(InvertTryCombineTest, NonIdempotentXorCancellationAcceptsDistinctSubregDestAndRejectsSelf) {
  const CompilationProfile mips2_o2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto build_cfg = [&](bool distinct_di_subreg_dest) {
    // Construct a 2-insn MIPS `combine` non-idempotent pair `(i2_pos, i3_pos)`:
    //   `i2`: `72 = plus(a0, 4)` (single-use pseudo dying at `i3`)
    //   `i3`: `73 = plus(72, 8)` — forward `combine` folds `(plus (plus a0 4) 8)`
    //   into `(plus a0 12)` unless broken by Step 4 XOR-cancellation on a later
    //   instruction `k > i3_pos` targeting `(subreg:SI (reg:DI D) 0)` (`D != 72`).
    std::vector<std::string> insns;
    if (distinct_di_subreg_dest) {
      insns.push_back("(set (reg:DI 74) (const_int 0))");
    }
    insns.push_back(
        "(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 4))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    insns.push_back(
        "(set (reg:SI 73) (plus:SI (reg:SI 72) (const_int 8))) "
        "(expr_list:REG_DEAD (reg:SI 72) (nil))");
    if (distinct_di_subreg_dest) {
      // `k > i3_pos`: distinct `(subreg:SI (reg:DI 74) 0)` (`D = 74 != 72`).
      insns.push_back(
          "(set (subreg:SI (reg:DI 74) 0) (reg:SI 6 a2)) "
          "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
      insns.push_back(
          "(set (mem:SI (reg:SI 29 sp)) (reg:SI 73)) "
          "(expr_list:REG_DEAD (reg:SI 73) (nil))");
      insns.push_back("(set (reg/i:DI 2 v0) (reg:DI 74)) (expr_list:REG_DEAD (reg:DI 74) (nil))");
    } else {
      // Negative (`k > i3_pos`): self-targeting `(subreg:SI (reg:DI 72) 0)`
      // (`D == x_reg == 72`), so Step 4 MUST skip it and emit NO XOR guard.
      insns.push_back(
          "(set (subreg:SI (reg:DI 72) 0) (reg:SI 6 a2)) "
          "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
      insns.push_back(
          "(set (mem:SI (reg:SI 29 sp)) (reg:SI 73)) "
          "(expr_list:REG_DEAD (reg:SI 73) (nil))");
      insns.push_back("(set (reg/i:DI 2 v0) (reg:DI 72)) (expr_list:REG_DEAD (reg:DI 72) (nil))");
    }
    insns.push_back("(use (reg/i:DI 2 v0)) (expr_list:REG_DEAD (reg/i:DI 2 v0) (nil))");
    RtlControlFlowGraph cfg = MakeSingleBlockCombineCfg(insns, /*max_regno=*/80);
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.basic_block_live_at_start[0] = {4, 6, 29};
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    return cfg;
  };

  // Positive: distinct `(subreg:SI (reg:DI 74) 0)` destination at `k > i3_pos`
  // (`74 != 72`) triggers Step 4 XOR-cancellation (emitting `(xor:SI ...)`
  // targeting `(subreg:SI (reg:DI 74) 0)`) and replays cleanly in both modes.
  {
    const RtlControlFlowGraph pos = build_cfg(/*distinct_di_subreg_dest=*/true);
    const StageStepOutput step = InvertTryCombineWithChoices(
        pos, mips2_o2, /*assignments=*/{}, /*guidance=*/{}, /*require_both_dispatch_modes=*/true);
    EXPECT_TRUE(step.ok) << step.conflict.reason << "\ncfg:\n" << step.cfg.FormatSummary();
    if (step.ok) {
      const std::string summary = step.cfg.FormatSummary();
      EXPECT_NE(summary.find("(set (subreg:SI (reg:DI 74) 0) (xor:SI"), std::string::npos)
          << summary;
      EXPECT_TRUE(combine_model::VerifyCombineReplay(step.cfg, pos, mips2_o2,
                                                     combine_model::DispatchMode::kGranularPass)
                      .exact_match);
      EXPECT_TRUE(combine_model::VerifyCombineReplay(
                      step.cfg, pos, mips2_o2, combine_model::DispatchMode::kGccCombineInstructions)
                      .exact_match);
    }
  }

  // Negative/contrast: self-targeting `(subreg:SI (reg:DI 72) 0)` at `k > i3_pos`
  // (`D == x_reg`) must NOT be rewritten with an unsound XOR-cancellation pair.
  {
    const RtlControlFlowGraph neg = build_cfg(/*distinct_di_subreg_dest=*/false);
    const StageStepOutput step = InvertTryCombineWithChoices(
        neg, mips2_o2, /*assignments=*/{}, /*guidance=*/{}, /*require_both_dispatch_modes=*/true);
    EXPECT_FALSE(step.ok) << step.cfg.FormatSummary();
    EXPECT_EQ(step.cfg.FormatSummary().find("(xor:SI"), std::string::npos)
        << step.cfg.FormatSummary();
  }
}

TEST_F(InvertTryCombineTest, CrossBlockDyingConsumerSplitClearsSignBitCopies) {
  const CompilationProfile mips2_o2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto build_two_block = [&](bool r_dies_at_shift) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kCombine;
    cfg.sideband.max_regno = 90;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29};
    cfg.sideband.basic_block_live_at_start[1] = {5, 29, 72};
    cfg.sideband.reg_n_sets[72] = 1;
    cfg.sideband.reg_n_sets[73] = 1;
    cfg.sideband.reg_n_sets[74] = 1;

    cfg.rpo_blocks.resize(2);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 72) (sign_extend:SI (mem:HI (reg:SI 4 a0)))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");

    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].has_label = true;
    cfg.rpo_blocks[1].predecessors = {0};
    if (r_dies_at_shift) {
      cfg.rpo_blocks[1].AddPatternOnly(
          "(set (reg:SI 73) (ashift:SI (reg:SI 72) (const_int 16))) "
          "(expr_list:REG_DEAD (reg:SI 72) (nil))");
      cfg.rpo_blocks[1].AddPatternOnly(
          "(set (reg:SI 74) (ashiftrt:SI (reg:SI 73) (const_int 16))) "
          "(expr_list:REG_DEAD (reg:SI 73) (nil))");
      cfg.rpo_blocks[1].AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 74) (reg:SI 5 a1))) "
          "(expr_list:REG_DEAD (reg:SI 74) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))");
      cfg.rpo_blocks[1].AddPatternOnly("(use (reg/i:SI 2 v0))");
    } else {
      // Negative: `reg 72` is still live past the `ashift` consumer, so the
      // in-place `(set 72 (ashift 72 16))` split is illegal and must NOT fire.
      cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 73) (ashift:SI (reg:SI 72) (const_int 16)))");
      cfg.rpo_blocks[1].AddPatternOnly(
          "(set (reg:SI 74) (ashiftrt:SI (reg:SI 73) (const_int 16))) "
          "(expr_list:REG_DEAD (reg:SI 73) (nil))");
      cfg.rpo_blocks[1].AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 74) (reg:SI 72))) "
          "(expr_list:REG_DEAD (reg:SI 74) (expr_list:REG_DEAD (reg:SI 72) (nil)))");
      cfg.rpo_blocks[1].AddPatternOnly("(use (reg/i:SI 2 v0))");
    }
    return cfg;
  };

  // Positive: cross-block single-set `(sign_extend:SI (mem:HI ...))` feeding a
  // dying `(ashift 16); (ashiftrt 16)` chain in B1 is resolved by Strategy 2
  // (`(set 72 (ashift 72 16)); (set 73 72) [REG_DEAD 72]`) and replays cleanly
  // in both `combine_model` modes and real GCC `combine_instructions`.
  {
    const RtlControlFlowGraph pos = build_two_block(/*r_dies_at_shift=*/true);
    const StageStepOutput step = InvertTryCombineWithChoices(
        pos, mips2_o2, /*assignments=*/{}, /*guidance=*/{}, /*require_both_dispatch_modes=*/true);
    EXPECT_TRUE(step.ok) << step.conflict.reason << "\ncfg:\n" << step.cfg.FormatSummary();
    if (step.ok) {
      EXPECT_TRUE(combine_model::VerifyCombineReplay(step.cfg, pos, mips2_o2,
                                                     combine_model::DispatchMode::kGranularPass)
                      .exact_match);
      EXPECT_TRUE(combine_model::VerifyCombineReplay(
                      step.cfg, pos, mips2_o2, combine_model::DispatchMode::kGccCombineInstructions)
                      .exact_match);
      hooks->ApplyCompilationProfile(mips2_o2);
      const RightInverseResult gcc_res = verifier->VerifyCombineStageRightInverse(pos, step.cfg);
      EXPECT_TRUE(gcc_res.matches) << gcc_res.diff_detail;
    }
  }

  // Positive 2 (3-insn form with `>= 2` notes on dying consumer: `REG_DEAD` +
  // constant `REG_EQUAL`, proving `distribute_notes` single-reversal parity on
  // `s1_notes`).
  {
    RtlControlFlowGraph pos_multi = build_two_block(/*r_dies_at_shift=*/true);
    pos_multi.rpo_blocks[1].instructions[0] =
        "(set (reg:SI 73) (ashift:SI (reg:SI 72) (const_int 16))) "
        "(expr_list:REG_DEAD (reg:SI 72) (expr_list:REG_EQUAL (const_int 65536) (nil)))";
    pos_multi.rpo_blocks[1].SyncRtlInsnsFromInstructions();
    const StageStepOutput step =
        InvertTryCombineWithChoices(pos_multi, mips2_o2, /*assignments=*/{}, /*guidance=*/{},
                                    /*require_both_dispatch_modes=*/true);
    EXPECT_TRUE(step.ok) << step.conflict.reason << "\ncfg:\n" << step.cfg.FormatSummary();
    if (step.ok) {
      EXPECT_TRUE(combine_model::VerifyCombineReplay(step.cfg, pos_multi, mips2_o2,
                                                     combine_model::DispatchMode::kGranularPass)
                      .exact_match);
      EXPECT_TRUE(
          combine_model::VerifyCombineReplay(step.cfg, pos_multi, mips2_o2,
                                             combine_model::DispatchMode::kGccCombineInstructions)
              .exact_match);
      hooks->ApplyCompilationProfile(mips2_o2);
      const RightInverseResult gcc_res =
          verifier->VerifyCombineStageRightInverse(pos_multi, step.cfg);
      EXPECT_TRUE(gcc_res.matches) << gcc_res.diff_detail;
    }
  }

  // Positive 3 (64-bit `-mips3` `DImode` dying shift): mirrors
  // `config/mips/mips.md:3896-3910, 4121-4135, 4347-4361` where `DImode` shift
  // instructions require an `SImode` shift-count temporary register.
  {
    const CompilationProfile mips3_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips3"}};
    RtlControlFlowGraph pos_di;
    pos_di.pass = RtlPassKind::kCombine;
    pos_di.sideband.max_regno = 90;
    pos_di.sideband.is_leaf_function = true;
    pos_di.sideband.basic_block_live_at_start[0] = {4, 5, 29};
    pos_di.sideband.basic_block_live_at_start[1] = {5, 29, 72};
    pos_di.sideband.reg_n_sets[72] = 1;
    pos_di.sideband.reg_n_sets[73] = 1;
    pos_di.sideband.reg_n_sets[74] = 1;
    pos_di.rpo_blocks.resize(2);
    pos_di.rpo_blocks[0].id = 0;
    pos_di.rpo_blocks[0].successors = {1};
    pos_di.rpo_blocks[0].AddPatternOnly(
        "(set (reg:DI 72) (ashiftrt:DI (reg:DI 4 a0) (const_int 48))) "
        "(expr_list:REG_DEAD (reg:DI 4 a0) (nil))");
    pos_di.rpo_blocks[1].id = 1;
    pos_di.rpo_blocks[1].has_label = true;
    pos_di.rpo_blocks[1].predecessors = {0};
    pos_di.rpo_blocks[1].AddPatternOnly(
        "(set (reg:DI 73) (ashiftrt:DI (reg:DI 72) (const_int 16))) "
        "(expr_list:REG_DEAD (reg:DI 72) (nil))");
    pos_di.rpo_blocks[1].AddPatternOnly(
        "(set (reg:DI 74) (abs:DI (reg:DI 73))) "
        "(expr_list:REG_DEAD (reg:DI 73) (nil))");
    pos_di.rpo_blocks[1].AddPatternOnly(
        "(set (reg/i:DI 2 v0) (neg:DI (reg:DI 74))) "
        "(expr_list:REG_DEAD (reg:DI 74) (nil))");
    pos_di.rpo_blocks[1].AddPatternOnly("(use (reg/i:DI 2 v0))");

    const StageStepOutput step =
        InvertTryCombineWithChoices(pos_di, mips3_o2, /*assignments=*/{}, /*guidance=*/{},
                                    /*require_both_dispatch_modes=*/true);
    EXPECT_TRUE(step.ok) << step.conflict.reason << "\ncfg:\n" << step.cfg.FormatSummary();
    if (step.ok) {
      // Confirm the hoisted shift-count temp uses `SImode`, not `DImode`.
      EXPECT_NE(step.cfg.FormatSummary().find("(set (reg:SI 90) (const_int 16))"),
                std::string::npos)
          << step.cfg.FormatSummary();
      EXPECT_TRUE(combine_model::VerifyCombineReplay(step.cfg, pos_di, mips3_o2,
                                                     combine_model::DispatchMode::kGranularPass)
                      .exact_match);
      EXPECT_TRUE(
          combine_model::VerifyCombineReplay(step.cfg, pos_di, mips3_o2,
                                             combine_model::DispatchMode::kGccCombineInstructions)
              .exact_match);
      hooks->ApplyCompilationProfile(mips3_o2);
      const RightInverseResult gcc_res = verifier->VerifyCombineStageRightInverse(pos_di, step.cfg);
      EXPECT_TRUE(gcc_res.matches) << gcc_res.diff_detail;
    }
  }

  // Negative: when `reg 72` does NOT die at the shift consumer, Strategy 2
  // must NOT clobber `reg 72`.
  {
    const RtlControlFlowGraph neg = build_two_block(/*r_dies_at_shift=*/false);
    const StageStepOutput step = InvertTryCombineWithChoices(
        neg, mips2_o2, /*assignments=*/{}, /*guidance=*/{}, /*require_both_dispatch_modes=*/true);
    EXPECT_FALSE(step.ok) << step.cfg.FormatSummary();
  }
}

TEST_F(InvertTryCombineTest, EmitsOrderGuidanceForNonAliasingMemLoadsAndCallCrossingPseudos) {
  const CompilationProfile mips1_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  // Positive 1 (`combine.c:917` + `sched.c:775-778`): 3-insn narrow sign-extend
  // (`i1: mem(symbol_ref "g_src")`, `i2: ashift`, `i3: ashiftrt`) preceded by a
  // non-aliasing distinct-symbol store (`__other_sink`). Stage 7 emits order
  // guidance hoisting `i1` ahead of the store (or sinking the store between
  // `i1` and `i3`) so `mem_last_set` blocks re-combining `i1` into `i3`.
  {
    RtlControlFlowGraph cfg = MakeSingleBlockCombineCfg(
        {
            "(set (mem:SI (symbol_ref:SI (\"__other_sink\"))) (reg:SI 5 a1)) "
            "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
            "(set (reg:QI 72) (mem:QI (symbol_ref:SI (\"g_src\"))))",
            "(set (reg:SI 74) (ashift:SI (subreg:SI (reg:QI 72) 0) (const_int 24))) "
            "(expr_list:REG_DEAD (reg:QI 72) (nil))",
            "(set (reg/i:SI 2 v0) (ashiftrt:SI (reg:SI 74) (const_int 24))) "
            "(expr_list:REG_DEAD (reg:SI 74) (nil))",
            "(use (reg/i:SI 2 v0))",
        },
        /*max_regno=*/80);
    cfg.sideband.basic_block_live_at_start[0] = {5, 29};
    const StageStepOutput step = InvertTryCombineWithChoices(
        cfg, mips1_o2, /*assignments=*/{}, /*guidance=*/{}, /*require_both_dispatch_modes=*/true);
    EXPECT_FALSE(step.ok);
    ASSERT_TRUE(step.conflict.preferred_block_insn_orders.contains(0));
    EXPECT_FALSE(step.conflict.preferred_block_insn_orders.at(0).empty());
    // Every emitted permutation must separate store(0) between load(1) and ashiftrt(3).
    bool saw_separated = false;
    for (const std::vector<size_t>& perm : step.conflict.preferred_block_insn_orders.at(0)) {
      const size_t pos_store =
          static_cast<size_t>(std::find(perm.begin(), perm.end(), 0u) - perm.begin());
      const size_t pos_load =
          static_cast<size_t>(std::find(perm.begin(), perm.end(), 1u) - perm.begin());
      const size_t pos_ashiftrt =
          static_cast<size_t>(std::find(perm.begin(), perm.end(), 3u) - perm.begin());
      if (pos_load < pos_store && pos_store < pos_ashiftrt) {
        saw_separated = true;
      }
    }
    EXPECT_TRUE(saw_separated);
  }

  // Positive 2 (`combine.c:917` + `sched.c:828-863`): `mem/s/u:QI` (`RTX_UNCHANGING_P`)
  // load + `zero_extend` preceded by a non-unchanging scalar store emits valid
  // order guidance separating them.
  {
    RtlControlFlowGraph cfg = MakeSingleBlockCombineCfg(
        {
            "(set (mem:SI (symbol_ref:SI (\"__other_sink\"))) (reg:SI 5 a1)) "
            "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
            "(set (reg:QI 72) (mem/s/u:QI (plus:SI (reg:SI 4 a0) (const_int 1)))) "
            "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
            "(set (reg/i:SI 2 v0) (zero_extend:SI (reg:QI 72))) "
            "(expr_list:REG_DEAD (reg:QI 72) (nil))",
            "(use (reg/i:SI 2 v0))",
        },
        /*max_regno=*/80);
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29};
    const StageStepOutput step = InvertTryCombineWithChoices(
        cfg, mips1_o2, /*assignments=*/{}, /*guidance=*/{}, /*require_both_dispatch_modes=*/true);
    EXPECT_FALSE(step.ok);
    ASSERT_TRUE(step.conflict.preferred_block_insn_orders.contains(0));
    EXPECT_FALSE(step.conflict.preferred_block_insn_orders.at(0).empty());
  }

  // Positive 3 (`combine.c:929` + `sched.c:2222-2258`): pure pseudo ALU pair
  // `(plus 83 5)` -> `(plus 85 27)` immediately after a `CALL_INSN` emits order
  // guidance hoisting the pure pseudo producer ahead of the `CALL_INSN` so
  // `INSN_CUID(i2) < last_call_cuid` blocks re-combination.
  {
    RtlControlFlowGraph cfg = MakeSingleBlockCombineCfg(
        {
            "(set (reg:SI 83) (mem:SI (symbol_ref:SI (\"__in_val\"))))",
            "(parallel[ (call (mem:QI (symbol_ref:SI (\"__void_fn\"))) (const_int 0)) "
            "(clobber (reg:SI 31 ra)) ] )",
            "(set (reg:SI 85) (plus:SI (reg:SI 83) (const_int 5)))",
            "(set (reg:SI 86) (plus:SI (reg:SI 85) (const_int 27))) "
            "(expr_list:REG_DEAD (reg:SI 85) (nil))",
            "(set (reg/i:SI 2 v0) (xor:SI (reg:SI 86) (reg:SI 83))) "
            "(expr_list:REG_DEAD (reg:SI 86) (expr_list:REG_DEAD (reg:SI 83) (nil)))",
            "(use (reg/i:SI 2 v0))",
        },
        /*max_regno=*/90);
    cfg.rpo_blocks[0].rtl_insns[1].has_explicit_call_fusage = true;
    cfg.sideband.basic_block_live_at_start[0] = {29};
    const StageStepOutput step = InvertTryCombineWithChoices(
        cfg, mips1_o2, /*assignments=*/{}, /*guidance=*/{}, /*require_both_dispatch_modes=*/true);
    EXPECT_FALSE(step.ok);
    ASSERT_TRUE(step.conflict.preferred_block_insn_orders.contains(0));
    bool hoisted_before_call = false;
    for (const std::vector<size_t>& perm : step.conflict.preferred_block_insn_orders.at(0)) {
      const size_t pos_call =
          static_cast<size_t>(std::find(perm.begin(), perm.end(), 1u) - perm.begin());
      const size_t pos_prod =
          static_cast<size_t>(std::find(perm.begin(), perm.end(), 2u) - perm.begin());
      if (pos_prod < pos_call) {
        hoisted_before_call = true;
      }
    }
    EXPECT_TRUE(hoisted_before_call);
  }

  // Positive 4 (`combine.c:917` + `sched.c:621-628, 762-778`): `LO_SUM` address
  // unwraps operand 1 before `CONST`, disambiguating `__other_sink + 4` from
  // `g_src` and emitting order guidance separating them.
  {
    RtlControlFlowGraph lo_sum_cfg = MakeSingleBlockCombineCfg(
        {
            "(set (mem:SI (lo_sum:SI (reg:SI 70) "
            "(const:SI (plus:SI (symbol_ref:SI (\"__other_sink\")) (const_int 4))))) "
            "(reg:SI 5 a1)) "
            "(expr_list:REG_DEAD (reg:SI 70) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
            "(set (reg:QI 72) (mem:QI (symbol_ref:SI (\"g_src\"))))",
            "(set (reg:SI 74) (ashift:SI (subreg:SI (reg:QI 72) 0) (const_int 24))) "
            "(expr_list:REG_DEAD (reg:QI 72) (nil))",
            "(set (reg/i:SI 2 v0) (ashiftrt:SI (reg:SI 74) (const_int 24))) "
            "(expr_list:REG_DEAD (reg:SI 74) (nil))",
            "(use (reg/i:SI 2 v0))",
        },
        /*max_regno=*/80);
    lo_sum_cfg.sideband.basic_block_live_at_start[0] = {5, 29, 70};
    const StageStepOutput step =
        InvertTryCombineWithChoices(lo_sum_cfg, mips1_o2, /*assignments=*/{}, /*guidance=*/{},
                                    /*require_both_dispatch_modes=*/true);
    EXPECT_FALSE(step.ok);
    ASSERT_TRUE(step.conflict.preferred_block_insn_orders.contains(0));
    EXPECT_FALSE(step.conflict.preferred_block_insn_orders.at(0).empty());
  }

  // Negative 1 & 2: when the earlier store aliases the SAME symbol (`g_same`),
  // Stage 7 MUST NOT emit an illegal permutation moving the load past the
  // aliasing store; and when an ALU producer reads a hard register (`$s0`),
  // Stage 7 MUST NOT hoist it across a `CALL_INSN` (`sched.c:2223-2234`).
  {
    RtlControlFlowGraph same_sym = MakeSingleBlockCombineCfg(
        {
            "(set (mem:QI (symbol_ref:SI (\"g_same\"))) (reg:QI 5 a1)) "
            "(expr_list:REG_DEAD (reg:QI 5 a1) (nil))",
            "(set (reg:QI 72) (mem:QI (symbol_ref:SI (\"g_same\"))))",
            "(set (reg:SI 74) (ashift:SI (subreg:SI (reg:QI 72) 0) (const_int 24))) "
            "(expr_list:REG_DEAD (reg:QI 72) (nil))",
            "(set (reg/i:SI 2 v0) (ashiftrt:SI (reg:SI 74) (const_int 24))) "
            "(expr_list:REG_DEAD (reg:SI 74) (nil))",
            "(use (reg/i:SI 2 v0))",
        },
        /*max_regno=*/80);
    same_sym.sideband.basic_block_live_at_start[0] = {5, 29};
    const StageStepOutput sym_step =
        InvertTryCombineWithChoices(same_sym, mips1_o2, /*assignments=*/{}, /*guidance=*/{},
                                    /*require_both_dispatch_modes=*/true);
    EXPECT_FALSE(sym_step.ok);
    EXPECT_FALSE(sym_step.conflict.preferred_block_insn_orders.contains(0));

    RtlControlFlowGraph hard_after_call = MakeSingleBlockCombineCfg(
        {
            "(parallel[ (call (mem:QI (symbol_ref:SI (\"__void_fn\"))) (const_int 0)) "
            "(clobber (reg:SI 31 ra)) ] )",
            "(set (reg:SI 85) (plus:SI (reg:SI 16 s0) (const_int 5)))",
            "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 85) (const_int 27))) "
            "(expr_list:REG_DEAD (reg:SI 85) (nil))",
            "(use (reg/i:SI 2 v0))",
        },
        /*max_regno=*/90);
    hard_after_call.rpo_blocks[0].rtl_insns[0].has_explicit_call_fusage = true;
    hard_after_call.sideband.basic_block_live_at_start[0] = {16, 29};
    const StageStepOutput call_step =
        InvertTryCombineWithChoices(hard_after_call, mips1_o2, /*assignments=*/{}, /*guidance=*/{},
                                    /*require_both_dispatch_modes=*/true);
    EXPECT_FALSE(call_step.ok);
    EXPECT_FALSE(call_step.conflict.preferred_block_insn_orders.contains(0));
  }

  // Negative 3 (`sched.c:2246`): a pure pseudo ALU insn defining/clobbering an
  // indirect `CALL_INSN`'s target pseudo (`reg 85`) MUST NOT be hoisted across
  // the `CALL_INSN`, whereas writing an unrelated pseudo (`reg 87`) CAN hoist.
  {
    auto build_indirect_call = [&](int dest_reg) {
      RtlControlFlowGraph cfg = MakeSingleBlockCombineCfg(
          {
              "(set (reg:SI 85) (mem:SI (symbol_ref:SI (\"__fn_ptr\"))))",
              "(set (reg:SI 83) (mem:SI (symbol_ref:SI (\"__in_val\"))))",
              "(parallel[ (call (mem:QI (reg:SI 85)) (const_int 0)) "
              "(clobber (reg:SI 31 ra)) ] )",
              absl::StrCat("(set (reg:SI ", dest_reg, ") (plus:SI (reg:SI 83) (const_int 5)))"),
              absl::StrCat("(set (reg:SI 86) (plus:SI (reg:SI ", dest_reg,
                           ") (const_int 27))) (expr_list:REG_DEAD (reg:SI ", dest_reg, ") (nil))"),
              "(set (reg/i:SI 2 v0) (xor:SI (reg:SI 86) (reg:SI 83))) "
              "(expr_list:REG_DEAD (reg:SI 86) (expr_list:REG_DEAD (reg:SI 83) (nil)))",
              "(use (reg/i:SI 2 v0))",
          },
          /*max_regno=*/90, /*pointer_regnos=*/{85});
      cfg.rpo_blocks[0].rtl_insns[2].has_explicit_call_fusage = true;
      cfg.sideband.basic_block_live_at_start[0] = {29};
      return cfg;
    };
    const StageStepOutput clobber_target =
        InvertTryCombineWithChoices(build_indirect_call(/*dest_reg=*/85), mips1_o2,
                                    /*assignments=*/{}, /*guidance=*/{},
                                    /*require_both_dispatch_modes=*/true);
    EXPECT_FALSE(clobber_target.ok);
    EXPECT_FALSE(clobber_target.conflict.preferred_block_insn_orders.contains(0));

    const StageStepOutput distinct_pseudo =
        InvertTryCombineWithChoices(build_indirect_call(/*dest_reg=*/87), mips1_o2,
                                    /*assignments=*/{}, /*guidance=*/{},
                                    /*require_both_dispatch_modes=*/true);
    EXPECT_FALSE(distinct_pseudo.ok);
    ASSERT_TRUE(distinct_pseudo.conflict.preferred_block_insn_orders.contains(0))
        << distinct_pseudo.conflict.reason;
    EXPECT_FALSE(distinct_pseudo.conflict.preferred_block_insn_orders.at(0).empty());
  }

  // Negative 4 (`sched.c:807-812, 1911`): a `mem/v` volatile load MUST NOT be
  // hoisted/reordered across an earlier `mem/v` volatile load (`read_dependence`),
  // whereas a non-volatile earlier load permits the reorder.
  {
    auto build_vol_reads = [&](bool first_volatile) {
      RtlControlFlowGraph cfg = MakeSingleBlockCombineCfg(
          {
              "(set (reg:SI 73) (plus:SI (reg:SI 72) (const_int 5))) "
              "(expr_list:REG_DEAD (reg:SI 72) (nil))",
              "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 73) (const_int 27))) "
              "(expr_list:REG_DEAD (reg:SI 73) (nil))",
              first_volatile ? "(set (reg:SF 71) (mem/v:SF (symbol_ref:SI (\"g_mmio_a\"))))"
                             : "(set (reg:SF 71) (mem:SF (symbol_ref:SI (\"g_mmio_a\"))))",
              "(set (reg:SI 72) (mem/v:SI (symbol_ref:SI (\"g_mmio_b\"))))",
              "(use (reg/i:SI 2 v0))",
              "(use (reg:SF 71))",
              "(use (reg:SI 72))",
          },
          /*max_regno=*/80);
      cfg.sideband.basic_block_live_at_start[0] = {29, 72};
      return cfg;
    };
    const StageStepOutput both_vol = InvertTryCombineWithChoices(
        build_vol_reads(/*first_volatile=*/true), mips1_o2, /*assignments=*/{}, /*guidance=*/{},
        /*require_both_dispatch_modes=*/true);
    EXPECT_FALSE(both_vol.ok) << both_vol.cfg.FormatSummary();
    EXPECT_FALSE(both_vol.conflict.preferred_block_insn_orders.contains(0));

    const StageStepOutput one_vol = InvertTryCombineWithChoices(
        build_vol_reads(/*first_volatile=*/false), mips1_o2, /*assignments=*/{}, /*guidance=*/{},
        /*require_both_dispatch_modes=*/true);
    EXPECT_FALSE(one_vol.ok) << one_vol.cfg.FormatSummary();
    ASSERT_TRUE(one_vol.conflict.preferred_block_insn_orders.contains(0))
        << one_vol.conflict.reason;
    EXPECT_FALSE(one_vol.conflict.preferred_block_insn_orders.at(0).empty());
  }

  // Negative 5 (`sched.c:636-668`): a `(mem (reg argp))` load vs a
  // `(mem (symbol_ref ...))` store conflicts (NOT hoisted across the store),
  // whereas `(mem (reg sp))` vs the same symbol store disambiguates cleanly.
  // Also verifies `$argp` (`kArgPointerBaseKey = -2`) disambiguates disjoint
  // `$argp + off` pairs without colliding with hard register `$0`.
  {
    auto build_store_vs_load = [&](std::string_view store_addr_sexpr,
                                   std::string_view load_addr_sexpr) {
      RtlControlFlowGraph cfg = MakeSingleBlockCombineCfg(
          {
              absl::StrCat("(set (mem:SI ", store_addr_sexpr,
                           ") (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))"),
              absl::StrCat("(set (reg:QI 72) (mem:QI ", load_addr_sexpr, "))"),
              "(set (reg:SI 74) (ashift:SI (subreg:SI (reg:QI 72) 0) (const_int 24))) "
              "(expr_list:REG_DEAD (reg:QI 72) (nil))",
              "(set (reg/i:SI 2 v0) (ashiftrt:SI (reg:SI 74) (const_int 24))) "
              "(expr_list:REG_DEAD (reg:SI 74) (nil))",
              "(use (reg/i:SI 2 v0))",
          },
          /*max_regno=*/80);
      cfg.sideband.basic_block_live_at_start[0] = {5, 29};
      return cfg;
    };
    const StageStepOutput argp_vs_sym = InvertTryCombineWithChoices(
        build_store_vs_load("(symbol_ref:SI (\"__other_sink\"))", "(reg:SI 0 argp)"), mips1_o2,
        /*assignments=*/{}, /*guidance=*/{}, /*require_both_dispatch_modes=*/true);
    EXPECT_FALSE(argp_vs_sym.ok);
    EXPECT_FALSE(argp_vs_sym.conflict.preferred_block_insn_orders.contains(0));

    const StageStepOutput sp_vs_sym = InvertTryCombineWithChoices(
        build_store_vs_load("(symbol_ref:SI (\"__other_sink\"))", "(reg:SI 29 sp)"), mips1_o2,
        /*assignments=*/{}, /*guidance=*/{}, /*require_both_dispatch_modes=*/true);
    EXPECT_FALSE(sp_vs_sym.ok);
    ASSERT_TRUE(sp_vs_sym.conflict.preferred_block_insn_orders.contains(0));
    EXPECT_FALSE(sp_vs_sym.conflict.preferred_block_insn_orders.at(0).empty());

    const StageStepOutput argp_disjoint_off = InvertTryCombineWithChoices(
        build_store_vs_load("(plus:SI (reg:SI 0 argp) (const_int 4))", "(reg:SI 0 argp)"), mips1_o2,
        /*assignments=*/{}, /*guidance=*/{}, /*require_both_dispatch_modes=*/true);
    EXPECT_FALSE(argp_disjoint_off.ok);
    ASSERT_TRUE(argp_disjoint_off.conflict.preferred_block_insn_orders.contains(0));
    EXPECT_FALSE(argp_disjoint_off.conflict.preferred_block_insn_orders.at(0).empty());

    const StageStepOutput zero_vs_argp = InvertTryCombineWithChoices(
        build_store_vs_load("(plus:SI (reg:SI 0 $0) (const_int 4))", "(reg:SI 0 argp)"), mips1_o2,
        /*assignments=*/{}, /*guidance=*/{}, /*require_both_dispatch_modes=*/true);
    EXPECT_FALSE(zero_vs_argp.ok);
    EXPECT_FALSE(zero_vs_argp.conflict.preferred_block_insn_orders.contains(0));
  }

  // Negative 6 (`sched.c:1943-1971`): an `ASM_INPUT` barrier blocks reordering
  // non-aliasing memory accesses across it.
  {
    RtlControlFlowGraph asm_barrier = MakeSingleBlockCombineCfg(
        {
            "(set (mem:SI (symbol_ref:SI (\"__other_sink\"))) (reg:SI 5 a1)) "
            "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
            "(asm_input (\"# barrier\"))",
            "(set (reg:QI 72) (mem:QI (symbol_ref:SI (\"g_src\"))))",
            "(set (reg:SI 74) (ashift:SI (subreg:SI (reg:QI 72) 0) (const_int 24))) "
            "(expr_list:REG_DEAD (reg:QI 72) (nil))",
            "(set (reg/i:SI 2 v0) (ashiftrt:SI (reg:SI 74) (const_int 24))) "
            "(expr_list:REG_DEAD (reg:SI 74) (nil))",
            "(use (reg/i:SI 2 v0))",
        },
        /*max_regno=*/80);
    asm_barrier.sideband.basic_block_live_at_start[0] = {5, 29};
    const StageStepOutput asm_step =
        InvertTryCombineWithChoices(asm_barrier, mips1_o2, /*assignments=*/{}, /*guidance=*/{},
                                    /*require_both_dispatch_modes=*/true);
    EXPECT_FALSE(asm_step.ok);
    EXPECT_FALSE(asm_step.conflict.preferred_block_insn_orders.contains(0));
  }
}

TEST_F(InvertTryCombineTest, FixTruncReversedScratchUnusedSplitAndForwardOrderPositiveAndNegative) {
  // Mirrors `combine.c:2196-2278, 8445-8446` + `flow.c:1575-1584, 1921-1927`:
  // a `fix_truncdfsi2_internal` `PARALLEL` reading a dying hard register with
  // reversed `REG_UNUSED` `(scratch:DF)` before `(scratch:SI)` is split into
  // `(set (reg:DF t1) (reg:DF $f12))` + `fix:SI` with `REG_DEAD t1` followed
  // by forward-order `(REG_UNUSED (scratch:SI)) (REG_UNUSED (scratch:DF))`
  // (positive), whereas an already-forward-order `fix:SI` `PARALLEL` is not
  // split (negative).
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};

  auto run_fix_case = [&](bool reversed_unused_notes) {
    const std::string notes =
        reversed_unused_notes
            ? "(expr_list:REG_DEAD (reg:DF 44 $f12) (expr_list:REG_UNUSED (scratch:DF) "
              "(expr_list:REG_UNUSED (scratch:SI) (nil))))"
            : "(expr_list:REG_DEAD (reg:DF 44 $f12) (expr_list:REG_UNUSED (scratch:SI) "
              "(expr_list:REG_UNUSED (scratch:DF) (nil))))";
    RtlControlFlowGraph cfg = MakeSingleBlockCombineCfg(
        {
            "(parallel[ (set (reg/i:SI 2 v0) (fix:SI (reg:DF 44 $f12))) "
            "(clobber (scratch:SI)) (clobber (scratch:DF)) ] ) " +
                notes,
            "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))",
        },
        /*max_regno=*/75);
    cfg.sideband.basic_block_live_at_start[0] = {29, 31, 44, 45};
    return InvertTryCombineWithChoices(cfg, o1_prof, /*assignments=*/{});
  };

  // Positive: reversed `REG_UNUSED` triggers split and restores forward
  // `(REG_DEAD t1) -> (REG_UNUSED (scratch:SI)) -> (REG_UNUSED (scratch:DF))` order.
  const StageStepOutput pos = run_fix_case(/*reversed_unused_notes=*/true);
  ASSERT_TRUE(pos.ok) << pos.conflict.reason;
  ASSERT_EQ(pos.cfg.rpo_blocks[0].instructions.size(), 3u) << pos.cfg.FormatSummary();
  const std::string& i2 = pos.cfg.rpo_blocks[0].instructions[0];
  const std::string& i3 = pos.cfg.rpo_blocks[0].instructions[1];
  EXPECT_NE(i2.find("(reg:DF 44 $f12)) (expr_list:REG_DEAD (reg:DF 44 $f12) (nil))"),
            std::string::npos)
      << i2;
  EXPECT_NE(i3.find("(fix:SI (reg:DF 75))"), std::string::npos) << i3;
  EXPECT_NE(i3.find("(expr_list:REG_DEAD (reg:DF 75) (expr_list:REG_UNUSED (scratch:SI) "
                    "(expr_list:REG_UNUSED (scratch:DF) (nil))))"),
            std::string::npos)
      << i3;

  // Negative: forward-order `REG_UNUSED` does NOT trigger the reversed-order split.
  const StageStepOutput neg = run_fix_case(/*reversed_unused_notes=*/false);
  ASSERT_TRUE(neg.ok) << neg.conflict.reason;
  ASSERT_EQ(neg.cfg.rpo_blocks[0].instructions.size(), 2u) << neg.cfg.FormatSummary();
  EXPECT_NE(neg.cfg.rpo_blocks[0].instructions[0].find("(fix:SI (reg:DF 44 $f12))"),
            std::string::npos)
      << neg.cfg.rpo_blocks[0].instructions[0];

  // Positive 2 (`parallel_hard_dest_i3_subst_into_i2`, `combine.c:2134-2160`):
  // when reversed `REG_UNUSED (scratch:DF)(scratch:SI)` precedes `REG_DEAD` on
  // a hard-reg-dest `PARALLEL`, Stage 7 splits into `i2 = PARALLEL(set t1 ...)`
  // (with forward `REG_UNUSED`) + `i3 = (set (reg/i:SI 2 v0) t1)`.
  {
    RtlControlFlowGraph cfg = MakeSingleBlockCombineCfg(
        {
            "(parallel[ (set (reg/i:SI 2 v0) (fix:SI (reg:DF 44 $f12))) "
            "(clobber (scratch:SI)) (clobber (scratch:DF)) ] ) "
            "(expr_list:REG_UNUSED (scratch:DF) (expr_list:REG_UNUSED (scratch:SI) "
            "(expr_list:REG_DEAD (reg:DF 44 $f12) (nil))))",
            "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))",
        },
        /*max_regno=*/75);
    cfg.sideband.basic_block_live_at_start[0] = {29, 31, 44, 45};
    const StageStepOutput subst_pos = InvertTryCombineWithChoices(cfg, o1_prof, /*assignments=*/{});
    ASSERT_TRUE(subst_pos.ok) << subst_pos.conflict.reason;
    ASSERT_EQ(subst_pos.cfg.rpo_blocks[0].instructions.size(), 3u) << subst_pos.cfg.FormatSummary();
    EXPECT_NE(subst_pos.cfg.rpo_blocks[0].instructions[0].find("(set (reg:SI 75) (fix:SI"),
              std::string::npos)
        << subst_pos.cfg.rpo_blocks[0].instructions[0];
    EXPECT_NE(subst_pos.cfg.rpo_blocks[0].instructions[1].find("(set (reg/i:SI 2 v0) (reg:SI 75))"),
              std::string::npos)
        << subst_pos.cfg.rpo_blocks[0].instructions[1];
  }

  // Positive 3 (generalized reversed-scratch split for live-in pseudo source):
  {
    RtlControlFlowGraph cfg = MakeSingleBlockCombineCfg(
        {
            "(parallel[ (set (reg:SI 73) (fix:SI (reg:DF 72))) "
            "(clobber (scratch:SI)) (clobber (scratch:DF)) ] ) "
            "(expr_list:REG_DEAD (reg:DF 72) (expr_list:REG_UNUSED (scratch:DF) "
            "(expr_list:REG_UNUSED (scratch:SI) (nil))))",
            "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 73) (reg:SI 5 a1))) "
            "(expr_list:REG_DEAD (reg:SI 73) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
            "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))",
        },
        /*max_regno=*/75);
    cfg.sideband.basic_block_live_at_start[0] = {5, 29, 31, 72};
    const StageStepOutput pseudo_src_pos =
        InvertTryCombineWithChoices(cfg, o1_prof, /*assignments=*/{});
    ASSERT_TRUE(pseudo_src_pos.ok) << pseudo_src_pos.conflict.reason;
    ASSERT_EQ(pseudo_src_pos.cfg.rpo_blocks[0].instructions.size(), 4u)
        << pseudo_src_pos.cfg.FormatSummary();
    EXPECT_NE(pseudo_src_pos.cfg.rpo_blocks[0].instructions[1].find(
                  "(expr_list:REG_UNUSED (scratch:SI) (expr_list:REG_UNUSED (scratch:DF) (nil)))"),
              std::string::npos)
        << pseudo_src_pos.cfg.rpo_blocks[0].instructions[1];
  }

  // Negative 2 (`fix_trunc_mem_i3_subst_into_i2` flow-order guard): a `MEM`-dest
  // `fix:SI` `PARALLEL` with `flow.c` `[REG_DEAD, REG_UNUSED(fwd)]` order is
  // NOT split into `i2`/`i3`, whereas `[REG_UNUSED(fwd), REG_DEAD]` (`combine.c`
  // `i3_subst_into_i2` order) IS split.
  auto run_fix_mem_case = [&](bool flow_order_unused) {
    const std::string notes =
        flow_order_unused
            ? "(expr_list:REG_DEAD (reg:DF 44 $f12) (expr_list:REG_DEAD (reg:SI 4 a0) "
              "(expr_list:REG_UNUSED (scratch:SI) (expr_list:REG_UNUSED (scratch:DF) "
              "(nil)))))"
            : "(expr_list:REG_UNUSED (scratch:SI) (expr_list:REG_UNUSED (scratch:DF) "
              "(expr_list:REG_DEAD (reg:DF 44 $f12) (expr_list:REG_DEAD (reg:SI 4 a0) "
              "(nil)))))";
    RtlControlFlowGraph cfg = MakeSingleBlockCombineCfg(
        {
            "(parallel[ (set (mem:SI (reg:SI 4 a0)) (fix:SI (reg:DF 44 $f12))) "
            "(clobber (scratch:SI)) (clobber (scratch:DF)) ] ) " +
                notes,
            "(set (reg/i:SI 2 v0) (const_int 0))",
            "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))",
        },
        /*max_regno=*/75);
    cfg.sideband.basic_block_live_at_start[0] = {4, 29, 31, 44, 45};
    return InvertTryCombineWithChoices(cfg, o1_prof, /*assignments=*/{});
  };
  const StageStepOutput mem_neg = run_fix_mem_case(/*flow_order_unused=*/true);
  ASSERT_TRUE(mem_neg.ok) << mem_neg.conflict.reason;
  EXPECT_EQ(mem_neg.cfg.rpo_blocks[0].instructions.size(), 3u) << mem_neg.cfg.FormatSummary();
  const StageStepOutput mem_pos = run_fix_mem_case(/*flow_order_unused=*/false);
  ASSERT_TRUE(mem_pos.ok) << mem_pos.conflict.reason;
  EXPECT_EQ(mem_pos.cfg.rpo_blocks[0].instructions.size(), 4u) << mem_pos.cfg.FormatSummary();
}

TEST_F(InvertTryCombineTest, BranchZeroSccWithZeroInitMaterializesPhantomSpillPositiveAndNegative) {
  // Mirrors `combine.c:1994-2022, 2306` + `regclass.c:253, 931` +
  // `reload1.c:2331, 2352`: when `combine` folds 3 insns
  //   i1: (set r_zero (const_int 0))
  //   i2: (set t1 (lt r_zero X))
  //   i3: (set (pc) (if_then_else (eq t1 0) L1 (pc))) [REG_DEAD t1]
  // into `newi2pat = (set r_zero 0)` + `newpat = (if_then_else (le X 0) ...)`,
  // `t1` keeps `reg_n_refs[t1] = 2` (unreferenced `ST_REGS` -> 8-byte aligned
  // `alter_reg` slot) while `r_zero` keeps its pre-combine ref count.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  auto build_cfg = [](int frame_bytes, int r73_target_refs, bool add_phantom_spill_91,
                      bool add_intervening_independent_insn, bool escape_fp,
                      bool modify_r73_between) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kCombine;
    cfg.sideband.frame_size_bytes = frame_bytes;
    cfg.sideband.max_regno = add_phantom_spill_91 ? 92 : 76;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 30, 31};
    cfg.sideband.basic_block_live_at_start[1] = {73, 29, 31};
    cfg.sideband.basic_block_live_at_start[2] = {73, 29, 31};
    cfg.sideband.reg_n_refs[73] = r73_target_refs;
    cfg.sideband.reg_n_sets[73] = 1;
    cfg.sideband.reg_live_length[73] = 4;
    if (add_phantom_spill_91) {
      cfg.sideband.reg_n_refs[91] = 2;
      cfg.sideband.reg_live_length[91] = -1;
    }

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {2, 1};
    b0.AddPatternOnly("(set (reg:SI 73) (const_int 0))");
    if (add_intervening_independent_insn) {
      b0.AddPatternOnly("(set (reg:SI 74) (plus:SI (reg:SI 5 a1) (const_int 7)))");
      b0.AddPatternOnly(
          "(set (mem:SI (reg:SI 5 a1)) (reg:SI 74)) "
          "(expr_list:REG_DEAD (reg:SI 74) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))");
    }
    if (escape_fp) {
      b0.AddPatternOnly("(set (reg:SI 75) (reg:SI 30 fp))");
      b0.AddPatternOnly(
          "(set (mem:SI (reg:SI 75)) (const_int 1)) "
          "(expr_list:REG_DEAD (reg:SI 75) (nil))");
    }
    if (modify_r73_between) {
      b0.AddPatternOnly("(set (mem:SI (reg:SI 5 a1)) (reg:SI 73))");
      b0.AddPatternOnly(
          "(set (reg:SI 73) (mem:SI (reg:SI 5 a1))) "
          "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    }
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (le:SI (reg:SI 4 a0) (const_int 0)) (label_ref L0) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 73) (const_int 5)))");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0, 1};
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 73)) (expr_list:REG_DEAD (reg:SI 73) (nil))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");
    b2.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    return cfg;
  };

  // Positive 1: non-adjacent `r73 = 0` with `ref_deficit > 0` and 8 unaccessed
  // top frame bytes hoists `(set t1 (lt r73 a0))` right after `r73 = 0`, reduces
  // `frame_size_bytes` `8 -> 0`, and round-trips bit-for-bit through live GCC.
  {
    const RtlControlFlowGraph cfg =
        build_cfg(/*frame_bytes=*/8, /*r73_target_refs=*/6, /*add_phantom_spill_91=*/false,
                  /*add_intervening_independent_insn=*/true, /*escape_fp=*/false,
                  /*modify_r73_between=*/false);
    const StageStepOutput out = InvertTryCombineWithChoices(cfg, o2_prof, /*assignments=*/{});
    ASSERT_TRUE(out.ok) << out.conflict.reason;
    EXPECT_EQ(out.cfg.sideband.frame_size_bytes, 0);
    ASSERT_EQ(out.cfg.rpo_blocks[0].instructions.size(), 5u) << out.cfg.FormatSummary();
    EXPECT_NE(out.cfg.rpo_blocks[0].instructions[1].find("(lt:SI (reg:SI 73) (reg:SI 4 a0))"),
              std::string::npos)
        << out.cfg.rpo_blocks[0].instructions[1];
    EXPECT_NE(out.cfg.rpo_blocks[0].instructions[4].find("(if_then_else (eq:SI"), std::string::npos)
        << out.cfg.rpo_blocks[0].instructions[4];
    ExpectStageAndGranularRightInverse(cfg, o2_prof, "branch_zero_scc_zero_reg_fresh",
                                       /*expect_expand=*/true);
  }

  // Positive 2: existing `phantom_spill_pool` entry `r91` (`reg_n_refs = 2,
  // reg_n_sets = 0, reg_live_length = -1`) is reused verbatim as `t1` without
  // touching `frame_size_bytes`.
  {
    const RtlControlFlowGraph cfg =
        build_cfg(/*frame_bytes=*/0, /*r73_target_refs=*/3, /*add_phantom_spill_91=*/true,
                  /*add_intervening_independent_insn=*/false, /*escape_fp=*/false,
                  /*modify_r73_between=*/false);
    const StageStepOutput out = InvertTryCombineWithChoices(cfg, o2_prof, /*assignments=*/{});
    ASSERT_TRUE(out.ok) << out.conflict.reason;
    EXPECT_EQ(out.cfg.sideband.frame_size_bytes, 0);
    EXPECT_NE(out.cfg.rpo_blocks[0].instructions[1].find("(set (reg:SI 91) (lt:SI (reg:SI 73)"),
              std::string::npos)
        << out.cfg.FormatSummary();
    ExpectStageAndGranularRightInverse(cfg, o2_prof, "branch_zero_scc_zero_reg_phantom",
                                       /*expect_expand=*/true);
  }

  // Negative 1: zero unaccessed frame bytes and no phantom spill pool -> no split.
  {
    const RtlControlFlowGraph cfg =
        build_cfg(/*frame_bytes=*/0, /*r73_target_refs=*/6, /*add_phantom_spill_91=*/false,
                  /*add_intervening_independent_insn=*/false, /*escape_fp=*/false,
                  /*modify_r73_between=*/false);
    const StageStepOutput out = InvertTryCombineWithChoices(cfg, o2_prof, /*assignments=*/{});
    ASSERT_TRUE(out.ok) << out.conflict.reason;
    EXPECT_EQ(out.cfg.rpo_blocks[0].instructions.size(), 2u) << out.cfg.FormatSummary();
  }

  // Negative 2: escaped `$fp` invalidates `ComputeUnaccessedTopFrameBytes` -> no split.
  {
    const RtlControlFlowGraph cfg =
        build_cfg(/*frame_bytes=*/8, /*r73_target_refs=*/6, /*add_phantom_spill_91=*/false,
                  /*add_intervening_independent_insn=*/false, /*escape_fp=*/true,
                  /*modify_r73_between=*/false);
    const StageStepOutput out = InvertTryCombineWithChoices(cfg, o2_prof, /*assignments=*/{});
    ASSERT_TRUE(out.ok) << out.conflict.reason;
    EXPECT_EQ(out.cfg.sideband.frame_size_bytes, 8);
    EXPECT_EQ(out.cfg.rpo_blocks[0].instructions.size(), 4u) << out.cfg.FormatSummary();
  }

  // Negative 3: intervening modification of `r73` between `p1` and `k` blocks split.
  {
    const RtlControlFlowGraph cfg =
        build_cfg(/*frame_bytes=*/8, /*r73_target_refs=*/6, /*add_phantom_spill_91=*/false,
                  /*add_intervening_independent_insn=*/false, /*escape_fp=*/false,
                  /*modify_r73_between=*/true);
    const StageStepOutput out = InvertTryCombineWithChoices(cfg, o2_prof, /*assignments=*/{});
    ASSERT_TRUE(out.ok) << out.conflict.reason;
    EXPECT_EQ(out.cfg.sideband.frame_size_bytes, 8);
    EXPECT_EQ(out.cfg.rpo_blocks[0].instructions.size(), 4u) << out.cfg.FormatSummary();
  }

  // Negative 4 (`combine.c:724-732, 2345`): multi-def cross-block `r73` with a
  // downstream `ashiftrt` consumer in B2 blocks the `newi2pat = (set r73 0)`
  // split so `kGranularPass` cannot poison `reg_sign_bit_copies[73] = 32`.
  {
    RtlControlFlowGraph cfg =
        build_cfg(/*frame_bytes=*/8, /*r73_target_refs=*/6, /*add_phantom_spill_91=*/false,
                  /*add_intervening_independent_insn=*/false, /*escape_fp=*/false,
                  /*modify_r73_between=*/false);
    cfg.sideband.reg_n_sets[73] = 2;
    cfg.rpo_blocks[2].instructions = {
        "(set (reg/i:SI 2 v0) (ashiftrt:SI (reg:SI 73) (const_int 3))) "
        "(expr_list:REG_DEAD (reg:SI 73) (nil))",
        "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))",
    };
    cfg.rpo_blocks[2].SyncRtlInsnsFromInstructions();
    const StageStepOutput out = InvertTryCombineWithChoices(cfg, o2_prof, /*assignments=*/{});
    ASSERT_TRUE(out.ok) << out.conflict.reason;
    EXPECT_EQ(out.cfg.sideband.frame_size_bytes, 8);
    EXPECT_EQ(out.cfg.rpo_blocks[0].instructions.size(), 2u) << out.cfg.FormatSummary();
  }

  // Negative 5 + Positive 2: `returns_aggregate_in_memory` or `kStructOrUnion`
  // `prologue_args` disable `ComputeUnaccessedTopFrameBytes` frame shrinkage,
  // whereas `is_variadic` + `kGeneralWord` `prologue_args` keep
  // `pretend_args_size` above `$ap` disjoint from local `var_size` so dead
  // local frames (e.g. an eliminated `va_list`) still shrink cleanly.
  for (int mode = 0; mode < 2; ++mode) {
    RtlControlFlowGraph cfg =
        build_cfg(/*frame_bytes=*/8, /*r73_target_refs=*/6, /*add_phantom_spill_91=*/false,
                  /*add_intervening_independent_insn=*/false, /*escape_fp=*/false,
                  /*modify_r73_between=*/false);
    if (mode == 0) {
      cfg.sideband.returns_aggregate_in_memory = true;
    } else {
      cfg.sideband.prologue_args.push_back(
          MipsPrologueArgSpec{.kind = MipsPrologueArgKind::kStructOrUnion, .byte_size = 2});
    }
    const StageStepOutput out = InvertTryCombineWithChoices(cfg, o2_prof, /*assignments=*/{});
    ASSERT_TRUE(out.ok) << out.conflict.reason;
    EXPECT_EQ(out.cfg.sideband.frame_size_bytes, 8) << "mode=" << mode;
    EXPECT_EQ(out.cfg.rpo_blocks[0].instructions.size(), 2u) << "mode=" << mode;
  }
  {
    RtlControlFlowGraph variadic_cfg =
        build_cfg(/*frame_bytes=*/8, /*r73_target_refs=*/6, /*add_phantom_spill_91=*/false,
                  /*add_intervening_independent_insn=*/false, /*escape_fp=*/false,
                  /*modify_r73_between=*/false);
    variadic_cfg.sideband.is_variadic = true;
    variadic_cfg.sideband.prologue_args.push_back(
        MipsPrologueArgSpec{.kind = MipsPrologueArgKind::kGeneralWord, .byte_size = 4});
    const StageStepOutput out =
        InvertTryCombineWithChoices(variadic_cfg, o2_prof, /*assignments=*/{});
    ASSERT_TRUE(out.ok) << out.conflict.reason;
    EXPECT_EQ(out.cfg.sideband.frame_size_bytes, 0);
    EXPECT_GT(out.cfg.rpo_blocks[0].instructions.size(), 2u);
  }
}

TEST_F(InvertTryCombineTest, BranchZeroSccWithHeadUseSpillAnchorPositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  auto build_cfg = [](bool extra_r120_use_in_b2) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kCombine;
    cfg.sideband.max_regno = 121;
    cfg.sideband.frame_size_bytes = 0;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.reg_n_refs = {{72, 2}, {73, 4}, {120, 2}};
    cfg.sideband.reg_n_sets = {{72, 1}, {73, 2}, {120, 1}};
    cfg.sideband.reg_live_length = {{72, 4}, {73, 6}, {120, -1}};
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 29, 31}}, {1, {29, 31, 72}}, {2, {29, 31, 73}}, {3, {29, 31, 73}}};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.successors = {3, 2};
    b1.AddPatternOnly("(use (reg:SI 120)) (expr_list:REG_DEAD (reg:SI 120) (nil))");
    b1.AddPatternOnly("(set (reg:SI 73) (const_int 0))");
    b1.AddPatternOnly(
        "(set (pc) (if_then_else (le:SI (reg:SI 72) (const_int 0)) (label_ref L1) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 72) (nil))");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.predecessors = {1};
    b2.successors = {3};
    if (extra_r120_use_in_b2) {
      b2.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 73) (reg:SI 120)))");
    } else {
      b2.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 73) (const_int 5)))");
    }
    b2.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b3;
    b3.id = 3;
    b3.has_label = true;
    b3.predecessors = {1, 2};
    b3.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 73)) (expr_list:REG_DEAD (reg:SI 73) (nil))");
    b3.AddPatternOnly("(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");
    b3.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2), std::move(b3)};
    return cfg;
  };

  // Positive: `B1[0]` `(use (reg:SI 120))` with single CFG occurrence is
  // dropped and reused as `t1` in `B1`, round-tripping through live GCC `combine`.
  {
    const RtlControlFlowGraph cfg = build_cfg(/*extra_r120_use_in_b2=*/false);
    const StageStepOutput out = InvertTryCombineWithChoices(cfg, o2_prof, /*assignments=*/{});
    ASSERT_TRUE(out.ok) << out.conflict.reason;
    ASSERT_EQ(out.cfg.rpo_blocks[1].instructions.size(), 3u) << out.cfg.FormatSummary();
    EXPECT_EQ(out.cfg.rpo_blocks[1].instructions[0], "(set (reg:SI 73) (const_int 0))");
    EXPECT_NE(out.cfg.rpo_blocks[1].instructions[1].find("(set (reg:SI 120) (lt:SI (reg:SI 73)"),
              std::string::npos)
        << out.cfg.FormatSummary();
    ExpectStageAndGranularRightInverse(cfg, o2_prof, "branch_zero_scc_head_use_anchor",
                                       /*expect_expand=*/false);
  }

  // Negative: extra occurrence of `r120` in `B2` disqualifies `B1[0]` as a
  // `combine.c:10839` spill anchor -> `B1[0]` is preserved verbatim.
  {
    const RtlControlFlowGraph cfg = build_cfg(/*extra_r120_use_in_b2=*/true);
    const StageStepOutput out = InvertTryCombineWithChoices(cfg, o2_prof, /*assignments=*/{});
    ASSERT_TRUE(out.ok) << out.conflict.reason;
    ASSERT_EQ(out.cfg.rpo_blocks[1].instructions.size(), 3u) << out.cfg.FormatSummary();
    EXPECT_NE(out.cfg.rpo_blocks[1].instructions[0].find("(use (reg:SI 120))"), std::string::npos);
  }
}

TEST_F(InvertTryCombineTest, BareHardRegSelfMoveSplitPositiveAndNegative) {
  // Mirrors `combine.c:1357-2315` (`try_combine`): a bare allocatable hard-reg
  // self-move `(set (reg:SI 4 a0) (reg:SI 4 a0))` with empty `reg_notes`
  // (collapsed from `(set (reg:SI t) (reg:SI 4 a0)); (set (reg:SI 4 a0)
  // (reg:SI t)) [REG_DEAD t]`) splits cleanly via Tier-1 `kind = 81` and
  // replays identically through real GCC `combine` (positive). When `(REG_DEAD
  // (reg:SI 4 a0))` is attached, the bare self-move split does not trigger
  // (negative).
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  auto build_cfg = [](bool attach_reg_dead) {
    RtlControlFlowGraph cfg = MakeSingleBlockCombineCfg(
        {
            attach_reg_dead
                ? "(set (reg:SI 4 a0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))"
                : "(set (reg:SI 4 a0) (reg:SI 4 a0))",
            "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Helper\"))) "
            "(const_int 16))) (clobber (reg:SI 31 ra)) ] )",
            "(use (reg/i:SI 2 v0))",
        },
        /*max_regno=*/80);
    cfg.sideband.basic_block_live_at_start[0] = {4, 29, 31};
    cfg.rpo_blocks[0].rtl_insns[1].has_explicit_call_fusage = true;
    cfg.rpo_blocks[0].rtl_insns[1].call_fusage = {
        RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4))};
    return cfg;
  };

  {
    const RtlControlFlowGraph pos = build_cfg(/*attach_reg_dead=*/false);
    const StageStepOutput out =
        InvertTryCombineWithChoices(pos, o2_prof, /*assignments=*/{}, /*guidance=*/{},
                                    /*require_both_dispatch_modes=*/true);
    ASSERT_TRUE(out.ok) << out.conflict.reason << "\ncfg:\n" << out.cfg.FormatSummary();
    ASSERT_GE(out.cfg.rpo_blocks[0].instructions.size(), 4u) << out.cfg.FormatSummary();
    EXPECT_NE(out.cfg.rpo_blocks[0].instructions[0].find("(reg:SI 80)"), std::string::npos)
        << out.cfg.FormatSummary();
    ExpectStageAndGranularRightInverse(pos, o2_prof, "bare_hard_reg_self_move_split",
                                       /*expect_expand=*/true);
  }
  {
    const RtlControlFlowGraph neg = build_cfg(/*attach_reg_dead=*/true);
    const StageStepOutput out =
        InvertTryCombineWithChoices(neg, o2_prof, /*assignments=*/{}, /*guidance=*/{},
                                    /*require_both_dispatch_modes=*/true);
    // With `REG_DEAD` attached, `kind = 81` does not fire; if inverted at all,
    // no fresh pseudo `80` bare-self-move pair is synthesized at slot 0.
    if (out.ok) {
      EXPECT_EQ(out.cfg.rpo_blocks[0].instructions[0].find("(set (reg:SI 80) (reg:SI 4 a0))"),
                std::string::npos)
          << out.cfg.FormatSummary();
    }
  }
}

TEST_F(InvertTryCombineTest, SignExtendMemSubwordCopyAddedSets1SplitPositiveAndNegative) {
  // Mirrors `combine.c:1898-1987, 10839` (`try_combine` `added_sets_1 == 1`
  // `SIGN_EXTEND` `PARALLEL`): in `b > 0`, a leading `(use (reg:SI 120))`
  // anchor (single CFG occurrence) enables `kind = 77` to split
  // `(set r_ext (sign_extend:SI (mem:QI addr))); (set r_sub (subreg:QI r_ext
  // 0))` into 3 instructions that replay through live GCC `combine` (positive);
  // omitting the anchor or referencing `r120` elsewhere suppresses the split
  // (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto build_cfg = [](bool with_anchor, bool extra_r120_use) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kCombine;
    cfg.sideband.max_regno = 121;
    if (with_anchor) {
      cfg.sideband.reg_n_refs[120] = 2;
    }
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {72, 73, 77, 29, 31};
    cfg.sideband.basic_block_live_at_start[2] = {73, 76, 77, 29, 31};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b0.AddPatternOnly("(set (reg:SI 73) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    b0.AddPatternOnly("(set (reg:SI 77) (const_int 0))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0, 1};
    b1.successors = {1, 2};
    if (with_anchor) {
      b1.AddPatternOnly("(use (reg:SI 120)) (expr_list:REG_DEAD (reg:SI 120) (nil))");
    }
    b1.AddPatternOnly("(note NOTE_INSN_LOOP_BEG)");
    b1.AddPatternOnly("(set (reg:SI 75) (sign_extend:SI (mem:QI (reg:SI 72))))");
    b1.AddPatternOnly("(set (reg:QI 76) (subreg:QI (reg:SI 75) 0))");
    b1.AddPatternOnly("(set (reg:SI 77) (plus:SI (reg:SI 77) (reg:SI 75)))");
    b1.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 72) (const_int 1)))");
    b1.AddPatternOnly(
        "(set (pc) (if_then_else (ne:SI (reg:SI 75) (const_int 0)) (label_ref L0) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 75) (nil))");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {1};
    b2.AddPatternOnly(
        "(set (mem:QI (reg:SI 73)) (reg:QI 76)) (expr_list:REG_DEAD (reg:QI 76) (nil))");
    if (extra_r120_use) {
      b2.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 120))");
    } else {
      b2.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 77))");
    }
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    return cfg;
  };

  // Positive: `B1` drops `(use (reg:SI 120))` and splits via `kind = 77`.
  {
    const RtlControlFlowGraph pos = build_cfg(/*with_anchor=*/true, /*extra_r120_use=*/false);
    const StageStepOutput out = InvertTryCombineWithChoices(pos, o2_prof, /*assignments=*/{});
    ASSERT_TRUE(out.ok) << out.conflict.reason;
    const std::string sum = out.cfg.FormatSummary();
    EXPECT_NE(sum.find("(set (reg:QI 76) (mem:QI (reg:SI 72)))"), std::string::npos) << sum;
    EXPECT_NE(sum.find("(set (reg:SI 120) (ashift:SI (subreg:SI (reg:QI 76) 0) (const_int 24)))"),
              std::string::npos)
        << sum;
    EXPECT_NE(sum.find("(set (reg:SI 75) (ashiftrt:SI (reg:SI 120) (const_int 24)))"),
              std::string::npos)
        << sum;
    EXPECT_EQ(sum.find("(use (reg:SI 120))"), std::string::npos) << sum;
    ExpectStageAndGranularRightInverse(pos, o2_prof, "sext_mem_subword_copy_added_sets_1",
                                       /*expect_expand=*/false);
  }

  // Positive 2: when Stage 0 places `(note NOTE_INSN_LOOP_BEG)` ahead of the
  // block-head `(use (reg:SI 120))` anchor (`u_idx > 0`), `InvertTryCombineWithChoices`
  // still splits cleanly via `kind = 77` matching `combine.c:10839` placement.
  {
    RtlControlFlowGraph pos_note_first = build_cfg(/*with_anchor=*/true, /*extra_r120_use=*/false);
    std::swap(pos_note_first.rpo_blocks[1].instructions[0],
              pos_note_first.rpo_blocks[1].instructions[1]);
    pos_note_first.rpo_blocks[1].SyncRtlInsnsFromInstructions();
    const StageStepOutput out =
        InvertTryCombineWithChoices(pos_note_first, o2_prof, /*assignments=*/{});
    ASSERT_TRUE(out.ok) << out.conflict.reason;
    const std::string sum = out.cfg.FormatSummary();
    EXPECT_NE(sum.find("(set (reg:SI 120) (ashift:SI (subreg:SI (reg:QI 76) 0) (const_int 24)))"),
              std::string::npos)
        << sum;
    EXPECT_EQ(sum.find("(use (reg:SI 120))"), std::string::npos) << sum;
  }

  // Negative: without anchor or with extra `r120` reference, `kind = 77` does not split.
  for (const auto& [with_anchor, extra_use] :
       std::vector<std::pair<bool, bool>>{{false, false}, {true, true}}) {
    const RtlControlFlowGraph neg = build_cfg(with_anchor, extra_use);
    const StageStepOutput out = InvertTryCombineWithChoices(neg, o2_prof, /*assignments=*/{});
    ASSERT_TRUE(out.ok) << out.conflict.reason;
    const std::string sum = out.cfg.FormatSummary();
    EXPECT_EQ(sum.find("(set (reg:SI 120) (ashift:SI"), std::string::npos) << sum;
  }
}

TEST_F(InvertTryCombineTest, O1ZeroExtendMemAndFloatMemDefaultUnsplitTier2PositiveAndNegative) {
  // Mirrors `config/mips/mips.md:2190-2263, 2595-2660` + `toplev.c:3020-3030`:
  // both `zero_extend_mem` (`kind = 12`) and `float_mem` (`kind = 40`) accept
  // `memory_operand` directly without `force_not_mem`. At `-O1`
  // (`!runs_sched1`), default `alt = 0` keeps them unsplit (`tier = 2`) to
  // avoid live-length bloat (positive), whereas `-O2` (`runs_sched1`) splits
  // them at `alt = 0` (`tier = 1`) and replays bit-exact (contrast/negative).
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  // 1. `zero_extend_mem` (`kind = 12`):
  {
    RtlControlFlowGraph cfg = MakeSingleBlockCombineCfg(
        {
            "(set (reg:SI 73) (zero_extend:SI (mem:QI (reg:SI 4 a0)))) "
            "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
            "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 73) (const_int 1))) "
            "(expr_list:REG_DEAD (reg:SI 73) (nil))",
            "(use (reg/i:SI 2 v0))",
        },
        /*max_regno=*/80);
    cfg.sideband.basic_block_live_at_start[0] = {4, 29, 31};

    const StageStepOutput o1_out = InvertTryCombineWithChoices(cfg, o1_prof, /*assignments=*/{});
    ASSERT_TRUE(o1_out.ok) << o1_out.conflict.reason;
    EXPECT_EQ(o1_out.cfg.rpo_blocks[0].instructions.size(), 3u) << o1_out.cfg.FormatSummary();
    EXPECT_NE(o1_out.cfg.rpo_blocks[0].instructions[0].find("(zero_extend:SI (mem:QI"),
              std::string::npos);

    const StageStepOutput o2_out = InvertTryCombineWithChoices(cfg, o2_prof, /*assignments=*/{});
    ASSERT_TRUE(o2_out.ok) << o2_out.conflict.reason;
    EXPECT_EQ(o2_out.cfg.rpo_blocks[0].instructions.size(), 4u) << o2_out.cfg.FormatSummary();
    EXPECT_NE(o2_out.cfg.rpo_blocks[0].instructions[0].find("(mem:QI (reg:SI 4 a0))"),
              std::string::npos);
    ExpectStageAndGranularRightInverse(cfg, o2_prof, "o2_zero_extend_mem_split",
                                       /*expect_expand=*/true);
  }

  // 2. `float_mem` (`kind = 40`):
  {
    RtlControlFlowGraph cfg = MakeSingleBlockCombineCfg(
        {
            "(set (reg:DF 73) (float:DF (mem:SI (reg:SI 4 a0)))) "
            "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
            "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 73) (reg:DF 44 $f12))) "
            "(expr_list:REG_DEAD (reg:DF 73) (expr_list:REG_DEAD (reg:DF 44 $f12) (nil)))",
            "(use (reg/i:DF 32 $f0))",
        },
        /*max_regno=*/80);
    cfg.sideband.basic_block_live_at_start[0] = {4, 29, 31, 44, 45};

    const StageStepOutput o1_out = InvertTryCombineWithChoices(cfg, o1_prof, /*assignments=*/{});
    ASSERT_TRUE(o1_out.ok) << o1_out.conflict.reason;
    EXPECT_EQ(o1_out.cfg.rpo_blocks[0].instructions.size(), 3u) << o1_out.cfg.FormatSummary();
    EXPECT_NE(o1_out.cfg.rpo_blocks[0].instructions[0].find("(float:DF (mem:SI"),
              std::string::npos);

    const StageStepOutput o2_out = InvertTryCombineWithChoices(cfg, o2_prof, /*assignments=*/{});
    ASSERT_TRUE(o2_out.ok) << o2_out.conflict.reason;
    EXPECT_EQ(o2_out.cfg.rpo_blocks[0].instructions.size(), 4u) << o2_out.cfg.FormatSummary();
    EXPECT_NE(o2_out.cfg.rpo_blocks[0].instructions[0].find("(mem:SI (reg:SI 4 a0))"),
              std::string::npos);
    ExpectStageAndGranularRightInverse(cfg, o2_prof, "o2_float_mem_split",
                                       /*expect_expand=*/true);
  }
}

TEST_F(InvertTryCombineTest, ReversedRegDeadDestCopySplitPositiveAndNegative) {
  // Mirrors `combine.c:2196-2278` + `flow.c:2504-2554, 2652-2675` +
  // `reload.c:1578-1605`: under `-O1` (`!runs_sched1`), when `REG_DEAD` notes
  // on `(set dst (plus r72 r73))` are reversed (`r73, r72` instead of `flow.c`
  // order `r72, r73`) and `dst` is a non-`/i` hard reg, `subreg`, or spilled
  // pseudo, `kind = 82` splits into `(set t1 src); (set dst t1)` (positives).
  // Under `-O2`, with flow-order `REG_DEAD`, with a plain non-spilled pseudo
  // dest, with an integrated `(reg/i ...)` dest, or with a `CC_FP` hard reg
  // `$fcr31`, `kind = 82` does NOT fire (negatives).
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  auto build_cfg = [](const std::string& dst_expr, bool reversed_dead, bool mark_r74_spilled) {
    const std::string dead_notes =
        reversed_dead ? "(expr_list:REG_DEAD (reg:SI 73) (expr_list:REG_DEAD (reg:SI 72) (nil)))"
                      : "(expr_list:REG_DEAD (reg:SI 72) (expr_list:REG_DEAD (reg:SI 73) (nil)))";
    std::vector<std::string> insns = {
        absl::StrCat("(set ", dst_expr, " (plus:SI (reg:SI 72) (reg:SI 73))) ", dead_notes),
    };
    if (dst_expr.find("74") != std::string::npos) {
      insns.push_back("(set (mem:SI (reg:SI 6 a2)) (reg:SI 74))");
      insns.push_back("(set (reg/i:SI 2 v0) (reg:SI 74)) (expr_list:REG_DEAD (reg:SI 74) (nil))");
    } else if (dst_expr.find("75") != std::string::npos) {
      insns.push_back("(set (mem:DI (reg:SI 6 a2)) (reg:DI 75))");
      insns.push_back(
          "(set (reg/i:SI 2 v0) (subreg:SI (reg:DI 75) 1)) (expr_list:REG_DEAD (reg:DI 75) (nil))");
    }
    insns.push_back("(use (reg/i:SI 2 v0))");
    RtlControlFlowGraph cfg = MakeSingleBlockCombineCfg(insns, /*max_regno=*/80);
    cfg.sideband.basic_block_live_at_start[0] = {6, 29, 31, 72, 73};
    if (dst_expr.find("75") != std::string::npos) {
      cfg.sideband.basic_block_live_at_start[0].insert(75);
    }
    if (mark_r74_spilled) {
      cfg.sideband.spill_slots.push_back(
          RtlSpillSlotInfo{.frame_offset = 0, .byte_size = 4, .recovered_pseudo_regno = 74});
    }
    return cfg;
  };

  // Positive 1: non-`/i` hard reg `(reg:SI 2 v0)` at `-O1` splits and replays bit-exact.
  {
    const RtlControlFlowGraph pos = build_cfg("(reg:SI 2 v0)", /*reversed_dead=*/true, false);
    const StageStepOutput out = InvertTryCombineWithChoices(pos, o1_prof, /*assignments=*/{});
    ASSERT_TRUE(out.ok) << out.conflict.reason;
    EXPECT_EQ(out.cfg.rpo_blocks[0].instructions.size(), 3u) << out.cfg.FormatSummary();
    EXPECT_NE(out.cfg.rpo_blocks[0].instructions[0].find("(set (reg:SI 80) (plus:SI"),
              std::string::npos)
        << out.cfg.FormatSummary();
    ExpectStageAndGranularRightInverse(pos, o1_prof, "reversed_reg_dead_hard_reg",
                                       /*expect_expand=*/true);
  }

  // Positive 2: spilled pseudo `(reg:SI 74)` at `-O1` splits cleanly.
  {
    const RtlControlFlowGraph pos = build_cfg("(reg:SI 74)", /*reversed_dead=*/true, true);
    const StageStepOutput out = InvertTryCombineWithChoices(pos, o1_prof, /*assignments=*/{});
    ASSERT_TRUE(out.ok) << out.conflict.reason;
    EXPECT_EQ(out.cfg.rpo_blocks[0].instructions.size(), 5u) << out.cfg.FormatSummary();
    EXPECT_NE(out.cfg.rpo_blocks[0].instructions[0].find("(set (reg:SI 80) (plus:SI"),
              std::string::npos)
        << out.cfg.FormatSummary();
  }

  // Positive 3: `(subreg:SI (reg:DI 75) 1)` dest at `-O1` splits cleanly.
  {
    const RtlControlFlowGraph pos =
        build_cfg("(subreg:SI (reg:DI 75) 1)", /*reversed_dead=*/true, false);
    const StageStepOutput out = InvertTryCombineWithChoices(pos, o1_prof, /*assignments=*/{});
    ASSERT_TRUE(out.ok) << out.conflict.reason;
    EXPECT_EQ(out.cfg.rpo_blocks[0].instructions.size(), 5u) << out.cfg.FormatSummary();
    EXPECT_NE(out.cfg.rpo_blocks[0].instructions[0].find("(set (reg:SI 80) (plus:SI"),
              std::string::npos)
        << out.cfg.FormatSummary();
  }

  // Negatives: `-O2`, flow-order `REG_DEAD`, plain non-spilled pseudo, `/i`
  // hard reg, and `CC_FP` hard reg `$fcr31`.
  {
    const RtlControlFlowGraph neg_o2 = build_cfg("(reg:SI 2 v0)", /*reversed_dead=*/true, false);
    const StageStepOutput out_o2 = InvertTryCombineWithChoices(neg_o2, o2_prof, /*assignments=*/{});
    ASSERT_TRUE(out_o2.ok) << out_o2.conflict.reason;
    EXPECT_EQ(out_o2.cfg.rpo_blocks[0].instructions.size(), 2u) << out_o2.cfg.FormatSummary();

    const RtlControlFlowGraph neg_flow = build_cfg("(reg:SI 2 v0)", /*reversed_dead=*/false, false);
    const StageStepOutput out_flow =
        InvertTryCombineWithChoices(neg_flow, o1_prof, /*assignments=*/{});
    ASSERT_TRUE(out_flow.ok) << out_flow.conflict.reason;
    EXPECT_EQ(out_flow.cfg.rpo_blocks[0].instructions.size(), 2u) << out_flow.cfg.FormatSummary();

    const RtlControlFlowGraph neg_plain = build_cfg("(reg:SI 74)", /*reversed_dead=*/true, false);
    const StageStepOutput out_plain =
        InvertTryCombineWithChoices(neg_plain, o1_prof, /*assignments=*/{});
    ASSERT_TRUE(out_plain.ok) << out_plain.conflict.reason;
    EXPECT_EQ(out_plain.cfg.rpo_blocks[0].instructions.size(), 4u) << out_plain.cfg.FormatSummary();

    const RtlControlFlowGraph neg_integ =
        build_cfg("(reg/i:SI 2 v0)", /*reversed_dead=*/true, false);
    const StageStepOutput out_integ =
        InvertTryCombineWithChoices(neg_integ, o1_prof, /*assignments=*/{});
    ASSERT_TRUE(out_integ.ok) << out_integ.conflict.reason;
    EXPECT_EQ(out_integ.cfg.rpo_blocks[0].instructions.size(), 2u) << out_integ.cfg.FormatSummary();

    RtlControlFlowGraph neg_ccfp = MakeSingleBlockCombineCfg(
        {
            "(set (reg:CC_FP 67 $fcr31) (lt:CC_FP (reg:SF 6 a2) (reg:SF 7 a3))) "
            "(expr_list:REG_DEAD (reg:SF 7 a3) (expr_list:REG_DEAD (reg:SF 6 a2) (nil)))",
            "(use (reg:CC_FP 67 $fcr31)) (expr_list:REG_DEAD (reg:CC_FP 67 $fcr31) (nil))",
        },
        /*max_regno=*/80);
    neg_ccfp.sideband.basic_block_live_at_start[0] = {6, 7, 29, 31};
    const StageStepOutput out_ccfp =
        InvertTryCombineWithChoices(neg_ccfp, o1_prof, /*assignments=*/{});
    ASSERT_TRUE(out_ccfp.ok) << out_ccfp.conflict.reason;
    EXPECT_EQ(out_ccfp.cfg.rpo_blocks[0].instructions.size(), 2u) << out_ccfp.cfg.FormatSummary();
  }
}

TEST_F(InvertTryCombineTest, CombineRefPreservingRmwSplitPositiveAndNegative) {
  // Mirrors `combine.c:56, 2313, 2336` + `flow.c:2063-2067, 2501`: when
  // non-call-crossing pseudo `r72` dies on `(set (reg:SI 73) (plus:SI (reg:SI 72)
  // (reg:SI 4 a0)))` with a genuine `reg_n_refs` surplus above textual flow
  // count + `sched1` `large_int` split delta, `kind = 83` splits into
  // `(set (reg:SI 72) (plus ...)); (set (reg:SI 73) (reg:SI 72))` and
  // increments `reg_n_sets[72]`, replaying bit-exact through live GCC `combine`
  // (positive). With zero deficit, call-crossing `r72`, or a `large_int`-only
  // `+2` delta at `-O2`, `kind = 83` does NOT fire (negatives).
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  auto build_cfg = [](int r72_target_refs, bool call_crossing, bool large_int_init) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kCombine;
    cfg.sideband.max_regno = 80;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {4, 6, 29, 31, 72};
    cfg.sideband.reg_n_refs[72] = r72_target_refs;
    cfg.sideband.reg_n_sets[72] = 1;
    cfg.sideband.reg_n_refs[73] = 3;
    cfg.sideband.reg_n_sets[73] = 1;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    if (large_int_init) {
      b0.AddPatternOnly("(set (reg:SI 72) (const_int 305419896))");
    } else {
      b0.AddPatternOnly("(set (reg:SI 72) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    }
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    if (call_crossing) {
      b1.AddPatternOnly(
          "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 16)) "
          "(clobber (reg:SI 31 ra)) ] )");
    }
    b1.AddPatternOnly(
        "(set (reg:SI 73) (plus:SI (reg:SI 72) (const_int 7))) "
        "(expr_list:REG_DEAD (reg:SI 72) (nil))");
    b1.AddPatternOnly("(set (mem:SI (reg:SI 6 a2)) (reg:SI 73))");
    b1.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 73)) (expr_list:REG_DEAD (reg:SI 73) (nil))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();
    if (call_crossing) {
      b1.rtl_insns[0].has_explicit_call_fusage = true;
    }

    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    return cfg;
  };

  // Positive: non-call-crossing `r72` with `reg_n_refs = 4` (textual = 2,
  // deficit = +2) splits via `kind = 83`, preserves `reg_n_sets[72] == 1`
  // (`combine.c:2306` `!i2dest_in_i2src`), and replays bit-exact through real
  // GCC `combine`.
  {
    const RtlControlFlowGraph pos = build_cfg(/*r72_target_refs=*/4, false, false);
    const StageStepOutput out = InvertTryCombineWithChoices(pos, o1_prof, /*assignments=*/{});
    ASSERT_TRUE(out.ok) << out.conflict.reason;
    ASSERT_EQ(out.cfg.rpo_blocks[1].instructions.size(), 5u) << out.cfg.FormatSummary();
    EXPECT_NE(out.cfg.rpo_blocks[1].instructions[0].find("(set (reg:SI 72) (plus:SI (reg:SI 72)"),
              std::string::npos)
        << out.cfg.FormatSummary();
    EXPECT_NE(out.cfg.rpo_blocks[1].instructions[1].find("(set (reg:SI 73) (reg:SI 72))"),
              std::string::npos)
        << out.cfg.FormatSummary();
    EXPECT_EQ(out.cfg.sideband.reg_n_sets.at(72), 1);
    ExpectStageAndGranularRightInverse(pos, o1_prof, "combine_ref_preserving_rmw_split",
                                       /*expect_expand=*/true);
  }

  // Negative 1: zero deficit (`r72_target_refs == 2`) -> no split.
  {
    const RtlControlFlowGraph neg = build_cfg(/*r72_target_refs=*/2, false, false);
    const StageStepOutput out = InvertTryCombineWithChoices(neg, o1_prof, /*assignments=*/{});
    ASSERT_TRUE(out.ok) << out.conflict.reason;
    EXPECT_EQ(out.cfg.rpo_blocks[1].instructions.size(), 4u) << out.cfg.FormatSummary();
    EXPECT_EQ(out.cfg.sideband.reg_n_sets.at(72), 1);
  }

  // Negative 2: call-crossing `r72` -> no `kind = 83` split.
  {
    const RtlControlFlowGraph neg = build_cfg(/*r72_target_refs=*/4, true, false);
    const StageStepOutput out = InvertTryCombineWithChoices(neg, o1_prof, /*assignments=*/{});
    ASSERT_TRUE(out.ok) << out.conflict.reason;
    EXPECT_EQ(out.cfg.rpo_blocks[1].instructions.size(), 5u) << out.cfg.FormatSummary();
    EXPECT_EQ(out.cfg.sideband.reg_n_sets.at(72), 1);
  }

  // Negative 3 (`local-alloc.c:1031-1064` + `toplev.c:3020-3030`): single-set
  // `MEM` `REG_EQUIV` candidate `r72` (`reg_n_sets == 1`) is NOT split by
  // `kind = 83`, and under `-O2` (`runs_sched1 == true`), `kind = 83` does NOT
  // split even with a `reg_n_refs` surplus.
  {
    RtlControlFlowGraph neg_mem = build_cfg(/*r72_target_refs=*/4, false, false);
    neg_mem.rpo_blocks[0].instructions[0] = "(set (reg:SI 72) (mem:SI (reg:SI 5 a1)))";
    neg_mem.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    const StageStepOutput out_mem =
        InvertTryCombineWithChoices(neg_mem, o1_prof, /*assignments=*/{});
    ASSERT_TRUE(out_mem.ok) << out_mem.conflict.reason;
    EXPECT_EQ(out_mem.cfg.rpo_blocks[1].instructions.size(), 4u) << out_mem.cfg.FormatSummary();

    const RtlControlFlowGraph neg_o2 = build_cfg(/*r72_target_refs=*/5, false, false);
    const StageStepOutput out_o2 = InvertTryCombineWithChoices(neg_o2, o2_prof, /*assignments=*/{});
    ASSERT_TRUE(out_o2.ok) << out_o2.conflict.reason;
    EXPECT_EQ(out_o2.cfg.rpo_blocks[1].instructions.size(), 4u) << out_o2.cfg.FormatSummary();
  }
}

}  // namespace
}  // namespace rom_nom_nom::lifter
