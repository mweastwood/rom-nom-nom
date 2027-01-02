#include "lifter/invert_instantiate_virtual_regs.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/container/btree_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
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
#include "lifter/pipeline_search.h"
#include "lifter/virtual_regs_model.h"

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

constexpr uint8_t kVirtualRegsChoiceNamespace = 0xD1;
constexpr uint8_t kChoiceKindSpMem = 1;
constexpr uint8_t kChoiceKindSpVal = 2;
constexpr uint8_t kChoiceKindSplit = 3;
constexpr uint8_t kChoiceKindFp = 4;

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

RtlControlFlowGraph MakeSingleBlockRtlCfg(absl::Span<const std::string_view> patterns,
                                          int outgoing_args_size = 0, int max_regno = 0,
                                          std::vector<int> pointer_regnos = {}) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kRtl;
  cfg.sideband.outgoing_args_size = outgoing_args_size;
  cfg.sideband.max_regno = max_regno;
  cfg.sideband.pointer_regnos = std::move(pointer_regnos);
  RtlBasicBlock blk;
  blk.id = 0;
  for (std::string_view p : patterns) {
    blk.AddPatternOnly(std::string(p));
  }
  cfg.rpo_blocks.push_back(std::move(blk));
  return cfg;
}

class ProductionVirtualRegsInverseProvider final : public SubfunctionInverseProvider {
 public:
  RtlControlFlowGraph InvertInstantiateVirtualRegs(const RtlControlFlowGraph& x) const override {
    return lifter::InvertInstantiateVirtualRegs(x);
  }

  RtlControlFlowGraph InvertInstantiateVirtualRegs(
      const RtlControlFlowGraph& x, const CompilationProfile& profile) const override {
    return lifter::InvertInstantiateVirtualRegs(x, profile);
  }
};

class FixedCfgVirtualRegsInverseProvider final : public SubfunctionInverseProvider {
 public:
  explicit FixedCfgVirtualRegsInverseProvider(RtlControlFlowGraph pre_cfg)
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

class InvertInstantiateVirtualRegsTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    ctx = new GccContext();
    hooks = new FunctionHooks(ctx);
    provider = new ProductionVirtualRegsInverseProvider();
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

  static RtlControlFlowGraph RunLiveForward(const RtlControlFlowGraph& pre_cfg,
                                            const CompilationProfile& profile) {
    hooks->ApplyCompilationProfile(profile);
    return hooks->RunInstantiateVirtualRegs(*ctx, pre_cfg);
  }

  static void VerifyPreCandidateLive(const RtlControlFlowGraph& pre_cfg,
                                     const RtlControlFlowGraph& expected_post_cfg,
                                     const CompilationProfile& profile, std::string_view label) {
    hooks->ApplyCompilationProfile(profile);
    FixedCfgVirtualRegsInverseProvider fixed(pre_cfg);
    RightInverseVerifier fixed_verifier(ctx, hooks, &fixed);
    const RightInverseResult res =
        fixed_verifier.VerifyInstantiateVirtualRegsRightInverse(expected_post_cfg);
    EXPECT_TRUE(res.matches) << label << ": " << res.diff_detail;
  }

  static void VerifyAllChoicesReplayLive(const RtlControlFlowGraph& post_cfg,
                                         const CompilationProfile& profile,
                                         std::string_view label) {
    const StageStepOutput base =
        InvertInstantiateVirtualRegsWithChoices(post_cfg, profile, /*assignments=*/{});
    ASSERT_TRUE(base.ok) << label << ": " << base.conflict.reason;
    VerifyPreCandidateLive(base.cfg, post_cfg, profile, absl::StrCat(label, " [default]"));
    for (const ChoicePoint& cp : base.choice_points) {
      EXPECT_EQ(cp.stage, PipelineStage::kStage13Expand) << label << " " << cp.debug_label;
      EXPECT_EQ(ChoiceNamespace(cp.choice_id), kVirtualRegsChoiceNamespace)
          << label << " " << cp.debug_label;
      EXPECT_TRUE(cp.scope.hard_regs.empty())
          << label << " " << cp.debug_label << " must keep hard_regs empty for CDBJ";
      EXPECT_GE(cp.num_alternatives, 2u) << label << " " << cp.debug_label;
      for (size_t alt = 0; alt < cp.num_alternatives; ++alt) {
        StageAssignments assign;
        assign[cp.choice_id] = alt;
        const StageStepOutput step =
            InvertInstantiateVirtualRegsWithChoices(post_cfg, profile, assign);
        ASSERT_TRUE(step.ok) << label << " " << cp.debug_label << " alt=" << alt << ": "
                             << step.conflict.reason;
        VerifyPreCandidateLive(step.cfg, post_cfg, profile,
                               absl::StrCat(label, " ", cp.debug_label, " alt=", alt));
      }
    }
  }

  static GccContext* ctx;
  static FunctionHooks* hooks;
  static ProductionVirtualRegsInverseProvider* provider;
  static RightInverseVerifier* verifier;
};

GccContext* InvertInstantiateVirtualRegsTest::ctx = nullptr;
FunctionHooks* InvertInstantiateVirtualRegsTest::hooks = nullptr;
ProductionVirtualRegsInverseProvider* InvertInstantiateVirtualRegsTest::provider = nullptr;
RightInverseVerifier* InvertInstantiateVirtualRegsTest::verifier = nullptr;

TEST_F(InvertInstantiateVirtualRegsTest, AllFourVirtualRegsArgpZeroDistinctionAndAbicalls) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const CompilationProfile o2_abi{.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-mabicalls"}};

  const RtlControlFlowGraph orig_pre = MakeSingleBlockRtlCfg(
      {
          "(set (reg:SI 72) (mem:SI (reg:SI 68)))",
          "(set (reg:SI 73) (mem:SI (plus:SI (reg:SI 68) (const_int 16))))",
          "(set (reg:SI 74) (reg:SI 0 $0))",
          "(set (reg:SI 75) (mem:SI (reg:SI 69)))",
          "(set (reg:SI 76) (mem:SI (plus:SI (reg:SI 69) (const_int 12))))",
          "(set (reg:SI 77) (plus:SI (reg:SI 70) (const_int 0)))",
          "(set (mem:SI (reg:SI 71)) (reg:SI 72))",
          "(set (mem:SI (plus:SI (reg:SI 71) (const_int 8))) (reg:SI 73))",
          "(set (reg/i:SI 2 v0) (reg:SI 75))",
          "(use (reg/i:SI 2 v0))",
      },
      /*outgoing_args_size=*/16, /*max_regno=*/78);

  for (const auto& [label, prof] :
       std::vector<std::pair<std::string, CompilationProfile>>{{"o2", o2}, {"abicalls", o2_abi}}) {
    const RtlControlFlowGraph post = RunLiveForward(orig_pre, prof);
    hooks->ApplyCompilationProfile(prof);
    const RightInverseResult res = verifier->VerifyInstantiateVirtualRegsRightInverse(post);
    EXPECT_TRUE(res.matches) << label << ": " << res.diff_detail;

    const absl::StatusOr<RtlControlFlowGraph> inv = InvertInstantiateVirtualRegsCfg(post, prof);
    ASSERT_TRUE(inv.ok()) << label << ": " << inv.status();
    // `argp -> 68`, hardware `$0` untouched, `$fp + var_offset -> bare 69`, `MEM($sp) -> 71`.
    EXPECT_EQ(inv->rpo_blocks[0].instructions[0], "(set (reg:SI 72) (mem:SI (reg:SI 68)))");
    EXPECT_EQ(inv->rpo_blocks[0].instructions[2], "(set (reg:SI 74) (reg:SI 0 $0))");
    EXPECT_EQ(inv->rpo_blocks[0].instructions[3], "(set (reg:SI 75) (mem:SI (reg:SI 69)))");
    EXPECT_EQ(inv->rpo_blocks[0].instructions[6], "(set (mem:SI (reg:SI 71)) (reg:SI 72))");
    VerifyAllChoicesReplayLive(post, prof, label);
  }
}

TEST_F(InvertInstantiateVirtualRegsTest, CollapsesSplitsS1S2aS2bS3S4AndMultiSplitConsumer) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const CompilationProfile o2_debuga{.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-mdebuga"}};
  const CompilationProfile o2_noforce{.optimize_level = 2,
                                      .c_flags = {"-O2", "-mips1", "-fno-force-mem"}};

  // 1. S1 (large int + `-32768`), S2a (bare 69/70), S4 (`SET_DEST == 69` with small offset).
  const RtlControlFlowGraph s1_s2a_s4_pre = MakeSingleBlockRtlCfg(
      {
          "(set (reg:SI 72) (plus:SI (reg:SI 69) (const_int 32760)))",
          "(set (reg:SI 73) (plus:SI (reg:SI 69) (const_int -32784)))",
          "(set (mem:SI (reg:SI 72)) (reg:SI 69))",
          "(set (mem:SI (reg:SI 73)) (reg:SI 70))",
          "(set (reg:SI 69) (reg:SI 72))",
      },
      /*outgoing_args_size=*/16, /*max_regno=*/74);
  const RtlControlFlowGraph s1_s2a_s4_post = RunLiveForward(s1_s2a_s4_pre, o2);
  ASSERT_GT(s1_s2a_s4_post.rpo_blocks[0].instructions.size(), 5u);
  const StageStepOutput s1_s2a_s4_step =
      InvertInstantiateVirtualRegsWithChoices(s1_s2a_s4_post, o2, {});
  ASSERT_TRUE(s1_s2a_s4_step.ok) << s1_s2a_s4_step.conflict.reason;
  EXPECT_EQ(s1_s2a_s4_step.cfg.rpo_blocks[0].instructions.size(), 5u);
  EXPECT_EQ(s1_s2a_s4_step.cfg.sideband.max_regno, 74);
  VerifyAllChoicesReplayLive(s1_s2a_s4_post, o2, "s1_s2a_s4");

  // 2. S2b (`var_offset = 32768`, large offset) and S4 `-32768` double `REG_EQUAL`.
  const RtlControlFlowGraph s2b_s4_pre = MakeSingleBlockRtlCfg(
      {
          "(set (mem:SI (reg:SI 72)) (reg:SI 69))",
          "(set (reg:SI 69) (reg:SI 72))",
      },
      /*outgoing_args_size=*/32768, /*max_regno=*/73);
  const RtlControlFlowGraph s2b_s4_post = RunLiveForward(s2b_s4_pre, o2);
  ASSERT_EQ(s2b_s4_post.rpo_blocks[0].instructions.size(), 6u);
  const StageStepOutput s2b_s4_step = InvertInstantiateVirtualRegsWithChoices(s2b_s4_post, o2, {});
  ASSERT_TRUE(s2b_s4_step.ok) << s2b_s4_step.conflict.reason;
  EXPECT_EQ(s2b_s4_step.cfg.rpo_blocks[0].instructions.size(), 2u);
  EXPECT_EQ(s2b_s4_step.cfg.sideband.max_regno, 73);
  // Provenance maps collapsed consumers to their original post-insn indices (`2` and `5`).
  ASSERT_EQ(s2b_s4_step.output_insn_to_input_insn.size(), 1u);
  EXPECT_EQ(s2b_s4_step.output_insn_to_input_insn[0], (std::vector<std::optional<size_t>>{2u, 5u}));
  VerifyAllChoicesReplayLive(s2b_s4_post, o2, "s2b_s4_neg32768");

  // 3. S3 (`-mdebuga` burnt pseudo + `preserve_subexpressions_p()` + `flag_force_mem` +
  //    nested `PLUS` with `-32768` double `REG_EQUAL`) + `match_dup` `divmodsi4`.
  const RtlControlFlowGraph s3_pre = MakeSingleBlockRtlCfg(
      {
          "(set (reg:SI 73) (mem:SI (plus:SI (reg:SI 69) (const_int 32760))))",
          "(set (reg:SI 74) (mem:SI (plus:SI (reg:SI 69) (symbol_ref:SI (\"g_big\")))))",
          "(set (reg:SI 75) (mem:SI (plus:SI (plus:SI (reg:SI 69) (mem:SI (reg:SI 72))) "
          "(const_int 4))))",
          "(set (reg:SI 76) (mem:SI (plus:SI (plus:SI (reg:SI 69) (reg:SI 72)) "
          "(const_int -32784))))",
          "(parallel[ (set (reg:SI 77) (div:SI (reg:SI 69) (reg:SI 72))) "
          "(set (reg:SI 78) (mod:SI (reg:SI 69) (reg:SI 72))) "
          "(clobber (scratch:SI)) (clobber (scratch:SI)) (clobber (scratch:SI)) ] )",
      },
      /*outgoing_args_size=*/16, /*max_regno=*/79);
  const RtlControlFlowGraph s3_post = RunLiveForward(s3_pre, o2_debuga);
  const StageStepOutput s3_step = InvertInstantiateVirtualRegsWithChoices(s3_post, o2_debuga, {});
  ASSERT_TRUE(s3_step.ok) << s3_step.conflict.reason;
  EXPECT_EQ(s3_step.cfg.rpo_blocks[0].instructions.size(), 5u);
  EXPECT_EQ(s3_step.cfg.sideband.max_regno, 79);
  VerifyAllChoicesReplayLive(s3_post, o2_debuga, "s3_mdebuga_and_match_dup");

  // Also test `flag_force_mem = false` (`-fno-force-mem`) on nested `MEM` S3.
  const RtlControlFlowGraph fm_pre = MakeSingleBlockRtlCfg(
      {
          "(set (reg:SI 73) (mem:SI (plus:SI (plus:SI (reg:SI 69) (mem:SI (reg:SI 72))) "
          "(const_int 4))))",
      },
      /*outgoing_args_size=*/16, /*max_regno=*/74);
  const RtlControlFlowGraph fm_post = RunLiveForward(fm_pre, o2_noforce);
  const StageStepOutput fm_step = InvertInstantiateVirtualRegsWithChoices(fm_post, o2_noforce, {});
  ASSERT_TRUE(fm_step.ok) << fm_step.conflict.reason;
  EXPECT_EQ(fm_step.cfg.rpo_blocks[0].instructions.size(), 1u);
  EXPECT_EQ(fm_step.cfg.sideband.max_regno, 74);
  VerifyAllChoicesReplayLive(fm_post, o2_noforce, "s3_no_force_mem");

  // 4. Multi-split consumers: BOTH `(plus (reg 69) (reg 70))` (2 S2a splits on one consumer)
  //    AND `(set (mem (plus (reg 69) 32760)) (reg 69))` under `-mdebuga` (S3 + S2a on one
  //    consumer).
  const RtlControlFlowGraph multi_pre = MakeSingleBlockRtlCfg(
      {
          "(set (reg:SI 73) (plus:SI (reg:SI 69) (reg:SI 70)))",
          "(set (mem:SI (plus:SI (reg:SI 69) (const_int 32760))) (reg:SI 69))",
      },
      /*outgoing_args_size=*/16, /*max_regno=*/74);
  const RtlControlFlowGraph multi_post = RunLiveForward(multi_pre, o2_debuga);
  ASSERT_EQ(multi_post.rpo_blocks[0].instructions.size(), 7u);
  const StageStepOutput multi_step =
      InvertInstantiateVirtualRegsWithChoices(multi_post, o2_debuga, {});
  ASSERT_TRUE(multi_step.ok) << multi_step.conflict.reason;
  EXPECT_EQ(multi_step.cfg.rpo_blocks[0].instructions.size(), 2u);
  EXPECT_EQ(multi_step.cfg.sideband.max_regno, 74);
  EXPECT_EQ(multi_step.output_insn_to_input_insn[0], (std::vector<std::optional<size_t>>{2u, 6u}));
  VerifyAllChoicesReplayLive(multi_post, o2_debuga, "multi_split_consumers");
}

TEST_F(InvertInstantiateVirtualRegsTest, GuardsSubregFpSetDestPlusAndCombinedSpMemAndValue) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  // 1. `SUBREG($fp)` guard when `var_offset != 0` (must NOT form `SUBREG(PLUS)`),
  //    and `SET_DEST` `PLUS`-src guard (must NOT rewrite `SET_DEST` to `68/69/70/71` when
  //    `SET_SRC` is `PLUS` without an S4 producer).
  const RtlControlFlowGraph guards_post = MakeSingleBlockRtlCfg(
      {
          "(set (reg:QI 72) (subreg:QI (reg:SI 30 $fp) 0))",
          "(set (reg:SI 30 $fp) (plus:SI (reg:SI 73) (const_int 4)))",
          "(set (reg:SI 0 argp) (plus:SI (reg:SI 73) (const_int 4)))",
          "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))",
      },
      /*outgoing_args_size=*/16, /*max_regno=*/74);
  const absl::StatusOr<RtlControlFlowGraph> inv_guards =
      InvertInstantiateVirtualRegsCfg(guards_post, o2);
  ASSERT_TRUE(inv_guards.ok()) << inv_guards.status();
  EXPECT_EQ(inv_guards->rpo_blocks[0].instructions[0],
            "(set (reg:QI 72) (subreg:QI (reg:SI 30 $fp) 0))");
  EXPECT_EQ(inv_guards->rpo_blocks[0].instructions[1],
            "(set (reg:SI 30 $fp) (plus:SI (reg:SI 73) (const_int 4)))");
  EXPECT_EQ(inv_guards->rpo_blocks[0].instructions[2],
            "(set (reg:SI 0 argp) (plus:SI (reg:SI 73) (const_int 4)))");
  EXPECT_EQ(inv_guards->rpo_blocks[0].instructions[3],
            "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))");
  VerifyAllChoicesReplayLive(guards_post, o2, "subreg_and_set_dest_plus_guards");

  // 2. `SUBREG($fp)` when `var_offset == 0` rewrites cleanly to `(subreg:QI (reg:SI 69) 0)`.
  const RtlControlFlowGraph subreg_zero = MakeSingleBlockRtlCfg(
      {
          "(set (reg:QI 72) (subreg:QI (reg:SI 30 $fp) 0))",
      },
      /*outgoing_args_size=*/0, /*max_regno=*/73);
  const absl::StatusOr<RtlControlFlowGraph> inv_subreg_zero =
      InvertInstantiateVirtualRegsCfg(subreg_zero, o2);
  ASSERT_TRUE(inv_subreg_zero.ok()) << inv_subreg_zero.status();
  EXPECT_EQ(inv_subreg_zero->rpo_blocks[0].instructions[0],
            "(set (reg:QI 72) (subreg:QI (reg:SI 69) 0))");
  VerifyPreCandidateLive(*inv_subreg_zero, subreg_zero, o2, "subreg_fp_zero_offset");

  // 3. Combined `MEM($sp)` AND non-`MEM` `$sp` in the SAME valid MIPS instruction:
  //    (a) `(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 29 sp))` (`sw $sp,
  //    16($sp)`) (b) `(set (reg:SI 72) (plus:SI (reg:SI 29 sp) (const_int 24)))` with
  //        `REG_EQUAL (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16)))`
  //    Both emit `kStackPointerMemOrigin` AND `kStackPointerValueOrigin` independently,
  //    and every Cartesian combination replays bit-for-bit in live GCC!
  const RtlControlFlowGraph combined_sp = MakeSingleBlockRtlCfg(
      {
          "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 29 sp))",
          "(set (reg:SI 72) (plus:SI (reg:SI 29 sp) (const_int 24))) "
          "(expr_list:REG_EQUAL (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (nil))",
      },
      /*outgoing_args_size=*/24, /*max_regno=*/73);
  const StageStepOutput combined_base =
      InvertInstantiateVirtualRegsWithChoices(combined_sp, o2, {});
  ASSERT_TRUE(combined_base.ok) << combined_base.conflict.reason;
  const ChoicePoint* cp_mem = nullptr;
  const ChoicePoint* cp_val_0 = nullptr;
  const ChoicePoint* cp_val_1 = nullptr;
  for (const ChoicePoint& cp : combined_base.choice_points) {
    if (ChoiceKindByte(cp.choice_id) == kChoiceKindSpMem) {
      cp_mem = &cp;
    } else if (ChoiceKindByte(cp.choice_id) == kChoiceKindSpVal) {
      if (cp_val_0 == nullptr) {
        cp_val_0 = &cp;
      } else {
        cp_val_1 = &cp;
      }
    }
  }
  ASSERT_NE(cp_mem, nullptr);
  ASSERT_NE(cp_val_0, nullptr);
  ASSERT_NE(cp_val_1, nullptr);
  EXPECT_EQ(cp_mem->num_alternatives, 3u);
  EXPECT_EQ(cp_val_0->num_alternatives, 2u);
  EXPECT_EQ(cp_val_1->num_alternatives, 3u);
  // Default (`alt == 0`): `MEM($sp) -> 71`, bare `$sp -> 29`, `(plus $sp 24)` (`== dynamic_offset`)
  // -> bare `70` while `REG_EQUAL`'s `MEM($sp)` uses `71`!
  EXPECT_EQ(combined_base.cfg.rpo_blocks[0].instructions[0],
            "(set (mem:SI (plus:SI (reg:SI 71) (const_int 16))) (reg:SI 29 sp))");
  EXPECT_EQ(combined_base.cfg.rpo_blocks[0].instructions[1],
            "(set (reg:SI 72) (reg:SI 70)) "
            "(expr_list:REG_EQUAL (mem:SI (plus:SI (reg:SI 71) (const_int 16))) (nil))");
  for (size_t am = 0; am < cp_mem->num_alternatives; ++am) {
    for (size_t av = 0; av < cp_val_1->num_alternatives; ++av) {
      StageAssignments assign;
      assign[cp_mem->choice_id] = am;
      assign[cp_val_1->choice_id] = av;
      const StageStepOutput step = InvertInstantiateVirtualRegsWithChoices(combined_sp, o2, assign);
      ASSERT_TRUE(step.ok) << "am=" << am << " av=" << av << ": " << step.conflict.reason;
      VerifyPreCandidateLive(step.cfg, combined_sp, o2,
                             absl::StrCat("combined_sp am=", am, " av=", av));
    }
  }
}

TEST_F(InvertInstantiateVirtualRegsTest,
       AllFourChoiceKindsCdbjDisjointBlocksAndSuppressChoiceBlocks) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  // Build a 2-block CFG where BOTH blocks have `MEM($sp)`, non-`MEM` `$sp`, and
  // bare `$fp` (with `var_offset = 16`), plus a split in block 1 so ALL 4 choice
  // kinds (`1`, `2`, `3`, `4`) are exercised!
  RtlControlFlowGraph post;
  post.pass = RtlPassKind::kRtl;
  post.sideband.outgoing_args_size = 16;
  post.sideband.max_regno = 76;

  RtlBasicBlock b0;
  b0.id = 0;
  b0.successors = {1};
  b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))) (reg:SI 72))");
  b0.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 29 sp) (const_int 16)))");
  b0.AddPatternOnly("(set (reg:SI 74) (mem:SI (reg:SI 30 $fp)))");

  RtlBasicBlock b1;
  b1.id = 1;
  b1.has_label = true;
  b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 8))) (reg:SI 72))");
  b1.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 29 sp) (const_int 16)))");
  b1.AddPatternOnly("(set (reg:SI 74) (mem:SI (reg:SI 30 $fp)))");
  // S2a split on `r75` in block 1.
  b1.AddPatternOnly("(set (reg:SI 75) (plus:SI (reg:SI 30 $fp) (const_int 16)))");
  b1.AddPatternOnly("(set (mem:SI (reg:SI 72)) (reg:SI 75))");
  post.rpo_blocks.push_back(std::move(b0));
  post.rpo_blocks.push_back(std::move(b1));

  const StageStepOutput full = InvertInstantiateVirtualRegsWithChoices(post, o2, {});
  ASSERT_TRUE(full.ok) << full.conflict.reason;

  absl::btree_set<uint8_t> seen_kinds;
  std::vector<ChoicePoint> b0_choices;
  std::vector<ChoicePoint> b1_choices;
  for (const ChoicePoint& cp : full.choice_points) {
    seen_kinds.insert(ChoiceKindByte(cp.choice_id));
    EXPECT_TRUE(cp.scope.hard_regs.empty()) << cp.debug_label;
    if (cp.scope.block_indices == absl::btree_set<size_t>{0}) {
      b0_choices.push_back(cp);
    } else if (cp.scope.block_indices == absl::btree_set<size_t>{1}) {
      b1_choices.push_back(cp);
    }
  }
  EXPECT_EQ(seen_kinds, (absl::btree_set<uint8_t>{kChoiceKindSpMem, kChoiceKindSpVal,
                                                  kChoiceKindSplit, kChoiceKindFp}));
  ASSERT_FALSE(b0_choices.empty());
  ASSERT_FALSE(b1_choices.empty());

  // CDBJ disjoint-block isolation: every block-0 choice must NOT overlap any block-1 choice.
  for (const ChoicePoint& c0 : b0_choices) {
    for (const ChoicePoint& c1 : b1_choices) {
      EXPECT_FALSE(c0.scope.OverlapsScope(c1.scope))
          << c0.debug_label << " unexpectedly overlaps " << c1.debug_label;
    }
  }

  // Every emitted alternative across all 4 choice kinds replays bit-for-bit in live GCC!
  VerifyAllChoicesReplayLive(post, o2, "all_4_choice_kinds_two_blocks");

  // `guidance.suppress_choice_blocks`: suppressing block 0 eliminates all block-0 choices
  // while preserving block-1 choices.
  StageGuidance suppress_b0;
  suppress_b0.suppress_choice_blocks.insert(0);
  const StageStepOutput sup = InvertInstantiateVirtualRegsWithChoices(post, o2, {}, suppress_b0);
  ASSERT_TRUE(sup.ok) << sup.conflict.reason;
  EXPECT_FALSE(sup.choice_points.empty());
  for (const ChoicePoint& cp : sup.choice_points) {
    EXPECT_FALSE(cp.scope.block_indices.contains(0))
        << "Choice " << cp.debug_label << " leaked into suppressed block 0";
  }

  // Also test `kFramePointerOrigin` on `SET_DEST == $fp` with `var_offset == 0` and REG src.
  const RtlControlFlowGraph fp_set_zero = MakeSingleBlockRtlCfg(
      {
          "(set (reg:SI 30 $fp) (reg:SI 72))",
      },
      /*outgoing_args_size=*/0, /*max_regno=*/73);
  const StageStepOutput fp_set_step = InvertInstantiateVirtualRegsWithChoices(fp_set_zero, o2, {});
  ASSERT_TRUE(fp_set_step.ok) << fp_set_step.conflict.reason;
  ASSERT_EQ(fp_set_step.choice_points.size(), 1u);
  EXPECT_EQ(ChoiceKindByte(fp_set_step.choice_points[0].choice_id), kChoiceKindFp);
  EXPECT_EQ(fp_set_step.choice_points[0].num_alternatives, 2u);
  EXPECT_TRUE(fp_set_step.choice_points[0].scope.hard_regs.empty());
  VerifyAllChoicesReplayLive(fp_set_zero, o2, "fp_set_dest_zero_offset");
}

TEST_F(InvertInstantiateVirtualRegsTest, CallFusageInvarianceAndOutOfImageConflictMinimality) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  // 1. `CALL_INSN` with virtual reg `69` in `call_fusage` IS valid and preserved verbatim
  //    (exempt per `function.c:2476-2477`).
  RtlControlFlowGraph call_ok;
  call_ok.pass = RtlPassKind::kRtl;
  call_ok.sideband.outgoing_args_size = 16;
  call_ok.sideband.max_regno = 74;
  call_ok.sideband.pointer_regnos = {72};
  RtlBasicBlock cblk;
  cblk.id = 0;
  cblk.AddPatternOnly("(set (reg:SI 4 a0) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 16))))");
  RtlInsn call_insn;
  call_insn.canonical_pattern =
      "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 16))) "
      "(clobber (reg:SI 31 ra)) ] )";
  call_insn.has_explicit_call_fusage = true;
  call_insn.call_fusage = {MustParse("(use (reg:SI 4 a0))"), MustParse("(use (reg:SI 69))")};
  cblk.AddInsn(std::move(call_insn));
  call_ok.rpo_blocks.push_back(std::move(cblk));

  const absl::StatusOr<RtlControlFlowGraph> inv_call = InvertInstantiateVirtualRegsCfg(call_ok, o2);
  ASSERT_TRUE(inv_call.ok()) << inv_call.status();
  EXPECT_EQ(inv_call->rpo_blocks[0].rtl_insns[1].call_fusage,
            call_ok.rpo_blocks[0].rtl_insns[1].call_fusage);
  EXPECT_EQ(inv_call->sideband.pointer_regnos, (std::vector<int>{72}));
  VerifyPreCandidateLive(*inv_call, call_ok, o2, "call_fusage_invariance");

  // 2. Out-of-image: empty CFG -> global conflict.
  {
    const RtlControlFlowGraph empty;
    const StageStepOutput step = InvertInstantiateVirtualRegsWithChoices(empty, o2, {});
    EXPECT_FALSE(step.ok);
    EXPECT_EQ(step.conflict.failing_stage, PipelineStage::kStage13Expand);
    EXPECT_TRUE(step.conflict.is_global_conflict);
    EXPECT_FALSE(InvertInstantiateVirtualRegsCfg(empty, o2).ok());
  }

  // 3. Out-of-image: negative `outgoing_args_size` -> global conflict.
  {
    const RtlControlFlowGraph neg =
        MakeSingleBlockRtlCfg({"(set (reg:SI 72) (const_int 1))"}, /*outgoing_args_size=*/-4);
    const StageStepOutput step = InvertInstantiateVirtualRegsWithChoices(neg, o2, {});
    EXPECT_FALSE(step.ok);
    EXPECT_EQ(step.conflict.failing_stage, PipelineStage::kStage13Expand);
    EXPECT_TRUE(step.conflict.is_global_conflict);
  }

  // 4. Out-of-image: unbalanced `NOTE_INSN_LOOP_BEG` / `NOTE_INSN_LOOP_END` -> global conflict.
  {
    const RtlControlFlowGraph unbal_end =
        MakeSingleBlockRtlCfg({"(note NOTE_INSN_LOOP_END)", "(set (reg:SI 72) (const_int 1))"});
    const StageStepOutput step1 = InvertInstantiateVirtualRegsWithChoices(unbal_end, o2, {});
    EXPECT_FALSE(step1.ok);
    EXPECT_TRUE(step1.conflict.is_global_conflict);

    const RtlControlFlowGraph unbal_beg =
        MakeSingleBlockRtlCfg({"(note NOTE_INSN_LOOP_BEG)", "(set (reg:SI 72) (const_int 1))"});
    const StageStepOutput step2 = InvertInstantiateVirtualRegsWithChoices(unbal_beg, o2, {});
    EXPECT_FALSE(step2.ok);
    EXPECT_TRUE(step2.conflict.is_global_conflict);
  }

  // 5. Out-of-image: out-of-range block successor -> global conflict.
  {
    RtlControlFlowGraph bad_edge = MakeSingleBlockRtlCfg({"(set (reg:SI 72) (const_int 1))"});
    bad_edge.rpo_blocks[0].successors = {5};
    const StageStepOutput step = InvertInstantiateVirtualRegsWithChoices(bad_edge, o2, {});
    EXPECT_FALSE(step.ok);
    EXPECT_TRUE(step.conflict.is_global_conflict);
  }

  // 6. Out-of-image: residual virtual reg in block 1 of a 2-block CFG -> minimal 1-block
  //    `ConflictWitness` blaming ONLY `{1}` and offending pseudo `{69}` (or `{70}` in `REG_NOTES`).
  {
    RtlControlFlowGraph res_pat;
    res_pat.pass = RtlPassKind::kRtl;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 72) (const_int 1))");
    RtlBasicBlock b1;
    b1.id = 1;
    b1.AddPatternOnly("(set (reg:SI 73) (mem:SI (reg:SI 69)))");
    res_pat.rpo_blocks.push_back(std::move(b0));
    res_pat.rpo_blocks.push_back(std::move(b1));

    const StageStepOutput step = InvertInstantiateVirtualRegsWithChoices(res_pat, o2, {});
    EXPECT_FALSE(step.ok);
    EXPECT_EQ(step.conflict.failing_stage, PipelineStage::kStage13Expand);
    EXPECT_FALSE(step.conflict.is_global_conflict);
    EXPECT_EQ(step.conflict.blamed_blocks, (absl::btree_set<size_t>{1}));
    EXPECT_EQ(step.conflict.blamed_pseudos, (absl::btree_set<int>{69}));

    // Residual virtual reg inside `REG_NOTES` of block 1.
    res_pat.rpo_blocks[1].instructions[0] =
        "(set (reg:SI 73) (const_int 0)) (expr_list:REG_EQUAL (reg:SI 70) (nil))";
    res_pat.rpo_blocks[1].rtl_insns[0].canonical_pattern = res_pat.rpo_blocks[1].instructions[0];
    const StageStepOutput step_note = InvertInstantiateVirtualRegsWithChoices(res_pat, o2, {});
    EXPECT_FALSE(step_note.ok);
    EXPECT_FALSE(step_note.conflict.is_global_conflict);
    EXPECT_EQ(step_note.conflict.blamed_blocks, (absl::btree_set<size_t>{1}));
    EXPECT_EQ(step_note.conflict.blamed_pseudos, (absl::btree_set<int>{70}));
  }

  // 7. Out-of-image: malformed RTL pattern in block 1 -> minimal 1-block conflict blaming `{1}`.
  {
    RtlControlFlowGraph bad_rtl;
    bad_rtl.pass = RtlPassKind::kRtl;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 72) (const_int 1))");
    RtlBasicBlock b1;
    b1.id = 1;
    b1.AddPatternOnly("(not_valid_rtl_unclosed");
    bad_rtl.rpo_blocks.push_back(std::move(b0));
    bad_rtl.rpo_blocks.push_back(std::move(b1));

    const StageStepOutput step = InvertInstantiateVirtualRegsWithChoices(bad_rtl, o2, {});
    EXPECT_FALSE(step.ok);
    EXPECT_FALSE(step.conflict.is_global_conflict);
    EXPECT_EQ(step.conflict.blamed_blocks, (absl::btree_set<size_t>{1}));
  }

  // 8. Out-of-image: `CALL_INSN` carrying `REG_NOTES` (dropped by `gcc_context.cc:4666`)
  //    rejected by final forward replay with minimal 1-block conflict blaming `{0}`.
  {
    RtlControlFlowGraph call_with_notes = call_ok;
    call_with_notes.rpo_blocks[0].instructions[1] =
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] ) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))";
    call_with_notes.rpo_blocks[0].rtl_insns[1].canonical_pattern =
        call_with_notes.rpo_blocks[0].instructions[1];
    const StageStepOutput step = InvertInstantiateVirtualRegsWithChoices(call_with_notes, o2, {});
    EXPECT_FALSE(step.ok);
    EXPECT_FALSE(step.conflict.is_global_conflict);
    EXPECT_EQ(step.conflict.blamed_blocks, (absl::btree_set<size_t>{0}));
  }
}

TEST_F(InvertInstantiateVirtualRegsTest, PicSplitsS4PlusSrcBoundedSuffixCapAndInvalidRegNote) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const CompilationProfile o2_pic{.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-fpic"}};
  const CompilationProfile o0_pic{.optimize_level = 0, .c_flags = {"-O0", "-mips1", "-fpic"}};

  // 1. `-fpic` S1-PIC and S3-PIC collapse at BOTH `-O2` and `-O0`.
  const RtlControlFlowGraph pic_pre = MakeSingleBlockRtlCfg(
      {
          "(set (reg:SI 72) (plus:SI (reg:SI 69) "
          "(const:SI (plus:SI (symbol_ref:SI (\"g_arr\")) (const_int 40000)))))",
          "(set (reg:SI 73) (mem:SI (plus:SI (reg:SI 69) "
          "(const:SI (plus:SI (symbol_ref:SI (\"g_arr\")) (const_int 40000))))))",
      },
      /*outgoing_args_size=*/16, /*max_regno=*/74);
  for (const auto& [label, prof] : std::vector<std::pair<std::string, CompilationProfile>>{
           {"o2_pic", o2_pic}, {"o0_pic", o0_pic}}) {
    const RtlControlFlowGraph pic_post = RunLiveForward(pic_pre, prof);
    ASSERT_GT(pic_post.rpo_blocks[0].instructions.size(), 2u) << label;
    const StageStepOutput step = InvertInstantiateVirtualRegsWithChoices(pic_post, prof, {});
    ASSERT_TRUE(step.ok) << label << ": " << step.conflict.reason;
    EXPECT_EQ(step.cfg.rpo_blocks[0].instructions.size(), 2u) << label;
    EXPECT_EQ(step.cfg.sideband.max_regno, 74) << label;
    VerifyAllChoicesReplayLive(pic_post, prof, label);
  }

  // 2. S4 with `PLUS` source at both `offset == 0` and `offset == 16`.
  const RtlControlFlowGraph s4_zero_pre = MakeSingleBlockRtlCfg(
      {
          "(set (reg:SI 69) (plus:SI (reg:SI 72) (const_int 4)))",
      },
      /*outgoing_args_size=*/0, /*max_regno=*/73);
  const RtlControlFlowGraph s4_zero_post = RunLiveForward(s4_zero_pre, o2);
  ASSERT_EQ(s4_zero_post.rpo_blocks[0].instructions.size(), 2u);
  const StageStepOutput s4_zero_step =
      InvertInstantiateVirtualRegsWithChoices(s4_zero_post, o2, {});
  ASSERT_TRUE(s4_zero_step.ok) << s4_zero_step.conflict.reason;
  EXPECT_EQ(s4_zero_step.cfg.rpo_blocks[0].instructions.size(), 1u);
  EXPECT_EQ(s4_zero_step.cfg.sideband.max_regno, 73);
  VerifyAllChoicesReplayLive(s4_zero_post, o2, "s4_plus_src_zero_offset");

  const RtlControlFlowGraph s4_nonzero_pre = MakeSingleBlockRtlCfg(
      {
          "(set (reg:SI 70) (plus:SI (reg:SI 72) (const_int 8)))",
      },
      /*outgoing_args_size=*/16, /*max_regno=*/73);
  const RtlControlFlowGraph s4_nonzero_post = RunLiveForward(s4_nonzero_pre, o2);
  ASSERT_EQ(s4_nonzero_post.rpo_blocks[0].instructions.size(), 3u);
  const StageStepOutput s4_nonzero_step =
      InvertInstantiateVirtualRegsWithChoices(s4_nonzero_post, o2, {});
  ASSERT_TRUE(s4_nonzero_step.ok) << s4_nonzero_step.conflict.reason;
  EXPECT_EQ(s4_nonzero_step.cfg.rpo_blocks[0].instructions.size(), 1u);
  EXPECT_EQ(s4_nonzero_step.cfg.sideband.max_regno, 73);
  VerifyAllChoicesReplayLive(s4_nonzero_post, o2, "s4_plus_src_nonzero_offset");

  // 3. >8 splits in one function: `kCollapseVirtualRegSplit` caps alternatives at `<= 8`
  //    and every alternative replays cleanly in live GCC.
  std::vector<std::string_view> many_splits(10, "(set (mem:SI (reg:SI 72)) (reg:SI 69))");
  const RtlControlFlowGraph many_pre =
      MakeSingleBlockRtlCfg(many_splits, /*outgoing_args_size=*/16, /*max_regno=*/73);
  const RtlControlFlowGraph many_post = RunLiveForward(many_pre, o2);
  ASSERT_EQ(many_post.rpo_blocks[0].instructions.size(), 20u);
  const StageStepOutput many_step = InvertInstantiateVirtualRegsWithChoices(many_post, o2, {});
  ASSERT_TRUE(many_step.ok) << many_step.conflict.reason;
  EXPECT_EQ(many_step.cfg.rpo_blocks[0].instructions.size(), 10u);
  const ChoicePoint* split_cp = nullptr;
  for (const ChoicePoint& cp : many_step.choice_points) {
    if (ChoiceKindByte(cp.choice_id) == kChoiceKindSplit) {
      split_cp = &cp;
    }
  }
  ASSERT_NE(split_cp, nullptr);
  EXPECT_LE(split_cp->num_alternatives, 8u);
  EXPECT_GE(split_cp->num_alternatives, 2u);
  VerifyAllChoicesReplayLive(many_post, o2, "bounded_split_suffix_cap");

  // 4. Invalid `REG_NOTE` kind in block 1 -> minimal 1-block conflict blaming `{1}`.
  RtlControlFlowGraph bad_note;
  bad_note.pass = RtlPassKind::kRtl;
  RtlBasicBlock b0;
  b0.id = 0;
  b0.successors = {1};
  b0.AddPatternOnly("(set (reg:SI 72) (const_int 1))");
  RtlBasicBlock b1;
  b1.id = 1;
  b1.has_label = true;
  b1.AddPatternOnly("(set (reg:SI 73) (const_int 2)) (expr_list:REG_BOGUS (const_int 0) (nil))");
  bad_note.rpo_blocks.push_back(std::move(b0));
  bad_note.rpo_blocks.push_back(std::move(b1));
  const StageStepOutput bad_note_step = InvertInstantiateVirtualRegsWithChoices(bad_note, o2, {});
  EXPECT_FALSE(bad_note_step.ok);
  EXPECT_FALSE(bad_note_step.conflict.is_global_conflict);
  EXPECT_EQ(bad_note_step.conflict.blamed_blocks, (absl::btree_set<size_t>{1}));
}

// =============================================================================
// Full Shared Corpus Live Right-Inverse Sweep (4,928 Cases, 32 Shards)
// =============================================================================

class InvertInstantiateVirtualRegsCorpusTest
    : public InvertInstantiateVirtualRegsTest,
      public ::testing::WithParamInterface<RoundTripTestCase> {};

TEST_P(InvertInstantiateVirtualRegsCorpusTest, LiveRightInverseMatchesGccBitForBit) {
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

  // 1. Live in-process boundary right-inverse via `VerifySubfunctionBoundaryRightInverse`.
  const RightInverseResult boundary_res = verifier->VerifySubfunctionBoundaryRightInverse(*snap);
  EXPECT_TRUE(boundary_res.matches)
      << tc.test_name << " (VerifySubfunctionBoundaryRightInverse): " << boundary_res.diff_detail;

  // 2. Live in-process direct verifier via `VerifyInstantiateVirtualRegsRightInverse`.
  hooks->ApplyCompilationProfile(profile);
  const RightInverseResult direct_res =
      verifier->VerifyInstantiateVirtualRegsRightInverse(snap->post_state);
  EXPECT_TRUE(direct_res.matches) << tc.test_name << " (VerifyInstantiateVirtualRegsRightInverse): "
                                  << direct_res.diff_detail;
}

INSTANTIATE_TEST_SUITE_P(AllSharedCorpusCases, InvertInstantiateVirtualRegsCorpusTest,
                         ::testing::ValuesIn(GetSharedRoundTripTestCases()),
                         [](const ::testing::TestParamInfo<RoundTripTestCase>& info) {
                           return info.param.test_name;
                         });

}  // namespace
}  // namespace rom_nom_nom::lifter
