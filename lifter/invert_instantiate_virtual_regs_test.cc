#include "lifter/invert_instantiate_virtual_regs.h"

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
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

TEST_F(InvertInstantiateVirtualRegsTest,
       ClassB1S1ZeroPreOffsetB2MultiBlockSplitSuppressionB3RegNotesSetDest) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  // 1. Class B1: Matcher S1 with `c_pre == 0` at `outgoing_args_size == 32768`.
  //    `(set (reg:SI 72) (plus:SI (reg:SI 69) (const_int 0)))` takes `case PLUS:` S1
  //    (`function.c:2793-2796`, 1 temp `r73`), whereas bare `(reg:SI 69)` would take
  //    `case REG:` S2b (`force_operand`, 2 temps `r73..r74`). Must collapse back to
  //    `(plus:SI (reg:SI 69) (const_int 0))` and replay bit-for-bit in live GCC.
  {
    const RtlControlFlowGraph s1_zero_pre = MakeSingleBlockRtlCfg(
        {
            "(set (reg:SI 72) (plus:SI (reg:SI 69) (const_int 0)))",
            "(set (mem:SI (reg:SI 4 a0)) (reg:SI 72))",
            "(set (reg/i:SI 2 v0) (reg:SI 72))",
            "(use (reg/i:SI 2 v0))",
        },
        /*outgoing_args_size=*/32768, /*max_regno=*/73);
    const RtlControlFlowGraph s1_zero_post = RunLiveForward(s1_zero_pre, o2);
    ASSERT_EQ(s1_zero_post.rpo_blocks[0].instructions.size(), 5u);
    ASSERT_EQ(s1_zero_post.sideband.max_regno, 74);

    const StageStepOutput step = InvertInstantiateVirtualRegsWithChoices(s1_zero_post, o2, {});
    ASSERT_TRUE(step.ok) << step.conflict.reason;
    ASSERT_EQ(step.cfg.rpo_blocks[0].instructions.size(), 4u);
    EXPECT_EQ(step.cfg.rpo_blocks[0].instructions[0],
              "(set (reg:SI 72) (plus:SI (reg:SI 69) (const_int 0)))");
    EXPECT_EQ(step.cfg.sideband.max_regno, 73);
    VerifyAllChoicesReplayLive(s1_zero_post, o2, "class_b1_s1_c_pre_zero_32768");
  }

  // 2. Class B2: 2-block split suffix spanning blocks `{0, 1}`. Suppressing block 0
  //    via `guidance.suppress_choice_blocks = {0}` MUST suppress `kCollapseVirtualRegSplit`
  //    so zero emitted choices touch block 0, while block-1-only choices remain intact.
  {
    RtlControlFlowGraph two_blk_pre;
    two_blk_pre.pass = RtlPassKind::kRtl;
    two_blk_pre.sideband.outgoing_args_size = 16;
    two_blk_pre.sideband.max_regno = 74;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (mem:SI (reg:SI 72)) (reg:SI 69))");

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.AddPatternOnly("(set (mem:SI (reg:SI 73)) (reg:SI 69))");
    b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 71) (const_int 4))) (reg:SI 72))");
    two_blk_pre.rpo_blocks.push_back(std::move(b0));
    two_blk_pre.rpo_blocks.push_back(std::move(b1));

    const RtlControlFlowGraph two_blk_post = RunLiveForward(two_blk_pre, o2);
    ASSERT_EQ(two_blk_post.rpo_blocks[0].instructions.size(), 2u);
    ASSERT_EQ(two_blk_post.rpo_blocks[1].instructions.size(), 3u);

    const StageStepOutput full = InvertInstantiateVirtualRegsWithChoices(two_blk_post, o2, {});
    ASSERT_TRUE(full.ok) << full.conflict.reason;
    const ChoicePoint* split_cp = nullptr;
    for (const ChoicePoint& cp : full.choice_points) {
      if (ChoiceKindByte(cp.choice_id) == kChoiceKindSplit) {
        split_cp = &cp;
      }
    }
    ASSERT_NE(split_cp, nullptr);
    EXPECT_EQ(split_cp->scope.block_indices, (absl::btree_set<size_t>{0, 1}));
    EXPECT_EQ(split_cp->num_alternatives, 3u);
    VerifyAllChoicesReplayLive(two_blk_post, o2, "class_b2_two_block_split_unsuppressed");

    StageGuidance suppress_b0;
    suppress_b0.suppress_choice_blocks.insert(0);
    const StageStepOutput sup =
        InvertInstantiateVirtualRegsWithChoices(two_blk_post, o2, {}, suppress_b0);
    ASSERT_TRUE(sup.ok) << sup.conflict.reason;
    bool saw_b1_mem_choice = false;
    for (const ChoicePoint& cp : sup.choice_points) {
      EXPECT_FALSE(cp.scope.block_indices.contains(0))
          << "Choice " << cp.debug_label << " leaked into suppressed block 0";
      EXPECT_NE(ChoiceKindByte(cp.choice_id), kChoiceKindSplit)
          << "Multi-block split choice should be suppressed when block 0 is suppressed";
      if (ChoiceKindByte(cp.choice_id) == kChoiceKindSpMem &&
          cp.scope.block_indices == absl::btree_set<size_t>{1}) {
        saw_b1_mem_choice = true;
      }
    }
    EXPECT_TRUE(saw_b1_mem_choice);
    VerifyPreCandidateLive(sup.cfg, two_blk_post, o2, "class_b2_suppressed_b0_replay");
  }

  // 3. Class B3: `SET` inside `REG_NOTES` (`extra_insns == 0`) MUST NEVER rewrite
  //    `SET_DEST` (`$fp`/`argp`/`$sp`) to a virtual register (`function.c:2702-2704`
  //    aborts), while non-`SET_DEST` virtual-reg expressions inside `SET_SRC` still
  //    uninstantiate and replay cleanly in live GCC.
  {
    const RtlControlFlowGraph reg_note_set_zero = MakeSingleBlockRtlCfg(
        {
            "(set (reg:SI 73) (reg:SI 72)) "
            "(expr_list:REG_EQUAL (set (reg:SI 30 $fp) (reg:SI 72)) (nil))",
            "(set (reg:SI 74) (reg:SI 72)) "
            "(expr_list:REG_EQUAL (set (reg:SI 0 argp) (reg:SI 72)) (nil))",
            "(set (reg:SI 75) (reg:SI 72)) "
            "(expr_list:REG_EQUAL (set (reg:SI 29 sp) (reg:SI 72)) (nil))",
        },
        /*outgoing_args_size=*/0, /*max_regno=*/76);
    const StageStepOutput step0 =
        InvertInstantiateVirtualRegsWithChoices(reg_note_set_zero, o2, {});
    ASSERT_TRUE(step0.ok) << step0.conflict.reason;
    EXPECT_EQ(step0.cfg.rpo_blocks[0].instructions[0],
              "(set (reg:SI 73) (reg:SI 72)) "
              "(expr_list:REG_EQUAL (set (reg:SI 30 $fp) (reg:SI 72)) (nil))");
    EXPECT_EQ(step0.cfg.rpo_blocks[0].instructions[1],
              "(set (reg:SI 74) (reg:SI 72)) "
              "(expr_list:REG_EQUAL (set (reg:SI 0 argp) (reg:SI 72)) (nil))");
    EXPECT_EQ(step0.cfg.rpo_blocks[0].instructions[2],
              "(set (reg:SI 75) (reg:SI 72)) "
              "(expr_list:REG_EQUAL (set (reg:SI 29 sp) (reg:SI 72)) (nil))");
    EXPECT_TRUE(step0.choice_points.empty());
    VerifyAllChoicesReplayLive(reg_note_set_zero, o2, "class_b3_reg_notes_set_dest_zero");

    // Also verify `SET_SRC` inside a `REG_EQUAL (set $fp ...)` still uninstantiates cleanly
    // when `outgoing_args_size = 16`, while `SET_DEST` stays `$fp`.
    const RtlControlFlowGraph reg_note_set_src = MakeSingleBlockRtlCfg(
        {
            "(set (reg:SI 73) (reg:SI 72)) "
            "(expr_list:REG_EQUAL (set (reg:SI 30 $fp) (plus:SI (reg:SI 30 $fp) (const_int 16))) "
            "(nil))",
        },
        /*outgoing_args_size=*/16, /*max_regno=*/74);
    const StageStepOutput step16 =
        InvertInstantiateVirtualRegsWithChoices(reg_note_set_src, o2, {});
    ASSERT_TRUE(step16.ok) << step16.conflict.reason;
    EXPECT_EQ(step16.cfg.rpo_blocks[0].instructions[0],
              "(set (reg:SI 73) (reg:SI 72)) "
              "(expr_list:REG_EQUAL (set (reg:SI 30 $fp) (reg:SI 69)) (nil))");
    VerifyAllChoicesReplayLive(reg_note_set_src, o2, "class_b3_reg_notes_set_src_16");
  }
}

TEST_F(InvertInstantiateVirtualRegsTest, MalformedMultiOutputParallelAsmOperandsRejected) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  struct BadCase {
    const char* label;
    const char* sexpr;
  };
  static constexpr BadCase kCases[] = {
      // 1. Mismatched input exprs with arm 0 strictly deeper than arm 1
      //    (uninstantiates to `(mem (plus (reg 69) 4))` vs `(mem (reg 69))`).
      {
          "mismatched_input_expr_deeper_arm0",
          "(parallel[ "
          "(set (reg:SI 72) (asm_operands/v:SI (\"nop\") (\"=r\") 0 "
          "[ (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 20))) ] [ (asm_input:SI (\"m\")) ] "
          "(\"t.c\") 1)) "
          "(set (reg:SI 73) (asm_operands/v:SI (\"nop\") (\"=r\") 1 "
          "[ (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 16))) ] [ (asm_input:SI (\"m\")) ] "
          "(\"t.c\") 1)) "
          "] )",
      },
      // 2. Mismatched input constraints (`"m"` vs `"r"`).
      {
          "mismatched_input_constraint",
          "(parallel[ "
          "(set (reg:SI 72) (asm_operands/v:SI (\"nop\") (\"=r\") 0 "
          "[ (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 16))) ] [ (asm_input:SI (\"m\")) ] "
          "(\"t.c\") 1)) "
          "(set (reg:SI 73) (asm_operands/v:SI (\"nop\") (\"=r\") 1 "
          "[ (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 16))) ] [ (asm_input:SI (\"r\")) ] "
          "(\"t.c\") 1)) "
          "] )",
      },
      // 3. Mismatched template strings (`"nop"` vs `"move %0,%1"`).
      {
          "mismatched_template_string",
          "(parallel[ "
          "(set (reg:SI 72) (asm_operands/v:SI (\"nop\") (\"=r\") 0 "
          "[ (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 16))) ] [ (asm_input:SI (\"m\")) ] "
          "(\"t.c\") 1)) "
          "(set (reg:SI 73) (asm_operands/v:SI (\"move %0,%1\") (\"=r\") 1 "
          "[ (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 16))) ] [ (asm_input:SI (\"m\")) ] "
          "(\"t.c\") 1)) "
          "] )",
      },
      // 4. `argp` vs `$0` input mismatch (`(mem (reg 0 argp))` vs `(mem (reg 0 $0))`).
      {
          "argp_vs_zero_input_mismatch",
          "(parallel[ "
          "(set (reg:SI 72) (asm_operands/v:SI (\"nop\") (\"=r\") 0 "
          "[ (mem:SI (reg:SI 0 argp)) ] [ (asm_input:SI (\"m\")) ] (\"t.c\") 1)) "
          "(set (reg:SI 73) (asm_operands/v:SI (\"nop\") (\"=r\") 1 "
          "[ (mem:SI (reg:SI 0 $0)) ] [ (asm_input:SI (\"m\")) ] (\"t.c\") 1)) "
          "] )",
      },
  };

  for (const BadCase& tc : kCases) {
    const RtlControlFlowGraph bad_post =
        MakeSingleBlockRtlCfg({tc.sexpr}, /*outgoing_args_size=*/16, /*max_regno=*/74);
    const StageStepOutput step = InvertInstantiateVirtualRegsWithChoices(bad_post, o2, {});
    EXPECT_FALSE(step.ok) << tc.label;
    EXPECT_FALSE(InvertInstantiateVirtualRegsCfg(bad_post, o2).ok()) << tc.label;
  }
}

TEST_F(InvertInstantiateVirtualRegsTest, CollapsesO0AndO1SynthMultInPlaceAccumReuseSplits) {
  const std::vector<std::pair<std::string, CompilationProfile>> profiles = {
      {"o0", CompilationProfile{.optimize_level = 0, .c_flags = {"-O0", "-mips1"}}},
      {"o1", CompilationProfile{.optimize_level = 1, .c_flags = {"-O1", "-mips1"}}},
  };
  const std::vector<std::pair<std::string, std::string_view>> mult_cases = {
      {"mult_3",
       "(set (reg:SI 73) (mem:SI (plus:SI (plus:SI (reg:SI 69) "
       "(mult:SI (reg:SI 72) (const_int 3))) (const_int 4))))"},
      {"mult_12",
       "(set (reg:SI 73) (mem:SI (plus:SI (plus:SI (reg:SI 69) "
       "(mult:SI (reg:SI 72) (const_int 12))) (const_int 4))))"},
  };

  for (const auto& [prof_name, prof] : profiles) {
    for (const auto& [case_name, pre_pat] : mult_cases) {
      const std::string label = absl::StrCat(prof_name, "_", case_name);
      const RtlControlFlowGraph orig_pre =
          MakeSingleBlockRtlCfg({pre_pat}, /*outgoing_args_size=*/16, /*max_regno=*/74);
      const RtlControlFlowGraph post = RunLiveForward(orig_pre, prof);
      // `-O0`/`-O1` `synth_mult` S3 expands into >= 6 insns (`*3`: 6, `*12`: 7) with
      // in-place `accum` reuse and a burnt pseudo `r74`.
      ASSERT_GE(post.rpo_blocks[0].instructions.size(), 6u) << label;
      ASSERT_GT(post.sideband.max_regno, 74) << label;

      const StageStepOutput step = InvertInstantiateVirtualRegsWithChoices(post, prof, {});
      ASSERT_TRUE(step.ok) << label << ": " << step.conflict.reason;
      // Must collapse all helper insns back to a single pre-pass instruction restoring
      // `(reg:SI 69)` and reclaiming `[t_burnt, t_max]`.
      ASSERT_EQ(step.cfg.rpo_blocks[0].instructions.size(), 1u) << label;
      EXPECT_EQ(step.cfg.rpo_blocks[0].instructions[0], pre_pat) << label;
      EXPECT_EQ(step.cfg.sideband.max_regno, 74) << label;

      hooks->ApplyCompilationProfile(prof);
      const RightInverseResult res = verifier->VerifyInstantiateVirtualRegsRightInverse(post);
      EXPECT_TRUE(res.matches) << label << ": " << res.diff_detail;
      VerifyAllChoicesReplayLive(post, prof, label);
    }
  }
}

TEST_F(InvertInstantiateVirtualRegsTest, PreservesInImageZeroOffsetFrameAndArgPointerPlus) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  struct ZeroPlusCase {
    const char* label;
    const char* pattern;
  };
  static constexpr ZeroPlusCase kCases[] = {
      {"fp_plus_zero_set", "(set (reg:SI 72) (plus:SI (reg:SI 30 $fp) (const_int 0)))"},
      {"fp_plus_zero_mem", "(set (reg:SI 72) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 0))))"},
      {"argp_plus_zero_set", "(set (reg:SI 72) (plus:SI (reg:SI 0 argp) (const_int 0)))"},
      {"reg_equal_nested_fp_plus_zero",
       "(set (reg:SI 72) (reg:SI 73)) "
       "(expr_list:REG_EQUAL (plus:SI (plus:SI (reg:SI 30 $fp) (reg:SI 74)) (const_int 0)) (nil))"},
  };

  for (int out_args : {0, 16}) {
    for (const ZeroPlusCase& tc : kCases) {
      const std::string label = absl::StrCat(tc.label, "_out", out_args);
      const RtlControlFlowGraph post =
          MakeSingleBlockRtlCfg({tc.pattern}, /*outgoing_args_size=*/out_args, /*max_regno=*/75);
      // Confirm input really is in the image of live GCC `instantiate_virtual_regs`.
      const RtlControlFlowGraph live_id = RunLiveForward(post, o2);
      ASSERT_TRUE(live_id.CompareAgainst(post).MatchesExactly())
          << label << ": input not in live GCC image";

      const StageStepOutput step = InvertInstantiateVirtualRegsWithChoices(post, o2, {});
      ASSERT_TRUE(step.ok) << label << ": " << step.conflict.reason;
      const absl::StatusOr<RtlControlFlowGraph> cfg_res = InvertInstantiateVirtualRegsCfg(post, o2);
      ASSERT_TRUE(cfg_res.ok()) << label << ": " << cfg_res.status();

      hooks->ApplyCompilationProfile(o2);
      const RightInverseResult res = verifier->VerifyInstantiateVirtualRegsRightInverse(post);
      EXPECT_TRUE(res.matches) << label << ": " << res.diff_detail;
      VerifyAllChoicesReplayLive(post, o2, label);
    }
  }
}

TEST_F(InvertInstantiateVirtualRegsTest, RejectsExtremeOutgoingArgsSizeAndMaxIntRegnoWithoutUb) {
  const CompilationProfile abicalls{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips1", "-mabicalls"}};
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  // 1. `outgoing_args_size = INT_MAX` under `-mabicalls` (`+8` would overflow `int`).
  {
    const RtlControlFlowGraph extreme_out = MakeSingleBlockRtlCfg(
        {"(set (reg:SI 72) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 16))))"},
        /*outgoing_args_size=*/std::numeric_limits<int>::max(), /*max_regno=*/73);
    const StageStepOutput step = InvertInstantiateVirtualRegsWithChoices(extreme_out, abicalls, {});
    EXPECT_FALSE(step.ok);
    EXPECT_TRUE(step.conflict.is_global_conflict);
    EXPECT_FALSE(InvertInstantiateVirtualRegsCfg(extreme_out, abicalls).ok());
  }

  // 2. `(reg:SI 2147483647)` (`INT_MAX` regno) in pattern: must cleanly reject without
  //    `r + 1` overflow or `for (int r = ...; r <= INT_MAX; ++r)` infinite loop.
  {
    const RtlControlFlowGraph max_reg = MakeSingleBlockRtlCfg(
        {
            "(set (reg:SI 2147483647) (const_int 40000))",
            "(set (reg:SI 72) (plus:SI (reg:SI 30 $fp) (reg:SI 2147483647)))",
        },
        /*outgoing_args_size=*/0, /*max_regno=*/0);
    const StageStepOutput step = InvertInstantiateVirtualRegsWithChoices(max_reg, o2, {});
    EXPECT_FALSE(step.ok);
    EXPECT_FALSE(InvertInstantiateVirtualRegsCfg(max_reg, o2).ok());
  }

  // 3. `INT_MAX` regno in `sideband.pointer_regnos` and `REG_NOTES`.
  {
    const RtlControlFlowGraph bad_sb = MakeSingleBlockRtlCfg(
        {"(set (reg:SI 72) (reg:SI 4 a0))"}, /*outgoing_args_size=*/0, /*max_regno=*/73,
        /*pointer_regnos=*/{std::numeric_limits<int>::max()});
    EXPECT_FALSE(InvertInstantiateVirtualRegsCfg(bad_sb, o2).ok());

    const RtlControlFlowGraph bad_note =
        MakeSingleBlockRtlCfg({"(set (reg:SI 72) (reg:SI 4 a0)) "
                               "(expr_list:REG_EQUAL (reg:SI 2147483647) (nil))"},
                              /*outgoing_args_size=*/0, /*max_regno=*/73);
    EXPECT_FALSE(InvertInstantiateVirtualRegsCfg(bad_note, o2).ok());
  }
}

TEST_F(InvertInstantiateVirtualRegsTest, UnwindForceOperandChainTailRegEqualMultAndPrivacyFilter) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  // 1. `tail` has a `kMult` `REG_EQUAL` shortcut with in-place `t_out` (`r74`)
  //    reuse AND a live non-private input pseudo (`r72`, also inside `REG_EQUAL`),
  //    immediately before a consumer using `r74`: unwinding on `tail` must filter
  //    `r72` cleanly, unwind `r74` without failing or mis-collapsing, and replay
  //    bit-for-bit in live GCC.
  const RtlControlFlowGraph tail_mult_cfg = MakeSingleBlockRtlCfg(
      {
          "(set (reg:SI 72) (reg:SI 4 a0))",
          "(set (reg:SI 74) (ashift:SI (reg:SI 72) (const_int 1)))",
          "(set (reg:SI 74) (plus:SI (reg:SI 74) (reg:SI 72))) "
          "(expr_list:REG_EQUAL (mult:SI (reg:SI 72) (const_int 3)) (nil))",
          "(set (reg:SI 73) (plus:SI (reg:SI 30 $fp) (reg:SI 74)))",
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 73) (reg:SI 72)))",
          "(use (reg/i:SI 2 v0))",
      },
      /*outgoing_args_size=*/16, /*max_regno=*/75);
  const StageStepOutput step_mult = InvertInstantiateVirtualRegsWithChoices(tail_mult_cfg, o2, {});
  ASSERT_TRUE(step_mult.ok) << step_mult.conflict.reason;
  VerifyAllChoicesReplayLive(tail_mult_cfg, o2, "tail_reg_equal_mult_privacy");

  // 2. `tail` has a constant `REG_EQUAL` whose RHS references a non-private live
  //    pseudo (`r72`) alongside a private temp (`r74`): `r72` must not pollute
  //    `pending_subtemps` and block clean inversion/replay.
  const RtlControlFlowGraph tail_const_cfg = MakeSingleBlockRtlCfg(
      {
          "(set (reg:SI 72) (reg:SI 4 a0))",
          "(set (reg:SI 74) (const_int 40000))",
          "(set (reg:SI 75) (plus:SI (reg:SI 74) (reg:SI 72))) "
          "(expr_list:REG_EQUAL (const_int 40000) (nil))",
          "(set (reg:SI 73) (plus:SI (reg:SI 30 $fp) (reg:SI 75)))",
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 73) (reg:SI 72)))",
          "(use (reg/i:SI 2 v0))",
      },
      /*outgoing_args_size=*/0, /*max_regno=*/76);
  const StageStepOutput step_const =
      InvertInstantiateVirtualRegsWithChoices(tail_const_cfg, o2, {});
  ASSERT_TRUE(step_const.ok) << step_const.conflict.reason;
  VerifyAllChoicesReplayLive(tail_const_cfg, o2, "tail_reg_equal_const_privacy");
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

// =============================================================================
// Independent Blind Checkpoint F3 Held-Out Corpus (20 Functions x 7 = 140 Cases)
// =============================================================================

struct HeldOutIvrCase {
  const char* test_name;
  const char* function_name;
  const char* original_c;
};

constexpr HeldOutIvrCase kHeldOutIvrCases[20] = {
    /* 01: Large local struct crossing +32767 with var_offset=32 (SImode/HImode/QImode boundary + S1
       addsi3 overflow on &field). */
    {
        "BlindIvr01LargeFrameBoundaryCross",
        "blind_ivr_01_large_frame_boundary_cross",
        R"c(
struct BoundaryBox01 {
  unsigned char pad[32732];
  union {
    struct {
      int lo;
      int hi;
    } pair;
    struct {
      short s0;
      unsigned char b2;
      unsigned char b3;
      int hi2;
    } sub;
  } edge;
  int w_32740;
  int w_32744;
  int w_32748[5];
  int w_32768;
  int w_32772;
};

extern int ext_ptr_sink8_01(unsigned char *, int *, int *, short *,
                            int, int, int, int);
extern int ext_sink8_01(int, int, int, int, int, int, int, int);

int blind_ivr_01_large_frame_boundary_cross(int idx, int seed, int delta) {
  struct BoundaryBox01 box;
  int safe_idx;
  int r1;
  int r2;

  safe_idx = idx & 32703;
  box.pad[0] = (unsigned char)(seed & 0xff);
  box.pad[safe_idx] = (unsigned char)((seed + delta) & 0xff);
  box.edge.pair.lo = seed + 1;
  box.edge.sub.b3 = (unsigned char)((seed ^ 0x5a) & 0xff);
  box.edge.pair.hi = seed + delta * 3;
  box.w_32740 = seed - delta;
  box.w_32744 = (seed ^ delta) + 7;
  box.w_32748[0] = seed + 11;
  box.w_32748[1] = seed + 13;
  box.w_32748[4] = seed + 17;
  box.w_32768 = seed * 3 + 19;
  box.w_32772 = delta * 5 + 23;

  r1 = ext_ptr_sink8_01(&box.pad[safe_idx], &box.edge.pair.hi, &box.w_32768,
                        &box.edge.sub.s0, box.edge.pair.lo,
                        (int)box.edge.sub.b3, box.w_32748[4], box.w_32772);
  r2 = ext_sink8_01(r1, box.edge.pair.lo, box.edge.pair.hi, box.w_32740,
                    box.w_32744, box.w_32748[1], box.w_32768, box.w_32772);
  return r1 + r2 + (int)box.pad[safe_idx] + (int)box.edge.sub.b3 +
         box.w_32748[4] + box.w_32768;
}
)c",
    },

    /* 02: DFmode (double) and DImode (long long) slots straddling 32760..32800 with var_offset=24 +
       volatile tail slots. */
    {
        "BlindIvr02DoubleLongLongBoundary32k",
        "blind_ivr_02_double_long_long_boundary_32k",
        R"c(
struct WideBoundary02 {
  unsigned char pad[32728];
  double d_32728;
  double d_32736;
  double d_32744;
  long long ll_32752;
  long long ll_32760;
  double d_32768;
  long long ll_32776;
};

extern double ext_wide_sink6_02(unsigned char *, double *, long long *,
                                int, int, int);

double blind_ivr_02_double_long_long_boundary_32k(int a, int b, double scale) {
  struct WideBoundary02 wb;
  volatile double vd_tail;
  volatile long long vll_tail;
  unsigned long long ua;
  unsigned long long ub;
  double r1;
  double r2;
  int idx;

  idx = a & 1023;
  ua = (unsigned long long)(unsigned int)a;
  ub = (unsigned long long)(unsigned int)b;

  wb.pad[idx] = (unsigned char)((a ^ b) & 0xff);
  wb.d_32728 = scale * 1.25 + (double)a;
  wb.d_32736 = wb.d_32728 * 0.5 - (double)b;
  wb.d_32744 = wb.d_32736 + scale * 2.5;
  wb.ll_32752 = (long long)((ua << 32) | ub);
  wb.ll_32760 = wb.ll_32752 + (long long)(a * 17 + b);
  wb.d_32768 = wb.d_32744 * 1.5 + 0.75;
  wb.ll_32776 = (wb.ll_32760 ^ (wb.ll_32752 >> 5)) + (long long)idx;

  vd_tail = wb.d_32744 + wb.d_32768;
  vll_tail = wb.ll_32752 + wb.ll_32776;

  r1 = ext_wide_sink6_02(&wb.pad[idx], &wb.d_32736, &wb.ll_32752, a, b, idx);
  r2 = ext_wide_sink6_02(&wb.pad[0], &wb.d_32744, &wb.ll_32760,
                         (int)(wb.ll_32776 & 0xffff), (int)(vll_tail & 0xffff),
                         a ^ b);
  return r1 + r2 + wb.d_32736 + wb.d_32744 + wb.d_32768 + vd_tail +
         (double)(int)(wb.ll_32760 & 0x7fff);
}
)c",
    },

    /* 03: >65KB local frame (two >32KB arrays + tail struct) with dynamic &arr[idx] and 7-arg calls
       (var_offset=32). */
    {
        "BlindIvr03HugeFrameAndDynamicAddr",
        "blind_ivr_03_huge_frame_and_dynamic_addr",
        R"c(
struct TailMeta03 {
  int a;
  int b;
  int c;
  int d;
};

extern int ext_huge_sink7_03(int *, int *, int *, int *, int, int, int);

int blind_ivr_03_huge_frame_and_dynamic_addr(int i, int j, int val) {
  int table_a[8196];
  int table_b[8200];
  struct TailMeta03 tail;
  int *addr_cache[4];
  int ia;
  int ib;
  int s1;
  int s2;

  ia = i & 8191;
  ib = j & 8191;

  table_a[0] = val;
  table_a[ia] = val + i;
  table_a[8188] = val + 8188;
  table_a[8195] = val + 8195;

  table_b[0] = val - j;
  table_b[ib] = val ^ j;
  table_b[8199] = val + i + j;

  tail.a = table_a[ia] + 1;
  tail.b = table_b[ib] + 2;
  tail.c = table_a[8195] ^ table_b[8199];
  tail.d = tail.a + tail.b;

  addr_cache[0] = &table_a[ia];
  addr_cache[1] = &table_a[8192];
  addr_cache[2] = &table_b[ib];
  addr_cache[3] = &tail.c;

  s1 = ext_huge_sink7_03(addr_cache[0], addr_cache[1], addr_cache[2],
                         addr_cache[3], ia, ib, tail.d);
  s2 = ext_huge_sink7_03(&table_a[8195], &table_b[0], &tail.a, &tail.d,
                         s1, table_a[8188], table_b[8199]);
  return s1 + s2 + *addr_cache[0] + *addr_cache[2] + tail.c + tail.d;
}
)c",
    },

    /* 04: Leaf __builtin_alloca (variable + constant size, dynamic_offset=0, var_offset=0) + fixed
       local array + volatile ptr. */
    {
        "BlindIvr04AllocaLeafDynamicZero",
        "blind_ivr_04_alloca_leaf_dynamic_zero",
        R"c(
int blind_ivr_04_alloca_leaf_dynamic_zero(int n, int seed) {
  int fixed_lut[16];
  int *dyn_var;
  short *dyn_fixed;
  int * volatile vp_dyn;
  unsigned int count;
  unsigned int bytes;
  unsigned int i;
  int acc;

  count = (unsigned int)(n & 31) + 4U;
  bytes = count * 4U;

  dyn_var = (int *)__builtin_alloca(bytes);
  dyn_fixed = (short *)__builtin_alloca(64U);
  vp_dyn = dyn_var;

  for (i = 0U; i < 16U; ++i) {
    fixed_lut[i] = (int)(i * 3U) ^ seed;
  }
  for (i = 0U; i < count; ++i) {
    dyn_var[i] = fixed_lut[i & 15U] + (int)i * 7;
  }
  for (i = 0U; i < 32U; ++i) {
    dyn_fixed[i] = (short)((seed + (int)i * 5) & 0x3fff);
  }

  acc = 0;
  for (i = 0U; i < count; ++i) {
    acc += vp_dyn[i] ^ (int)dyn_fixed[i & 31U];
    acc += fixed_lut[(i + 3U) & 15U];
  }
  return acc + dyn_var[count - 1U] + (int)dyn_fixed[31];
}
)c",
    },

    /* 05: Non-leaf __builtin_alloca + 6/8-arg calls (dynamic_offset=32); direct stores to global,
       volatile, struct, array, stack args (S2). */
    {
        "BlindIvr05AllocaNonLeafSixArgs",
        "blind_ivr_05_alloca_non_leaf_six_args",
        R"c(
struct DynHolder05 {
  int tag;
  unsigned char *buf;
  int *ints;
};

extern int *g_dyn_ptr_05;
extern int * volatile g_vol_dyn_05;
extern int ext_dyn_sink6_05(int, int, int, int, int *, unsigned char *);
extern int ext_dyn_sink8_05(int *, int *, unsigned char *, int *,
                            int, int, int *, int);

int blind_ivr_05_alloca_non_leaf_six_args(int n, int k, int seed) {
  struct DynHolder05 holder;
  int * volatile v_local;
  int *ptr_slots[3];
  unsigned int sz1;
  unsigned int sz2;
  unsigned int sz3;
  int idx;
  int r1;
  int r2;

  sz1 = ((unsigned int)(n & 15) + 4U) * 4U;
  sz2 = ((unsigned int)(k & 15) + 4U) * 4U;
  sz3 = ((unsigned int)((n + k) & 31) + 16U);
  idx = (n ^ k) & 3;

  g_dyn_ptr_05 = (int *)__builtin_alloca(sz1);
  g_vol_dyn_05 = (int *)__builtin_alloca(sz2);
  v_local = (int *)__builtin_alloca(sz2);
  holder.tag = seed;
  holder.buf = (unsigned char *)__builtin_alloca(sz3);
  holder.ints = (int *)__builtin_alloca(sz1);
  ptr_slots[0] = g_dyn_ptr_05;
  ptr_slots[1] = (int *)__builtin_alloca(sz1);
  ptr_slots[2] = v_local;

  g_dyn_ptr_05[idx] = seed + 1;
  g_vol_dyn_05[idx] = seed + 2;
  v_local[idx] = seed + 3;
  holder.buf[idx] = (unsigned char)(seed & 0xff);
  holder.buf[idx + 4] = (unsigned char)((seed + k) & 0xff);
  holder.ints[idx] = seed ^ k;
  ptr_slots[1][idx] = seed * 3;

  r1 = ext_dyn_sink6_05(n, k, seed, holder.tag,
                        (int *)__builtin_alloca(sz2), holder.buf + idx);
  r2 = ext_dyn_sink8_05(ptr_slots[0], ptr_slots[1], holder.buf, holder.ints,
                        r1, idx, v_local, seed);
  return r1 + r2 + g_dyn_ptr_05[idx] + v_local[idx] + holder.ints[idx] +
         (int)holder.buf[idx + 4];
}
)c",
    },

    /* 06: Multiple __builtin_alloca calls inside if/else branches and a bounded loop + fixed local
       array + 7-arg loop calls. */
    {
        "BlindIvr06AllocaBranchesAndLoops",
        "blind_ivr_06_alloca_branches_and_loops",
        R"c(
extern int ext_mix_sink7_06(int *, int *, int, int, int, int, int);

int blind_ivr_06_alloca_branches_and_loops(int mode, int n, int seed) {
  int fixed_buf[32];
  int *branch_buf;
  int *iter_buf;
  unsigned int b_sz;
  unsigned int step_sz;
  int count;
  int i;
  int j;
  int acc;

  for (i = 0; i < 32; ++i) {
    fixed_buf[i] = seed + i * 5;
  }

  if (mode & 1) {
    b_sz = ((unsigned int)(n & 15) + 4U) * 4U;
    branch_buf = (int *)__builtin_alloca(b_sz);
    branch_buf[0] = seed ^ 0x1111;
    branch_buf[1] = mode + n;
    branch_buf[2] = fixed_buf[3];
    branch_buf[3] = seed + 7;
  } else {
    b_sz = ((unsigned int)(n & 7) + 8U) * 4U;
    branch_buf = (int *)__builtin_alloca(b_sz);
    branch_buf[0] = seed ^ 0x2222;
    branch_buf[1] = mode - n;
    branch_buf[2] = fixed_buf[7];
    branch_buf[3] = seed - 9;
  }

  count = (n & 3) + 1;
  acc = branch_buf[0] + branch_buf[1];
  for (i = 0; i < count; ++i) {
    step_sz = (unsigned int)((i + 4) * 4);
    iter_buf = (int *)__builtin_alloca(step_sz);
    for (j = 0; j < i + 4; ++j) {
      iter_buf[j] = fixed_buf[(i * 4 + j) & 31] ^ acc;
    }
    acc += ext_mix_sink7_06(iter_buf, branch_buf, fixed_buf[i & 31],
                            i, mode, count, acc);
    fixed_buf[(i + 8) & 31] = iter_buf[0] + acc;
  }
  return acc + branch_buf[2] + branch_buf[3] + fixed_buf[9];
}
)c",
    },

    /* 07: Bare virtual_stack_vars_rtx (&first_local, offset 0) + offsets stored into globals (-G
       8), local/remote MEM, and args 1..6 (S2). */
    {
        "BlindIvr07AddrOfLocalMemStoreS2",
        "blind_ivr_07_addr_of_local_mem_store_s2",
        R"c(
struct SmallRec07 {
  int x;
  int y;
  short z;
};

extern int *g_ptr_a_07;
extern int *g_ptr_b_07;
extern int ext_ptr6_07(int *, int *, int *, int *, int *, int *);

int blind_ivr_07_addr_of_local_mem_store_s2(int **out_ptrs, int a, int b) {
  int first_local;
  int second_local;
  int arr[8];
  struct SmallRec07 rec;
  int *local_ptrs[4];
  int r1;
  int r2;

  first_local = a + 1;
  second_local = b + 2;
  arr[0] = a ^ b;
  arr[3] = a + b;
  arr[5] = a - b;
  rec.x = a * 3;
  rec.y = b * 5;
  rec.z = (short)((a + b) & 0x7ff);

  g_ptr_a_07 = &first_local;
  g_ptr_b_07 = &second_local;
  out_ptrs[0] = &first_local;
  out_ptrs[1] = &arr[0];
  out_ptrs[2] = &arr[5];
  out_ptrs[3] = &rec.y;
  local_ptrs[0] = &first_local;
  local_ptrs[1] = &second_local;
  local_ptrs[2] = &arr[3];
  local_ptrs[3] = &rec.x;

  r1 = ext_ptr6_07(&first_local, &second_local, &arr[0], &arr[5],
                   &first_local, &rec.y);
  r2 = ext_ptr6_07(local_ptrs[0], local_ptrs[1], local_ptrs[2], local_ptrs[3],
                   &arr[0], &first_local);
  return r1 + r2 + first_local + second_local + arr[0] + arr[5] +
         rec.x + rec.y + (int)rec.z;
}
)c",
    },

    /* 08: Dynamic indexing (plus (reg 69) (reg idx)) with var_offset=32 (S2) across 1/2/4/8/12-byte
       strides + 8-arg interior pointer call. */
    {
        "BlindIvr08DynamicIndexVirtualVars",
        "blind_ivr_08_dynamic_index_virtual_vars",
        R"c(
struct Pair12_08 {
  int k;
  int v;
  int tag;
};

extern int ext_idx_sink8_08(unsigned char *, short *, int *, double *,
                            int *, int, int, int);

int blind_ivr_08_dynamic_index_virtual_vars(int i, int j, int k, int m) {
  unsigned char cbuf[64];
  short sbuf[32];
  int ibuf[32];
  double dbuf[16];
  struct Pair12_08 pbuf[16];
  int t;
  int ci;
  int sj;
  int ik;
  int dm;
  int res;

  for (t = 0; t < 16; ++t) {
    cbuf[t] = (unsigned char)(t * 3 + i);
    cbuf[t + 16] = (unsigned char)(t * 5 + j);
    cbuf[t + 32] = (unsigned char)(t * 7 + k);
    cbuf[t + 48] = (unsigned char)(t * 11 + m);
    sbuf[t] = (short)(t * 9 + j);
    sbuf[t + 16] = (short)(t * 13 - j);
    ibuf[t] = t * 17 + k;
    ibuf[t + 16] = t * 19 ^ m;
    dbuf[t] = (double)t * 0.5 + (double)(m & 7);
    pbuf[t].k = t + i;
    pbuf[t].v = t * 3 + j;
    pbuf[t].tag = t ^ k;
  }

  ci = i & 63;
  sj = j & 31;
  ik = k & 31;
  dm = m & 15;

  cbuf[ci] = (unsigned char)(cbuf[ci] ^ 0x55);
  sbuf[sj] = (short)(sbuf[sj] + 11);
  ibuf[ik] += pbuf[dm].v;
  dbuf[dm] += 1.25;
  pbuf[dm].v ^= ibuf[ik];

  res = ext_idx_sink8_08(cbuf + ci, sbuf + sj, ibuf + ik, dbuf + dm,
                         &pbuf[dm].v, ci, sj, ik);
  return res + (int)cbuf[ci] + (int)sbuf[sj] + ibuf[ik] +
         (int)dbuf[dm] + pbuf[dm].v + pbuf[dm].tag;
}
)c",
    },

    /* 09: volatile_ok=1 on MEM/v local scalars/structs (offset 0 and past 32KB) + volatile incoming
       stack params + 6-arg call. */
    {
        "BlindIvr09VolatileLocalsAndStructs",
        "blind_ivr_09_volatile_locals_and_structs",
        R"c(
struct VolRec09 {
  int id;
  short flags;
  signed char delta;
  unsigned char tag;
  double rate;
};

extern void ext_touch_bytes_09(unsigned char *, int);
extern int ext_vol_sink6_09(volatile int *, volatile struct VolRec09 *,
                            volatile double *, volatile long long *,
                            int, int);

int blind_ivr_09_volatile_locals_and_structs(int p1, int p2, int p3, int p4,
                                             volatile int p5,
                                             volatile int p6) {
  volatile int v_first;
  volatile short v_sh;
  volatile signed char v_sc;
  volatile struct VolRec09 v_rec;
  unsigned char spacer[32736];
  volatile double v_dbl_hi;
  volatile long long v_ll_hi;
  volatile int v_int_hi;
  int r;

  v_first = p1 + p5;
  v_sh = (short)(p2 & 0x3fff);
  v_sc = (signed char)((p3 & 127) - 64);
  v_rec.id = p4 ^ p6;
  v_rec.flags = v_sh;
  v_rec.delta = v_sc;
  v_rec.tag = (unsigned char)(p1 & 0xff);
  v_rec.rate = (double)p2 * 0.25 + 1.0;

  spacer[0] = (unsigned char)(p1 & 0xff);
  spacer[p1 & 255] = (unsigned char)(p5 & 0xff);
  ext_touch_bytes_09(spacer, p1 & 255);

  v_dbl_hi = v_rec.rate + (double)p6 * 0.5;
  v_ll_hi = (long long)p5 * 13 + (long long)p6;
  v_int_hi = v_first + p6;

  if (v_sc < 0) {
    p5 = p5 + v_int_hi;
  } else {
    p6 = p6 - v_first;
  }

  r = ext_vol_sink6_09(&v_first, &v_rec, &v_dbl_hi, &v_ll_hi, p5, p6);
  return r + v_first + (int)v_sh + (int)v_sc + v_rec.id + v_int_hi +
         (int)v_dbl_hi + (int)(v_ll_hi & 0xffff) + p5 + p6;
}
)c",
    },

    /* 10: 10 incoming mixed scalar/subword/float/double/long long params via argp + in-place
       mutation + -funsigned-char safety. */
    {
        "BlindIvr10IncomingTenMixedParams",
        "blind_ivr_10_incoming_ten_mixed_params",
        R"c(
extern double ext_mixed_sink6_10(int, int, double, long long, int, int);

double blind_ivr_10_incoming_ten_mixed_params(int p1, short p2,
                                              signed char p3,
                                              unsigned char p4,
                                              float p5, double p6,
                                              long long p7, int p8,
                                              short p9, char p10) {
  int iters;
  int i;
  double acc;

  iters = (p1 & 7) + 1;
  acc = (double)p5 + p6;

  for (i = 0; i < iters; ++i) {
    if (p3 < 0) {
      p8 += (int)p2 - (int)p3;
    } else {
      p8 += (int)p4 + (int)p9;
    }
    p5 = (float)(p5 + 0.5);
    p6 = p6 * 1.125 + (double)p5;
    p7 = p7 + (long long)(p8 ^ ((int)p10 & 0xff));
    p9 = (short)(p9 + i);
    p10 = (char)(((int)p10 ^ 0x3a) & 0x7f);
    acc += ext_mixed_sink6_10(p8, (int)p9, p6, p7, (int)p10 & 0xff, i);
  }
  return acc + p6 + (double)p5 + (double)(int)(p7 & 0x7fff) + (double)p8;
}
)c",
    },

    /* 11: &p1 (bare 0(argp)), &p4..&p8, variadic-style pointer stepping (&p4 + 1 across p5..p8),
       in-place mutation, volatile stack param. */
    {
        "BlindIvr11AddrOfIncomingParamsAndStep",
        "blind_ivr_11_addr_of_incoming_params_and_step",
        R"c(
extern int ext_param_ptrs6_11(int *, int *, int *, int *, int *, int *);

int blind_ivr_11_addr_of_incoming_params_and_step(int p1, int p2,
                                                  int p3, int p4,
                                                  int p5, int p6,
                                                  int p7, int p8) {
  int *step;
  volatile int *vp6;
  int i;
  int r1;
  int r2;
  int sum;

  r1 = ext_param_ptrs6_11(&p1, &p4, &p5, &p6, &p7, &p8);

  step = &p4 + 1;
  vp6 = (volatile int *)&p6;
  sum = p1 + p2 + p3 + p4;

  for (i = 0; i < 4; ++i) {
    step[i] = step[i] + (i + 1) * 3 + (p1 & 15);
    sum += step[i];
  }

  *vp6 = *vp6 ^ r1;
  p5 += p7;
  p8 -= p2;

  r2 = ext_param_ptrs6_11(&p1, &p5, &p6, &p7, &p8, &p4);
  return sum + r1 + r2 + p1 + p5 + *vp6 + p7 + p8;
}
)c",
    },

    /* 12: 32-byte BLKmode struct passed BY VALUE (x2) and RETURNED BY VALUE (hidden $a0 + movstrsi
       + BLKmode outgoing call). */
    {
        "BlindIvr12StructByValueInAndReturn",
        "blind_ivr_12_struct_by_value_in_and_return",
        R"c(
struct BigVec12 {
  int a;
  int b;
  int c;
  int d;
  double x;
  long long tag;
};

extern struct BigVec12 ext_combine_vecs_12(struct BigVec12, int,
                                           struct BigVec12);

struct BigVec12 blind_ivr_12_struct_by_value_in_and_return(struct BigVec12 in_a,
                                                           int mode,
                                                           struct BigVec12 in_b,
                                                           int extra) {
  struct BigVec12 tmp;
  struct BigVec12 res;
  int i;
  int n;

  in_a.a += extra;
  in_b.d ^= mode;
  tmp = ext_combine_vecs_12(in_a, mode + extra, in_b);

  res.a = tmp.a + in_a.b;
  res.b = tmp.b + in_b.c;
  res.c = tmp.c ^ extra;
  res.d = tmp.d + mode;
  res.x = tmp.x + in_a.x * 0.5 - in_b.x * 0.25;
  res.tag = tmp.tag ^ in_a.tag ^ in_b.tag;

  n = (mode & 3) + 1;
  for (i = 0; i < n; ++i) {
    res.a += in_b.a + i;
    res.x += 0.125 * (double)(i + 1);
    res.tag += (long long)(res.b + i);
  }
  return res;
}
)c",
    },

    /* 13: Outgoing stack args: 10 mixed scalar/FP/64-bit args + 24B/40B BLKmode structs (including
       one past 32KB with var_offset>=80). */
    {
        "BlindIvr13OutgoingMixedAndBlkmodeArgs",
        "blind_ivr_13_outgoing_mixed_and_blkmode_args",
        R"c(
struct Blk24_13 {
  int m[4];
  double scale;
};

struct Blk40_13 {
  int v[6];
  long long id;
  double bias;
};

struct BigFrame13 {
  unsigned char pad[32744];
  struct Blk24_13 far_blk;
};

extern double ext_ten_mixed_13(int, short, unsigned char, float, double,
                               long long, int, double, long long, int);
extern int ext_two_blks_13(int, struct Blk24_13, double, struct Blk40_13, int);

double blind_ivr_13_outgoing_mixed_and_blkmode_args(int seed, int n,
                                                    double gain) {
  struct BigFrame13 big;
  struct Blk24_13 near_blk;
  struct Blk40_13 big_blk;
  int i;
  int r1;
  int r2;
  double acc;

  for (i = 0; i < 4; ++i) {
    near_blk.m[i] = seed + i * 3;
    big.far_blk.m[i] = seed ^ (i * 11 + n);
  }
  near_blk.scale = gain + 1.0;
  big.far_blk.scale = gain * 0.5 + 2.0;

  for (i = 0; i < 6; ++i) {
    big_blk.v[i] = n + i * 7;
  }
  big_blk.id = (long long)seed * 31 + (long long)n;
  big_blk.bias = gain * 1.5;
  big.pad[seed & 255] = (unsigned char)(n & 0xff);

  r1 = ext_two_blks_13(seed, near_blk, gain, big_blk, n);
  r2 = ext_two_blks_13(r1, big.far_blk, gain + 0.5, big_blk,
                       (int)big.pad[seed & 255]);

  acc = (double)(r1 + r2);
  for (i = 0; i < ((n & 3) + 1); ++i) {
    acc += ext_ten_mixed_13(seed + i, (short)(n + i),
                            (unsigned char)((seed + i) & 0xff),
                            (float)(gain + (double)i), gain * 2.0,
                            big_blk.id + (long long)i, r1, near_blk.scale,
                            big_blk.id ^ (long long)r2, r2 + i);
  }
  return acc + big.far_blk.scale;
}
)c",
    },

    /* 14: Indirect 8-arg function pointer calls inside 6-case switch + loop + small globals (-G 8)
       + &ring[i] on outgoing stack. */
    {
        "BlindIvr14IndirectCallsSwitchLoop",
        "blind_ivr_14_indirect_calls_switch_loop",
        R"c(
typedef int (*dispatch_fn_14)(int, int, int, int, int, int, double, int *);

extern dispatch_fn_14 g_fallback_fn_14;
extern int g_call_count_14;

int blind_ivr_14_indirect_calls_switch_loop(dispatch_fn_14 *table, int n_ops,
                                            const unsigned char *ops,
                                            int seed, int p5, double p6) {
  int ring[16];
  dispatch_fn_14 fn;
  int i;
  int limit;
  int acc;
  int op;

  for (i = 0; i < 16; ++i) {
    ring[i] = seed + i * 5;
  }

  limit = n_ops;
  if (limit > 32) {
    limit = 32;
  }
  acc = seed ^ p5;

  for (i = 0; i < limit; ++i) {
    op = (int)(ops[i] & 7);
    fn = g_fallback_fn_14;
    switch (op) {
      case 0:
        fn = table[0];
        acc += ring[i & 15];
        break;
      case 1:
        fn = table[1];
        p5 ^= i * 3;
        break;
      case 2:
        fn = table[2];
        p6 += 0.25;
        break;
      case 3:
        fn = table[3];
        ring[i & 15] += acc;
        break;
      case 4:
        fn = table[i & 3];
        acc -= p5;
        break;
      case 5:
        fn = g_fallback_fn_14;
        p6 *= 1.0625;
        break;
      default:
        fn = table[(i + 1) & 3];
        acc ^= 0x1357;
        break;
    }
    if (fn == (dispatch_fn_14)0) {
      fn = g_fallback_fn_14;
    }
    acc = fn(acc, i, seed, p5, ring[i & 15], p5 ^ i, p6 + (double)i,
             &ring[(i + 1) & 15]);
    g_call_count_14 = g_call_count_14 + 1;
  }
  return acc + ring[0] + ring[15] + p5;
}
)c",
    },

    /* 15: Dense kernel #1 (all 4 vregs + $sp): 8 incoming params, alloca, fixed scratch, 6-case
       switch/loop, volatile, 64b/FP, BLKmode + 7-arg calls. */
    {
        "BlindIvr15KernelPacketCodecAllVregs",
        "blind_ivr_15_kernel_packet_codec_all_vregs",
        R"c(
struct PacketHdr15 {
  int magic;
  int len;
  int flags;
  int crc;
  long long tag;
};

extern int ext_emit_packet_15(unsigned char *, int, int *, int,
                              double, long long, int);
extern int ext_commit_hdr_15(struct PacketHdr15, unsigned char *,
                             int, int, int);

int blind_ivr_15_kernel_packet_codec_all_vregs(int mode, int len,
                                               const unsigned char *src,
                                               unsigned char *dst,
                                               int seed, int flags,
                                               double scale, long long tag) {
  struct PacketHdr15 hdr;
  unsigned char scratch[256];
  unsigned char * volatile dyn_vptr;
  volatile int status_reg;
  unsigned int alloc_sz;
  int n;
  int i;
  int crc;
  unsigned char b;
  double energy;

  n = len;
  if (n < 4) {
    n = 4;
  }
  if (n > 128) {
    n = 128;
  }
  alloc_sz = ((unsigned int)n + 15U) & ~7U;
  dyn_vptr = (unsigned char *)__builtin_alloca(alloc_sz);

  status_reg = flags ^ mode;
  crc = seed;
  energy = scale;

  for (i = 0; i < n; ++i) {
    b = src[i];
    switch ((mode + i) & 7) {
      case 0:
        b = (unsigned char)(b ^ (unsigned char)(seed & 0xff));
        crc += (int)b * 3;
        break;
      case 1:
        b = (unsigned char)((b + (unsigned char)i) & 0xff);
        tag = (tag << 1) ^ (long long)b;
        break;
      case 2:
        b = (unsigned char)((b ^ 0xa5) + (flags & 15));
        energy = energy * 1.03125 + (double)b * 0.125;
        break;
      case 3:
        b = (unsigned char)(((unsigned int)b << 1) | ((unsigned int)b >> 7));
        status_reg = status_reg + (int)b;
        break;
      case 4:
        b = (unsigned char)((b + (unsigned char)(crc & 0xff)) & 0xff);
        flags ^= (int)b;
        break;
      case 5:
        b = (unsigned char)(b ^ (unsigned char)(tag & 0xff));
        tag += (long long)(crc & 0xfff);
        break;
      default:
        b = (unsigned char)(b ^ (unsigned char)(i * 7));
        crc ^= (int)b + flags;
        break;
    }
    scratch[i & 255] = b;
    dyn_vptr[i] = (unsigned char)(b ^ 0x3c);
    dst[i] = scratch[i & 255];
  }

  hdr.magic = 0x504b5431;
  hdr.len = n;
  hdr.flags = flags;
  hdr.crc = crc;
  hdr.tag = tag;

  crc += ext_emit_packet_15(dyn_vptr, n, &seed, flags, energy, tag,
                            status_reg);
  crc += ext_commit_hdr_15(hdr, scratch, n, seed, status_reg);
  return crc + status_reg + (int)energy + (int)(tag & 0xffff) +
         (int)dyn_vptr[n - 1];
}
)c",
    },

    /* 16: Dense kernel #2: >32KB DSP workspace (DFmode/DImode/MEM/v crossing 32768) + 7 incoming
       params + 6-case switch/loop + indirect & 8-arg calls. */
    {
        "BlindIvr16KernelLargeFrameSwitchDsp",
        "blind_ivr_16_kernel_large_frame_switch_dsp",
        R"c(
typedef int (*dsp_cb_16)(double *, long long *, int *, int, int, int);

struct DspWork16 {
  short history[16368];
  double gain;
  long long energy;
  volatile int clip_cnt;
  int peak;
  int taps[8];
  double coef[4];
};

extern int ext_dsp_log8_16(short *, double *, long long *, volatile int *,
                           int, int, int, int);

int blind_ivr_16_kernel_large_frame_switch_dsp(const short *in_pcm,
                                               short *out_pcm, int n_samples,
                                               int mode, int threshold,
                                               double init_gain,
                                               dsp_cb_16 cb) {
  struct DspWork16 ws;
  int i;
  int n;
  int s;
  int h_idx;
  int cb_sum;

  ws.gain = init_gain;
  ws.energy = 0;
  ws.clip_cnt = 0;
  ws.peak = 0;
  for (i = 0; i < 8; ++i) {
    ws.taps[i] = (i + 1) * 3;
  }
  ws.coef[0] = 0.5;
  ws.coef[1] = 0.25;
  ws.coef[2] = 0.125;
  ws.coef[3] = 0.0625;

  n = n_samples;
  if (n > 64) {
    n = 64;
  }
  cb_sum = 0;

  for (i = 0; i < n; ++i) {
    s = (int)in_pcm[i];
    h_idx = (i * 197 + mode) & 16367;
    ws.history[h_idx] = (short)s;

    switch ((mode + i) & 7) {
      case 0:
        s = (int)((double)s * ws.gain * ws.coef[0]);
        break;
      case 1:
        s = s + ws.taps[i & 7];
        ws.taps[i & 7] = s >> 2;
        break;
      case 2:
        if (s > threshold) {
          s = threshold;
          ws.clip_cnt = ws.clip_cnt + 1;
        } else if (s < -threshold) {
          s = -threshold;
          ws.clip_cnt = ws.clip_cnt + 1;
        }
        break;
      case 3:
        ws.energy += (long long)s * (long long)s;
        s = (s + (int)ws.history[(h_idx + 1) & 16367]) >> 1;
        break;
      case 4:
        ws.gain = ws.gain * 0.99609375 + ws.coef[i & 3];
        s = (int)((double)s * ws.gain);
        break;
      case 5:
        if (cb != (dsp_cb_16)0) {
          cb_sum += cb(&ws.gain, &ws.energy, &ws.taps[i & 7],
                       threshold, mode, i);
        }
        break;
      default:
        s ^= ws.peak & 0xff;
        break;
    }

    if (s > ws.peak) {
      ws.peak = s;
    }
    ws.energy += (long long)(s & 0xffff);
    out_pcm[i] = (short)s;
  }

  cb_sum += ext_dsp_log8_16(ws.history, &ws.gain, &ws.energy, &ws.clip_cnt,
                            ws.peak, threshold, mode, n);
  return cb_sum + ws.peak + ws.clip_cnt + (int)(ws.energy & 0xffff) +
         (int)ws.gain;
}
)c",
    },

    /* 17: Dense kernel #3 (all 4 vregs + $sp): BLKmode return + BLKmode incoming + 2x alloca
       (branch & loop) + 5-case switch + BLKmode outgoing. */
    {
        "BlindIvr17KernelAllocaMatrixBlkReturn",
        "blind_ivr_17_kernel_alloca_matrix_blk_return",
        R"c(
struct MatrixCfg17 {
  int rows;
  int cols;
  int stride;
  int flags;
  double bias;
};

struct MatrixSummary17 {
  double trace;
  double norm;
  long long checksum;
  int min_v;
  int max_v;
};

extern int ext_mat_audit_17(struct MatrixCfg17, double *, int *,
                            int, int, int);

struct MatrixSummary17 blind_ivr_17_kernel_alloca_matrix_blk_return(
    struct MatrixCfg17 cfg, const double *mat, int n, int op_mode,
    int p5, double p6, long long p7) {
  struct MatrixSummary17 out;
  double accum[16];
  int hist[8];
  double * volatile v_row;
  double *work;
  int *scratch_i;
  unsigned int w_bytes;
  int r;
  int c;
  int rows;
  int cols;
  int iv;
  double val;

  rows = cfg.rows & 7;
  if (rows < 1) {
    rows = 1;
  }
  cols = cfg.cols & 7;
  if (cols < 1) {
    cols = 1;
  }

  if (cfg.flags & 1) {
    w_bytes = (unsigned int)(cols + 4) * 8U;
    work = (double *)__builtin_alloca(w_bytes);
  } else {
    w_bytes = (unsigned int)(cols + 8) * 8U;
    work = (double *)__builtin_alloca(w_bytes);
  }
  v_row = work;

  for (c = 0; c < 16; ++c) {
    accum[c] = cfg.bias + p6 * 0.25;
  }
  for (c = 0; c < 8; ++c) {
    hist[c] = 0;
  }

  out.trace = 0.0;
  out.norm = 0.0;
  out.checksum = p7;
  out.min_v = 0x7fffffff;
  out.max_v = -0x7fffffff;

  for (r = 0; r < rows; ++r) {
    scratch_i = (int *)__builtin_alloca((unsigned int)(cols + 2) * 4U);
    for (c = 0; c < cols; ++c) {
      val = mat[r * cfg.stride + c];
      switch ((op_mode + r + c) % 5) {
        case 0:
          val = val + cfg.bias;
          break;
        case 1:
          val = val * p6;
          break;
        case 2:
          val = val - accum[c & 15] * 0.125;
          break;
        case 3:
          val = val * 0.5 + (double)(p5 & 15);
          break;
        default:
          val = val + (double)(r - c);
          break;
      }
      v_row[c] = val;
      accum[(r + c) & 15] += val;
      iv = (int)val;
      scratch_i[c] = iv;
      hist[iv & 7] += 1;
      if (r == c) {
        out.trace += val;
      }
      out.norm += val * val;
      out.checksum = (out.checksum * 5) ^ (long long)(iv + p5);
      if (iv < out.min_v) {
        out.min_v = iv;
      }
      if (iv > out.max_v) {
        out.max_v = iv;
      }
    }
    p5 += ext_mat_audit_17(cfg, v_row, scratch_i, r, n, p5);
  }

  out.checksum += (long long)(hist[0] + hist[7] + p5);
  return out;
}
)c",
    },

    /* 18: Dense kernel #4 (all 4 vregs + $sp + DImode return): 9 params, alloca VM stack, while +
       8-case switch, volatile IO, indirect 7-arg trap, BLKmode trace. */
    {
        "BlindIvr18KernelVmInterpreterAllVregs",
        "blind_ivr_18_kernel_vm_interpreter_all_vregs",
        R"c(
struct VmSnap18 {
  int pc;
  int sp_idx;
  int flags;
  int r0;
  long long acc;
  double facc;
};

typedef int (*vm_trap_18)(int, int, int, int, int, int, long long);

extern int ext_vm_trace_18(struct VmSnap18, int *, int *, int, int);

long long blind_ivr_18_kernel_vm_interpreter_all_vregs(
    const unsigned char *code, int code_len, int *regs, int n_regs,
    int fuel, long long init_acc, double init_facc,
    volatile int *io_port, vm_trap_18 trap_fn) {
  struct VmSnap18 snap;
  int scratch_regs[8];
  int * volatile vstack_slot;
  int *vstack;
  volatile int pc_shadow;
  unsigned int stack_bytes;
  int pc;
  int sp_idx;
  int op;
  int i;
  int trap_res;

  stack_bytes = ((unsigned int)(n_regs & 15) + 8U) * 4U;
  vstack = (int *)__builtin_alloca(stack_bytes);
  vstack_slot = vstack;

  for (i = 0; i < 8; ++i) {
    scratch_regs[i] = regs[i % (n_regs > 0 ? n_regs : 1)];
    vstack[i] = i * 3 + fuel;
  }

  pc = 0;
  sp_idx = 1;
  pc_shadow = 0;
  snap.flags = 0;

  while (fuel > 0 && pc >= 0 && pc < code_len) {
    op = (int)(code[pc] & 7);
    pc_shadow = pc;
    switch (op) {
      case 0:
        vstack_slot[sp_idx & 7] = scratch_regs[pc & 7] + fuel;
        sp_idx = (sp_idx + 1) & 7;
        break;
      case 1:
        init_acc = (init_acc << 1) + (long long)vstack_slot[sp_idx & 7];
        init_acc ^= (long long)scratch_regs[sp_idx & 7];
        break;
      case 2:
        init_facc = init_facc * 1.125 + (double)scratch_regs[pc & 7] * 0.25;
        scratch_regs[(pc + 1) & 7] ^= (int)init_facc;
        break;
      case 3:
        *io_port = scratch_regs[0] ^ pc_shadow;
        scratch_regs[1] = *io_port + sp_idx;
        break;
      case 4:
        if (trap_fn != (vm_trap_18)0) {
          trap_res = trap_fn(pc, sp_idx, fuel, regs[0], vstack_slot[0],
                             scratch_regs[pc & 7], init_acc);
          init_acc += (long long)trap_res;
        }
        break;
      case 5:
        snap.pc = pc;
        snap.sp_idx = sp_idx;
        snap.flags ^= op;
        snap.r0 = scratch_regs[0];
        snap.acc = init_acc;
        snap.facc = init_facc;
        fuel -= ext_vm_trace_18(snap, &fuel, vstack_slot, sp_idx, pc) & 3;
        break;
      case 6:
        scratch_regs[(sp_idx + pc) & 7] += vstack_slot[(pc + 2) & 7];
        sp_idx = (sp_idx - 1) & 7;
        break;
      default:
        snap.flags += 1;
        pc += (int)(code[pc] >> 6);
        break;
    }
    pc += 1;
    fuel -= 1;
  }

  return init_acc + (long long)(int)init_facc + (long long)scratch_regs[0] +
         (long long)pc_shadow + (long long)vstack_slot[sp_idx & 7];
}
)c",
    },

    /* 19: Dense kernel #5: >32KB fixed local frame + __builtin_alloca + 7 incoming params + BLKmode
       from >32KB -> outgoing + dual-vreg store. */
    {
        "BlindIvr19KernelLargeFrameAndAllocaCombo",
        "blind_ivr_19_kernel_large_frame_and_alloca_combo",
        R"c(
struct BlkTag19 {
  int a;
  int b;
  int c;
  int d;
  int e;
  int f;
};

struct BigArena19 {
  unsigned char slab[32728];
  int *dyn_ptr_slot;
  int *arg_ptr_slot;
  double d_edge;
  long long ll_edge;
  volatile int v_guard;
  int post_edge;
  struct BlkTag19 tag_blk;
};

extern int ext_arena_sink8_19(unsigned char *, int *, double *, long long *,
                              int, int, int, int);
extern int ext_tag_sink_19(struct BlkTag19, int *, int *, int, int, int);

int blind_ivr_19_kernel_large_frame_and_alloca_combo(int mode, int count,
                                                     int seed, int stride,
                                                     int p5, int p6,
                                                     double p7) {
  struct BigArena19 arena;
  unsigned int dyn_bytes;
  int i;
  int lim;
  int idx;
  int acc;

  dyn_bytes = ((unsigned int)(count & 15) + 4U) * 4U;

  /* Dual virtual-reg stresses: >32KB virtual_stack_vars LHS + virtual_stack_dynamic / virtual_incoming_args RHS. */
  arena.dyn_ptr_slot = (int *)__builtin_alloca(dyn_bytes);
  arena.arg_ptr_slot = &p5;

  arena.d_edge = p7 + (double)seed * 0.5;
  arena.ll_edge = (long long)seed * 19 + (long long)p5;
  arena.v_guard = p6 ^ mode;
  arena.post_edge = seed + p6;
  arena.tag_blk.a = mode;
  arena.tag_blk.b = count;
  arena.tag_blk.c = seed;
  arena.tag_blk.d = stride;
  arena.tag_blk.e = p5;
  arena.tag_blk.f = p6;

  lim = (count & 15) + 1;
  acc = 0;

  for (i = 0; i < lim; ++i) {
    idx = (i * (stride | 1)) & 32703;
    arena.slab[idx] = (unsigned char)((seed + i * 3) & 0xff);
    arena.dyn_ptr_slot[i & 3] = seed + i + *arena.arg_ptr_slot;

    switch ((mode + i) & 7) {
      case 0:
        arena.d_edge += (double)arena.slab[idx] * 0.25;
        break;
      case 1:
        arena.ll_edge = (arena.ll_edge << 1) ^ (long long)arena.post_edge;
        break;
      case 2:
        arena.v_guard = arena.v_guard + arena.dyn_ptr_slot[i & 3];
        break;
      case 3:
        p5 += (int)arena.slab[idx];
        arena.tag_blk.e = p5;
        break;
      case 4:
        arena.post_edge ^= p6 + i;
        arena.tag_blk.f = arena.post_edge;
        break;
      case 5:
        acc += ext_tag_sink_19(arena.tag_blk, arena.dyn_ptr_slot,
                               arena.arg_ptr_slot, p6, p5, arena.post_edge);
        break;
      default:
        arena.tag_blk.a += arena.v_guard;
        break;
    }
    acc += arena.dyn_ptr_slot[i & 3];
  }

  acc += ext_arena_sink8_19(arena.slab, arena.dyn_ptr_slot, &arena.d_edge,
                            &arena.ll_edge, arena.v_guard, arena.post_edge,
                            p5, p6);
  return acc + arena.v_guard + arena.post_edge + (int)arena.d_edge +
         (int)(arena.ll_edge & 0xffff) + p5;
}
)c",
    },

    /* 20: Dense kernel #6 (all 4 vregs + $sp + -G 8): 10 params (&p5 step + char), alloca PQ,
       BLKmode callee return, BLKmode submit, 8-arg indirect hooks, 6-case switch. */
    {
        "BlindIvr20KernelSchedulerDispatchFull",
        "blind_ivr_20_kernel_scheduler_dispatch_full",
        R"c(
struct SchedTicket20 {
  int job_id;
  int prio;
  int core;
  int cost;
  double eta;
};

struct SchedBucket20 {
  int head;
  int tail;
  int weight;
  int count;
};

typedef int (*sched_hook_20)(int, int, int, int, int, int, double, long long);

extern struct SchedTicket20 ext_mint_ticket_20(int, int, int, int, int, double);
extern int ext_submit_ticket_20(struct SchedTicket20, struct SchedBucket20 *,
                                int *, int, int);
extern struct SchedBucket20 *g_last_bucket_20;
extern volatile int g_sched_ticks_20;

int blind_ivr_20_kernel_scheduler_dispatch_full(
    sched_hook_20 *hooks, int n_jobs, short base_prio, signed char bias,
    int p5, int p6, int p7, char tag_ch, double dt, long long now_ts) {
  struct SchedBucket20 buckets[8];
  struct SchedTicket20 ticket;
  int *pq;
  int *arg_step;
  volatile int active_mask;
  unsigned int pq_bytes;
  int i;
  int lim;
  int b;
  int h_res;
  int total;

  pq_bytes = ((unsigned int)(n_jobs & 15) + 8U) * 4U;
  pq = (int *)__builtin_alloca(pq_bytes);

  for (i = 0; i < 8; ++i) {
    buckets[i].head = i;
    buckets[i].tail = i + 1;
    buckets[i].weight = (int)base_prio + i * 2;
    buckets[i].count = 0;
    pq[i] = p5 + i;
  }

  g_last_bucket_20 = &buckets[0];
  arg_step = &p5;
  active_mask = (int)tag_ch & 0x7f;

  lim = n_jobs;
  if (lim > 16) {
    lim = 16;
  }
  total = 0;

  for (i = 0; i < lim; ++i) {
    b = (i + arg_step[i % 3]) & 7;
    if (bias < 0) {
      buckets[b].weight -= (int)bias;
    } else {
      buckets[b].weight += (int)bias;
    }

    ticket = ext_mint_ticket_20(i, buckets[b].weight, b, p6, p7, dt);

    switch ((ticket.prio + i) & 7) {
      case 0:
        pq[i & 7] = ticket.job_id + ticket.cost;
        buckets[b].count += 1;
        break;
      case 1:
        active_mask = active_mask ^ (1 << (b & 7));
        p5 += ticket.cost;
        break;
      case 2:
        now_ts += (long long)(ticket.cost * 16 + p6);
        dt = dt + ticket.eta * 0.125;
        break;
      case 3:
        g_last_bucket_20 = &buckets[b];
        p7 ^= buckets[b].weight;
        break;
      case 4:
        total += ext_submit_ticket_20(ticket, &buckets[b], pq, p5, i);
        break;
      case 5:
        if (hooks[b & 3] != (sched_hook_20)0) {
          h_res = hooks[b & 3](ticket.job_id, ticket.prio, b,
                               buckets[b].weight, p5, p6, dt, now_ts);
          total += h_res;
          p6 += h_res & 31;
        }
        break;
      default:
        buckets[b].tail += 1;
        break;
    }
    g_sched_ticks_20 = g_sched_ticks_20 + 1;
    total += pq[i & 7];
  }

  return total + active_mask + g_sched_ticks_20 + p5 + p6 + p7 +
         ((int)tag_ch ^ 0x15) + (int)(now_ts & 0xffff);
}
)c",
    },
};

const std::vector<RoundTripTestCase>& GetBlindHeldOutIvrF3Cases() {
  static const auto* const k_expanded = []() {
    const auto& profiles = GetRoundTripCompilerFlagProfiles();
    auto* expanded = new std::vector<RoundTripTestCase>();
    expanded->reserve(std::size(kHeldOutIvrCases) * profiles.size());
    for (const HeldOutIvrCase& base : kHeldOutIvrCases) {
      for (const RoundTripCompilerFlagProfile& prof : profiles) {
        RoundTripTestCase tc;
        tc.test_name = absl::StrCat(base.test_name, "_", prof.suffix);
        tc.function_name = base.function_name;
        tc.original_c = base.original_c;
        tc.options.c_flags = prof.c_flags;
        expanded->push_back(std::move(tc));
      }
    }
    return expanded;
  }();
  return *k_expanded;
}

class InvertInstantiateVirtualRegsBlindHeldOutF3Test
    : public InvertInstantiateVirtualRegsTest,
      public ::testing::WithParamInterface<RoundTripTestCase> {};

TEST_P(InvertInstantiateVirtualRegsBlindHeldOutF3Test,
       BlindHeldOutF3ForwardParityLiveRightInverseAndChoices) {
  const RoundTripTestCase& tc = GetParam();
  const SubfunctionBoundarySnapshot captured =
      hooks->CaptureSubfunctionBoundary(SubfunctionId::kInstantiateVirtualRegs, tc);
  const SubfunctionBoundarySnapshot* snap = &captured;
  ASSERT_EQ(snap->subfunction_id, SubfunctionId::kInstantiateVirtualRegs)
      << tc.test_name << ": missing kInstantiateVirtualRegs snapshot";
  ASSERT_FALSE(snap->pre_state.rpo_blocks.empty())
      << tc.test_name << ": empty pre_state (cc1 compile failure?)";
  ASSERT_FALSE(snap->post_state.rpo_blocks.empty()) << tc.test_name << ": empty post_state";

  const CompilationProfile profile{
      .optimize_level = snap->optimize_level,
      .c_flags = snap->c_flags,
      .gp_symbol_sizes = snap->gp_symbol_sizes,
  };

  // (a) Deterministic forward model parity vs live GCC bit-for-bit (including `max_regno` and
  //     `pointer_regnos`).
  const virtual_regs_model::VirtualRegsPassResult fwd =
      virtual_regs_model::RunInstantiateVirtualRegsPass(snap->pre_state, profile);
  EXPECT_TRUE(fwd.ok) << tc.test_name << " [fwd_parity ok]: " << fwd.error_detail;
  const RtlCfgPassComparison fwd_cmp = fwd.post_cfg.CompareAgainst(snap->post_state);
  EXPECT_TRUE(fwd_cmp.MatchesExactly())
      << tc.test_name << " [fwd_parity rtl]: " << fwd_cmp.mismatch_detail;
  EXPECT_EQ(fwd.post_cfg.sideband.max_regno, snap->post_state.sideband.max_regno)
      << tc.test_name << " [fwd_parity max_regno]";
  EXPECT_EQ(fwd.post_cfg.sideband.pointer_regnos, snap->post_state.sideband.pointer_regnos)
      << tc.test_name << " [fwd_parity pointer_regnos]";

  // (b) Live `RightInverseVerifier::VerifySubfunctionBoundaryRightInverse`.
  const RightInverseResult boundary_res = verifier->VerifySubfunctionBoundaryRightInverse(*snap);
  EXPECT_TRUE(boundary_res.matches)
      << tc.test_name << " [ri_boundary]: " << boundary_res.diff_detail;

  // (c) Live `RightInverseVerifier::VerifyInstantiateVirtualRegsRightInverse`.
  hooks->ApplyCompilationProfile(profile);
  const RightInverseResult direct_res =
      verifier->VerifyInstantiateVirtualRegsRightInverse(snap->post_state);
  EXPECT_TRUE(direct_res.matches) << tc.test_name << " [ri_direct]: " << direct_res.diff_detail;

  // (d) Every emitted `ChoicePoint` alternative from `InvertInstantiateVirtualRegsWithChoices`
  //     passes live `RightInverseVerifier` with valid namespace, empty `hard_regs`, and identity
  //     block provenance.
  const StageStepOutput step0 =
      InvertInstantiateVirtualRegsWithChoices(snap->post_state, profile, /*assignments=*/{});
  EXPECT_TRUE(step0.ok) << tc.test_name << " [choices_default]: " << step0.conflict.reason;
  size_t total_choice_alts = 0;
  if (step0.ok) {
    EXPECT_EQ(step0.output_block_to_input_blocks.size(), snap->post_state.rpo_blocks.size())
        << tc.test_name << " [choices_provenance]";
    for (size_t b = 0; b < step0.output_block_to_input_blocks.size(); ++b) {
      EXPECT_EQ(step0.output_block_to_input_blocks[b], (absl::btree_set<size_t>{b}))
          << tc.test_name << " [choices_provenance B" << b << "]";
    }
    VerifyPreCandidateLive(step0.cfg, snap->post_state, profile,
                           absl::StrCat(tc.test_name, " [choices_alt_default]"));
    for (const ChoicePoint& cp : step0.choice_points) {
      EXPECT_EQ(cp.stage, PipelineStage::kStage13Expand)
          << tc.test_name << " [choices_stage] " << cp.debug_label;
      EXPECT_EQ(ChoiceNamespace(cp.choice_id), kVirtualRegsChoiceNamespace)
          << tc.test_name << " [choices_ns] " << cp.debug_label;
      EXPECT_TRUE(cp.scope.hard_regs.empty())
          << tc.test_name << " [choices_hard_regs] " << cp.debug_label;
      EXPECT_GE(cp.num_alternatives, 2u)
          << tc.test_name << " [choices_num_alts] " << cp.debug_label;
      total_choice_alts += cp.num_alternatives;
      for (size_t alt = 0; alt < cp.num_alternatives; ++alt) {
        StageAssignments assign;
        assign[cp.choice_id] = alt;
        const StageStepOutput step_alt =
            InvertInstantiateVirtualRegsWithChoices(snap->post_state, profile, assign);
        EXPECT_TRUE(step_alt.ok) << tc.test_name << " [choices_alt] " << cp.debug_label
                                 << " alt=" << alt << ": " << step_alt.conflict.reason;
        if (step_alt.ok) {
          VerifyPreCandidateLive(
              step_alt.cfg, snap->post_state, profile,
              absl::StrCat(tc.test_name, " [choices_alt] ", cp.debug_label, " alt=", alt));
        }
      }
    }
  }

  size_t emitted_splits = 0;
  for (size_t n : fwd.emitted_insns_per_block) {
    emitted_splits += n;
  }
  RecordProperty("opt_level", profile.optimize_level);
  RecordProperty("outgoing_args_size", snap->pre_state.sideband.outgoing_args_size);
  RecordProperty("pre_blocks", static_cast<int>(snap->pre_state.rpo_blocks.size()));
  RecordProperty("emitted_splits", static_cast<int>(emitted_splits));
  RecordProperty("choice_points", static_cast<int>(step0.choice_points.size()));
  RecordProperty("choice_alternatives_total", static_cast<int>(total_choice_alts));
}

INSTANTIATE_TEST_SUITE_P(BlindIvrF3HeldOut20, InvertInstantiateVirtualRegsBlindHeldOutF3Test,
                         ::testing::ValuesIn(GetBlindHeldOutIvrF3Cases()),
                         [](const ::testing::TestParamInfo<RoundTripTestCase>& info) {
                           return info.param.test_name;
                         });

}  // namespace
}  // namespace rom_nom_nom::lifter
