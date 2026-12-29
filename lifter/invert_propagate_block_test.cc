#include "lifter/invert_propagate_block.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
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
#include "lifter/flow_model.h"
#include "lifter/pipeline_search.h"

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
using ::rom_nom_nom::lifter::flow_model::FlowDispatchMode;

class ProductionPropagateBlockProvider final : public SubfunctionInverseProvider {
 public:
  RtlControlFlowGraph InvertPropagateBlock(const RtlControlFlowGraph& x) const override {
    return lifter::InvertPropagateBlock(x);
  }

  RtlControlFlowGraph InvertPropagateBlock(const RtlControlFlowGraph& x,
                                           const CompilationProfile& profile) const override {
    return lifter::InvertPropagateBlock(x, profile);
  }
};

class InvertPropagateBlockTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    ctx = new GccContext();
    hooks = new FunctionHooks(ctx);
    provider = new ProductionPropagateBlockProvider();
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

  static RtlControlFlowGraph RunLiveGccForward(const RtlControlFlowGraph& pre_cfg,
                                               const CompilationProfile& profile,
                                               FlowDispatchMode mode) {
    ctx->BeginFunction("invert_propagate_block_test_fn");
    if (mode == FlowDispatchMode::kGranularPropagateBlock) {
      return hooks
          ->ExecuteSubfunctionBoundary(SubfunctionId::kPropagateBlock, pre_cfg, {},
                                       profile.optimize_level, profile.c_flags,
                                       profile.gp_symbol_sizes)
          .post_state;
    }
    hooks->ApplyCompilationProfile(profile);
    rtx_def* head = ctx->MaterializeFromCfg(pre_cfg);
    if (profile.optimize_level > 0) {
      if (mode == FlowDispatchMode::kGccFlowAnalysis) {
        hooks->RunFlowAnalysis(head, 0);
      } else {
        hooks->RunLifeAnalysis(head, 0);
      }
    } else if (head != nullptr) {
      hooks->RunStupidLifeAnalysis(head, 0);
    }
    return ctx->DematerializeToCfg(ctx->GetInsns(), RtlPassKind::kFlow);
  }

  static void ExpectFullSidebandEqual(const RtlSidebandState& actual,
                                      const RtlSidebandState& expected, std::string_view label,
                                      bool check_reg_renumber,
                                      const absl::btree_set<size_t>& deleted_head_blocks = {},
                                      const RtlSidebandState* model_replayed_sideband = nullptr) {
    EXPECT_EQ(actual.max_regno, expected.max_regno) << label << " max_regno";
    EXPECT_EQ(actual.pointer_regnos, expected.pointer_regnos) << label << " pointer_regnos";
    if (deleted_head_blocks.empty()) {
      EXPECT_EQ(actual.basic_block_live_at_start, expected.basic_block_live_at_start)
          << label << " basic_block_live_at_start";
    } else {
      // When forward `pre -> post` deleted the dead head instruction (`insn_idx == 0`)
      // of an unlabeled block, `DematerializeToCfg`'s `uid_to_rpo` lookup misses that
      // deleted head UID (`gcc_context.cc:4104-4138`), whereas replaying from the
      // canonical `alt == 0` preimage (which does not fabricate bogus dead stores)
      // computes the exact true `basic_block_live_at_start` for every block.
      // Verify exact equality on every block whose head was NOT deleted, AND exact
      // equality against `flow_model::RunFlowPass(lifted_pre)` across ALL blocks!
      for (const auto& [b, exp_set] : expected.basic_block_live_at_start) {
        if (deleted_head_blocks.contains(static_cast<size_t>(b))) {
          continue;
        }
        auto it = actual.basic_block_live_at_start.find(b);
        ASSERT_NE(it, actual.basic_block_live_at_start.end())
            << label << " missing basic_block_live_at_start[" << b << "]";
        EXPECT_EQ(it->second, exp_set) << label << " basic_block_live_at_start[" << b << "]";
      }
      if (model_replayed_sideband != nullptr) {
        EXPECT_EQ(actual.basic_block_live_at_start,
                  model_replayed_sideband->basic_block_live_at_start)
            << label << " basic_block_live_at_start vs flow_model(lifted_pre)";
      }
    }
    EXPECT_EQ(actual.reg_n_refs, expected.reg_n_refs) << label << " reg_n_refs";
    EXPECT_EQ(actual.reg_n_sets, expected.reg_n_sets) << label << " reg_n_sets";
    EXPECT_EQ(actual.reg_n_deaths, expected.reg_n_deaths) << label << " reg_n_deaths";
    EXPECT_EQ(actual.reg_live_length, expected.reg_live_length) << label << " reg_live_length";
    EXPECT_EQ(actual.reg_n_calls_crossed, expected.reg_n_calls_crossed)
        << label << " reg_n_calls_crossed";
    EXPECT_EQ(actual.saved_gpr_regnos, expected.saved_gpr_regnos) << label << " saved_gpr_regnos";
    EXPECT_EQ(actual.saved_fpr_regnos, expected.saved_fpr_regnos) << label << " saved_fpr_regnos";
    if (check_reg_renumber) {
      EXPECT_EQ(actual.reg_renumber, expected.reg_renumber) << label << " reg_renumber";
    }
  }

  static absl::btree_set<size_t> FindDeletedHeadOutputBlocks(const RtlControlFlowGraph& pre_cfg,
                                                             const CompilationProfile& profile,
                                                             FlowDispatchMode mode) {
    absl::btree_set<size_t> affected;
    auto fwd = flow_model::RunFlowPass(pre_cfg, profile, mode);
    if (!fwd.ok()) {
      return affected;
    }
    absl::btree_set<size_t> deleted_head_in_blocks;
    for (const flow_model::DeletedInsnEvent& ev : fwd->deleted_insns) {
      if (ev.block_idx >= pre_cfg.rpo_blocks.size()) {
        continue;
      }
      const auto& insns = pre_cfg.rpo_blocks[ev.block_idx].instructions;
      size_t first_non_note = 0;
      while (first_non_note < insns.size() &&
             ParseRtlLoopNoteKind(insns[first_non_note]).has_value()) {
        ++first_non_note;
      }
      if (ev.insn_idx == first_non_note) {
        deleted_head_in_blocks.insert(ev.block_idx);
      }
    }
    if (deleted_head_in_blocks.empty()) {
      return affected;
    }
    for (size_t out_b = 0; out_b < fwd->out_block_to_in_block.size(); ++out_b) {
      if (deleted_head_in_blocks.contains(fwd->out_block_to_in_block[out_b])) {
        affected.insert(out_b);
      }
    }
    return affected;
  }

  // Verifies BOTH `VerifySubfunctionBoundaryRightInverse(kPropagateBlock)` AND
  // `VerifyPropagateBlockRightInverse` (including exact full sideband + `-O0`
  // `reg_renumber` replay parity) starting from a pre-flow CFG.
  static void ExpectRightInverseFromPreCfg(const RtlControlFlowGraph& pre_cfg,
                                           const CompilationProfile& profile,
                                           std::string_view label, bool check_granular = true,
                                           bool check_life_analysis = true) {
    if (check_granular) {
      const RtlControlFlowGraph gran_post =
          RunLiveGccForward(pre_cfg, profile, FlowDispatchMode::kGranularPropagateBlock);
      SubfunctionBoundarySnapshot snap;
      snap.subfunction_id = SubfunctionId::kPropagateBlock;
      snap.optimize_level = profile.optimize_level;
      snap.c_flags = profile.c_flags;
      snap.gp_symbol_sizes = profile.gp_symbol_sizes;
      snap.post_state = gran_post;
      const RightInverseResult res = verifier->VerifySubfunctionBoundaryRightInverse(snap);
      EXPECT_TRUE(res.matches) << label << " [granular]: " << res.diff_detail;

      const RtlControlFlowGraph lifted_pre = lifter::InvertPropagateBlock(gran_post, profile);
      ASSERT_FALSE(lifted_pre.rpo_blocks.empty()) << label << " [granular lifted empty]";
      const RtlControlFlowGraph replayed =
          RunLiveGccForward(lifted_pre, profile, FlowDispatchMode::kGranularPropagateBlock);
      ExpectFullSidebandEqual(replayed.sideband, gran_post.sideband,
                              absl::StrCat(label, " [granular sideband]"),
                              /*check_reg_renumber=*/profile.optimize_level <= 0);
    }

    if (check_life_analysis) {
      const RtlControlFlowGraph life_post =
          RunLiveGccForward(pre_cfg, profile, FlowDispatchMode::kGccLifeAnalysis);
      hooks->ApplyCompilationProfile(profile);
      const RightInverseResult res = verifier->VerifyPropagateBlockRightInverse(life_post);
      EXPECT_TRUE(res.matches) << label << " [life_analysis]: " << res.diff_detail;

      const RtlControlFlowGraph lifted_pre = lifter::InvertPropagateBlock(life_post, profile);
      ASSERT_FALSE(lifted_pre.rpo_blocks.empty()) << label << " [life_analysis lifted empty]";
      const RtlControlFlowGraph replayed =
          RunLiveGccForward(lifted_pre, profile, FlowDispatchMode::kGccLifeAnalysis);
      ExpectFullSidebandEqual(replayed.sideband, life_post.sideband,
                              absl::StrCat(label, " [life_analysis sideband]"),
                              /*check_reg_renumber=*/profile.optimize_level <= 0);
    }
  }

  static GccContext* ctx;
  static FunctionHooks* hooks;
  static ProductionPropagateBlockProvider* provider;
  static RightInverseVerifier* verifier;
};

GccContext* InvertPropagateBlockTest::ctx = nullptr;
FunctionHooks* InvertPropagateBlockTest::hooks = nullptr;
ProductionPropagateBlockProvider* InvertPropagateBlockTest::provider = nullptr;
RightInverseVerifier* InvertPropagateBlockTest::verifier = nullptr;

// =============================================================================
// 1. Input Validation Negative Tests
// =============================================================================

TEST_F(InvertPropagateBlockTest, RejectsInvalidEmptyMalformedAndLoopUnbalancedCfgs) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const CompilationProfile o0{.optimize_level = 0, .c_flags = {"-O0", "-mips2"}};

  auto expect_invalid = [&](const RtlControlFlowGraph& bad_cfg, const CompilationProfile& prof,
                            std::string_view label) {
    EXPECT_FALSE(InvertPropagateBlockCfg(bad_cfg, prof).ok()) << label;
    EXPECT_TRUE(InvertPropagateBlock(bad_cfg, prof).rpo_blocks.empty()) << label;
    const StageStepOutput step = InvertPropagateBlockWithChoices(bad_cfg, prof, {});
    EXPECT_FALSE(step.ok) << label;
    EXPECT_EQ(step.conflict.failing_stage, PipelineStage::kStage8Flow) << label;
    EXPECT_TRUE(step.conflict.is_global_conflict) << label;
    EXPECT_FALSE(step.conflict.reason.empty()) << label;
  };

  // 1) Empty CFG.
  {
    RtlControlFlowGraph empty;
    empty.pass = RtlPassKind::kFlow;
    expect_invalid(empty, o2, "empty_cfg");
  }

  // 2) 0-total-insn CFG (1 empty block).
  {
    RtlControlFlowGraph zero_insns;
    zero_insns.pass = RtlPassKind::kFlow;
    zero_insns.rpo_blocks.resize(1);
    zero_insns.rpo_blocks[0].id = 0;
    expect_invalid(zero_insns, o2, "zero_total_insns");
  }

  // 3) Out-of-range successor.
  {
    RtlControlFlowGraph bad_succ;
    bad_succ.pass = RtlPassKind::kFlow;
    bad_succ.rpo_blocks.resize(1);
    bad_succ.rpo_blocks[0].id = 0;
    bad_succ.rpo_blocks[0].successors = {3};
    bad_succ.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
    expect_invalid(bad_succ, o2, "out_of_range_successor");
  }

  // 4) Out-of-range `addr_vec_targets`.
  {
    RtlControlFlowGraph bad_av;
    bad_av.pass = RtlPassKind::kFlow;
    bad_av.rpo_blocks.resize(1);
    bad_av.rpo_blocks[0].id = 0;
    bad_av.rpo_blocks[0].addr_vec_targets = {5};
    bad_av.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
    expect_invalid(bad_av, o2, "out_of_range_addr_vec");
  }

  // 5) Unparseable RTL S-expression.
  {
    RtlControlFlowGraph bad_sexpr;
    bad_sexpr.pass = RtlPassKind::kFlow;
    bad_sexpr.rpo_blocks.resize(1);
    bad_sexpr.rpo_blocks[0].id = 0;
    bad_sexpr.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (const_int 1");
    expect_invalid(bad_sexpr, o2, "unparseable_sexpr");
  }

  // 6) Unknown RTL op.
  {
    RtlControlFlowGraph bad_op;
    bad_op.pass = RtlPassKind::kFlow;
    bad_op.rpo_blocks.resize(1);
    bad_op.rpo_blocks[0].id = 0;
    bad_op.rpo_blocks[0].AddPatternOnly("(bogus_opcode:SI (reg:SI 4 a0))");
    expect_invalid(bad_op, o2, "unknown_rtl_op");
  }

  // 7) Unbalanced `NOTE_INSN_LOOP_END` (rejected at BOTH `-O2` and `-O0`).
  {
    RtlControlFlowGraph bad_loop;
    bad_loop.pass = RtlPassKind::kFlow;
    bad_loop.rpo_blocks.resize(1);
    bad_loop.rpo_blocks[0].id = 0;
    bad_loop.rpo_blocks[0].AddLoopNote(RtlLoopNoteKind::kLoopEnd);
    bad_loop.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 4 a0))");
    bad_loop.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
    expect_invalid(bad_loop, o2, "unbalanced_loop_end_o2");
    expect_invalid(bad_loop, o0, "unbalanced_loop_end_o0");
  }
}

// =============================================================================
// 2. Positive Synthetic Right-Inverse & Sideband Tests
// =============================================================================

TEST_F(InvertPropagateBlockTest, PreservesAllNonLivenessNotesDiamondLoopsTablejumpAndCalls) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  // 1) Non-liveness note preservation (`REG_EQUAL`, `REG_EQUIV`, `REG_LIBCALL`,
  //    `REG_RETVAL`, `REG_NO_CONFLICT`, `REG_WAS_0`, `REG_LABEL`, `REG_NONNEG`).
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kFlow;
    pre.sideband.max_regno = 82;
    pre.rpo_blocks.resize(2);

    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].successors = {1};
    // REG_EQUAL + REG_NONNEG
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 72) (const_int 7)) "
        "(expr_list:REG_EQUAL (const_int 7) "
        "(expr_list:REG_NONNEG (const_int 0) (nil)))");
    // REG_EQUIV
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 73) (reg:SI 4 a0)) "
        "(expr_list:REG_EQUIV (mem:SI (reg:SI 29 sp)) (nil))");
    // REG_WAS_0
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 74) (plus:SI (reg:SI 72) (reg:SI 73))) "
        "(expr_list:REG_WAS_0 (nil))");
    // Paired REG_LIBCALL / REG_NO_CONFLICT / REG_RETVAL live span
    pre.rpo_blocks[0].AddPatternOnly("(clobber (reg:DI 75)) (insn_list:REG_LIBCALL (nil))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (subreg:SI (reg:DI 75) 0) (reg:SI 74)) "
        "(expr_list:REG_NO_CONFLICT (reg:SI 72) (nil))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (subreg:SI (reg:DI 75) 1) (reg:SI 73)) "
        "(expr_list:REG_NO_CONFLICT (reg:SI 72) (nil))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:DI 76) (reg:DI 75)) (insn_list:REG_RETVAL (nil))");
    // REG_LABEL referencing L0 (B1)
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 77) (label_ref:SI L0)) "
        "(expr_list:REG_LABEL (code_label L0) (nil))");

    pre.rpo_blocks[1].id = 1;
    pre.rpo_blocks[1].has_label = true;
    pre.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 78) (plus:SI (subreg:SI (reg:DI 76) 0) (reg:SI 77)))");
    pre.rpo_blocks[1].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 78))");
    pre.rpo_blocks[1].AddPatternOnly("(use (reg/i:SI 2 v0))");

    ExpectRightInverseFromPreCfg(pre, o2, "non_liveness_notes");
  }

  // 2) Multi-block diamond + nested loops (`LOOP_BEG`/`LOOP_END`) + `CALL_INSN`
  //    with explicit `call_fusage` + `PARALLEL` with `(clobber (scratch:SI))`.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kFlow;
    pre.sideband.max_regno = 82;
    pre.rpo_blocks.resize(4);

    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].successors = {2, 1};
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (reg:SI 5 a1))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (ne (reg:SI 72) (const_int 0)) (label_ref L0) (pc)))");

    // B1: alternate diamond arm -> jumps to B3 (synthesized unconditional jump).
    pre.rpo_blocks[1].id = 1;
    pre.rpo_blocks[1].successors = {3};
    pre.rpo_blocks[1].AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 73) (const_int 10)))");

    // B2: nested loop with call + explicit call_fusage + scratch clobber parallel;
    // branches back to B2 (`L0`) or falls through to B3 (`2 + 1`).
    pre.rpo_blocks[2].id = 2;
    pre.rpo_blocks[2].has_label = true;
    pre.rpo_blocks[2].successors = {2, 3};
    pre.rpo_blocks[2].AddLoopNote(RtlLoopNoteKind::kLoopBeg);
    pre.rpo_blocks[2].AddPatternOnly("(set (reg:SI 4 a0) (reg:SI 72))");
    RtlInsn call_insn;
    call_insn.canonical_pattern =
        "(parallel [(set (reg:SI 2 v0) (call (mem:QI (symbol_ref:SI (\"helper\"))) (const_int 0))) "
        "(clobber (reg:SI 31 ra))])";
    call_insn.has_explicit_call_fusage = true;
    auto fu = RtlExpr::Parse("(use (reg:SI 4 a0))");
    ASSERT_TRUE(fu.ok()) << fu.status();
    call_insn.call_fusage.push_back(*fu);
    pre.rpo_blocks[2].AddInsn(std::move(call_insn));
    pre.rpo_blocks[2].AddPatternOnly(
        "(parallel [(set (reg:SI 73) (plus:SI (reg:SI 73) (reg:SI 2 v0))) "
        "(clobber (scratch:SI))])");
    pre.rpo_blocks[2].AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 72) (const_int -1)))");
    pre.rpo_blocks[2].AddLoopNote(RtlLoopNoteKind::kLoopEnd);
    pre.rpo_blocks[2].AddPatternOnly(
        "(set (pc) (if_then_else (ne (reg:SI 72) (const_int 0)) (label_ref L0) (pc)))");

    // B3: join + return.
    pre.rpo_blocks[3].id = 3;
    pre.rpo_blocks[3].has_label = true;
    pre.rpo_blocks[3].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 73))");
    pre.rpo_blocks[3].AddPatternOnly("(use (reg/i:SI 2 v0))");

    ExpectRightInverseFromPreCfg(pre, o2, "diamond_loop_call_scratch");
  }

  // 3) `switch` tablejump (`addr_vec_targets`) + empty labeled block (after dead-store deletion).
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kFlow;
    pre.sideband.max_regno = 78;
    pre.rpo_blocks.resize(4);

    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].successors = {1, 2};
    pre.rpo_blocks[0].addr_vec_targets = {1, 2};
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (reg:SI 5 a1))");
    pre.rpo_blocks[0].AddPatternOnly("(parallel [(set (pc) (reg:SI 72)) (use (label_ref L0))])");

    // B1: labeled block with sole dead store -> becomes empty labeled block with barrier!
    pre.rpo_blocks[1].id = 1;
    pre.rpo_blocks[1].has_label = true;
    pre.rpo_blocks[1].successors = {3};
    pre.rpo_blocks[1].AddPatternOnly("(set (reg:SI 75) (const_int 123))");

    pre.rpo_blocks[2].id = 2;
    pre.rpo_blocks[2].has_label = true;
    pre.rpo_blocks[2].successors = {3};
    pre.rpo_blocks[2].AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 73) (const_int 5)))");

    pre.rpo_blocks[3].id = 3;
    pre.rpo_blocks[3].has_label = true;
    pre.rpo_blocks[3].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 73))");
    pre.rpo_blocks[3].AddPatternOnly("(use (reg/i:SI 2 v0))");

    ExpectRightInverseFromPreCfg(pre, o2, "tablejump_empty_labeled");
  }
}

TEST_F(InvertPropagateBlockTest, MultiWordDiDfVolatileLoadsAndO0StupidLifeAnalysis) {
  const CompilationProfile mips2_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const CompilationProfile mips3_64_o2{.optimize_level = 2,
                                       .c_flags = {"-O2", "-mips3", "-mgp64", "-mfp64"}};
  const CompilationProfile o0{.optimize_level = 0, .c_flags = {"-O0", "-mips2"}};

  // 1) Multi-word `DI`/`DF` hard reg partial deaths across `-mips2` vs `-mips3 -mgp64 -mfp64`.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kFlow;
    pre.sideband.max_regno = 76;
    pre.rpo_blocks.resize(1);
    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:DI 72) (reg:DI 4 a0))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:DF 73) (reg:DF 44 $f12))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg/i:DI 2 v0) (reg:DI 72))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg/i:DF 32 $f0) (reg:DF 73))");
    pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:DI 2 v0))");
    pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:DF 32 $f0))");

    ExpectRightInverseFromPreCfg(pre, mips2_o2, "multiword_mips2");
    ExpectRightInverseFromPreCfg(pre, mips3_64_o2, "multiword_mips3_64");
  }

  // 2) Live volatile load (both modes) + dead volatile load (`kGccLifeAnalysis`).
  {
    RtlControlFlowGraph pre_live;
    pre_live.pass = RtlPassKind::kFlow;
    pre_live.sideband.max_regno = 76;
    pre_live.sideband.pointer_regnos = {72};
    pre_live.rpo_blocks.resize(1);
    pre_live.rpo_blocks[0].id = 0;
    pre_live.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
    pre_live.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (mem/v:SI (reg:SI 72)))");
    pre_live.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 73))");
    pre_live.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
    ExpectRightInverseFromPreCfg(pre_live, mips2_o2, "live_volatile_load");

    // Dead volatile load survives in `RunLifeAnalysis()` (`uid_volatile = 1`),
    // deleted in granular (`uid_volatile = 0`).
    RtlControlFlowGraph pre_dead_vol;
    pre_dead_vol.pass = RtlPassKind::kFlow;
    pre_dead_vol.sideband.max_regno = 76;
    pre_dead_vol.sideband.pointer_regnos = {72};
    pre_dead_vol.rpo_blocks.resize(1);
    pre_dead_vol.rpo_blocks[0].id = 0;
    pre_dead_vol.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
    pre_dead_vol.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (mem/v:SI (reg:SI 72)))");
    pre_dead_vol.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    pre_dead_vol.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
    ExpectRightInverseFromPreCfg(pre_dead_vol, mips2_o2, "dead_volatile_load",
                                 /*check_granular=*/true, /*check_life_analysis=*/true);

    // Check `require_both_dispatch_modes = true` catches the mode divergence cleanly!
    const RtlControlFlowGraph life_post =
        RunLiveGccForward(pre_dead_vol, mips2_o2, FlowDispatchMode::kGccLifeAnalysis);
    const StageStepOutput life_only = InvertPropagateBlockWithChoices(
        life_post, mips2_o2, {}, {}, FlowDispatchMode::kGccLifeAnalysis,
        /*require_both_dispatch_modes=*/false);
    EXPECT_TRUE(life_only.ok);
    const StageStepOutput both_req = InvertPropagateBlockWithChoices(
        life_post, mips2_o2, {}, {}, FlowDispatchMode::kGccLifeAnalysis,
        /*require_both_dispatch_modes=*/true);
    EXPECT_FALSE(both_req.ok);
    EXPECT_EQ(both_req.conflict.failing_stage, PipelineStage::kStage8Flow);
    EXPECT_EQ(both_req.conflict.blamed_blocks, (absl::btree_set<size_t>{0}));
  }

  // 3) `-O0` `stupid_life_analysis` (verifies BOTH boundaries AND exact `reg_renumber`!).
  {
    RtlControlFlowGraph pre_o0;
    pre_o0.pass = RtlPassKind::kFlow;
    pre_o0.sideband.max_regno = 76;
    pre_o0.rpo_blocks.resize(1);
    pre_o0.rpo_blocks[0].id = 0;
    pre_o0.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
    pre_o0.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (reg:SI 5 a1))");
    pre_o0.rpo_blocks[0].AddPatternOnly("(set (reg:SI 74) (plus:SI (reg:SI 72) (reg:SI 73)))");
    pre_o0.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 74))");
    pre_o0.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    ExpectRightInverseFromPreCfg(pre_o0, o0, "o0_stupid_life");
  }

  // 4) `asm_operands/v` with dying inputs and `(clobber (mem:BLK (scratch)))` barrier:
  //    verifies exact `print-rtl.c` `0[ ... ] [ ... ]` formatting across both `-O2` and `-O0`.
  {
    RtlControlFlowGraph pre_asm;
    pre_asm.pass = RtlPassKind::kFlow;
    pre_asm.sideband.max_regno = 76;
    pre_asm.sideband.pointer_regnos = {72};
    pre_asm.rpo_blocks.resize(1);
    pre_asm.rpo_blocks[0].id = 0;
    pre_asm.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
    pre_asm.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (reg:SI 5 a1))");
    pre_asm.rpo_blocks[0].AddPatternOnly("(set (reg:SI 74) (reg:SI 6 a2))");
    pre_asm.rpo_blocks[0].AddPatternOnly("(set (mem:SI (reg:SI 72)) (reg:SI 73))");
    pre_asm.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (asm_operands/v (\"\") (\"\") 0[ (reg:SI 73) (reg:SI 74) ] "
        "[ (asm_input:SI (\"r\")) (asm_input:SI (\"r\")) ] (\"\") 10) "
        "(clobber (mem:BLK (scratch))) ] )");
    pre_asm.rpo_blocks[0].AddPatternOnly("(set (mem:SI (reg:SI 72)) (reg:SI 73))");
    pre_asm.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 73))");
    pre_asm.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    ExpectRightInverseFromPreCfg(pre_asm, mips2_o2, "asm_operands_o2");
    ExpectRightInverseFromPreCfg(pre_asm, o0, "asm_operands_o0");
  }
}

// =============================================================================
// 3. Negative Out-of-Image & Minimal 1-Block ConflictWitness Tests
// =============================================================================

TEST_F(InvertPropagateBlockTest, RejectsOutOfImageCfgsWithMinimalOneBlockConflictWitness) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const CompilationProfile o0{.optimize_level = 0, .c_flags = {"-O0", "-mips2"}};

  // Build a genuine 2-block `.05.flow` baseline:
  // B0 defines cross-block `r72` and `r73`, falls through to B1.
  // B1 uses `r72` + `r73` and a block-local `r75`.
  RtlControlFlowGraph pre;
  pre.pass = RtlPassKind::kFlow;
  pre.sideband.max_regno = 78;
  pre.sideband.pointer_regnos = {74};
  pre.rpo_blocks.resize(2);
  pre.rpo_blocks[0].id = 0;
  pre.rpo_blocks[0].successors = {1};
  pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
  pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (reg:SI 5 a1))");
  pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 74) (reg:SI 6 a2))");
  pre.rpo_blocks[1].id = 1;
  pre.rpo_blocks[1].has_label = true;
  pre.rpo_blocks[1].AddPatternOnly("(set (reg:SI 75) (plus:SI (reg:SI 72) (reg:SI 73)))");
  pre.rpo_blocks[1].AddPatternOnly("(set (mem:SI (reg:SI 74)) (reg:SI 75))");
  pre.rpo_blocks[1].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 75))");
  pre.rpo_blocks[1].AddPatternOnly("(use (reg/i:SI 2 v0))");

  const RtlControlFlowGraph valid_flow =
      RunLiveGccForward(pre, o2, FlowDispatchMode::kGranularPropagateBlock);
  ASSERT_TRUE(InvertPropagateBlockWithChoices(valid_flow, o2, {}).ok);

  // 1) Stale `REG_DEAD` on still-live cross-block `r72` in B0 -> blames B0 + `blamed_pseudos =
  // {72}`.
  {
    RtlControlFlowGraph bad = valid_flow;
    bad.rpo_blocks[0].instructions[0] =
        "(set (reg:SI 72) (reg:SI 4 a0)) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) "
        "(expr_list:REG_DEAD (reg:SI 72) (nil)))";
    bad.rpo_blocks[0].rtl_insns[0].canonical_pattern = bad.rpo_blocks[0].instructions[0];

    const StageStepOutput out = InvertPropagateBlockWithChoices(bad, o2, {});
    EXPECT_FALSE(out.ok);
    EXPECT_EQ(out.conflict.failing_stage, PipelineStage::kStage8Flow);
    EXPECT_EQ(out.conflict.blamed_blocks, (absl::btree_set<size_t>{0}));
    EXPECT_EQ(out.conflict.blamed_pseudos, (absl::btree_set<int>{72}));
  }

  // 2) Missing `REG_DEAD` on purely block-local `r75` in B1 -> blames B1, `blamed_pseudos` EMPTY!
  {
    RtlControlFlowGraph bad = valid_flow;
    // Strip REG_DEAD on `(set (reg/i:SI 2 v0) (reg:SI 75))`.
    bad.rpo_blocks[1].instructions[2] = "(set (reg/i:SI 2 v0) (reg:SI 75))";
    bad.rpo_blocks[1].rtl_insns[2].canonical_pattern = bad.rpo_blocks[1].instructions[2];

    const StageStepOutput out = InvertPropagateBlockWithChoices(bad, o2, {});
    EXPECT_FALSE(out.ok);
    EXPECT_EQ(out.conflict.blamed_blocks, (absl::btree_set<size_t>{1}));
    EXPECT_TRUE(out.conflict.blamed_pseudos.empty());
  }

  // 3) Swapped `REG_DEAD` note order on `(set (reg:SI 75) (plus:SI (reg:SI 72) (reg:SI 73)))`
  //    in B1 -> populates `preferred_block_dead_note_orders[1][0]`!
  {
    RtlControlFlowGraph bad = valid_flow;
    // Flow emits `(REG_DEAD 72)` before `(REG_DEAD 73)` (RTL operands visited right-to-left:
    // 73 prepended first, then 72 prepended ahead of 73). Swap to `(73, 72)`.
    bad.rpo_blocks[1].instructions[0] =
        "(set (reg:SI 75) (plus:SI (reg:SI 72) (reg:SI 73))) "
        "(expr_list:REG_DEAD (reg:SI 73) (expr_list:REG_DEAD (reg:SI 72) (nil)))";
    bad.rpo_blocks[1].rtl_insns[0].canonical_pattern = bad.rpo_blocks[1].instructions[0];

    const StageStepOutput out = InvertPropagateBlockWithChoices(bad, o2, {});
    EXPECT_FALSE(out.ok);
    EXPECT_EQ(out.conflict.blamed_blocks, (absl::btree_set<size_t>{1}));
    ASSERT_TRUE(out.conflict.preferred_block_dead_note_orders.contains(1));
    ASSERT_TRUE(out.conflict.preferred_block_dead_note_orders.at(1).contains(0));
    EXPECT_EQ(out.conflict.preferred_block_dead_note_orders.at(1).at(0),
              (std::vector<int>{72, 73}));
  }

  // 4) Dead scalar store present in `.05.flow` (B1) -> rejected, blames B1, local pseudo not
  // blamed.
  {
    RtlControlFlowGraph bad = valid_flow;
    bad.rpo_blocks[1].AddPatternOnly("(set (reg:SI 76) (const_int 999))");
    // Move before return use so block ends properly.
    std::swap(bad.rpo_blocks[1].instructions[3], bad.rpo_blocks[1].instructions[4]);
    std::swap(bad.rpo_blocks[1].rtl_insns[3], bad.rpo_blocks[1].rtl_insns[4]);

    const StageStepOutput out = InvertPropagateBlockWithChoices(bad, o2, {});
    EXPECT_FALSE(out.ok);
    EXPECT_EQ(out.conflict.blamed_blocks, (absl::btree_set<size_t>{1}));
    EXPECT_TRUE(out.conflict.blamed_pseudos.empty());
  }

  // 4b) Dead local scalar store inserted at index 0 BEFORE cross-block insns in B1:
  //     surviving insns shift by -1 on replay, so `CollectCrossBlockBlamedPseudos` must
  //     skip deleted indices and keep `blamed_pseudos` EMPTY (never falsely blaming r72/r73).
  {
    RtlControlFlowGraph bad = valid_flow;
    const std::string dead_local = "(set (reg:SI 76) (const_int 1234))";
    bad.rpo_blocks[1].instructions.insert(bad.rpo_blocks[1].instructions.begin(), dead_local);
    RtlInsn dead_rinsn;
    dead_rinsn.canonical_pattern = dead_local;
    bad.rpo_blocks[1].rtl_insns.insert(bad.rpo_blocks[1].rtl_insns.begin(), dead_rinsn);

    const StageStepOutput out = InvertPropagateBlockWithChoices(bad, o2, {});
    EXPECT_FALSE(out.ok);
    EXPECT_EQ(out.conflict.blamed_blocks, (absl::btree_set<size_t>{1}));
    EXPECT_TRUE(out.conflict.blamed_pseudos.empty());
  }

  // 4c) Dead cross-block `(set (subreg:SI (reg:DI 72) 0) ...)` in B1 unwraps `SUBREG`
  //     and accurately blames cross-block pseudo `72`.
  {
    RtlControlFlowGraph bad = valid_flow;
    const std::string dead_subreg = "(set (subreg:SI (reg:DI 72) 0) (const_int 0))";
    bad.rpo_blocks[1].instructions.insert(bad.rpo_blocks[1].instructions.begin() + 3, dead_subreg);
    RtlInsn dead_rinsn;
    dead_rinsn.canonical_pattern = dead_subreg;
    bad.rpo_blocks[1].rtl_insns.insert(bad.rpo_blocks[1].rtl_insns.begin() + 3, dead_rinsn);

    const StageStepOutput out = InvertPropagateBlockWithChoices(bad, o2, {});
    EXPECT_FALSE(out.ok);
    EXPECT_EQ(out.conflict.blamed_blocks, (absl::btree_set<size_t>{1}));
    EXPECT_EQ(out.conflict.blamed_pseudos, (absl::btree_set<int>{72}));
  }

  // 5) Redundant `MEM` store present in `.05.flow` (B1) -> rejected, blames B1.
  {
    RtlControlFlowGraph bad = valid_flow;
    const std::string dup_store = "(set (mem:SI (reg:SI 74)) (reg:SI 75))";
    bad.rpo_blocks[1].instructions.insert(bad.rpo_blocks[1].instructions.begin() + 1, dup_store);
    RtlInsn dup_rinsn;
    dup_rinsn.canonical_pattern = dup_store;
    bad.rpo_blocks[1].rtl_insns.insert(bad.rpo_blocks[1].rtl_insns.begin() + 1, dup_rinsn);

    const StageStepOutput out = InvertPropagateBlockWithChoices(bad, o2, {});
    EXPECT_FALSE(out.ok);
    EXPECT_EQ(out.conflict.blamed_blocks, (absl::btree_set<size_t>{1}));
  }

  // 6) `-O0` input containing a stray `REG_DEAD` note -> rejected with 1-block witness.
  {
    RtlControlFlowGraph bad_o0 = RunLiveGccForward(pre, o0, FlowDispatchMode::kGccLifeAnalysis);
    bad_o0.rpo_blocks[0].instructions[0] =
        "(set (reg:SI 72) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))";
    bad_o0.rpo_blocks[0].rtl_insns[0].canonical_pattern = bad_o0.rpo_blocks[0].instructions[0];

    const StageStepOutput out = InvertPropagateBlockWithChoices(bad_o0, o0, {});
    EXPECT_FALSE(out.ok);
    EXPECT_EQ(out.conflict.blamed_blocks, (absl::btree_set<size_t>{0}));
    EXPECT_TRUE(InvertPropagateBlock(bad_o0, o0).rpo_blocks.empty());
  }

  // 7) Explicit `(reg/f:SI 72)` with `sideband.pointer_regnos` omitting `72` ->
  //    rejected with minimal 1-block blame pointing to the `/f` block (both
  //    single-block B0 and 2-block B1).
  {
    RtlControlFlowGraph ptr_pre;
    ptr_pre.pass = RtlPassKind::kFlow;
    ptr_pre.sideband.max_regno = 74;
    ptr_pre.rpo_blocks.resize(1);
    ptr_pre.rpo_blocks[0].id = 0;
    ptr_pre.rpo_blocks[0].AddPatternOnly("(set (reg/f:SI 72) (reg:SI 4 a0))");
    ptr_pre.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg/f:SI 72))");
    ptr_pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    const RtlControlFlowGraph valid_ptr_flow =
        RunLiveGccForward(ptr_pre, o2, FlowDispatchMode::kGranularPropagateBlock);
    ASSERT_EQ(valid_ptr_flow.sideband.pointer_regnos, (std::vector<int>{72}));
    ASSERT_TRUE(InvertPropagateBlockWithChoices(valid_ptr_flow, o2, {}).ok);

    RtlControlFlowGraph bad = valid_ptr_flow;
    const size_t pos = bad.rpo_blocks[0].instructions[0].find("(reg:SI 72)");
    ASSERT_NE(pos, std::string::npos);
    bad.rpo_blocks[0].instructions[0].replace(pos, std::string_view("(reg:SI 72)").size(),
                                              "(reg/f:SI 72)");
    bad.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    bad.sideband.pointer_regnos.clear();
    EXPECT_FALSE(InvertPropagateBlockCfg(bad, o2).ok());
    EXPECT_TRUE(InvertPropagateBlock(bad, o2).rpo_blocks.empty());
    const StageStepOutput out = InvertPropagateBlockWithChoices(bad, o2, {});
    EXPECT_FALSE(out.ok);
    EXPECT_EQ(out.conflict.failing_stage, PipelineStage::kStage8Flow);
    EXPECT_EQ(out.conflict.blamed_blocks, (absl::btree_set<size_t>{0}));
  }

  // 8) 2-block `.05.flow` where per-block RTL matches on BOTH blocks verbatim,
  //    while `sideband.pointer_regnos` carries an out-of-image virtual regno
  //    `68` (never emitted by GCC Stage 8 `DematerializeToCfg`, which records
  //    user pseudos `>= 72`): `VerifyFlowReplay` keeps `mismatched_blocks`
  //    empty and `BuildFlowConflictWitness` reports `is_global_conflict == true`
  //    (anchor B0). Also verify an explicit `(reg/f:SI 72)` with cleared
  //    `pointer_regnos` in B1 blames `{1}`.
  {
    RtlControlFlowGraph two_blk_pre;
    two_blk_pre.pass = RtlPassKind::kFlow;
    two_blk_pre.sideband.max_regno = 76;
    two_blk_pre.rpo_blocks.resize(2);

    two_blk_pre.rpo_blocks[0].id = 0;
    two_blk_pre.rpo_blocks[0].successors = {1};
    two_blk_pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (reg:SI 4 a0))");

    two_blk_pre.rpo_blocks[1].id = 1;
    two_blk_pre.rpo_blocks[1].has_label = true;
    two_blk_pre.rpo_blocks[1].AddPatternOnly("(set (reg/f:SI 72) (reg:SI 5 a1))");
    two_blk_pre.rpo_blocks[1].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg/f:SI 72) (reg:SI 73)))");
    two_blk_pre.rpo_blocks[1].AddPatternOnly("(use (reg/i:SI 2 v0))");

    const RtlControlFlowGraph valid_two_blk =
        RunLiveGccForward(two_blk_pre, o2, FlowDispatchMode::kGranularPropagateBlock);
    ASSERT_EQ(valid_two_blk.rpo_blocks.size(), 2U);
    ASSERT_EQ(valid_two_blk.sideband.pointer_regnos, (std::vector<int>{72}));
    ASSERT_TRUE(InvertPropagateBlockWithChoices(valid_two_blk, o2, {}).ok);

    // 8a) Global-only sideband mismatch (`mismatched_blocks.empty()`).
    RtlControlFlowGraph bad_global = valid_two_blk;
    bad_global.sideband.pointer_regnos = {68, 72};
    EXPECT_FALSE(InvertPropagateBlockCfg(bad_global, o2).ok());
    EXPECT_TRUE(InvertPropagateBlock(bad_global, o2).rpo_blocks.empty());
    const StageStepOutput out_global = InvertPropagateBlockWithChoices(bad_global, o2, {});
    EXPECT_FALSE(out_global.ok);
    EXPECT_EQ(out_global.conflict.failing_stage, PipelineStage::kStage8Flow);
    EXPECT_TRUE(out_global.conflict.is_global_conflict);
    EXPECT_EQ(out_global.conflict.blamed_blocks, (absl::btree_set<size_t>{0}));
    EXPECT_TRUE(out_global.conflict.blamed_pseudos.empty());

    // 8b) Explicit `(reg/f:SI 72)` in B1 with omitted `pointer_regnos` blames B1.
    RtlControlFlowGraph bad_blk1 = valid_two_blk;
    const size_t pos = bad_blk1.rpo_blocks[1].instructions[0].find("(reg:SI 72)");
    ASSERT_NE(pos, std::string::npos);
    bad_blk1.rpo_blocks[1].instructions[0].replace(pos, std::string_view("(reg:SI 72)").size(),
                                                   "(reg/f:SI 72)");
    bad_blk1.rpo_blocks[1].SyncRtlInsnsFromInstructions();
    bad_blk1.sideband.pointer_regnos.clear();
    EXPECT_FALSE(InvertPropagateBlockCfg(bad_blk1, o2).ok());
    EXPECT_TRUE(InvertPropagateBlock(bad_blk1, o2).rpo_blocks.empty());
    const StageStepOutput out_blk1 = InvertPropagateBlockWithChoices(bad_blk1, o2, {});
    EXPECT_FALSE(out_blk1.ok);
    EXPECT_EQ(out_blk1.conflict.failing_stage, PipelineStage::kStage8Flow);
    EXPECT_EQ(out_blk1.conflict.blamed_blocks, (absl::btree_set<size_t>{1}));
  }
}

// =============================================================================
// 4. ChoicePoint, Provenance, & StageGuidance Tests
// =============================================================================

TEST_F(InvertPropagateBlockTest, ChoiceRestoreWas0DeadInitPositiveNegativeAndLiveReplay) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  // 1) Positive: integral `QI` dest with `/v` `RtlFlags` preserved + `REG_WAS_0`.
  //    Both `alt == 0` and `alt == 1` replay bit-exact through BOTH real GCC modes!
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kFlow;
    pre.sideband.max_regno = 76;
    pre.rpo_blocks.resize(1);
    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg/v:QI 72) (reg:QI 4 a0)) (expr_list:REG_WAS_0 (nil))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg/i:QI 2 v0) (reg/v:QI 72))");
    pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:QI 2 v0))");

    const RtlControlFlowGraph flow_post =
        RunLiveGccForward(pre, o2, FlowDispatchMode::kGranularPropagateBlock);

    const StageStepOutput alt0 = InvertPropagateBlockWithChoices(
        flow_post, o2, {}, {}, FlowDispatchMode::kGranularPropagateBlock,
        /*require_both_dispatch_modes=*/true);
    ASSERT_TRUE(alt0.ok) << alt0.conflict.reason;
    ASSERT_EQ(alt0.choice_points.size(), 1U);
    const ChoicePoint& cp = alt0.choice_points[0];
    const uint64_t expected_id = (uint64_t{0} << 32) | (uint64_t{0} << 8) | uint64_t{1};
    EXPECT_EQ(cp.stage, PipelineStage::kStage8Flow);
    EXPECT_EQ(cp.choice_id, expected_id);
    EXPECT_EQ(cp.scope.block_indices, (absl::btree_set<size_t>{0}));
    EXPECT_EQ(cp.num_alternatives, 2U);
    EXPECT_EQ(alt0.cfg.rpo_blocks[0].instructions.size(), 3U);
    EXPECT_EQ(alt0.output_insn_to_input_insn[0], (std::vector<std::optional<size_t>>{0, 1, 2}));
    EXPECT_TRUE(alt0.output_insn_must_precede[0].empty());

    // Activate `alt == 1`: inserts `(set (reg/v:QI 72) (const_int 0))` BEFORE witness insn 0.
    StageAssignments assign;
    assign[expected_id] = 1;
    const StageStepOutput alt1 = InvertPropagateBlockWithChoices(
        flow_post, o2, assign, {}, FlowDispatchMode::kGranularPropagateBlock,
        /*require_both_dispatch_modes=*/true);
    ASSERT_TRUE(alt1.ok) << alt1.conflict.reason;
    ASSERT_EQ(alt1.cfg.rpo_blocks[0].instructions.size(), 4U);
    EXPECT_EQ(alt1.cfg.rpo_blocks[0].instructions[0], "(set (reg/v:QI 72) (const_int 0))");
    EXPECT_EQ(alt1.output_insn_to_input_insn[0],
              (std::vector<std::optional<size_t>>{std::nullopt, 0, 1, 2}));
    EXPECT_EQ(alt1.output_insn_must_precede[0], (std::vector<std::pair<size_t, size_t>>{{0, 1}}));

    // Verify `alt == 0` AND `alt == 1` replay bit-exact through REAL GCC in BOTH modes!
    for (const RtlControlFlowGraph& cand : {alt0.cfg, alt1.cfg}) {
      const RtlControlFlowGraph gran_rep =
          RunLiveGccForward(cand, o2, FlowDispatchMode::kGranularPropagateBlock);
      EXPECT_TRUE(gran_rep.CompareAgainst(flow_post).MatchesExactly());
      const RtlControlFlowGraph life_rep =
          RunLiveGccForward(cand, o2, FlowDispatchMode::kGccLifeAnalysis);
      EXPECT_TRUE(life_rep.CompareAgainst(flow_post).MatchesExactly());
    }

    // Verify `StageGuidance::suppress_choice_blocks` suppresses the choice cleanly.
    StageGuidance suppress;
    suppress.suppress_choice_blocks.insert(0);
    const StageStepOutput suppressed =
        InvertPropagateBlockWithChoices(flow_post, o2, assign, suppress);
    ASSERT_TRUE(suppressed.ok);
    EXPECT_TRUE(suppressed.choice_points.empty());
    EXPECT_EQ(suppressed.cfg.rpo_blocks[0].instructions.size(), 3U);
  }

  // 2) Negative gates: non-integral FP mode (`SF`), dest read in src, and already-preceded-by-0.
  {
    // Float mode `SF` must NOT expose `kRestoreWas0DeadInit`.
    RtlControlFlowGraph pre_fp;
    pre_fp.pass = RtlPassKind::kFlow;
    pre_fp.sideband.max_regno = 76;
    pre_fp.rpo_blocks.resize(1);
    pre_fp.rpo_blocks[0].id = 0;
    pre_fp.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SF 72) (reg:SF 44 $f12)) (expr_list:REG_WAS_0 (nil))");
    pre_fp.rpo_blocks[0].AddPatternOnly("(set (reg/i:SF 32 $f0) (reg:SF 72))");
    pre_fp.rpo_blocks[0].AddPatternOnly("(use (reg/i:SF 32 $f0))");
    const RtlControlFlowGraph fp_post =
        RunLiveGccForward(pre_fp, o2, FlowDispatchMode::kGranularPropagateBlock);
    const StageStepOutput fp_out = InvertPropagateBlockWithChoices(fp_post, o2, {});
    ASSERT_TRUE(fp_out.ok);
    EXPECT_TRUE(fp_out.choice_points.empty());

    // Dest read in src (`r72 = r72 + 1`) must NOT expose `kRestoreWas0DeadInit`.
    RtlControlFlowGraph pre_read;
    pre_read.pass = RtlPassKind::kFlow;
    pre_read.sideband.max_regno = 76;
    pre_read.rpo_blocks.resize(1);
    pre_read.rpo_blocks[0].id = 0;
    pre_read.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
    pre_read.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 72) (plus:SI (reg:SI 72) (const_int 1))) (expr_list:REG_WAS_0 (nil))");
    pre_read.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 72))");
    pre_read.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
    const RtlControlFlowGraph read_post =
        RunLiveGccForward(pre_read, o2, FlowDispatchMode::kGranularPropagateBlock);
    const StageStepOutput read_out = InvertPropagateBlockWithChoices(read_post, o2, {});
    ASSERT_TRUE(read_out.ok);
    EXPECT_TRUE(read_out.choice_points.empty());
  }
}

TEST_F(InvertPropagateBlockTest,
       ChoiceRestoreDeadNoConflictRetvalPositiveCrossBlockNegativeAndReplay) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  // 1) Positive: dead non-call `emit_no_conflict_block` leaves orphaned
  //    `(clobber (reg:DI 72)) (insn_list:REG_LIBCALL (nil)) (expr_list:REG_UNUSED (reg:DI 72)
  //    (nil))`. Both `alt == 0` AND `alt == 1` replay bit-exact in BOTH real GCC modes!
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kFlow;
    pre.sideband.max_regno = 76;
    pre.rpo_blocks.resize(1);
    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].AddPatternOnly("(clobber (reg:DI 72)) (insn_list:REG_LIBCALL (nil))");
    pre.rpo_blocks[0].AddPatternOnly("(set (subreg:SI (reg:DI 72) 0) (reg:SI 4 a0))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:DI 72) (reg:DI 72)) (insn_list:REG_RETVAL (nil))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 5 a1))");
    pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    const RtlControlFlowGraph gran_post =
        RunLiveGccForward(pre, o2, FlowDispatchMode::kGranularPropagateBlock);
    const RtlControlFlowGraph life_post =
        RunLiveGccForward(pre, o2, FlowDispatchMode::kGccLifeAnalysis);
    ASSERT_TRUE(gran_post.CompareAgainst(life_post).MatchesExactly());

    const StageStepOutput alt0 = InvertPropagateBlockWithChoices(
        gran_post, o2, {}, {}, FlowDispatchMode::kGranularPropagateBlock,
        /*require_both_dispatch_modes=*/true);
    ASSERT_TRUE(alt0.ok) << alt0.conflict.reason;
    ASSERT_EQ(alt0.choice_points.size(), 1U);
    const ChoicePoint& cp = alt0.choice_points[0];
    const uint64_t expected_id = (uint64_t{0} << 32) | (uint64_t{0} << 8) | uint64_t{2};
    EXPECT_EQ(cp.stage, PipelineStage::kStage8Flow);
    EXPECT_EQ(cp.choice_id, expected_id);
    EXPECT_EQ(cp.scope.block_indices, (absl::btree_set<size_t>{0}));
    EXPECT_EQ(cp.num_alternatives, 2U);

    StageAssignments assign;
    assign[expected_id] = 1;
    const StageStepOutput alt1 = InvertPropagateBlockWithChoices(
        gran_post, o2, assign, {}, FlowDispatchMode::kGranularPropagateBlock,
        /*require_both_dispatch_modes=*/true);
    ASSERT_TRUE(alt1.ok) << alt1.conflict.reason;
    ASSERT_EQ(alt1.cfg.rpo_blocks[0].instructions.size(), 4U);
    EXPECT_EQ(alt1.cfg.rpo_blocks[0].instructions[1],
              "(set (reg:DI 72) (reg:DI 72)) (insn_list:REG_RETVAL (nil))");
    EXPECT_EQ(alt1.output_insn_to_input_insn[0],
              (std::vector<std::optional<size_t>>{0, std::nullopt, 1, 2}));
    // Witness (0) must precede inserted REG_RETVAL (1).
    EXPECT_EQ(alt1.output_insn_must_precede[0], (std::vector<std::pair<size_t, size_t>>{{0, 1}}));

    // Verify `alt == 0` AND `alt == 1` replay bit-exact through REAL GCC in BOTH modes!
    for (const RtlControlFlowGraph& cand : {alt0.cfg, alt1.cfg}) {
      const RtlControlFlowGraph g =
          RunLiveGccForward(cand, o2, FlowDispatchMode::kGranularPropagateBlock);
      EXPECT_TRUE(g.CompareAgainst(gran_post).MatchesExactly());
      const RtlControlFlowGraph l = RunLiveGccForward(cand, o2, FlowDispatchMode::kGccLifeAnalysis);
      EXPECT_TRUE(l.CompareAgainst(life_post).MatchesExactly());
    }
  }

  // 2) Negative gate (function-wide LIFO scan): matching `REG_RETVAL` exists in a LATER
  //    block `B1`, so B0's `clobber (reg:DI 72)` with `REG_LIBCALL` is NOT orphaned!
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kFlow;
    pre.sideband.max_regno = 76;
    pre.rpo_blocks.resize(2);

    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].successors = {1};
    pre.rpo_blocks[0].AddPatternOnly("(clobber (reg:DI 72)) (insn_list:REG_LIBCALL (nil))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (reg:SI 4 a0))");

    pre.rpo_blocks[1].id = 1;
    pre.rpo_blocks[1].has_label = true;
    pre.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 74) (plus:SI (reg:SI 73) (const_int 1))) (insn_list:REG_RETVAL (nil))");
    pre.rpo_blocks[1].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 74))");
    pre.rpo_blocks[1].AddPatternOnly("(use (reg/i:SI 2 v0))");

    const RtlControlFlowGraph flow_post =
        RunLiveGccForward(pre, o2, FlowDispatchMode::kGranularPropagateBlock);
    const StageStepOutput out = InvertPropagateBlockWithChoices(flow_post, o2, {});
    ASSERT_TRUE(out.ok) << out.conflict.reason;
    EXPECT_TRUE(out.choice_points.empty());
  }
}

TEST_F(InvertPropagateBlockTest, RestoresLabelDeficitsByDefaultAndRespectsDisableFlag) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  // Build a valid `.04.cse2` CFG with an unreferenced `CODE_LABEL` (`L0`) on B1
  // before targeted B2 (`L1`). `DematerializeToCfg(kFlow)` clears `has_label`,
  // leaving shifted `(label_ref L1)` on B0.
  RtlControlFlowGraph pre;
  pre.pass = RtlPassKind::kCse2;
  pre.sideband.max_regno = 76;
  pre.rpo_blocks.resize(3);
  for (size_t b = 0; b < 3; ++b) {
    pre.rpo_blocks[b].id = static_cast<uint32_t>(b);
  }
  pre.rpo_blocks[0].AddPatternOnly(
      "(set (pc) (if_then_else (eq (reg:SI 4 a0) (const_int 0)) (label_ref L1) (pc)))");
  pre.rpo_blocks[0].successors = {2, 1};

  pre.rpo_blocks[1].has_label = true;  // Unreferenced `L0`.
  pre.rpo_blocks[1].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 1))");
  pre.rpo_blocks[1].AddPatternOnly("(use (reg/i:SI 2 v0))");
  pre.rpo_blocks[1].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
  pre.rpo_blocks[1].has_trailing_barrier = true;

  pre.rpo_blocks[2].has_label = true;  // Targeted `L1`.
  pre.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 2))");
  pre.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
  pre.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
  pre.rpo_blocks[2].has_trailing_barrier = true;

  const RtlControlFlowGraph flow_post =
      RunLiveGccForward(pre, o2, FlowDispatchMode::kGranularPropagateBlock);
  ASSERT_EQ(flow_post.rpo_blocks.size(), 3u);
  ASSERT_FALSE(flow_post.rpo_blocks[0].has_label);
  ASSERT_FALSE(flow_post.rpo_blocks[1].has_label);

  // Default (`restore_label_deficits = true`): succeeds and replays bit-exact
  // through live GCC in both granular and life_analysis modes.
  const StageStepOutput step_default = InvertPropagateBlockWithChoices(
      flow_post, o2, {}, {}, FlowDispatchMode::kGranularPropagateBlock,
      /*require_both_dispatch_modes=*/true);
  ASSERT_TRUE(step_default.ok) << step_default.conflict.reason;
  EXPECT_TRUE(step_default.cfg.rpo_blocks[1].has_label);
  const RtlControlFlowGraph rep_gran =
      RunLiveGccForward(step_default.cfg, o2, FlowDispatchMode::kGranularPropagateBlock);
  EXPECT_TRUE(rep_gran.CompareAgainst(flow_post).MatchesExactly());
  const RtlControlFlowGraph rep_life =
      RunLiveGccForward(step_default.cfg, o2, FlowDispatchMode::kGccLifeAnalysis);
  EXPECT_TRUE(rep_life.CompareAgainst(flow_post).MatchesExactly());
  EXPECT_FALSE(InvertPropagateBlock(flow_post, o2).rpo_blocks.empty());

  // With `restore_label_deficits = false`: preserves incoming `has_label` mask
  // verbatim, so the shifted `(label_ref L1)` mismatches B0 (`L0 != L1`).
  const StageStepOutput step_disabled = InvertPropagateBlockWithChoices(
      flow_post, o2, {}, {}, FlowDispatchMode::kGranularPropagateBlock,
      /*require_both_dispatch_modes=*/false, /*restore_label_deficits=*/false);
  EXPECT_FALSE(step_disabled.ok);
  EXPECT_EQ(step_disabled.conflict.failing_stage, PipelineStage::kStage8Flow);
  EXPECT_EQ(step_disabled.conflict.blamed_blocks, (absl::btree_set<size_t>{0}));
}

// =============================================================================
// 5. Full 4,928 Shared Corpus Right-Inverse Verification (32 Shards)
// =============================================================================

class InvertPropagateBlockRoundTripTest : public InvertPropagateBlockTest,
                                          public ::testing::WithParamInterface<RoundTripTestCase> {
};

TEST_P(InvertPropagateBlockRoundTripTest, FullSharedCorpusRightInverseBothModesAndChoices) {
  const RoundTripTestCase& tc = GetParam();
  const absl::StatusOr<const FunctionCompilationTrace*> cached_trace =
      gcc_harness::GetCachedSharedCorpusTrace(tc.test_name);
  ASSERT_TRUE(cached_trace.ok()) << tc.test_name << ": " << cached_trace.status();
  const FunctionCompilationTrace& trace = **cached_trace;
  const CompilationProfile& profile = trace.stage0_input.profile;

  const SubfunctionBoundarySnapshot* prop_snap = nullptr;
  for (const SubfunctionBoundarySnapshot& snap : trace.subfunction_snapshots) {
    if (snap.subfunction_id == SubfunctionId::kPropagateBlock) {
      prop_snap = &snap;
      break;
    }
  }
  ASSERT_NE(prop_snap, nullptr) << tc.test_name;

  // (A) Granular `kPropagateBlock` boundary right-inverse via `RightInverseVerifier`
  //     + exact full sideband parity (including `-O0` `reg_renumber` on live replay!).
  {
    const RightInverseResult gran_res = verifier->VerifySubfunctionBoundaryRightInverse(*prop_snap);
    EXPECT_TRUE(gran_res.matches) << tc.test_name << " [kPropagateBlock]: " << gran_res.diff_detail;

    const RtlControlFlowGraph lifted_pre =
        lifter::InvertPropagateBlock(prop_snap->post_state, profile);
    ASSERT_FALSE(lifted_pre.rpo_blocks.empty()) << tc.test_name << " [lifted empty]";
    const RtlControlFlowGraph replayed =
        RunLiveGccForward(lifted_pre, profile, FlowDispatchMode::kGranularPropagateBlock);
    const absl::btree_set<size_t> deleted_heads = FindDeletedHeadOutputBlocks(
        prop_snap->pre_state, profile, FlowDispatchMode::kGranularPropagateBlock);
    auto model_rep =
        flow_model::RunFlowPass(lifted_pre, profile, FlowDispatchMode::kGranularPropagateBlock);
    ASSERT_TRUE(model_rep.ok()) << model_rep.status();
    ExpectFullSidebandEqual(replayed.sideband, prop_snap->post_state.sideband,
                            tc.test_name + " [kPropagateBlock sideband]",
                            /*check_reg_renumber=*/profile.optimize_level <= 0, deleted_heads,
                            &model_rep->post_cfg.sideband);
  }

  // (B) Full `RunLifeAnalysis()` (`-O1+`) / `stupid_life_analysis` (`-O0`) right-inverse
  //     via `VerifyPropagateBlockRightInverse` + exact full sideband parity!
  {
    const RtlControlFlowGraph life_post =
        RunLiveGccForward(prop_snap->pre_state, profile, FlowDispatchMode::kGccLifeAnalysis);
    hooks->ApplyCompilationProfile(profile);
    const RightInverseResult life_res = verifier->VerifyPropagateBlockRightInverse(life_post);
    EXPECT_TRUE(life_res.matches) << tc.test_name << " [VerifyPropagateBlockRightInverse]: "
                                  << life_res.diff_detail;

    const RtlControlFlowGraph lifted_pre = lifter::InvertPropagateBlock(life_post, profile);
    ASSERT_FALSE(lifted_pre.rpo_blocks.empty()) << tc.test_name << " [life lifted empty]";
    const RtlControlFlowGraph replayed =
        RunLiveGccForward(lifted_pre, profile, FlowDispatchMode::kGccLifeAnalysis);
    const absl::btree_set<size_t> deleted_heads = FindDeletedHeadOutputBlocks(
        prop_snap->pre_state, profile, FlowDispatchMode::kGccLifeAnalysis);
    auto model_rep =
        flow_model::RunFlowPass(lifted_pre, profile, FlowDispatchMode::kGccLifeAnalysis);
    ASSERT_TRUE(model_rep.ok()) << model_rep.status();
    ExpectFullSidebandEqual(replayed.sideband, life_post.sideband,
                            tc.test_name + " [life sideband]",
                            /*check_reg_renumber=*/profile.optimize_level <= 0, deleted_heads,
                            &model_rep->post_cfg.sideband);
  }

  // (C) `InvertPropagateBlockWithChoices` on cached `.05.flow` + verify any exposed choices.
  {
    const StageStepOutput step =
        InvertPropagateBlockWithChoices(prop_snap->post_state, profile, {});
    EXPECT_TRUE(step.ok) << tc.test_name << " [choices alt0]: " << step.conflict.reason;
    EXPECT_EQ(step.output_block_to_input_blocks.size(), prop_snap->post_state.rpo_blocks.size());
    for (const ChoicePoint& cp : step.choice_points) {
      EXPECT_EQ(cp.stage, PipelineStage::kStage8Flow);
      EXPECT_EQ(cp.scope.block_indices.size(), 1U);
      StageAssignments assign;
      assign[cp.choice_id] = 1;
      const StageStepOutput alt1 =
          InvertPropagateBlockWithChoices(prop_snap->post_state, profile, assign);
      EXPECT_TRUE(alt1.ok) << tc.test_name << " [choice " << cp.debug_label
                           << "]: " << alt1.conflict.reason;
    }
  }
}

INSTANTIATE_TEST_SUITE_P(AllRoundTripCases, InvertPropagateBlockRoundTripTest,
                         ::testing::ValuesIn(GetSharedRoundTripTestCases()),
                         [](const ::testing::TestParamInfo<RoundTripTestCase>& info) {
                           return info.param.test_name;
                         });

// =============================================================================
// 6. Held-Out Blind Corpus Verification (Checkpoint F3 — 21 Functions x 7 = 147)
// =============================================================================

void AppendBlindFlowF3Part1(std::vector<RoundTripTestCase>* out) {
  out->push_back(RoundTripTestCase{
      .test_name = "BlindFlowF3DeadCascadeChains",
      .function_name = "BlindFlowF3DeadCascadeChains",
      .original_c = R"(
struct Bf3s40CascadeBox {
  s32 a;
  s32 b;
  s32 c;
  s32 d;
};

s32 BlindFlowF3DeadCascadeChains(s32 x, s32 y, s32 sel) {
  struct Bf3s40CascadeBox box;
  s32 d0;
  s32 d1;
  s32 d2;
  s32 d3;
  s32 d4;
  s32 live0;
  s32 live1;
  s32 branch_live;
  s32 branch_dead;
  s32 join_dead;
  s32 over_val;

  d0 = (x * 3) + y;
  live0 = (x ^ 0x1357) + (y << 1);
  d1 = (d0 ^ 0x5A5A) - x;
  live1 = (live0 + y) ^ (x >> 2);
  d2 = (d1 * 5) + (d0 >> 1);
  d3 = (d2 ^ live0) + 19;
  d4 = (d3 - d1) * 7;

  box.a = live0 + 11;
  box.b = d4 + 3;
  box.c = (d2 ^ d3) + (y * 9);
  box.d = live1 - 5;
  box.b = (live0 ^ live1) + 23;

  if ((sel & 1) != 0) {
    branch_live = (box.a + box.b) ^ (sel << 2);
    branch_dead = (x * 11) + (y * 13) + d4;
    over_val = (x + 17) ^ y;
  } else {
    branch_live = (box.d - box.b) + (sel * 3);
    branch_dead = (y * 7) - (x * 5) + d2;
    over_val = (y - 29) ^ x;
  }

  join_dead = (branch_dead * 9) + (live0 ^ 0x33);
  over_val = (over_val << 1) ^ join_dead;
  over_val = branch_live + box.a + box.d;

  if ((sel & 2) != 0) {
    s32 dead_tail;
    dead_tail = (join_dead + branch_dead) ^ box.b;
    box.c = dead_tail + 41;
    over_val += (live1 ^ box.b);
  } else {
    over_val -= (live0 & 0x7FF);
  }

  return over_val + box.b;
}
)",
  });
  out->push_back(RoundTripTestCase{
      .test_name = "BlindFlowF3DeadLoopAccumulator",
      .function_name = "BlindFlowF3DeadLoopAccumulator",
      .original_c = R"(
struct Bf3s40SensorPacket {
  s32 sample;
  s16 gain;
  u16 flags;
  s8 bias;
  u8 channel;
};

extern s32 Bf3s40PostTelemetry(s32 channel, s32 peak, s32 crc);

s32 BlindFlowF3DeadLoopAccumulator(const struct Bf3s40SensorPacket* pkts,
                                   s32 count,
                                   s32 seed,
                                   u32 mode) {
  s32 i;
  s32 limit;
  s32 sum_energy;
  s32 peak_val;
  s32 crc_mix;
  s32 dead_cycle;
  s32 dead_shadow;
  s32 final_out;

  limit = count;
  if (limit < 0) {
    limit = 0;
  }
  if (limit > 256) {
    limit = 256;
  }

  sum_energy = seed;
  peak_val = -32768;
  crc_mix = (s32)(mode ^ 0x2468U);
  dead_cycle = seed + 7;
  dead_shadow = 0;

  for (i = 0; i < limit; i++) {
    s32 samp;
    s32 g;
    s32 b;
    u32 fl;
    s32 delta;
    s32 scaled;
    s32 mirror;
    s32 shadow_tmp;
    s32 t_dead1;
    s32 t_dead2;

    samp = pkts[i].sample;
    g = (s32)pkts[i].gain;
    b = (s32)pkts[i].bias;
    fl = (u32)pkts[i].flags;

    t_dead1 = (samp * 7) + (g << 2);
    t_dead2 = (t_dead1 ^ 0x1F1F) - b;
    dead_shadow = (t_dead2 * 3) + (s32)fl;

    dead_cycle = (dead_cycle * 13) + (samp ^ 0x55) + b;

    if ((fl & 1U) != 0U) {
      delta = (samp + b) * (g + 1);
      scaled = (delta >> 3) + (s32)pkts[i].channel;
      mirror = (samp ^ g) + (s32)fl;
      shadow_tmp = (mirror * 5) - t_dead1;
    } else {
      delta = (samp - b) * (g - 1);
      scaled = (delta >> 2) - (s32)pkts[i].channel;
      mirror = (samp + g) ^ (s32)fl;
      shadow_tmp = (mirror * 9) + t_dead2;
    }

    dead_shadow = shadow_tmp + mirror;
    mirror = scaled ^ (s32)mode;

    sum_energy += scaled;
    crc_mix = ((crc_mix << 5) - crc_mix) ^ (mirror + delta);
    if (scaled > peak_val) {
      peak_val = scaled;
    }

    if ((fl & 8U) != 0U) {
      s32 tele;
      tele = Bf3s40PostTelemetry((s32)pkts[i].channel, peak_val, crc_mix);
      crc_mix ^= tele;
      dead_cycle += tele;
    }
  }

  dead_cycle = (sum_energy >> 2) ^ crc_mix;
  dead_shadow = peak_val + (s32)(mode & 0xFFU);
  final_out = (dead_cycle + dead_shadow) ^ sum_energy;
  return final_out;
}
)",
  });
  out->push_back(RoundTripTestCase{
      .test_name = "BlindFlowF3DeadStructOverlay",
      .function_name = "BlindFlowF3DeadStructOverlay",
      .original_c = R"(
struct Bf3s40TransformBox {
  s32 px;
  s32 py;
  s32 pz;
  u16 tag;
  s16 scale;
  f32 weight;
  char code;
  u8 mode;
};

extern s32 Bf3s40FoldTransform(s32 x, s32 y, s32 z, f32 w);

s32 BlindFlowF3DeadStructOverlay(const struct Bf3s40TransformBox* in_box,
                                 const char* codes,
                                 s32 len,
                                 s32 bias) {
  struct Bf3s40TransformBox box;
  s32 scratch[4];
  s32 spec_a;
  s32 spec_b;
  f32 spec_f;
  s32 i;
  s32 limit;
  s32 result;

  box.px = in_box->px + bias;
  box.py = in_box->py - bias;
  box.pz = (in_box->px * 3) ^ (in_box->py * 5);
  box.tag = (u16)(in_box->tag + 1U);
  box.scale = in_box->scale;
  box.weight = in_box->weight * 1.25f;
  box.code = in_box->code;
  box.mode = in_box->mode;

  scratch[0] = box.px + box.pz;
  scratch[1] = box.py - box.pz;
  scratch[2] = (s32)box.tag * (s32)box.scale;
  scratch[3] = (scratch[0] ^ scratch[1]) + 77;

  spec_a = 0;
  spec_b = 0;
  spec_f = 0.0f;

  switch (box.mode & 3U) {
    case 0:
      box.px = (box.px << 1) + (s32)box.scale;
      box.pz = (box.py * 7) + 13;
      spec_a = box.px ^ 0x404;
      spec_b = (box.pz * 3) + scratch[0];
      spec_f = box.weight + 2.5f;
      break;
    case 1:
      box.py = (box.py * 3) - (s32)box.tag;
      box.pz = (box.px ^ 0x777) + bias;
      box.weight = box.weight * 0.5f + 1.0f;
      spec_a = box.py + 19;
      spec_b = (spec_a * 5) - scratch[1];
      spec_f = box.weight * 3.0f;
      break;
    case 2:
      box.px += (s32)box.code;
      box.py -= (s32)box.code;
      box.pz = scratch[2] ^ 0x1234;
      spec_a = (box.px + box.py) >> 1;
      spec_b = spec_a ^ box.pz;
      spec_f = box.weight - 0.75f;
      break;
    default:
      box.px = (box.px ^ bias) + 31;
      box.py = (box.py ^ (s32)box.tag) - 17;
      box.pz = (s32)box.scale * 9;
      spec_a = box.px - box.py;
      spec_b = (spec_a << 2) + 5;
      spec_f = box.weight * 1.5f;
      break;
  }

  scratch[3] = spec_b + (s32)spec_f;
  box.pz = (box.px ^ box.py) + (spec_a >> 1);
  scratch[3] = (box.pz + (s32)box.scale) ^ (s32)box.tag;

  limit = len;
  if (limit < 0) {
    limit = 0;
  }
  if (limit > 32) {
    limit = 32;
  }
  for (i = 0; i < limit; i++) {
    s32 ch_val;
    s32 dead_step;
    ch_val = (s32)codes[i];
    dead_step = (ch_val * 11) ^ scratch[2];
    box.px += ch_val;
    box.weight += (f32)ch_val * 0.125f;
    scratch[2] = dead_step + box.py;
  }

  scratch[2] = (box.px - box.py) + scratch[3];
  if ((box.tag & 4U) != 0U) {
    result = Bf3s40FoldTransform(box.px, box.py, box.pz, box.weight);
    result += scratch[2];
  } else {
    result = scratch[2] + (s32)box.weight + box.pz;
  }
  return result;
}
)",
  });
}

void AppendBlindFlowF3Part2(std::vector<RoundTripTestCase>* out) {
  out->push_back(RoundTripTestCase{
      .test_name = "BlindFlowF3StoreElimBasicGuards",
      .function_name = "BlindFlowF3StoreElimBasicGuards",
      .original_c = R"(
extern u32 Bf3s40SyncBus(u32 token);

u32 BlindFlowF3StoreElimBasicGuards(u32* dst,
                                    u32* alias_p,
                                    volatile u32* mmio,
                                    u32* walk,
                                    u32 a,
                                    u32 b,
                                    u32 idx) {
  u32 local_buf[4];
  u32 mix;
  u32 snap;
  u32 snap2;
  u32 bus_res;

  dst[0] = a + 3U;
  dst[0] = b ^ 0x55AAU;

  dst[1] = a * 5U;
  mix = ((a ^ b) + 17U) ^ (a >> 3);
  dst[1] = mix;

  local_buf[0] = a ^ 0x1010U;
  local_buf[0] = b + 9U;
  local_buf[1] = mix + 1U;
  local_buf[1] = mix ^ 0xF0F0U;
  local_buf[2] = a + b;
  local_buf[3] = b ^ 0x7777U;

  *mmio = a;
  *mmio = b;

  dst[2] = a ^ 0x1111U;
  snap = *alias_p;
  dst[2] = b ^ 0x2222U;

  dst[3] = snap + 1U;
  bus_res = Bf3s40SyncBus(snap ^ mix);
  dst[3] = bus_res ^ a;

  *walk = a ^ 0x3333U;
  walk++;
  *walk = b ^ 0x4444U;

  local_buf[2] = a + 21U;
  snap2 = local_buf[idx & 3U];
  local_buf[2] = b + 29U;

  return snap + bus_res + snap2 + local_buf[0] + local_buf[1] + local_buf[2] +
         local_buf[3] + dst[0];
}
)",
  });
  out->push_back(RoundTripTestCase{
      .test_name = "BlindFlowF3StoreElimLoopAliasing",
      .function_name = "BlindFlowF3StoreElimLoopAliasing",
      .original_c = R"(
enum Bf3s40SlotFlag {
  kBf3s40FlagIdle = 0,
  kBf3s40FlagPending = 1,
  kBf3s40FlagReady = 2,
  kBf3s40FlagError = 4
};

struct Bf3s40RingSlot {
  u32 tag;
  u32 flags;
  u32 payload;
  s32 seq;
};

extern u32 Bf3s40FlushSlot(u32 tag, u32 payload);

u32 BlindFlowF3StoreElimLoopAliasing(struct Bf3s40RingSlot* slots,
                                     u32* probe,
                                     volatile u32* hw_doorbell,
                                     u32* cursor,
                                     s32 count,
                                     u32 mode) {
  u32 staging[16];
  s32 i;
  s32 limit;
  u32 checksum;

  limit = count;
  if (limit < 0) {
    limit = 0;
  }
  if (limit > 16) {
    limit = 16;
  }

  for (i = 0; i < 16; i++) {
    staging[i] = (u32)i * 3U + mode;
  }

  checksum = mode ^ 0x9A5CU;

  for (i = 0; i < limit; i++) {
    u32 idx;
    u32 alt_idx;
    u32 v0;
    u32 v1;
    u32 obs;
    u32 prev;

    idx = (u32)i & 15U;
    alt_idx = ((u32)i + (mode & 7U)) & 15U;
    v0 = ((u32)i << 4) ^ checksum;
    v1 = (v0 + 0x135U) ^ mode;

    slots[i].flags = (u32)kBf3s40FlagPending;
    v0 += (mode & 0x1FU);
    slots[i].flags = (u32)kBf3s40FlagReady | (mode & 0xF0U);

    slots[i].seq = i;
    slots[i].tag = v0;
    slots[i].seq = (i << 1) + 1;

    slots[i].payload = v0 ^ 0xAAAAU;
    obs = *probe;
    slots[i].payload = v1 ^ obs;

    staging[idx] = v0;
    staging[idx] = v1 ^ 0x55U;

    staging[idx] = v1 + obs;
    prev = staging[alt_idx];
    staging[idx] = (v1 ^ prev) + 7U;

    *hw_doorbell = 1U;
    *hw_doorbell = ((u32)i << 8) | (mode & 0xFFU);

    *cursor = prev;
    cursor += 2;
    *cursor = obs ^ prev;

    if ((obs & 1U) != 0U) {
      u32 fl_res;
      slots[i].tag = v0 | 0x8000U;
      fl_res = Bf3s40FlushSlot(v0, v1);
      slots[i].tag = fl_res ^ (u32)kBf3s40FlagError;
      checksum ^= fl_res;
    } else {
      slots[i].tag = v1;
      slots[i].tag = v1 ^ checksum;
      checksum += (prev + obs);
    }
  }

  return checksum + staging[(mode + 3U) & 15U];
}
)",
  });
  out->push_back(RoundTripTestCase{
      .test_name = "BlindFlowF3StoreElimMixedWidths",
      .function_name = "BlindFlowF3StoreElimMixedWidths",
      .original_c = R"(
struct Bf3s40DmaDesc {
  u32 addr;
  u32 len;
  u16 ctrl;
  s16 stride;
  u8 fmt;
  char tag;
};

extern s32 Bf3s40CheckDma(u32 addr, u32 len);

s32 BlindFlowF3StoreElimMixedWidths(struct Bf3s40DmaDesc* desc,
                                    u8* byte_out,
                                    u16* half_out,
                                    char* alias_ch,
                                    volatile u16* status_reg,
                                    s32 n) {
  s32 i;
  s32 limit;
  s32 total;
  u16 st;
  s32 ch_snap;
  s32 chk;

  limit = n;
  if (limit < 0) {
    limit = 0;
  }
  if (limit > 24) {
    limit = 24;
  }

  total = 0;

  byte_out[0] = (u8)0x12U;
  byte_out[0] = (u8)((n + 7) & 0xFF);
  half_out[0] = (u16)0x3456U;
  half_out[0] = (u16)((n * 13) & 0xFFFF);

  desc->addr = 0x80100000U;
  desc->ctrl = (u16)0x0102U;
  desc->addr = 0x80100000U + ((u32)limit << 4);

  byte_out[1] = (u8)0xA5U;
  ch_snap = (s32)(*alias_ch);
  byte_out[1] = (u8)((ch_snap + 3) & 0xFF);

  desc->len = (u32)limit * 8U;
  chk = Bf3s40CheckDma(desc->addr, desc->len);
  desc->len = (u32)(chk & 0x3FFF) + 16U;

  *status_reg = (u16)0x8001U;
  *status_reg = (u16)(chk & 0x7FFF);

  half_out[1] = (u16)0x0F0FU;
  st = *status_reg;
  half_out[1] = (u16)(st ^ (u16)chk);

  total = ch_snap + chk + (s32)st;

  for (i = 0; i < limit; i++) {
    u8 b_val;
    u16 h_val;
    b_val = (u8)((total + i * 5) & 0xFF);
    h_val = (u16)((total ^ (i << 3)) & 0xFFFF);

    *byte_out = b_val;
    byte_out++;
    *byte_out = (u8)(b_val ^ 0x3CU);

    *half_out = h_val;
    half_out++;
    *half_out = (u16)(h_val + 1U);

    desc->fmt = b_val;
    desc->tag = (char)(b_val ^ 0x5AU);
    desc->fmt = (u8)((b_val + 1U) & 0x7FU);
    desc->stride = (s16)((i * 4) - 8);

    total += (s32)desc->tag + (s32)desc->stride;
  }

  return total + (s32)desc->ctrl;
}
)",
  });
}

void AppendBlindFlowF3Part3(std::vector<RoundTripTestCase>* out) {
  out->push_back(RoundTripTestCase{
      .test_name = "BlindFlowF3LibcallDeadAndLiveDiv",
      .function_name = "BlindFlowF3LibcallDeadAndLiveDiv",
      .original_c = R"(
s64 BlindFlowF3LibcallDeadAndLiveDiv(s64 sa,
                                    s64 sb,
                                    u64 ua,
                                    u64 ub,
                                    s32 mode,
                                    u32 shift_amt) {
  s64 dead_sq;
  s64 dead_sr;
  s64 dead_s_chain;
  u64 dead_uq;
  u64 dead_ur;
  s64 live_s;
  u64 live_u;
  u64 ext_u;
  s64 ext_s;
  u32 sh;

  if (sb == (s64)0) {
    sb = (s64)1;
  }
  if (ub == (u64)0) {
    ub = (u64)1;
  }

  dead_sq = (sa ^ (s64)0x3333) / (sb | (s64)1);
  dead_sr = (sa + (s64)9) % (sb | (s64)1);
  dead_s_chain = (dead_sq ^ dead_sr) + (s64)mode;

  dead_uq = (ua ^ (u64)0x55AAU) / (ub | (u64)1U);
  dead_ur = (ua + (u64)17U) % (ub | (u64)1U);

  sh = shift_amt & 31U;
  ext_u = (u64)shift_amt;
  ext_s = (s64)mode;
  ext_u = (ext_u << sh) ^ (ua >> 17);
  ext_s = (ext_s + (sa >> ((sh + 3U) & 31U))) - (s64)dead_s_chain;

  ext_s = ((s64)mode << 12) + (sa >> ((sh + 1U) & 31U));

  if ((mode & 1) != 0) {
    live_s = (sa / sb) + (sa % sb);
    live_u = (ua / ub) ^ ext_u;
    dead_uq = live_u + (u64)3U;
    dead_ur = live_u ^ (u64)9U;
  } else {
    live_s = (sa % sb) - ext_s;
    live_u = (ua % ub) + (ua << (sh & 15U));
    dead_uq = live_u - (u64)5U;
    dead_ur = live_u + (u64)11U;
  }

  if ((mode & 2) != 0) {
    s64 extra_dead;
    extra_dead = (sa + (s64)17) / (sb | (s64)1);
    live_s += (s64)(dead_uq ^ dead_ur);
    dead_s_chain = extra_dead ^ live_s;
  } else {
    live_s ^= (s64)(live_u + ext_u);
  }

  return live_s + ext_s + (s64)live_u;
}
)",
  });
  out->push_back(RoundTripTestCase{
      .test_name = "BlindFlowF3LibcallFloat64Conv",
      .function_name = "BlindFlowF3LibcallFloat64Conv",
      .original_c = R"(
f64 BlindFlowF3LibcallFloat64Conv(const f64* samples,
                                  s64* out_s,
                                  u64* out_u,
                                  s32 count,
                                  s32 mode) {
  s32 i;
  s32 limit;
  s64 acc_s;
  u64 acc_u;
  f64 acc_d;
  u32 live_mask;

  limit = count;
  if (limit < 0) {
    limit = 0;
  }
  if (limit > 64) {
    limit = 64;
  }

  acc_s = (s64)mode * (s64)17;
  acc_u = (((u64)0x00001234U) << 32) | (u64)0x56789ABCU;
  acc_d = 1.25;
  live_mask = (u32)mode ^ 0xA5A5U;

  for (i = 0; i < limit; i++) {
    f64 val;
    f64 pos_val;
    s64 s_conv;
    u64 u_conv;
    s64 dead_sconv;
    f64 dead_fconv;
    s64 ext_from_s16;
    u64 ext_from_u8;

    val = samples[i];
    if (val < 0.0) {
      pos_val = -val;
    } else {
      pos_val = val;
    }

    dead_sconv = (s64)(val * 3.5 + 1.0);
    dead_fconv = (f64)(acc_u + (u64)7U);

    s_conv = (s64)val;
    u_conv = (u64)pos_val;

    ext_from_s16 = (s64)((s16)(i * 11 - 30));
    ext_from_u8 = (u64)((u8)((live_mask + (u32)i) & 0xFFU));

    acc_s += (s_conv << 2) + (ext_from_s16 >> 1);
    acc_u ^= (u_conv >> 3) + (ext_from_u8 << (mode & 15));

    if ((mode & 1) != 0) {
      f64 from_s;
      from_s = (f64)acc_s;
      acc_d += from_s * 0.0625;
      dead_sconv = acc_s ^ (s64)i;
    } else {
      f64 from_u;
      from_u = (f64)acc_u;
      acc_d += from_u * 0.03125;
      dead_fconv = acc_d + 2.0;
    }

    live_mask = (live_mask * 3U) ^ (u32)(acc_u & (u64)0xFFFFU);
    out_s[i] = acc_s;
    out_u[i] = acc_u;
  }

  return acc_d + (f64)(acc_s >> 4) + (f64)(live_mask & 0xFFFU);
}
)",
  });
  out->push_back(RoundTripTestCase{
      .test_name = "BlindFlowF3LibcallMixed64Kernel",
      .function_name = "BlindFlowF3LibcallMixed64Kernel",
      .original_c = R"(
struct Bf3s40ClockEntry {
  u64 ticks;
  s64 drift;
  f64 rate;
  u32 flags;
  s16 prio;
  s8 zone;
  u8 pad;
};

extern s64 Bf3s40AdjustEpoch(s64 base, u64 span, f64 scale);

s64 BlindFlowF3LibcallMixed64Kernel(const struct Bf3s40ClockEntry* entries,
                                    s32 count,
                                    u64 divisor,
                                    s64 epoch_bias) {
  s32 i;
  s32 limit;
  s64 total_drift;
  u64 span_acc;
  f64 rate_acc;
  u64 safe_div;

  limit = count;
  if (limit < 0) {
    limit = 0;
  }
  if (limit > 48) {
    limit = 48;
  }

  safe_div = divisor;
  if (safe_div == (u64)0) {
    safe_div = (u64)1;
  }

  total_drift = epoch_bias;
  span_acc = (((u64)0x01020304U) << 32) | (u64)0x05060708U;
  rate_acc = 1.0;

  for (i = 0; i < limit; i++) {
    u64 t;
    s64 dr;
    f64 r;
    u32 fl;
    u32 rot;
    u64 rotated;
    s64 prio64;
    s64 zone64;
    u64 flags64;
    u64 spec_div;
    s64 spec_fix;
    s64 d_safe;

    t = entries[i].ticks;
    dr = entries[i].drift;
    r = entries[i].rate;
    fl = entries[i].flags;

    rot = (fl & 31U) + 1U;
    rotated = (t << rot) | (t >> (64U - rot));
    prio64 = (s64)entries[i].prio;
    zone64 = (s64)entries[i].zone;
    flags64 = (u64)fl;

    spec_div = rotated / safe_div;
    spec_fix = (s64)(r * 4096.0);

    d_safe = prio64 + zone64;
    if (d_safe == (s64)0) {
      d_safe = (s64)3;
    }

    if ((fl & 1U) != 0U) {
      u64 q;
      u64 rem;
      q = t / safe_div;
      rem = t % safe_div;
      span_acc ^= (q + rem + flags64);
      total_drift += (dr / d_safe) + prio64;
      spec_div = span_acc;
      spec_fix = total_drift;
    } else {
      f64 scaled_r;
      u64 u_r;
      scaled_r = (r < 0.0) ? (-r) : r;
      u_r = (u64)(scaled_r * 256.0);
      span_acc += (rotated ^ u_r);
      total_drift -= (dr % d_safe) - zone64;
      spec_div = rotated;
      spec_fix = dr;
    }

    rate_acc += ((f64)total_drift * 0.000244140625) + r;

    if ((fl & 4U) != 0U) {
      s64 adj;
      adj = Bf3s40AdjustEpoch(total_drift, span_acc, rate_acc);
      total_drift = (total_drift >> 1) + adj;
      span_acc ^= (u64)adj;
    }

    total_drift += (s64)(spec_div & (u64)0xFFU) + (spec_fix >> 6);
  }

  return total_drift + (s64)rate_acc + (s64)(span_acc >> 5);
}
)",
  });
}

void AppendBlindFlowF3Part4(std::vector<RoundTripTestCase>* out) {
  out->push_back(RoundTripTestCase{
      .test_name = "BlindFlowF3RegEqualLargeConsts",
      .function_name = "BlindFlowF3RegEqualLargeConsts",
      .original_c = R"(
extern u32 Bf3s40MixConst(u32 a, u32 b);

u32 BlindFlowF3RegEqualLargeConsts(u32* buf, s32 count, u32 seed, s32 mode) {
  u32 acc;
  s32 bias;
  u32 salt;
  s32 flag;
  u32 cond_zero;
  s32 i;
  s32 limit;
  u32 c_gold;
  u32 c_mix1;
  u32 c_mix2;

  acc = 0U;
  bias = 0;
  salt = 0U;
  flag = 0;
  cond_zero = 0U;

  c_gold = 0x9E3779B9U;
  c_mix1 = 0x85EBCA6BU;
  c_mix2 = 0xC2B2AE35U;

  acc = 0x12345678U ^ seed;
  if ((mode & 2) != 0) {
    bias = 0x00123400;
    cond_zero = 0x7F4A7C15U;
  }

  if ((mode & 1) != 0) {
    salt = c_gold;
    flag = 7;
  } else {
    salt = c_mix1;
  }

  limit = count;
  if (limit < 0) {
    limit = 0;
  }
  if (limit > 32) {
    limit = 32;
  }

  for (i = 0; i < limit; i++) {
    u32 v;
    v = buf[i] ^ c_gold;
    if ((v & 1U) != 0U) {
      acc = ((acc + c_mix1) ^ v) + (u32)bias;
    } else {
      acc = ((acc ^ c_mix2) + v) - (u32)flag;
    }

    if ((i & 3) == 2) {
      u32 m;
      m = Bf3s40MixConst(acc ^ 0x7F4A7C15U, salt ^ c_mix2);
      acc = (acc + m) ^ 0xDEADBEEFU;
    }

    buf[i] = acc ^ c_mix1;
  }

  return (acc ^ c_gold) + (salt ^ 0x12345678U) + cond_zero + (u32)flag;
}
)",
  });
  out->push_back(RoundTripTestCase{
      .test_name = "BlindFlowF3RegEquivStackParams",
      .function_name = "BlindFlowF3RegEquivStackParams",
      .original_c = R"(
struct Bf3s40Calib {
  s32 offset;
  s32 scale;
  u32 mask;
  f32 gain;
  f32 bias;
};

extern s32 Bf3s40ProbeA(s32 x, s32 y, u32 m);
extern f32 Bf3s40ProbeB(f32 v, s32 k);

s32 BlindFlowF3RegEquivStackParams(const struct Bf3s40Calib* calib,
                                   const s32* inputs,
                                   s32 count,
                                   s32 p3,
                                   s32 p4_stack,
                                   u32 p5_stack,
                                   s32 p6_stack,
                                   f32 p7_stack) {
  s32 err;
  s32 bonus;
  u32 state;
  f32 accum_f;
  s32 i;
  s32 j;
  s32 limit;
  s32 total;

  err = 0;
  bonus = 0;
  state = 0U;
  accum_f = 0.0f;

  err = p4_stack + 0x00027D4E;
  state = p5_stack ^ 0x27D4EB2DU;
  if ((p3 & 1) != 0) {
    bonus = p6_stack + calib->offset;
    accum_f = p7_stack + calib->bias;
  } else {
    bonus = p6_stack - calib->offset;
    accum_f = p7_stack * calib->gain;
  }

  limit = count;
  if (limit < 0) {
    limit = 0;
  }
  if (limit > 24) {
    limit = 24;
  }

  total = err + bonus;

  for (i = 0; i < limit; i++) {
    s32 base_val;
    base_val = inputs[i] + p4_stack;

    for (j = 0; j < 2; j++) {
      s32 pa;
      f32 pb;
      u32 m_val;

      m_val = (calib->mask ^ p5_stack) + (u32)(j * 17);
      pa = Bf3s40ProbeA(base_val + calib->offset, p6_stack + j, m_val);
      pb = Bf3s40ProbeB(accum_f * calib->gain + p7_stack, pa & 15);

      state = ((state ^ 0x165667B1U) + (u32)pa) ^ p5_stack;
      total += (pa * calib->scale) + p4_stack + p6_stack;
      accum_f = pb + calib->bias + p7_stack;
    }

    if ((state & 4U) != 0U) {
      total ^= (s32)(0x27D4EB2DU ^ p5_stack);
    } else {
      total += (p3 + p4_stack - p6_stack);
    }
  }

  return total + (s32)accum_f + (s32)(state & 0x7FFFU);
}
)",
  });
  out->push_back(RoundTripTestCase{
      .test_name = "BlindFlowF3ZeroInitBranchMatrix",
      .function_name = "BlindFlowF3ZeroInitBranchMatrix",
      .original_c = R"(
struct Bf3s40Rule {
  u32 key_a;
  u32 key_b;
  s32 limit;
  s32 stride;
  f64 decay;
};

extern u32 Bf3s40CommitHash(u32 h0, u32 h1, s32 tag);

u32 BlindFlowF3ZeroInitBranchMatrix(const struct Bf3s40Rule* rule,
                                    const u32* data,
                                    s32 n,
                                    u32 mode,
                                    u32 p4_inv,
                                    s32 p5_inv,
                                    u32 p6_inv) {
  u32 h0;
  u32 h1;
  s32 delta;
  s32 phase;
  u32 mask;
  f64 energy;
  s32 i;
  s32 count;

  h0 = 0U;
  h1 = 0U;
  delta = 0;
  phase = 0;
  mask = 0U;

  if ((mode & 3U) == 0U) {
    h0 = 0x3C6EF372U;
    h1 = 0xA5A5F00DU;
    delta = p5_inv + 13;
    phase = 1;
    mask = p4_inv ^ 0x5BD1E995U;
  } else if ((mode & 3U) == 1U) {
    h0 = 0x5BD1E995U ^ p4_inv;
    h1 = 0x1B873593U ^ p6_inv;
    delta = p5_inv - 19;
    phase = 2;
    mask = rule->key_a;
  } else if ((mode & 3U) == 2U) {
    h0 = rule->key_a ^ 0x3C6EF372U;
    h1 = rule->key_b ^ 0xA5A5F00DU;
    delta = rule->stride + p5_inv;
    phase = 3;
    mask = p6_inv | 0x00010001U;
  } else {
    h0 = 0x1B873593U;
    h1 = 0x3C6EF372U;
    delta = rule->limit ^ p5_inv;
    phase = 4;
    mask = p4_inv ^ p6_inv;
  }

  energy = 3.14159265;
  count = n;
  if (count < 0) {
    count = 0;
  }
  if (count > 32) {
    count = 32;
  }

  for (i = 0; i < count; i++) {
    u32 w;
    u32 c_res;
    w = data[i] ^ mask;
    h0 = ((h0 + w) ^ 0x3C6EF372U) + rule->key_a;
    h1 = ((h1 ^ (w >> 3)) + 0x5BD1E995U) ^ rule->key_b;
    energy = (energy * rule->decay) + (f64)(delta + phase) * 0.0009765625;

    if (((u32)i & 3U) == 1U) {
      c_res = Bf3s40CommitHash(h0 ^ p4_inv, h1 ^ p6_inv, p5_inv + i);
      h0 ^= (c_res + rule->key_a + p4_inv);
      h1 += (c_res ^ rule->key_b ^ p6_inv) + 0xA5A5F00DU;
      delta += (rule->stride + p5_inv);
    } else {
      h0 += (u32)(delta ^ p5_inv);
      h1 ^= (0x1B873593U + p4_inv);
    }
  }

  return (h0 ^ h1) + (u32)((s32)energy) + p6_inv;
}
)",
  });
}

void AppendBlindFlowF3Part5(std::vector<RoundTripTestCase>* out) {
  out->push_back(RoundTripTestCase{
      .test_name = "BlindFlowF3VolatileDiscardAndBarrier",
      .function_name = "BlindFlowF3VolatileDiscardAndBarrier",
      .original_c = R"(
u32 BlindFlowF3VolatileDiscardAndBarrier(volatile u32* mmio_ctrl,
                                         volatile u32* mmio_status,
                                         volatile s16* mmio_aux,
                                         u32* shadow,
                                         u32 a,
                                         u32 b) {
  u32 unused_ctrl;
  s16 unused_aux;
  u32 pin_val;
  u32 live_st;

  (void)(*mmio_status);
  (void)(mmio_status[1]);

  unused_ctrl = *mmio_ctrl;
  unused_aux = *mmio_aux;

  shadow[0] = a + 1U;
  shadow[0] = b + 2U;

  *mmio_ctrl = a ^ 0x1001U;
  *mmio_ctrl = b ^ 0x2002U;

  pin_val = ((a * 3U) ^ b) + 19U;
  shadow[1] = pin_val;
  asm volatile ("" : : "r"(pin_val) : "memory");
  shadow[1] = pin_val ^ 0x00FF00FFU;

  shadow[2] = a ^ b;
  (void)(*mmio_status);
  shadow[2] = (a ^ b) + 9U;

  live_st = *mmio_status;
  asm volatile ("" : : "r"(live_st) : "memory");

  return live_st + shadow[0] + shadow[1] + shadow[2];
}
)",
  });
  out->push_back(RoundTripTestCase{
      .test_name = "BlindFlowF3VolatileMmioPollLoop",
      .function_name = "BlindFlowF3VolatileMmioPollLoop",
      .original_c = R"(
struct Bf3s40HwRegs {
  volatile u32 ctrl;
  volatile u32 status;
  volatile u32 addr;
  volatile u32 len;
  volatile u32 irq;
};

struct Bf3s40SwMirror {
  u32 last_addr;
  u32 last_len;
  u32 retry_count;
  u32 err_flags;
};

extern volatile u32 bf3s40_hw_latch;
extern s32 Bf3s40RecoverHw(u32 err_code, u32 retries);

s32 BlindFlowF3VolatileMmioPollLoop(struct Bf3s40HwRegs* hw,
                                    struct Bf3s40SwMirror* sw,
                                    u32 base_addr,
                                    u32 xfer_len,
                                    s32 max_iters) {
  s32 i;
  s32 limit;
  s32 acc;
  u32 st;
  u32 retries;

  limit = max_iters;
  if (limit < 0) {
    limit = 0;
  }
  if (limit > 64) {
    limit = 64;
  }

  acc = 0;
  st = 0U;
  retries = 0U;

  sw->last_addr = 0U;
  sw->last_addr = base_addr;
  sw->last_len = xfer_len;
  sw->retry_count = 0U;

  hw->addr = base_addr;
  hw->len = xfer_len;
  hw->ctrl = 0x0001U;
  hw->ctrl = 0x0003U;

  for (i = 0; i < limit; i++) {
    u32 dummy_latch;
    u32 token;

    st = hw->status;
    (void)(hw->irq);
    dummy_latch = bf3s40_hw_latch;

    token = (st ^ (u32)i) + base_addr;
    sw->err_flags = st & 0xFFU;
    asm volatile ("" : : "r"(token) : "memory");
    sw->err_flags = (st >> 8) & 0xFFU;

    if ((st & 0x8000U) != 0U) {
      s32 rec;
      retries++;
      sw->retry_count = retries - 1U;
      sw->retry_count = retries;
      rec = Bf3s40RecoverHw(st, retries);
      acc += rec;
      hw->ctrl = 0x0010U;
      hw->ctrl = 0x0003U;
    } else if ((st & 0x0001U) != 0U) {
      acc += (s32)(st & 0x0FFFU) + i;
      break;
    } else {
      base_addr += 16U;
      sw->last_addr = base_addr;
      hw->addr = base_addr;
      acc ^= (s32)token;
    }
  }

  asm volatile ("" : : "r"(acc), "r"(st) : "memory");
  return acc + (s32)retries + (s32)sw->err_flags;
}
)",
  });
  out->push_back(RoundTripTestCase{
      .test_name = "BlindFlowF3AsmVolatilePipeline",
      .function_name = "BlindFlowF3AsmVolatilePipeline",
      .original_c = R"(
s32 BlindFlowF3AsmVolatilePipeline(volatile u32* fifo,
                                   volatile char* tag_reg,
                                   u32* work_buf,
                                   s32 count,
                                   f32 scale) {
  s32 i;
  s32 j;
  s32 limit;
  u64 sum64;
  f32 f_acc;
  u32 final_mix;

  limit = count;
  if (limit < 0) {
    limit = 0;
  }
  if (limit > 16) {
    limit = 16;
  }

  sum64 = (u64)0x1234U;
  f_acc = scale;
  final_mix = 0U;

  for (i = 0; i < limit; i++) {
    s32 ch_tag;
    u32 raw_w;
    u32 pinned;
    u32 dead1;
    u32 dead2;
    u32 dead3;

    raw_w = fifo[0];
    (void)(fifo[1]);
    ch_tag = (s32)(*tag_reg);

    pinned = ((raw_w ^ 0x5A3CU) + (u32)(ch_tag * 3)) ^ ((u32)i << 5);
    asm volatile ("" : : "r"(pinned) : "memory");

    dead1 = (raw_w * 7U) + (u32)ch_tag;
    dead2 = (dead1 ^ 0xF00DU) >> 2;
    dead3 = dead2 + (dead1 * 3U);

    for (j = 0; j < 2; j++) {
      u32 idx;
      u32 wv;
      idx = ((u32)i * 2U + (u32)j) & 31U;
      wv = raw_w ^ ((u32)j * 0x111U) ^ (u32)ch_tag;

      work_buf[idx] = wv;
      asm volatile ("" : : : "memory");
      work_buf[idx] = wv + 13U;

      work_buf[idx ^ 1U] = wv ^ 0x55U;
      work_buf[idx ^ 1U] = (wv ^ 0xAAU) + (u32)i;

      sum64 += (u64)wv + ((u64)raw_w << 3);
      f_acc += (f32)(ch_tag + j) * scale;
    }

    fifo[0] = (u32)(sum64 & (u64)0xFFFFFFFFU);
    fifo[0] = (u32)(sum64 >> 32) ^ (u32)i;
    final_mix ^= (work_buf[(u32)i & 31U] + (u32)ch_tag);
  }

  {
    u32 hi_word;
    u32 lo_word;
    hi_word = (u32)(sum64 >> 32);
    lo_word = (u32)(sum64 & (u64)0xFFFFFFFFU);
    asm volatile ("" : : "r"(hi_word), "r"(lo_word) : "memory");
    final_mix += (hi_word ^ lo_word);
  }

  return (s32)final_mix + (s32)f_acc;
}
)",
  });
}

void AppendBlindFlowF3Part6(std::vector<RoundTripTestCase>* out) {
  out->push_back(RoundTripTestCase{
      .test_name = "BlindFlowF3UnionPunMultiWord",
      .function_name = "BlindFlowF3UnionPunMultiWord",
      .original_c = R"(
union Bf3s40Pun64 {
  f64 d;
  u64 u;
  s64 s;
  u32 w[2];
  s32 sw[2];
};

union Bf3s40Pun32 {
  f32 f;
  u32 u;
  s32 s;
  u16 h[2];
  u8 b[4];
};

f64 BlindFlowF3UnionPunMultiWord(f64 in_d,
                                 u64 in_u,
                                 f32 in_f,
                                 s32 mode,
                                 u32* out_words) {
  union Bf3s40Pun64 p64;
  union Bf3s40Pun64 q64;
  union Bf3s40Pun32 p32;
  u32 w0;
  u32 w1;
  u32 byte_sum;
  f64 result;

  p64.d = in_d;
  w0 = p64.w[0];
  w1 = p64.w[1];
  p64.w[0] = (w0 & 0x000FFFFFU) | 0x3FF00000U;
  result = p64.d + 0.5;

  q64.u = in_u ^ p64.u;
  if ((mode & 1) != 0) {
    q64.sw[0] = (q64.sw[0] & 0x000FFFFF) | 0x40000000;
  } else {
    q64.sw[1] = q64.sw[1] ^ 0x00FF00FF;
    q64.w[0] = (q64.w[0] & 0x000FFFFFU) | 0x3FE00000U;
  }
  result += q64.d;

  p32.f = in_f + (f32)result;
  byte_sum = (u32)p32.b[0] + (u32)p32.b[1] + (u32)p32.b[2] + (u32)p32.b[3];
  p32.h[1] = (u16)((p32.h[1] ^ (u16)(mode & 0xFF)) | 0x0001U);

  out_words[0] = w0 ^ w1;
  out_words[1] = p32.u;
  out_words[2] = (u32)(q64.u >> 32);
  out_words[3] = byte_sum + (u32)p32.h[0];

  return result + (f64)p32.f + (f64)(p32.s & 0xFF);
}
)",
  });
  out->push_back(RoundTripTestCase{
      .test_name = "BlindFlowF3BitfieldRmwPacked",
      .function_name = "BlindFlowF3BitfieldRmwPacked",
      .original_c = R"(
struct Bf3s40PackedHdr {
  unsigned int tag : 3;
  signed int delta : 5;
  unsigned int slot : 11;
  signed int bias : 7;
  unsigned int flags : 6;
  unsigned int seq : 13;
  signed int gain : 9;
  unsigned int mode : 4;
  unsigned int crc_hi : 6;
};

extern u32 Bf3s40VerifyBits(u32 a, u32 b, s32 delta);

u32 BlindFlowF3BitfieldRmwPacked(struct Bf3s40PackedHdr* hdrs,
                                 s32 count,
                                 s32 step,
                                 u32 mask) {
  s32 i;
  s32 limit;
  u32 acc;

  limit = count;
  if (limit < 0) {
    limit = 0;
  }
  if (limit > 32) {
    limit = 32;
  }

  acc = mask ^ 0x4242U;

  for (i = 0; i < limit; i++) {
    struct Bf3s40PackedHdr* h;
    s32 d_val;
    s32 b_val;
    s32 g_val;
    u32 s_val;
    u32 dead_bf;

    h = &hdrs[i];
    d_val = (s32)h->delta;
    b_val = (s32)h->bias;
    g_val = (s32)h->gain;
    s_val = (u32)h->slot;

    dead_bf = ((u32)h->tag * 9U) ^ ((u32)h->flags << 2);

    if (d_val < 0) {
      h->delta = (d_val + 3) & 15;
      h->slot = (s_val + (u32)step) & 0x7FFU;
      h->bias = (b_val - 2);
      h->flags = (h->flags ^ 0x15U) & 0x3FU;
    } else {
      h->delta = (d_val - 1);
      h->slot = (s_val ^ (mask & 0x7FFU)) & 0x7FFU;
      h->bias = (b_val + 5);
      h->flags = (h->flags | 0x0AU) & 0x3FU;
    }

    h->tag = (h->tag + 1U) & 7U;
    h->seq = (h->seq + (u32)(i * 3 + 1)) & 0x1FFFU;
    h->gain = g_val + (d_val >> 1);

    if (h->mode >= 8U) {
      u32 v_res;
      u32 lo_pack;
      u32 hi_pack;
      lo_pack = ((u32)h->slot << 3) | (u32)h->tag;
      hi_pack = ((u32)h->seq << 4) | (u32)h->mode;
      v_res = Bf3s40VerifyBits(lo_pack, hi_pack, (s32)h->delta + b_val);
      h->crc_hi = (v_res >> 2) & 0x3FU;
      acc ^= (v_res + (u32)g_val);
    } else {
      h->mode = (h->mode + 1U) & 0x0FU;
      h->crc_hi = ((u32)h->slot ^ (u32)h->seq) & 0x3FU;
      acc += ((u32)h->crc_hi << 5) ^ (u32)(h->bias + h->gain);
    }

    dead_bf ^= (u32)h->crc_hi;
  }

  return acc;
}
)",
  });
  out->push_back(RoundTripTestCase{
      .test_name = "BlindFlowF3MixedCastCharPressure",
      .function_name = "BlindFlowF3MixedCastCharPressure",
      .original_c = R"(
union Bf3s40QuantPun {
  f64 d;
  u64 u;
  u32 w[2];
};

struct Bf3s40QuantCfg {
  unsigned int shift : 3;
  signed int trim : 5;
  unsigned int cap : 11;
  unsigned int flags : 13;
};

s32 BlindFlowF3MixedCastCharPressure(const char* raw_chars,
                                     const s8* raw_s8,
                                     const u8* raw_u8,
                                     const s16* raw_s16,
                                     const u16* raw_u16,
                                     const struct Bf3s40QuantCfg* cfg,
                                     s32 count,
                                     f64 base_gain) {
  s32 i;
  s32 limit;
  s32 sum_s32;
  u32 sum_u32;
  s64 sum_s64;
  u64 sum_u64;
  f32 sum_f32;
  f64 sum_f64;
  s32 trim_v;
  u32 sh_v;
  u32 cap_v;

  limit = count;
  if (limit < 0) {
    limit = 0;
  }
  if (limit > 32) {
    limit = 32;
  }

  trim_v = (s32)cfg->trim;
  sh_v = (u32)cfg->shift;
  cap_v = (u32)cfg->cap;

  sum_s32 = trim_v;
  sum_u32 = cap_v ^ (u32)cfg->flags;
  sum_s64 = (s64)trim_v * (s64)9;
  sum_u64 = (u64)cap_v;
  sum_f32 = 0.5f;
  sum_f64 = base_gain;

  for (i = 0; i < limit; i++) {
    char c_raw;
    s8 s8_v;
    u8 u8_v;
    s16 s16_v;
    u16 u16_v;
    s32 c_to_s32;
    u32 c_to_u32;
    f32 f32_mix;
    f64 f64_mix;
    s64 s64_mix;
    u64 u64_mix;
    union Bf3s40QuantPun qp;

    c_raw = raw_chars[i];
    s8_v = raw_s8[i];
    u8_v = raw_u8[i];
    s16_v = raw_s16[i];
    u16_v = raw_u16[i];

    c_to_s32 = (s32)c_raw;
    c_to_u32 = (u32)c_raw;

    f32_mix = (f32)c_raw + (f32)s16_v * 0.25f + (f32)u8_v * 0.125f;
    f64_mix = (f64)u16_v * 0.0625 + (f64)f32_mix + (f64)s8_v;

    s64_mix = (s64)s8_v + ((s64)s16_v << sh_v) + (s64)c_to_s32;
    u64_mix = (u64)u8_v + ((u64)u16_v << (sh_v & 7U)) + (u64)c_to_u32;

    qp.d = f64_mix + sum_f64;
    qp.w[1] ^= (sum_u32 & 0x0000FFFFU);

    sum_s32 += c_to_s32 + (s32)s8_v + (s32)f32_mix + (s32)(s64_mix >> 2);
    sum_u32 ^= c_to_u32 + (u32)u8_v + (u32)(u64_mix & (u64)0xFFFFU) + qp.w[0];
    sum_s64 += s64_mix;
    sum_u64 ^= (u64_mix + (qp.u >> 8));
    sum_f32 += f32_mix + (f32)((u32)u16_v) * 0.03125f;
    sum_f64 += (f64)sum_f32 * 0.015625 + (f64)c_to_s32;
  }

  return sum_s32 + (s32)sum_u32 + (s32)(sum_s64 >> 3) +
         (s32)(sum_u64 & (u64)0x7FFFU) + (s32)sum_f32 + (s32)sum_f64;
}
)",
  });
}

void AppendBlindFlowF3Part7(std::vector<RoundTripTestCase>* out) {
  out->push_back(RoundTripTestCase{
      .test_name = "BlindFlowF3NestedLoopSwitchCalls",
      .function_name = "BlindFlowF3NestedLoopSwitchCalls",
      .original_c = R"(
struct Bf3s40GridCtx {
  s32 width;
  s32 height;
  s32 depth;
  f64 energy;
  s64 total_steps;
  volatile u32* hw_ctr;
};

extern s32 Bf3s40Dispatch7(s32 a0,
                           s32 a1,
                           s32 a2,
                           s32 a3,
                           s32 a4,
                           u32 a5,
                           f32 a6);

s32 BlindFlowF3NestedLoopSwitchCalls(
    struct Bf3s40GridCtx* ctx,
    const char* cells,
    s32 (*hook)(struct Bf3s40GridCtx*, s32, s32, s32, s32, s32),
    s32 limit) {
  s32 z;
  s32 y;
  s32 x;
  s32 max_z;
  s32 max_y;
  s32 max_x;
  s32 sum32;
  s64 steps64;
  f64 energy64;
  f32 bias_f;

  max_z = ctx->depth;
  max_y = ctx->height;
  max_x = ctx->width;
  if (max_z > 4) {
    max_z = 4;
  }
  if (max_y > 4) {
    max_y = 4;
  }
  if (max_x > 8) {
    max_x = 8;
  }

  sum32 = 0;
  steps64 = ctx->total_steps;
  energy64 = ctx->energy;
  bias_f = 1.25f;

  for (z = 0; z < max_z; z++) {
    for (y = 0; y < max_y; y++) {
      for (x = 0; x < max_x; x++) {
        s32 idx;
        s32 cell_val;
        s32 op;
        s32 dead_arm;

        idx = ((z * max_y + y) * max_x) + x;
        cell_val = (s32)cells[idx];

        if (cell_val == 0) {
          continue;
        }
        if (cell_val == 127) {
          break;
        }

        op = cell_val & 15;
        switch (op) {
          case 0:
            sum32 += (x + y + z);
            steps64 += (s64)1;
            break;
          case 1:
            sum32 -= (cell_val << 1);
            energy64 += 0.5;
            break;
          case 2:
            sum32 ^= (x * 13);
          case 3:
            steps64 += (s64)(cell_val + 2);
            bias_f += 0.25f;
            break;
          case 4:
            energy64 *= 1.0625;
            sum32 += (s32)energy64;
            break;
          case 5:
            *(ctx->hw_ctr) = (u32)(sum32 ^ idx);
            steps64 += (s64)5;
            break;
          case 6:
            sum32 = (sum32 + Bf3s40Dispatch7(z, y, x, cell_val, sum32,
                                             (u32)idx, bias_f));
            break;
          case 7:
            energy64 -= (f64)bias_f * 0.125;
            sum32 ^= (cell_val * 7);
            break;
          case 8:
            steps64 = (steps64 << 1) ^ (s64)cell_val;
            break;
          case 9:
            bias_f *= 0.75f;
          case 10:
            sum32 += (z << 4) | (y << 2) | x;
            break;
          case 11:
            dead_arm = (cell_val * 19) ^ (x + 31);
            sum32 -= (y + 3);
            energy64 += 0.125;
            break;
          case 12:
            *(ctx->hw_ctr) = (u32)steps64;
            sum32 += (s32)(steps64 & (s64)0xFF);
            break;
          case 13:
            bias_f += (f32)cell_val * 0.0625f;
            steps64 -= (s64)3;
            break;
          default:
            sum32 ^= (idx + cell_val);
            break;
        }

        if ((op == 6) || (op == 12)) {
          s32 h_res;
          h_res = hook(ctx, z, y, x, cell_val, sum32);
          if (h_res < 0) {
            ctx->energy = energy64;
            ctx->total_steps = steps64;
            return h_res;
          }
          sum32 += h_res;
        }

        if (sum32 > limit) {
          ctx->energy = energy64;
          ctx->total_steps = steps64;
          return sum32;
        }
      }

      if ((sum32 & 0x400) != 0) {
        break;
      }
    }
  }

  ctx->energy = energy64;
  ctx->total_steps = steps64;
  return sum32 + (s32)(steps64 & (s64)0xFFFF) + (s32)energy64;
}
)",
  });
  out->push_back(RoundTripTestCase{
      .test_name = "BlindFlowF3LargeFrameMultiFeature",
      .function_name = "BlindFlowF3LargeFrameMultiFeature",
      .original_c = R"(
struct Bf3s40LargeFrame {
  s32 head_tag;
  s32 grid[8200];
  u16 weights[256];
  f64 accum[8];
  s64 tally;
  u32 tail_crc;
};

extern s32 Bf3s40AuditSlice6(const s32* slice,
                             const u16* w,
                             f64* acc,
                             s32 len,
                             s32 mode,
                             u32 salt);

s32 BlindFlowF3LargeFrameMultiFeature(const s32* src,
                                      s32 count,
                                      s32 mode,
                                      volatile u32* status_io,
                                      s64 seed64) {
  struct Bf3s40LargeFrame frame;
  s32 i;
  s32 j;
  s32 limit;
  s64 live64;
  u64 dead_u64;
  f64 live_d;
  u32 crc;
  s32 audit_res;

  limit = count;
  if (limit < 0) {
    limit = 0;
  }
  if (limit > 32) {
    limit = 32;
  }

  frame.head_tag = mode ^ 0x5151;
  frame.tally = seed64;
  frame.tail_crc = (u32)mode ^ 0x9E3779B9U;

  for (i = 0; i < 8; i++) {
    frame.accum[i] = (f64)(i + 1) * 0.25;
  }
  for (i = 0; i < 32; i++) {
    frame.weights[i] = (u16)((i * 7 + mode) & 0xFFFF);
    frame.grid[i] = src[i] + frame.head_tag;
  }
  frame.grid[8191] = frame.head_tag + count;
  frame.grid[8199] = (s32)(seed64 & (s64)0xFFFF);

  live64 = seed64;
  live_d = 1.5;
  crc = frame.tail_crc;

  dead_u64 = ((u64)crc + (u64)0x10000U) / (u64)((mode & 7) + 1);

  for (i = 0; i < limit; i++) {
    s32 v;
    s32 op;
    s64 div_s;

    v = frame.grid[i];
    if (v == 0) {
      continue;
    }

    op = (v + i) & 15;
    switch (op) {
      case 0:
        frame.weights[i] = (u16)(frame.weights[i] + 3U);
        break;
      case 1:
        frame.accum[i & 7] += (f64)v * 0.125;
        break;
      case 2:
        live64 += (s64)v << 2;
        break;
      case 3:
        crc ^= ((u32)v * 0x45D9F3BU);
        break;
      case 4:
        frame.grid[8191] += v;
        break;
      case 5:
        frame.weights[i] ^= (u16)0x0F0FU;
        live_d += 0.5;
        break;
      case 6:
        div_s = (s64)((i & 7) + 2);
        live64 = (live64 / div_s) + (live64 % div_s);
        break;
      case 7:
        frame.accum[i & 7] -= 0.0625;
        crc += (u32)frame.weights[i];
        break;
      case 8:
        frame.grid[8199] ^= v;
        break;
      case 9:
        live64 = (live64 >> 1) ^ (s64)crc;
        break;
      case 10:
        live_d *= 1.03125;
        frame.weights[i] = (u16)(frame.weights[i] >> 1);
        break;
      case 11:
        (void)(*status_io);
        crc = (crc << 3) ^ (u32)v;
        break;
      default:
        live64 += (s64)frame.weights[i];
        break;
    }

    for (j = 0; j < 2; j++) {
      s32 tail_v;
      tail_v = frame.grid[8191 + (j * 8)];
      crc ^= (u32)(tail_v + j);
      if ((tail_v & 0x200) != 0) {
        break;
      }
    }
  }

  frame.tally = live64;
  frame.tail_crc = crc;
  *status_io = frame.tail_crc;

  audit_res = Bf3s40AuditSlice6(&frame.grid[0],
                                &frame.weights[0],
                                &frame.accum[0],
                                limit,
                                mode,
                                frame.tail_crc);

  return audit_res + frame.grid[8191] + frame.grid[8199] +
         (s32)(live64 & (s64)0xFFFF) + (s32)(live_d + frame.accum[0]);
}
)",
  });
}

void AppendBlindFlowF3Part8(std::vector<RoundTripTestCase>* out) {
  out->push_back(RoundTripTestCase{
      .test_name = "BlindFlowF3AllocaDynamicKernel",
      .function_name = "BlindFlowF3AllocaDynamicKernel",
      .original_c = R"(
union Bf3s40AllocaPun {
  f32 f;
  u32 u;
};

struct Bf3s40AllocaMeta {
  unsigned int kind : 4;
  signed int shift : 5;
  unsigned int mask : 11;
  unsigned int flags : 12;
};

extern s32 Bf3s40ReduceAlloca6(const s32* buf,
                               const u16* tags,
                               u32 n,
                               s32 bias,
                               u32 flags,
                               f32 scale);

s32 BlindFlowF3AllocaDynamicKernel(
    const s32* input,
    u32 count,
    s32 mode,
    struct Bf3s40AllocaMeta* meta,
    volatile u32* hw_out,
    f64 (*combine_fn)(const s32*, u32, f64, s32, s32, s32)) {
  u32 n;
  s32* dyn_buf;
  u16* dyn_tags;
  u32 i;
  s32 r;
  s32 c;
  s64 acc64;
  f64 acc_d;
  f32 scale_f;
  u32 hash;
  s32 red_res;
  f64 comb_res;

  n = (count & 31U) + 16U;
  dyn_buf = (s32*)__builtin_alloca((unsigned int)(n * (u32)sizeof(s32)));
  dyn_tags = (u16*)__builtin_alloca((unsigned int)(n * (u32)sizeof(u16)));

  for (i = 0U; i < n; i++) {
    dyn_buf[i] = input[i] ^ mode;
    dyn_tags[i] = (u16)((i * 5U + (u32)meta->kind) & 0xFFFFU);
  }

  acc64 = (s64)mode * (s64)11;
  acc_d = 2.0;
  scale_f = 0.75f;
  hash = (u32)meta->mask ^ 0x13579BDFU;

  for (r = 0; r < 3; r++) {
    for (c = 0; c < 4; c++) {
      for (i = 0U; i < n; i++) {
        s32 val;
        s32 key;
        union Bf3s40AllocaPun pun;

        val = dyn_buf[i];
        if (val == 0) {
          continue;
        }
        if (val == -9999) {
          return -1;
        }

        key = (val + r + c) & 15;
        switch (key) {
          case 0:
            dyn_buf[i] = val + (s32)meta->shift;
            break;
          case 1:
            dyn_tags[i] ^= (u16)0x00FFU;
            acc64 += (s64)val;
            break;
          case 2:
            pun.f = scale_f + (f32)val * 0.0625f;
            hash ^= pun.u;
            break;
          case 3:
            meta->kind = (meta->kind + 1U) & 0x0FU;
            acc_d += 0.25;
            break;
          case 4:
            dyn_buf[i] = (val >> 1) ^ (s32)meta->mask;
            break;
          case 5:
            scale_f += 0.125f;
            acc64 -= (s64)(r * 7 + c);
            break;
          case 6:
            pun.u = (hash & 0x007FFFFFU) | 0x3F800000U;
            scale_f = (scale_f + pun.f) * 0.5f;
            break;
          case 7:
            meta->flags = (meta->flags ^ (u32)i) & 0xFFFU;
            hash += (u32)dyn_tags[i];
            break;
          case 8:
            dyn_tags[i] = (u16)(dyn_tags[i] + (u16)c + 1U);
            acc_d *= 1.03125;
            break;
          case 9:
            acc64 = (acc64 << 1) ^ (s64)hash;
            break;
          case 10:
            dyn_buf[i] = (val ^ (s32)hash) + c;
            break;
          default:
            hash = (hash * 3U) ^ (u32)val;
            break;
        }

        if ((hash & 0x800U) != 0U) {
          break;
        }
      }
    }
  }

  red_res = Bf3s40ReduceAlloca6(dyn_buf,
                                dyn_tags,
                                n,
                                (s32)meta->shift,
                                (u32)meta->flags,
                                scale_f);
  comb_res = combine_fn(dyn_buf, n, acc_d, red_res, mode, (s32)meta->kind);

  hash ^= (u32)red_res + (u32)((s32)comb_res);
  *hw_out = hash;
  asm volatile ("" : : "r"(hash) : "memory");

  return red_res + (s32)comb_res + (s32)(acc64 & (s64)0xFFFF) + (s32)hash;
}
)",
  });
}

const std::vector<RoundTripTestCase>& GetBlindHeldOutFlowF3Cases() {
  static const auto* const k_expanded_cases = []() {
    std::vector<RoundTripTestCase> base_cases;
    base_cases.reserve(21);
    AppendBlindFlowF3Part1(&base_cases);
    AppendBlindFlowF3Part2(&base_cases);
    AppendBlindFlowF3Part3(&base_cases);
    AppendBlindFlowF3Part4(&base_cases);
    AppendBlindFlowF3Part5(&base_cases);
    AppendBlindFlowF3Part6(&base_cases);
    AppendBlindFlowF3Part7(&base_cases);
    AppendBlindFlowF3Part8(&base_cases);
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

class InvertPropagateBlockBlindHeldOutF3Test
    : public InvertPropagateBlockTest,
      public ::testing::WithParamInterface<RoundTripTestCase> {
 protected:
  // Traces live KMC GCC 2.7.2 compilation from C89 source through every RTL
  // subfunction boundary up to and including Stage 8 `SubfunctionId::kPropagateBlock`,
  // avoiding unrelated downstream Stage 6 (`sched1`)..Stage 0 (`gas`) passes.
  static SubfunctionBoundarySnapshot TraceUpToPropagateBlock(const RoundTripTestCase& tc) {
    static constexpr std::string_view kBaseTypesPreamble = R"(
typedef signed char s8;
typedef unsigned char u8;
typedef signed short s16;
typedef unsigned short u16;
typedef signed int s32;
typedef unsigned int u32;
typedef signed long long s64;
typedef unsigned long long u64;
typedef float f32;
typedef double f64;
typedef struct { u8 b[4]; } UnalignedWord;
typedef struct { u8 b[6]; } UnalignedBlock6;
typedef struct { u8 b[8]; } UnalignedBlock8;
typedef struct { u8 b[12]; } UnalignedBlock12;
typedef struct { u8 b[16]; } UnalignedBlock16;
)";
    std::string full_source = absl::StrCat(kBaseTypesPreamble, "\n");
    if (!tc.options.extra_types_header.empty()) {
      absl::StrAppend(&full_source, tc.options.extra_types_header, "\n");
    }
    absl::StrAppend(&full_source, tc.original_c);

    ctx->BeginFunction("harness_init");
    hooks->ApplyCompilationProfile({2, tc.options.c_flags, {}});
    GRegclassInit();

    RtlControlFlowGraph current_cfg =
        hooks->CompileCSourceToInitialRtlCfg(full_source, tc.function_name, tc.options.c_flags);
    SubfunctionBoundarySnapshot prop_snap;
    for (SubfunctionId sub_id : gcc_harness::AllSubfunctionIds()) {
      if (sub_id == SubfunctionId::kInstantiateVirtualRegs) {
        continue;
      }
      SubfunctionBoundarySnapshot snap =
          hooks->ExecuteSubfunctionBoundary(sub_id, current_cfg, {}, 2, tc.options.c_flags, {});
      current_cfg = snap.post_state;
      if (sub_id == SubfunctionId::kPropagateBlock) {
        prop_snap = std::move(snap);
        break;
      }
    }
    return prop_snap;
  }
};

TEST_P(InvertPropagateBlockBlindHeldOutF3Test, BlindHeldOutF3ForwardParityAndRightInverse) {
  const RoundTripTestCase& tc = GetParam();
  const SubfunctionBoundarySnapshot prop_snap_val = TraceUpToPropagateBlock(tc);
  const SubfunctionBoundarySnapshot* prop_snap = &prop_snap_val;
  const CompilationProfile profile{
      .optimize_level = prop_snap->optimize_level,
      .c_flags = prop_snap->c_flags,
      .gp_symbol_sizes = prop_snap->gp_symbol_sizes,
  };
  ASSERT_EQ(prop_snap->subfunction_id, SubfunctionId::kPropagateBlock)
      << tc.test_name << " missing kPropagateBlock snapshot";
  ASSERT_FALSE(prop_snap->pre_state.rpo_blocks.empty())
      << tc.test_name << " empty pre_state (cc1 compile failure?)";
  ASSERT_FALSE(prop_snap->post_state.rpo_blocks.empty()) << tc.test_name << " empty post_state";

  const RtlControlFlowGraph life_post =
      RunLiveGccForward(prop_snap->pre_state, profile, FlowDispatchMode::kGccLifeAnalysis);
  ASSERT_FALSE(life_post.rpo_blocks.empty()) << tc.test_name << " empty life_post";

  // (A) Forward parity via `flow_model::VerifyFlowReplay` (BOTH RTL and sideband)
  //     in BOTH `kGranularPropagateBlock` and `kGccLifeAnalysis`.
  const flow_model::FlowReplayResult gran_fwd =
      flow_model::VerifyFlowReplay(prop_snap->pre_state, prop_snap->post_state, profile,
                                   FlowDispatchMode::kGranularPropagateBlock);
  EXPECT_TRUE(gran_fwd.exact_rtl_match)
      << tc.test_name << " [fwd granular RTL]: " << gran_fwd.first_diff_detail;
  EXPECT_TRUE(gran_fwd.exact_sideband_match)
      << tc.test_name << " [fwd granular sideband]: " << gran_fwd.sideband_diff_detail;

  const flow_model::FlowReplayResult life_fwd = flow_model::VerifyFlowReplay(
      prop_snap->pre_state, life_post, profile, FlowDispatchMode::kGccLifeAnalysis);
  EXPECT_TRUE(life_fwd.exact_rtl_match)
      << tc.test_name << " [fwd life RTL]: " << life_fwd.first_diff_detail;
  EXPECT_TRUE(life_fwd.exact_sideband_match)
      << tc.test_name << " [fwd life sideband]: " << life_fwd.sideband_diff_detail;

  // (B) Right-inverse parity (`kPropagateBlock`) + full sideband parity (including `-O0`
  //     `reg_renumber`).
  {
    const RightInverseResult gran_res = verifier->VerifySubfunctionBoundaryRightInverse(*prop_snap);
    EXPECT_TRUE(gran_res.matches) << tc.test_name
                                  << " [ri kPropagateBlock]: " << gran_res.diff_detail;

    const RtlControlFlowGraph lifted_pre =
        lifter::InvertPropagateBlock(prop_snap->post_state, profile);
    ASSERT_FALSE(lifted_pre.rpo_blocks.empty()) << tc.test_name << " [gran lifted empty]";
    const RtlControlFlowGraph replayed =
        RunLiveGccForward(lifted_pre, profile, FlowDispatchMode::kGranularPropagateBlock);
    const absl::btree_set<size_t> deleted_heads = FindDeletedHeadOutputBlocks(
        prop_snap->pre_state, profile, FlowDispatchMode::kGranularPropagateBlock);
    auto model_rep =
        flow_model::RunFlowPass(lifted_pre, profile, FlowDispatchMode::kGranularPropagateBlock);
    ASSERT_TRUE(model_rep.ok()) << tc.test_name << ": " << model_rep.status();
    ExpectFullSidebandEqual(replayed.sideband, prop_snap->post_state.sideband,
                            tc.test_name + " [kPropagateBlock sideband]",
                            /*check_reg_renumber=*/profile.optimize_level <= 0, deleted_heads,
                            &model_rep->post_cfg.sideband);
  }

  // (C) Right-inverse parity (`VerifyPropagateBlockRightInverse`) + full sideband parity.
  {
    hooks->ApplyCompilationProfile(profile);
    const RightInverseResult life_res = verifier->VerifyPropagateBlockRightInverse(life_post);
    EXPECT_TRUE(life_res.matches) << tc.test_name << " [ri VerifyPropagateBlockRightInverse]: "
                                  << life_res.diff_detail;

    const RtlControlFlowGraph lifted_pre = lifter::InvertPropagateBlock(life_post, profile);
    ASSERT_FALSE(lifted_pre.rpo_blocks.empty()) << tc.test_name << " [life lifted empty]";
    const RtlControlFlowGraph replayed =
        RunLiveGccForward(lifted_pre, profile, FlowDispatchMode::kGccLifeAnalysis);
    const absl::btree_set<size_t> deleted_heads = FindDeletedHeadOutputBlocks(
        prop_snap->pre_state, profile, FlowDispatchMode::kGccLifeAnalysis);
    auto model_rep =
        flow_model::RunFlowPass(lifted_pre, profile, FlowDispatchMode::kGccLifeAnalysis);
    ASSERT_TRUE(model_rep.ok()) << tc.test_name << ": " << model_rep.status();
    ExpectFullSidebandEqual(replayed.sideband, life_post.sideband,
                            tc.test_name + " [life sideband]",
                            /*check_reg_renumber=*/profile.optimize_level <= 0, deleted_heads,
                            &model_rep->post_cfg.sideband);
  }

  // (D) `InvertPropagateBlockWithChoices` (`alt == 0` + every exposed `alt == 1` replayed
  //     bit-exact through live GCC) in BOTH dispatch modes.
  auto verify_choices = [&](const RtlControlFlowGraph& target_post, FlowDispatchMode mode,
                            std::string_view tag, int* out_total, int* out_was0,
                            int* out_noconflict) {
    const StageStepOutput step =
        InvertPropagateBlockWithChoices(target_post, profile, {}, {}, mode);
    EXPECT_TRUE(step.ok) << tc.test_name << " [choices " << tag
                         << " alt0]: " << step.conflict.reason;
    EXPECT_EQ(step.output_block_to_input_blocks.size(), target_post.rpo_blocks.size());
    *out_total = static_cast<int>(step.choice_points.size());
    *out_was0 = 0;
    *out_noconflict = 0;
    for (const ChoicePoint& cp : step.choice_points) {
      EXPECT_EQ(cp.stage, PipelineStage::kStage8Flow);
      EXPECT_EQ(cp.scope.block_indices.size(), 1U);
      EXPECT_EQ(cp.num_alternatives, 2U);
      const uint64_t kind_tag = cp.choice_id & 0xFFU;
      if (kind_tag == 1U) {
        ++(*out_was0);
      } else if (kind_tag == 2U) {
        ++(*out_noconflict);
      }
      StageAssignments assign;
      assign[cp.choice_id] = 1;
      const StageStepOutput alt1 =
          InvertPropagateBlockWithChoices(target_post, profile, assign, {}, mode);
      EXPECT_TRUE(alt1.ok) << tc.test_name << " [choice " << tag << " " << cp.debug_label
                           << "]: " << alt1.conflict.reason;
      if (alt1.ok) {
        const RtlControlFlowGraph rep1 = RunLiveGccForward(alt1.cfg, profile, mode);
        const RtlCfgPassComparison cmp = rep1.CompareAgainst(target_post);
        EXPECT_TRUE(cmp.MatchesExactly()) << tc.test_name << " [choice live replay " << tag << " "
                                          << cp.debug_label << "]: " << cmp.mismatch_detail;
      }
    }
  };

  int gran_cp_total = 0;
  int gran_cp_was0 = 0;
  int gran_cp_noconflict = 0;
  verify_choices(prop_snap->post_state, FlowDispatchMode::kGranularPropagateBlock, "granular",
                 &gran_cp_total, &gran_cp_was0, &gran_cp_noconflict);

  int life_cp_total = 0;
  int life_cp_was0 = 0;
  int life_cp_noconflict = 0;
  verify_choices(life_post, FlowDispatchMode::kGccLifeAnalysis, "life", &life_cp_total,
                 &life_cp_was0, &life_cp_noconflict);

  auto count_deletions = [](const std::vector<flow_model::DeletedInsnEvent>& events, int* noop,
                            int* dead_reg, int* red_mem, int* dead_lib) {
    *noop = 0;
    *dead_reg = 0;
    *red_mem = 0;
    *dead_lib = 0;
    for (const flow_model::DeletedInsnEvent& ev : events) {
      switch (ev.reason) {
        case flow_model::DeletedInsnReason::kNoopSelfMove:
          ++(*noop);
          break;
        case flow_model::DeletedInsnReason::kDeadRegStore:
          ++(*dead_reg);
          break;
        case flow_model::DeletedInsnReason::kRedundantMemStore:
          ++(*red_mem);
          break;
        case flow_model::DeletedInsnReason::kDeadLibcallSpan:
          ++(*dead_lib);
          break;
      }
    }
  };

  int g_noop = 0;
  int g_dead_reg = 0;
  int g_red_mem = 0;
  int g_dead_lib = 0;
  count_deletions(gran_fwd.deleted_insns, &g_noop, &g_dead_reg, &g_red_mem, &g_dead_lib);

  int l_noop = 0;
  int l_dead_reg = 0;
  int l_red_mem = 0;
  int l_dead_lib = 0;
  count_deletions(life_fwd.deleted_insns, &l_noop, &l_dead_reg, &l_red_mem, &l_dead_lib);

  RecordProperty("opt_level", profile.optimize_level);
  RecordProperty("gran_deleted_insns", static_cast<int>(gran_fwd.deleted_insns.size()));
  RecordProperty("gran_deleted_noop", g_noop);
  RecordProperty("gran_deleted_dead_reg", g_dead_reg);
  RecordProperty("gran_deleted_redundant_mem", g_red_mem);
  RecordProperty("gran_deleted_dead_libcall", g_dead_lib);
  RecordProperty("life_deleted_insns", static_cast<int>(life_fwd.deleted_insns.size()));
  RecordProperty("life_deleted_noop", l_noop);
  RecordProperty("life_deleted_dead_reg", l_dead_reg);
  RecordProperty("life_deleted_redundant_mem", l_red_mem);
  RecordProperty("life_deleted_dead_libcall", l_dead_lib);
  RecordProperty("gran_choice_points", gran_cp_total);
  RecordProperty("gran_choice_was0", gran_cp_was0);
  RecordProperty("gran_choice_noconflict", gran_cp_noconflict);
  RecordProperty("life_choice_points", life_cp_total);
  RecordProperty("life_choice_was0", life_cp_was0);
  RecordProperty("life_choice_noconflict", life_cp_noconflict);
}

INSTANTIATE_TEST_SUITE_P(BlindFlowF3HeldOut21, InvertPropagateBlockBlindHeldOutF3Test,
                         ::testing::ValuesIn(GetBlindHeldOutFlowF3Cases()),
                         [](const ::testing::TestParamInfo<RoundTripTestCase>& info) {
                           return info.param.test_name;
                         });

}  // namespace
}  // namespace rom_nom_nom::lifter
