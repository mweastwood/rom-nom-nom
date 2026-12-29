#include "lifter/invert_propagate_block.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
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
extern int g_obey_regdecls asm("obey_regdecls");
extern int g_max_regno asm("max_regno");
int GMaxRegNum(void) asm("max_reg_num");
void GRestoreRegData(rtx_def* first) asm("restore_reg_data");
void GRegScan(rtx_def* f, int nregs, int repeat) asm("reg_scan");
void GRegclassInit(void) asm("regclass_init");
void GRegclass(rtx_def* f, int nregs) asm("regclass");
void GStupidLifeAnalysis(rtx_def* f, int nregs, FILE* file) asm("stupid_life_analysis");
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
      g_obey_regdecls = 1;
      GRestoreRegData(head);
      g_max_regno = GMaxRegNum();
      GRegScan(head, g_max_regno, 0);
      GRegclassInit();
      GRegclass(head, g_max_regno);
      GStupidLifeAnalysis(head, g_max_regno, nullptr);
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

}  // namespace
}  // namespace rom_nom_nom::lifter
