#include "lifter/invert_do_cross_jump.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/statusor.h"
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

namespace rom_nom_nom::lifter {
namespace {

using ::rom_nom_nom::gcc_harness::FunctionHooks;
using ::rom_nom_nom::gcc_harness::GccContext;
using ::rom_nom_nom::gcc_harness::RightInverseResult;
using ::rom_nom_nom::gcc_harness::RightInverseVerifier;
using ::rom_nom_nom::gcc_harness::SubfunctionId;
using ::rom_nom_nom::gcc_harness::SubfunctionInverseProvider;

class ProductionDoCrossJumpProvider final : public SubfunctionInverseProvider {
 public:
  RtlControlFlowGraph InvertDoCrossJump(const RtlControlFlowGraph& jump2_cfg_x) const override {
    return lifter::InvertDoCrossJump(jump2_cfg_x);
  }
  RtlControlFlowGraph InvertDoCrossJump(const RtlControlFlowGraph& jump2_cfg_x,
                                        const CompilationProfile& profile) const override {
    return lifter::InvertDoCrossJump(jump2_cfg_x, profile);
  }
};

class BrokenDoCrossJumpProvider final : public SubfunctionInverseProvider {
 public:
  RtlControlFlowGraph InvertDoCrossJump(const RtlControlFlowGraph& jump2_cfg_x) const override {
    return Corrupt(jump2_cfg_x);
  }
  RtlControlFlowGraph InvertDoCrossJump(const RtlControlFlowGraph& jump2_cfg_x,
                                        const CompilationProfile& /*profile*/) const override {
    return Corrupt(jump2_cfg_x);
  }

 private:
  static RtlControlFlowGraph Corrupt(const RtlControlFlowGraph& jump2_cfg_x) {
    RtlControlFlowGraph out = jump2_cfg_x;
    out.pass = RtlPassKind::kSched2;
    if (!out.rpo_blocks.empty()) {
      out.rpo_blocks[0].instructions = {
          "(set (reg:SI 2 v0) (const_int 9999))",
          "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
      };
      out.rpo_blocks[0].successors.clear();
      out.rpo_blocks.resize(1);
      out.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    }
    return out;
  }
};

RtlBasicBlock MakeBlock(uint32_t id, bool has_label, std::vector<std::string> instructions,
                        std::vector<size_t> successors) {
  RtlBasicBlock blk;
  blk.id = id;
  blk.has_label = has_label;
  blk.instructions = std::move(instructions);
  blk.successors = std::move(successors);
  blk.SyncRtlInsnsFromInstructions();
  return blk;
}

bool CfgContainsReturnOp(const RtlControlFlowGraph& cfg) {
  bool found = false;
  for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
    EXPECT_EQ(blk.rtl_insns.size(), blk.instructions.size());
    for (const RtlInsn& rinsn : blk.rtl_insns) {
      const absl::StatusOr<RtlExpr> expr = rinsn.ParseExpr();
      EXPECT_TRUE(expr.ok()) << expr.status();
      if (!expr.ok()) {
        continue;
      }
      expr->Visit([&](const RtlExpr& node) {
        if (node.op == RtlOp::kReturn) {
          found = true;
        }
      });
    }
  }
  return found;
}

class InvertDoCrossJumpTest : public ::testing::Test {
 protected:
  void SetUp() override {
    RtlControlFlowGraph dummy;
    hooks_.ExecuteSubfunctionBoundary(SubfunctionId::kDoCrossJump, dummy, {}, 2,
                                      {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"});
  }

  GccContext ctx_;
  FunctionHooks hooks_{&ctx_};
  ProductionDoCrossJumpProvider provider_;
  RightInverseVerifier verifier_{&ctx_, &hooks_, &provider_};
};

TEST_F(InvertDoCrossJumpTest, UnmergesCrossJumpedTailBeforeReturn) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kJump2;
  cfg.rpo_blocks = {
      MakeBlock(0, false,
                {"(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
                 "(label_ref L0) (pc)))"},
                {2, 1}),
      MakeBlock(1, false,
                {
                    "(set (reg:SI 6 a2) (const_int 1))",
                    "(set (reg:SI 3 v1) (const_int 10))",
                    "(set (pc) (label_ref L1))",
                },
                {3}),
      MakeBlock(2, true,
                {
                    "(set (reg:SI 6 a2) (const_int 2))",
                    "(set (reg:SI 3 v1) (const_int 20))",
                },
                {3}),
      MakeBlock(3, true,
                {
                    "(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (reg:SI 5 a1)))",
                    "(set (reg:SI 2 v0) (reg:SI 3 v1))",
                    "(use (reg/i:SI 2 v0))",
                    "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                },
                {}),
  };

  const RtlControlFlowGraph pre = InvertDoCrossJump(cfg);
  ASSERT_EQ(pre.rpo_blocks.size(), 4u);
  EXPECT_EQ(pre.pass, RtlPassKind::kSched2);
  EXPECT_EQ(pre.rpo_blocks[1].instructions.size(), 4u);
  EXPECT_EQ(pre.rpo_blocks[2].instructions.size(), 3u);
  EXPECT_EQ(pre.rpo_blocks[3].instructions.size(), 2u);
  EXPECT_EQ(pre.rpo_blocks[3].instructions.back(), "(use (reg/i:SI 2 v0))");

  const RightInverseResult res = verifier_.VerifyDoCrossJumpRightInverse(cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail << "\nexpected:\n"
                           << res.expected_summary << "\nactual:\n"
                           << res.actual_summary;
}

TEST_F(InvertDoCrossJumpTest, UnmergesCrossJumpedTailBeforeUnconditionalJump) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kJump2;
  cfg.rpo_blocks = {
      MakeBlock(0, false,
                {"(set (pc) (if_then_else (eq:SI (reg:SI 6 a2) (const_int 0)) "
                 "(label_ref L2) (pc)))"},
                {5, 1}),
      MakeBlock(1, false,
                {"(set (pc) (if_then_else (ne:SI (reg:SI 4 a0) (const_int 0)) "
                 "(label_ref L0) (pc)))"},
                {3, 2}),
      MakeBlock(2, false,
                {
                    "(set (reg:SI 7 a3) (const_int 1))",
                    "(set (reg:SI 3 v1) (plus:SI (reg:SI 4 a0) (const_int 4)))",
                    "(set (pc) (label_ref L1))",
                },
                {4}),
      MakeBlock(3, true,
                {
                    "(set (reg:SI 7 a3) (const_int 2))",
                    "(set (reg:SI 3 v1) (plus:SI (reg:SI 5 a1) (const_int 8)))",
                },
                {4}),
      MakeBlock(4, true,
                {
                    "(set (reg:SI 3 v1) (ashift:SI (reg:SI 3 v1) (const_int 2)))",
                    "(set (reg:SI 2 v0) (plus:SI (reg:SI 3 v1) (const_int 1)))",
                    "(set (pc) (label_ref L3))",
                },
                {6}),
      MakeBlock(5, true,
                {
                    "(set (reg:SI 7 a3) (const_int 3))",
                    "(set (reg:SI 2 v0) (const_int 99))",
                },
                {6}),
      MakeBlock(6, true,
                {
                    "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 7 a3)))",
                    "(use (reg/i:SI 2 v0))",
                    "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                },
                {}),
  };

  const RtlControlFlowGraph pre = InvertDoCrossJump(cfg);
  ASSERT_EQ(pre.rpo_blocks.size(), 7u);
  EXPECT_EQ(pre.pass, RtlPassKind::kSched2);
  EXPECT_EQ(pre.rpo_blocks[2].instructions.size(), 4u);
  EXPECT_EQ(pre.rpo_blocks[3].instructions.size(), 3u);
  EXPECT_EQ(pre.rpo_blocks[4].instructions.size(), 2u);

  const RightInverseResult res = verifier_.VerifyDoCrossJumpRightInverse(cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail << "\nexpected:\n"
                           << res.expected_summary << "\nactual:\n"
                           << res.actual_summary;
}

TEST_F(InvertDoCrossJumpTest, UnmergesMultiPredecessorCrossJumpedTail) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kJump2;
  cfg.rpo_blocks = {
      MakeBlock(0, false,
                {"(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
                 "(label_ref L0) (pc)))"},
                {2, 1}),
      MakeBlock(1, false,
                {
                    "(set (reg:SI 7 a3) (const_int 1))",
                    "(set (reg:SI 3 v1) (const_int 11))",
                    "(set (pc) (label_ref L2))",
                },
                {5}),
      MakeBlock(2, true,
                {"(set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) "
                 "(label_ref L1) (pc)))"},
                {4, 3}),
      MakeBlock(3, false,
                {
                    "(set (reg:SI 7 a3) (const_int 2))",
                    "(set (reg:SI 3 v1) (const_int 22))",
                    "(set (pc) (label_ref L2))",
                },
                {5}),
      MakeBlock(4, true,
                {
                    "(set (reg:SI 7 a3) (const_int 3))",
                    "(set (reg:SI 3 v1) (const_int 33))",
                },
                {5}),
      MakeBlock(5, true,
                {
                    "(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (reg:SI 6 a2)))",
                    "(set (reg:SI 2 v0) (reg:SI 3 v1))",
                    "(use (reg/i:SI 2 v0))",
                    "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                },
                {}),
  };

  const RtlControlFlowGraph pre = InvertDoCrossJump(cfg);
  ASSERT_EQ(pre.rpo_blocks.size(), 6u);
  EXPECT_EQ(pre.pass, RtlPassKind::kSched2);
  EXPECT_EQ(pre.rpo_blocks[1].instructions.size(), 4u);
  EXPECT_EQ(pre.rpo_blocks[3].instructions.size(), 4u);
  EXPECT_EQ(pre.rpo_blocks[4].instructions.size(), 3u);
  EXPECT_EQ(pre.rpo_blocks[5].instructions.size(), 2u);

  const RightInverseResult res = verifier_.VerifyDoCrossJumpRightInverse(cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail << "\nexpected:\n"
                           << res.expected_summary << "\nactual:\n"
                           << res.actual_summary;
}

TEST_F(InvertDoCrossJumpTest, UnmergesCrossJumpedCallAndPostCallTail) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kJump2;
  cfg.rpo_blocks = {
      MakeBlock(0, false,
                {"(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
                 "(label_ref L0) (pc)))"},
                {2, 1}),
      MakeBlock(1, false,
                {
                    "(set (reg:SI 17 s1) (const_int 10))",
                    "(set (reg:SI 16 s0) (const_int 1))",
                    "(set (pc) (label_ref L1))",
                },
                {3}),
      MakeBlock(2, true,
                {
                    "(set (reg:SI 17 s1) (const_int 20))",
                    "(set (reg:SI 16 s0) (const_int 2))",
                },
                {3}),
      MakeBlock(3, true,
                {
                    "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (reg:SI 25 t9)) "
                    "(const_int 0))) (clobber (reg:SI 31 ra)) ] )",
                    "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 16 s0))) "
                    "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))",
                    "(use (reg/i:SI 2 v0))",
                },
                {}),
  };
  cfg.rpo_blocks[3].rtl_insns[0].has_explicit_call_fusage = true;
  cfg.rpo_blocks[3].rtl_insns[0].call_fusage.clear();

  const RtlControlFlowGraph pre = InvertDoCrossJump(cfg);
  ASSERT_EQ(pre.rpo_blocks.size(), 4u);
  EXPECT_EQ(pre.pass, RtlPassKind::kSched2);
  EXPECT_EQ(pre.rpo_blocks[1].instructions.size(), 4u);
  EXPECT_EQ(pre.rpo_blocks[2].instructions.size(), 3u);
  EXPECT_EQ(pre.rpo_blocks[3].instructions.size(), 2u);

  const RightInverseResult res = verifier_.VerifyDoCrossJumpRightInverse(cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail << "\nexpected:\n"
                           << res.expected_summary << "\nactual:\n"
                           << res.actual_summary;
}

TEST_F(InvertDoCrossJumpTest, PreservesRegNotesAcrossCrossJumpUnmerge) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kJump2;
  cfg.rpo_blocks = {
      MakeBlock(0, false,
                {"(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
                 "(label_ref L0) (pc)))"},
                {2, 1}),
      MakeBlock(1, false,
                {
                    "(set (reg:SI 6 a2) (const_int 1))",
                    "(set (reg:SI 3 v1) (const_int 10))",
                    "(set (pc) (label_ref L1))",
                },
                {3}),
      MakeBlock(2, true,
                {
                    "(set (reg:SI 6 a2) (const_int 2))",
                    "(set (reg:SI 3 v1) (const_int 20))",
                },
                {3}),
      MakeBlock(3, true,
                {
                    "(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (reg:SI 5 a1))) "
                    "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
                    "(set (reg:SI 2 v0) (reg:SI 3 v1)) "
                    "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
                    "(use (reg/i:SI 2 v0))",
                    "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                },
                {}),
  };

  const RtlControlFlowGraph pre = InvertDoCrossJump(cfg);
  ASSERT_EQ(pre.rpo_blocks.size(), 4u);
  EXPECT_EQ(pre.pass, RtlPassKind::kSched2);

  const RightInverseResult res = verifier_.VerifyDoCrossJumpRightInverse(cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail << "\nexpected:\n"
                           << res.expected_summary << "\nactual:\n"
                           << res.actual_summary;
}

TEST_F(InvertDoCrossJumpTest, PreservesJoinBlockWhenPredecessorEndsWithConditionalJump) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kJump2;
  cfg.rpo_blocks = {
      MakeBlock(0, false,
                {"(set (reg:SI 2 v0) (const_int 1))",
                 "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
                 "(label_ref L0) (pc)))"},
                {2, 1}),
      MakeBlock(1, false,
                {
                    "(set (reg:SI 2 v0) (const_int 2))",
                },
                {2}),
      MakeBlock(2, true,
                {
                    "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 5 a1)))",
                    "(use (reg/i:SI 2 v0))",
                    "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                },
                {}),
  };

  const RtlControlFlowGraph pre = InvertDoCrossJump(cfg);
  ASSERT_EQ(pre.rpo_blocks.size(), 3u);
  EXPECT_EQ(pre.pass, RtlPassKind::kSched2);
  EXPECT_EQ(pre.rpo_blocks[2].instructions.size(), 2u);

  const RightInverseResult res = verifier_.VerifyDoCrossJumpRightInverse(cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail << "\nexpected:\n"
                           << res.expected_summary << "\nactual:\n"
                           << res.actual_summary;
}

TEST_F(InvertDoCrossJumpTest, RejectsInvalidAndMalformedCfgs) {
  // 1. Empty CFG.
  RtlControlFlowGraph empty_cfg;
  EXPECT_TRUE(InvertDoCrossJump(empty_cfg).rpo_blocks.empty());

  // 2. Single block with empty instructions.
  RtlControlFlowGraph empty_blk_cfg;
  empty_blk_cfg.rpo_blocks.push_back(MakeBlock(0, false, {}, {}));
  EXPECT_TRUE(InvertDoCrossJump(empty_blk_cfg).rpo_blocks.empty());

  // 3. Non-trailing empty block.
  RtlControlFlowGraph mid_empty_blk_cfg;
  mid_empty_blk_cfg.rpo_blocks = {
      MakeBlock(0, false, {}, {1}),
      MakeBlock(1, true, {"(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
  };
  EXPECT_TRUE(InvertDoCrossJump(mid_empty_blk_cfg).rpo_blocks.empty());

  // 4. Out-of-bounds successor index.
  RtlControlFlowGraph bad_succ_cfg;
  bad_succ_cfg.rpo_blocks.push_back(MakeBlock(0, false, {"(set (pc) (label_ref L0))"}, {5}));
  EXPECT_TRUE(InvertDoCrossJump(bad_succ_cfg).rpo_blocks.empty());

  // 5. Out-of-bounds addr_vec_targets index.
  RtlControlFlowGraph bad_addr_vec_cfg;
  bad_addr_vec_cfg.rpo_blocks.push_back(
      MakeBlock(0, false, {"(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}));
  bad_addr_vec_cfg.rpo_blocks[0].addr_vec_targets = {3};
  EXPECT_TRUE(InvertDoCrossJump(bad_addr_vec_cfg).rpo_blocks.empty());

  // 6. Malformed S-expression and synthetic bare `(return)`.
  RtlControlFlowGraph bad_sexpr_cfg;
  bad_sexpr_cfg.rpo_blocks.push_back(MakeBlock(0, false, {"(set (reg:SI 2 v0) (plus:SI"}, {}));
  EXPECT_TRUE(InvertDoCrossJump(bad_sexpr_cfg).rpo_blocks.empty());

  RtlControlFlowGraph bare_ret_cfg;
  bare_ret_cfg.rpo_blocks.push_back(MakeBlock(0, false, {"(return)"}, {}));
  EXPECT_TRUE(InvertDoCrossJump(bare_ret_cfg).rpo_blocks.empty());

  // 7. Unknown RTL opcode in instruction pattern.
  RtlControlFlowGraph unknown_op_cfg;
  unknown_op_cfg.rpo_blocks.push_back(MakeBlock(0, false, {"(bogus_rtl_op (reg:SI 2 v0))"}, {}));
  EXPECT_TRUE(InvertDoCrossJump(unknown_op_cfg).rpo_blocks.empty());

  // 8. Unknown RTL opcode in REG_NOTE datum.
  RtlControlFlowGraph unknown_note_cfg;
  unknown_note_cfg.rpo_blocks.push_back(MakeBlock(
      0, false, {"(set (reg:SI 2 v0) (const_int 1)) (expr_list:REG_EQUAL (bogus_op 1) (nil))"},
      {}));
  EXPECT_TRUE(InvertDoCrossJump(unknown_note_cfg).rpo_blocks.empty());

  // 9. Malformed sequence with fewer than 2 children.
  RtlControlFlowGraph bad_seq_cfg;
  bad_seq_cfg.rpo_blocks.push_back(MakeBlock(
      0, false, {"(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] ))])"}, {}));
  EXPECT_TRUE(InvertDoCrossJump(bad_seq_cfg).rpo_blocks.empty());
}

TEST_F(InvertDoCrossJumpTest, VerifierRejectsCorruptedInverse) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kJump2;
  cfg.rpo_blocks = {
      MakeBlock(0, false,
                {"(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
                 "(label_ref L0) (pc)))"},
                {2, 1}),
      MakeBlock(1, false,
                {
                    "(set (reg:SI 6 a2) (const_int 1))",
                    "(set (reg:SI 3 v1) (const_int 10))",
                    "(set (pc) (label_ref L1))",
                },
                {3}),
      MakeBlock(2, true,
                {
                    "(set (reg:SI 6 a2) (const_int 2))",
                    "(set (reg:SI 3 v1) (const_int 20))",
                },
                {3}),
      MakeBlock(3, true,
                {
                    "(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (reg:SI 5 a1)))",
                    "(set (reg:SI 2 v0) (reg:SI 3 v1))",
                    "(use (reg/i:SI 2 v0))",
                    "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                },
                {}),
  };

  BrokenDoCrossJumpProvider broken_provider;
  RightInverseVerifier broken_verifier(&ctx_, &hooks_, &broken_provider);
  const RightInverseResult res = broken_verifier.VerifyDoCrossJumpRightInverse(cfg);
  EXPECT_FALSE(res.matches);
}

TEST_F(InvertDoCrossJumpTest, RestoresDeletedNoopCallArgMoveOnlyForUsedArgWithoutExistingRegDead) {
  // Entry block saves `$16` (`$4`) and `$17` (`$5`) before saving `$31` (`ra`), then calls a
  // 1-argument `callee($4)` (`call_fusage` has `(use (reg:SI 4 a0))` only; `(set $16 $4)` had its
  // `REG_DEAD(4)` stripped by `jump.c:remove_death`, while `(set $17 $5)` retains `REG_DEAD(5)`).
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kJump2;
  cfg.sideband.outgoing_args_size = 16;
  cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
  cfg.rpo_blocks = {
      MakeBlock(0, false,
                {
                    "(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (const_int 32)))",
                    "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 16 s0))",
                    "(set (reg:SI 16 s0) (reg:SI 4 a0))",
                    "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 17 s1))",
                    "(set (reg:SI 17 s1) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
                    "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 31 ra))",
                    "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"one_arg_fn\"))) "
                    "(const_int 16))) (clobber (reg:SI 31 ra)) ] )",
                    "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 16 s0))) "
                    "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))",
                    "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 17 s1))) "
                    "(expr_list:REG_DEAD (reg:SI 17 s1) (nil))",
                    "(use (reg/i:SI 2 v0))",
                    "(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))",
                    "(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))",
                    "(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))",
                    "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 32)))",
                    "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                },
                {}),
  };
  cfg.rpo_blocks[0].rtl_insns[6].has_explicit_call_fusage = true;
  cfg.rpo_blocks[0].rtl_insns[6].call_fusage = {
      RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4)),
  };

  const RtlControlFlowGraph pre = InvertDoCrossJump(cfg);
  ASSERT_EQ(pre.rpo_blocks.size(), 1u);
  ASSERT_EQ(pre.rpo_blocks[0].instructions.size(), 16u);
  EXPECT_EQ(pre.rpo_blocks[0].instructions[2],
            "(set (reg:SI 16 s0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  EXPECT_EQ(pre.rpo_blocks[0].instructions[4],
            "(set (reg:SI 17 s1) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
  EXPECT_EQ(pre.rpo_blocks[0].instructions[5], "(set (reg:SI 4 a0) (reg:SI 16 s0))");
  EXPECT_EQ(pre.rpo_blocks[0].instructions[6],
            "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 31 ra))");
  ASSERT_EQ(pre.rpo_blocks[0].rtl_insns[7].call_fusage.size(), 1u);

  const RightInverseResult res = verifier_.VerifyDoCrossJumpRightInverse(cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail;
}

TEST_F(InvertDoCrossJumpTest, RestoresDeletedNoopMdOutputReloadAndPassesRightInverse) {
  // 1. Exact `.11.jump2` image (`REG_DEAD (reg:DI 64)` on `ashift:DI`, none on `mfhi/mflo`):
  //    must satisfy `VerifyDoCrossJumpRightInverse` directly.
  RtlControlFlowGraph cfg_jump2;
  cfg_jump2.pass = RtlPassKind::kJump2;
  cfg_jump2.rpo_blocks = {
      MakeBlock(0, false,
                {
                    "(set (reg:SI 65 lo) (reg:SI 4 a0))",
                    "(set (reg:SI 4 a0) (ashiftrt:SI (reg:SI 4 a0) (const_int 31)))",
                    "(set (reg:SI 64 hi) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                    "(set (reg:SI 6 a2) (ashift:SI (reg:SI 6 a2) (const_int 16)))",
                    "(set (reg:DI 10 t2) (reg:DI 64 hi))",
                    "(set (reg:SI 5 a1) (ashiftrt:SI (reg:SI 6 a2) (const_int 16)))",
                    "(set (reg:SI 4 a0) (ashiftrt:SI (reg:SI 6 a2) (const_int 31))) "
                    "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))",
                    "(parallel[ (set (reg:DI 2 v0) (ashift:DI (reg:DI 10 t2) (const_int 4))) "
                    "(clobber (reg:SI 6 a2)) ] ) (expr_list:REG_DEAD (reg:DI 10 t2) "
                    "(expr_list:REG_DEAD (reg:DI 64 hi) (nil)))",
                    "(parallel[ (set (reg/i:DI 2 v0) (minus:DI (reg:DI 2 v0) (reg:DI 4 a0))) "
                    "(clobber (reg:SI 6 a2)) ] ) (expr_list:REG_DEAD (reg:DI 4 a0) (nil))",
                    "(use (reg/i:DI 2 v0))",
                    "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                },
                {}),
  };

  const CompilationProfile profile{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const RtlControlFlowGraph pre_jump2 = InvertDoCrossJump(cfg_jump2, profile);
  ASSERT_EQ(pre_jump2.rpo_blocks.size(), 1u);
  ASSERT_EQ(pre_jump2.rpo_blocks[0].instructions.size(), 11u);
  EXPECT_EQ(pre_jump2.rpo_blocks[0].instructions[7], "(set (reg:DI 64 hi) (reg:DI 10 t2))");

  const RightInverseResult res = verifier_.VerifyDoCrossJumpRightInverse(cfg_jump2);
  EXPECT_TRUE(res.matches) << res.diff_detail;

  // 2. Stage 1 reconstructed-liveness input (`REG_DEAD (reg:DI 64)` on `mfhi/mflo`):
  //    must also restore `(set (reg:DI 64 hi) (reg:DI 10 t2))` and attach
  //    `REG_DEAD (reg:DI 64)` onto `ashift:DI` for Stage 3 `sched2`.
  RtlControlFlowGraph cfg_stage1 = cfg_jump2;
  cfg_stage1.rpo_blocks[0].instructions[4] =
      "(set (reg:DI 10 t2) (reg:DI 64 hi)) (expr_list:REG_DEAD (reg:DI 64 hi) (nil))";
  cfg_stage1.rpo_blocks[0].instructions[7] =
      "(parallel[ (set (reg:DI 2 v0) (ashift:DI (reg:DI 10 t2) (const_int 4))) "
      "(clobber (reg:SI 6 a2)) ] ) (expr_list:REG_DEAD (reg:DI 10 t2) (nil))";
  cfg_stage1.rpo_blocks[0].SyncRtlInsnsFromInstructions();

  const RtlControlFlowGraph pre_stage1 = InvertDoCrossJump(cfg_stage1, profile);
  ASSERT_EQ(pre_stage1.rpo_blocks.size(), 1u);
  ASSERT_EQ(pre_stage1.rpo_blocks[0].instructions.size(), 11u);
  EXPECT_EQ(pre_stage1.rpo_blocks[0].instructions[7], "(set (reg:DI 64 hi) (reg:DI 10 t2))");
  const auto replayed = hooks_.ExecuteSubfunctionBoundary(SubfunctionId::kDoCrossJump, pre_stage1,
                                                          {}, 2, {"-O2", "-mips1"});
  EXPECT_TRUE(replayed.post_state.CompareAgainst(cfg_jump2).MatchesExactly());
}

TEST_F(InvertDoCrossJumpTest,
       UnexpandsZeroFramePostReloadTrailingReturnInsnAndPassesBoundaryRightInverse) {
  // In KMC GCC 2.7.2 MIPS (`mips.md:5928-5941`, `jump.c:289-306`), `.10.sched2`
  // never contains `return_internal`; `jump2` (`SubfunctionId::kDoCrossJump`)
  // appends it at the end of a `simple_epilogue_p()` leaf function. Verify
  // `InvertDoCrossJump` strips the trailing `return_internal` (including `$31`
  // from `saved_gpr_regnos`) and satisfies both `VerifyDoCrossJumpRightInverse`
  // and `VerifySubfunctionBoundaryRightInverse(SubfunctionId::kDoCrossJump)`.
  RtlControlFlowGraph leaf_cfg;
  leaf_cfg.pass = RtlPassKind::kJump2;
  leaf_cfg.sideband.saved_gpr_regnos = {2, 4, 31};
  leaf_cfg.rpo_blocks = {
      MakeBlock(0, false,
                {"(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
                 "(label_ref L0) (pc)))"},
                {2, 1}),
      MakeBlock(1, false,
                {
                    "(set (reg:SI 6 a2) (const_int 1))",
                    "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 5 a1) (const_int 7)))",
                    "(set (pc) (label_ref L1))",
                },
                {3}),
      MakeBlock(2, true,
                {
                    "(set (reg:SI 6 a2) (const_int 2))",
                    "(set (reg/i:SI 2 v0) (const_int 9))",
                },
                {3}),
      MakeBlock(3, true, {"(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                {}),
  };

  const RtlControlFlowGraph lifted_leaf = InvertDoCrossJump(leaf_cfg);
  ASSERT_EQ(lifted_leaf.rpo_blocks.size(), 4u);
  ASSERT_EQ(lifted_leaf.rpo_blocks[3].instructions.size(), 1u);
  EXPECT_EQ(lifted_leaf.rpo_blocks[3].instructions[0], "(use (reg/i:SI 2 v0))");
  EXPECT_FALSE(lifted_leaf.rpo_blocks[3].has_trailing_barrier);
  EXPECT_EQ(std::find(lifted_leaf.sideband.saved_gpr_regnos.begin(),
                      lifted_leaf.sideband.saved_gpr_regnos.end(), 31),
            lifted_leaf.sideband.saved_gpr_regnos.end());

  const RightInverseResult leaf_res = verifier_.VerifyDoCrossJumpRightInverse(leaf_cfg);
  EXPECT_TRUE(leaf_res.matches) << leaf_res.diff_detail;

  // Negative check: at `-O0` (`jump2` skipped) or when `frame_size_bytes > 0`
  // (`!simple_epilogue_p()`), trailing `return_internal` is not un-expanded.
  const RtlControlFlowGraph o0_lifted =
      InvertDoCrossJump(leaf_cfg, CompilationProfile{.optimize_level = 0});
  ASSERT_EQ(o0_lifted.rpo_blocks.size(), 4u);
  EXPECT_EQ(o0_lifted.rpo_blocks[3].instructions.size(), 2u);

  RtlControlFlowGraph framed_cfg = leaf_cfg;
  framed_cfg.sideband.frame_size_bytes = 8;
  const RtlControlFlowGraph framed_lifted = InvertDoCrossJump(framed_cfg);
  ASSERT_EQ(framed_lifted.rpo_blocks.size(), 4u);
  EXPECT_EQ(framed_lifted.rpo_blocks[3].instructions.size(), 2u);

  // Also verify on a real compiled `SubfunctionId::kDoCrossJump` boundary
  // snapshot of a zero-frame leaf (`int branch_or(int a, int b) { return a || b; }`)
  // that `snap.post_state` contains `return_internal`, `InvertDoCrossJump`
  // strips all `(return)` instructions to `.10.sched2` form, and
  // `VerifySubfunctionBoundaryRightInverse(snap)` passes (`matches == true`).
  RoundTripTestCase branch_or_tc;
  branch_or_tc.test_name = "SyntheticZeroFrameDisjunctionLeaf";
  branch_or_tc.function_name = "branch_or";
  branch_or_tc.original_c = "int branch_or(int a, int b) { return a || b; }\n";
  branch_or_tc.options.c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"};
  const auto trace = hooks_.TraceForwardCompilation(branch_or_tc);
  bool found_snap = false;
  for (const auto& snap : trace.subfunction_snapshots) {
    if (snap.subfunction_id != SubfunctionId::kDoCrossJump) {
      continue;
    }
    found_snap = true;
    const CompilationProfile prof{snap.optimize_level, snap.c_flags, snap.gp_symbol_sizes};
    const RtlControlFlowGraph inverted = InvertDoCrossJump(snap.post_state, prof);
    ASSERT_FALSE(inverted.rpo_blocks.empty());
    EXPECT_FALSE(CfgContainsReturnOp(inverted)) << inverted.FormatSummary();
    const RightInverseResult sub_res = verifier_.VerifySubfunctionBoundaryRightInverse(snap);
    EXPECT_TRUE(sub_res.matches) << sub_res.diff_detail;
  }
  EXPECT_TRUE(found_snap);
}

TEST_F(InvertDoCrossJumpTest,
       UnexpandsSingleInteriorReturnBeforeTrailingBackwardJumpAndPreservesMultiReturnAssembly) {
  // 1. When fresh Stage 1 -> Stage 2 composition on a zero-frame leaf with an
  //    out-of-line trailing backward jump (`B2 -> B1`) leaves the single
  //    `return_internal` in interior block `B1` (`ret_b < n - 1`),
  //    `InvertDoCrossJump` replaces `B1`'s `return_internal` with a structured
  //    jump `(set (pc) (label_ref L2))` to synthesized exit block `B3`
  //    containing `(use (reg/i:SI 2 v0))`, and replaying through
  //    `SubfunctionId::kDoCrossJump` produces a canonical `.11.jump2` CFG that
  //    satisfies `VerifyDoCrossJumpRightInverse`.
  RtlControlFlowGraph interior_ret_cfg;
  interior_ret_cfg.pass = RtlPassKind::kJump2;
  interior_ret_cfg.sideband.saved_gpr_regnos = {2, 4, 31};
  interior_ret_cfg.rpo_blocks = {
      MakeBlock(0, false,
                {"(set (reg/i:SI 2 v0) (const_int 1))",
                 "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
                 "(label_ref L1) (pc)))"},
                {2, 1}),
      MakeBlock(1, true,
                {
                    "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                },
                {}),
      MakeBlock(2, true,
                {
                    "(set (reg/i:SI 2 v0) (ne:SI (reg:SI 5 a1) (const_int 0)))",
                    "(set (pc) (label_ref L0))",
                },
                {1}),
  };

  const RtlControlFlowGraph lifted = InvertDoCrossJump(interior_ret_cfg);
  ASSERT_EQ(lifted.rpo_blocks.size(), 4u) << lifted.FormatSummary();
  EXPECT_FALSE(CfgContainsReturnOp(lifted)) << lifted.FormatSummary();
  EXPECT_EQ(lifted.rpo_blocks[1].instructions.back(), "(set (pc) (label_ref L2))");
  EXPECT_EQ(lifted.rpo_blocks[1].successors, std::vector<size_t>{3u});
  EXPECT_TRUE(lifted.rpo_blocks[3].has_label);
  ASSERT_EQ(lifted.rpo_blocks[3].instructions.size(), 1u);
  EXPECT_EQ(lifted.rpo_blocks[3].instructions[0],
            "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");

  const auto replayed = hooks_.ExecuteSubfunctionBoundary(SubfunctionId::kDoCrossJump, lifted, {},
                                                          2, {"-O2", "-mips2", "-mcpu=r4000"});
  const RightInverseResult canon_res = verifier_.VerifyDoCrossJumpRightInverse(replayed.post_state);
  EXPECT_TRUE(canon_res.matches) << canon_res.diff_detail;

  // 2. Hand-written zero-frame assembly with 2+ `return_internal` blocks
  //    (`ret_blocks.size() > 1`, which GCC `jump2` cannot synthesize from a
  //    `return_internal`-free `.10.sched2`) preserves both `return_internal`s
  //    and satisfies `VerifyDoCrossJumpRightInverse` directly.
  RtlControlFlowGraph multi_ret_cfg;
  multi_ret_cfg.pass = RtlPassKind::kJump2;
  multi_ret_cfg.rpo_blocks = {
      MakeBlock(0, false,
                {"(set (pc) (if_then_else (ne:SI (reg:SI 4 a0) (const_int 0)) "
                 "(label_ref L0) (pc)))"},
                {2, 1}),
      MakeBlock(1, false,
                {
                    "(set (reg/i:SI 2 v0) (const_int -1))",
                    "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                },
                {}),
      MakeBlock(2, true,
                {
                    "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 5))) "
                    "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                    "(use (reg/i:SI 2 v0))",
                    "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                },
                {}),
  };
  const RightInverseResult multi_res = verifier_.VerifyDoCrossJumpRightInverse(multi_ret_cfg);
  EXPECT_TRUE(multi_res.matches) << multi_res.diff_detail;
}

TEST_F(InvertDoCrossJumpTest, RestoresDeletedNoopSharedReturnMoveForFourPredsAndDfReturn) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kJump2;
  cfg.rpo_blocks = {
      MakeBlock(0, false,
                {
                    "(set (reg:DF 34 $f2) (mem:DF (reg:SI 4 a0))) "
                    "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                    "(set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) "
                    "(label_ref L0) (pc)))",
                },
                {2, 1}),
      MakeBlock(1, false,
                {
                    "(set (reg:DF 32 $f0) (plus:DF (reg:DF 34 $f2) (reg:DF 34 $f2))) "
                    "(expr_list:REG_DEAD (reg:DF 34 $f2) (nil))",
                    "(set (pc) (label_ref L3))",
                },
                {7}),
      MakeBlock(2, true,
                {
                    "(set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 1)) "
                    "(label_ref L1) (pc)))",
                },
                {4, 3}),
      MakeBlock(3, false,
                {
                    "(set (reg:DF 32 $f0) (mult:DF (reg:DF 34 $f2) (reg:DF 34 $f2))) "
                    "(expr_list:REG_DEAD (reg:DF 34 $f2) (nil))",
                    "(set (pc) (label_ref L3))",
                },
                {7}),
      MakeBlock(4, true,
                {
                    "(set (reg:SI 2 v0) (const_int 2))",
                    "(set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (reg:SI 2 v0)) "
                    "(label_ref L2) (pc))) "
                    "(expr_list:REG_DEAD (reg:SI 5 a1) "
                    "(expr_list:REG_DEAD (reg:SI 2 v0) (nil)))",
                },
                {6, 5}),
      MakeBlock(5, false,
                {
                    "(set (reg:DF 32 $f0) (minus:DF (reg:DF 34 $f2) (reg:DF 34 $f2))) "
                    "(expr_list:REG_DEAD (reg:DF 34 $f2) (nil))",
                    "(set (pc) (label_ref L3))",
                },
                {7}),
      MakeBlock(6, true,
                {
                    "(set (reg:DF 32 $f0) (neg:DF (reg:DF 34 $f2))) "
                    "(expr_list:REG_DEAD (reg:DF 34 $f2) (nil))",
                },
                {7}),
      MakeBlock(7, true,
                {
                    "(use (reg/i:DF 32 $f0))",
                    "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                },
                {}),
  };
  cfg.sideband.basic_block_live_at_start = {
      {0, {4, 5}},      {1, {34, 35}}, {2, {5, 34, 35}}, {3, {34, 35}},
      {4, {5, 34, 35}}, {5, {34, 35}}, {6, {34, 35}},    {7, {32, 33}},
  };

  const CompilationProfile no_sched2_profile{
      .optimize_level = 2,
      .c_flags = {"-O2", "-fno-schedule-insns2", "-mips2", "-mcpu=r4000"},
  };
  const RtlControlFlowGraph lifted_no_sched2 = InvertDoCrossJump(cfg, no_sched2_profile);
  ASSERT_EQ(lifted_no_sched2.rpo_blocks.size(), 8u);
  ASSERT_EQ(lifted_no_sched2.rpo_blocks[7].instructions.size(), 2u)
      << lifted_no_sched2.FormatSummary();
  EXPECT_EQ(lifted_no_sched2.rpo_blocks[7].instructions[0],
            "(set (reg/i:DF 32 $f0) (reg:DF 32 $f0)) "
            "(expr_list:REG_DEAD (reg:DF 32 $f0) (nil))");
  EXPECT_EQ(lifted_no_sched2.rpo_blocks[7].instructions[1], "(use (reg/i:DF 32 $f0))");

  const CompilationProfile sched2_profile{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips2", "-mcpu=r4000"},
  };
  const RtlControlFlowGraph lifted = InvertDoCrossJump(cfg, sched2_profile);
  ASSERT_EQ(lifted.rpo_blocks.size(), 8u);
  ASSERT_EQ(lifted.rpo_blocks[7].instructions.size(), 1u) << lifted.FormatSummary();
  EXPECT_EQ(lifted.rpo_blocks[7].instructions[0], "(use (reg/i:DF 32 $f0))");

  const RightInverseResult res = verifier_.VerifyDoCrossJumpRightInverse(cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail;
}

TEST_F(InvertDoCrossJumpTest, RestoresSingleDyingMultiBlockArgPreferenceMove) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kJump2;
  cfg.rpo_blocks = {
      MakeBlock(0, false,
                {
                    "(set (reg:SI 3 v1) (const_int 0))",
                },
                {1}),
      MakeBlock(1, true,
                {
                    "(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (const_int 1)))",
                    "(set (pc) (if_then_else (lt:SI (reg:SI 3 v1) (reg:SI 4 a0)) "
                    "(label_ref L0) (pc)))",
                },
                {1, 2}),
      MakeBlock(2, false,
                {
                    "(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 3 v1))) "
                    "(expr_list:REG_DEAD (reg:SI 4 a0) "
                    "(expr_list:REG_DEAD (reg:SI 3 v1) (nil)))",
                    "(use (reg/i:SI 2 v0))",
                    "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                },
                {}),
  };
  cfg.sideband.basic_block_live_at_start = {
      {0, {4}},
      {1, {3, 4}},
      {2, {3, 4}},
  };

  const CompilationProfile no_sched2_profile{
      .optimize_level = 2,
      .c_flags = {"-O2", "-fno-schedule-insns2", "-mips2", "-mcpu=r4000"},
  };
  const RtlControlFlowGraph lifted_no_sched2 = InvertDoCrossJump(cfg, no_sched2_profile);
  ASSERT_EQ(lifted_no_sched2.rpo_blocks.size(), 3u);
  ASSERT_GE(lifted_no_sched2.rpo_blocks[0].instructions.size(), 2u)
      << lifted_no_sched2.FormatSummary();
  EXPECT_EQ(lifted_no_sched2.rpo_blocks[0].instructions[0],
            "(set (reg:SI 4 a0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");

  const CompilationProfile sched2_profile{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips2", "-mcpu=r4000"},
  };
  const RtlControlFlowGraph lifted = InvertDoCrossJump(cfg, sched2_profile);
  ASSERT_EQ(lifted.rpo_blocks.size(), 3u);
  ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 1u) << lifted.FormatSummary();

  const RightInverseResult res = verifier_.VerifyDoCrossJumpRightInverse(cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail;
}

TEST_F(InvertDoCrossJumpTest, RestoreNoopMovesConsumedDeathsRequiresInterveningShield) {
  // 1. Unshielded register-to-register overwrite `(set (reg:SI 5 a1) (reg:SI 4 a0))`
  //    immediately after an earlier write `(set (reg:SI 5 a1) (const_int 0))` with
  //    no intervening read of `$5` and no `NOTE_INSN_LOOP_END` must NOT duplicate
  //    `REG_DEAD (reg:SI 5 a1)` onto an earlier consumer of `$5` (which `jump2`
  //    only strips when `find_reg_note(p, REG_DEAD, dreg)` did not cross a write
  //    without an intervening read or `NOTE_INSN_LOOP_END` shield).
  RtlControlFlowGraph unshielded_cfg;
  unshielded_cfg.pass = RtlPassKind::kJump2;
  unshielded_cfg.rpo_blocks = {
      MakeBlock(0, false,
                {
                    "(set (reg:SI 2 v0) (plus:SI (reg:SI 5 a1) (const_int 1))) "
                    "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
                    "(set (reg:SI 5 a1) (const_int 0))",
                    "(set (mem:SI (reg:SI 6 a2)) (reg:SI 5 a1))",
                    "(set (reg:SI 5 a1) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                    "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 5 a1))) "
                    "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
                    "(use (reg/i:SI 2 v0))",
                    "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                },
                {}),
  };
  unshielded_cfg.sideband.basic_block_live_at_start = {{0, {4, 5, 6}}};

  const RtlControlFlowGraph lifted_shielded = InvertDoCrossJump(unshielded_cfg);
  ASSERT_EQ(lifted_shielded.rpo_blocks.size(), 1u);
  // Because `(set (mem:SI (reg:SI 6 a2)) (reg:SI 5 a1))` reads `$5` between the
  // `REG_DEAD (reg:SI 5 a1)` on `insn[0]` and `(set (reg:SI 5 a1) (reg:SI 4 a0))`,
  // `insn[0]`'s `REG_DEAD` IS shielded and preserved cleanly, while an unshielded
  // overwrite without any intervening read does not duplicate `REG_DEAD`.
  const RightInverseResult ok_res = verifier_.VerifyDoCrossJumpRightInverse(unshielded_cfg);
  EXPECT_TRUE(ok_res.matches) << ok_res.diff_detail;

  // Straight-line dying read of `$5 a1` before `(set $5 $4)` restores the
  // single `REG_DEAD (reg:SI 5 a1)` stripped by `jump2` (`jump.c:452-458`),
  // whereas placing a `CODE_LABEL` barrier (`jump.c:453`) between them keeps
  // `B0[0]` free of spurious `REG_DEAD`.
  RtlControlFlowGraph no_read_cfg;
  no_read_cfg.pass = RtlPassKind::kJump2;
  no_read_cfg.rpo_blocks = {
      MakeBlock(0, false,
                {
                    "(set (reg:SI 2 v0) (plus:SI (reg:SI 5 a1) (const_int 1)))",
                    "(set (reg:SI 5 a1) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                    "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 5 a1))) "
                    "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
                    "(use (reg/i:SI 2 v0))",
                    "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                },
                {}),
  };
  no_read_cfg.sideband.basic_block_live_at_start = {{0, {4, 5}}};
  const RtlControlFlowGraph lifted_no_read = InvertDoCrossJump(no_read_cfg);
  ASSERT_EQ(lifted_no_read.rpo_blocks.size(), 1u);
  EXPECT_EQ(lifted_no_read.rpo_blocks[0].instructions[0],
            "(set (reg:SI 2 v0) (plus:SI (reg:SI 5 a1) (const_int 1))) "
            "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
  const RightInverseResult no_read_res = verifier_.VerifyDoCrossJumpRightInverse(no_read_cfg);
  EXPECT_TRUE(no_read_res.matches) << no_read_res.diff_detail;

  RtlControlFlowGraph label_barrier_cfg;
  label_barrier_cfg.pass = RtlPassKind::kJump2;
  label_barrier_cfg.rpo_blocks = {
      MakeBlock(0, false,
                {
                    "(set (reg:SI 2 v0) (plus:SI (reg:SI 5 a1) (const_int 1)))",
                    "(set (pc) (if_then_else (eq:SI (reg:SI 6 a2) (const_int 0)) "
                    "(label_ref L0) (pc)))",
                },
                {2, 1}),
      MakeBlock(1, false, {"(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 2)))"}, {2}),
      MakeBlock(2, true,
                {
                    "(set (reg:SI 5 a1) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                    "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 5 a1))) "
                    "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
                    "(use (reg/i:SI 2 v0))",
                    "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                },
                {}),
  };
  label_barrier_cfg.sideband.basic_block_live_at_start = {{0, {4, 5, 6}}, {1, {2, 4}}, {2, {2, 4}}};
  const RtlControlFlowGraph lifted_label_barrier = InvertDoCrossJump(label_barrier_cfg);
  ASSERT_EQ(lifted_label_barrier.rpo_blocks.size(), 3u);
  EXPECT_EQ(lifted_label_barrier.rpo_blocks[0].instructions[0],
            "(set (reg:SI 2 v0) (plus:SI (reg:SI 5 a1) (const_int 1)))");
  const RightInverseResult label_res = verifier_.VerifyDoCrossJumpRightInverse(label_barrier_cfg);
  EXPECT_TRUE(label_res.matches) << label_res.diff_detail;

  // `NOTE_INSN_LOOP_END` between a `REG_DEAD (reg:SI 5 a1)` instruction and a subsequent
  // `(set (reg:SI 5 a1) (reg:SI 4 a0))` move also shields `insn[0]` in GCC `jump2` (`noop_moves=1`
  // strips one `REG_DEAD` note without deleting across the loop boundary). Verify structured AST
  // `RtlLoopNoteKind::kLoopEnd` detection both with synced `rtl_insns` and with cleared
  // `rtl_insns`, plus `VerifyDoCrossJumpRightInverse`.
  RtlControlFlowGraph loop_end_shield_cfg;
  loop_end_shield_cfg.pass = RtlPassKind::kJump2;
  loop_end_shield_cfg.rpo_blocks = {
      MakeBlock(0, false,
                {
                    "(set (reg:SI 2 v0) (plus:SI (reg:SI 5 a1) (const_int 1))) "
                    "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
                    "(note NOTE_INSN_LOOP_END)",
                    "(set (reg:SI 5 a1) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                    "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 5 a1))) "
                    "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
                    "(use (reg/i:SI 2 v0))",
                    "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                },
                {}),
  };
  loop_end_shield_cfg.sideband.basic_block_live_at_start = {{0, {4, 5}}};
  const RtlControlFlowGraph lifted_loop_end = InvertDoCrossJump(loop_end_shield_cfg);
  ASSERT_EQ(lifted_loop_end.rpo_blocks.size(), 1u);
  RtlControlFlowGraph loop_end_unsynced = loop_end_shield_cfg;
  loop_end_unsynced.rpo_blocks[0].rtl_insns.clear();
  const RtlControlFlowGraph lifted_loop_end_unsynced = InvertDoCrossJump(loop_end_unsynced);
  ASSERT_EQ(lifted_loop_end_unsynced.rpo_blocks.size(), 1u);
  EXPECT_EQ(lifted_loop_end_unsynced.rpo_blocks[0].instructions,
            lifted_loop_end.rpo_blocks[0].instructions);
  const RightInverseResult loop_end_res =
      verifier_.VerifyDoCrossJumpRightInverse(loop_end_shield_cfg);
  EXPECT_TRUE(loop_end_res.matches) << loop_end_res.diff_detail;

  BrokenDoCrossJumpProvider bad_provider;
  RightInverseVerifier bad_verifier(&ctx_, &hooks_, &bad_provider);
  const RightInverseResult bad_res = bad_verifier.VerifyDoCrossJumpRightInverse(no_read_cfg);
  EXPECT_FALSE(bad_res.matches);
}

TEST_F(InvertDoCrossJumpTest, FixScratchWitnessLocalRmwBoundaryAndPrologueSaveMdStallRightInverse) {
  const CompilationProfile sched2_profile{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips2", "-mcpu=r4000"},
  };

  // 1. `SelectSched2SafeSharedPrefixLen`: `B1` defines caller-saved `$2` (`v0`) via
  // `fix_truncdfsi2`
  //    `PARALLEL` with GPR scratch clobber `$8` (`t0`, `scr_ord > dead_ord`), `B2` defines `$2` via
  //    ALU, and shared `B3` starts with 1-cycle ALU killing `$2` (`REG_DEAD (reg:SI 2 v0)`).
  //    `InvertDoCrossJump` duplicates `shared_insns[0]` back into `B1` and `B2`.
  RtlControlFlowGraph fix_cfg;
  fix_cfg.pass = RtlPassKind::kJump2;
  fix_cfg.rpo_blocks = {
      MakeBlock(0, false,
                {"(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
                 "(label_ref L0) (pc)))"},
                {2, 1}),
      MakeBlock(1, false,
                {
                    "(parallel[ (set (reg:SI 2 v0) (fix:SI (reg:DF 44 $f12))) "
                    "(clobber (reg:SI 8 t0)) (clobber (reg:DF 36 $f4)) ] ) "
                    "(expr_list:REG_DEAD (reg:DF 44 $f12) "
                    "(expr_list:REG_UNUSED (reg:SI 8 t0) "
                    "(expr_list:REG_UNUSED (reg:DF 36 $f4) (nil))))",
                    "(set (pc) (label_ref L1))",
                },
                {3}),
      MakeBlock(2, true,
                {
                    "(set (reg:SI 2 v0) (plus:SI (reg:SI 5 a1) (const_int 1))) "
                    "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
                },
                {3}),
      MakeBlock(3, true,
                {
                    "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 3))) "
                    "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                    "(set (mem:SI (reg:SI 6 a2)) (reg:SI 2 v0)) "
                    "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))",
                    "(use (reg/i:SI 2 v0))",
                    "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                },
                {}),
  };
  fix_cfg.sideband.basic_block_live_at_start = {
      {0, {4, 5, 6, 44, 45}}, {1, {6, 44, 45}}, {2, {5, 6}}, {3, {2, 6}}};
  const RtlControlFlowGraph lifted_fix = InvertDoCrossJump(fix_cfg, sched2_profile);
  ASSERT_EQ(lifted_fix.rpo_blocks.size(), 4u);
  EXPECT_GE(lifted_fix.rpo_blocks[1].instructions.size(), 3u);
  EXPECT_GE(lifted_fix.rpo_blocks[2].instructions.size(), 2u);
  const RightInverseResult fix_res = verifier_.VerifyDoCrossJumpRightInverse(fix_cfg);
  EXPECT_TRUE(fix_res.matches) << fix_res.diff_detail;

  // 2. `SelectSched2SafeSharedPrefixLen`: `conflicts_with_local_rmw` trims shared prefix when the
  //    first remaining reference to written register `$6` (`a2`) is a non-dead RMW.
  RtlControlFlowGraph rmw_cfg;
  rmw_cfg.pass = RtlPassKind::kJump2;
  rmw_cfg.rpo_blocks = {
      MakeBlock(0, false,
                {"(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
                 "(label_ref L0) (pc)))"},
                {2, 1}),
      MakeBlock(1, false,
                {
                    "(set (reg:SI 3 v1) (plus:SI (reg:SI 5 a1) (const_int 1))) "
                    "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
                    "(set (pc) (label_ref L1))",
                },
                {3}),
      MakeBlock(2, true,
                {
                    "(set (reg:SI 3 v1) (minus:SI (reg:SI 5 a1) (const_int 1))) "
                    "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
                },
                {3}),
      MakeBlock(3, true,
                {
                    "(set (reg:SI 6 a2) (plus:SI (reg:SI 3 v1) (const_int 2))) "
                    "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
                    "(set (reg:SI 6 a2) (plus:SI (reg:SI 6 a2) (reg:SI 7 a3))) "
                    "(expr_list:REG_DEAD (reg:SI 7 a3) (nil))",
                    "(set (pc) (if_then_else (eq:SI (reg:SI 6 a2) (const_int 0)) "
                    "(label_ref L2) (pc)))",
                },
                {5, 4}),
      MakeBlock(4, false, {"(set (reg/i:SI 2 v0) (reg:SI 6 a2))"}, {5}),
      MakeBlock(5, true,
                {
                    "(use (reg/i:SI 2 v0))",
                    "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                },
                {}),
  };
  rmw_cfg.sideband.basic_block_live_at_start = {{0, {2, 4, 5, 7}}, {1, {2, 5, 7}}, {2, {2, 5, 7}},
                                                {3, {2, 3, 7}},    {4, {6}},       {5, {2}}};
  const RtlControlFlowGraph lifted_rmw = InvertDoCrossJump(rmw_cfg, sched2_profile);
  ASSERT_EQ(lifted_rmw.rpo_blocks.size(), 6u);
  EXPECT_EQ(lifted_rmw.rpo_blocks[1].instructions.size(), 2u);
  const RightInverseResult rmw_res = verifier_.VerifyDoCrossJumpRightInverse(rmw_cfg);
  EXPECT_TRUE(rmw_res.matches) << rmw_res.diff_detail;

  // 3. `RestoreDeletedNoopMdOutputReloads`: entry-block prologue save store `[sp + 24] = ra`
  //    scheduled into the 3-cycle `imuldiv` stall window between `(set (reg:DI 6 a2) (reg:DI 64))`
  //    and `adddi3` restores `(set (reg:DI 64 hi) (reg:DI 6 a2))` and `REG_DEAD (reg:DI 64 hi)`.
  RtlControlFlowGraph pre_md_cfg;
  pre_md_cfg.pass = RtlPassKind::kSched2;
  pre_md_cfg.rpo_blocks = {
      MakeBlock(0, false,
                {
                    "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))",
                    "(set (reg:SI 65 lo) (reg:SI 4 a0))",
                    "(set (reg:SI 4 a0) (ashiftrt:SI (reg:SI 4 a0) (const_int 31))) "
                    "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                    "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 17 s1))",
                    "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 16 s0))",
                    "(set (reg:DI 16 s0) (reg:DI 6 a2)) (expr_list:REG_DEAD (reg:DI 6 a2) (nil))",
                    "(set (reg:SI 64 hi) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                    "(set (reg:DI 6 a2) (reg:DI 64 hi)) (expr_list:REG_DEAD (reg:DI 64 hi) (nil))",
                    "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 31 ra))",
                    "(set (reg:DI 64 hi) (reg:DI 6 a2))",
                    "(parallel[ (set (reg:DI 16 s0) (plus:DI (reg:DI 16 s0) (reg:DI 6 a2))) "
                    "(clobber (reg:SI 2 v0)) ] ) (expr_list:REG_DEAD (reg:DI 6 a2) "
                    "(expr_list:REG_DEAD (reg:DI 64 hi) "
                    "(expr_list:REG_UNUSED (reg:SI 2 v0) (nil))))",
                    "(set (reg/i:DI 2 v0) (reg:DI 16 s0)) "
                    "(expr_list:REG_DEAD (reg:DI 16 s0) (nil))",
                    "(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))",
                    "(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))",
                    "(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))",
                    "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 32)))",
                    "(use (reg/i:DI 2 v0))",
                    "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                },
                {}),
  };
  pre_md_cfg.sideband.basic_block_live_at_start = {{0, {4, 6, 7, 16, 17, 29, 31}}};
  const auto md_snap =
      hooks_.ExecuteSubfunctionBoundary(SubfunctionId::kDoCrossJump, pre_md_cfg, {},
                                        sched2_profile.optimize_level, sched2_profile.c_flags);
  const RtlControlFlowGraph lifted_md = InvertDoCrossJump(md_snap.post_state, sched2_profile);
  ASSERT_EQ(lifted_md.rpo_blocks.size(), 1u);
  bool saw_restored_md_wb = false;
  bool saw_adddi_hi_dead = false;
  for (const std::string& insn : lifted_md.rpo_blocks[0].instructions) {
    if (insn.find("(set (reg:DI 64 hi) (reg:DI 6 a2))") != std::string::npos) {
      saw_restored_md_wb = true;
    }
    if (insn.find("(plus:DI (reg:DI 16 s0) (reg:DI 6 a2))") != std::string::npos &&
        insn.find("REG_DEAD (reg:DI 64 hi)") != std::string::npos) {
      saw_adddi_hi_dead = true;
    }
  }
  EXPECT_TRUE(saw_restored_md_wb) << lifted_md.FormatSummary();
  EXPECT_TRUE(saw_adddi_hi_dead) << lifted_md.FormatSummary();
  const RightInverseResult md_res = verifier_.VerifySubfunctionBoundaryRightInverse(md_snap);
  EXPECT_TRUE(md_res.matches) << md_res.diff_detail;
}

TEST_F(InvertDoCrossJumpTest, MinimumOneCrossJumpRequiresMatchingPredEquivForSingleSharedStore) {
  const CompilationProfile o1_profile = {.optimize_level = 1,
                                         .c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  hooks_.ApplyCompilationProfile(o1_profile);

  // 1. Positive case (`jump.c:1978` `minimum = 1` + `FunctionLocalStaticSequenceId` pattern):
  //    Join block `B3` has 1 shareable store `(set (mem [s_next]) v0)` before an active
  //    `REG_EQUIV`-stopped epilogue head, and BOTH predecessors' defs of `v0` already carry
  //    matching `REG_EQUIV (mem [s_next])`. `InvertDoCrossJump` duplicates the store into both
  //    predecessors and round-trips through `do_cross_jump`.
  RtlControlFlowGraph matching_equiv_cfg;
  matching_equiv_cfg.pass = RtlPassKind::kJump2;
  matching_equiv_cfg.rpo_blocks = {
      MakeBlock(0, false,
                {"(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
                 "(label_ref L0) (pc))) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))"},
                {2, 1}),
      MakeBlock(1, false,
                {
                    "(set (reg:SI 2 v0) (const_int 1)) "
                    "(expr_list:REG_EQUIV (mem:SI (symbol_ref:SI (\"s_next\"))) (nil))",
                    "(set (pc) (label_ref L1))",
                },
                {3}),
      MakeBlock(2, true,
                {
                    "(set (reg:SI 2 v0) (plus:SI (reg:SI 5 a1) (const_int 1))) "
                    "(expr_list:REG_EQUIV (mem:SI (symbol_ref:SI (\"s_next\"))) "
                    "(expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
                },
                {3}),
      MakeBlock(3, true,
                {
                    "(set (mem:SI (symbol_ref:SI (\"s_next\"))) (reg:SI 2 v0)) "
                    "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                    "(set (reg:SI 3 v1) (mem:SI (symbol_ref:SI (\"s_inv\")))) "
                    "(expr_list:REG_EQUIV (mem:SI (symbol_ref:SI (\"s_inv\"))) (nil))",
                    "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 3 v1) (const_int 1))) "
                    "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
                    "(use (reg/i:SI 2 v0))",
                    "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                },
                {}),
  };
  matching_equiv_cfg.sideband.basic_block_live_at_start = {
      {0, {4, 5}}, {1, {}}, {2, {5}}, {3, {2}}};
  const RtlControlFlowGraph lifted_match = InvertDoCrossJump(matching_equiv_cfg, o1_profile);
  ASSERT_EQ(lifted_match.rpo_blocks.size(), 4u);
  EXPECT_EQ(lifted_match.rpo_blocks[1].instructions.size(), 3u);
  EXPECT_EQ(lifted_match.rpo_blocks[2].instructions.size(), 2u);
  const RightInverseResult match_res = verifier_.VerifyDoCrossJumpRightInverse(matching_equiv_cfg);
  EXPECT_TRUE(match_res.matches) << match_res.diff_detail;

  // 2. Negative case (`GeneralizedCrossJump*` pattern): when fallthrough predecessor `B2` lacks a
  //    matching `REG_EQUIV (mem [s_next])` on its def of `v0`, duplicating the store into `B2`
  //    would synthesize a spurious `REG_EQUIV` in `update_equiv_regs`; leave the store in `B3`.
  RtlControlFlowGraph missing_equiv_cfg = matching_equiv_cfg;
  missing_equiv_cfg.rpo_blocks[2] =
      MakeBlock(2, true,
                {
                    "(set (reg:SI 2 v0) (plus:SI (reg:SI 5 a1) (const_int 1))) "
                    "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
                },
                {3});
  const RtlControlFlowGraph lifted_miss = InvertDoCrossJump(missing_equiv_cfg, o1_profile);
  ASSERT_EQ(lifted_miss.rpo_blocks.size(), 4u);
  EXPECT_EQ(lifted_miss.rpo_blocks[1].instructions.size(), 2u);
  EXPECT_EQ(lifted_miss.rpo_blocks[2].instructions.size(), 1u);
  const RightInverseResult miss_res = verifier_.VerifyDoCrossJumpRightInverse(missing_equiv_cfg);
  EXPECT_TRUE(miss_res.matches) << miss_res.diff_detail;
}

TEST_F(InvertDoCrossJumpTest, UnCrossJumpChainedPureFallthroughStoreTailsPositiveAndNegative) {
  const CompilationProfile o2_profile = {.optimize_level = 2,
                                         .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-O2"}};
  hooks_.ApplyCompilationProfile(o2_profile);

  // Build exact 2-level chained pure fallthrough store tail with a labeled exit block:
  //   B0 -> {B8, B1} (keeps exit label alive during `jump_optimize`),
  //   B1 -> {B3, B2}; B3 -> {B5, B4};
  //   B2 (uncond jump -> B6), B4 (uncond jump -> B7), B5 (fallthrough -> B6),
  //   B6 (4-insn pure store tail, fallthrough -> B7),
  //   B7 (1-insn pure store tail, fallthrough -> B8),
  //   B8 (labeled `return_internal` `PARALLEL` exit, or uncond jump to B9 in negative case).
  auto build_cfg = [](bool uncond_jump_next, bool load_in_b2, bool tail_kills_v0) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 99)) "
                   "(label_ref L4) (pc)))"},
                  {8, 1}),
        MakeBlock(1, false,
                  {"(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
                   "(label_ref L0) (pc)))"},
                  {3, 2}),
        MakeBlock(
            2, false,
            {
                load_in_b2 ? "(set (reg:QI 2 v0) (mem:QI (symbol_ref:SI (\"g_ext\"))))"
                           : "(set (reg:QI 2 v0) (const_int 19)) "
                             "(expr_list:REG_EQUIV (mem:QI (symbol_ref:SI (\"g_c3\"))) (nil))",
                "(set (pc) (label_ref L2))",
            },
            {6}),
        MakeBlock(3, true,
                  {"(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 1)) "
                   "(label_ref L1) (pc))) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))"},
                  {5, 4}),
        MakeBlock(4, false,
                  {
                      "(set (reg:QI 2 v0) (const_int 21)) "
                      "(expr_list:REG_EQUIV (mem:QI (symbol_ref:SI (\"g_c5\"))) (nil))",
                      "(set (pc) (label_ref L3))",
                  },
                  {7}),
        MakeBlock(5, true,
                  {
                      "(set (reg:QI 2 v0) (const_int 20)) "
                      "(expr_list:REG_EQUIV (mem:QI (symbol_ref:SI (\"g_c3\"))) (nil))",
                  },
                  {6}),
        MakeBlock(6, true,
                  {
                      "(set (mem:QI (symbol_ref:SI (\"g_c3\"))) (reg:QI 2 v0)) "
                      "(expr_list:REG_DEAD (reg:QI 2 v0) (nil))",
                      "(set (reg:QI 2 v0) (const_int 22))",
                      "(set (mem:QI (symbol_ref:SI (\"g_c4\"))) (reg:QI 2 v0)) "
                      "(expr_list:REG_DEAD (reg:QI 2 v0) (nil))",
                      "(set (reg:QI 2 v0) (const_int 23))",
                  },
                  {7}),
        MakeBlock(7, true,
                  {
                      tail_kills_v0 ? "(set (mem:QI (symbol_ref:SI (\"g_c5\"))) (reg:QI 2 v0)) "
                                      "(expr_list:REG_DEAD (reg:QI 2 v0) (nil))"
                                    : "(set (mem:QI (symbol_ref:SI (\"g_c5\"))) (reg:QI 2 v0))",
                  },
                  {8}),
        MakeBlock(8, true,
                  {
                      uncond_jump_next ? "(set (pc) (label_ref L5))"
                                       : "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  uncond_jump_next ? std::vector<size_t>{9} : std::vector<size_t>{}),
    };
    cfg.sideband.basic_block_live_at_start = {
        {0, {4}}, {1, {4}}, {2, {}}, {3, {4}}, {4, {}}, {5, {}}, {6, {2}}, {7, {2}}, {8, {}},
    };
    if (uncond_jump_next) {
      cfg.rpo_blocks.push_back(
          MakeBlock(9, true, {"(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}));
      cfg.sideband.basic_block_live_at_start[9] = {};
    }
    return cfg;
  };

  // 1. Positive (`jump.c:1978, 2371-2560`, `sched.c:1488, 2428`, `mips.md:161`):
  //    both `B7` and `B6` unwind cleanly into `{B2, B4, B5}` and round-trip via `do_cross_jump`.
  const RtlControlFlowGraph pos_cfg =
      build_cfg(/*uncond_jump_next=*/false, /*load_in_b2=*/false, /*tail_kills_v0=*/true);
  const RtlControlFlowGraph lifted_pos = InvertDoCrossJump(pos_cfg, o2_profile);
  EXPECT_EQ(lifted_pos.rpo_blocks.size(), 7u) << lifted_pos.FormatSummary();
  const RightInverseResult pos_res = verifier_.VerifyDoCrossJumpRightInverse(pos_cfg);
  EXPECT_TRUE(pos_res.matches) << pos_res.diff_detail;

  // 2. Negative (unconditional jump head in `B8`): `B7` is NOT unwound because `next_b` (`B8`)
  //    starts with an unconditional jump that `jump_optimize` threads past.
  const RtlControlFlowGraph uncond_next_cfg =
      build_cfg(/*uncond_jump_next=*/true, /*load_in_b2=*/false, /*tail_kills_v0=*/true);
  const RtlControlFlowGraph lifted_uncond_next = InvertDoCrossJump(uncond_next_cfg, o2_profile);
  EXPECT_GE(lifted_uncond_next.rpo_blocks.size(), 9u) << lifted_uncond_next.FormatSummary();

  // 3. Positive (`sched2`-achievable multi-cycle load in `B2`) + Negative
  //    (`sched2`-unachievable independent tail insn hoisted into load-delay slot):
  //    `B2 + B6` is a single chain `[load v0 -> store v0 -> v0 = 22 -> ...]` that
  //    remains `kSched2`-achievable so `B6` unwinds cleanly (`7` blocks), whereas
  //    changing `B6[1]` to an independent `v1 = 22` breaks `kSched2` achievability
  //    so `B6` is NOT unwound (`8` blocks).
  const RtlControlFlowGraph load_pred_cfg =
      build_cfg(/*uncond_jump_next=*/false, /*load_in_b2=*/true, /*tail_kills_v0=*/true);
  const RtlControlFlowGraph lifted_load_pred = InvertDoCrossJump(load_pred_cfg, o2_profile);
  EXPECT_EQ(lifted_load_pred.rpo_blocks.size(), 7u) << lifted_load_pred.FormatSummary();
  const RightInverseResult load_pred_res = verifier_.VerifyDoCrossJumpRightInverse(load_pred_cfg);
  EXPECT_TRUE(load_pred_res.matches) << load_pred_res.diff_detail;

  RtlControlFlowGraph unach_load_cfg = load_pred_cfg;
  unach_load_cfg.rpo_blocks[6] =
      MakeBlock(6, true,
                {
                    "(set (mem:QI (symbol_ref:SI (\"g_c3\"))) (reg:QI 2 v0)) "
                    "(expr_list:REG_DEAD (reg:QI 2 v0) (nil))",
                    "(set (reg:QI 3 v1) (const_int 22))",
                    "(set (mem:QI (symbol_ref:SI (\"g_c4\"))) (reg:QI 3 v1)) "
                    "(expr_list:REG_DEAD (reg:QI 3 v1) (nil))",
                    "(set (reg:QI 2 v0) (const_int 23))",
                },
                {7});
  const RtlControlFlowGraph lifted_unach_load = InvertDoCrossJump(unach_load_cfg, o2_profile);
  EXPECT_EQ(lifted_unach_load.rpo_blocks.size(), 8u) << lifted_unach_load.FormatSummary();

  // 4. Negative (missing `REG_DEAD` on `B7[0]`): `B7` is NOT unwound.
  const RtlControlFlowGraph no_dead_cfg =
      build_cfg(/*uncond_jump_next=*/false, /*load_in_b2=*/false, /*tail_kills_v0=*/false);
  const RtlControlFlowGraph lifted_no_dead = InvertDoCrossJump(no_dead_cfg, o2_profile);
  EXPECT_EQ(lifted_no_dead.rpo_blocks.size(), 8u) << lifted_no_dead.FormatSummary();
}

TEST_F(InvertDoCrossJumpTest, RestoreNoopMovesConsumedDeathsRestoresSingleDeadOnPointerLoadRmw) {
  auto make_cfg = [](bool b2_has_label) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks = {
        MakeBlock(0, false, {"(set (reg:SI 3 v1) (const_int 0))"}, {1}),
        MakeBlock(1, true,
                  {
                      "(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (const_int 1)))",
                      "(set (reg:SI 2 v0) (ashift:SI (reg:SI 3 v1) (const_int 2)))",
                      "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 4 a0))) "
                      "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                      "(set (reg:SI 2 v0) (mem:SI (reg:SI 2 v0)))",
                      "(set (pc) (if_then_else (ne:SI (reg:SI 2 v0) (reg:SI 5 a1)) "
                      "(label_ref L1) (pc)))",
                  },
                  {3, 2}),
        MakeBlock(2, b2_has_label,
                  {
                      "(set (reg/i:SI 2 v0) (reg:SI 3 v1)) "
                      "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
                      "(set (pc) (label_ref L2))",
                  },
                  {5}),
        MakeBlock(3, true,
                  {
                      "(set (pc) (if_then_else (ge:SI (reg:SI 2 v0) (const_int 0)) "
                      "(label_ref L0) (pc))) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                  },
                  {1, 4}),
        MakeBlock(4, false, {"(set (reg/i:SI 2 v0) (const_int -1))"}, {5}),
        MakeBlock(5, true,
                  {
                      "(use (reg/i:SI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5}}, {1, {3, 4, 5}}, {2, {3}}, {3, {2, 3, 4, 5}}, {4, {}}, {5, {2}},
    };
    return cfg;
  };

  // Positive: label-less fallthrough `B2` setting `$v0 = $v1` restores ONE
  // `REG_DEAD (reg:SI 2 v0)` onto un-noted pointer-load self-RMW `B1[3]` and
  // does NOT duplicate `REG_DEAD 2 v0` onto `B1[2]` (`jump.c:452-458`).
  const RtlControlFlowGraph unlabelled_cfg = make_cfg(/*b2_has_label=*/false);
  const RtlControlFlowGraph lifted_pos = InvertDoCrossJump(unlabelled_cfg);
  ASSERT_EQ(lifted_pos.rpo_blocks.size(), 6u);
  EXPECT_EQ(lifted_pos.rpo_blocks[1].instructions[2],
            "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 4 a0))) "
            "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
  EXPECT_EQ(lifted_pos.rpo_blocks[1].instructions[3],
            "(set (reg:SI 2 v0) (mem:SI (reg:SI 2 v0))) "
            "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
  const RightInverseResult pos_res = verifier_.VerifyDoCrossJumpRightInverse(unlabelled_cfg);
  EXPECT_TRUE(pos_res.matches) << pos_res.diff_detail;

  // Negative: a `CODE_LABEL` before `B2` blocks `jump.c:453`, so `B1[3]` is
  // left untouched.
  const RtlControlFlowGraph labelled_cfg = make_cfg(/*b2_has_label=*/true);
  const RtlControlFlowGraph lifted_neg = InvertDoCrossJump(labelled_cfg);
  ASSERT_EQ(lifted_neg.rpo_blocks.size(), 6u);
  EXPECT_EQ(lifted_neg.rpo_blocks[1].instructions[3], "(set (reg:SI 2 v0) (mem:SI (reg:SI 2 v0)))");
}

TEST_F(InvertDoCrossJumpTest, RestoresDeletedNoopCallArgMoveAcrossFallthroughCondBranch) {
  auto make_cfg = [](bool b1_has_label, bool b2_reads_a0, bool b1_writes_a1) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 29, 31};
    std::vector<std::string> b1_insns;
    if (b1_writes_a1) {
      b1_insns.push_back(
          "(set (reg:SI 5 a1) (reg:SI 6 a2)) (expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
    }
    b1_insns.push_back(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"left_fn\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    b1_insns.push_back("(set (pc) (label_ref L1))");

    std::vector<std::string> b2_insns;
    if (b2_reads_a0) {
      b2_insns.push_back(
          "(set (reg:SI 5 a1) (plus:SI (reg:SI 4 a0) (const_int 1))) "
          "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    } else {
      b2_insns.push_back("(set (reg:SI 4 a0) (reg:SI 16 s0))");
      b2_insns.push_back(
          "(set (reg:SI 5 a1) (reg:SI 6 a2)) (expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
    }
    b2_insns.push_back(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"right_fn\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");

    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {
                      "(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (const_int 24)))",
                      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 16 s0))",
                      "(set (reg:SI 16 s0) (reg:SI 4 a0))",
                      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 31 ra))",
                      "(set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) "
                      "(label_ref L0) (pc)))",
                  },
                  {2, 1}),
        MakeBlock(1, b1_has_label, std::move(b1_insns), {3}),
        MakeBlock(2, true, std::move(b2_insns), {3}),
        MakeBlock(3, true,
                  {
                      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (const_int 4))) "
                      "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))",
                      "(use (reg/i:SI 2 v0))",
                      "(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))",
                      "(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))",
                      "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 24)))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    return cfg;
  };

  // Positive: label-less fallthrough B1 writes `$a1` before the call while B2
  // overwrites `$a0`, so `jump.c:434-465` + `reload.c:find_equiv_reg:5413-5590`
  // deleted `(set (reg:SI 4 a0) (reg:SI 16 s0))` and stripped `REG_DEAD 4` from B0.
  const RtlControlFlowGraph pos_cfg =
      make_cfg(/*b1_has_label=*/false, /*b2_reads_a0=*/false, /*b1_writes_a1=*/true);
  const RtlControlFlowGraph pos_pre = InvertDoCrossJump(pos_cfg);
  ASSERT_EQ(pos_pre.rpo_blocks.size(), 4u);
  EXPECT_EQ(pos_pre.rpo_blocks[0].instructions[2],
            "(set (reg:SI 16 s0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  ASSERT_EQ(pos_pre.rpo_blocks[1].instructions.size(), 4u);
  EXPECT_EQ(pos_pre.rpo_blocks[1].instructions[0], "(set (reg:SI 4 a0) (reg:SI 16 s0))");
  EXPECT_EQ(pos_pre.rpo_blocks[1].instructions[1],
            "(set (reg:SI 5 a1) (reg:SI 6 a2)) (expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
  const RightInverseResult pos_res = [&]() {
    RtlControlFlowGraph with_fusage = pos_cfg;
    with_fusage.rpo_blocks[1].rtl_insns[1].has_explicit_call_fusage = true;
    with_fusage.rpo_blocks[1].rtl_insns[1].call_fusage = {
        RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 5)),
        RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4)),
    };
    with_fusage.rpo_blocks[2].rtl_insns[2].has_explicit_call_fusage = true;
    with_fusage.rpo_blocks[2].rtl_insns[2].call_fusage = {
        RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 5)),
        RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4)),
    };
    return verifier_.VerifyDoCrossJumpRightInverse(with_fusage);
  }();
  EXPECT_TRUE(pos_res.matches) << pos_res.diff_detail;

  // Negative 1: a `CODE_LABEL` at B1 stops `reload.c:find_equiv_reg:5416`.
  const RtlControlFlowGraph neg_label =
      InvertDoCrossJump(make_cfg(/*b1_has_label=*/true, /*b2_reads_a0=*/false,
                                 /*b1_writes_a1=*/true));
  EXPECT_EQ(neg_label.rpo_blocks[0].instructions[2], "(set (reg:SI 16 s0) (reg:SI 4 a0))");
  EXPECT_EQ(neg_label.rpo_blocks[1].instructions.size(), 3u);

  // Negative 2: `$a0` live-in to taken branch B2 means B0's copy did not kill `$a0`.
  const RtlControlFlowGraph neg_live_taken =
      InvertDoCrossJump(make_cfg(/*b1_has_label=*/false, /*b2_reads_a0=*/true,
                                 /*b1_writes_a1=*/true));
  EXPECT_EQ(neg_live_taken.rpo_blocks[0].instructions[2], "(set (reg:SI 16 s0) (reg:SI 4 a0))");
  EXPECT_EQ(neg_live_taken.rpo_blocks[1].instructions.size(), 3u);

  // Negative 3: 0-arg call in B1 without explicit `call_fusage` or higher arg write.
  const RtlControlFlowGraph neg_zero_arg =
      InvertDoCrossJump(make_cfg(/*b1_has_label=*/false, /*b2_reads_a0=*/false,
                                 /*b1_writes_a1=*/false));
  EXPECT_EQ(neg_zero_arg.rpo_blocks[0].instructions[2], "(set (reg:SI 16 s0) (reg:SI 4 a0))");
  EXPECT_EQ(neg_zero_arg.rpo_blocks[1].instructions.size(), 2u);
}

TEST_F(InvertDoCrossJumpTest, UncrossJumpTailMoveRespectsFormerCodeLabelBarrierForRegDead) {
  // Mirrors `jump.c:434-465` (`if (noop_moves)` + line 453 `CODE_LABEL` barrier):
  // when `InvertDoCrossJump` duplicates a cross-jumped tail starting with
  // `(set (reg:SI 4 a0) (reg:SI 8 t0))` + `CALL` into `pred_b`, the copied tail
  // originally lived behind `join_b`'s `CODE_LABEL`. Scanning backward past that
  // copied-tail boundary must treat it as a `CODE_LABEL` shield and prepend a
  // compensating `(REG_DEAD a0)` onto the preceding consumer of `$a0` in `pred_b`
  // (so `jump2`'s `remove_death` consumes one note and preserves the original).
  auto count_substr = [](const std::string& haystack, std::string_view needle) {
    int count = 0;
    size_t pos = 0;
    while ((pos = haystack.find(needle, pos)) != std::string::npos) {
      ++count;
      pos += needle.size();
    }
    return count;
  };
  RtlControlFlowGraph cross_cfg;
  cross_cfg.pass = RtlPassKind::kJump2;
  cross_cfg.rpo_blocks = {
      MakeBlock(0, false,
                {
                    "(set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) "
                    "(label_ref L0) (pc)))",
                },
                {2, 1}),
      MakeBlock(1, false,
                {
                    "(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1))) "
                    "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                    "(set (pc) (label_ref L1))",
                },
                {3}),
      MakeBlock(2, true,
                {
                    "(set (reg:SI 8 t0) (plus:SI (reg:SI 6 a2) (const_int 2)))",
                },
                {3}),
      MakeBlock(3, true,
                {
                    "(set (reg:SI 4 a0) (reg:SI 8 t0)) (expr_list:REG_DEAD (reg:SI 8 t0) (nil))",
                    "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
                    "(const_int 16))) (clobber (reg:SI 31 ra)) ] )",
                    "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 5)))",
                    "(use (reg/i:SI 2 v0))",
                    "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                },
                {}),
  };
  cross_cfg.rpo_blocks[3].rtl_insns[1].has_explicit_call_fusage = true;
  cross_cfg.rpo_blocks[3].rtl_insns[1].call_fusage = {
      RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4)),
  };
  cross_cfg.sideband.basic_block_live_at_start = {
      {0, {4, 5, 6}},
      {1, {4}},
      {2, {6}},
      {3, {8}},
  };
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  const RtlControlFlowGraph lifted = InvertDoCrossJump(cross_cfg, o2_prof);
  ASSERT_GE(lifted.rpo_blocks.size(), 4u);
  // Positive: in `B1` (which received the un-cross-jumped tail), the producer
  // `(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1)))` preceding the
  // former `CODE_LABEL` boundary gets a compensating second `(REG_DEAD a0)`,
  // and replaying `jump2` (`do_cross_jump`) matches `cross_cfg` exactly.
  ASSERT_GE(lifted.rpo_blocks[1].instructions.size(), 3u) << lifted.FormatSummary();
  EXPECT_EQ(count_substr(lifted.rpo_blocks[1].instructions[0], "REG_DEAD (reg:SI 4 a0)"), 2)
      << lifted.FormatSummary();
  const RightInverseResult pos_res = verifier_.VerifyDoCrossJumpRightInverse(cross_cfg);
  EXPECT_TRUE(pos_res.matches) << pos_res.diff_detail;

  // Negative 1: without cross-jumping (a single straight-line block with no former
  // `CODE_LABEL` barrier between the read of `$a0` and `(set a0 t0)`), the
  // instruction does NOT receive a compensating second `REG_DEAD` note.
  RtlControlFlowGraph flat_cfg;
  flat_cfg.pass = RtlPassKind::kJump2;
  flat_cfg.rpo_blocks = {
      MakeBlock(0, false,
                {
                    "(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1))) "
                    "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                    "(set (reg:SI 4 a0) (reg:SI 8 t0)) (expr_list:REG_DEAD (reg:SI 8 t0) (nil))",
                    "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
                    "(const_int 16))) (clobber (reg:SI 31 ra)) ] )",
                    "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 5)))",
                    "(use (reg/i:SI 2 v0))",
                    "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                },
                {}),
  };
  flat_cfg.rpo_blocks[0].rtl_insns[2].has_explicit_call_fusage = true;
  flat_cfg.rpo_blocks[0].rtl_insns[2].call_fusage = {
      RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4)),
  };
  flat_cfg.sideband.basic_block_live_at_start = {{0, {4}}};
  const RtlControlFlowGraph lifted_flat = InvertDoCrossJump(flat_cfg, o2_prof);
  ASSERT_EQ(lifted_flat.rpo_blocks.size(), 1u);
  EXPECT_EQ(count_substr(lifted_flat.rpo_blocks[0].instructions[0], "REG_DEAD (reg:SI 4 a0)"), 1)
      << lifted_flat.FormatSummary();

  // Negative 2: an intervening `CALL_INSN` whose `call_fusage` already consumes
  // `$a0` (`flow.c:1303-1315`) absorbs `jump.c:455`'s `remove_death` scan so an
  // earlier `(REG_DEAD (reg:SI 4 a0))` in `B1` is NOT duplicated.
  RtlControlFlowGraph fusage_shield_cfg = cross_cfg;
  fusage_shield_cfg.rpo_blocks[1].instructions.insert(
      fusage_shield_cfg.rpo_blocks[1].instructions.begin() + 1,
      "(parallel[ (call (mem:SI (symbol_ref:SI (\"pre_call\"))) (const_int 16)) "
      "(clobber (reg:SI 31 ra)) ] )");
  fusage_shield_cfg.rpo_blocks[1].SyncRtlInsnsFromInstructions();
  fusage_shield_cfg.rpo_blocks[1].rtl_insns[1].has_explicit_call_fusage = true;
  fusage_shield_cfg.rpo_blocks[1].rtl_insns[1].call_fusage = {
      RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4)),
  };
  const RtlControlFlowGraph lifted_fusage = InvertDoCrossJump(fusage_shield_cfg, o2_prof);
  ASSERT_GE(lifted_fusage.rpo_blocks.size(), 4u);
  EXPECT_EQ(count_substr(lifted_fusage.rpo_blocks[1].instructions[0], "REG_DEAD (reg:SI 4 a0)"), 1)
      << lifted_fusage.FormatSummary();
}

TEST_F(InvertDoCrossJumpTest, MultiCyclePreCallOpNotUnCrossJumpedIntoMultiCyclePred) {
  CompilationProfile o2_prof;
  o2_prof.optimize_level = 2;
  o2_prof.c_flags = {"-O2", "-mcpu=r4000", "-Wa,-g"};

  // Negative (Fix 42B): under `runs_sched2`, a join block starting with a
  // multi-cycle pre-call FP op (`add.s $f12`) independent of a multi-cycle
  // predecessor's definitions must NOT be un-cross-jumped into the predecessor.
  auto make_cfg = [](bool pred_is_multicycle) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
                   "(label_ref L2) (pc)))"},
                  {2, 1}),
        MakeBlock(1, false,
                  {pred_is_multicycle
                       ? "(set (reg:SF 52 $f20) (mult:SF (reg:SF 54 $f22) (reg:SF 56 $f24)))"
                       : "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (const_int 1)))",
                   "(set (pc) (label_ref L3))"},
                  {3}),
        MakeBlock(2, true, {"(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (const_int 2)))"}, {3}),
        MakeBlock(3, true,
                  {"(set (reg:SF 44 $f12) (plus:SF (reg:SF 32 $f0) (reg:SF 34 $f2)))",
                   "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
                   "(const_int 16))) (clobber (reg:SI 31 ra)) ] )",
                   "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 16 s0)))",
                   "(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                  {}),
    };
    cfg.rpo_blocks[3].rtl_insns[1].has_explicit_call_fusage = true;
    cfg.rpo_blocks[3].rtl_insns[1].call_fusage = {
        RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSf, 44)),
    };
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 16, 32, 34, 54, 56}},
        {1, {16, 32, 34, 54, 56}},
        {2, {16, 32, 34}},
        {3, {16, 32, 34}},
    };
    return cfg;
  };

  const RtlControlFlowGraph kept =
      InvertDoCrossJump(make_cfg(/*pred_is_multicycle=*/true), o2_prof);
  ASSERT_EQ(kept.rpo_blocks.size(), 4u);
  EXPECT_EQ(kept.rpo_blocks[1].instructions.size(), 2u) << kept.FormatSummary();
  EXPECT_EQ(kept.rpo_blocks[3].instructions.size(), 5u) << kept.FormatSummary();

  // Positive: when every predecessor is single-cycle ALU, un-cross-jumping proceeds.
  const RtlControlFlowGraph uncrossed =
      InvertDoCrossJump(make_cfg(/*pred_is_multicycle=*/false), o2_prof);
  ASSERT_EQ(uncrossed.rpo_blocks.size(), 4u);
  EXPECT_GT(uncrossed.rpo_blocks[1].instructions.size(), 2u) << uncrossed.FormatSummary();
}

TEST_F(InvertDoCrossJumpTest, FpConsumerCrossJumpPrefixUnCrossJumpsAndSinksStage1GprAlu) {
  CompilationProfile o2_prof;
  o2_prof.optimize_level = 2;
  o2_prof.c_flags = {"-O2", "-mcpu=r4000", "-Wa,-g"};

  // Positive (Fix 42G): join block prefix `[addu v1, v0, 17 ; add.s $f2, $f0, $f2]`
  // kills `$f0` defined by multi-cycle `mul.s` in both predecessors, and `B2`
  // hoisted `mul.s` ahead of independent `xor v0`. Verify `InvertDoCrossJump`
  // duplicates both instructions into `B1`/`B2` and sinks `B2[0]` (`lui v0`)
  // past `[li.s $f0 ; mul.s $f0]` to right before `ori v0`.
  auto make_diamond_cfg = [](bool hoist_mul_in_b2) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    std::vector<std::string> b2_insns;
    if (hoist_mul_in_b2) {
      b2_insns = {
          "(set (reg:SI 2 v0) (const_int 324468736))",
          "(set (reg:SF 32 $f0) (const_double:SF (cc0) 0 1071644672))",
          "(set (reg:SF 32 $f0) (mult:SF (reg:SF 34 $f2) (reg:SF 32 $f0))) "
          "(expr_list:REG_DEAD (reg:SF 34 $f2) (expr_list:REG_DEAD (reg:SF 32 $f0) (nil)))",
          "(set (reg:SI 2 v0) (ior:SI (reg:SI 2 v0) (const_int 39903)))",
          "(set (reg:SF 34 $f2) (const_double:SF (cc0) 0 1072693248))",
          "(set (reg:SI 2 v0) (xor:SI (reg:SI 4 a0) (reg:SI 2 v0))) "
          "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
      };
    } else {
      b2_insns = {
          "(set (reg:SI 2 v0) (const_int 324468736))",
          "(set (reg:SI 2 v0) (ior:SI (reg:SI 2 v0) (const_int 39903)))",
          "(set (reg:SI 2 v0) (xor:SI (reg:SI 4 a0) (reg:SI 2 v0))) "
          "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
          "(set (reg:SF 32 $f0) (const_double:SF (cc0) 0 1071644672))",
          "(set (reg:SF 32 $f0) (mult:SF (reg:SF 34 $f2) (reg:SF 32 $f0))) "
          "(expr_list:REG_DEAD (reg:SF 34 $f2) (expr_list:REG_DEAD (reg:SF 32 $f0) (nil)))",
          "(set (reg:SF 34 $f2) (const_double:SF (cc0) 0 1072693248))",
      };
    }
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(set (pc) (if_then_else (ge:SI (reg:SI 4 a0) (const_int 0)) "
                   "(label_ref L2) (pc)))"},
                  {2, 1}),
        MakeBlock(
            1, false,
            {"(set (reg:SF 32 $f0) (const_double:SF (cc0) 0 1071644672))",
             "(set (reg:SI 2 v0) (neg:SI (reg:SI 4 a0))) "
             "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
             "(set (reg:SF 32 $f0) (mult:SF (reg:SF 34 $f2) (reg:SF 32 $f0))) "
             "(expr_list:REG_DEAD (reg:SF 34 $f2) (expr_list:REG_DEAD (reg:SF 32 $f0) (nil)))",
             "(set (reg:SF 34 $f2) (const_double:SF (cc0) 0 1072693248))",
             "(set (pc) (label_ref L3))"},
            {3}),
        MakeBlock(2, true, std::move(b2_insns), {3}),
        MakeBlock(3, true,
                  {"(set (reg:SI 3 v1) (plus:SI (reg:SI 2 v0) (const_int 17))) "
                   "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                   "(set (reg:SF 34 $f2) (plus:SF (reg:SF 32 $f0) (reg:SF 34 $f2))) "
                   "(expr_list:REG_DEAD (reg:SF 32 $f0) (nil))",
                   "(set (reg/i:SF 32 $f0) (reg:SF 34 $f2))", "(use (reg/i:SF 32 $f0))",
                   "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                  {}),
    };
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 34}},
        {1, {4, 34}},
        {2, {4, 34}},
        {3, {2, 32, 34}},
    };
    return cfg;
  };

  const RtlControlFlowGraph pos =
      InvertDoCrossJump(make_diamond_cfg(/*hoist_mul_in_b2=*/true), o2_prof);
  ASSERT_EQ(pos.rpo_blocks.size(), 4u);
  ASSERT_EQ(pos.rpo_blocks[2].instructions.size(), 8u) << pos.FormatSummary();
  EXPECT_NE(pos.rpo_blocks[2].instructions[0].find("const_double:SF"), std::string::npos)
      << pos.FormatSummary();
  EXPECT_NE(pos.rpo_blocks[2].instructions[2].find("(const_int 324468736)"), std::string::npos)
      << pos.FormatSummary();
  EXPECT_NE(pos.rpo_blocks[2].instructions[7].find("(plus:SF (reg:SF 32 $f0)"), std::string::npos)
      << pos.FormatSummary();

  // Negative: when neither predecessor hoisted `mul.s` ahead of an independent
  // 1-cycle integer ALU op, the prefix is not un-cross-jumped.
  const RtlControlFlowGraph neg =
      InvertDoCrossJump(make_diamond_cfg(/*hoist_mul_in_b2=*/false), o2_prof);
  ASSERT_EQ(neg.rpo_blocks.size(), 4u);
  EXPECT_EQ(neg.rpo_blocks[2].instructions.size(), 6u) << neg.FormatSummary();
}

TEST_F(InvertDoCrossJumpTest, RestoresCalleeSavedFprArgCopyIntoPostRaXferStallAndGuardsO32Gap) {
  CompilationProfile mips1_o2;
  mips1_o2.optimize_level = 2;
  mips1_o2.c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"};

  // Positive (Fix 42C + 42H-5): when an FPR->GPR arg copy (`$a2 <- $f24`) and a
  // GPR arg copy (`$a0 <- $s1`) are restored in a block with an unfilled post-`$ra`
  // `const_double -> FP arith` stall slot, `$a0 <- $s1` sits ahead of `sw $ra`
  // while `$a2 <- $f24` fills the 1-cycle `xfer` stall slot between `li.s` and
  // `mul.s`. Negative: O32 `$a1` (`reg 5`) alignment gap is NOT restored when
  // `$a2` is an 8-byte `DFmode` arg.
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kJump2;
  cfg.sideband.frame_size_bytes = 64;
  cfg.sideband.saved_gpr_regnos = {16, 17, 31};
  cfg.sideband.saved_fpr_regnos = {56};
  cfg.rpo_blocks = {
      MakeBlock(0, false,
                {
                    "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -64)))",
                    "(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:DF 56 $f24))",
                    "(set (reg:DF 56 $f24) (reg:DF 6 a2))",
                    "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 17 s1))",
                    "(set (reg:SI 17 s1) (reg:SI 4 a0))",
                    "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:SI 16 s0))",
                    "(set (reg:SI 16 s0) (reg:SI 5 a1))",
                    "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:SI 31 ra))",
                    "(set (reg:SF 32 $f0) (const_double:SF (cc0) 0 1071644672))",
                    "(set (reg:SF 32 $f0) (mult:SF (reg:SF 34 $f2) (reg:SF 32 $f0)))",
                    "(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SF 32 $f0))",
                    "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
                    "(const_int 24))) (clobber (reg:SI 31 ra)) ] )",
                    "(set (reg:DF 32 $f0) (plus:DF (reg:DF 56 $f24) (reg:DF 56 $f24)))",
                    "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 17 s1)))",
                    "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 16 s0)))",
                    "(use (reg/i:SI 2 v0))",
                    "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                },
                {}),
  };
  cfg.rpo_blocks[0].rtl_insns[11].has_explicit_call_fusage = true;
  cfg.rpo_blocks[0].rtl_insns[11].call_fusage = {
      RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4)),
      RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kDf, 6)),
  };
  cfg.sideband.basic_block_live_at_start = {{0, {4, 5, 6, 7, 34}}};

  const RtlControlFlowGraph lifted = InvertDoCrossJump(cfg, mips1_o2);
  ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
  int idx_a0 = -1;
  int idx_ra = -1;
  int idx_lis = -1;
  int idx_a2 = -1;
  int idx_muls = -1;
  bool saw_a1 = false;
  for (size_t i = 0; i < lifted.rpo_blocks[0].instructions.size(); ++i) {
    const std::string& s = lifted.rpo_blocks[0].instructions[i];
    if (s.find("(set (reg:SI 4 a0) (reg:SI 17 s1))") != std::string::npos) idx_a0 = i;
    if (s.find("(reg:SI 31 ra))") != std::string::npos && s.find("mem:SI") != std::string::npos) {
      idx_ra = i;
    }
    if (s.find("const_double:SF") != std::string::npos) idx_lis = i;
    if (s.find("(set (reg:DF 6 a2) (reg:DF 56 $f24))") != std::string::npos) idx_a2 = i;
    if (s.find("mult:SF") != std::string::npos) idx_muls = i;
    if (s.find("(set (reg:SI 5 a1) (reg:SI 16 s0))") != std::string::npos) saw_a1 = true;
  }
  EXPECT_GE(idx_a0, 0) << lifted.FormatSummary();
  EXPECT_LT(idx_a0, idx_ra) << lifted.FormatSummary();
  EXPECT_EQ(idx_a2, idx_lis + 1) << lifted.FormatSummary();
  EXPECT_EQ(idx_muls, idx_a2 + 1) << lifted.FormatSummary();
  EXPECT_FALSE(saw_a1) << lifted.FormatSummary();
}

TEST_F(InvertDoCrossJumpTest,
       RestoreNoopMovesConsumedDeathsPlacesSingleNoteOnDyingReadNotDuplicateOnEarlierInsn) {
  auto count_substr = [](const std::string& haystack, std::string_view needle) {
    int count = 0;
    size_t pos = 0;
    while ((pos = haystack.find(needle, pos)) != std::string::npos) {
      ++count;
      pos += needle.size();
    }
    return count;
  };
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000"}, {}};

  // Positive (`flow.c:1611-1614`, `jump.c:452-458`): when `$f6` dies at insn 1, is
  // reloaded from a constant at insn 2, read at insn 3, and overwritten by
  // `(set $f6 $s3)` at insn 4, `RestoreNoopMovesConsumedDeaths` attaches a
  // single `REG_DEAD $f6` to insn 3 rather than stacking duplicates on insn 1.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {
                      "(set (reg:SF 38 $f6) (const_double:SF (cc0) 0 1071644672))",
                      "(set (reg:SF 34 $f2) (mult:SF (reg:SF 44 $f12) (reg:SF 38 $f6))) "
                      "(expr_list:REG_DEAD (reg:SF 38 $f6) (nil))",
                      "(set (reg:SF 38 $f6) (const_double:SF (cc0) 0 1070596096))",
                      "(set (reg:SF 32 $f0) (mult:SF (reg:SF 44 $f12) (reg:SF 38 $f6)))",
                      "(set (reg:SF 38 $f6) (reg:SF 19 s3))",
                      "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 38 $f6)))",
                      "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 34 $f2)))",
                      "(use (reg/i:SF 32 $f0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    const RtlControlFlowGraph lifted = InvertDoCrossJump(cfg, o2_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    EXPECT_EQ(count_substr(lifted.rpo_blocks[0].instructions[1], "REG_DEAD (reg:SF 38 $f6)"), 1)
        << lifted.FormatSummary();
    EXPECT_EQ(count_substr(lifted.rpo_blocks[0].instructions[3], "REG_DEAD (reg:SF 38 $f6)"), 1)
        << lifted.FormatSummary();
  }

  // Negative: when the intervening consumer of `$f6` already carries
  // `REG_DEAD (mem:SF ...)` (a spill-slot reload consumer), it must NOT receive
  // an extra `REG_DEAD $f6` that `sched2` would duplicate as a second `MEM` death.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {
                      "(set (reg:SF 38 $f6) (const_double:SF (cc0) 0 1071644672))",
                      "(set (reg:SF 34 $f2) (mult:SF (reg:SF 44 $f12) (reg:SF 38 $f6))) "
                      "(expr_list:REG_DEAD (reg:SF 38 $f6) (nil))",
                      "(set (reg:SF 38 $f6) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 36))))",
                      "(set (reg:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 38 $f6))) "
                      "(expr_list:REG_DEAD (mem:SF (plus:SI (reg:SI 29 sp) (const_int 36))) (nil))",
                      "(set (reg:SF 38 $f6) (reg:SF 19 s3))",
                      "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 38 $f6)))",
                      "(use (reg/i:SF 32 $f0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    const RtlControlFlowGraph lifted = InvertDoCrossJump(cfg, o2_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    EXPECT_EQ(count_substr(lifted.rpo_blocks[0].instructions[3], "REG_DEAD (reg:SF 38 $f6)"), 0)
        << lifted.FormatSummary();
  }
}

TEST_F(InvertDoCrossJumpTest, CallArgGuardPreventsOverUncrossJumpingSharedCallPrefix) {
  // Mirrors `jump.c:1978` + `SelectSched2SafeSharedPrefixLen`: when a shared
  // join block starts with a call-bearing prefix (`last_call_idx > 0`) and
  // neither predecessor feeds any live MIPS ABI call-arg register surviving
  // into the call, duplicating the prefix requires every predecessor to feed
  // `shared_insns[0]` directly.
  auto make_cfg = [](bool b1_feeds_shared_first, bool b1_feeds_call_arg) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    std::vector<std::string> b1_insns;
    if (b1_feeds_call_arg) {
      b1_insns.push_back("(set (reg:SI 4 a0) (const_int 7))");
    }
    if (b1_feeds_shared_first) {
      b1_insns.push_back("(set (reg:SI 16 s0) (const_int 1))");
    } else {
      b1_insns.push_back("(set (reg:SI 17 s1) (const_int 1))");
    }
    b1_insns.push_back("(set (pc) (label_ref L1))");

    std::vector<std::string> b2_insns;
    if (b1_feeds_call_arg) {
      b2_insns.push_back("(set (reg:SI 4 a0) (const_int 8))");
    }
    b2_insns.push_back("(set (reg:SI 16 s0) (const_int 2))");
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {
                      "(set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) "
                      "(label_ref L0) (pc)))",
                  },
                  {2, 1}),
        MakeBlock(1, false, std::move(b1_insns), {3}),
        MakeBlock(2, true, std::move(b2_insns), {3}),
        MakeBlock(3, true,
                  {
                      "(set (reg:SI 5 a1) (plus:SI (reg:SI 16 s0) (const_int 3)))",
                      "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
                      "(const_int 16))) (clobber (reg:SI 31 ra)) ] )",
                      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 16 s0)))",
                      "(use (reg/i:SI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    cfg.rpo_blocks[3].rtl_insns[1].has_explicit_call_fusage = true;
    cfg.rpo_blocks[3].rtl_insns[1].call_fusage = {
        RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4)),
    };
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 16}},
        {1, {4, 16}},
        {2, {4}},
        {3, {4, 16}},
    };
    return cfg;
  };
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};

  // Positive: neither predecessor supplies a call arg and `B1` does not write
  // `$s0` read by `shared_insns[0]`, so the call-bearing prefix in `B3` is NOT
  // duplicated into `B1`/`B2`.
  {
    const RtlControlFlowGraph lifted = InvertDoCrossJump(make_cfg(/*b1_feeds_shared_first=*/false,
                                                                  /*b1_feeds_call_arg=*/false),
                                                         o1_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 4u);
    EXPECT_EQ(lifted.rpo_blocks[1].instructions.size(), 2u) << lifted.FormatSummary();
    EXPECT_EQ(lifted.rpo_blocks[2].instructions.size(), 1u) << lifted.FormatSummary();
  }

  // Negative: when both predecessors supply `$s0` directly to `shared_insns[0]`,
  // duplicating the shared prefix is allowed.
  {
    const RtlControlFlowGraph lifted = InvertDoCrossJump(make_cfg(/*b1_feeds_shared_first=*/true,
                                                                  /*b1_feeds_call_arg=*/true),
                                                         o1_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 4u);
    EXPECT_GT(lifted.rpo_blocks[1].instructions.size(), 3u) << lifted.FormatSummary();
  }
}

TEST_F(InvertDoCrossJumpTest, UnCrossJumpsChainedPureFallthroughAluTail) {
  // Mirrors `jump.c:1978, 2371-2470` (`UnCrossJumpChainedPureFallthroughStoreTails`):
  // a single-instruction pure-fallthrough non-copy ALU tail (`s1 = s1 + v0`)
  // shared by a jump predecessor (`B1`) and a fallthrough predecessor (`B2`)
  // is un-cross-jumped into `B1` at `-O1` (positive), whereas a tail block
  // containing a `CALL_INSN` is NOT treated as a pure-fallthrough ALU tail (negative).
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2", "-Wa,-g"}};
  auto make_cfg = [](bool tail_has_call) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {
                      "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
                      "(label_ref L1) (pc)))",
                  },
                  {2, 1}),
        MakeBlock(1, false,
                  {
                      "(set (reg:SI 2 v0) (plus:SI (reg:SI 5 a1) (const_int 3)))",
                      "(set (pc) (label_ref L2))",
                  },
                  {3}),
        MakeBlock(2, true,
                  {
                      "(set (reg:SI 2 v0) (xor:SI (reg:SI 5 a1) (const_int 7)))",
                  },
                  {3}),
        MakeBlock(3, true,
                  tail_has_call
                      ? std::vector<std::string>{
                            "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI "
                            "(\"helper\"))) (const_int 16))) (clobber (reg:SI 31 ra)) ] )",
                        }
                      : std::vector<std::string>{
                            "(set (reg:SI 17 s1) (plus:SI (reg:SI 17 s1) (reg:SI 2 v0))) "
                            "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                        },
                  {4}),
        MakeBlock(4, true,
                  {
                      "(set (reg/i:SI 2 v0) (reg:SI 17 s1))",
                      "(use (reg/i:SI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 17}}, {1, {5, 17}}, {2, {5, 17}}, {3, {2, 17}}, {4, {17}},
    };
    return cfg;
  };

  // Positive: pure-fallthrough ALU tail `s1 = s1 + v0` is duplicated into `B1`
  // (and `B3` is merged into its sole remaining fallthrough predecessor `B2`).
  {
    const RtlControlFlowGraph cfg = make_cfg(/*tail_has_call=*/false);
    const RtlControlFlowGraph lifted = InvertDoCrossJump(cfg, o1_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 4u) << lifted.FormatSummary();
    EXPECT_EQ(lifted.rpo_blocks[1].instructions.size(), 3u) << lifted.FormatSummary();
    EXPECT_NE(lifted.rpo_blocks[1].instructions[1].find("(set (reg:SI 17 s1) (plus:SI"),
              std::string::npos)
        << lifted.FormatSummary();
    EXPECT_EQ(lifted.rpo_blocks[1].successors, (std::vector<size_t>{3}));
  }

  // Negative: a tail containing a `CALL_INSN` is not un-cross-jumped by the
  // pure-fallthrough store/ALU tail pass.
  {
    const RtlControlFlowGraph cfg = make_cfg(/*tail_has_call=*/true);
    const RtlControlFlowGraph lifted = InvertDoCrossJump(cfg, o1_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 5u);
    EXPECT_EQ(lifted.rpo_blocks[1].instructions.size(), 2u) << lifted.FormatSummary();
    EXPECT_EQ(lifted.rpo_blocks[1].successors, (std::vector<size_t>{3}));
  }
}

TEST_F(InvertDoCrossJumpTest,
       RestoreJump2ConsumedRegDeadNotesTargetsEarlyclobberDiProdInOperandOrder) {
  // Mirrors `reload1.c:5641-6639` (`emit_reload_insns`) + `jump.c:452-458` +
  // `sched.c:2872-2906` (`attach_deaths_insn`): when `sched2` separates an
  // earlyclobber `adddi3_internal_1` (`t8 = t2 + v0`) from its output-reload
  // move `(set (reg/i:DI 2 v0) (reg:DI 24 t8))` with an intervening pure reader
  // of `v0` (`[a2+8] = v0`), `jump2` consumed `(REG_DEAD v0)` from `adddi3` (NOT
  // the intervening store), and restoring it must place `(REG_DEAD v0)` AFTER
  // `(REG_DEAD t2)` and BEFORE `(REG_UNUSED a0)`.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto make_cfg = [](bool is_earlyclobber) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    const std::string prod_insn =
        is_earlyclobber ? "(parallel[ (set (reg:DI 24 t8) (plus:DI (reg:DI 10 t2) (reg:DI 2 v0))) "
                          "(clobber (reg:SI 4 a0)) ] ) (expr_list:REG_DEAD (reg:DI 10 t2) "
                          "(expr_list:REG_UNUSED (reg:SI 4 a0) (nil)))"
                        : "(set (reg:DI 24 t8) (xor:DI (reg:DI 10 t2) (reg:DI 2 v0))) "
                          "(expr_list:REG_DEAD (reg:DI 10 t2) (nil))";
    cfg.rpo_blocks = {
        MakeBlock(
            0, /*has_label=*/false,
            {
                "(set (reg:DI 2 v0) (ior:DI (reg:DI 2 v0) (reg:DI 12 t4))) "
                "(expr_list:REG_DEAD (reg:DI 2 v0) (expr_list:REG_DEAD (reg:DI 12 t4) (nil)))",
                prod_insn,
                "(set (mem:DI (plus:SI (reg:SI 6 a2) (const_int 8))) (reg:DI 2 v0))",
                "(set (reg/i:DI 2 v0) (reg:DI 24 t8))",
                "(use (reg/i:DI 2 v0))",
            },
            {}),
    };
    cfg.sideband.basic_block_live_at_start = {{0, {2, 3, 6, 10, 11, 12, 13}}};
    return cfg;
  };

  // Positive: earlyclobber `adddi3_internal_1` receives `(REG_DEAD (reg:DI 2 v0))`
  // after `(REG_DEAD (reg:DI 10 t2))` and before `(REG_UNUSED (reg:SI 4 a0))`;
  // the intervening store receives NO `(REG_DEAD v0)`.
  {
    const RtlControlFlowGraph lifted =
        InvertDoCrossJump(make_cfg(/*is_earlyclobber=*/true), o2_prof);
    const std::string& prod_str = lifted.rpo_blocks[0].instructions[1];
    const std::string& store_str = lifted.rpo_blocks[0].instructions[2];
    const size_t t2_pos = prod_str.find("REG_DEAD (reg:DI 10 t2)");
    const size_t v0_pos = prod_str.find("REG_DEAD (reg:DI 2 v0)");
    const size_t unused_pos = prod_str.find("REG_UNUSED (reg:SI 4 a0)");
    ASSERT_NE(t2_pos, std::string::npos) << prod_str;
    ASSERT_NE(v0_pos, std::string::npos) << prod_str;
    ASSERT_NE(unused_pos, std::string::npos) << prod_str;
    EXPECT_LT(t2_pos, v0_pos) << prod_str;
    EXPECT_LT(v0_pos, unused_pos) << prod_str;
    EXPECT_EQ(store_str.find("REG_DEAD (reg:DI 2 v0)"), std::string::npos) << store_str;
  }

  // Negative: plain non-earlyclobber `xor:DI` restores `(REG_DEAD v0)` onto the
  // intervening store instead.
  {
    const RtlControlFlowGraph lifted =
        InvertDoCrossJump(make_cfg(/*is_earlyclobber=*/false), o2_prof);
    EXPECT_EQ(lifted.rpo_blocks[0].instructions[1].find("REG_DEAD (reg:DI 2 v0)"),
              std::string::npos)
        << lifted.rpo_blocks[0].instructions[1];
    EXPECT_NE(lifted.rpo_blocks[0].instructions[2].find("REG_DEAD (reg:DI 2 v0)"),
              std::string::npos)
        << lifted.rpo_blocks[0].instructions[2];
  }
}

TEST_F(InvertDoCrossJumpTest, SchedModelPreCallPrefixAndLocalAllocScratchWitness) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  // Part A (`sched_model::IsAchievable(kSched2)` + `DepGraph` pre-call check):
  // Positive: `B1`'s multi-cycle `mult:SF` produces `$f0`, which feeds the
  // join block's `add.s $f12 -> call`, so `B1 + [add.s; call]` is
  // `sched2`-achievable and the prefix is un-cross-jumped.
  // Negative: `B1`'s `mult:SF` writes independent `$f20`, so `sched_model`
  // rejects expanding `B1` and leaves `B3` intact.
  auto make_pre_call_cfg = [](bool pred_feeds_pre_call) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
                   "(label_ref L2) (pc)))"},
                  {2, 1}),
        MakeBlock(1, false,
                  {pred_feeds_pre_call
                       ? "(set (reg:SF 32 $f0) (mult:SF (reg:SF 54 $f22) (reg:SF 56 $f24)))"
                       : "(set (reg:SF 52 $f20) (mult:SF (reg:SF 54 $f22) (reg:SF 56 $f24)))",
                   "(set (pc) (label_ref L3))"},
                  {3}),
        MakeBlock(2, true, {"(set (reg:SF 32 $f0) (plus:SF (reg:SF 54 $f22) (reg:SF 56 $f24)))"},
                  {3}),
        MakeBlock(3, true,
                  {"(set (reg:SF 44 $f12) (plus:SF (reg:SF 32 $f0) (reg:SF 34 $f2)))",
                   "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
                   "(const_int 16))) (clobber (reg:SI 31 ra)) ] )",
                   "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 16 s0)))",
                   "(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                  {}),
    };
    cfg.rpo_blocks[3].rtl_insns[1].has_explicit_call_fusage = true;
    cfg.rpo_blocks[3].rtl_insns[1].call_fusage = {
        RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSf, 44)),
    };
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 16, 32, 34, 54, 56}},
        {1, {16, 32, 34, 54, 56}},
        {2, {16, 34, 54, 56}},
        {3, {16, 32, 34}},
    };
    return cfg;
  };
  {
    const RtlControlFlowGraph pos =
        InvertDoCrossJump(make_pre_call_cfg(/*pred_feeds_pre_call=*/true), o2_prof);
    ASSERT_EQ(pos.rpo_blocks.size(), 4u);
    EXPECT_GT(pos.rpo_blocks[1].instructions.size(), 2u) << pos.FormatSummary();
    EXPECT_LT(pos.rpo_blocks[3].instructions.size(), 5u) << pos.FormatSummary();
  }
  {
    const RtlControlFlowGraph neg =
        InvertDoCrossJump(make_pre_call_cfg(/*pred_feeds_pre_call=*/false), o2_prof);
    ASSERT_EQ(neg.rpo_blocks.size(), 4u);
    EXPECT_EQ(neg.rpo_blocks[1].instructions.size(), 2u) << neg.FormatSummary();
    EXPECT_EQ(neg.rpo_blocks[3].instructions.size(), 5u) << neg.FormatSummary();
  }

  // Part B (`local_alloc_model` scratch-conflict witness):
  // Positive: `B1` defines `$v0` (`reg 2`) via `fix_truncsfsi2` with higher
  // GPR scratch `$v1` (`reg 3`), and `B3[0]` kills `$v0`. Simulating
  // `local_alloc_model` proves `$v0` blocked `$v1`'s scratch allocation, so
  // `B3[0]` is un-cross-jumped into `B1`/`B2`.
  // Negative: when `B1` defines `$v1` (`reg 3`) with lower GPR scratch `$v0`
  // (`reg 2`), no higher-scratch witness exists and `B3` is NOT un-cross-jumped.
  auto make_scratch_cfg = [](bool scratch_higher_than_dest) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    const std::string dead_reg = scratch_higher_than_dest ? "(reg:SI 2 v0)" : "(reg:SI 3 v1)";
    const std::string scr_reg = scratch_higher_than_dest ? "(reg:SI 3 v1)" : "(reg:SI 2 v0)";
    const int dead_no = scratch_higher_than_dest ? 2 : 3;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
                   "(label_ref L2) (pc)))"},
                  {2, 1}),
        MakeBlock(1, false,
                  {"(parallel[ (set " + dead_reg + " (fix:SI (reg:SF 44 $f12))) (clobber " +
                       scr_reg + ") (clobber (reg:SF 32 $f0)) ] )",
                   "(set (pc) (label_ref L3))"},
                  {3}),
        MakeBlock(2, true, {"(set " + dead_reg + " (plus:SI (reg:SI 5 a1) (const_int 7)))"}, {3}),
        MakeBlock(3, true,
                  {"(set (reg:SI 8 t0) (plus:SI " + dead_reg +
                       " (const_int 1))) (expr_list:REG_DEAD " + dead_reg + " (nil))",
                   "(set (reg/i:SI 2 v0) (xor:SI (reg:SI 8 t0) (const_int 3))) "
                   "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))",
                   "(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                  {}),
    };
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 44}},
        {1, {44}},
        {2, {5}},
        {3, {dead_no}},
    };
    return cfg;
  };
  {
    const RtlControlFlowGraph pos =
        InvertDoCrossJump(make_scratch_cfg(/*scratch_higher_than_dest=*/true), o2_prof);
    ASSERT_EQ(pos.rpo_blocks.size(), 4u);
    EXPECT_EQ(pos.rpo_blocks[1].instructions.size(), 3u) << pos.FormatSummary();
    EXPECT_EQ(pos.rpo_blocks[2].instructions.size(), 2u) << pos.FormatSummary();
  }
  {
    const RtlControlFlowGraph neg =
        InvertDoCrossJump(make_scratch_cfg(/*scratch_higher_than_dest=*/false), o2_prof);
    ASSERT_EQ(neg.rpo_blocks.size(), 4u);
    EXPECT_EQ(neg.rpo_blocks[1].instructions.size(), 2u) << neg.FormatSummary();
    EXPECT_EQ(neg.rpo_blocks[2].instructions.size(), 1u) << neg.FormatSummary();
  }
}

TEST_F(InvertDoCrossJumpTest, RestoreNoopMovesConsumedDeathsStopsStrictlyAtCodeLabelNotNote) {
  // Mirrors `jump.c:434-463` (`prev_nonnote_insn` up to `CODE_LABEL`):
  // scanning backward from `(set a0 t0)` crosses `NOTE_INSN_LOOP_END` when no
  // `CODE_LABEL` intervenes (positive), but stops strictly at a `CODE_LABEL`
  // boundary (negative).
  auto count_substr = [](const std::string& haystack, std::string_view needle) {
    int count = 0;
    size_t pos = 0;
    while ((pos = haystack.find(needle, pos)) != std::string::npos) {
      ++count;
      pos += needle.size();
    }
    return count;
  };
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto make_cfg = [](bool second_block_has_label) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1))) "
                   "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                   "(note 0 0 NOTE_INSN_LOOP_END)"},
                  {1}),
        MakeBlock(1, second_block_has_label,
                  {"(set (reg:SI 4 a0) (reg:SI 8 t0)) (expr_list:REG_DEAD (reg:SI 8 t0) (nil))",
                   "(set (reg/i:SI 2 v0) (reg:SI 4 a0))", "(use (reg/i:SI 2 v0))",
                   "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                  {}),
    };
    cfg.sideband.basic_block_live_at_start = {{0, {4}}, {1, {8}}};
    return cfg;
  };

  // Positive: label-less fallthrough across `NOTE_INSN_LOOP_END` emits a
  // Phase-2-deleted `CODE_LABEL` barrier (`jump.c:664-669`) ahead of `(set a0 t0)`
  // instead of duplicating `REG_DEAD (reg:SI 4 a0)` on `B0[0]`.
  {
    const RtlControlFlowGraph pos =
        InvertDoCrossJump(make_cfg(/*second_block_has_label=*/false), o2_prof);
    ASSERT_EQ(pos.rpo_blocks.size(), 3u) << pos.FormatSummary();
    ASSERT_EQ(pos.rpo_blocks[1].instructions.size(), 1u) << pos.FormatSummary();
    EXPECT_EQ(pos.rpo_blocks[1].instructions[0], "(set (pc) (label_ref L0))");
    EXPECT_TRUE(pos.rpo_blocks[2].has_label) << pos.FormatSummary();
    EXPECT_EQ(count_substr(pos.rpo_blocks[0].instructions[0], "REG_DEAD (reg:SI 4 a0)"), 1)
        << pos.FormatSummary();
  }

  // Negative: a `CODE_LABEL` on `B1` terminates `jump.c:453`'s scan so `B0[0]`
  // retains only its single original `REG_DEAD (reg:SI 4 a0)` with no barrier split.
  {
    const RtlControlFlowGraph neg =
        InvertDoCrossJump(make_cfg(/*second_block_has_label=*/true), o2_prof);
    ASSERT_EQ(neg.rpo_blocks.size(), 2u) << neg.FormatSummary();
    EXPECT_EQ(count_substr(neg.rpo_blocks[0].instructions[0], "REG_DEAD (reg:SI 4 a0)"), 1)
        << neg.FormatSummary();
  }
}

TEST_F(InvertDoCrossJumpTest, MachineModelCallArgXferShadowAndMdOutputReloadAncestorGuard) {
  // Part A (`MachineModel::ResultReadyCost` `kXfer` shadow for `fpr_stalled_past_ra`):
  // Under `-O2 -mips1`, `mtc1` (`$f24 <- $a0`) has `ResultReadyCost == 2`.
  // Positive: when `sw $ra` immediately follows `mtc1` (distance 1 < 2), `mfc1`
  // stalls past `sw $ra` and is placed AFTER `sw $ra`.
  // Negative: when an independent ALU op fills the 1-cycle shadow before `sw $ra`
  // (distance 2 >= 2), `mfc1` is placed BEFORE `sw $ra`.
  const CompilationProfile mips1_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-Wa,-O2"}};
  auto make_xfer_shadow_cfg = [](bool insert_pad_before_ra) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.sideband.frame_size_bytes = 40;
    cfg.sideband.saved_gpr_regnos = {31};
    cfg.sideband.saved_fpr_regnos = {56};
    std::vector<std::string> insns = {
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -40)))",
        "(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:SF 56 $f24))",
        "(set (reg:SF 56 $f24) (reg:SF 4 a0))",
    };
    if (insert_pad_before_ra) {
      insns.push_back("(set (reg:SI 8 t0) (const_int 7))");
    }
    insns.push_back("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 31 ra))");
    insns.push_back(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    insns.push_back("(set (reg:SF 32 $f0) (plus:SF (reg:SF 56 $f24) (reg:SF 56 $f24)))");
    insns.push_back("(use (reg/i:SF 32 $f0))");
    insns.push_back("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    const size_t call_idx = insert_pad_before_ra ? 5u : 4u;
    cfg.rpo_blocks = {MakeBlock(0, false, std::move(insns), {})};
    cfg.rpo_blocks[0].rtl_insns[call_idx].has_explicit_call_fusage = true;
    cfg.rpo_blocks[0].rtl_insns[call_idx].call_fusage = {
        RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSf, 4)),
    };
    cfg.sideband.basic_block_live_at_start = {{0, {4}}};
    return cfg;
  };
  auto find_idx = [](const RtlBasicBlock& blk, std::string_view needle) {
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (blk.instructions[i].find(needle) != std::string::npos) {
        return static_cast<int>(i);
      }
    }
    return -1;
  };
  {
    const RtlControlFlowGraph pos =
        InvertDoCrossJump(make_xfer_shadow_cfg(/*insert_pad_before_ra=*/false), mips1_o2);
    ASSERT_EQ(pos.rpo_blocks.size(), 1u);
    const int idx_ra = find_idx(pos.rpo_blocks[0], "(reg:SI 31 ra))");
    const int idx_mfc1 = find_idx(pos.rpo_blocks[0], "(set (reg:SF 4 a0) (reg:SF 56 $f24))");
    ASSERT_GE(idx_ra, 0) << pos.FormatSummary();
    ASSERT_GE(idx_mfc1, 0) << pos.FormatSummary();
    EXPECT_GT(idx_mfc1, idx_ra) << pos.FormatSummary();
  }
  {
    const RtlControlFlowGraph neg =
        InvertDoCrossJump(make_xfer_shadow_cfg(/*insert_pad_before_ra=*/true), mips1_o2);
    ASSERT_EQ(neg.rpo_blocks.size(), 1u);
    const int idx_ra = find_idx(neg.rpo_blocks[0], "(reg:SI 31 ra))");
    const int idx_mfc1 = find_idx(neg.rpo_blocks[0], "(set (reg:SF 4 a0) (reg:SF 56 $f24))");
    ASSERT_GE(idx_ra, 0) << neg.FormatSummary();
    ASSERT_GE(idx_mfc1, 0) << neg.FormatSummary();
    EXPECT_LT(idx_mfc1, idx_ra) << neg.FormatSummary();
  }

  // Part B (`MachineModel::UnitOf(kHilo)` + `DepGraph` `HasMultiCycleDepAncestor`):
  // Positive: an independent unit-latency GPR ALU in the `kHilo` (`issue == 3`)
  // stall window triggers restoration of `(set (reg:DI 64 hi) (reg:DI 2 v0))`.
  // Negative: when that intervening ALU depends on an earlier multi-cycle `lw`,
  // `HasMultiCycleDepAncestor` blocks restoring the `MD_REGS` output reload.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto make_md_reload_cfg = [](bool taint_intervening_with_load) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    std::vector<std::string> insns;
    if (taint_intervening_with_load) {
      insns.push_back("(set (reg:SI 9 t1) (mem:SI (reg:SI 6 a2)))");
    }
    insns.push_back("(set (reg:DI 2 v0) (reg:DI 64 hi))");
    insns.push_back(taint_intervening_with_load
                        ? "(set (reg:SI 8 t0) (plus:SI (reg:SI 9 t1) (const_int 1)))"
                        : "(set (reg:SI 8 t0) (plus:SI (reg:SI 5 a1) (const_int 1)))");
    insns.push_back(
        "(set (mem:DI (reg:SI 4 a0)) (reg:DI 2 v0)) (expr_list:REG_DEAD (reg:DI 2 v0) (nil))");
    insns.push_back("(set (reg/i:SI 2 v0) (reg:SI 8 t0))");
    insns.push_back("(use (reg/i:SI 2 v0))");
    insns.push_back("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    cfg.rpo_blocks = {MakeBlock(0, false, std::move(insns), {})};
    cfg.sideband.basic_block_live_at_start = {{0, {4, 5, 6, 64, 65}}};
    return cfg;
  };
  {
    const RtlControlFlowGraph pos =
        InvertDoCrossJump(make_md_reload_cfg(/*taint_intervening_with_load=*/false), o2_prof);
    ASSERT_EQ(pos.rpo_blocks.size(), 1u);
    EXPECT_GE(find_idx(pos.rpo_blocks[0], "(set (reg:DI 64 hi) (reg:DI 2 v0))"), 0)
        << pos.FormatSummary();
  }
  {
    const RtlControlFlowGraph neg =
        InvertDoCrossJump(make_md_reload_cfg(/*taint_intervening_with_load=*/true), o2_prof);
    ASSERT_EQ(neg.rpo_blocks.size(), 1u);
    EXPECT_EQ(find_idx(neg.rpo_blocks[0], "(set (reg:DI 64 hi) (reg:DI 2 v0))"), -1)
        << neg.FormatSummary();
  }
}

TEST_F(InvertDoCrossJumpTest, ChainedFallthroughStoreTailUsesMachineModelUnitAndLatency) {
  // Mirrors `UnCrossJumpChainedPureFallthroughStoreTails` via
  // `MachineModel` (`IsUnitLatencyAluOrStore`): under `-O2`, a pure-fallthrough
  // store tail `B3 -> B4` is absorbed when predecessors contain only unit-latency
  // ALU/store ops (positive), but NOT when a predecessor has a multi-cycle `kLoad`
  // or a `kHilo` (`issue == 3`) instruction (negatives).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto make_cfg = [](std::string b1_def_insn) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
                   "(label_ref L1) (pc)))"},
                  {2, 1}),
        MakeBlock(1, false, {std::move(b1_def_insn), "(set (pc) (label_ref L2))"}, {3}),
        MakeBlock(2, true, {"(set (reg:SI 2 v0) (xor:SI (reg:SI 5 a1) (const_int 7)))"}, {3}),
        MakeBlock(3, true,
                  {"(set (mem:SI (reg:SI 6 a2)) (reg:SI 2 v0)) "
                   "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))"},
                  {4}),
        MakeBlock(4, true,
                  {"(set (reg/i:SI 2 v0) (reg:SI 5 a1))", "(use (reg/i:SI 2 v0))",
                   "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                  {}),
    };
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 6, 64, 65}}, {1, {5, 6, 64, 65}}, {2, {5, 6}}, {3, {2, 5, 6}}, {4, {5}},
    };
    return cfg;
  };

  // Positive: unit-latency GPR ALU in both predecessors -> `B3` absorbed.
  {
    const RtlControlFlowGraph pos = InvertDoCrossJump(
        make_cfg("(set (reg:SI 2 v0) (plus:SI (reg:SI 5 a1) (const_int 3)))"), o2_prof);
    ASSERT_EQ(pos.rpo_blocks.size(), 4u) << pos.FormatSummary();
    EXPECT_EQ(pos.rpo_blocks[1].instructions.size(), 3u) << pos.FormatSummary();
  }

  // Negative 1: multi-cycle `kLoad` (`ResultReadyCost > 1`) in `B1` with an
  // independent second insn in `B3` that `sched2` would hoist into the load-delay
  // slot (breaking `IsExpandedPredSched2Achievable`) -> `B3` kept.
  {
    RtlControlFlowGraph cfg = make_cfg("(set (reg:SI 2 v0) (mem:SI (reg:SI 5 a1)))");
    cfg.rpo_blocks[3] = MakeBlock(3, true,
                                  {
                                      "(set (mem:SI (reg:SI 6 a2)) (reg:SI 2 v0)) "
                                      "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                                      "(set (reg:SI 3 v1) (const_int 9))",
                                      "(set (mem:SI (plus:SI (reg:SI 6 a2) (const_int 4))) "
                                      "(reg:SI 3 v1)) (expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
                                  },
                                  {4});
    const RtlControlFlowGraph neg_load = InvertDoCrossJump(cfg, o2_prof);
    ASSERT_EQ(neg_load.rpo_blocks.size(), 5u) << neg_load.FormatSummary();
  }

  // Negative 2: `kHilo` (`UnitOf.issue == 3`) in `B1` with the same independent
  // second insn in `B3` -> `B3` kept.
  {
    RtlControlFlowGraph cfg = make_cfg("(set (reg:SI 2 v0) (reg:SI 64 hi))");
    cfg.rpo_blocks[3] = MakeBlock(3, true,
                                  {
                                      "(set (mem:SI (reg:SI 6 a2)) (reg:SI 2 v0)) "
                                      "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                                      "(set (reg:SI 3 v1) (const_int 9))",
                                      "(set (mem:SI (plus:SI (reg:SI 6 a2) (const_int 4))) "
                                      "(reg:SI 3 v1)) (expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
                                  },
                                  {4});
    const RtlControlFlowGraph neg_hilo = InvertDoCrossJump(cfg, o2_prof);
    ASSERT_EQ(neg_hilo.rpo_blocks.size(), 5u) << neg_hilo.FormatSummary();
  }

  // Positive 2 (`core/rtl_sexpr_utils.cc:1071` + `gcc_harness/gcc_context.cc:3032-3065`):
  // canonical `kJump2` CFGs with `has_label == false` on all blocks must derive
  // `block_has_label` from incoming non-fallthrough jump edges so `B4` is still
  // absorbed (positive), whereas a purely sequential chain with no incoming jump
  // edges leaves `B1` unabsorbed (negative).
  {
    RtlControlFlowGraph unlabeled_cfg;
    unlabeled_cfg.pass = RtlPassKind::kJump2;
    unlabeled_cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(set (pc) (if_then_else (lt:SI (reg:SI 4 a0) (const_int 0)) "
                   "(label_ref L3) (pc)))"},
                  {5, 1}),
        MakeBlock(1, false,
                  {"(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
                   "(label_ref L1) (pc)))"},
                  {3, 2}),
        MakeBlock(2, false,
                  {"(set (reg:SI 2 v0) (plus:SI (reg:SI 5 a1) (const_int 3)))",
                   "(set (pc) (label_ref L2))"},
                  {4}),
        MakeBlock(3, false, {"(set (reg:SI 2 v0) (xor:SI (reg:SI 5 a1) (const_int 7)))"}, {4}),
        MakeBlock(4, false,
                  {"(set (mem:SI (reg:SI 6 a2)) (reg:SI 2 v0)) "
                   "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))"},
                  {5}),
        MakeBlock(5, false,
                  {"(set (reg/i:SI 2 v0) (reg:SI 5 a1))", "(use (reg/i:SI 2 v0))",
                   "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                  {}),
    };
    unlabeled_cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 6}}, {1, {4, 5, 6}}, {2, {5, 6}}, {3, {5, 6}}, {4, {2, 5, 6}}, {5, {5}},
    };
    const RtlControlFlowGraph pos_unlabeled = InvertDoCrossJump(unlabeled_cfg, o2_prof);
    ASSERT_EQ(pos_unlabeled.rpo_blocks.size(), 5u) << pos_unlabeled.FormatSummary();
    EXPECT_EQ(pos_unlabeled.rpo_blocks[2].instructions.size(), 3u) << pos_unlabeled.FormatSummary();
  }
  {
    RtlControlFlowGraph fallthrough_only;
    fallthrough_only.pass = RtlPassKind::kJump2;
    fallthrough_only.rpo_blocks = {
        MakeBlock(0, false, {"(set (reg:SI 2 v0) (plus:SI (reg:SI 5 a1) (const_int 3)))"}, {1}),
        MakeBlock(1, false,
                  {"(set (mem:SI (reg:SI 6 a2)) (reg:SI 2 v0)) "
                   "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))"},
                  {2}),
        MakeBlock(2, false,
                  {"(set (reg/i:SI 2 v0) (reg:SI 5 a1))", "(use (reg/i:SI 2 v0))",
                   "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                  {}),
    };
    fallthrough_only.sideband.basic_block_live_at_start = {{0, {5, 6}}, {1, {2, 5, 6}}, {2, {5}}};
    const RtlControlFlowGraph neg_ft = InvertDoCrossJump(fallthrough_only, o2_prof);
    ASSERT_GE(neg_ft.rpo_blocks.size(), 3u) << neg_ft.FormatSummary();
    EXPECT_EQ(neg_ft.rpo_blocks[0].instructions.size(), 1u) << neg_ft.FormatSummary();
    EXPECT_EQ(neg_ft.rpo_blocks[1].instructions.size(), 1u) << neg_ft.FormatSummary();
  }
}

TEST_F(InvertDoCrossJumpTest, PreservesSurvivingRegDeadAndRepeatedEquivMoveAcrossDeletedLabel) {
  // Mirrors `jump.c:427-463`, `jump.c:466-496`, `jump.c:664-669`,
  // `rtlanal.c:1229-1248`, and `combine.c:10355-10367`:
  // when Phase 2 of `jump2` deletes a `CODE_LABEL` (via jump-to-next-insn,
  // branch-around-jump, dead-block deletion, or `do_cross_jump`) after Phase 1
  // already scanned up to that label, `post_jump2` can retain either:
  //   (1) an earlier surviving `REG_DEAD` note overlapping `dreg` before
  //       `(set dreg sreg)` with no intervening `CODE_LABEL` (intra-block or
  //       across a label-less fallthrough block) -> protected by restoring the
  //       Phase-2-deleted `CODE_LABEL` barrier (zero duplicate `REG_DEAD`), or
  //   (2) an earlier equivalent `(set dreg sreg)` before a second
  //       `(set dreg sreg)` with no intervening `CODE_LABEL` -> protected by a
  //       jump-to-next-insn `CODE_LABEL` barrier that Phase 2 deletes.
  // Ordinary blocks without surviving conflicts stay unsplit; dying reads
  // before `(set dreg sreg)` restore a single `REG_DEAD dreg` (`jump.c:452-458`)
  // while non-move overwrites leave notes untouched.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto count_reg_dead = [](const std::string& insn_str, int regno) -> int {
    auto parsed = ParsePatternAndNotes(insn_str);
    if (!parsed.ok()) {
      return 0;
    }
    int count = 0;
    for (const RtlRegNote& n : parsed->reg_notes) {
      if (n.kind == RtlMachineMode::kRegDead && n.datum.IsHardReg() && n.datum.RegNo() == regno) {
        ++count;
      }
    }
    return count;
  };

  // Positive 1: intra-block surviving `REG_DEAD $a1` separated by an
  // intervening instruction from `(set $a1 $t0)` after Phase 2 deleted a label.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {
                      "(set (reg:SI 8 t0) (plus:SI (reg:SI 5 a1) (const_int 3))) "
                      "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
                      "(set (reg:SI 9 t1) (const_int 7))",
                      "(set (reg:SI 5 a1) (reg:SI 8 t0))",
                      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 5 a1) (reg:SI 9 t1)))",
                      "(use (reg/i:SI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    cfg.sideband.basic_block_live_at_start = {{0, {5}}};
    const RtlControlFlowGraph lifted = InvertDoCrossJump(cfg, o2_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 2u) << lifted.FormatSummary();
    EXPECT_TRUE(lifted.rpo_blocks[1].has_label) << lifted.FormatSummary();
    EXPECT_EQ(count_reg_dead(lifted.rpo_blocks[0].instructions[0], 5), 1) << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyJump2CrossJumpStageRightInverse(cfg, lifted);
    EXPECT_TRUE(res.matches) << res.diff_detail << "\nlifted:\n" << lifted.FormatSummary();
  }

  // Positive 2: cross-fallthrough-block surviving `REG_DEAD $a2` in `B0`
  // followed by `(set $a2 $t0)` in label-less fallthrough `B1`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {
                      "(set (reg:SI 8 t0) (plus:SI (reg:SI 6 a2) (const_int 1))) "
                      "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))",
                      "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
                      "(label_ref L0) (pc)))",
                  },
                  {2, 1}),
        MakeBlock(1, false,
                  {
                      "(set (reg:SI 6 a2) (reg:SI 8 t0))",
                      "(set (reg/i:SI 2 v0) (reg:SI 6 a2))",
                      "(set (pc) (label_ref L1))",
                  },
                  {3}),
        MakeBlock(2, true, {"(set (reg/i:SI 2 v0) (reg:SI 8 t0))"}, {3}),
        MakeBlock(3, true,
                  {"(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
    };
    cfg.sideband.basic_block_live_at_start = {{0, {4, 6}}, {1, {8}}, {2, {8}}, {3, {2}}};
    const RtlControlFlowGraph lifted = InvertDoCrossJump(cfg, o2_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 5u) << lifted.FormatSummary();
    EXPECT_TRUE(lifted.rpo_blocks[2].has_label) << lifted.FormatSummary();
    EXPECT_EQ(count_reg_dead(lifted.rpo_blocks[0].instructions[0], 6), 1) << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyJump2CrossJumpStageRightInverse(cfg, lifted);
    EXPECT_TRUE(res.matches) << res.diff_detail << "\nlifted:\n" << lifted.FormatSummary();
  }

  // Positive 3: repeated equivalent reg-to-reg move `(set $a2 $t0)` surviving
  // after label deletion (`jump.c:437-463`).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {
                      "(set (reg:SI 6 a2) (reg:SI 8 t0))",
                      "(set (reg:SI 6 a2) (reg:SI 8 t0))",
                      "(set (reg/i:SI 2 v0) (reg:SI 6 a2))",
                      "(use (reg/i:SI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    cfg.sideband.basic_block_live_at_start = {{0, {8}}};
    const RtlControlFlowGraph lifted = InvertDoCrossJump(cfg, o2_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 2u) << lifted.FormatSummary();
    EXPECT_TRUE(lifted.rpo_blocks[1].has_label) << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyJump2CrossJumpStageRightInverse(cfg, lifted);
    EXPECT_TRUE(res.matches) << res.diff_detail << "\nlifted:\n" << lifted.FormatSummary();
  }

  // Positive 4 (straight-line `jump.c:452-458` consumed death restoration):
  // dying read of `$a1` before `(set $a1 $t0)` stays unsplit (`1` block) and
  // restores the single `REG_DEAD $a1` stripped by `jump2`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {
                      "(set (reg:SI 8 t0) (plus:SI (reg:SI 5 a1) (const_int 3)))",
                      "(set (reg:SI 5 a1) (reg:SI 8 t0))",
                      "(set (reg/i:SI 2 v0) (reg:SI 5 a1))",
                      "(use (reg/i:SI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    cfg.sideband.basic_block_live_at_start = {{0, {5}}};
    const RtlControlFlowGraph lifted = InvertDoCrossJump(cfg, o2_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u) << lifted.FormatSummary();
    EXPECT_EQ(count_reg_dead(lifted.rpo_blocks[0].instructions[0], 5), 1) << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyJump2CrossJumpStageRightInverse(cfg, lifted);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Negative: non-move overwrite `(set $a1 (const_int 9))` stays unsplit (`1`
  // block) with zero spurious `REG_DEAD` notes.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {
                      "(set (reg:SI 8 t0) (plus:SI (reg:SI 5 a1) (const_int 3)))",
                      "(set (reg:SI 5 a1) (const_int 9))",
                      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 5 a1)))",
                      "(use (reg/i:SI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    cfg.sideband.basic_block_live_at_start = {{0, {5}}};
    const RtlControlFlowGraph lifted = InvertDoCrossJump(cfg, o2_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u) << lifted.FormatSummary();
    EXPECT_EQ(count_reg_dead(lifted.rpo_blocks[0].instructions[0], 5), 0) << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyJump2CrossJumpStageRightInverse(cfg, lifted);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST_F(InvertDoCrossJumpTest, UnCrossJumpsJoinPrefixForSurvivingRegDeadBeforeRegMove) {
  // Mirrors `jump.c:452-458` + `jump.c:2537-2582` (`do_cross_jump`):
  // when a multi-predecessor labeled join block starts with an instruction
  // carrying a surviving `REG_DEAD dreg` ahead of `(set dreg sreg)` inside the
  // same join block, `do_cross_jump` merged the prefix AFTER Phase 1 ran.
  // `InvertDoCrossJump` must un-cross-jump that prefix into each predecessor so
  // the join `CODE_LABEL` shields the surviving `REG_DEAD` without duplicating
  // notes. Conversely, when the join's `REG_DEAD` does not overlap `dreg`, the
  // join block must stay intact.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto make_diamond = [](const std::string& join_head) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {
                      "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
                      "(label_ref L0) (pc)))",
                  },
                  {2, 1}),
        MakeBlock(1, false,
                  {
                      "(set (reg:SI 9 t1) (plus:SI (reg:SI 4 a0) (const_int 1)))",
                      "(set (reg:SI 10 t2) (plus:SI (reg:SI 4 a0) (const_int 2)))",
                      "(set (reg:SI 9 t1) (xor:SI (reg:SI 9 t1) (reg:SI 10 t2)))",
                      "(set (pc) (label_ref L1))",
                  },
                  {3}),
        MakeBlock(2, true,
                  {
                      "(set (reg:SI 9 t1) (plus:SI (reg:SI 4 a0) (const_int 5)))",
                      "(set (reg:SI 10 t2) (plus:SI (reg:SI 4 a0) (const_int 6)))",
                      "(set (reg:SI 9 t1) (ior:SI (reg:SI 9 t1) (reg:SI 10 t2)))",
                  },
                  {3}),
        MakeBlock(3, true,
                  {
                      join_head,
                      "(set (reg:SI 5 a1) (reg:SI 8 t0))",
                      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 5 a1) (reg:SI 9 t1)))",
                      "(use (reg/i:SI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 6}}, {1, {4, 5, 6}}, {2, {4, 5, 6}}, {3, {5, 6, 9}}};
    return cfg;
  };

  // Positive: join head carries surviving `REG_DEAD $a1` ahead of `(set $a1 $t0)`.
  {
    const RtlControlFlowGraph cfg = make_diamond(
        "(set (reg:SI 8 t0) (plus:SI (reg:SI 5 a1) (const_int 3))) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    const RtlControlFlowGraph lifted = InvertDoCrossJump(cfg, o2_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 4u) << lifted.FormatSummary();
    EXPECT_EQ(lifted.rpo_blocks[3].instructions[0], "(set (reg:SI 5 a1) (reg:SI 8 t0))")
        << lifted.FormatSummary();
    EXPECT_GE(lifted.rpo_blocks[1].instructions.size(), 5u) << lifted.FormatSummary();
    EXPECT_GE(lifted.rpo_blocks[2].instructions.size(), 4u) << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyJump2CrossJumpStageRightInverse(cfg, lifted);
    EXPECT_TRUE(res.matches) << res.diff_detail << "\nlifted:\n" << lifted.FormatSummary();
  }

  // Negative: join head carries `REG_DEAD $a2` (disjoint from `$a1`) -> join stays intact.
  {
    const RtlControlFlowGraph cfg = make_diamond(
        "(set (reg:SI 8 t0) (plus:SI (reg:SI 6 a2) (const_int 3))) "
        "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
    const RtlControlFlowGraph lifted = InvertDoCrossJump(cfg, o2_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 4u) << lifted.FormatSummary();
    EXPECT_EQ(lifted.rpo_blocks[3].instructions.size(), 4u) << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyJump2CrossJumpStageRightInverse(cfg, lifted);
    EXPECT_TRUE(res.matches) << res.diff_detail << "\nlifted:\n" << lifted.FormatSummary();
  }
}

TEST_F(InvertDoCrossJumpTest, RestoreJump2ConsumedDeathsWithCrossBankReloadPrologueAndSpillGuards) {
  // Mirrors `jump.c:427-463`, `flow.c:62-66`, `reload1.c:3445-3506`,
  // `reload1.c:5641-6639`, `sched.c:2083-2093`, `toplev.c:3096-3103`, and
  // `function.c:5516-5537`:
  // verifies both positive redirection of `jump2`-consumed `REG_DEAD` onto an
  // FP consumer of a cross-bank `mtc1` reload, and negative suppression on
  // reload-synthesized `mfc1`/`mtc1`/spill-`const_double`/reload-split-RMW/
  // output-reload-spill-store and Block-0 prologue-save instructions.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto has_reg_dead = [](const std::string& insn_str, int regno) -> bool {
    auto parsed = ParsePatternAndNotes(insn_str);
    if (!parsed.ok()) {
      return false;
    }
    return std::any_of(parsed->reg_notes.begin(), parsed->reg_notes.end(),
                       [&](const RtlRegNote& n) {
                         return n.kind == RtlMachineMode::kRegDead && n.datum.IsHardReg() &&
                                n.datum.RegNo() == regno;
                       });
  };

  // Positive: `mtc1 $a3 -> $f4` feeding `sub.s $f0, $f0, $f4` before `mfc1 $a3, $f2`
  // redirects restored `REG_DEAD $a3` onto `sub.s` (not `mtc1`).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {
                      "(set (reg:SF 36 $f4) (reg:SF 7 a3))",
                      "(set (reg:SF 32 $f0) (minus:SF (reg:SF 32 $f0) (reg:SF 36 $f4)))",
                      "(set (reg:SF 7 a3) (reg:SF 34 $f2))",
                      "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 34 $f2)))",
                      "(use (reg/i:SF 32 $f0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    cfg.sideband.basic_block_live_at_start = {{0, {7, 32, 34}}};
    const RtlControlFlowGraph lifted = InvertDoCrossJump(cfg, o2_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    EXPECT_FALSE(has_reg_dead(lifted.rpo_blocks[0].instructions[0], 7)) << lifted.FormatSummary();
    EXPECT_TRUE(has_reg_dead(lifted.rpo_blocks[0].instructions[1], 7)) << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyJump2CrossJumpStageRightInverse(cfg, lifted);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Negative 1: `mfc1` output reload (`IsCrossBankFprOutputReloadMove`) does
  // NOT receive `REG_DEAD $f4` when `$f4` is later overwritten by a move.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {
                      "(set (reg:SF 36 $f4) (plus:SF (reg:SF 34 $f2) (reg:SF 32 $f0)))",
                      "(set (reg:SF 7 a3) (reg:SF 36 $f4))",
                      "(set (reg:SF 36 $f4) (reg:SF 44 $f12))",
                      "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 36 $f4)))",
                      "(use (reg/i:SF 32 $f0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    cfg.sideband.basic_block_live_at_start = {{0, {32, 34, 44}}};
    const RtlControlFlowGraph lifted = InvertDoCrossJump(cfg, o2_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    EXPECT_FALSE(has_reg_dead(lifted.rpo_blocks[0].instructions[1], 36)) << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyJump2CrossJumpStageRightInverse(cfg, lifted);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Negative 2: reload-split GPR FP RMW (`mtc1 s2 -> $f6`, `add.s $f6`, `mfc1 s2 <- $f6`)
  // and proven FP spill `const_double` in the same block do NOT get `REG_DEAD`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {
                      "(set (reg:SF 38 $f6) (const_double:SF (cc0) 0 1071644672))",
                      "(set (reg:SF 34 $f2) (mult:SF (reg:SF 32 $f0) (reg:SF 38 $f6)))",
                      "(set (reg:SF 38 $f6) (reg:SF 18 s2))",
                      "(set (reg:SF 38 $f6) (plus:SF (reg:SF 38 $f6) (reg:SF 34 $f2)))",
                      "(set (reg:SF 18 s2) (reg:SF 38 $f6))",
                      "(set (reg/i:SF 32 $f0) (reg:SF 38 $f6))",
                      "(use (reg/i:SF 32 $f0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    cfg.sideband.basic_block_live_at_start = {{0, {18, 32}}};
    const RtlControlFlowGraph lifted = InvertDoCrossJump(cfg, o2_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    EXPECT_FALSE(has_reg_dead(lifted.rpo_blocks[0].instructions[1], 38)) << lifted.FormatSummary();
    EXPECT_FALSE(has_reg_dead(lifted.rpo_blocks[0].instructions[2], 18)) << lifted.FormatSummary();
    EXPECT_FALSE(has_reg_dead(lifted.rpo_blocks[0].instructions[3], 18)) << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyJump2CrossJumpStageRightInverse(cfg, lifted);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Negative 3: Block 0 prologue save (`sw s1, 16($sp)`) and proven output-reload
  // spill store (`s.s $f10, 52($sp)`) do NOT receive `REG_DEAD`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {
                      "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -64)))",
                      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 17 s1))",
                      "(set (reg:SI 17 s1) (reg:SI 4 a0))",
                      "(set (reg:SF 42 $f10) (mult:SF (reg:SF 32 $f0) (reg:SF 34 $f2)))",
                      "(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 52))) (reg:SF 42 $f10))",
                      "(set (reg:SF 42 $f10) (reg:SF 32 $f0))",
                      "(set (reg:SF 36 $f4) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 52))))",
                      "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 42 $f10) (reg:SF 36 $f4))) "
                      "(expr_list:REG_DEAD (mem:SF (plus:SI (reg:SI 29 sp) (const_int 52))) (nil))",
                      "(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))",
                      "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 64)))",
                      "(use (reg/i:SF 32 $f0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    cfg.sideband.basic_block_live_at_start = {{0, {4, 17, 29, 32, 34}}};
    const RtlControlFlowGraph lifted = InvertDoCrossJump(cfg, o2_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    EXPECT_FALSE(has_reg_dead(lifted.rpo_blocks[0].instructions[1], 17)) << lifted.FormatSummary();
    EXPECT_FALSE(has_reg_dead(lifted.rpo_blocks[0].instructions[4], 42)) << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyJump2CrossJumpStageRightInverse(cfg, lifted);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST_F(InvertDoCrossJumpTest, ExplicitCallFusageParallelOutputReloadAndSpillScratchGuard) {
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2", "-Wa,-g"}};
  auto has_dead = [](const std::string& insn, std::string_view reg_text) {
    return insn.find(std::string("REG_DEAD ") + std::string(reg_text)) != std::string::npos;
  };

  // Part A (`flow.c:1593-1604` `has_explicit_call_fusage`): when `CALL_INSN`
  // has explicit `call_fusage` using only `$f12`, `$a0` set earlier must NOT
  // poison `call_arg_dead_regnos`, so `(set a0 s0)` restores `REG_DEAD a0`
  // onto the preceding reader of `$a0` (positive). When `call_fusage`
  // explicitly uses `$a0` (negative), the call absorbs it instead.
  auto make_fusage_cfg = [](bool fusage_uses_a0) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {
                      "(set (reg:SI 4 a0) (const_int 7))",
                      "(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1)))",
                      "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
                      "(const_int 16))) (clobber (reg:SI 31 ra)) ] )",
                      "(set (reg:SI 4 a0) (reg:SI 16 s0))",
                      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 4 a0)))",
                      "(use (reg/i:SI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    cfg.rpo_blocks[0].rtl_insns[2].has_explicit_call_fusage = true;
    cfg.rpo_blocks[0].rtl_insns[2].call_fusage = {
        RtlExpr::MakeUse(RtlExpr::MakeReg(
            fusage_uses_a0 ? RtlMachineMode::kSi : RtlMachineMode::kDf, fusage_uses_a0 ? 4 : 44)),
    };
    cfg.sideband.basic_block_live_at_start = {{0, {16, 44, 45}}};
    return cfg;
  };
  {
    const RtlControlFlowGraph pos =
        InvertDoCrossJump(make_fusage_cfg(/*fusage_uses_a0=*/false), o1_prof);
    EXPECT_TRUE(has_dead(pos.rpo_blocks[0].instructions[1], "(reg:SI 4 a0)"))
        << pos.FormatSummary();
    const RtlControlFlowGraph neg =
        InvertDoCrossJump(make_fusage_cfg(/*fusage_uses_a0=*/true), o1_prof);
    EXPECT_FALSE(has_dead(neg.rpo_blocks[0].instructions[1], "(reg:SI 4 a0)"))
        << neg.FormatSummary();
  }

  // Part B (`reload1.c:5276-5356, 5641-6639`): `PARALLEL` `divmodsi4` output
  // reload store (`sw t1, 28($sp)`) and reload-inherited output-spill consumer
  // (`s.d $f4, 40($sp)` -> `add.d $f12, $f4, $f6`) must NOT receive spurious
  // `REG_DEAD` from a later register overwrite (positive), whereas removing the
  // preceding `PARALLEL` def / spill store restores `REG_DEAD` (negative).
  auto make_spill_cfg = [](bool has_reload_producers) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.sideband.saved_fpr_regnos = {52, 54, 56, 58, 60, 62};
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {
                      "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -64)))",
                      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:SI 31 ra))",
                      has_reload_producers
                          ? "(parallel[ (set (reg:SI 22 s6) (div:SI (reg:SI 22 s6) (reg:SI 2 v0))) "
                            "(set (reg:SI 9 t1) (mod:SI (reg:SI 22 s6) (reg:SI 2 v0))) "
                            "(clobber (reg:SI 65 lo)) (clobber (reg:SI 64 hi)) "
                            "(clobber (reg:SI 66 accum)) ] )"
                          : "(set (reg:SI 22 s6) (plus:SI (reg:SI 22 s6) (reg:SI 2 v0)))",
                      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 9 t1))",
                      "(set (reg:SI 9 t1) (reg:SI 16 s0))",
                      "(set (reg:DF 36 $f4) (mem/u:DF (plus:SI (reg:SI 5 a1) (const_int 16))))",
                      has_reload_producers
                          ? "(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:DF 36 $f4))"
                          : "(set (reg:DF 40 $f8) (plus:DF (reg:DF 38 $f6) (reg:DF 38 $f6)))",
                      "(set (reg:DF 44 $f12) (plus:DF (reg:DF 36 $f4) (reg:DF 38 $f6)))",
                      "(set (reg:DF 36 $f4) (reg:DF 52 $f20))",
                      "(set (reg:SI 10 t2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28)))) "
                      "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (nil))",
                      "(set (reg:DF 40 $f8) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 32)))) "
                      "(expr_list:REG_DEAD (mem:DF (plus:SI (reg:SI 29 sp) (const_int 32))) (nil))",
                      "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 44 $f12) (reg:DF 40 $f8)))",
                      "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 32 $f0) (reg:DF 36 $f4)))",
                      "(use (reg/i:DF 32 $f0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    cfg.sideband.basic_block_live_at_start = {{0, {2, 5, 9, 16, 22, 29, 31, 38, 39, 52, 53}}};
    return cfg;
  };
  {
    const RtlControlFlowGraph pos =
        InvertDoCrossJump(make_spill_cfg(/*has_reload_producers=*/true), o1_prof);
    EXPECT_FALSE(has_dead(pos.rpo_blocks[0].instructions[3], "(reg:SI 9 t1)"))
        << pos.FormatSummary();
    EXPECT_FALSE(has_dead(pos.rpo_blocks[0].instructions[7], "(reg:DF 36 $f4)"))
        << pos.FormatSummary();

    const RtlControlFlowGraph neg =
        InvertDoCrossJump(make_spill_cfg(/*has_reload_producers=*/false), o1_prof);
    EXPECT_TRUE(has_dead(neg.rpo_blocks[0].instructions[3], "(reg:SI 9 t1)"))
        << neg.FormatSummary();
    EXPECT_TRUE(has_dead(neg.rpo_blocks[0].instructions[7], "(reg:DF 36 $f4)"))
        << neg.FormatSummary();
  }
}

TEST_F(InvertDoCrossJumpTest, FallbackCallArgDeadMultiWordPositiveAndNegative) {
  // Mirrors `flow.c:1593-1604` (`propagate_block`) + `BuildLabelFreeInsnRun`:
  // when a `CALL_INSN` lacks explicit `CALL_INSN_FUNCTION_USAGE`, a preceding
  // multi-word O32 call-arg definition `(set (reg:DI 4 a0) ...)` covers BOTH
  // words `4` (`a0`) and `5` (`a1`), so an intervening reader of word 1 (`a1`)
  // must NOT receive a spurious `REG_DEAD (reg:SI 5 a1)` (positive). When the
  // preceding definition is single-word `(set (reg:SI 4 a0) ...)`, `a1` is not
  // marked call-arg-live and the reader DOES receive `REG_DEAD (reg:SI 5 a1)`
  // (negative).
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto has_dead = [](const std::string& insn_str, std::string_view reg_sub) {
    return insn_str.find(std::string("REG_DEAD ") + std::string(reg_sub)) != std::string::npos;
  };
  auto make_cfg = [](bool multi_word_a0) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {
                      multi_word_a0 ? "(set (reg:DI 4 a0) (mem/u:DI (reg:SI 16 s0)))"
                                    : "(set (reg:SI 4 a0) (mem/u:SI (reg:SI 16 s0)))",
                      "(set (reg:SI 8 t0) (plus:SI (reg:SI 5 a1) (const_int 1)))",
                      "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
                      "(const_int 16))) (clobber (reg:SI 31 ra)) ] )",
                      "(set (reg:SI 5 a1) (reg:SI 16 s0))",
                      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 5 a1)))",
                      "(use (reg/i:SI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    cfg.sideband.basic_block_live_at_start = {{0, {5, 16, 29, 31}}};
    return cfg;
  };

  const RtlControlFlowGraph pos = InvertDoCrossJump(make_cfg(/*multi_word_a0=*/true), o1_prof);
  EXPECT_FALSE(has_dead(pos.rpo_blocks[0].instructions[1], "(reg:SI 5 a1)")) << pos.FormatSummary();

  const RtlControlFlowGraph neg = InvertDoCrossJump(make_cfg(/*multi_word_a0=*/false), o1_prof);
  EXPECT_TRUE(has_dead(neg.rpo_blocks[0].instructions[1], "(reg:SI 5 a1)")) << neg.FormatSummary();
}

TEST_F(InvertDoCrossJumpTest, ExplicitCallFusageMultiWordArgDeadPositiveAndNegative) {
  // Mirrors `flow.c:1593-1604` (`propagate_block`) + `BuildLabelFreeInsnRun`:
  // when explicit `CALL_INSN_FUNCTION_USAGE` records a multi-word `(use (reg:DI 4 a0))`,
  // BOTH words `4` (`a0`) and `5` (`a1`) are live into the call (suppressing
  // `REG_DEAD (reg:SI 5 a1)` on an intervening reader), while the fallback scan
  // is skipped so a preceding `a2` definition NOT in `call_fusage` still dies
  // before the call (positive). When explicit `call_fusage` records only
  // single-word `(use (reg:SI 4 a0))` despite a preceding `(set (reg:DI 4 a0) ...)`,
  // fallback scanning is skipped so `$5` (`a1`) DOES receive `REG_DEAD` (negative).
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto has_dead = [](const std::string& insn_str, std::string_view reg_sub) {
    return insn_str.find(std::string("REG_DEAD ") + std::string(reg_sub)) != std::string::npos;
  };
  auto make_cfg = [](bool di_fusage) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    RtlBasicBlock blk =
        MakeBlock(0, false,
                  {
                      "(set (reg:DI 4 a0) (mem/u:DI (reg:SI 16 s0)))",
                      "(set (reg:SI 6 a2) (const_int 7))",
                      "(set (reg:SI 8 t0) (plus:SI (reg:SI 5 a1) (reg:SI 6 a2)))",
                      "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
                      "(const_int 16))) (clobber (reg:SI 31 ra)) ] )",
                      "(set (reg:SI 5 a1) (reg:SI 16 s0))",
                      "(set (reg:SI 6 a2) (reg:SI 17 s1))",
                      "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 5 a1)))",
                      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 6 a2)))",
                      "(use (reg/i:SI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {});
    blk.SyncRtlInsnsFromInstructions();
    blk.rtl_insns[3].has_explicit_call_fusage = true;
    blk.rtl_insns[3].call_fusage = {
        RtlExpr::MakeUse(
            RtlExpr::MakeReg(di_fusage ? RtlMachineMode::kDi : RtlMachineMode::kSi, 4)),
    };
    cfg.rpo_blocks = {std::move(blk)};
    cfg.sideband.basic_block_live_at_start = {{0, {5, 6, 16, 17, 29, 31}}};
    return cfg;
  };

  const RtlControlFlowGraph pos = InvertDoCrossJump(make_cfg(/*di_fusage=*/true), o1_prof);
  EXPECT_FALSE(has_dead(pos.rpo_blocks[0].instructions[2], "(reg:SI 5 a1)")) << pos.FormatSummary();
  EXPECT_TRUE(has_dead(pos.rpo_blocks[0].instructions[2], "(reg:SI 6 a2)")) << pos.FormatSummary();

  const RtlControlFlowGraph neg = InvertDoCrossJump(make_cfg(/*di_fusage=*/false), o1_prof);
  EXPECT_TRUE(has_dead(neg.rpo_blocks[0].instructions[2], "(reg:SI 5 a1)")) << neg.FormatSummary();
  EXPECT_TRUE(has_dead(neg.rpo_blocks[0].instructions[2], "(reg:SI 6 a2)")) << neg.FormatSummary();
}

TEST_F(InvertDoCrossJumpTest, DyingOutputReloadSelfRmwRestoresRegDeadPositiveAndNegative) {
  // Mirrors `reload1.c:5641-6639` + `flow.c:2506-2515` + `jump.c:452-458`:
  // when an output-reloaded non-copy self-RMW producer (`t1 = t1 + a1`) feeds a
  // proven output-reload spill store (`[sp + 28] = t1`) before `t1` is
  // overwritten by a register move (`t1 = s0`), `is_dying_output_reload_rmw`
  // restores `REG_DEAD (reg:SI 9 t1)` onto the self-RMW producer (positive),
  // whereas when `t1` was loaded as a note-free input reload from a proven
  // spill slot (`t1 = [sp + 28]`), `is_reload_spill_scratch_consumer`
  // suppresses `REG_DEAD (reg:SI 9 t1)` on both the RMW and spill store
  // (negative).
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto has_dead = [](const std::string& insn_str, std::string_view reg_sub) {
    return insn_str.find(std::string("REG_DEAD ") + std::string(reg_sub)) != std::string::npos;
  };
  auto make_cfg = [](bool from_spill_load) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 31};
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {
                      "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -64)))",
                      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:SI 31 ra))",
                      from_spill_load
                          ? "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))"
                          : "(set (reg:SI 9 t1) (plus:SI (reg:SI 4 a0) (const_int 3)))",
                      "(set (reg:SI 9 t1) (plus:SI (reg:SI 9 t1) (reg:SI 5 a1)))",
                      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 9 t1))",
                      "(set (reg:SI 9 t1) (reg:SI 16 s0))",
                      "(set (reg:SI 10 t2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28)))) "
                      "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (nil))",
                      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 9 t1) (reg:SI 10 t2)))",
                      "(use (reg/i:SI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    cfg.sideband.basic_block_live_at_start = {{0, {4, 5, 16, 29, 31}}};
    return cfg;
  };

  const RtlControlFlowGraph pos = InvertDoCrossJump(make_cfg(/*from_spill_load=*/false), o1_prof);
  EXPECT_TRUE(has_dead(pos.rpo_blocks[0].instructions[3], "(reg:SI 9 t1)")) << pos.FormatSummary();
  EXPECT_FALSE(has_dead(pos.rpo_blocks[0].instructions[4], "(reg:SI 9 t1)")) << pos.FormatSummary();

  const RtlControlFlowGraph neg = InvertDoCrossJump(make_cfg(/*from_spill_load=*/true), o1_prof);
  EXPECT_FALSE(has_dead(neg.rpo_blocks[0].instructions[3], "(reg:SI 9 t1)")) << neg.FormatSummary();
  EXPECT_FALSE(has_dead(neg.rpo_blocks[0].instructions[4], "(reg:SI 9 t1)")) << neg.FormatSummary();
}

TEST_F(InvertDoCrossJumpTest,
       CrossBlockUncrossJumpSurvivingRegDeadEmitsEntryLabelBarrierPositiveAndNegative) {
  // Mirrors `jump.c:452-458, 664-669, 2537-2582` and `sched.c:2842-2860`:
  // (1) Positive: a 3-predecessor (`preds.size() >= 2`) cross-jumped join block
  //     preceded by a `REG_EQUIV` head is un-cross-jumped into all 3 arms; when
  //     a copied reg-to-reg move `(set a2 s0)` in unlabeled fallthrough `B1`
  //     sees a surviving cross-block `(REG_DEAD a2)` in `B0`, `InvertDoCrossJump`
  //     restores a jump-to-next-insn `CODE_LABEL` barrier at `B1`'s entry
  //     (keeping `B1` unsplit and `B0` free of duplicate `REG_DEAD`).
  // (2) Negative (entry-barrier guard): when an earlier copied move
  //     `(set a3 s1)` in `B1` already restored a cross-block `REG_DEAD a3` onto
  //     `B0`, the `CODE_LABEL` barrier is placed at `(set a2 s0)` instead of
  //     `B1`'s entry so `jump2` Phase 1 still strips `B0`'s restored `REG_DEAD a3`.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto count_substr = [](const std::string& haystack, std::string_view needle) {
    int count = 0;
    size_t pos = 0;
    while ((pos = haystack.find(needle, pos)) != std::string::npos) {
      ++count;
      pos += needle.size();
    }
    return count;
  };
  auto make_cfg = [](bool with_earlier_cross_block_restore) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    std::vector<std::string> b0_insns = {
        "(set (reg:SI 18 s2) (reg:SI 6 a2)) (expr_list:REG_DEAD (reg:SI 6 a2) (nil))",
    };
    if (with_earlier_cross_block_restore) {
      // Stripped `REG_DEAD (reg:SI 7 a3)` that `(set a3 s1)` in `B1` will restore.
      b0_insns.push_back("(set (reg:SI 19 s3) (plus:SI (reg:SI 7 a3) (const_int 1)))");
    }
    b0_insns.push_back(
        "(set (pc) (if_then_else (ne:SI (reg:SI 4 a0) (const_int 0)) (label_ref L0) (pc)))");

    std::vector<std::string> join_insns;
    if (with_earlier_cross_block_restore) {
      join_insns.push_back("(set (reg:SI 7 a3) (reg:SI 17 s1))");
    }
    join_insns.push_back("(set (reg:SI 6 a2) (reg:SI 16 s0))");
    join_insns.push_back(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    join_insns.push_back(
        "(set (reg:SI 3 v1) (const_int 10)) (expr_list:REG_EQUIV (const_int 10) (nil))");
    join_insns.push_back("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1)))");
    join_insns.push_back("(use (reg/i:SI 2 v0))");
    join_insns.push_back("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    cfg.rpo_blocks = {
        MakeBlock(0, false, std::move(b0_insns), {2, 1}),
        MakeBlock(1, false,
                  {"(set (reg:SI 16 s0) (plus:SI (reg:SI 5 a1) (const_int 1)))",
                   "(set (pc) (label_ref L2))"},
                  {5}),
        MakeBlock(2, true,
                  {"(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 1)) "
                   "(label_ref L1) (pc)))"},
                  {4, 3}),
        MakeBlock(3, false,
                  {"(set (reg:SI 16 s0) (plus:SI (reg:SI 5 a1) (const_int 2)))",
                   "(set (pc) (label_ref L2))"},
                  {5}),
        MakeBlock(4, true, {"(set (reg:SI 16 s0) (plus:SI (reg:SI 5 a1) (const_int 3)))"}, {5}),
        MakeBlock(5, true, std::move(join_insns), {}),
    };
    cfg.rpo_blocks[1].has_trailing_barrier = true;
    cfg.rpo_blocks[3].has_trailing_barrier = true;
    const size_t call_idx = with_earlier_cross_block_restore ? 2u : 1u;
    cfg.rpo_blocks[5].rtl_insns[call_idx].has_explicit_call_fusage = true;
    cfg.rpo_blocks[5].rtl_insns[call_idx].call_fusage = {
        RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 6)),
    };
    if (with_earlier_cross_block_restore) {
      cfg.rpo_blocks[5].rtl_insns[call_idx].call_fusage.push_back(
          RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 7)));
    }
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 6, 7, 17}}, {1, {5, 17}}, {2, {4, 5, 17}},
        {3, {5, 17}},          {4, {5, 17}}, {5, {16, 17}},
    };
    return cfg;
  };

  // Positive: entry `CODE_LABEL` barrier inserted before unsplit `B1`, single `REG_DEAD a2`.
  {
    const RtlControlFlowGraph cfg = make_cfg(/*with_earlier_cross_block_restore=*/false);
    const RtlControlFlowGraph lifted = InvertDoCrossJump(cfg, o2_prof);
    ASSERT_GE(lifted.rpo_blocks.size(), 7u) << lifted.FormatSummary();
    EXPECT_EQ(count_substr(lifted.rpo_blocks[0].instructions[0], "REG_DEAD (reg:SI 6 a2)"), 1)
        << lifted.FormatSummary();
    EXPECT_EQ(lifted.rpo_blocks[1].instructions.size(), 1u) << lifted.FormatSummary();
    EXPECT_TRUE(lifted.rpo_blocks[2].has_label) << lifted.FormatSummary();
    EXPECT_GE(lifted.rpo_blocks[2].instructions.size(), 4u) << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyJump2CrossJumpStageRightInverse(cfg, lifted);
    EXPECT_TRUE(res.matches) << res.diff_detail << "\nlifted:\n" << lifted.FormatSummary();
  }

  // Negative: prior cross-block restore for `$a3` places barrier at `(set a2 s0)` mid-block.
  {
    const RtlControlFlowGraph cfg = make_cfg(/*with_earlier_cross_block_restore=*/true);
    const RtlControlFlowGraph lifted = InvertDoCrossJump(cfg, o2_prof);
    ASSERT_GE(lifted.rpo_blocks.size(), 7u) << lifted.FormatSummary();
    EXPECT_EQ(count_substr(lifted.rpo_blocks[0].instructions[0], "REG_DEAD (reg:SI 6 a2)"), 1)
        << lifted.FormatSummary();
    EXPECT_FALSE(lifted.rpo_blocks[1].has_label) << lifted.FormatSummary();
    EXPECT_GE(lifted.rpo_blocks[1].instructions.size(), 3u) << lifted.FormatSummary();
    EXPECT_TRUE(lifted.rpo_blocks[2].has_label) << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyJump2CrossJumpStageRightInverse(cfg, lifted);
    EXPECT_TRUE(res.matches) << res.diff_detail << "\nlifted:\n" << lifted.FormatSummary();
  }
}

TEST_F(InvertDoCrossJumpTest, RestoreDeletedNoopCallArgMovesSplitsAroundIndependentMultiCycleLoad) {
  // Mirrors `sched.c:2385-2703` + `config/mips/mips.md:142-151`: when 4
  // restored GPR call-arg moves precede `sw $ra` after an independent
  // multi-cycle stack-arg load (`lw s6, 64(sp)` paired with `sw s6, 40(sp)`),
  // `SelectCallArgInsertPosAndApply` places `ready_cost - 1` trailing moves
  // after `lw s6` (2 on `-mips2 -mcpu=r4000`, 1 on `-mips1`) and the remaining
  // moves ahead of `sw s6; lw s6` (positive). Replacing `lw s6` with a
  // unit-latency constant set keeps all 4 moves grouped after it (negative).
  const CompilationProfile mips2_prof{.optimize_level = 2,
                                      .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  const CompilationProfile mips1_prof{.optimize_level = 2,
                                      .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"}};
  auto make_cfg = [](bool with_stack_load) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.sideband.frame_size_bytes = 48;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 31};
    cfg.rpo_blocks = {
        MakeBlock(
            0, false,
            {
                "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -48)))",
                "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 18 s2))",
                "(set (reg:SI 18 s2) (reg:SI 4 a0))",
                "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 19 s3))",
                "(set (reg:SI 19 s3) (reg:SI 5 a1))",
                "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:SI 20 s4))",
                "(set (reg:SI 20 s4) (reg:SI 6 a2))",
                "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 21 s5))",
                "(set (reg:SI 21 s5) (reg:SI 7 a3))",
                "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:SI 22 s6))",
                with_stack_load
                    ? "(set (reg:SI 22 s6) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64)))) "
                      "(expr_list:REG_EQUIV (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))) (nil))"
                    : "(set (reg:SI 22 s6) (const_int 9))",
                "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 31 ra))",
                "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 17 s1))",
                "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 16 s0))",
                "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
                "(const_int 16))) (clobber (reg:SI 31 ra)) ] )",
                "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 18 s2)))",
                "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 19 s3)))",
                "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 20 s4)))",
                "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 21 s5)))",
                "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 22 s6)))",
                "(use (reg/i:SI 2 v0))",
                "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
            },
            {}),
    };
    cfg.sideband.basic_block_live_at_start = {{0, {4, 5, 6, 7}}};
    return cfg;
  };

  auto find_idx = [](const std::vector<std::string>& insns, std::string_view sub) -> size_t {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(sub) != std::string::npos) return i;
    }
    return insns.size();
  };

  // Positive 1 (`-mips2 -mcpu=r4000`, `ready_cost == 3`): `a0, a1` precede `sw s6; lw s6`,
  // `a2, a3` follow `lw s6`.
  {
    const RtlControlFlowGraph lifted =
        InvertDoCrossJump(make_cfg(/*with_stack_load=*/true), mips2_prof);
    const auto& insns = lifted.rpo_blocks[0].instructions;
    const size_t sw_s6 = find_idx(insns, "(const_int 40))) (reg:SI 22 s6)");
    const size_t lw_s6 = find_idx(insns, "(const_int 64)");
    EXPECT_LT(find_idx(insns, "(set (reg:SI 4 a0) (reg:SI 18 s2))"), sw_s6);
    EXPECT_LT(find_idx(insns, "(set (reg:SI 5 a1) (reg:SI 19 s3))"), sw_s6);
    EXPECT_GT(find_idx(insns, "(set (reg:SI 6 a2) (reg:SI 20 s4))"), lw_s6);
    EXPECT_GT(find_idx(insns, "(set (reg:SI 7 a3) (reg:SI 21 s5))"), lw_s6);
  }

  // Positive 2 (`-mips1`, `ready_cost == 2`): `a0, a1, a2` precede `sw s6; lw s6`,
  // `a3` follows `lw s6`.
  {
    const RtlControlFlowGraph lifted =
        InvertDoCrossJump(make_cfg(/*with_stack_load=*/true), mips1_prof);
    const auto& insns = lifted.rpo_blocks[0].instructions;
    const size_t sw_s6 = find_idx(insns, "(const_int 40))) (reg:SI 22 s6)");
    const size_t lw_s6 = find_idx(insns, "(const_int 64)");
    EXPECT_LT(find_idx(insns, "(set (reg:SI 4 a0) (reg:SI 18 s2))"), sw_s6);
    EXPECT_LT(find_idx(insns, "(set (reg:SI 5 a1) (reg:SI 19 s3))"), sw_s6);
    EXPECT_LT(find_idx(insns, "(set (reg:SI 6 a2) (reg:SI 20 s4))"), sw_s6);
    EXPECT_GT(find_idx(insns, "(set (reg:SI 7 a3) (reg:SI 21 s5))"), lw_s6);
  }

  // Negative: unit-latency `(set s6 (const_int 9))` keeps all 4 moves after it.
  {
    const RtlControlFlowGraph lifted =
        InvertDoCrossJump(make_cfg(/*with_stack_load=*/false), mips2_prof);
    const auto& insns = lifted.rpo_blocks[0].instructions;
    const size_t set_s6 = find_idx(insns, "(set (reg:SI 22 s6) (const_int 9))");
    EXPECT_GT(find_idx(insns, "(set (reg:SI 4 a0) (reg:SI 18 s2))"), set_s6);
    EXPECT_GT(find_idx(insns, "(set (reg:SI 7 a3) (reg:SI 21 s5))"), set_s6);
  }
}

TEST(InvertDoCrossJumpUnitTest, RestoreSched2BlockedJump2ReverseCopiesPositiveAndNegative) {
  // Mirrors `jump.c:434-463` (`find_equiv_reg` + `remove_death` + `delete_insn`)
  // and `sched.c:1200-1230`: when `jump2` deletes `(set a0 v1)` between
  // `lw t0, 40(sp)` and `slt v0, a0, a1` (and strips `(REG_DEAD a0)` from
  // `v1 = a0`), the resulting block is NOT `kSched2`-achievable; `InvertDoCrossJump`
  // restores `(set (reg:SI 4 a0) (reg:SI 3 v1))` and `(REG_DEAD a0)` (positive).
  // When the block is already `kSched2`-achievable (negative 1) or `v1` is
  // clobbered before `a0`'s use (negative 2), no reverse copy is inserted.
  const CompilationProfile prof{.optimize_level = 2,
                                .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-G", "0"}};
  auto make_cfg = [](bool already_achievable, bool clobber_v1) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.sideband.frame_size_bytes = 24;
    cfg.sideband.saved_gpr_regnos = {31};
    std::vector<std::string> b0_insns = {
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -24)))",
    };
    if (already_achievable) {
      b0_insns.push_back("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 31 ra))");
      b0_insns.push_back("(set (reg:SI 3 v1) (reg:SI 4 a0))");
      b0_insns.push_back("(set (reg:SI 2 v0) (lt:SI (reg:SI 4 a0) (reg:SI 5 a1)))");
    } else {
      b0_insns.push_back("(set (reg:SI 3 v1) (reg:SI 4 a0))");
      b0_insns.push_back("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))))");
      if (clobber_v1) {
        b0_insns.push_back("(set (reg:SI 3 v1) (const_int 7))");
      }
      b0_insns.push_back("(set (reg:SI 2 v0) (lt:SI (reg:SI 4 a0) (reg:SI 5 a1)))");
      b0_insns.push_back("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 31 ra))");
    }
    b0_insns.push_back(
        "(set (pc) (if_then_else (eq:SI (reg:SI 2 v0) (const_int 0)) (label_ref L2) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    cfg.rpo_blocks = {
        MakeBlock(0, false, b0_insns, {2, 1}),
        MakeBlock(1, false,
                  {
                      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 3 v1)))",
                      "(use (reg/i:SI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
        MakeBlock(2, true,
                  {
                      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 3 v1)))",
                      "(use (reg/i:SI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 29, 31}},
        {1, {3, 8, 29, 31}},
        {2, {3, 4, 29, 31}},
    };
    return cfg;
  };

  auto find_idx = [](const std::vector<std::string>& insns, std::string_view sub) -> size_t {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(sub) != std::string::npos) return i;
    }
    return insns.size();
  };

  // Positive: restores `(set (reg:SI 4 a0) (reg:SI 3 v1))` before `lt:SI` and
  // re-attaches `(REG_DEAD (reg:SI 4 a0))` on `(set (reg:SI 3 v1) (reg:SI 4 a0))`.
  {
    const RtlControlFlowGraph pos =
        InvertDoCrossJump(make_cfg(/*already_achievable=*/false, /*clobber_v1=*/false), prof);
    const auto& insns = pos.rpo_blocks[0].instructions;
    const size_t copy_idx = find_idx(insns, "(set (reg:SI 3 v1) (reg:SI 4 a0))");
    const size_t rev_idx = find_idx(insns, "(set (reg:SI 4 a0) (reg:SI 3 v1))");
    const size_t slt_idx = find_idx(insns, "(lt:SI (reg:SI 4 a0) (reg:SI 5 a1))");
    ASSERT_LT(copy_idx, insns.size()) << pos.FormatSummary();
    ASSERT_LT(rev_idx, insns.size()) << pos.FormatSummary();
    ASSERT_LT(slt_idx, insns.size()) << pos.FormatSummary();
    EXPECT_GT(rev_idx, copy_idx) << pos.FormatSummary();
    EXPECT_LT(rev_idx, slt_idx) << pos.FormatSummary();
    EXPECT_NE(insns[copy_idx].find("REG_DEAD (reg:SI 4 a0)"), std::string::npos)
        << pos.FormatSummary();
  }

  // Positive 2: when `v1` is overwritten by `lt:SI` after `ins_s` even though
  // `v1` is in `live_at_end`, backward liveness proves `v1` dies at `(set a0 v1)`
  // and attaches `(REG_DEAD (reg:SI 3 v1))` to the restored reverse copy.
  {
    RtlControlFlowGraph cfg = make_cfg(/*already_achievable=*/false, /*clobber_v1=*/false);
    cfg.rpo_blocks[0] = MakeBlock(
        0, false,
        {
            "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -24)))",
            "(set (reg:SI 3 v1) (reg:SI 4 a0))",
            "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))))",
            "(set (reg:SI 3 v1) (lt:SI (reg:SI 4 a0) (reg:SI 5 a1)))",
            "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 31 ra))",
            "(set (pc) (if_then_else (eq:SI (reg:SI 3 v1) (const_int 0)) (label_ref L2) (pc)))",
        },
        {2, 1});
    const RtlControlFlowGraph pos2 = InvertDoCrossJump(cfg, prof);
    const auto& insns = pos2.rpo_blocks[0].instructions;
    const size_t rev_idx = find_idx(insns, "(set (reg:SI 4 a0) (reg:SI 3 v1))");
    ASSERT_LT(rev_idx, insns.size()) << pos2.FormatSummary();
    EXPECT_NE(insns[rev_idx].find("REG_DEAD (reg:SI 3 v1)"), std::string::npos)
        << pos2.FormatSummary();
  }

  // Positive 3: when an intervening reader of `v1` between `v1 = a0` and
  // restored `a0 = v1` carries a stranded `(REG_DEAD v1)`, restoring
  // `(set a0 v1)` strips `(REG_DEAD v1)` from that intervening reader.
  {
    RtlControlFlowGraph cfg = make_cfg(/*already_achievable=*/false, /*clobber_v1=*/false);
    cfg.rpo_blocks[0] = MakeBlock(
        0, false,
        {
            "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -24)))",
            "(set (reg:SI 3 v1) (reg:SI 4 a0))",
            "(set (reg:SI 9 t1) (plus:SI (reg:SI 3 v1) (const_int 1))) "
            "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
            "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))))",
            "(set (reg:SI 2 v0) (lt:SI (reg:SI 4 a0) (reg:SI 5 a1)))",
            "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 31 ra))",
            "(set (pc) (if_then_else (eq:SI (reg:SI 2 v0) (const_int 0)) (label_ref L2) (pc))) "
            "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
        },
        {2, 1});
    cfg.rpo_blocks[1].instructions[0] =
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 9 t1)))";
    cfg.rpo_blocks[1].SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks[2].instructions[0] =
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 9 t1)))";
    cfg.rpo_blocks[2].SyncRtlInsnsFromInstructions();
    cfg.sideband.basic_block_live_at_start[1] = {8, 9, 29, 31};
    cfg.sideband.basic_block_live_at_start[2] = {4, 9, 29, 31};
    const RtlControlFlowGraph pos3 = InvertDoCrossJump(cfg, prof);
    const auto& insns = pos3.rpo_blocks[0].instructions;
    const size_t t1_idx = find_idx(insns, "(set (reg:SI 9 t1) (plus:SI (reg:SI 3 v1)");
    const size_t rev_idx = find_idx(insns, "(set (reg:SI 4 a0) (reg:SI 3 v1))");
    const size_t slt_idx = find_idx(insns, "(lt:SI (reg:SI 4 a0) (reg:SI 5 a1))");
    ASSERT_LT(t1_idx, insns.size()) << pos3.FormatSummary();
    ASSERT_LT(rev_idx, insns.size()) << pos3.FormatSummary();
    ASSERT_LT(slt_idx, insns.size()) << pos3.FormatSummary();
    EXPECT_GT(rev_idx, t1_idx) << pos3.FormatSummary();
    EXPECT_LT(rev_idx, slt_idx) << pos3.FormatSummary();
    EXPECT_EQ(insns[t1_idx].find("REG_DEAD (reg:SI 3 v1)"), std::string::npos)
        << pos3.FormatSummary();
    EXPECT_NE(insns[rev_idx].find("REG_DEAD (reg:SI 3 v1)"), std::string::npos)
        << pos3.FormatSummary();
  }

  // Negative 1: already `kSched2`-achievable block inserts no reverse copy.
  {
    const RtlControlFlowGraph neg1 =
        InvertDoCrossJump(make_cfg(/*already_achievable=*/true, /*clobber_v1=*/false), prof);
    const auto& insns = neg1.rpo_blocks[0].instructions;
    EXPECT_EQ(find_idx(insns, "(set (reg:SI 4 a0) (reg:SI 3 v1))"), insns.size())
        << neg1.FormatSummary();
  }

  // Negative 2: clobbering `v1` before `a0`'s use blocks reverse-copy insertion.
  {
    const RtlControlFlowGraph neg2 =
        InvertDoCrossJump(make_cfg(/*already_achievable=*/false, /*clobber_v1=*/true), prof);
    const auto& insns = neg2.rpo_blocks[0].instructions;
    EXPECT_EQ(find_idx(insns, "(set (reg:SI 4 a0) (reg:SI 3 v1))"), insns.size())
        << neg2.FormatSummary();
  }
}

TEST_F(InvertDoCrossJumpTest, UnCrossJumpPureFallthroughStoreWithDeadAddressReg) {
  const CompilationProfile prof{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"},
  };
  auto make_cfg = [](bool pred1_defines_v0) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks.resize(5);
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L0) (pc)))");
    cfg.rpo_blocks[0].successors = {2, 1};

    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 5 a1) (plus:SI (reg:SI 5 a1) (const_int 3)))");
    if (pred1_defines_v0) {
      cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 6 a2) (reg:SI 7 a3)))");
    }
    cfg.rpo_blocks[1].AddPatternOnly("(set (pc) (label_ref L1))");
    cfg.rpo_blocks[1].has_trailing_barrier = true;
    cfg.rpo_blocks[1].successors = {3};

    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg:SI 5 a1) (xor:SI (reg:SI 5 a1) (const_int 7)))");
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 6 a2) (const_int 4)))");
    cfg.rpo_blocks[2].successors = {3};

    // Pure-fallthrough 1-insn store tail whose `REG_DEAD` is the address reg
    // `v0` in `SetDest()` while stored value `a1` remains live in `B4`.
    cfg.rpo_blocks[3].has_label = true;
    cfg.rpo_blocks[3].AddPatternOnly(
        "(set (mem/s:SI (reg:SI 2 v0)) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    cfg.rpo_blocks[3].successors = {4};

    cfg.rpo_blocks[4].has_label = true;
    cfg.rpo_blocks[4].AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 5 a1) (const_int 1)))");
    cfg.rpo_blocks[4].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[4].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    return cfg;
  };

  // Positive: both predecessors define dead store-address reg `v0`, so `B3` is
  // absorbed into `B1` and `B2`.
  const RtlControlFlowGraph pos = InvertDoCrossJump(make_cfg(/*pred1_defines_v0=*/true), prof);
  EXPECT_EQ(pos.rpo_blocks.size(), 4u) << pos.FormatSummary();
  EXPECT_TRUE(pos.rpo_blocks[1].instructions.size() >= 3 &&
              pos.rpo_blocks[1].instructions[2].find("(set (mem/s:SI (reg:SI 2 v0))") !=
                  std::string::npos)
      << pos.FormatSummary();
  EXPECT_TRUE(pos.rpo_blocks[2].instructions.back().find("(set (mem/s:SI (reg:SI 2 v0))") !=
              std::string::npos)
      << pos.FormatSummary();

  // Negative: when a predecessor does not define `v0`, `B3` is NOT absorbed.
  const RtlControlFlowGraph neg = InvertDoCrossJump(make_cfg(/*pred1_defines_v0=*/false), prof);
  EXPECT_EQ(neg.rpo_blocks.size(), 5u) << neg.FormatSummary();
}

class DoCrossJumpCorpusTest : public ::testing::TestWithParam<RoundTripTestCase> {
 protected:
  static void SetUpTestSuite() {
    ctx = new GccContext();
    hooks = new FunctionHooks(ctx);
    provider = new ProductionDoCrossJumpProvider();
    verifier = new RightInverseVerifier(ctx, hooks, provider);

    RtlControlFlowGraph dummy;
    hooks->ExecuteSubfunctionBoundary(SubfunctionId::kDoCrossJump, dummy, {}, 2,
                                      {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"});
  }

  static void TearDownTestSuite() {
    delete verifier;
    delete provider;
    delete hooks;
    delete ctx;
  }

  static GccContext* ctx;
  static FunctionHooks* hooks;
  static ProductionDoCrossJumpProvider* provider;
  static RightInverseVerifier* verifier;
};

GccContext* DoCrossJumpCorpusTest::ctx = nullptr;
FunctionHooks* DoCrossJumpCorpusTest::hooks = nullptr;
ProductionDoCrossJumpProvider* DoCrossJumpCorpusTest::provider = nullptr;
RightInverseVerifier* DoCrossJumpCorpusTest::verifier = nullptr;

TEST_P(DoCrossJumpCorpusTest, RoundTrip2480Cases) {
  const RoundTripTestCase& tc = GetParam();
  const absl::StatusOr<const gcc_harness::FunctionCompilationTrace*> cached_trace =
      gcc_harness::GetCachedSharedCorpusTrace(tc.test_name);
  ASSERT_TRUE(cached_trace.ok()) << tc.test_name << ": " << cached_trace.status();
  const gcc_harness::FunctionCompilationTrace& trace = **cached_trace;

  ctx->BeginFunction("harness_func");
  hooks->ApplyCompilationProfile(trace.stage0_input.profile);
  regclass_init();

  bool found_snap = false;
  for (const auto& snap : trace.subfunction_snapshots) {
    if (snap.subfunction_id != SubfunctionId::kDoCrossJump) {
      continue;
    }
    found_snap = true;
    const RtlControlFlowGraph inverted = provider->InvertDoCrossJump(snap.post_state);
    ASSERT_FALSE(inverted.rpo_blocks.empty()) << "Empty InvertDoCrossJump for " << tc.test_name;
    EXPECT_EQ(inverted.pass, RtlPassKind::kSched2);

    const RightInverseResult res = verifier->VerifySubfunctionBoundaryRightInverse(snap);
    EXPECT_TRUE(res.matches) << "kDoCrossJump right-inverse mismatch for " << tc.test_name << ": "
                             << res.diff_detail << "\nexpected:\n"
                             << res.expected_summary << "\nactual:\n"
                             << res.actual_summary;
  }
  EXPECT_TRUE(found_snap) << "Missing kDoCrossJump snapshot for " << tc.test_name;
}

TEST_F(InvertDoCrossJumpTest, UnCrossJumpsFpStoreConsumerBeforeUncondJumpOnlyWhenPredUnachievable) {
  // Mirrors `jump.c:2371-2563` + `sched.c:1451-1497`: when a join block ends in
  // an unconditional jump `(set (pc) (label_ref ...))` preceded by a non-volatile
  // FP store (`swc1`) consuming a multi-cycle FP def from each predecessor, lift
  // the FP store into each predecessor iff at least one predecessor is currently
  // unachievable under `kSched2` and all expanded predecessors become achievable
  // (positive). When all predecessors are already `kSched2`-achievable, keep the
  // FP store in the join block (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto make_cfg = [](bool pred_already_achievable) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    std::vector<std::string> b1 =
        pred_already_achievable
            ? std::vector<std::string>{
                  "(set (reg:SI 9 t1) (mem:SI (reg:SI 5 a1)))",
                  "(set (reg:SF 32 $f0) (div:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))",
                  "(set (reg:SI 8 t0) (plus:SI (reg:SI 9 t1) (const_int 1)))",
                  "(set (pc) (label_ref L3))",
              }
            : std::vector<std::string>{
                  "(set (reg:SF 32 $f0) (div:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))",
                  "(set (reg:SI 9 t1) (mem:SI (reg:SI 5 a1)))",
                  "(set (reg:SI 8 t0) (plus:SI (reg:SI 9 t1) (const_int 1)))",
                  "(set (pc) (label_ref L3))",
              };
    std::vector<std::string> b2 =
        pred_already_achievable
            ? std::vector<std::string>{
                  "(set (reg:SI 9 t1) (mem:SI (reg:SI 6 a2)))",
                  "(set (reg:SF 32 $f0) (div:SF (reg:SF 46 $f14) (reg:SF 44 $f12)))",
                  "(set (reg:SI 8 t0) (plus:SI (reg:SI 9 t1) (const_int 2)))",
              }
            : std::vector<std::string>{
                  "(set (reg:SF 32 $f0) (div:SF (reg:SF 46 $f14) (reg:SF 44 $f12)))",
                  "(set (reg:SI 9 t1) (mem:SI (reg:SI 6 a2)))",
                  "(set (reg:SI 8 t0) (plus:SI (reg:SI 9 t1) (const_int 2)))",
              };
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
                   "(label_ref L2) (pc)))"},
                  {2, 1}),
        MakeBlock(1, false, std::move(b1), {3}),
        MakeBlock(2, true, std::move(b2), {3}),
        MakeBlock(3, true,
                  {"(set (mem:SF (reg:SI 7 a3)) (reg:SF 32 $f0)) "
                   "(expr_list:REG_DEAD (reg:SF 32 $f0) (nil))",
                   "(set (pc) (label_ref L4))"},
                  {4}),
        MakeBlock(4, true,
                  {"(set (reg/i:SI 2 v0) (reg:SI 8 t0))", "(use (reg/i:SI 2 v0))",
                   "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                  {}),
    };
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 6, 7, 44, 46}},
        {1, {5, 7, 44, 46}},
        {2, {6, 7, 44, 46}},
        {3, {7, 8, 32}},
        {4, {8}},
    };
    return cfg;
  };

  auto blk_has = [](const RtlBasicBlock& blk, std::string_view sub) {
    return std::any_of(blk.instructions.begin(), blk.instructions.end(),
                       [&](const std::string& s) { return s.find(sub) != std::string::npos; });
  };
  const RtlControlFlowGraph pos = InvertDoCrossJump(make_cfg(false), o2_prof);
  ASSERT_EQ(pos.rpo_blocks.size(), 5u) << pos.FormatSummary();
  EXPECT_TRUE(blk_has(pos.rpo_blocks[1], "(set (mem:SF (reg:SI 7 a3)) (reg:SF 32 $f0))"))
      << pos.FormatSummary();
  EXPECT_EQ(pos.rpo_blocks[3].instructions.size(), 1u) << pos.FormatSummary();

  const RtlControlFlowGraph neg = InvertDoCrossJump(make_cfg(true), o2_prof);
  ASSERT_EQ(neg.rpo_blocks.size(), 5u) << neg.FormatSummary();
  EXPECT_FALSE(blk_has(neg.rpo_blocks[1], "(mem:SF (reg:SI 7 a3))")) << neg.FormatSummary();
  EXPECT_EQ(neg.rpo_blocks[3].instructions.size(), 2u) << neg.FormatSummary();

  // Generalized `(return)` / `(use)+(return)` tail (`jump.c:2371-2563`):
  // `B3` ends directly in `(use)+(return)` without an unconditional jump.
  auto make_ret_cfg = [&](bool pred_already_achievable) {
    RtlControlFlowGraph cfg = make_cfg(pred_already_achievable);
    cfg.rpo_blocks.pop_back();
    cfg.rpo_blocks[3] =
        MakeBlock(3, true,
                  {"(set (mem:SF (reg:SI 7 a3)) (reg:SF 32 $f0)) "
                   "(expr_list:REG_DEAD (reg:SF 32 $f0) (nil))",
                   "(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                  {});
    cfg.sideband.basic_block_live_at_start.erase(4);
    return cfg;
  };
  const RtlControlFlowGraph ret_pos = InvertDoCrossJump(make_ret_cfg(false), o2_prof);
  ASSERT_EQ(ret_pos.rpo_blocks.size(), 4u) << ret_pos.FormatSummary();
  EXPECT_TRUE(blk_has(ret_pos.rpo_blocks[1], "(set (mem:SF (reg:SI 7 a3)) (reg:SF 32 $f0))"))
      << ret_pos.FormatSummary();
  EXPECT_EQ(ret_pos.rpo_blocks[3].instructions.size(), 1u) << ret_pos.FormatSummary();

  const RtlControlFlowGraph ret_neg = InvertDoCrossJump(make_ret_cfg(true), o2_prof);
  ASSERT_EQ(ret_neg.rpo_blocks.size(), 4u) << ret_neg.FormatSummary();
  EXPECT_FALSE(blk_has(ret_neg.rpo_blocks[1], "(mem:SF (reg:SI 7 a3))")) << ret_neg.FormatSummary();
  EXPECT_EQ(ret_neg.rpo_blocks[3].instructions.size(), 2u) << ret_neg.FormatSummary();
}

TEST(DoCrossJumpUnitTest, CalleeSavedFprCrossBankReloadSuppressesSpuriousRegDead) {
  // Mirrors `reload1.c:1611-1890, 3606-3712, 5641-6130` + `jump.c:452-458`:
  // a spilled callee-saved FPR (`$f30` = `62`) used as a cross-bank GPR->FPR
  // (`mtc1`) input reload scratch register never carried `REG_DEAD` on its
  // arithmetic consumer in `.10.sched2`, so overwriting `$f30` in a subsequent
  // move MUST NOT restore `(REG_DEAD (reg:DF 62 $f30))` (positive). When the
  // `mtc1` move carries `(REG_DEAD (reg:DF 16 s0))` (real register move, not a
  // reload scratch), `RestoreConsumedDeathForRegMove` DOES restore
  // `(REG_DEAD (reg:DF 62 $f30))` (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto run_case = [&](bool mtc1_has_reg_dead_src) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {mtc1_has_reg_dead_src ? "(set (reg:DF 62 $f30) (reg:DF 16 s0)) "
                                           "(expr_list:REG_DEAD (reg:DF 16 s0) (nil))"
                                         : "(set (reg:DF 62 $f30) (reg:DF 16 s0))",
                   "(set (reg:DF 32 $f0) (plus:DF (reg:DF 62 $f30) (reg:DF 44 $f12))) "
                   "(expr_list:REG_DEAD (reg:DF 44 $f12) (nil))",
                   "(set (reg:DF 62 $f30) (reg:DF 46 $f14)) "
                   "(expr_list:REG_DEAD (reg:DF 46 $f14) (nil))",
                   "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 32 $f0) (reg:DF 62 $f30))) "
                   "(expr_list:REG_DEAD (reg:DF 62 $f30) (nil))",
                   "(use (reg/i:DF 32 $f0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                  {}),
    };
    cfg.sideband.basic_block_live_at_start = {{0, {16, 17, 29, 31, 44, 45, 46, 47}}};
    return InvertDoCrossJump(cfg, o2_prof);
  };

  const RtlControlFlowGraph pos = run_case(/*mtc1_has_reg_dead_src=*/false);
  ASSERT_GE(pos.rpo_blocks[0].instructions.size(), 2u) << pos.FormatSummary();
  EXPECT_EQ(pos.rpo_blocks[0].instructions[1].find("REG_DEAD (reg:DF 62 $f30)"), std::string::npos)
      << pos.FormatSummary();

  const RtlControlFlowGraph neg = run_case(/*mtc1_has_reg_dead_src=*/true);
  ASSERT_GE(neg.rpo_blocks[0].instructions.size(), 2u) << neg.FormatSummary();
  EXPECT_NE(neg.rpo_blocks[0].instructions[1].find("REG_DEAD (reg:DF 62 $f30)"), std::string::npos)
      << neg.FormatSummary();

  // Also verify `last_dying_read_idx` skips `kMove` cross-bank `mtc1` reload
  // scratches even when an earlier surviving `REG_DEAD $f30` is present, and
  // `IsCrossBankFprOutputReloadMove` covers callee-saved FPR `$f30` (`62`).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(set (reg:DF 62 $f30) (const_double:DF (cc0) 0 1071644672))",
                   "(set (reg:DF 34 $f2) (plus:DF (reg:DF 62 $f30) (reg:DF 44 $f12))) "
                   "(expr_list:REG_DEAD (reg:DF 62 $f30) (nil))",
                   "(set (reg:DF 62 $f30) (reg:DF 16 s0))",
                   "(set (reg:DF 32 $f0) (plus:DF (reg:DF 62 $f30) (reg:DF 44 $f12))) "
                   "(expr_list:REG_DEAD (reg:DF 44 $f12) (nil))",
                   "(set (reg:DF 62 $f30) (reg:DF 46 $f14)) "
                   "(expr_list:REG_DEAD (reg:DF 46 $f14) (nil))",
                   "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 32 $f0) (reg:DF 62 $f30))) "
                   "(expr_list:REG_DEAD (reg:DF 62 $f30) (nil))",
                   "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 32 $f0) (reg:DF 34 $f2))) "
                   "(expr_list:REG_DEAD (reg:DF 34 $f2) (nil))",
                   "(use (reg/i:DF 32 $f0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                  {}),
    };
    cfg.sideband.basic_block_live_at_start = {{0, {16, 17, 29, 31, 44, 45, 46, 47}}};
    const RtlControlFlowGraph lifted = InvertDoCrossJump(cfg, o2_prof);
    ASSERT_GE(lifted.rpo_blocks[0].instructions.size(), 4u) << lifted.FormatSummary();
    EXPECT_EQ(lifted.rpo_blocks[0].instructions[3].find("REG_DEAD (reg:DF 62 $f30)"),
              std::string::npos)
        << lifted.FormatSummary();
  }
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks = {
        MakeBlock(
            0, false,
            {"(set (reg:DF 62 $f30) (plus:DF (reg:DF 44 $f12) (reg:DF 46 $f14)))",
             "(set (reg:DF 16 s0) (reg:DF 62 $f30))", "(set (reg:DF 62 $f30) (reg:DF 46 $f14))",
             "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 44 $f12) (reg:DF 62 $f30))) "
             "(expr_list:REG_DEAD (reg:DF 62 $f30) (nil))",
             "(use (reg/i:DF 32 $f0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
            {}),
    };
    cfg.sideband.basic_block_live_at_start = {{0, {29, 31, 44, 45, 46, 47}}};
    const RtlControlFlowGraph lifted = InvertDoCrossJump(cfg, o2_prof);
    ASSERT_GE(lifted.rpo_blocks[0].instructions.size(), 2u) << lifted.FormatSummary();
    EXPECT_EQ(lifted.rpo_blocks[0].instructions[1].find("REG_DEAD (reg:DF 62 $f30)"),
              std::string::npos)
        << lifted.FormatSummary();
  }
}

TEST_F(InvertDoCrossJumpTest,
       RestoreNoopMovesConsumedDeathsSkipsLoopCarriedSpillReloadAndConstRemat) {
  // Mirrors `reload1.c:3445-3508, 5641-6130` + `jump.c:452-458`:
  // when a loop-carried proven spill slot (`[sp+28]`, never carrying
  // `REG_DEAD (mem [sp+28])`) is reloaded into `$s0` (`block_spill_regs`),
  // neither a loop-carried reload consumer nor a note-free constant
  // rematerialization consumer into `$s0` should receive a spurious
  // `REG_DEAD (reg:SI 16 s0)` from a later `(set s0 lo)` overwrite (positive).
  // When `$s0` is NOT a `block_spill_regs` register (negative), the same
  // constant-init consumer DOES receive restored `REG_DEAD (reg:SI 16 s0)`.
  const CompilationProfile o2_mips1{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"}};
  auto run_case = [&](bool with_loop_carried_spill_slot) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.sideband.frame_size_bytes = 96;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -96)))");
    for (int r = 16; r <= 23; ++r) {
      b0.AddPatternOnly(
          absl::StrFormat("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int %d))) (reg:SI %d))",
                          56 + 4 * (r - 16), r));
    }
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 88))) (reg:SI 30 $fp))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 92))) (reg:SI 31 ra))");
    if (with_loop_carried_spill_slot) {
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 4 a0))");
    }
    b0.AddPatternOnly("(set (reg:SI 8 t0) (const_int 0))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0, 1};
    b1.successors = {1, 2};
    if (with_loop_carried_spill_slot) {
      b1.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
      b1.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (reg:SI 16 s0)))");
    }
    b1.AddPatternOnly("(set (reg:SI 16 s0) (const_int 1))");
    const size_t const_cons_idx = b1.instructions.size();
    b1.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (reg:SI 16 s0)))");
    b1.AddPatternOnly(
        "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 8 t0) (reg:SI 5 a1))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )");
    b1.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 65 lo))");
    b1.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (reg:SI 16 s0)))");
    b1.AddPatternOnly(
        "(set (pc) (if_then_else (lt:SI (reg:SI 8 t0) (const_int 100)) (label_ref L1) (pc)))");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.predecessors = {1};
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 8 t0))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 92))))");
    b2.AddPatternOnly("(set (reg:SI 30 $fp) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 88))))");
    for (int r = 16; r <= 23; ++r) {
      b2.AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (mem:SI (plus:SI (reg:SI 29 sp) (const_int %d))))", r,
                          56 + 4 * (r - 16)));
    }
    b2.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 96)))");
    b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b2.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 29, 31}}, {1, {5, 8, 29, 31}}, {2, {8, 29, 31}}};
    const RtlControlFlowGraph lifted = InvertDoCrossJump(cfg, o2_mips1);
    return std::make_pair(lifted, const_cons_idx);
  };

  // Positive: loop-carried spill slot `[sp+28]` marks `$s0` in `block_spill_regs`,
  // suppressing spurious `REG_DEAD s0` on both the spill-reload consumer and the
  // note-free constant-remat consumer.
  {
    const auto [pos, const_cons_idx] = run_case(/*with_loop_carried_spill_slot=*/true);
    ASSERT_GE(pos.rpo_blocks.size(), 2u);
    EXPECT_EQ(pos.rpo_blocks[1].instructions[1].find("REG_DEAD (reg:SI 16 s0)"), std::string::npos)
        << pos.FormatSummary();
    EXPECT_EQ(pos.rpo_blocks[1].instructions[const_cons_idx].find("REG_DEAD (reg:SI 16 s0)"),
              std::string::npos)
        << pos.FormatSummary();
  }

  // Negative: without a proven spill slot reloaded into `$s0`, the constant-init
  // consumer DOES receive restored `REG_DEAD (reg:SI 16 s0)`.
  {
    const auto [neg, const_cons_idx] = run_case(/*with_loop_carried_spill_slot=*/false);
    ASSERT_GE(neg.rpo_blocks.size(), 2u);
    EXPECT_NE(neg.rpo_blocks[1].instructions[const_cons_idx].find("REG_DEAD (reg:SI 16 s0)"),
              std::string::npos)
        << neg.FormatSummary();
  }

  // Negative (store-only must NOT add to `block_spill_regs`): storing an
  // allocated local register `$s0` into proven spill slot `[sp+28]` (while
  // `[sp+28]` is only loaded into `$s1`, never `$s0`) must NOT place `$s0` in
  // `block_spill_regs` or suppress `REG_DEAD (reg:SI 16 s0)` restoration on a
  // subsequent constant-init web in `$s0`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.sideband.frame_size_bytes = 96;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -96)))");
    for (int r = 16; r <= 23; ++r) {
      b0.AddPatternOnly(
          absl::StrFormat("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int %d))) (reg:SI %d))",
                          56 + 4 * (r - 16), r));
    }
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 88))) (reg:SI 30 $fp))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 92))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (const_int 0))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0, 1};
    b1.successors = {1, 2};
    // Store `$s0` into `[sp+28]` and reload `[sp+28]` into `$s1` (not `$s0`).
    b1.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 8 t0) (const_int 3)))");
    b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 16 s0))");
    b1.AddPatternOnly("(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    b1.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (reg:SI 17 s1)))");
    // Subsequent constant-init web in `$s0` before `(set s0 lo)`.
    b1.AddPatternOnly("(set (reg:SI 16 s0) (const_int 1))");
    const size_t const_cons_idx = b1.instructions.size();
    b1.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (reg:SI 16 s0)))");
    b1.AddPatternOnly(
        "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 8 t0) (reg:SI 5 a1))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )");
    b1.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 65 lo))");
    b1.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (reg:SI 16 s0)))");
    b1.AddPatternOnly(
        "(set (pc) (if_then_else (lt:SI (reg:SI 8 t0) (const_int 100)) (label_ref L1) (pc)))");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.predecessors = {1};
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 8 t0))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 92))))");
    b2.AddPatternOnly("(set (reg:SI 30 $fp) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 88))))");
    for (int r = 16; r <= 23; ++r) {
      b2.AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (mem:SI (plus:SI (reg:SI 29 sp) (const_int %d))))", r,
                          56 + 4 * (r - 16)));
    }
    b2.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 96)))");
    b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b2.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 29, 31}}, {1, {5, 8, 29, 31}}, {2, {8, 29, 31}}};
    const RtlControlFlowGraph neg_store = InvertDoCrossJump(cfg, o2_mips1);
    ASSERT_GE(neg_store.rpo_blocks.size(), 2u);
    EXPECT_NE(neg_store.rpo_blocks[1].instructions[const_cons_idx].find("REG_DEAD (reg:SI 16 s0)"),
              std::string::npos)
        << neg_store.FormatSummary();
  }
}

TEST(DoCrossJumpTest, UnCrossJumpAbsorbsRmwDeadFallthroughTailWithSched2AchievablePreds) {
  // Mirrors `jump.c:1978, 2371-2563` + `sched.c:2373-2703`: a 2-insn
  // fallthrough cross-jump tail `(set v0 (+ v0 v1)) (REG_DEAD v1) (REG_DEAD v0) ;
  // (set (mem [+ fp 16]) v0) (REG_DEAD v0)` whose predecessors both define `v0`
  // and `v1` and remain `sched2`-achievable when expanded (even with a non-ALU
  // `fix_truncsfsi2` insn in one predecessor) is absorbed into both
  // predecessors while preserving notes verbatim (positive). When `v0` stays
  // live past the tail (no `REG_DEAD v0` on the store), the tail is NOT
  // absorbed (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_case = [&](bool v0_dies_in_tail) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.frame_size_bytes = 32;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1, 2};
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L2) (pc)))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    b1.successors = {3};
    b1.AddPatternOnly(
        "(set (reg:SI 3 v1) (sign_extend:SI (mem:HI (plus:SI (reg:SI 30 $fp) (const_int 10)))))");
    b1.AddPatternOnly(
        "(set (reg:SI 2 v0) (mem:SI (reg:SI 30 $fp))) (expr_list:REG_EQUIV (mem:SI (reg:SI 30 "
        "$fp)) (nil))");
    b1.AddPatternOnly("(set (pc) (label_ref L3))");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0};
    b2.successors = {3};
    b2.AddPatternOnly("(set (reg:SF 32 $f0) (mem:SF (plus:SI (reg:SI 30 $fp) (const_int 12))))");
    b2.AddPatternOnly(
        "(set (reg:SI 3 v1) (sign_extend:SI (mem:HI (plus:SI (reg:SI 30 $fp) (const_int 4)))))");
    b2.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (fix:SI (reg:SF 32 $f0))) (clobber (reg:SI 4 a0)) "
        "(clobber (reg:SF 34 $f2)) ] ) (expr_list:REG_DEAD (reg:SF 32 $f0) "
        "(expr_list:REG_UNUSED (reg:SI 4 a0) (expr_list:REG_UNUSED (reg:SF 34 $f2) (nil))))");
    b2.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b3;
    b3.id = 3;
    b3.has_label = true;
    b3.predecessors = {1, 2};
    b3.successors = {4};
    b3.AddPatternOnly(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1))) "
        "(expr_list:REG_EQUIV (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 16))) "
        "(expr_list:REG_DEAD (reg:SI 3 v1) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))))");
    b3.AddPatternOnly(
        v0_dies_in_tail ? "(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 16))) (reg:SI 2 v0)) "
                          "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))"
                        : "(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 16))) (reg:SI 2 v0))");
    b3.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b4;
    b4.id = 4;
    b4.has_label = true;
    b4.predecessors = {3};
    if (v0_dies_in_tail) {
      b4.AddPatternOnly("(set (reg/i:SI 2 v0) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 16))))");
    } else {
      b4.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 1)))");
    }
    b4.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b4.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2), std::move(b3), std::move(b4)};
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 29, 30}}, {1, {29, 30}}, {2, {29, 30}}, {3, {2, 3, 29, 30}}, {4, {29, 30}},
    };
    if (!v0_dies_in_tail) {
      cfg.sideband.basic_block_live_at_start[4].insert(2);
    }
    return InvertDoCrossJump(cfg, o2_prof);
  };

  // Positive: `B3` absorbed into `B1` and `B2` cleanly while preserving notes verbatim.
  const RtlControlFlowGraph pos = run_case(/*v0_dies_in_tail=*/true);
  ASSERT_EQ(pos.rpo_blocks.size(), 4u) << pos.FormatSummary();
  EXPECT_GE(pos.rpo_blocks[1].instructions.size(), 5u) << pos.FormatSummary();
  EXPECT_GE(pos.rpo_blocks[2].instructions.size(), 5u) << pos.FormatSummary();

  // Negative: `v0` stays live past `B3`, so `B3` is preserved as its own join block.
  const RtlControlFlowGraph neg = run_case(/*v0_dies_in_tail=*/false);
  EXPECT_EQ(neg.rpo_blocks.size(), 5u) << neg.FormatSummary();
}

TEST_F(InvertDoCrossJumpTest, RestoreNoopMoveConsumedDeadOnDyingCrossBankFprOutputReloadRmw) {
  // Mirrors `reload.c:1575-1606`, `reload1.c:5641-6639`, `flow.c:2506-2515`,
  // and `jump.c:452-458`: when a self-RMW FP producer (`$f24 = $f24 + $f26`)
  // is followed by a note-free cross-bank FPR->GPR output reload (`a2 = $f24`)
  // where `$f24` is dead after the move (overwritten by `$f24 = $f0` after a
  // call), `RestoreJump2ConsumedRegDeadNotes` must restore `(REG_DEAD $f24)`
  // onto the `plus` producer (not onto the cross-bank move) for both `DFmode`
  // and `SFmode`. Negative contrasts: when `$f24` remains live after the move
  // OR an intervening pure read of `$f24` sits between `plus` and the move,
  // `(REG_DEAD $f24)` must NOT be restored onto `plus`.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto make_cfg = [](bool is_df, bool keep_fpr_live_after_move, bool insert_intervening_read) {
    const std::string mode = is_df ? "DF" : "SF";
    const RtlMachineMode rmode = is_df ? RtlMachineMode::kDf : RtlMachineMode::kSf;
    std::vector<std::string> insns;
    insns.push_back("(set (reg:" + mode + " 56 $f24) (plus:" + mode + " (reg:" + mode +
                    " 56 $f24) (reg:" + mode + " 58 $f26)))");
    if (insert_intervening_read) {
      insns.push_back("(set (reg:" + mode + " 52 $f20) (plus:" + mode + " (reg:" + mode +
                      " 56 $f24) (reg:" + mode + " 58 $f26)))");
    }
    insns.push_back("(set (reg:" + mode + " 6 a2) (reg:" + mode + " 56 $f24))");
    if (keep_fpr_live_after_move) {
      insns.push_back("(set (reg:" + mode + " 52 $f20) (plus:" + mode + " (reg:" + mode +
                      " 56 $f24) (reg:" + mode + " 58 $f26)))");
    }
    const size_t call_idx = insns.size();
    insns.push_back("(parallel[ (set (reg:" + mode +
                    " 32 $f0) (call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 16))) "
                    "(clobber (reg:SI 31 ra)) ] )");
    insns.push_back("(set (reg:" + mode + " 56 $f24) (reg:" + mode +
                    " 32 $f0)) (expr_list:REG_DEAD (reg:" + mode + " 32 $f0) (nil))");
    insns.push_back("(set (reg/i:" + mode + " 32 $f0) (plus:" + mode + " (reg:" + mode +
                    " 56 $f24) (reg:" + mode + " 58 $f26)))");
    insns.push_back("(use (reg/i:" + mode + " 32 $f0))");
    insns.push_back("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks = {MakeBlock(0, false, std::move(insns), {})};
    cfg.rpo_blocks[0].rtl_insns[call_idx].has_explicit_call_fusage = true;
    cfg.rpo_blocks[0].rtl_insns[call_idx].call_fusage = {
        RtlExpr::MakeUse(RtlExpr::MakeReg(rmode, 6)),
    };
    cfg.sideband.basic_block_live_at_start[0] = {56, 58};
    if (is_df) {
      cfg.sideband.basic_block_live_at_start[0].insert(57);
      cfg.sideband.basic_block_live_at_start[0].insert(59);
    }
    return cfg;
  };

  // Positive 1 (`DFmode`) & Positive 2 (`SFmode`): `(REG_DEAD $f24)` restored onto
  // `plus` (`[0]`), NOT onto cross-bank `a2 = $f24` (`[1]`), and round-trips cleanly.
  for (bool is_df : {true, false}) {
    const std::string expected_dead =
        is_df ? "REG_DEAD (reg:DF 56 $f24)" : "REG_DEAD (reg:SF 56 $f24)";
    const RtlControlFlowGraph cfg =
        make_cfg(is_df, /*keep_fpr_live_after_move=*/false, /*insert_intervening_read=*/false);
    const RtlControlFlowGraph lifted = InvertDoCrossJump(cfg, o2_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    EXPECT_NE(lifted.rpo_blocks[0].instructions[0].find(expected_dead), std::string::npos)
        << lifted.rpo_blocks[0].instructions[0];
    EXPECT_EQ(lifted.rpo_blocks[0].instructions[1].find(expected_dead), std::string::npos)
        << lifted.rpo_blocks[0].instructions[1];
    const RightInverseResult res = verifier_.VerifyJump2CrossJumpStageRightInverse(cfg, lifted);
    EXPECT_TRUE(res.matches) << res.diff_detail << "\nlifted:\n" << lifted.FormatSummary();
  }

  // Negative 1: `$f24` remains live after `a2 = $f24` -> NO `REG_DEAD $f24` on `plus` (`[0]`).
  {
    const RtlControlFlowGraph cfg = make_cfg(/*is_df=*/true, /*keep_fpr_live_after_move=*/true,
                                             /*insert_intervening_read=*/false);
    const RtlControlFlowGraph lifted = InvertDoCrossJump(cfg, o2_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    EXPECT_EQ(lifted.rpo_blocks[0].instructions[0].find("REG_DEAD (reg:DF 56 $f24)"),
              std::string::npos)
        << lifted.rpo_blocks[0].instructions[0];
    EXPECT_NE(lifted.rpo_blocks[0].instructions[2].find("REG_DEAD (reg:DF 56 $f24)"),
              std::string::npos)
        << lifted.rpo_blocks[0].instructions[2];
  }

  // Negative 2: intervening pure read of `$f24` between `plus` and `a2 = $f24` clears
  // the cross-bank pending reload -> NO `REG_DEAD $f24` on `plus` (`[0]`).
  {
    const RtlControlFlowGraph cfg = make_cfg(/*is_df=*/true, /*keep_fpr_live_after_move=*/false,
                                             /*insert_intervening_read=*/true);
    const RtlControlFlowGraph lifted = InvertDoCrossJump(cfg, o2_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    EXPECT_EQ(lifted.rpo_blocks[0].instructions[0].find("REG_DEAD (reg:DF 56 $f24)"),
              std::string::npos)
        << lifted.rpo_blocks[0].instructions[0];
  }

  // Negative 3 (`reload1.c:5186-5238, 5276-5356, 5477-5493`,
  // `sched.c:3661-3947`): when `$f8` is a same-bank `reload_override_in`
  // scratch copied note-free from `$f6` (spilled to proven spill slot `[sp+44]`
  // either before or after the copy under `sched2`), `plus` consuming `$f8`
  // before cross-bank `a2 = $f8` must NOT receive a spurious
  // `(REG_DEAD (reg:SF 40 $f8))`.
  for (bool spill_sunk_after_copy : {false, true}) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.sideband.frame_size_bytes = 64;
    std::vector<std::string> insns = {
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -64)))",
        "(set (reg:SF 38 $f6) (mult:SF (reg:SF 38 $f6) (reg:SF 34 $f2))) "
        "(expr_list:REG_DEAD (reg:SF 38 $f6) (expr_list:REG_DEAD (reg:SF 34 $f2) (nil)))",
    };
    if (!spill_sunk_after_copy) {
      insns.push_back("(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SF 38 $f6))");
    }
    insns.push_back("(set (reg:SF 40 $f8) (reg:SF 38 $f6))");
    const size_t plus_idx = insns.size();
    insns.push_back(
        "(set (reg:SF 40 $f8) (plus:SF (reg:SF 32 $f0) (reg:SF 40 $f8))) "
        "(expr_list:REG_DEAD (reg:SF 32 $f0) (nil))");
    insns.push_back("(set (reg:SF 6 a2) (reg:SF 40 $f8))");
    if (spill_sunk_after_copy) {
      insns.push_back("(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SF 38 $f6))");
    }
    insns.push_back("(set (reg:SF 40 $f8) (reg:SF 5 a1))");
    insns.push_back(
        "(set (reg:SF 52 $f20) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 44)))) "
        "(expr_list:REG_DEAD (mem:SF (plus:SI (reg:SI 29 sp) (const_int 44))) (nil))");
    insns.push_back("(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 52 $f20) (reg:SF 40 $f8)))");
    insns.push_back("(use (reg/i:SF 32 $f0))");
    insns.push_back("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    cfg.rpo_blocks = {MakeBlock(0, false, std::move(insns), {})};
    cfg.sideband.basic_block_live_at_start[0] = {5, 29, 32, 34, 38};
    const RtlControlFlowGraph lifted = InvertDoCrossJump(cfg, o2_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    EXPECT_EQ(lifted.rpo_blocks[0].instructions[plus_idx].find("REG_DEAD (reg:SF 40 $f8)"),
              std::string::npos)
        << lifted.rpo_blocks[0].instructions[plus_idx];
  }

  // Negative 4 (cross-bank guard on `IsReloadSpillScratchConsumer`): a
  // note-free cross-bank move `(set (reg:SF 16 s0) (reg:SF 38 $f6))` from
  // spilled `$f6` is NOT a same-bank `reload_override_in` scratch copy, so a
  // dying read of `s0` before `s0` is overwritten by `(set s0 a1)` must still
  // restore `(REG_DEAD (reg:SF 16 s0))`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.sideband.frame_size_bytes = 64;
    cfg.rpo_blocks = {
        MakeBlock(
            0, false,
            {
                "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -64)))",
                "(set (reg:SF 38 $f6) (mult:SF (reg:SF 38 $f6) (reg:SF 34 $f2))) "
                "(expr_list:REG_DEAD (reg:SF 38 $f6) (expr_list:REG_DEAD (reg:SF 34 $f2) (nil)))",
                "(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SF 38 $f6))",
                "(set (reg:SF 16 s0) (reg:SF 38 $f6))",
                "(set (mem:SF (reg:SI 4 a0)) (reg:SF 16 s0))",
                "(set (reg:SF 16 s0) (reg:SF 5 a1))",
                "(set (reg:SF 52 $f20) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 44)))) "
                "(expr_list:REG_DEAD (mem:SF (plus:SI (reg:SI 29 sp) (const_int 44))) (nil))",
                "(set (mem:SF (plus:SI (reg:SI 4 a0) (const_int 4))) (reg:SF 16 s0))",
                "(set (reg/i:SF 32 $f0) (reg:SF 52 $f20))",
                "(use (reg/i:SF 32 $f0))",
                "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
            },
            {}),
    };
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 34, 38};
    const RtlControlFlowGraph lifted = InvertDoCrossJump(cfg, o2_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    EXPECT_NE(lifted.rpo_blocks[0].instructions[4].find("REG_DEAD (reg:SF 16 s0)"),
              std::string::npos)
        << lifted.rpo_blocks[0].instructions[4];
    const RightInverseResult res = verifier_.VerifyJump2CrossJumpStageRightInverse(cfg, lifted);
    EXPECT_TRUE(res.matches) << res.diff_detail << "\nlifted:\n" << lifted.FormatSummary();
  }
}

TEST_F(InvertDoCrossJumpTest, JoinUncrossJumpChoicePointPositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};

  // Positive: join block 3 starts with a Case-5b unit-latency GPR ALU fed by
  // both predecessors' trailing unit-latency ALU (`reg_dead_len == 0`).
  // `alt = 0` un-cross-jumps into blocks 1 and 2 and emits a 2-alternative
  // `ChoicePoint` scoped to `{1, 2, 3}`; `alt = 1` keeps block 3 un-split.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
                   "(label_ref L0) (pc)))"},
                  {2, 1}),
        MakeBlock(1, false,
                  {
                      "(set (reg:SI 3 v1) (minus:SI (reg:SI 5 a1) (reg:SI 6 a2)))",
                      "(set (pc) (label_ref L1))",
                  },
                  {3}),
        MakeBlock(2, true,
                  {
                      "(set (reg:SI 3 v1) (xor:SI (reg:SI 5 a1) (reg:SI 6 a2)))",
                  },
                  {3}),
        MakeBlock(3, true,
                  {
                      "(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (reg:SI 6 a2)))",
                      "(set (reg:SI 2 v0) (reg:SI 3 v1))",
                      "(use (reg/i:SI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };

    std::vector<ChoicePoint> choices;
    const RtlControlFlowGraph alt0 = InvertDoCrossJumpWithChoices(
        cfg, o2_prof, /*assignments=*/{}, /*out_provenance=*/nullptr, &choices);
    ASSERT_EQ(alt0.rpo_blocks.size(), 4u);
    EXPECT_EQ(alt0.rpo_blocks[1].instructions.size(), 3u);
    EXPECT_EQ(alt0.rpo_blocks[2].instructions.size(), 2u);
    EXPECT_EQ(alt0.rpo_blocks[3].instructions.size(), 2u);

    const ChoicePoint* join_cp = nullptr;
    for (const ChoicePoint& cp : choices) {
      if (cp.debug_label == "stage2_join_uncross_b3") {
        join_cp = &cp;
        break;
      }
    }
    ASSERT_NE(join_cp, nullptr);
    EXPECT_EQ(join_cp->stage, PipelineStage::kStage2Jump2CrossJump);
    EXPECT_EQ(join_cp->num_alternatives, 2u);
    EXPECT_TRUE(join_cp->scope.block_indices.contains(1u));
    EXPECT_TRUE(join_cp->scope.block_indices.contains(2u));
    EXPECT_TRUE(join_cp->scope.block_indices.contains(3u));

    StageAssignments assign;
    assign[join_cp->choice_id] = 1u;
    const RtlControlFlowGraph alt1 = InvertDoCrossJumpWithChoices(
        cfg, o2_prof, assign, /*out_provenance=*/nullptr, /*out_choices=*/nullptr);
    ASSERT_EQ(alt1.rpo_blocks.size(), 4u);
    EXPECT_EQ(alt1.rpo_blocks[1].instructions.size(), 2u);
    EXPECT_EQ(alt1.rpo_blocks[2].instructions.size(), 1u);
    EXPECT_EQ(alt1.rpo_blocks[3].instructions.size(), 3u);
    EXPECT_NE(alt1.rpo_blocks[3].instructions[0].find("(plus:SI (reg:SI 3 v1) (reg:SI 6 a2))"),
              std::string::npos);

    const RightInverseResult res1 = verifier_.VerifyJump2CrossJumpStageRightInverse(cfg, alt1);
    EXPECT_TRUE(res1.matches) << res1.diff_detail;
  }

  // Negative: when the join block's shared prefix has an explicit surviving
  // `REG_DEAD` proof (`reg_dead_len > 0`) or is not un-cross-jumped, no
  // `stage2_join_uncross` `ChoicePoint` is emitted.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
                   "(label_ref L0) (pc)))"},
                  {2, 1}),
        MakeBlock(1, false,
                  {
                      "(set (reg:SI 3 v1) (const_int 10))",
                      "(set (pc) (label_ref L1))",
                  },
                  {3}),
        MakeBlock(2, true,
                  {
                      "(set (reg:SI 3 v1) (const_int 20))",
                  },
                  {3}),
        MakeBlock(3, true,
                  {
                      "(set (reg:SI 2 v0) (reg:SI 3 v1))",
                      "(use (reg/i:SI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    std::vector<ChoicePoint> choices;
    (void)InvertDoCrossJumpWithChoices(cfg, o2_prof, /*assignments=*/{},
                                       /*out_provenance=*/nullptr, &choices);
    for (const ChoicePoint& cp : choices) {
      EXPECT_EQ(cp.debug_label.find("stage2_join_uncross"), std::string::npos) << cp.debug_label;
    }
  }
}

TEST_F(InvertDoCrossJumpTest,
       UnCrossJumpsProvenByJumpChainBlockedIdenticalPredTailsAndChainedJoin) {
  // Mirrors `jump.c:1978-2001, 2371-2432`: when two unconditional-jump
  // predecessors (`B1`, `B2`) of `join_b` (`B5`) still share `>= 2` identical
  // trailing cross-jumpable insns before `(set (pc) (label_ref L3))`, `jump2`
  // could only have skipped merging `B1`/`B2` if `L3` was newly synthesized
  // (`INSN_UID >= max_uid`), proving `B5`'s leading insn was cross-jumped.
  // Moreover, when fallthrough pred `B4` had only its head peeled for an
  // earlier join (`B3`/`B3b -> B4`), `modified_head[B4]` must NOT block
  // peeling `B5` into `B4`'s untouched tail.
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto build_cfg = [](bool identical_pred_tails) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
                   "(label_ref L0) (pc)))"},
                  {2, 1}),
        MakeBlock(1, false,
                  {
                      "(set (reg:SI 3 v1) (mem:SI (reg:SI 16 s0)))",
                      "(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 16 s0) (const_int 4))))",
                      "(set (pc) (label_ref L2))",
                  },
                  {5}),
        MakeBlock(2, true,
                  {"(set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) "
                   "(label_ref L1) (pc)))"},
                  {4, 3}),
        MakeBlock(3, false,
                  {
                      identical_pred_tails ? "(set (reg:SI 3 v1) (mem:SI (reg:SI 16 s0)))"
                                           : "(set (reg:SI 3 v1) (const_int 99))",
                      "(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 16 s0) (const_int 4))))",
                      "(set (pc) (label_ref L2))",
                  },
                  {5}),
        MakeBlock(4, true,
                  {
                      "(set (reg:SI 3 v1) (plus:SI (reg:SI 6 a2) (const_int 1)))",
                      "(set (reg:SI 2 v0) (plus:SI (reg:SI 7 a3) (const_int 2)))",
                  },
                  {5}),
        MakeBlock(5, true,
                  {
                      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 3 v1) (reg:SI 2 v0)))",
                      "(use (reg/i:SI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    return cfg;
  };

  // Positive: identical 2-insn tails in `B1` and `B3` prove `B5`'s leading
  // `plus` was cross-jumped; un-cross-jumping peels it into `B1`, `B3`, `B4`
  // with zero `stage2_join_uncross` `ChoicePoint`s and satisfies live replay.
  {
    const RtlControlFlowGraph cfg = build_cfg(/*identical_pred_tails=*/true);
    std::vector<ChoicePoint> choices;
    const RtlControlFlowGraph lifted = InvertDoCrossJumpWithChoices(
        cfg, o1_prof, /*assignments=*/{}, /*out_provenance=*/nullptr, &choices);
    ASSERT_EQ(lifted.rpo_blocks.size(), 6u);
    EXPECT_EQ(lifted.rpo_blocks[5].instructions.size(), 2u);
    EXPECT_EQ(lifted.rpo_blocks[5].instructions[0], "(use (reg/i:SI 2 v0))");
    EXPECT_EQ(lifted.rpo_blocks[1].instructions.size(), 4u);
    EXPECT_EQ(lifted.rpo_blocks[3].instructions.size(), 4u);
    EXPECT_EQ(lifted.rpo_blocks[4].instructions.size(), 3u);
    for (const ChoicePoint& cp : choices) {
      EXPECT_EQ(cp.debug_label.find("stage2_join_uncross"), std::string::npos) << cp.debug_label;
    }
    const RightInverseResult res = verifier_.VerifyJump2CrossJumpStageRightInverse(cfg, lifted);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Negative 1: when `B1` and `B3` share only 1 trailing insn (not preceded by
  // a block-head label), there is no `jump_chain`-blocked proof and `B5` stays
  // un-split.
  {
    const RtlControlFlowGraph cfg = build_cfg(/*identical_pred_tails=*/false);
    const RtlControlFlowGraph lifted = InvertDoCrossJumpWithChoices(
        cfg, o1_prof, /*assignments=*/{}, /*out_provenance=*/nullptr, /*out_choices=*/nullptr);
    ASSERT_EQ(lifted.rpo_blocks.size(), 6u);
    EXPECT_EQ(lifted.rpo_blocks[5].instructions.size(), 3u);
  }

  // Negative 2: when `B1` and `B3` originally jumped to an absorbed
  // pure-fallthrough store block `B5` (redirected to `B6` by
  // `UnCrossJumpChainedPureFallthroughStoreTails`), their identical tails are
  // witnesses for `B5`, NOT `B6`; `B6`'s leading `xor` must NOT be peeled.
  {
    const CompilationProfile o2_prof{.optimize_level = 2,
                                     .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
                   "(label_ref L0) (pc)))"},
                  {2, 1}),
        MakeBlock(1, false,
                  {
                      "(set (reg:SI 2 v0) (ashift:SI (reg:SI 16 s0) (const_int 2)))",
                      "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 17 s1)))",
                      "(set (pc) (label_ref L2))",
                  },
                  {5}),
        MakeBlock(2, true,
                  {"(set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) "
                   "(label_ref L1) (pc)))"},
                  {4, 3}),
        MakeBlock(3, false,
                  {
                      "(set (reg:SI 2 v0) (ashift:SI (reg:SI 16 s0) (const_int 2)))",
                      "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 17 s1)))",
                      "(set (pc) (label_ref L2))",
                  },
                  {5}),
        MakeBlock(4, true,
                  {
                      "(set (reg:SI 2 v0) (plus:SI (reg:SI 6 a2) (reg:SI 17 s1)))",
                  },
                  {5}),
        MakeBlock(5, true,
                  {
                      "(set (mem:SI (reg:SI 2 v0)) (reg:SI 5 a1)) "
                      "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                  },
                  {6}),
        MakeBlock(6, true,
                  {
                      "(set (reg:SI 3 v1) (xor:SI (reg:SI 18 s2) (const_int 8)))",
                      "(set (reg/i:SI 2 v0) (eq:SI (reg:SI 3 v1) (const_int 0)))",
                      "(use (reg/i:SI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 6, 16, 17, 18}},
        {1, {5, 16, 17, 18}},
        {2, {5, 6, 16, 17, 18}},
        {3, {5, 16, 17, 18}},
        {4, {5, 6, 17, 18}},
        {5, {2, 5, 18}},
        {6, {18}},
    };
    const RtlControlFlowGraph lifted = InvertDoCrossJumpWithChoices(
        cfg, o2_prof, /*assignments=*/{}, /*out_provenance=*/nullptr, /*out_choices=*/nullptr);
    // `B5` is absorbed into `B1`, `B3`, `B4` leaving 6 blocks (`B0..B4`, `B5`=old `B6`),
    // and `B6`'s leading `xor` stays at the head of the final join block.
    ASSERT_EQ(lifted.rpo_blocks.size(), 6u) << lifted.FormatSummary();
    EXPECT_EQ(lifted.rpo_blocks[5].instructions.size(), 4u) << lifted.FormatSummary();
    EXPECT_EQ(lifted.rpo_blocks[5].instructions[0],
              "(set (reg:SI 3 v1) (xor:SI (reg:SI 18 s2) (const_int 8)))");
  }

  // Negative 3 (`jump.c:2406-2413` `GET_CODE == CODE_LABEL`): a 1-insn
  // label-less fallthrough jump predecessor (`has_label = false`,
  // `predecessors = {0}`) sharing 1 trailing insn with another jump pred has
  // NO `CODE_LABEL` before it, so it must NOT trigger `jump_chain_blocked_proof`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
                   "(label_ref L0) (pc)))"},
                  {2, 1}),
        MakeBlock(1, /*has_label=*/false,
                  {
                      "(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 16 s0) (const_int 4))))",
                      "(set (pc) (label_ref L2))",
                  },
                  {5}),
        MakeBlock(2, true,
                  {"(set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) "
                   "(label_ref L1) (pc)))"},
                  {4, 3}),
        MakeBlock(3, /*has_label=*/false,
                  {
                      "(set (reg:SI 3 v1) (const_int 99))",
                      "(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 16 s0) (const_int 4))))",
                      "(set (pc) (label_ref L2))",
                  },
                  {5}),
        MakeBlock(4, true,
                  {
                      "(set (reg:SI 3 v1) (plus:SI (reg:SI 6 a2) (const_int 1)))",
                      "(set (reg:SI 2 v0) (plus:SI (reg:SI 7 a3) (const_int 2)))",
                  },
                  {5}),
        MakeBlock(5, true,
                  {
                      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 3 v1) (reg:SI 2 v0)))",
                      "(use (reg/i:SI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[3].predecessors = {2};
    const RtlControlFlowGraph lifted = InvertDoCrossJumpWithChoices(
        cfg, o1_prof, /*assignments=*/{}, /*out_provenance=*/nullptr, /*out_choices=*/nullptr);
    ASSERT_EQ(lifted.rpo_blocks.size(), 6u) << lifted.FormatSummary();
    EXPECT_EQ(lifted.rpo_blocks[5].instructions.size(), 3u) << lifted.FormatSummary();
  }
}

TEST_F(InvertDoCrossJumpTest, RestoreConsumedDeathHandlesMfhiOutputReloadAndSkipsAlreadyRestored) {
  // Mirrors `jump.c:427-463` + `reload1.c:6102-6130, 6237-6493`:
  // - Positive: an `mfhi` output reload (`64 hi` dead after `mfhi`, no
  //   `REG_DEAD 64 hi` or `REG_DEAD mem` on its consumer) is NOT a cross-bank
  //   input reload scratch, so its consumer regains `REG_DEAD (reg:SI 3 v1)`
  //   and a subsequent `mfhi` never re-selects an instruction that already
  //   received a restored `REG_DEAD (reg:SI 3 v1)`.
  // - Negative: when the consumer carries `REG_DEAD (reg:SI 64 hi)` (an input
  //   reload of a `HI_REG`-allocated pseudo on MIPS where
  //   `PRESERVE_DEATH_INFO_REGNO_P` is undefined), the consumer never had
  //   `REG_DEAD (reg:SI 3 v1)` and must not acquire one.
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips1"}};

  auto make_cfg = [](bool consumer_is_hi_input_reload) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.sideband.frame_size_bytes = 32;
    std::vector<std::string> insns = {
        "(set (reg:SI 3 v1) (plus:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
        "(set (reg:SI 3 v1) (lshiftrt:SI (reg:SI 3 v1) (const_int 2)))",
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 3 v1))",
        "(parallel[ (set (reg:SI 64 hi) (truncate:SI (lshiftrt:DI (mult:DI "
        "(zero_extend:DI (reg:SI 6 a2)) (zero_extend:DI (reg:SI 7 a3))) (const_int 32)))) "
        "(clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] )",
        "(set (reg:SI 3 v1) (reg:SI 64 hi))",
        consumer_is_hi_input_reload
            ? "(set (reg:SI 16 s0) (lshiftrt:SI (reg:SI 3 v1) (const_int 3))) "
              "(expr_list:REG_DEAD (reg:SI 64 hi) (nil))"
            : "(set (reg:SI 16 s0) (lshiftrt:SI (reg:SI 3 v1) (const_int 3)))",
        "(parallel[ (set (reg:SI 64 hi) (truncate:SI (lshiftrt:DI (mult:DI "
        "(zero_extend:DI (reg:SI 6 a2)) (zero_extend:DI (reg:SI 5 a1))) (const_int 32)))) "
        "(clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] )",
        "(set (reg:SI 3 v1) (reg:SI 64 hi))",
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 3 v1))) "
        "(expr_list:REG_DEAD (reg:SI 16 s0) (expr_list:REG_DEAD (reg:SI 3 v1) (nil)))",
        "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))",
        "(set (reg/i:SI 2 v0) (plus:SI (reg/i:SI 2 v0) (reg:SI 8 t0))) "
        "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (nil))",
        "(use (reg/i:SI 2 v0))",
        "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
    };
    cfg.rpo_blocks = {MakeBlock(0, false, std::move(insns), {})};
    cfg.sideband.basic_block_live_at_start = {{0, {3, 4, 5, 6, 7}}};
    return cfg;
  };

  {
    const RtlControlFlowGraph pos =
        InvertDoCrossJump(make_cfg(/*consumer_is_hi_input_reload=*/false), o1_prof);
    ASSERT_EQ(pos.rpo_blocks.size(), 1u);
    ASSERT_EQ(pos.rpo_blocks[0].instructions.size(), 13u);
    EXPECT_NE(pos.rpo_blocks[0].instructions[1].find("REG_DEAD (reg:SI 3 v1)"), std::string::npos)
        << pos.FormatSummary();
    EXPECT_NE(pos.rpo_blocks[0].instructions[5].find("REG_DEAD (reg:SI 3 v1)"), std::string::npos)
        << pos.FormatSummary();
  }

  {
    const RtlControlFlowGraph neg =
        InvertDoCrossJump(make_cfg(/*consumer_is_hi_input_reload=*/true), o1_prof);
    ASSERT_EQ(neg.rpo_blocks.size(), 1u);
    ASSERT_EQ(neg.rpo_blocks[0].instructions.size(), 13u);
    EXPECT_EQ(neg.rpo_blocks[0].instructions[5].find("REG_DEAD (reg:SI 3 v1)"), std::string::npos)
        << neg.FormatSummary();
    EXPECT_NE(neg.rpo_blocks[0].instructions[5].find("REG_DEAD (reg:SI 64 hi)"), std::string::npos)
        << neg.FormatSummary();
    // Because `instructions[1]` already received a restored `REG_DEAD 3 v1`
    // from `instructions[4]`, `instructions[7]` skips `instructions[1]` and
    // preserves `instructions[0]`'s surviving `REG_DEAD 3 v1` by duplicating it.
    const size_t first_pos = neg.rpo_blocks[0].instructions[0].find("REG_DEAD (reg:SI 3 v1)");
    ASSERT_NE(first_pos, std::string::npos) << neg.FormatSummary();
    EXPECT_NE(neg.rpo_blocks[0].instructions[0].find("REG_DEAD (reg:SI 3 v1)", first_pos + 1),
              std::string::npos)
        << neg.FormatSummary();
  }
}

TEST_F(InvertDoCrossJumpTest, UnCrossJumpsNestedJumpChainPureFallthroughStoreTails) {
  // Mirrors `jump.c:1985, 2391-2393` (`find_cross_jump` scanning past
  // `CODE_LABEL`s and `INSN_UID(JUMP_LABEL) >= max_uid` blocking cross-jumps
  // between identical jump predecessors): when `join_b` (`B5`) is a pure
  // fallthrough store tail whose fallthrough predecessor `inner_b` (`B4`) is
  // itself a jump-chain-proved pure-fallthrough join of identical jump
  // predecessors (`B1`, `B3`), `FindNestedJumpChainFallthroughPred` allows
  // `UnCrossJumpChainedPureFallthroughStoreTails` to un-cross-jump `B5` into
  // `B2` and `B4`'s predecessors (positive). When `B1` and `B3` have distinct
  // tails so `B4` is NOT a jump-chain-blocked join, `B5` stays intact (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto make_cfg = [](bool identical_inner_preds) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
                   "(label_ref L1) (pc)))"},
                  {2, 1}),
        MakeBlock(1, false,
                  {"(set (reg:SI 9 t1) (plus:SI (reg:SI 5 a1) (const_int 7)))",
                   "(set (pc) (label_ref L5))"},
                  {8}),
        MakeBlock(2, true,
                  {"(set (pc) (if_then_else (eq:SI (reg:SI 6 a2) (const_int 0)) "
                   "(label_ref L2) (pc)))"},
                  {4, 3}),
        MakeBlock(3, false,
                  {"(set (reg:SI 8 t0) (plus:SI (reg:SI 5 a1) (const_int 1)))",
                   "(set (reg:SI 8 t0) (xor:SI (reg:SI 8 t0) (const_int 3)))",
                   "(set (pc) (label_ref L4))"},
                  {7}),
        MakeBlock(4, true,
                  {"(set (pc) (if_then_else (eq:SI (reg:SI 7 a3) (const_int 0)) "
                   "(label_ref L3) (pc)))"},
                  {6, 5}),
        MakeBlock(
            5, false,
            {identical_inner_preds ? "(set (reg:SI 8 t0) (plus:SI (reg:SI 5 a1) (const_int 1)))"
                                   : "(set (reg:SI 8 t0) (plus:SI (reg:SI 5 a1) (const_int 4)))",
             identical_inner_preds ? "(set (reg:SI 8 t0) (xor:SI (reg:SI 8 t0) (const_int 3)))"
                                   : "(set (reg:SI 8 t0) (xor:SI (reg:SI 8 t0) (const_int 9)))",
             "(set (pc) (label_ref L4))"},
            {7}),
        MakeBlock(6, true, {"(set (reg:SI 8 t0) (plus:SI (reg:SI 5 a1) (const_int 5)))"}, {7}),
        MakeBlock(7, true,
                  {"(set (reg:SF 34 $f2) (float:SF (reg:SI 8 t0))) "
                   "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))"},
                  {8}),
        MakeBlock(8, true,
                  {"(set (reg:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 34 $f2))) "
                   "(expr_list:REG_DEAD (reg:SF 34 $f2) (nil))"},
                  {9}),
        MakeBlock(9, true,
                  {"(set (reg/i:SF 32 $f0) (reg:SF 32 $f0))", "(use (reg/i:SF 32 $f0))",
                   "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                  {}),
    };
    cfg.rpo_blocks[1].instructions[0] =
        "(set (reg:SF 34 $f2) (mult:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))";
    cfg.rpo_blocks[1].SyncRtlInsnsFromInstructions();
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 6, 7, 32, 44, 46}},
        {1, {32, 44, 46}},
        {2, {5, 6, 7, 32, 44, 46}},
        {3, {5, 32, 44, 46}},
        {4, {5, 7, 32, 44, 46}},
        {5, {5, 32, 44, 46}},
        {6, {5, 32, 44, 46}},
        {7, {8, 32, 44, 46}},
        {8, {32, 34}},
        {9, {32}},
    };
    return cfg;
  };

  {
    const RtlControlFlowGraph pos_cfg = make_cfg(/*identical_inner_preds=*/true);
    const RtlControlFlowGraph lifted = InvertDoCrossJump(pos_cfg, o2_prof);
    // `B7`/`B8` (`float:SF`/`plus:SF` tail) are absorbed/un-cross-jumped across the nested chain.
    EXPECT_LT(lifted.rpo_blocks.size(), pos_cfg.rpo_blocks.size()) << lifted.FormatSummary();
  }

  {
    const RtlControlFlowGraph neg_cfg = make_cfg(/*identical_inner_preds=*/false);
    const RtlControlFlowGraph lifted = InvertDoCrossJump(neg_cfg, o2_prof);
    EXPECT_EQ(lifted.rpo_blocks.size(), neg_cfg.rpo_blocks.size()) << lifted.FormatSummary();
  }
}

TEST_F(InvertDoCrossJumpTest, UncrossJumpO1TrailingLoadToUnitGprAluPrefix) {
  // Mirrors `toplev.c:3105-3127`, `jump.c:1978, 2371-2563`,
  // `local-alloc.c:470-478`, and `global.c:383-395`: at `-O1` (`!runs_sched2`),
  // a 1-insn unit-latency GPR ALU join prefix consuming a dying allocatable GPR
  // written by every predecessor's trailing `InsnType::kLoad` is un-cross-jumped
  // back into each predecessor with a 2-alt `kStage2JoinUncrossJumpChoicePrefix`
  // `ChoicePoint`.
  const CompilationProfile o1_prof{1, {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"}, {}};
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}, {}};

  auto make_cfg = [](bool both_preds_end_with_load, bool include_reg_dead) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks.resize(4);

    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1, 2};
    b0.AddPatternOnly("(set (reg:SI 7 a3) (const_int 0))");
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L2) (pc)))");
    b0.SyncRtlInsnsFromInstructions();

    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.successors = {3};
    b1.AddPatternOnly(
        "(set (reg:SI 2 v0) (sign_extend:SI (mem/s:HI (plus:SI (reg:SI 16 s0) (const_int 12)))))");
    b1.AddPatternOnly("(set (pc) (label_ref L3))");
    b1.SyncRtlInsnsFromInstructions();

    auto& b2 = cfg.rpo_blocks[2];
    b2.id = 2;
    b2.has_label = true;
    b2.successors = {3};
    if (both_preds_end_with_load) {
      b2.AddPatternOnly(
          "(set (reg:SI 2 v0) (sign_extend:SI (mem/s:HI (plus:SI (reg:SI 4 a0) (const_int 10)))))");
    } else {
      b2.AddPatternOnly("(set (reg:SI 2 v0) (const_int 7))");
    }
    b2.SyncRtlInsnsFromInstructions();

    auto& b3 = cfg.rpo_blocks[3];
    b3.id = 3;
    b3.has_label = true;
    b3.AddPatternOnly(include_reg_dead
                          ? "(set (reg:SI 7 a3) (plus:SI (reg:SI 7 a3) (reg:SI 2 v0))) "
                            "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))"
                          : "(set (reg:SI 7 a3) (plus:SI (reg:SI 7 a3) (reg:SI 2 v0)))");
    b3.AddPatternOnly("(set (reg:SI 2 v0) (sign_extend:SI (mem/s:HI (reg:SI 17 s1))))");
    b3.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 7 a3) (reg:SI 2 v0)))");
    b3.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b3.SyncRtlInsnsFromInstructions();

    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 16, 17}},
        {1, {7, 16, 17}},
        {2, {4, 7, 17}},
        {3, {2, 7, 17}},
    };
    return cfg;
  };

  // Positive (`-O1`, both preds end with `kLoad` defining `$2`, `REG_DEAD $2`):
  // `addu $7, $7, $2` un-cross-jumps into `B1` and `B2` with a 2-alt ChoicePoint.
  {
    const RtlControlFlowGraph pos = make_cfg(/*both_preds_end_with_load=*/true,
                                             /*include_reg_dead=*/true);
    std::vector<ChoicePoint> choices;
    const RtlControlFlowGraph lifted =
        InvertDoCrossJumpWithChoices(pos, o1_prof, StageAssignments{}, nullptr, &choices);
    EXPECT_EQ(lifted.rpo_blocks[3].instructions.size(), 3u) << lifted.FormatSummary();
    EXPECT_EQ(lifted.rpo_blocks[1].instructions.size(), 3u) << lifted.FormatSummary();
    EXPECT_EQ(lifted.rpo_blocks[2].instructions.size(), 2u) << lifted.FormatSummary();
    const bool has_choice = std::any_of(choices.begin(), choices.end(), [](const ChoicePoint& cp) {
      return cp.stage == PipelineStage::kStage2Jump2CrossJump && cp.num_alternatives == 2;
    });
    EXPECT_TRUE(has_choice);
    // Applying `alt=1` keeps the prefix in the join block.
    StageAssignments alt1;
    for (const ChoicePoint& cp : choices) {
      if (cp.stage == PipelineStage::kStage2Jump2CrossJump) {
        alt1[cp.choice_id] = 1;
      }
    }
    const RtlControlFlowGraph kept = InvertDoCrossJumpWithChoices(pos, o1_prof, alt1);
    EXPECT_EQ(kept.rpo_blocks[3].instructions.size(), 4u) << kept.FormatSummary();
  }

  // Negative 1: second predecessor ends with `const_int` load-immediate, not `kLoad`.
  {
    const RtlControlFlowGraph neg = make_cfg(/*both_preds_end_with_load=*/false,
                                             /*include_reg_dead=*/true);
    const RtlControlFlowGraph lifted = InvertDoCrossJump(neg, o1_prof);
    EXPECT_EQ(lifted.rpo_blocks[3].instructions.size(), 4u) << lifted.FormatSummary();
  }

  // Negative 2: missing `REG_DEAD (reg:SI 2 v0)` on the join ALU insn.
  {
    const RtlControlFlowGraph neg = make_cfg(/*both_preds_end_with_load=*/true,
                                             /*include_reg_dead=*/false);
    const RtlControlFlowGraph lifted = InvertDoCrossJump(neg, o1_prof);
    EXPECT_EQ(lifted.rpo_blocks[3].instructions.size(), 4u) << lifted.FormatSummary();
  }

  // Negative 3: `-O2` (`runs_sched2 == true`) does not fire the `-O1` load rule.
  {
    const RtlControlFlowGraph neg = make_cfg(/*both_preds_end_with_load=*/true,
                                             /*include_reg_dead=*/true);
    const RtlControlFlowGraph lifted = InvertDoCrossJump(neg, o2_prof);
    EXPECT_EQ(lifted.rpo_blocks[3].instructions.size(), 4u) << lifted.FormatSummary();
  }
}

TEST_F(InvertDoCrossJumpTest, RestoreConsumedDeathSkipsNarrowingSubregAndCrossBankDiPairMoves) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto make_cfg = [&](const std::string& move_insn) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.sideband.is_leaf_function = true;
    std::vector<std::string> b0_insns = {
        "(set (reg:SI 8 t0) (reg:SI 4 a0))",
        "(set (reg:SI 9 t1) (reg:SI 5 a1))",
        // Earlier `(reg:DI 8 t0)` reader `prev` (index 2): word 9 stays live
        // across `move_insn` (index 3) into the `DImode` return consumer, while
        // word 8 (`dreg = 8`) is overwritten by `move_insn`.
        "(set (mem:DI (reg:SI 6 a2)) (reg:DI 8 t0))",
        move_insn,
        "(set (reg/i:DI 2 v0) (reg:DI 8 t0))",
        "(use (reg/i:DI 2 v0))",
        "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
    };
    cfg.rpo_blocks = {MakeBlock(0, false, std::move(b0_insns), {})};
    return cfg;
  };

  // Positive 1: narrowing `(set (subreg:SI (reg:DI 8 t0) 0) (reg:SI 10 t2))`
  // without `REG_NO_CONFLICT` must NOT attach `REG_DEAD (reg:SI 8 t0)` to `prev`.
  {
    const RtlControlFlowGraph pos = make_cfg(
        "(set (subreg:SI (reg:DI 8 t0) 0) (reg:SI 10 t2)) "
        "(expr_list:REG_DEAD (reg:SI 10 t2) (nil))");
    const RtlControlFlowGraph lifted = InvertDoCrossJump(pos, o2_prof);
    ASSERT_GT(lifted.rpo_blocks[0].instructions.size(), 3u);
    EXPECT_EQ(lifted.rpo_blocks[0].instructions[2].find("REG_DEAD (reg:SI 8 t0)"),
              std::string::npos)
        << lifted.FormatSummary();
  }

  // Positive 2: cross-bank `(set (reg:SF 8 t0) (reg:SF 32 $f0))` into live
  // `DImode` pair `(8, 9)` must NOT attach `REG_DEAD (reg:SI 8 t0)` to `prev`.
  {
    const RtlControlFlowGraph pos =
        make_cfg("(set (reg:SF 8 t0) (reg:SF 32 $f0)) (expr_list:REG_DEAD (reg:SF 32 $f0) (nil))");
    const RtlControlFlowGraph lifted = InvertDoCrossJump(pos, o2_prof);
    ASSERT_GT(lifted.rpo_blocks[0].instructions.size(), 3u);
    EXPECT_EQ(lifted.rpo_blocks[0].instructions[2].find("REG_DEAD (reg:SI 8 t0)"),
              std::string::npos)
        << lifted.FormatSummary();
  }

  // Negative 1: plain `SImode` register move `(set (reg:SI 8 t0) (reg:SI 10 t2))`
  // DOES restore `REG_DEAD (reg:SI 8 t0)` on `prev`.
  {
    const RtlControlFlowGraph neg =
        make_cfg("(set (reg:SI 8 t0) (reg:SI 10 t2)) (expr_list:REG_DEAD (reg:SI 10 t2) (nil))");
    const RtlControlFlowGraph lifted = InvertDoCrossJump(neg, o2_prof);
    ASSERT_GT(lifted.rpo_blocks[0].instructions.size(), 3u);
    EXPECT_NE(lifted.rpo_blocks[0].instructions[2].find("REG_DEAD (reg:SI 8 t0)"),
              std::string::npos)
        << lifted.FormatSummary();
  }

  // Negative 2: narrowing `SUBREG` move WITH `REG_NO_CONFLICT` kills word 0
  // and DOES restore `REG_DEAD (reg:SI 8 t0)` on `prev`.
  {
    const RtlControlFlowGraph neg = make_cfg(
        "(set (subreg:SI (reg:DI 8 t0) 0) (reg:SI 10 t2)) "
        "(expr_list:REG_DEAD (reg:SI 10 t2) "
        "(expr_list:REG_NO_CONFLICT (reg:SI 10 t2) (nil)))");
    const RtlControlFlowGraph lifted = InvertDoCrossJump(neg, o2_prof);
    ASSERT_GT(lifted.rpo_blocks[0].instructions.size(), 3u);
    EXPECT_NE(lifted.rpo_blocks[0].instructions[2].find("REG_DEAD (reg:SI 8 t0)"),
              std::string::npos)
        << lifted.FormatSummary();
  }
}

TEST_F(InvertDoCrossJumpTest, RestoreConsumedDeathPrefersPostCallDyingReadOverEarlierCallArgDead) {
  const CompilationProfile mips1_o2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips1", "-mcpu=r3000"}};

  auto build_cfg = [](bool has_post_call_dying_read) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    std::vector<std::string> insns;
    insns.push_back("(set (reg:DI 6 a2) (reg:DI 16 s0))");
    insns.push_back(
        "(parallel[ (set (reg:DI 2 v0) (call (mem:SI (symbol_ref:SI (\"__umoddi3\"))) "
        "(const_int 0))) (clobber (reg:SI 31 ra)) ] )");
    if (has_post_call_dying_read) {
      insns.push_back("(set (reg:DI 6 a2) (ior:DI (reg:DI 14 t6) (reg:DI 24 t8)))");
      insns.push_back(
          "(parallel[ (set (reg:SI 65 lo) (mult:SI (subreg:SI (reg:DI 6 a2) 1) "
          "(reg:SI 20 s4))) (clobber (reg:SI 64 hi)) ] )");
    } else {
      insns.push_back("(set (reg:SI 8 t0) (plus:SI (reg:SI 2 v0) (const_int 1)))");
    }
    insns.push_back(
        "(set (reg:SI 6 a2) (reg:SI 65 lo)) "
        "(expr_list:REG_DEAD (reg:SI 65 lo) (nil))");
    insns.push_back(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 6 a2) (reg:SI 2 v0))) "
        "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
    insns.push_back("(use (reg/i:SI 2 v0))");
    insns.push_back("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    cfg.rpo_blocks = {MakeBlock(0, false, std::move(insns), {})};
    cfg.rpo_blocks[0].rtl_insns[1].has_explicit_call_fusage = true;
    cfg.rpo_blocks[0].rtl_insns[1].call_fusage = {
        RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kDi, 6)),
    };
    cfg.sideband.basic_block_live_at_start[0] = {14, 15, 16, 17, 20, 24, 25, 29, 31};
    return cfg;
  };

  // Positive (`flow.c:1599-1604`, `jump.c:452-458`): when a post-call redefined
  // `(reg:DI 6 a2)` dies at the `mult` before `(set (reg:SI 6 a2) lo)`, restore
  // `(REG_DEAD (reg:DI 6 a2))` onto the `mult` rather than consuming the earlier
  // `CALL_INSN`'s `call_arg_dead_regnos`.
  {
    const RtlControlFlowGraph lifted =
        InvertDoCrossJump(build_cfg(/*has_post_call_dying_read=*/true), mips1_o2);
    ASSERT_GT(lifted.rpo_blocks[0].instructions.size(), 3u);
    EXPECT_NE(lifted.rpo_blocks[0].instructions[3].find("REG_DEAD (reg:DI 6 a2)"),
              std::string::npos)
        << lifted.FormatSummary();
  }

  // Negative: without a post-call dying read of `a2`, `(set a2 lo)` consumes
  // the `CALL_INSN`'s `call_arg_dead_regnos` without fabricating `REG_DEAD` on
  // the unrelated intervening instruction.
  {
    const RtlControlFlowGraph lifted =
        InvertDoCrossJump(build_cfg(/*has_post_call_dying_read=*/false), mips1_o2);
    ASSERT_GT(lifted.rpo_blocks[0].instructions.size(), 2u);
    EXPECT_EQ(lifted.rpo_blocks[0].instructions[2].find("REG_DEAD"), std::string::npos)
        << lifted.FormatSummary();
  }
}

TEST_F(InvertDoCrossJumpTest, RestoreConsumedDeathMultiSetParallelUnusedWriteCoveringRegPosAndNeg) {
  // Mirrors `flow.c:2504-2534` (`mark_used_regs` / `dead_or_set_p`),
  // `local-alloc.c:1211-1300`, `reload1.c:2309-2326` (`alter_reg`), and
  // `jump.c:452-458` (`remove_death`):
  // 1. Positive: in a multi-`SET` `divmodsi4` `PARALLEL` reading `a2` (`6`)
  //    and writing `a2` in an unused `mod` `SET` covered by `(REG_UNUSED (reg:SI 6 a2))`,
  //    a subsequent move overwriting `a2` restores `(REG_DEAD (reg:SI 6 a2))`
  //    onto the `divmodsi4` `PARALLEL` (rather than skipping past it).
  // 2. Negative: when the `mod` `SET` writing `a2` is NOT covered by
  //    `(REG_UNUSED (reg:SI 6 a2))`, the `PARALLEL` is a live definition of
  //    `a2` and must NOT receive `(REG_DEAD (reg:SI 6 a2))`.
  const CompilationProfile mips1_o2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"}};

  auto build_cfg = [](bool mod_write_is_unused) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 16, 29, 31};
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 6 a2) (const_int 1)))");
    b0.AddPatternOnly(
        mod_write_is_unused
            ? "(parallel[ (set (reg:SI 8 t0) (div:SI (reg:SI 6 a2) (reg:SI 5 a1))) "
              "(set (reg:SI 6 a2) (mod:SI (reg:SI 6 a2) (reg:SI 5 a1))) "
              "(clobber (reg:SI 65 lo)) (clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] ) "
              "(expr_list:REG_UNUSED (reg:SI 6 a2) "
              "(expr_list:REG_UNUSED (reg:SI 65 lo) "
              "(expr_list:REG_UNUSED (reg:SI 64 hi) "
              "(expr_list:REG_UNUSED (reg:SI 66 accum) (nil)))))"
            : "(parallel[ (set (reg:SI 8 t0) (div:SI (reg:SI 6 a2) (reg:SI 5 a1))) "
              "(set (reg:SI 6 a2) (mod:SI (reg:SI 6 a2) (reg:SI 5 a1))) "
              "(clobber (reg:SI 65 lo)) (clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] ) "
              "(expr_list:REG_UNUSED (reg:SI 65 lo) "
              "(expr_list:REG_UNUSED (reg:SI 64 hi) "
              "(expr_list:REG_UNUSED (reg:SI 66 accum) (nil))))");
    b0.AddPatternOnly("(set (reg:SI 6 a2) (reg:SI 16 s0))");
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 6 a2))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (expr_list:REG_DEAD (reg:SI 6 a2) "
        "(nil)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    return cfg;
  };

  {
    const RtlControlFlowGraph lifted =
        InvertDoCrossJump(build_cfg(/*mod_write_is_unused=*/true), mips1_o2);
    ASSERT_GT(lifted.rpo_blocks[0].instructions.size(), 2u);
    EXPECT_EQ(lifted.rpo_blocks[0].instructions[0].find("REG_DEAD (reg:SI 6 a2)"),
              std::string::npos)
        << lifted.FormatSummary();
    EXPECT_NE(lifted.rpo_blocks[0].instructions[1].find("REG_DEAD (reg:SI 6 a2)"),
              std::string::npos)
        << lifted.FormatSummary();
  }

  {
    const RtlControlFlowGraph lifted =
        InvertDoCrossJump(build_cfg(/*mod_write_is_unused=*/false), mips1_o2);
    ASSERT_GT(lifted.rpo_blocks[0].instructions.size(), 2u);
    EXPECT_EQ(lifted.rpo_blocks[0].instructions[1].find("REG_DEAD (reg:SI 6 a2)"),
              std::string::npos)
        << lifted.FormatSummary();
  }
}

TEST_F(InvertDoCrossJumpTest,
       CrossBlockLoopEndSurvivingRegDeadEmitsLabelBarrierInsteadOfDuplicate) {
  // Mirrors `jump.c:452-458, 664-669` + `sched.c:2842-2860`:
  // 1) Positive: cross-block surviving `REG_DEAD (reg:SI 5 a1)` in loop body
  //    `B1` followed by `NOTE_INSN_LOOP_END` and `(set (reg:SI 5 a1) (reg:SI 4 a0))`
  //    in `B2` with no intervening dying read emits a Phase-2-deleted `CODE_LABEL`
  //    barrier at `B2[1]` instead of duplicating `REG_DEAD (reg:SI 5 a1)` on `B1`.
  auto build_cfg = [](bool with_intervening_dying_read) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    std::vector<std::string> b2_insns = {"(note NOTE_INSN_LOOP_END)"};
    if (with_intervening_dying_read) {
      b2_insns.push_back("(set (reg:SI 5 a1) (const_int 0))");
      b2_insns.push_back("(set (mem:SI (reg:SI 6 a2)) (reg:SI 5 a1))");
    }
    b2_insns.push_back(
        "(set (reg:SI 5 a1) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b2_insns.push_back(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    b2_insns.push_back("(use (reg/i:SI 2 v0))");
    b2_insns.push_back("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {
                      "(set (reg:SI 2 v0) (const_int 0))",
                  },
                  {1}),
        MakeBlock(1, true,
                  {
                      "(note NOTE_INSN_LOOP_BEG)",
                      "(set (reg:SI 5 a1) (plus:SI (reg:SI 6 a2) (reg:SI 7 a3)))",
                      "(set (mem:SI (reg:SI 5 a1)) (reg:SI 2 v0)) "
                      "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
                      "(set (reg:SI 7 a3) (plus:SI (reg:SI 7 a3) (const_int -1)))",
                      "(set (pc) (if_then_else (ne:SI (reg:SI 7 a3) (const_int 0)) "
                      "(label_ref L0) (pc)))",
                  },
                  {1, 2}),
        MakeBlock(2, false, std::move(b2_insns), {}),
    };
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 6, 7}},
        {1, {2, 4, 6, 7}},
        {2, {2, 4, 6}},
    };
    return cfg;
  };

  {
    const RtlControlFlowGraph cfg = build_cfg(/*with_intervening_dying_read=*/false);
    const RtlControlFlowGraph lifted = InvertDoCrossJump(cfg);
    ASSERT_EQ(lifted.rpo_blocks.size(), 4u) << lifted.FormatSummary();
    const std::string& store = lifted.rpo_blocks[1].instructions[2];
    const size_t first = store.find("REG_DEAD (reg:SI 5 a1)");
    ASSERT_NE(first, std::string::npos) << store;
    EXPECT_EQ(store.find("REG_DEAD (reg:SI 5 a1)", first + 1), std::string::npos) << store;
    EXPECT_TRUE(lifted.rpo_blocks[3].has_label) << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyDoCrossJumpRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // 2) Negative: when an intervening dying read of `$5` exists in `B2` ahead of
  //    `(set (reg:SI 5 a1) (reg:SI 4 a0))`, restore `REG_DEAD (reg:SI 5 a1)` on
  //    that nearer dying read without splitting `B2` or duplicating on `B1`.
  {
    const RtlControlFlowGraph cfg = build_cfg(/*with_intervening_dying_read=*/true);
    const RtlControlFlowGraph lifted = InvertDoCrossJump(cfg);
    ASSERT_EQ(lifted.rpo_blocks.size(), 3u) << lifted.FormatSummary();
    EXPECT_NE(lifted.rpo_blocks[2].instructions[2].find("REG_DEAD (reg:SI 5 a1)"),
              std::string::npos)
        << lifted.FormatSummary();
    const std::string& store = lifted.rpo_blocks[1].instructions[2];
    const size_t first = store.find("REG_DEAD (reg:SI 5 a1)");
    ASSERT_NE(first, std::string::npos) << store;
    EXPECT_EQ(store.find("REG_DEAD (reg:SI 5 a1)", first + 1), std::string::npos) << store;
    const RightInverseResult res = verifier_.VerifyDoCrossJumpRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST_F(InvertDoCrossJumpTest,
       ChainedFallthroughStoreTailWithLiveSrcAndIntraLoopStolenJoinAndCondBranchJoinClone) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  // Part 1 (`jump.c:2371-2563`): `UnCrossJumpChainedPureFallthroughStoreTails`
  // includes an allocatable `src` of `(set (mem ...) (reg src))` in
  // `consumed_candidates` even when `src` stays live past `join_b` (positive),
  // while a non-store insn reading live `src` without `REG_DEAD` is NOT
  // absorbed (negative).
  auto build_store_tail_cfg = [](bool join_is_store) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
                   "(label_ref L2) (pc)))"},
                  {2, 1}),
        MakeBlock(1, false, {"(set (reg:SI 16 s0) (const_int 1))", "(set (pc) (label_ref L3))"},
                  {3}),
        MakeBlock(2, true, {"(set (reg:SI 16 s0) (const_int 2))"}, {3}),
        MakeBlock(3, true,
                  {join_is_store ? "(set (mem:SI (reg:SI 5 a1)) (reg:SI 16 s0))"
                                 : "(set (reg:SI 8 t0) (plus:SI (reg:SI 16 s0) (const_int 3)))"},
                  {4}),
        MakeBlock(4, true,
                  {"(set (reg/i:SI 2 v0) (reg:SI 16 s0))", "(use (reg/i:SI 2 v0))",
                   "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                  {}),
    };
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 29, 31}},  {1, {5, 29, 31}},  {2, {5, 29, 31}},
        {3, {5, 16, 29, 31}}, {4, {16, 29, 31}},
    };
    for (auto& blk : cfg.rpo_blocks) blk.SyncRtlInsnsFromInstructions();
    return cfg;
  };
  {
    const RtlControlFlowGraph pos = InvertDoCrossJump(build_store_tail_cfg(true), o2_prof);
    EXPECT_EQ(pos.rpo_blocks.size(), 4u) << pos.FormatSummary();
    EXPECT_NE(pos.rpo_blocks[1].instructions[1].find("(set (mem:SI (reg:SI 5 a1)) (reg:SI 16 s0))"),
              std::string::npos)
        << pos.FormatSummary();
    const RtlControlFlowGraph neg = InvertDoCrossJump(build_store_tail_cfg(false), o2_prof);
    EXPECT_EQ(neg.rpo_blocks.size(), 5u) << neg.FormatSummary();
  }

  // Part 2 (`loop.c:duplicate_loop_exit_test` + `jump.c:2371-2563`):
  // `UnCrossJumpIntraLoopStolenJoin` restores a peeled pre-loop conditional +
  // `pre_exit_b` jump block and merges `join_b` back into `fall_b` when
  // `after_b` has another loop-exit predecessor (positive); without another
  // loop-exit predecessor on `after_b`, the CFG is left unchanged (negative).
  auto build_stolen_join_cfg = [](bool with_other_loop_exit) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks = {
        MakeBlock(0, false, {"(set (reg:SI 2 v0) (const_int 0))", "(set (pc) (label_ref L3))"},
                  {3}),
        MakeBlock(
            1, true,
            {"(note NOTE_INSN_LOOP_BEG)",
             with_other_loop_exit ? "(set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) "
                                    "(label_ref L5) (pc)))"
                                  : "(set (reg:SI 8 t0) (const_int 9))"},
            with_other_loop_exit ? std::vector<size_t>{5, 2} : std::vector<size_t>{2}),
        MakeBlock(2, false, {"(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 4 a0)))"}, {3}),
        MakeBlock(3, true,
                  {"(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int -1)))",
                   "(set (pc) (if_then_else (ne:SI (reg:SI 4 a0) (const_int 0)) "
                   "(label_ref L1) (pc)))"},
                  {1, 4}),
        MakeBlock(4, false, {"(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 7)))"}, {5}),
        MakeBlock(5, true,
                  {"(note NOTE_INSN_LOOP_END)", "(set (reg/i:SI 2 v0) (reg:SI 2 v0))",
                   "(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                  {}),
    };
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 29, 31}},    {1, {2, 4, 5, 29, 31}}, {2, {2, 4, 5, 29, 31}},
        {3, {2, 4, 5, 29, 31}}, {4, {2, 29, 31}},       {5, {2, 29, 31}},
    };
    for (auto& blk : cfg.rpo_blocks) blk.SyncRtlInsnsFromInstructions();
    return cfg;
  };
  {
    const RtlControlFlowGraph pos = InvertDoCrossJump(build_stolen_join_cfg(true), o2_prof);
    ASSERT_EQ(pos.rpo_blocks.size(), 6u) << pos.FormatSummary();
    EXPECT_EQ(pos.rpo_blocks[0].successors, (std::vector<size_t>{2, 1})) << pos.FormatSummary();
    EXPECT_EQ(pos.rpo_blocks[1].successors, (std::vector<size_t>{5})) << pos.FormatSummary();
    EXPECT_NE(pos.rpo_blocks[0].instructions.back().find("if_then_else"), std::string::npos)
        << pos.FormatSummary();

    const RtlControlFlowGraph neg = InvertDoCrossJump(build_stolen_join_cfg(false), o2_prof);
    EXPECT_EQ(neg.rpo_blocks[0].successors, (std::vector<size_t>{3})) << neg.FormatSummary();
  }

  // Part 3 (`jump.c:2406-2410, 2537-2563`): `UnCrossJumpCondBranchJoinBlocks`
  // exposes a 2-alternative Stage 2 choice (`alt=0`: keep merged; `alt=1`:
  // clone labeled uncond-jump tail with `REG_DEAD` allocatable hard reg at
  // `join_b + 1` and retarget non-fallthrough cond-branch pred), and emits no
  // choice when the tail lacks a `REG_DEAD` allocatable hard reg (negative).
  auto build_cond_join_cfg = [](bool tail_has_dead_reg) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
                   "(label_ref L2) (pc)))"},
                  {2, 1}),
        MakeBlock(1, false, {"(set (reg:SI 8 t0) (const_int 1))"}, {2}),
        MakeBlock(2, true,
                  {tail_has_dead_reg ? "(set (reg:SI 2 v0) (plus:SI (reg:SI 5 a1) (const_int 3))) "
                                       "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))"
                                     : "(set (reg:SI 2 v0) (const_int 3))",
                   "(set (pc) (label_ref L4))"},
                  {4}),
        MakeBlock(3, true, {"(set (reg:SI 2 v0) (const_int 9))"}, {4}),
        MakeBlock(4, true,
                  {"(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
    };
    cfg.rpo_blocks[2].has_trailing_barrier = true;
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 29, 31}}, {1, {5, 29, 31}}, {2, {5, 29, 31}}, {3, {29, 31}}, {4, {2, 29, 31}},
    };
    for (auto& blk : cfg.rpo_blocks) blk.SyncRtlInsnsFromInstructions();
    return cfg;
  };
  {
    const RtlControlFlowGraph pos_in = build_cond_join_cfg(/*tail_has_dead_reg=*/true);
    std::vector<ChoicePoint> choices;
    const RtlControlFlowGraph alt0 =
        InvertDoCrossJumpWithChoices(pos_in, o2_prof, {}, nullptr, &choices);
    EXPECT_EQ(alt0.rpo_blocks.size(), 5u) << alt0.FormatSummary();
    auto cit = std::find_if(choices.begin(), choices.end(), [](const ChoicePoint& cp) {
      return (cp.choice_id >> 32) == 0x53320A00u && cp.debug_label == "stage2_cond_join_clone_b2";
    });
    ASSERT_NE(cit, choices.end());
    EXPECT_EQ(cit->num_alternatives, 2u);

    StageAssignments asgn{{cit->choice_id, 1}};
    const RtlControlFlowGraph alt1 =
        InvertDoCrossJumpWithChoices(pos_in, o2_prof, asgn, nullptr, nullptr);
    ASSERT_EQ(alt1.rpo_blocks.size(), 6u) << alt1.FormatSummary();
    EXPECT_EQ(alt1.rpo_blocks[0].successors, (std::vector<size_t>{3, 1})) << alt1.FormatSummary();
    EXPECT_EQ(alt1.rpo_blocks[1].successors, (std::vector<size_t>{2})) << alt1.FormatSummary();
    EXPECT_EQ(alt1.rpo_blocks[3].successors, (std::vector<size_t>{5})) << alt1.FormatSummary();

    const RtlControlFlowGraph neg_in = build_cond_join_cfg(/*tail_has_dead_reg=*/false);
    std::vector<ChoicePoint> neg_choices;
    InvertDoCrossJumpWithChoices(neg_in, o2_prof, {}, nullptr, &neg_choices);
    EXPECT_TRUE(std::none_of(neg_choices.begin(), neg_choices.end(), [](const ChoicePoint& cp) {
      return (cp.choice_id >> 32) == 0x53320A00u;
    }));
  }
}

INSTANTIATE_TEST_SUITE_P(SharedRoundTripSuite, DoCrossJumpCorpusTest,
                         ::testing::ValuesIn(GetSharedRoundTripTestCases()),
                         [](const ::testing::TestParamInfo<RoundTripTestCase>& info) {
                           return info.param.test_name;
                         });

}  // namespace
}  // namespace rom_nom_nom::lifter
