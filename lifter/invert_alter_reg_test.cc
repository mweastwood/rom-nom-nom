#include "lifter/invert_alter_reg.h"

#include <array>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "absl/status/statusor.h"
#include "core/compiler_flags.h"
#include "core/round_trip_test_cases.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "gcc_harness/function_hooks.h"
#include "gcc_harness/gcc_context.h"
#include "gcc_harness/right_inverse_verifier.h"
#include "gcc_harness/shared_corpus_trace_loader.h"
#include "gcc_harness/subfunction_inverse_provider.h"
#include "gtest/gtest.h"
#include "lifter/pass00_final_and_gas.h"
#include "lifter/pass01_dbr_schedule.h"
#include "lifter/pass02_jump2_cross_jump.h"
#include "lifter/pass03_sched2_post_reload.h"
#include "lifter/sched_model.h"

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

void SyncAllBlocks(RtlControlFlowGraph* cfg) {
  for (RtlBasicBlock& blk : cfg->rpo_blocks) {
    blk.SyncRtlInsnsFromInstructions();
  }
}

bool IsValidRecoveredHardRegHome(int hard_reg, bool fp_is_fixed) {
  if (hard_reg == 30 && !fp_is_fixed) {
    return true;
  }
  return hard_reg == -1 || (hard_reg >= 2 && hard_reg <= 25) || (hard_reg >= 32 && hard_reg <= 65);
}

int CountIntegratedRegNodesInExpr(const RtlExpr& expr) {
  int count = (expr.op == RtlOp::kReg && expr.flags.integrated && expr.RegNo() < 68) ? 1 : 0;
  for (const RtlExpr& child : expr.children) {
    count += CountIntegratedRegNodesInExpr(child);
  }
  return count;
}

int CountCallHardReturnDestNodesInExpr(const RtlExpr& expr) {
  if (expr.op == RtlOp::kSet && expr.children.size() == 2 && expr.children[1].op == RtlOp::kCall &&
      expr.children[0].op == RtlOp::kReg && expr.children[0].RegNo() < 68) {
    return 1;
  }
  int count = 0;
  for (const RtlExpr& child : expr.children) {
    count += CountCallHardReturnDestNodesInExpr(child);
  }
  return count;
}

int CountIntegratedRegNodesInCfg(const RtlControlFlowGraph& cfg) {
  int total = 0;
  for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
    for (const std::string& insn : blk.instructions) {
      auto parsed = ParsePatternAndNotes(insn);
      if (parsed.ok()) {
        total += CountIntegratedRegNodesInExpr(parsed->pattern);
      }
    }
  }
  return total;
}

int CountCallHardReturnDestNodesInCfg(const RtlControlFlowGraph& cfg) {
  int total = 0;
  for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
    for (const std::string& insn : blk.instructions) {
      auto parsed = ParsePatternAndNotes(insn);
      if (parsed.ok()) {
        total += CountCallHardReturnDestNodesInExpr(parsed->pattern);
      }
    }
  }
  return total;
}

bool IsEntryArgHardRegWord(int r) {
  return (r >= 4 && r <= 7) || (r >= 44 && r <= 47);
}

int ModeRegSpanO32(RtlMachineMode mode) {
  switch (mode) {
    case RtlMachineMode::kDI:
    case RtlMachineMode::kDF:
      return 2;
    case RtlMachineMode::kTI:
    case RtlMachineMode::kTF:
      return 4;
    default:
      return 1;
  }
}

void VerifyExprUpwardExposedEntryArgReads(const RtlExpr& fresh_expr, const RtlExpr& lifted_expr,
                                          const std::array<bool, 68>& killed,
                                          std::string_view test_name) {
  if (fresh_expr.op == RtlOp::kSubreg && !fresh_expr.children.empty() &&
      fresh_expr.children[0].op == RtlOp::kReg) {
    const RtlExpr& inner = fresh_expr.children[0];
    const int r = inner.RegNo();
    const int full_span = ModeRegSpanO32(inner.mode);
    const int word_off = static_cast<int>(fresh_expr.int_val);
    const int sub_span = ModeRegSpanO32(fresh_expr.mode);
    const int start_w = (word_off >= 0 && word_off < full_span) ? (r + word_off) : r;
    const int check_span =
        (word_off >= 0 && word_off < full_span && sub_span < full_span) ? sub_span : full_span;
    bool touches_live_entry_arg = false;
    for (int w = start_w; w < start_w + check_span && w < 68; ++w) {
      if (w >= 0 && IsEntryArgHardRegWord(w) && !killed[w]) {
        touches_live_entry_arg = true;
      }
    }
    if (touches_live_entry_arg) {
      ASSERT_EQ(lifted_expr.op, RtlOp::kSubreg) << test_name;
      ASSERT_FALSE(lifted_expr.children.empty()) << test_name;
      ASSERT_EQ(lifted_expr.children[0].op, RtlOp::kReg) << test_name;
      EXPECT_EQ(lifted_expr.children[0].RegNo(), r)
          << "Lifted upward-exposed SUBREG entry argument read on " << test_name;
    }
    return;
  }

  if (fresh_expr.op == RtlOp::kReg) {
    const int r = fresh_expr.RegNo();
    const int span = ModeRegSpanO32(fresh_expr.mode);
    bool touches_live_entry_arg = false;
    for (int w = r; w < r + span && w < 68; ++w) {
      if (w >= 0 && IsEntryArgHardRegWord(w) && !killed[w]) {
        touches_live_entry_arg = true;
      }
    }
    if (touches_live_entry_arg) {
      ASSERT_EQ(lifted_expr.op, RtlOp::kReg) << test_name;
      EXPECT_EQ(lifted_expr.RegNo(), r)
          << "Lifted upward-exposed entry argument read on " << test_name;
    }
    return;
  }

  if (fresh_expr.children.size() != lifted_expr.children.size()) {
    return;
  }
  for (size_t i = 0; i < fresh_expr.children.size(); ++i) {
    VerifyExprUpwardExposedEntryArgReads(fresh_expr.children[i], lifted_expr.children[i], killed,
                                         test_name);
  }
}

void ApplyPatternKillsO32(const RtlExpr& pat, std::array<bool, 68>* killed) {
  bool has_call = false;
  pat.Visit([&](const RtlExpr& n) {
    if (n.op == RtlOp::kCall) {
      has_call = true;
    }
  });
  if (has_call) {
    for (int r = 0; r <= 15; ++r) (*killed)[r] = true;
    for (int r = 24; r <= 29; ++r) (*killed)[r] = true;
    (*killed)[31] = true;
    for (int r = 32; r <= 51; ++r) (*killed)[r] = true;
  }

  auto kill_dest = [&](const RtlExpr& raw_dst) {
    const RtlExpr* dst = &raw_dst;
    while (dst->op == RtlOp::kStrictLowPart || dst->op == RtlOp::kZeroExtract ||
           dst->op == RtlOp::kSignExtract) {
      if (dst->children.empty()) return;
      dst = &dst->children[0];
    }
    if (dst->op == RtlOp::kSubreg && !dst->children.empty() && dst->children[0].op == RtlOp::kReg) {
      const RtlExpr& inner = dst->children[0];
      const int r = inner.RegNo();
      const int full_span = ModeRegSpanO32(inner.mode);
      const int word_off = static_cast<int>(dst->int_val);
      const int sub_span = ModeRegSpanO32(dst->mode);
      if (r >= 0 && r < 68) {
        if (word_off >= 0 && word_off < full_span && sub_span < full_span) {
          for (int w = r + word_off; w < r + word_off + sub_span && w < 68; ++w) {
            (*killed)[w] = true;
          }
        } else {
          for (int w = r; w < r + full_span && w < 68; ++w) {
            (*killed)[w] = true;
          }
        }
      }
      return;
    }
    if (dst->op == RtlOp::kReg && dst->RegNo() >= 0 && dst->RegNo() < 68) {
      const int r = dst->RegNo();
      const int span = ModeRegSpanO32(dst->mode);
      for (int w = r; w < r + span && w < 68; ++w) {
        (*killed)[w] = true;
      }
    }
  };

  if (pat.op == RtlOp::kSet && pat.children.size() == 2) {
    kill_dest(pat.children[0]);
  } else if (pat.op == RtlOp::kClobber && !pat.children.empty()) {
    kill_dest(pat.children[0]);
  } else if (pat.op == RtlOp::kParallel) {
    for (const RtlExpr& elem : pat.children) {
      if (elem.op == RtlOp::kSet && elem.children.size() == 2) {
        kill_dest(elem.children[0]);
      } else if (elem.op == RtlOp::kClobber && !elem.children.empty()) {
        kill_dest(elem.children[0]);
      }
    }
  }
}

void VerifySinglePatternEntryArgReadsAndStep(const RtlExpr& fresh_pat, const RtlExpr& lifted_pat,
                                             std::array<bool, 68>* killed,
                                             std::string_view test_name) {
  auto check_dest_reads = [&](const RtlExpr& f_dst, const RtlExpr& l_dst) {
    if (f_dst.op == RtlOp::kMem || f_dst.op == RtlOp::kStrictLowPart ||
        f_dst.op == RtlOp::kZeroExtract || f_dst.op == RtlOp::kSignExtract) {
      VerifyExprUpwardExposedEntryArgReads(f_dst, l_dst, *killed, test_name);
    }
  };

  if (fresh_pat.op == RtlOp::kSet && fresh_pat.children.size() == 2 &&
      lifted_pat.op == RtlOp::kSet && lifted_pat.children.size() == 2) {
    check_dest_reads(fresh_pat.children[0], lifted_pat.children[0]);
    VerifyExprUpwardExposedEntryArgReads(fresh_pat.children[1], lifted_pat.children[1], *killed,
                                         test_name);
  } else if (fresh_pat.op == RtlOp::kParallel && lifted_pat.op == RtlOp::kParallel &&
             fresh_pat.children.size() == lifted_pat.children.size()) {
    for (size_t k = 0; k < fresh_pat.children.size(); ++k) {
      const RtlExpr& fe = fresh_pat.children[k];
      const RtlExpr& le = lifted_pat.children[k];
      if (fe.op == RtlOp::kSet && fe.children.size() == 2 && le.op == RtlOp::kSet &&
          le.children.size() == 2) {
        check_dest_reads(fe.children[0], le.children[0]);
        VerifyExprUpwardExposedEntryArgReads(fe.children[1], le.children[1], *killed, test_name);
      } else if (fe.op == RtlOp::kClobber && !fe.children.empty() && le.op == RtlOp::kClobber &&
                 !le.children.empty()) {
        check_dest_reads(fe.children[0], le.children[0]);
      } else if (fe.op != RtlOp::kClobber) {
        VerifyExprUpwardExposedEntryArgReads(fe, le, *killed, test_name);
      }
    }
  } else if (fresh_pat.op != RtlOp::kClobber &&
             (fresh_pat.op != RtlOp::kUse || fresh_pat.children.empty() ||
              fresh_pat.children[0].flags.integrated)) {
    VerifyExprUpwardExposedEntryArgReads(fresh_pat, lifted_pat, *killed, test_name);
  }

  ApplyPatternKillsO32(fresh_pat, killed);
}

void ExpectBlockZeroUpwardExposedEntryArgReadsPreserved(const RtlControlFlowGraph& fresh_greg,
                                                        const RtlControlFlowGraph& lifted_cfg,
                                                        std::string_view test_name) {
  if (fresh_greg.rpo_blocks.empty() || lifted_cfg.rpo_blocks.empty()) {
    return;
  }
  ASSERT_EQ(fresh_greg.rpo_blocks[0].instructions.size(),
            lifted_cfg.rpo_blocks[0].instructions.size())
      << test_name;
  std::array<bool, 68> killed{};
  for (size_t i = 0; i < fresh_greg.rpo_blocks[0].instructions.size(); ++i) {
    auto f_parsed = ParsePatternAndNotes(fresh_greg.rpo_blocks[0].instructions[i]);
    auto l_parsed = ParsePatternAndNotes(lifted_cfg.rpo_blocks[0].instructions[i]);
    if (!f_parsed.ok() || !l_parsed.ok()) {
      continue;
    }
    if (f_parsed->pattern.op == RtlOp::kSequence && l_parsed->pattern.op == RtlOp::kSequence &&
        f_parsed->pattern.children.size() == l_parsed->pattern.children.size()) {
      for (size_t s = 0; s < f_parsed->pattern.children.size(); ++s) {
        if (!f_parsed->pattern.children[s].children.empty() &&
            !l_parsed->pattern.children[s].children.empty()) {
          VerifySinglePatternEntryArgReadsAndStep(f_parsed->pattern.children[s].children[0],
                                                  l_parsed->pattern.children[s].children[0],
                                                  &killed, test_name);
        }
      }
    } else {
      VerifySinglePatternEntryArgReadsAndStep(f_parsed->pattern, l_parsed->pattern, &killed,
                                              test_name);
    }
  }
}

// Subclasses `SubfunctionInverseProvider` directly so `RightInverseVerifier`
// exercises strictly the production `InvertAlterReg`.
class ProductionAlterRegProvider final : public SubfunctionInverseProvider {
 public:
  RtlControlFlowGraph InvertAlterReg(const RtlControlFlowGraph& allocated_cfg_x,
                                     int pseudo_regno) const override {
    return ::rom_nom_nom::lifter::InvertAlterReg(allocated_cfg_x, pseudo_regno);
  }

  RtlControlFlowGraph InvertAlterReg(const RtlControlFlowGraph& allocated_cfg_x,
                                     const CompilationProfile& profile,
                                     int pseudo_regno) const override {
    return ::rom_nom_nom::lifter::InvertAlterReg(allocated_cfg_x, profile, pseudo_regno);
  }
};

class CorruptedAlterRegProvider final : public SubfunctionInverseProvider {
 public:
  RtlControlFlowGraph InvertAlterReg(const RtlControlFlowGraph& allocated_cfg_x,
                                     const CompilationProfile& profile,
                                     int pseudo_regno) const override {
    RtlControlFlowGraph bad =
        ::rom_nom_nom::lifter::InvertAlterReg(allocated_cfg_x, profile, pseudo_regno);
    bad.sideband.reg_renumber[pseudo_regno] = 8;
    return bad;
  }

  RtlControlFlowGraph InvertAlterReg(const RtlControlFlowGraph& allocated_cfg_x,
                                     int pseudo_regno) const override {
    RtlControlFlowGraph bad = ::rom_nom_nom::lifter::InvertAlterReg(allocated_cfg_x, pseudo_regno);
    bad.sideband.reg_renumber[pseudo_regno] = 8;
    return bad;
  }
};

class InvertAlterRegTest : public ::testing::Test {
 protected:
  void SetUp() override {
    hooks_.ApplyCompilationProfile(CompilationProfile{.optimize_level = 2, .c_flags = {"-O2"}});
  }

  GccContext ctx_;
  FunctionHooks hooks_{&ctx_};
  ProductionAlterRegProvider provider_;
  RightInverseVerifier verifier_{&ctx_, &hooks_, &provider_};
};

TEST_F(InvertAlterRegTest, ReversesSingleGprAndPreservesIncomingArgAndReturnReg) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kGreg;
  cfg.rpo_blocks.push_back(RtlBasicBlock{
      .id = 0,
      .instructions =
          {
              "(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1)))",
              "(set (reg/i:SI 2 v0) (reg:SI 2 v0))",
              "(use (reg/i:SI 2 v0))",
          },
  });
  SyncAllBlocks(&cfg);

  const RtlControlFlowGraph lifted = InvertAlterReg(cfg, 72);
  ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
  ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 3u);
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[0],
            "(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1)))");
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[1], "(set (reg/i:SI 2 v0) (reg:SI 72))");
  ASSERT_TRUE(lifted.sideband.reg_renumber.contains(72));
  EXPECT_EQ(lifted.sideband.reg_renumber.at(72), 2);
  EXPECT_GE(lifted.sideband.max_regno, 73);

  const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail << "\nexpected:\n"
                           << res.expected_summary << "\nactual:\n"
                           << res.actual_summary;
}

TEST_F(InvertAlterRegTest,
       SplitsDisjointScratchLifetimesInSameBlockAndAcrossCallIntoDistinctPseudos) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kGreg;
  cfg.rpo_blocks.push_back(RtlBasicBlock{
      .id = 0,
      .instructions =
          {
              // Pin `$v0` (`2`) live across both pre-call lifetimes via a call return.
              "(set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"init\"))) (const_int 0)))",
              // First lifetime in `$v1` (`3`).
              "(set (reg:SI 3 v1) (mem:SI (reg:SI 4 a0)))",
              "(set (mem:SI (reg:SI 6 a2)) (reg:SI 3 v1)) (expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
              // Second completely disjoint lifetime in `$v1` (`3`) before second call.
              "(set (reg:SI 3 v1) (mem:SI (reg:SI 5 a1)))",
              "(set (mem:SI (reg:SI 7 a3)) (reg:SI 3 v1)) (expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
              // Outgoing `$a0` setup consuming `$v0`, followed by second call.
              "(set (reg:SI 4 a0) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
              "(set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 0)))",
              // Third disjoint lifetime in `$v1` (`3`) after second call while `$v0` stays live.
              "(set (reg:SI 3 v1) (mem:SI (reg:SI 6 a2)))",
              "(set (mem:SI (reg:SI 7 a3)) (reg:SI 3 v1)) (expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
              "(set (reg/i:SI 2 v0) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
              "(use (reg/i:SI 2 v0))",
          },
  });
  SyncAllBlocks(&cfg);
  cfg.rpo_blocks[0].rtl_insns[0].has_explicit_call_fusage = true;
  auto use_a0 = ParsePatternAndNotes("(use (reg:SI 4 a0))");
  ASSERT_TRUE(use_a0.ok());
  cfg.rpo_blocks[0].rtl_insns[6].has_explicit_call_fusage = true;
  cfg.rpo_blocks[0].rtl_insns[6].call_fusage = {use_a0->pattern};

  const RtlControlFlowGraph lifted = InvertAlterReg(cfg, 72);
  ASSERT_EQ(lifted.rpo_blocks.size(), 1u);

  // Count distinct pseudos assigned to `$v1` (`3`): must be 3 separate webs!
  std::vector<int> v1_pseudos;
  for (const auto& [pseudo, hard] : lifted.sideband.reg_renumber) {
    if (hard == 3) {
      v1_pseudos.push_back(pseudo);
    }
  }
  ASSERT_EQ(v1_pseudos.size(), 3u) << lifted.FormatSummary();

  // Outgoing `$a0` setup (`insn 5`), `CALL_INSN` return `(reg:SI 2 v0)` (`insn 6`),
  // and `CALL_INSN` return copy (`insn 9`) must remain hardware ABI registers.
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[5],
            "(set (reg:SI 4 a0) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[6],
            "(set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 0)))");
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[9],
            "(set (reg/i:SI 2 v0) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))");

  const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail << "\nexpected:\n"
                           << res.expected_summary << "\nactual:\n"
                           << res.actual_summary;
}

TEST_F(InvertAlterRegTest, UnifiesDiamondPhiJoinAndLoopLatchWebWhileSplittingPostLoopRedefinition) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kGreg;
  cfg.rpo_blocks = {
      // Block 0: branch into diamond (`2` taken vs `1` fallthrough).
      RtlBasicBlock{
          .id = 0,
          .instructions =
              {
                  "(set (pc) (if_then_else (ne (reg:SI 4 a0) (const_int 0)) "
                  "(label_ref L0) (pc)))",
              },
          .successors = {2, 1},
      },
      // Block 1: diamond arm A defines `$v0` (`2`).
      RtlBasicBlock{
          .id = 1,
          .instructions =
              {
                  "(set (reg:SI 2 v0) (plus:SI (reg:SI 5 a1) (const_int 10)))",
                  "(set (pc) (label_ref L1))",
              },
          .successors = {3},
      },
      // Block 2: diamond arm B defines `$v0` (`2`).
      RtlBasicBlock{
          .id = 2,
          .instructions =
              {
                  "(set (reg:SI 2 v0) (minus:SI (reg:SI 5 a1) (const_int 10)))",
              },
          .successors = {3},
          .has_label = true,
      },
      // Block 3: loop header + latch consuming diamond-joined `$v0` and updating `$v0`.
      RtlBasicBlock{
          .id = 3,
          .instructions =
              {
                  "(note NOTE_INSN_LOOP_BEG)",
                  "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int -1)))",
                  "(set (pc) (if_then_else (gt (reg:SI 2 v0) (const_int 0)) "
                  "(label_ref L1) (pc)))",
              },
          .successors = {3, 4},
          .has_label = true,
      },
      // Block 4: post-loop exit block consumes loop result in `$v0`, then reuses `$v0`
      // for a fresh independent computation while `$v1` (`3`) stays live across it.
      RtlBasicBlock{
          .id = 4,
          .instructions =
              {
                  "(note NOTE_INSN_LOOP_END)",
                  "(set (reg:SI 3 v1) (ashift:SI (reg:SI 2 v0) (const_int 1))) "
                  "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                  "(set (reg:SI 2 v0) (plus:SI (reg:SI 3 v1) (const_int 42)))",
                  "(set (mem:SI (reg:SI 6 a2)) (reg:SI 3 v1)) "
                  "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
                  "(set (reg/i:SI 2 v0) (reg:SI 2 v0))",
                  "(use (reg/i:SI 2 v0))",
              },
          .successors = {},
      },
  };
  SyncAllBlocks(&cfg);

  const RtlControlFlowGraph lifted = InvertAlterReg(cfg, 72);
  ASSERT_EQ(lifted.rpo_blocks.size(), 5u);

  // Diamond arm A, diamond arm B, loop latch, and first read in block 4 must all
  // unify into pseudo `72`, while the post-kill redefinition in block 4 splits into `74`!
  ASSERT_TRUE(lifted.sideband.reg_renumber.contains(72));
  ASSERT_TRUE(lifted.sideband.reg_renumber.contains(73));
  ASSERT_TRUE(lifted.sideband.reg_renumber.contains(74));
  EXPECT_EQ(lifted.sideband.reg_renumber.at(72), 2);
  EXPECT_EQ(lifted.sideband.reg_renumber.at(73), 3);
  EXPECT_EQ(lifted.sideband.reg_renumber.at(74), 2);

  EXPECT_EQ(lifted.rpo_blocks[1].instructions[0],
            "(set (reg:SI 72) (plus:SI (reg:SI 5 a1) (const_int 10)))");
  EXPECT_EQ(lifted.rpo_blocks[2].instructions[0],
            "(set (reg:SI 72) (minus:SI (reg:SI 5 a1) (const_int 10)))");
  EXPECT_EQ(lifted.rpo_blocks[3].instructions[1],
            "(set (reg:SI 72) (plus:SI (reg:SI 72) (const_int -1)))");
  EXPECT_EQ(lifted.rpo_blocks[4].instructions[1],
            "(set (reg:SI 73) (ashift:SI (reg:SI 72) (const_int 1))) "
            "(expr_list:REG_DEAD (reg:SI 72) (nil))");
  EXPECT_EQ(lifted.rpo_blocks[4].instructions[2],
            "(set (reg:SI 74) (plus:SI (reg:SI 73) (const_int 42)))");
  EXPECT_EQ(lifted.rpo_blocks[4].instructions[4], "(set (reg/i:SI 2 v0) (reg:SI 74))");

  // Loop-depth weighting: inside loop depth 2, 3 refs * 2 = 6, plus 3 outer refs = 9.
  EXPECT_EQ(lifted.sideband.reg_n_refs.at(72), 9);
  EXPECT_EQ(lifted.sideband.reg_n_sets.at(72), 3);

  const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail;
}

TEST_F(InvertAlterRegTest, PreservesEntryArgAndLiftsSubsequentLocalOverwriteOfSameArgRegister) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kGreg;
  cfg.rpo_blocks.push_back(RtlBasicBlock{
      .id = 0,
      .instructions =
          {
              // RHS reads incoming ABI `$a0` (dying at this instruction); LHS starts a local
              // scratch web in `$a0` suggested by `$a0`!
              "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 5))) "
              "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
              "(set (reg:SI 4 a0) (ashift:SI (reg:SI 4 a0) (const_int 1))) "
              "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
              "(set (mem:SI (reg:SI 5 a1)) (reg:SI 4 a0)) "
              "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
          },
  });
  SyncAllBlocks(&cfg);

  const RtlControlFlowGraph lifted = InvertAlterReg(cfg, 72);
  ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
  ASSERT_EQ(lifted.sideband.reg_renumber.size(), 2u);
  EXPECT_EQ(lifted.sideband.reg_renumber.at(72), 4);
  EXPECT_EQ(lifted.sideband.reg_renumber.at(73), 4);
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[0],
            "(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 5))) "
            "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[1],
            "(set (reg:SI 73) (ashift:SI (reg:SI 72) (const_int 1))) "
            "(expr_list:REG_DEAD (reg:SI 72) (nil))");
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[2],
            "(set (mem:SI (reg:SI 5 a1)) (reg:SI 73)) (expr_list:REG_DEAD (reg:SI 73) (nil))");

  const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail;
}

TEST_F(InvertAlterRegTest, UnifiesMultiWordSubregWritesAndSplitsIndependentDiModeLifetimes) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kGreg;
  cfg.rpo_blocks.push_back(RtlBasicBlock{
      .id = 0,
      .instructions =
          {
              "(set (subreg:SI (reg:DI 8 t0) 0) (reg:SI 4 a0))",
              "(set (subreg:SI (reg:DI 8 t0) 1) (reg:SI 5 a1))",
              "(set (reg:DI 16 s0) (reg:DI 8 t0))",
              "(set (subreg:SI (reg:DI 8 t0) 0) (reg:SI 6 a2))",
              "(set (subreg:SI (reg:DI 8 t0) 1) (reg:SI 7 a3))",
              "(set (reg/i:DI 2 v0) (plus:DI (reg:DI 16 s0) (reg:DI 8 t0)))",
              "(use (reg/i:DI 2 v0))",
          },
  });
  SyncAllBlocks(&cfg);

  const RtlControlFlowGraph lifted = InvertAlterReg(cfg, 72);
  ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
  ASSERT_EQ(lifted.sideband.reg_renumber.size(), 3u);
  EXPECT_EQ(lifted.sideband.reg_renumber.at(72), 8);
  EXPECT_EQ(lifted.sideband.reg_renumber.at(73), 16);
  EXPECT_EQ(lifted.sideband.reg_renumber.at(74), 8);
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[0], "(set (subreg:SI (reg:DI 72) 0) (reg:SI 4 a0))");
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[1], "(set (subreg:SI (reg:DI 72) 1) (reg:SI 5 a1))");
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[2], "(set (reg:DI 73) (reg:DI 72))");
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[3], "(set (subreg:SI (reg:DI 74) 0) (reg:SI 6 a2))");
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[4], "(set (subreg:SI (reg:DI 74) 1) (reg:SI 7 a3))");
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[5],
            "(set (reg/i:DI 2 v0) (plus:DI (reg:DI 73) (reg:DI 74)))");

  const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail;
}

TEST_F(InvertAlterRegTest, ReversesMultipleGprsAndFprsAcrossBlocks) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kGreg;
  cfg.rpo_blocks = {
      RtlBasicBlock{
          .id = 0,
          .instructions =
              {
                  "(set (reg/v:SI 16 s0) (plus:SI (reg:SI 4 a0) (const_int 5)))",
                  "(set (reg:SI 2 v0) (gt:SI (reg/v:SI 16 s0) (const_int 10)))",
                  "(set (pc) (if_then_else (ne (reg:SI 2 v0) (const_int 0)) "
                  "(label_ref L0) (pc))) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
              },
          .successors = {2, 1},
      },
      RtlBasicBlock{
          .id = 1,
          .instructions =
              {
                  "(set (reg:DF 32 $f0) (mem:DF (reg:SI 5 a1)))",
                  "(set (mem:DF (reg:SI 6 a2)) (reg:DF 32 $f0)) "
                  "(expr_list:REG_DEAD (reg:DF 32 $f0) (nil))",
                  "(set (reg/v:SI 16 s0) (minus:SI (reg/v:SI 16 s0) (const_int 1)))",
              },
          .successors = {2},
      },
      RtlBasicBlock{
          .id = 2,
          .instructions =
              {
                  "(set (reg/i:SI 2 v0) (reg/v:SI 16 s0))",
                  "(use (reg/i:SI 2 v0))",
              },
          .successors = {},
          .has_label = true,
      },
  };
  SyncAllBlocks(&cfg);

  const RtlControlFlowGraph lifted = InvertAlterReg(cfg, 72);
  ASSERT_EQ(lifted.rpo_blocks.size(), 3u);
  ASSERT_EQ(lifted.sideband.reg_renumber.size(), 3u);
  EXPECT_EQ(lifted.sideband.reg_renumber.at(72), 16);
  EXPECT_EQ(lifted.sideband.reg_renumber.at(73), 2);
  EXPECT_EQ(lifted.sideband.reg_renumber.at(74), 32);

  const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail;
}

TEST_F(InvertAlterRegTest, SeparatesSameHardRegWithDistinctFlagsOrModesIntoDistinctPseudos) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kGreg;
  cfg.rpo_blocks.push_back(RtlBasicBlock{
      .id = 0,
      .instructions =
          {
              "(set (reg/v:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 3)))",
              "(set (reg:SI 2 v0) (ashift:SI (reg/v:SI 2 v0) (const_int 2))) "
              "(expr_list:REG_DEAD (reg/v:SI 2 v0) (nil))",
              "(set (reg/i:SI 2 v0) (reg:SI 2 v0))",
              "(use (reg/i:SI 2 v0))",
          },
  });
  SyncAllBlocks(&cfg);

  const RtlControlFlowGraph lifted = InvertAlterReg(cfg, 72);
  ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
  ASSERT_EQ(lifted.sideband.reg_renumber.size(), 2u);
  EXPECT_EQ(lifted.sideband.reg_renumber.at(72), 2);
  EXPECT_EQ(lifted.sideband.reg_renumber.at(73), 2);
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[0],
            "(set (reg/v:SI 72) (plus:SI (reg:SI 4 a0) (const_int 3)))");
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[1],
            "(set (reg:SI 73) (ashift:SI (reg/v:SI 72) (const_int 2))) "
            "(expr_list:REG_DEAD (reg/v:SI 72) (nil))");
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[2], "(set (reg/i:SI 2 v0) (reg:SI 73))");

  const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail << "\nexpected:\n"
                           << res.expected_summary << "\nactual:\n"
                           << res.actual_summary;
}

TEST_F(InvertAlterRegTest,
       PinsMixedSignatureMultiWordAndSubwordHardRegisterOverlapsWithoutSeveredDefs) {
  // 1. `(reg:DI 8 t0)` def read via lowered `(reg:SI 8 t0)` and `(reg:SI 9 t1)`
  //    occurrences: both the `DImode` def and `SImode` reads must stay pinned on
  //    physical hard registers with zero `reg_n_sets == 0` pseudos.
  RtlControlFlowGraph di_to_si_cfg;
  di_to_si_cfg.pass = RtlPassKind::kGreg;
  di_to_si_cfg.rpo_blocks.push_back(RtlBasicBlock{
      .id = 0,
      .instructions =
          {
              "(set (reg:DI 8 t0) (reg:DI 4 a0))",
              "(set (reg:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 9 t1))) "
              "(expr_list:REG_DEAD (reg:SI 8 t0) (expr_list:REG_DEAD (reg:SI 9 t1) (nil)))",
              "(set (reg/i:SI 2 v0) (reg:SI 2 v0))",
              "(use (reg/i:SI 2 v0))",
          },
  });
  SyncAllBlocks(&di_to_si_cfg);

  const RtlControlFlowGraph lifted_di_to_si = InvertAlterReg(di_to_si_cfg, 72);
  ASSERT_EQ(lifted_di_to_si.rpo_blocks.size(), 1u);
  ASSERT_EQ(lifted_di_to_si.sideband.reg_renumber.size(), 1u);
  EXPECT_EQ(lifted_di_to_si.sideband.reg_renumber.at(72), 2);
  EXPECT_GE(lifted_di_to_si.sideband.reg_n_sets.at(72), 1);
  EXPECT_EQ(lifted_di_to_si.rpo_blocks[0].instructions[0], "(set (reg:DI 8 t0) (reg:DI 4 a0))");
  EXPECT_EQ(lifted_di_to_si.rpo_blocks[0].instructions[1],
            "(set (reg:SI 72) (plus:SI (reg:SI 8 t0) (reg:SI 9 t1))) "
            "(expr_list:REG_DEAD (reg:SI 8 t0) (expr_list:REG_DEAD (reg:SI 9 t1) (nil)))");
  EXPECT_TRUE(verifier_.VerifyAlterRegRightInverse(di_to_si_cfg).matches);

  // 2. `(reg:SI 8 t0)` + `(reg:SI 9 t1)` defs read together as `(reg:DI 8 t0)`:
  //    all overlapping defs and read must stay pinned on physical hard registers.
  RtlControlFlowGraph si_to_di_cfg;
  si_to_di_cfg.pass = RtlPassKind::kGreg;
  si_to_di_cfg.rpo_blocks.push_back(RtlBasicBlock{
      .id = 0,
      .instructions =
          {
              "(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1)))",
              "(set (reg:SI 9 t1) (plus:SI (reg:SI 5 a1) (const_int 2)))",
              "(set (reg:DI 2 v0) (reg:DI 8 t0)) (expr_list:REG_DEAD (reg:DI 8 t0) (nil))",
              "(set (reg/i:DI 2 v0) (reg:DI 2 v0))",
              "(use (reg/i:DI 2 v0))",
          },
  });
  SyncAllBlocks(&si_to_di_cfg);

  const RtlControlFlowGraph lifted_si_to_di = InvertAlterReg(si_to_di_cfg, 72);
  ASSERT_EQ(lifted_si_to_di.rpo_blocks.size(), 1u);
  ASSERT_EQ(lifted_si_to_di.sideband.reg_renumber.size(), 1u);
  EXPECT_EQ(lifted_si_to_di.sideband.reg_renumber.at(72), 2);
  EXPECT_GE(lifted_si_to_di.sideband.reg_n_sets.at(72), 1);
  EXPECT_EQ(lifted_si_to_di.rpo_blocks[0].instructions[2],
            "(set (reg:DI 72) (reg:DI 8 t0)) (expr_list:REG_DEAD (reg:DI 8 t0) (nil))");
  EXPECT_TRUE(verifier_.VerifyAlterRegRightInverse(si_to_di_cfg).matches);

  // 3. Partial subword overwrite `(set (reg:SI 9 t1) ...)` while word 0 of
  //    `(reg:DI 8 t0)` is still live and read afterward via `SUBREG`: pins the
  //    `DImode` def, `SImode` overwriter, and `SUBREG` reader so no `DImode`
  //    pseudo interferes with `(reg:SI 9 t1)`.
  RtlControlFlowGraph live_partial_overwrite_cfg;
  live_partial_overwrite_cfg.pass = RtlPassKind::kGreg;
  live_partial_overwrite_cfg.rpo_blocks.push_back(RtlBasicBlock{
      .id = 0,
      .instructions =
          {
              "(set (reg:DI 8 t0) (reg:DI 4 a0))",
              "(set (reg:SI 9 t1) (plus:SI (reg:SI 6 a2) (const_int 5)))",
              "(set (reg:SI 2 v0) (plus:SI (subreg:SI (reg:DI 8 t0) 0) (reg:SI 9 t1))) "
              "(expr_list:REG_DEAD (reg:DI 8 t0) (expr_list:REG_DEAD (reg:SI 9 t1) (nil)))",
              "(set (reg/i:SI 2 v0) (reg:SI 2 v0))",
              "(use (reg/i:SI 2 v0))",
          },
  });
  SyncAllBlocks(&live_partial_overwrite_cfg);

  const RtlControlFlowGraph lifted_partial = InvertAlterReg(live_partial_overwrite_cfg, 72);
  ASSERT_EQ(lifted_partial.rpo_blocks.size(), 1u);
  ASSERT_EQ(lifted_partial.sideband.reg_renumber.size(), 1u);
  EXPECT_EQ(lifted_partial.sideband.reg_renumber.at(72), 2);
  EXPECT_EQ(lifted_partial.rpo_blocks[0].instructions[2],
            "(set (reg:SI 72) (plus:SI (subreg:SI (reg:DI 8 t0) 0) (reg:SI 9 t1))) "
            "(expr_list:REG_DEAD (reg:DI 8 t0) (expr_list:REG_DEAD (reg:SI 9 t1) (nil)))");
  EXPECT_TRUE(verifier_.VerifyAlterRegRightInverse(live_partial_overwrite_cfg).matches);

  // 4. Contrast: when `(reg:DI 2 v0)` is already dead before `(set (reg:SI 3 v1) ...)`,
  //    neither web is pinned—all three webs lift cleanly to independent pseudos.
  RtlControlFlowGraph dead_di_then_si_cfg;
  dead_di_then_si_cfg.pass = RtlPassKind::kGreg;
  dead_di_then_si_cfg.rpo_blocks.push_back(RtlBasicBlock{
      .id = 0,
      .instructions =
          {
              "(set (reg:DI 2 v0) (mem:DI (reg:SI 4 a0)))",
              "(set (mem:SI (reg:SI 5 a1)) (subreg:SI (reg:DI 2 v0) 1)) "
              "(expr_list:REG_DEAD (reg:DI 2 v0) (nil))",
              "(set (reg:SI 2 v0) (mem:SI (reg:SI 6 a2)))",
              "(set (reg:SI 3 v1) (plus:SI (mem:SI (reg:SI 6 a2)) (const_int 5)))",
              "(set (mem:SI (reg:SI 7 a3)) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1))) "
              "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 3 v1) (nil)))",
          },
  });
  SyncAllBlocks(&dead_di_then_si_cfg);

  const RtlControlFlowGraph lifted_dead_di = InvertAlterReg(dead_di_then_si_cfg, 72);
  ASSERT_EQ(lifted_dead_di.sideband.reg_renumber.size(), 3u) << lifted_dead_di.FormatSummary();
  EXPECT_EQ(lifted_dead_di.sideband.reg_renumber.at(72), 2);
  EXPECT_EQ(lifted_dead_di.sideband.reg_renumber.at(73), 2);
  EXPECT_EQ(lifted_dead_di.sideband.reg_renumber.at(74), 3);
  EXPECT_TRUE(verifier_.VerifyAlterRegRightInverse(dead_di_then_si_cfg).matches);

  // 5. Uninitialized read-modify-write local initialization (e.g. byte/halfword
  //    lane insertion into a union local) unifies the initial upward-exposed
  //    masking read with the subsequent write into ONE pseudo (`reg_n_sets >= 1`),
  //    whereas reading a scratch hard register clobbered by a `PARALLEL` stays
  //    pinned on the physical hard register without inventing a `0`-set pseudo.
  RtlControlFlowGraph rmw_and_scratch_cfg;
  rmw_and_scratch_cfg.pass = RtlPassKind::kGreg;
  rmw_and_scratch_cfg.rpo_blocks.push_back(RtlBasicBlock{
      .id = 0,
      .instructions =
          {
              "(set (reg:SI 2 v0) (and:SI (reg:SI 3 v1) (const_int 65535)))",
              "(set (reg:SI 3 v1) (ior:SI (reg:SI 2 v0) (ashift:SI (reg:SI 4 a0) (const_int 16)))) "
              "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))",
              "(parallel[ (set (reg:DI 6 a2) (plus:DI (reg:DI 6 a2) (const_int 1))) "
              "(clobber (reg:SI 9 t1)) ] ) (expr_list:REG_DEAD (reg:DI 6 a2) (nil))",
              "(set (mem:QI (plus:SI (reg:SI 5 a1) (const_int 4))) (subreg:QI (reg:SI 9 t1) 0)) "
              "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))",
              "(set (mem:SI (reg:SI 5 a1)) (plus:SI (reg:SI 3 v1) (subreg:SI (reg:DI 6 a2) 1))) "
              "(expr_list:REG_DEAD (reg:SI 3 v1) (expr_list:REG_DEAD (reg:DI 6 a2) (nil)))",
          },
  });
  SyncAllBlocks(&rmw_and_scratch_cfg);

  const RtlControlFlowGraph lifted_rmw = InvertAlterReg(rmw_and_scratch_cfg, 72);
  ASSERT_EQ(lifted_rmw.sideband.reg_renumber.size(), 3u);
  EXPECT_EQ(lifted_rmw.sideband.reg_renumber.at(72), 2);
  EXPECT_EQ(lifted_rmw.sideband.reg_renumber.at(73), 3);
  EXPECT_EQ(lifted_rmw.sideband.reg_renumber.at(74), 6);
  EXPECT_GE(lifted_rmw.sideband.reg_n_sets.at(72), 1);
  EXPECT_GE(lifted_rmw.sideband.reg_n_sets.at(73), 1);
  EXPECT_GE(lifted_rmw.sideband.reg_n_sets.at(74), 1);
  EXPECT_EQ(lifted_rmw.rpo_blocks[0].instructions[0],
            "(set (reg:SI 72) (and:SI (reg:SI 73) (const_int 65535)))");
  EXPECT_EQ(lifted_rmw.rpo_blocks[0].instructions[1],
            "(set (reg:SI 73) (ior:SI (reg:SI 72) (ashift:SI (reg:SI 4 a0) (const_int 16)))) "
            "(expr_list:REG_DEAD (reg:SI 72) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))");
  EXPECT_EQ(lifted_rmw.rpo_blocks[0].instructions[3],
            "(set (mem:QI (plus:SI (reg:SI 5 a1) (const_int 4))) (subreg:QI (reg:SI 9 t1) 0)) "
            "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))");
  const RightInverseResult rmw_res = verifier_.VerifyAlterRegRightInverse(rmw_and_scratch_cfg);
  EXPECT_TRUE(rmw_res.matches) << rmw_res.diff_detail;
}

TEST_F(InvertAlterRegTest,
       LiftsEmitNoConflictBlockBothUntiedAndLocalAllocTiedWithStandaloneClobberAndNotes) {
  // 1. Untied `emit_no_conflict_block` (`op0` in `$2`, `target` in `$8` while `$4..$7` stay live).
  RtlControlFlowGraph raw_untied_cfg;
  raw_untied_cfg.pass = RtlPassKind::kGreg;
  raw_untied_cfg.rpo_blocks.push_back(RtlBasicBlock{
      .id = 0,
      .instructions =
          {
              "(set (reg:DI 2 v0) (mem:DI (reg:SI 4 a0)))",
              "(clobber (reg:DI 8 t0)) (insn_list:REG_LIBCALL 0 (nil))",
              "(set (subreg:SI (reg:DI 8 t0) 0) (not:SI (subreg:SI (reg:DI 2 v0) 0))) "
              "(expr_list:REG_NO_CONFLICT (reg:DI 2 v0) (nil))",
              "(set (subreg:SI (reg:DI 8 t0) 1) (not:SI (subreg:SI (reg:DI 2 v0) 1))) "
              "(expr_list:REG_NO_CONFLICT (reg:DI 2 v0) "
              "(expr_list:REG_DEAD (reg:DI 2 v0) (nil)))",
              "(set (reg:DI 8 t0) (reg:DI 8 t0)) "
              "(insn_list:REG_RETVAL 0 (expr_list:REG_EQUAL (not:DI (reg:DI 2 v0)) (nil)))",
              "(set (mem:DI (plus:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
              "(plus:DI (reg:DI 8 t0) (reg:DI 6 a2))) "
              "(expr_list:REG_DEAD (reg:DI 8 t0) (expr_list:REG_DEAD (reg:DI 6 a2) (nil)))",
          },
  });
  SyncAllBlocks(&raw_untied_cfg);
  ctx_.MaterializeFromCfg(raw_untied_cfg);
  const RtlControlFlowGraph untied_cfg =
      ctx_.DematerializeToCfg(ctx_.GetInsns(), RtlPassKind::kGreg);

  const RtlControlFlowGraph lifted_untied = InvertAlterReg(untied_cfg, 72);
  ASSERT_EQ(lifted_untied.sideband.reg_renumber.size(), 2u) << lifted_untied.FormatSummary();
  EXPECT_EQ(lifted_untied.sideband.reg_renumber.at(72), 2);
  EXPECT_EQ(lifted_untied.sideband.reg_renumber.at(73), 8);
  EXPECT_EQ(lifted_untied.sideband.reg_n_sets.at(73), 3);
  auto untied_clob = ParsePatternAndNotes(lifted_untied.rpo_blocks[0].instructions[1]);
  ASSERT_TRUE(untied_clob.ok());
  EXPECT_EQ(untied_clob->pattern.ToSexprString(), "(clobber (reg:DI 73))");
  auto untied_ret = ParsePatternAndNotes(lifted_untied.rpo_blocks[0].instructions[4]);
  ASSERT_TRUE(untied_ret.ok());
  EXPECT_EQ(untied_ret->pattern.ToSexprString(), "(set (reg:DI 73) (reg:DI 73))");
  ASSERT_EQ(untied_ret->reg_notes.size(), 2u);
  EXPECT_EQ(untied_ret->reg_notes[1].datum.ToSexprString(), "(not:DI (reg:DI 72))");
  const RightInverseResult untied_res = verifier_.VerifyAlterRegRightInverse(untied_cfg);
  EXPECT_TRUE(untied_res.matches) << untied_res.diff_detail;

  // 2. `local_alloc`-tied `emit_no_conflict_block` (`op0` AND `target` both in `$2`),
  //    including a subword constant write where `REG_NO_CONFLICT` has no read in `read_occs`.
  RtlControlFlowGraph raw_tied_cfg;
  raw_tied_cfg.pass = RtlPassKind::kGreg;
  raw_tied_cfg.rpo_blocks.push_back(RtlBasicBlock{
      .id = 0,
      .instructions =
          {
              "(set (reg:DI 2 v0) (mem:DI (reg:SI 4 a0)))",
              "(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL 0 (nil))",
              "(set (subreg:SI (reg:DI 2 v0) 0) (const_int -1)) "
              "(expr_list:REG_NO_CONFLICT (reg:DI 2 v0) (nil))",
              "(set (subreg:SI (reg:DI 2 v0) 1) (not:SI (subreg:SI (reg:DI 2 v0) 1))) "
              "(expr_list:REG_NO_CONFLICT (reg:DI 2 v0) "
              "(expr_list:REG_DEAD (reg:DI 2 v0) (nil)))",
              "(set (reg:DI 2 v0) (reg:DI 2 v0)) "
              "(insn_list:REG_RETVAL 0 "
              "(expr_list:REG_EQUAL (ior:DI (not:DI (reg:DI 2 v0)) (const_int -1)) "
              "(nil)))",
              "(set (reg/i:DI 2 v0) (reg:DI 2 v0)) (expr_list:REG_DEAD (reg:DI 2 v0) (nil))",
              "(use (reg/i:DI 2 v0))",
          },
  });
  SyncAllBlocks(&raw_tied_cfg);
  ctx_.MaterializeFromCfg(raw_tied_cfg);
  const RtlControlFlowGraph tied_cfg = ctx_.DematerializeToCfg(ctx_.GetInsns(), RtlPassKind::kGreg);

  const RtlControlFlowGraph lifted_tied = InvertAlterReg(tied_cfg, 72);
  ASSERT_EQ(lifted_tied.sideband.reg_renumber.size(), 2u);
  EXPECT_EQ(lifted_tied.sideband.reg_renumber.at(72), 2);
  EXPECT_EQ(lifted_tied.sideband.reg_renumber.at(73), 2);
  EXPECT_EQ(lifted_tied.rpo_blocks[0].instructions[0], "(set (reg:DI 72) (mem:DI (reg:SI 4 a0)))");
  auto tied_clob = ParsePatternAndNotes(lifted_tied.rpo_blocks[0].instructions[1]);
  ASSERT_TRUE(tied_clob.ok());
  EXPECT_EQ(tied_clob->pattern.ToSexprString(), "(clobber (reg:DI 73))");
  EXPECT_EQ(lifted_tied.rpo_blocks[0].instructions[2],
            "(set (subreg:SI (reg:DI 73) 0) (const_int -1)) "
            "(expr_list:REG_NO_CONFLICT (reg:DI 72) (nil))");
  EXPECT_EQ(lifted_tied.rpo_blocks[0].instructions[3],
            "(set (subreg:SI (reg:DI 73) 1) (not:SI (subreg:SI (reg:DI 72) 1))) "
            "(expr_list:REG_NO_CONFLICT (reg:DI 72) "
            "(expr_list:REG_DEAD (reg:DI 72) (nil)))");
  auto tied_ret = ParsePatternAndNotes(lifted_tied.rpo_blocks[0].instructions[4]);
  ASSERT_TRUE(tied_ret.ok());
  EXPECT_EQ(tied_ret->pattern.ToSexprString(), "(set (reg:DI 73) (reg:DI 73))");
  ASSERT_EQ(tied_ret->reg_notes.size(), 2u);
  EXPECT_EQ(tied_ret->reg_notes[1].datum.ToSexprString(),
            "(ior:DI (not:DI (reg:DI 72)) (const_int -1))");
  EXPECT_EQ(lifted_tied.rpo_blocks[0].instructions[5],
            "(set (reg/i:DI 2 v0) (reg:DI 73)) (expr_list:REG_DEAD (reg:DI 73) (nil))");
  const RightInverseResult tied_res = verifier_.VerifyAlterRegRightInverse(tied_cfg);
  EXPECT_TRUE(tied_res.matches) << tied_res.diff_detail;
}

TEST_F(InvertAlterRegTest, ReversesSingleStackSlotSpillToNegativeRegRenumber) {
  const CompilationProfile o0_profile{.optimize_level = 0, .c_flags = {"-O0"}};
  const CompilationProfile o2_profile{.optimize_level = 2, .c_flags = {"-O2"}};

  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kGreg;
  cfg.sideband.frame_size_bytes = 8;
  cfg.sideband.frame_pointer_needed = true;
  cfg.rpo_blocks.push_back(RtlBasicBlock{
      .id = 0,
      .instructions =
          {
              "(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 4))) "
              "(plus:SI (reg:SI 4 a0) (const_int 7)))",
              "(set (reg/i:SI 2 v0) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 4))))",
              "(use (reg/i:SI 2 v0))",
          },
  });
  SyncAllBlocks(&cfg);

  const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o0_profile, 72);
  ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
  EXPECT_EQ(lifted.sideband.frame_size_bytes, 0);
  ASSERT_TRUE(lifted.sideband.reg_renumber.contains(72));
  EXPECT_EQ(lifted.sideband.reg_renumber.at(72), -1);
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[0],
            "(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 7)))");
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[1], "(set (reg/i:SI 2 v0) (reg:SI 72))");

  hooks_.ApplyCompilationProfile(o0_profile);
  const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail << "\nexpected:\n"
                           << res.expected_summary << "\nactual:\n"
                           << res.actual_summary;

  SubfunctionBoundarySnapshot snap;
  snap.subfunction_id = SubfunctionId::kAlterReg;
  snap.optimize_level = 0;
  snap.c_flags = {"-O0"};
  snap.pre_state = lifted;
  snap.post_state = cfg;
  const RightInverseResult boundary_res = verifier_.VerifySubfunctionBoundaryRightInverse(snap);
  EXPECT_TRUE(boundary_res.matches) << boundary_res.diff_detail;
  hooks_.ApplyCompilationProfile(o2_profile);
}

TEST_F(InvertAlterRegTest, ReversesBigEndianSubwordAndDoublewordContiguousSpillSlots) {
  const CompilationProfile o0_profile{.optimize_level = 0, .c_flags = {"-O0"}};
  const CompilationProfile o2_profile{.optimize_level = 2, .c_flags = {"-O2"}};

  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kGreg;
  cfg.sideband.frame_size_bytes = 24;
  cfg.sideband.frame_pointer_needed = true;
  cfg.rpo_blocks.push_back(RtlBasicBlock{
      .id = 0,
      .instructions =
          {
              // Slot 0 (`0..7`): `QImode` at big-endian `+7`.
              "(set (mem:QI (plus:SI (reg:SI 30 $fp) (const_int 7))) "
              "(subreg:QI (reg:SI 4 a0) 0))",
              // Slot 1 (`8..15`): `HImode` at big-endian `+14` (`8 + 6`).
              "(set (mem:HI (plus:SI (reg:SI 30 $fp) (const_int 14))) "
              "(subreg:HI (reg:SI 5 a1) 0))",
              // Slot 2 (`16..23`): `DFmode` at `+16` (`16 + 0`).
              "(set (mem:DF (plus:SI (reg:SI 30 $fp) (const_int 16))) (reg:DF 44 $f12))",
              "(set (reg:SI 8 t0) (sign_extend:SI "
              "(mem:QI (plus:SI (reg:SI 30 $fp) (const_int 7)))))",
              "(set (reg:SI 9 t1) (sign_extend:SI "
              "(mem:HI (plus:SI (reg:SI 30 $fp) (const_int 14)))))",
              "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 9 t1)))",
              "(use (reg/i:SI 2 v0))",
          },
  });
  SyncAllBlocks(&cfg);

  const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o0_profile, 72);
  ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
  EXPECT_EQ(lifted.sideband.frame_size_bytes, 0);
  EXPECT_EQ(lifted.sideband.reg_renumber.at(72), 8);
  EXPECT_EQ(lifted.sideband.reg_renumber.at(73), 9);
  EXPECT_EQ(lifted.sideband.reg_renumber.at(74), -1);
  EXPECT_EQ(lifted.sideband.reg_renumber.at(75), -1);
  EXPECT_EQ(lifted.sideband.reg_renumber.at(76), -1);

  hooks_.ApplyCompilationProfile(o0_profile);
  const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail << "\nexpected:\n"
                           << res.expected_summary << "\nactual:\n"
                           << res.actual_summary;
  hooks_.ApplyCompilationProfile(o2_profile);
}

TEST_F(InvertAlterRegTest,
       DistinguishesExpandDeclLocalsEscapesFloatStoreAndOptimizedReloadSlotsFromAlterRegSpills) {
  const CompilationProfile o0_profile{.optimize_level = 0, .c_flags = {"-O0"}};
  const CompilationProfile o2_profile{.optimize_level = 2, .c_flags = {"-O2"}};

  // 1. Two 4-byte-packed `expand_decl` `int` locals at `$fp + 0` and `$fp + 4`
  //    in an 8-byte `-O0` frame MUST stay on the stack.
  RtlControlFlowGraph packed_locals_cfg;
  packed_locals_cfg.pass = RtlPassKind::kGreg;
  packed_locals_cfg.sideband.frame_size_bytes = 8;
  packed_locals_cfg.sideband.frame_pointer_needed = true;
  packed_locals_cfg.rpo_blocks.push_back(RtlBasicBlock{
      .id = 0,
      .instructions =
          {
              "(set (mem:SI (reg:SI 30 $fp)) (reg:SI 4 a0))",
              "(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 4))) (reg:SI 5 a1))",
              "(set (reg:SI 8 t0) (mem:SI (reg:SI 30 $fp)))",
              "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 4))))",
              "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 9 t1)))",
              "(use (reg/i:SI 2 v0))",
          },
  });
  SyncAllBlocks(&packed_locals_cfg);

  const RtlControlFlowGraph lifted_packed = InvertAlterReg(packed_locals_cfg, o0_profile, 72);
  ASSERT_EQ(lifted_packed.rpo_blocks.size(), 1u);
  EXPECT_EQ(lifted_packed.sideband.frame_size_bytes, 8);
  for (const auto& [_, hard] : lifted_packed.sideband.reg_renumber) {
    EXPECT_NE(hard, -1);
  }

  // 2. Address-taken multi-slot aggregate at `$fp + 0` (`B3.2`) MUST invalidate
  //    `[0, frame_size_bytes)` upward so upper slot `8` (`$fp + 12`) is never lifted!
  RtlControlFlowGraph multi_slot_addr_cfg;
  multi_slot_addr_cfg.pass = RtlPassKind::kGreg;
  multi_slot_addr_cfg.sideband.frame_size_bytes = 16;
  multi_slot_addr_cfg.sideband.frame_pointer_needed = true;
  multi_slot_addr_cfg.rpo_blocks.push_back(RtlBasicBlock{
      .id = 0,
      .instructions =
          {
              "(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 12))) (reg:SI 4 a0))",
              "(set (reg:SI 4 a0) (reg:SI 30 $fp))",
              "(set (reg/i:SI 2 v0) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 12))))",
              "(use (reg/i:SI 2 v0))",
          },
  });
  SyncAllBlocks(&multi_slot_addr_cfg);

  const RtlControlFlowGraph lifted_multi_addr = InvertAlterReg(multi_slot_addr_cfg, o0_profile, 72);
  EXPECT_EQ(lifted_multi_addr.sideband.frame_size_bytes, 16);
  for (const auto& [_, hard] : lifted_multi_addr.sideband.reg_renumber) {
    EXPECT_NE(hard, -1);
  }

  // Also check `(plus:SI (reg:SI 30 $fp) (const_int 8))` in a 24-byte frame:
  // slot `0` stays valid below, while slots `8` and `16` are invalidated upward.
  RtlControlFlowGraph upward_addr_cfg;
  upward_addr_cfg.pass = RtlPassKind::kGreg;
  upward_addr_cfg.sideband.frame_size_bytes = 24;
  upward_addr_cfg.sideband.frame_pointer_needed = true;
  upward_addr_cfg.rpo_blocks.push_back(RtlBasicBlock{
      .id = 0,
      .instructions =
          {
              "(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 20))) (reg:SI 4 a0))",
              "(set (reg:SI 8 t0) (plus:SI (reg:SI 30 $fp) (const_int 8)))",
              "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) "
              "(mem:SI (plus:SI (reg:SI 30 $fp) (const_int 20)))))",
              "(use (reg/i:SI 2 v0))",
          },
  });
  SyncAllBlocks(&upward_addr_cfg);

  const RtlControlFlowGraph lifted_upward_addr = InvertAlterReg(upward_addr_cfg, o0_profile, 72);
  EXPECT_EQ(lifted_upward_addr.sideband.frame_size_bytes, 24);
  for (const auto& [_, hard] : lifted_upward_addr.sideband.reg_renumber) {
    EXPECT_NE(hard, -1);
  }

  // 3. Dynamic `$fp` indexing `(plus:SI (reg:SI 30 $fp) (reg:SI 8 t0))` when
  //    `outgoing_args_size == 16` (`B3.1`) MUST invalidate all slots `[0, frame_size_bytes)`.
  RtlControlFlowGraph dyn_fp_cfg;
  dyn_fp_cfg.pass = RtlPassKind::kGreg;
  dyn_fp_cfg.sideband.outgoing_args_size = 16;
  dyn_fp_cfg.sideband.frame_size_bytes = 16;
  dyn_fp_cfg.sideband.frame_pointer_needed = true;
  dyn_fp_cfg.rpo_blocks.push_back(RtlBasicBlock{
      .id = 0,
      .instructions =
          {
              "(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 28))) (reg:SI 4 a0))",
              "(set (reg:SI 8 t0) (ashift:SI (reg:SI 5 a1) (const_int 2)))",
              "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 30 $fp) (reg:SI 8 t0))))",
              "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 9 t1) "
              "(mem:SI (plus:SI (reg:SI 30 $fp) (const_int 28)))))",
              "(use (reg/i:SI 2 v0))",
          },
  });
  SyncAllBlocks(&dyn_fp_cfg);

  const RtlControlFlowGraph lifted_dyn_fp = InvertAlterReg(dyn_fp_cfg, o0_profile, 72);
  EXPECT_EQ(lifted_dyn_fp.sideband.frame_size_bytes, 16);
  for (const auto& [_, hard] : lifted_dyn_fp.sideband.reg_renumber) {
    EXPECT_NE(hard, -1);
  }

  // 4. `BLKmode` and cross-8-byte-chunk `MEM`s (`B3.3`) MUST invalidate every
  //    overlapped 8-byte slot in `[0, frame_size_bytes)`.
  RtlControlFlowGraph blk_and_cross_cfg;
  blk_and_cross_cfg.pass = RtlPassKind::kGreg;
  blk_and_cross_cfg.sideband.frame_size_bytes = 16;
  blk_and_cross_cfg.sideband.frame_pointer_needed = true;
  blk_and_cross_cfg.rpo_blocks.push_back(RtlBasicBlock{
      .id = 0,
      .instructions =
          {
              "(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 12))) (reg:SI 4 a0))",
              "(set (reg:DI 8 t0) (mem:DI (plus:SI (reg:SI 30 $fp) (const_int 4))))",
              "(set (reg/i:SI 2 v0) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 12))))",
              "(use (reg/i:SI 2 v0))",
          },
  });
  SyncAllBlocks(&blk_and_cross_cfg);

  const RtlControlFlowGraph lifted_cross = InvertAlterReg(blk_and_cross_cfg, o0_profile, 72);
  EXPECT_EQ(lifted_cross.sideband.frame_size_bytes, 16);
  for (const auto& [_, hard] : lifted_cross.sideband.reg_renumber) {
    EXPECT_NE(hard, -1);
  }

  RtlControlFlowGraph blkmode_cfg;
  blkmode_cfg.pass = RtlPassKind::kGreg;
  blkmode_cfg.sideband.frame_size_bytes = 16;
  blkmode_cfg.sideband.frame_pointer_needed = true;
  blkmode_cfg.rpo_blocks.push_back(RtlBasicBlock{
      .id = 0,
      .instructions =
          {
              "(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 12))) (reg:SI 4 a0))",
              "(set (mem:BLK (reg:SI 30 $fp)) (mem:BLK (reg:SI 5 a1)))",
              "(set (reg/i:SI 2 v0) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 12))))",
              "(use (reg/i:SI 2 v0))",
          },
  });
  SyncAllBlocks(&blkmode_cfg);

  const RtlControlFlowGraph lifted_blkmode = InvertAlterReg(blkmode_cfg, o0_profile, 72);
  EXPECT_EQ(lifted_blkmode.sideband.frame_size_bytes, 16);
  for (const auto& [_, hard] : lifted_blkmode.sideband.reg_renumber) {
    EXPECT_NE(hard, -1);
  }

  // 5. `-ffloat-store` (`B3.4`, last-flag-wins) forces unflagged `DFmode`/`SFmode`
  //    `expand_decl` locals onto the stack at `-O0`, so stack-slot lifting is disabled
  //    under `-ffloat-store` and re-enabled under `-ffloat-store -fno-float-store`.
  RtlControlFlowGraph float_store_cfg;
  float_store_cfg.pass = RtlPassKind::kGreg;
  float_store_cfg.sideband.frame_size_bytes = 8;
  float_store_cfg.sideband.frame_pointer_needed = true;
  float_store_cfg.rpo_blocks.push_back(RtlBasicBlock{
      .id = 0,
      .instructions =
          {
              "(set (mem:DF (reg:SI 30 $fp)) (reg:DF 44 $f12))",
              "(set (reg:DF 32 $f0) (mem:DF (reg:SI 30 $fp)))",
              "(set (reg/i:DF 32 $f0) (reg:DF 32 $f0))",
              "(use (reg/i:DF 32 $f0))",
          },
  });
  SyncAllBlocks(&float_store_cfg);

  const CompilationProfile float_store_profile{.optimize_level = 0,
                                               .c_flags = {"-O0", "-ffloat-store"}};
  hooks_.ApplyCompilationProfile(float_store_profile);
  const RtlControlFlowGraph lifted_fs = InvertAlterReg(float_store_cfg, float_store_profile, 72);
  EXPECT_EQ(lifted_fs.sideband.frame_size_bytes, 8);
  ASSERT_EQ(lifted_fs.sideband.reg_renumber.size(), 1u);
  EXPECT_EQ(lifted_fs.sideband.reg_renumber.at(72), 32);
  const RightInverseResult fs_res = verifier_.VerifyAlterRegRightInverse(float_store_cfg);
  EXPECT_TRUE(fs_res.matches) << fs_res.diff_detail;

  const CompilationProfile no_float_store_profile{
      .optimize_level = 0, .c_flags = {"-O0", "-ffloat-store", "-fno-float-store"}};
  hooks_.ApplyCompilationProfile(no_float_store_profile);
  const RtlControlFlowGraph lifted_no_fs =
      InvertAlterReg(float_store_cfg, no_float_store_profile, 72);
  EXPECT_EQ(lifted_no_fs.sideband.frame_size_bytes, 0);
  ASSERT_EQ(lifted_no_fs.sideband.reg_renumber.size(), 2u);
  EXPECT_EQ(lifted_no_fs.sideband.reg_renumber.at(72), 32);
  EXPECT_EQ(lifted_no_fs.sideband.reg_renumber.at(73), -1);
  const RightInverseResult no_fs_res = verifier_.VerifyAlterRegRightInverse(float_store_cfg);
  EXPECT_TRUE(no_fs_res.matches) << no_fs_res.diff_detail;

  // 6. At `opt_level > 0` (`B3.5`, e.g. `-O2 -fno-omit-frame-pointer`), `$fp`-relative
  //    stack slots belong to `reload` (`InvertReload`), NEVER `InvertAlterReg`.
  hooks_.ApplyCompilationProfile(o2_profile);
  const RtlControlFlowGraph lifted_o2_fp = InvertAlterReg(float_store_cfg, o2_profile, 72);
  EXPECT_EQ(lifted_o2_fp.sideband.frame_size_bytes, 8);
  ASSERT_EQ(lifted_o2_fp.sideband.reg_renumber.size(), 1u);
  EXPECT_EQ(lifted_o2_fp.sideband.reg_renumber.at(72), 32);
  const RightInverseResult o2_fp_res = verifier_.VerifyAlterRegRightInverse(float_store_cfg);
  EXPECT_TRUE(o2_fp_res.matches) << o2_fp_res.diff_detail;

  // 7. When `frame_pointer_needed == false`, `$30` (`$s8`) dereferences are pointer loads.
  RtlControlFlowGraph s8_ptr_cfg = float_store_cfg;
  s8_ptr_cfg.sideband.frame_pointer_needed = false;
  hooks_.ApplyCompilationProfile(o0_profile);
  const RtlControlFlowGraph lifted_s8 = InvertAlterReg(s8_ptr_cfg, o0_profile, 72);
  EXPECT_EQ(lifted_s8.sideband.frame_size_bytes, 8);
  ASSERT_EQ(lifted_s8.sideband.reg_renumber.size(), 1u);
  EXPECT_EQ(lifted_s8.sideband.reg_renumber.at(72), 32);
  const RightInverseResult s8_res = verifier_.VerifyAlterRegRightInverse(s8_ptr_cfg);
  EXPECT_TRUE(s8_res.matches) << s8_res.diff_detail;
}

TEST_F(InvertAlterRegTest, PreservesFixedStatusAndAccumulatorHardRegisters) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kGreg;
  cfg.rpo_blocks.push_back(RtlBasicBlock{
      .id = 0,
      .instructions =
          {
              "(set (reg:CC 67 $fcr31) (eq:CC (reg:SF 44 $f12) (reg:SF 46 $f14)))",
              "(set (reg:SI 64 hi) (reg:SI 4 a0))",
              "(set (reg:SI 65 lo) (reg:SI 5 a1))",
              "(set (reg:SI 2 v0) (plus:SI (reg:SI 64 hi) (reg:SI 65 lo)))",
              "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 0 $0)))",
              "(use (reg/i:SI 2 v0))",
          },
  });
  SyncAllBlocks(&cfg);

  const RtlControlFlowGraph lifted = InvertAlterReg(cfg, 72);
  ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[0],
            "(set (reg:CC 67 $fcr31) (eq:CC (reg:SF 44 $f12) (reg:SF 46 $f14)))");
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[1], "(set (reg:SI 64 hi) (reg:SI 4 a0))");
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[2], "(set (reg:SI 65 lo) (reg:SI 5 a1))");
  ASSERT_EQ(lifted.sideband.reg_renumber.size(), 1u);
  EXPECT_EQ(lifted.sideband.reg_renumber.at(72), 2);

  const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail;
}

TEST_F(InvertAlterRegTest, LiftsGeneralPurposeS8DisjointWebsWhenFramePointerOmitted) {
  // When `!frame_pointer_needed` and `-fomit-frame-pointer` holds (`-O1+`),
  // `$30` (`$s8`) is an allocatable callee-saved GPR (`reload1.c:2365`) whose
  // disjoint DU webs must be lifted to distinct pseudos (`reg_renumber == 30`)
  // and verified via `VerifyAlterRegRightInverse`.
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kGreg;
  cfg.sideband.frame_size_bytes = 16;
  cfg.sideband.frame_pointer_needed = false;
  cfg.sideband.saved_gpr_regnos = {30};
  cfg.rpo_blocks.push_back(RtlBasicBlock{
      .id = 0,
      .instructions =
          {
              "(set (reg:SI 30 $fp) (plus:SI (reg:SI 4 a0) (const_int 1)))",
              "(set (reg:SI 8 t0) (ashift:SI (reg:SI 30 $fp) (const_int 2))) "
              "(expr_list:REG_DEAD (reg:SI 30 $fp) (nil))",
              "(set (reg:SI 30 $fp) (minus:SI (reg:SI 5 a1) (const_int 3)))",
              "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 30 $fp))) "
              "(expr_list:REG_DEAD (reg:SI 8 t0) (expr_list:REG_DEAD (reg:SI 30 $fp) (nil)))",
              "(use (reg/i:SI 2 v0))",
          },
  });
  SyncAllBlocks(&cfg);

  const RtlControlFlowGraph lifted = InvertAlterReg(cfg, 72);
  ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
  int s8_pseudo_count = 0;
  for (const auto& [p, hard] : lifted.sideband.reg_renumber) {
    if (hard == 30) {
      ++s8_pseudo_count;
    }
  }
  EXPECT_EQ(s8_pseudo_count, 2);

  const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail;

  // Negative check: under `-fno-omit-frame-pointer` (or `frame_pointer_needed`),
  // `$30` is fixed as `$fp` and must NOT be lifted to a pseudo.
  const CompilationProfile no_omit_fp{.optimize_level = 2,
                                      .c_flags = {"-O2", "-fno-omit-frame-pointer"}};
  const RtlControlFlowGraph lifted_fixed_fp = InvertAlterReg(cfg, no_omit_fp, 72);
  for (const auto& [_, hard] : lifted_fixed_fp.sideband.reg_renumber) {
    EXPECT_NE(hard, 30);
  }
}

TEST_F(InvertAlterRegTest, RejectsInvalidAndMalformedInputs) {
  RtlControlFlowGraph empty_cfg;
  EXPECT_TRUE(InvertAlterReg(empty_cfg).rpo_blocks.empty());

  RtlControlFlowGraph valid_cfg;
  valid_cfg.pass = RtlPassKind::kGreg;
  valid_cfg.rpo_blocks.push_back(RtlBasicBlock{
      .id = 0,
      .instructions = {"(set (reg:SI 2 v0) (const_int 1))"},
  });
  SyncAllBlocks(&valid_cfg);

  // Reject `first_pseudo_regno < 68` (including `kMipsStatusRegnum == 67`).
  EXPECT_TRUE(InvertAlterReg(valid_cfg, 67).rpo_blocks.empty());
  EXPECT_TRUE(InvertAlterReg(valid_cfg, 66).rpo_blocks.empty());
  EXPECT_TRUE(InvertAlterReg(valid_cfg, -1).rpo_blocks.empty());

  // Reject mismatched block id.
  RtlControlFlowGraph bad_id_cfg = valid_cfg;
  bad_id_cfg.rpo_blocks[0].id = 3;
  EXPECT_TRUE(InvertAlterReg(bad_id_cfg).rpo_blocks.empty());

  // Reject out-of-bounds successor.
  RtlControlFlowGraph bad_succ_cfg = valid_cfg;
  bad_succ_cfg.rpo_blocks[0].successors = {1};
  EXPECT_TRUE(InvertAlterReg(bad_succ_cfg).rpo_blocks.empty());

  // Reject out-of-bounds `addr_vec_targets`.
  RtlControlFlowGraph bad_target_cfg = valid_cfg;
  bad_target_cfg.rpo_blocks[0].addr_vec_targets = {2};
  EXPECT_TRUE(InvertAlterReg(bad_target_cfg).rpo_blocks.empty());

  // Reject empty instruction string.
  RtlControlFlowGraph empty_insn_cfg = valid_cfg;
  empty_insn_cfg.rpo_blocks[0].instructions = {""};
  EXPECT_TRUE(InvertAlterReg(empty_insn_cfg).rpo_blocks.empty());

  // Reject unbalanced parentheses.
  RtlControlFlowGraph unbalanced_cfg = valid_cfg;
  unbalanced_cfg.rpo_blocks[0].instructions = {"(set (reg:SI 2 v0) (const_int 1)"};
  EXPECT_TRUE(InvertAlterReg(unbalanced_cfg).rpo_blocks.empty());

  // Reject unknown RTL opcode.
  RtlControlFlowGraph unknown_op_cfg = valid_cfg;
  unknown_op_cfg.rpo_blocks[0].instructions = {"(bogus_rtl_op (reg:SI 2 v0))"};
  EXPECT_TRUE(InvertAlterReg(unknown_op_cfg).rpo_blocks.empty());

  // Reject negative register number.
  RtlControlFlowGraph neg_reg_cfg = valid_cfg;
  neg_reg_cfg.rpo_blocks[0].instructions = {"(set (reg:SI -2) (const_int 1))"};
  EXPECT_TRUE(InvertAlterReg(neg_reg_cfg).rpo_blocks.empty());

  // Reject malformed 1-element sequence and non-wrapper sequence children.
  RtlControlFlowGraph bad_seq_cfg = valid_cfg;
  bad_seq_cfg.rpo_blocks[0].instructions = {
      "(sequence [(insn (set (reg:SI 2 v0) (const_int 1)))])"};
  EXPECT_TRUE(InvertAlterReg(bad_seq_cfg).rpo_blocks.empty());

  RtlControlFlowGraph non_wrapper_seq_cfg = valid_cfg;
  non_wrapper_seq_cfg.rpo_blocks[0].instructions = {
      "(sequence [(set (reg:SI 2 v0) (const_int 1)) (set (reg:SI 3 v1) (const_int 2))])"};
  EXPECT_TRUE(InvertAlterReg(non_wrapper_seq_cfg).rpo_blocks.empty());

  // Reject malformed `epilogue_delay_pattern`.
  RtlControlFlowGraph bad_ep_delay_cfg = valid_cfg;
  bad_ep_delay_cfg.sideband.epilogue_delay_pattern = "(set (reg:SI -5) (const_int 0))";
  EXPECT_TRUE(InvertAlterReg(bad_ep_delay_cfg).rpo_blocks.empty());
}

TEST_F(InvertAlterRegTest, LiftsGeneralPurposeS8CalleeSavedPseudoUnderOmitFramePointer) {
  // Under `-O1+` (`-fomit-frame-pointer` by default on MIPS when
  // `frame_pointer_needed == false`), `$30` (`$s8` / `fp`) is a general-purpose
  // callee-saved register allocated by `local-alloc` / `global_alloc` and
  // rewritten in-place by `alter_reg`. Verify `InvertAlterReg` lifts `$30` to a
  // pseudo with `reg_renumber == 30` and satisfies `SubfunctionId::kAlterReg`
  // right-inverse replay (`matches == true`).
  SubfunctionBoundarySnapshot snap;
  snap.subfunction_id = SubfunctionId::kAlterReg;
  snap.optimize_level = 2;
  snap.c_flags = {"-O2"};
  snap.post_state.pass = RtlPassKind::kGreg;
  snap.post_state.sideband.frame_size_bytes = 24;
  snap.post_state.sideband.outgoing_args_size = 16;
  snap.post_state.sideband.frame_pointer_needed = false;
  snap.post_state.sideband.saved_gpr_regnos = {30, 31};
  snap.post_state.rpo_blocks.push_back(RtlBasicBlock{
      .id = 0,
      .instructions =
          {
              "(set (reg:SI 30 $fp) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
              "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"helper\"))) "
              "(const_int 16))) (clobber (reg:SI 31 ra)) ] )",
              "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 30 $fp))) "
              "(expr_list:REG_DEAD (reg:SI 30 $fp) (nil))",
              "(use (reg/i:SI 2 v0))",
          },
  });
  SyncAllBlocks(&snap.post_state);
  snap.post_state.rpo_blocks[0].rtl_insns[1].has_explicit_call_fusage = true;
  snap.post_state.rpo_blocks[0].rtl_insns[1].call_fusage = {
      RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4)),
  };

  const CompilationProfile o2_profile{snap.optimize_level, snap.c_flags, {}};
  const RtlControlFlowGraph lifted = InvertAlterReg(snap.post_state, o2_profile, 80);
  ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
  bool found_s8_pseudo = false;
  for (const auto& [pseudo, hr] : lifted.sideband.reg_renumber) {
    if (hr == 30) {
      found_s8_pseudo = true;
    }
  }
  EXPECT_TRUE(found_s8_pseudo);

  const RightInverseResult res = verifier_.VerifySubfunctionBoundaryRightInverse(snap);
  EXPECT_TRUE(res.matches) << res.diff_detail << "\nexpected:\n"
                           << res.expected_summary << "\nactual:\n"
                           << res.actual_summary;

  // Negative check: when `frame_pointer_needed == true`, `$30` is the hardware
  // frame pointer and must NOT be lifted to a general-purpose pseudo.
  RtlControlFlowGraph fp_needed_cfg = snap.post_state;
  fp_needed_cfg.sideband.frame_pointer_needed = true;
  const RtlControlFlowGraph lifted_fp = InvertAlterReg(fp_needed_cfg, o2_profile, 80);
  for (const auto& [pseudo, hr] : lifted_fp.sideband.reg_renumber) {
    EXPECT_NE(hr, 30);
  }
}

TEST_F(InvertAlterRegTest, VerifierRejectsCorruptedInverseProvider) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kGreg;
  cfg.rpo_blocks.push_back(RtlBasicBlock{
      .id = 0,
      .instructions =
          {
              "(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1)))",
              "(set (reg/i:SI 2 v0) (reg:SI 2 v0))",
              "(use (reg/i:SI 2 v0))",
          },
  });
  SyncAllBlocks(&cfg);

  CorruptedAlterRegProvider corrupted_provider;
  RightInverseVerifier bad_verifier(&ctx_, &hooks_, &corrupted_provider);
  const RightInverseResult res = bad_verifier.VerifyAlterRegRightInverse(cfg);
  EXPECT_FALSE(res.matches);
}

TEST_F(InvertAlterRegTest, DoesNotLiftOrphanedPostReloadRegLibcallClobberWithoutMatchingRetval) {
  // When post-reload dead-code elimination deletes the `REG_RETVAL` instruction of an
  // `emit_no_conflict_block`, an orphaned `(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL ...)`
  // can remain immediately before a separate downstream `DImode` computation in `$2`.
  // `InvertAlterReg` must keep the orphaned clobber pinned on physical hard register `2` rather
  // than merging it into the downstream `DImode` pseudo web.
  RtlControlFlowGraph raw_cfg;
  raw_cfg.pass = RtlPassKind::kGreg;
  raw_cfg.rpo_blocks = {
      RtlBasicBlock{
          .id = 0,
          .instructions =
              {
                  "(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL 0 (nil))",
                  "(set (subreg:SI (reg:DI 2 v0) 0) (ashiftrt:SI (reg:SI 4 a0) (const_int 31)))",
                  "(set (subreg:SI (reg:DI 2 v0) 1) (reg:SI 4 a0)) "
                  "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                  "(set (pc) (label_ref L0))",
              },
          .successors = {1},
          .has_trailing_barrier = true,
      },
      RtlBasicBlock{
          .id = 1,
          .instructions =
              {
                  "(set (reg/i:DI 2 v0) (plus:DI (reg:DI 2 v0) (reg:DI 6 a2))) "
                  "(expr_list:REG_DEAD (reg:DI 2 v0) (expr_list:REG_DEAD (reg:DI 6 a2) (nil)))",
                  "(use (reg/i:DI 2 v0))",
              },
          .has_label = true,
      },
  };
  SyncAllBlocks(&raw_cfg);
  ctx_.MaterializeFromCfg(raw_cfg);
  const RtlControlFlowGraph orphan_cfg =
      ctx_.DematerializeToCfg(ctx_.GetInsns(), RtlPassKind::kGreg);

  const RtlControlFlowGraph lifted = InvertAlterReg(orphan_cfg, 72);
  ASSERT_EQ(lifted.rpo_blocks.size(), 2u);
  auto clob_parsed = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[0]);
  ASSERT_TRUE(clob_parsed.ok());
  EXPECT_EQ(clob_parsed->pattern.ToSexprString(), "(clobber (reg:DI 2 v0))")
      << orphan_cfg.FormatSummary() << "\nlifted:\n"
      << lifted.FormatSummary();
  // Downstream `DImode` pseudo in `$2` still lifts cleanly (`reg_n_sets == 2`) without absorbing
  // the orphaned `REG_LIBCALL` clobber.
  ASSERT_EQ(lifted.sideband.reg_renumber.size(), 1u);
  EXPECT_EQ(lifted.sideband.reg_renumber.at(72), 2);
  EXPECT_EQ(lifted.sideband.reg_n_sets.at(72), 2);
  const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(orphan_cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail;
}

TEST_F(InvertAlterRegTest, RegDeadSplitsKilledHardRegWebsAndO0RegEqualSelfMoveUnifiesDiWeb) {
  // 1. At `-O2`, an explicit `REG_DEAD` note on `(reg:SI 2 v0)` kills `v0`'s reaching definition
  //    both before a subsequent destination write in the same block and across a loop backedge,
  //    keeping the pre-death web (`r72`) separate from the post-death web (`r74`).
  RtlControlFlowGraph raw_loop_cfg;
  raw_loop_cfg.pass = RtlPassKind::kGreg;
  raw_loop_cfg.rpo_blocks = {
      RtlBasicBlock{
          .id = 0,
          .instructions =
              {
                  "(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1)))",
              },
          .successors = {1},
      },
      RtlBasicBlock{
          .id = 1,
          .instructions =
              {
                  "(set (reg:SI 3 v1) (plus:SI (reg:SI 2 v0) (reg:SI 5 a1))) "
                  "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                  "(set (reg:SI 2 v0) (plus:SI (reg:SI 3 v1) (const_int 1)))",
                  "(set (pc) (if_then_else (ne (reg:SI 2 v0) (const_int 10)) "
                  "(label_ref L0) (pc))) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
              },
          .successors = {1, 2},
          .has_label = true,
      },
      RtlBasicBlock{
          .id = 2,
          .instructions =
              {
                  "(set (reg/i:SI 2 v0) (reg:SI 3 v1))",
                  "(use (reg/i:SI 2 v0))",
              },
          .successors = {},
      },
  };
  SyncAllBlocks(&raw_loop_cfg);
  const CompilationProfile o2_prof{2, {"-O2", "-mips2"}, {}};
  hooks_.ApplyCompilationProfile(o2_prof);
  regclass_init();
  ctx_.MaterializeFromCfg(raw_loop_cfg);
  const RtlControlFlowGraph loop_cfg = ctx_.DematerializeToCfg(ctx_.GetInsns(), RtlPassKind::kGreg);

  const RtlControlFlowGraph lifted_loop = InvertAlterReg(loop_cfg, o2_prof, 72);
  // Two distinct pseudos on hard reg `2` (`r72` in B0->B1[0] and `r74` in B1[1]->B1[2]),
  // not coalesced across `REG_DEAD (reg:SI 2 v0)`.
  int count_hr2_split_pseudos = 0;
  for (const auto& [pseudo, hr] : lifted_loop.sideband.reg_renumber) {
    if (hr == 2) {
      ++count_hr2_split_pseudos;
    }
  }
  EXPECT_EQ(count_hr2_split_pseudos, 2);
  const RightInverseResult loop_res = verifier_.VerifyAlterRegRightInverse(loop_cfg);
  EXPECT_TRUE(loop_res.matches) << loop_res.diff_detail;

  // 2. At `-O0`, `optabs.c` inline `DImode` sequence finishes with `(set (reg:DI 2 v0) (reg:DI 2
  //    v0)) (expr_list:REG_EQUAL ...)` WITHOUT `REG_RETVAL` when no `REG_LIBCALL` note was emitted.
  //    `InvertAlterReg` must unify the subreg writes before the self-move with the `DImode` web
  //    after the self-move into a single pseudo (`-O0` `stupid` allocation).
  RtlControlFlowGraph raw_o0_self_move;
  raw_o0_self_move.pass = RtlPassKind::kGreg;
  raw_o0_self_move.rpo_blocks = {
      RtlBasicBlock{
          .id = 0,
          .instructions =
              {
                  "(set (subreg:SI (reg:DI 2 v0) 0) (ashiftrt:SI (reg:SI 4 a0) (const_int 31)))",
                  "(set (subreg:SI (reg:DI 2 v0) 1) (reg:SI 4 a0))",
                  "(set (reg:DI 2 v0) (reg:DI 2 v0)) "
                  "(expr_list:REG_EQUAL (sign_extend:DI (reg:SI 4 a0)) (nil))",
                  "(set (reg/i:DI 2 v0) (reg:DI 2 v0))",
                  "(use (reg/i:DI 2 v0))",
              },
      },
  };
  SyncAllBlocks(&raw_o0_self_move);
  const CompilationProfile o0_prof{0, {"-O0", "-mips2"}, {}};
  hooks_.ApplyCompilationProfile(o0_prof);
  regclass_init();
  ctx_.MaterializeFromCfg(raw_o0_self_move);
  const RtlControlFlowGraph o0_self_move_cfg =
      ctx_.DematerializeToCfg(ctx_.GetInsns(), RtlPassKind::kGreg);

  const RtlControlFlowGraph lifted_o0 = InvertAlterReg(o0_self_move_cfg, o0_prof, 72);
  int count_hr2_pseudos = 0;
  for (const auto& [pseudo, hr] : lifted_o0.sideband.reg_renumber) {
    if (hr == 2) {
      ++count_hr2_pseudos;
    }
  }
  EXPECT_EQ(count_hr2_pseudos, 1);
  const RightInverseResult o0_res = verifier_.VerifyAlterRegRightInverse(o0_self_move_cfg);
  EXPECT_TRUE(o0_res.matches) << o0_res.diff_detail;
}

TEST_F(InvertAlterRegTest, DeterministicallyCoalescesMultiBlockFramePointerLocalsWithoutOrphans) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-fomit-frame-pointer"}, {}};

  // Three non-entry blocks (`B1`, `B3`, `B4`) each contain a single-block local computation in
  // `$fp` (`30`) when `!frame_pointer_needed`. `RunSingleLocalResolutionIteration` +
  // `ApplyLocalResolutionRewrites` must transitively coalesce all three into a single canonical
  // `$30` pseudo with zero orphaned `reg_renumber` references in the lifted RTL.
  RtlControlFlowGraph raw_fp_cfg;
  raw_fp_cfg.pass = RtlPassKind::kGreg;
  raw_fp_cfg.sideband.frame_pointer_needed = false;
  raw_fp_cfg.sideband.saved_gpr_regnos = {30};
  raw_fp_cfg.rpo_blocks = {
      RtlBasicBlock{
          .id = 0,
          .instructions =
              {
                  "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
                  "(label_ref L0) (pc)))",
              },
          .successors = {2, 1},
      },
      RtlBasicBlock{
          .id = 1,
          .instructions =
              {
                  "(set (reg:SI 30 $fp) (plus:SI (reg:SI 5 a1) (const_int 1))) "
                  "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
                  "(set (mem:SI (reg:SI 6 a2)) (reg:SI 30 $fp)) "
                  "(expr_list:REG_DEAD (reg:SI 30 $fp) (expr_list:REG_DEAD (reg:SI 6 a2) (nil)))",
                  "(set (pc) (label_ref L2))",
              },
          .successors = {5},
      },
      RtlBasicBlock{
          .id = 2,
          .instructions =
              {
                  "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 1)) "
                  "(label_ref L1) (pc))) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
              },
          .successors = {4, 3},
          .has_label = true,
      },
      RtlBasicBlock{
          .id = 3,
          .instructions =
              {
                  "(set (reg:SI 30 $fp) (plus:SI (reg:SI 5 a1) (const_int 2))) "
                  "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
                  "(set (mem:SI (reg:SI 6 a2)) (reg:SI 30 $fp)) "
                  "(expr_list:REG_DEAD (reg:SI 30 $fp) (expr_list:REG_DEAD (reg:SI 6 a2) (nil)))",
                  "(set (pc) (label_ref L2))",
              },
          .successors = {5},
      },
      RtlBasicBlock{
          .id = 4,
          .instructions =
              {
                  "(set (reg:SI 30 $fp) (plus:SI (reg:SI 5 a1) (const_int 3))) "
                  "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
                  "(set (mem:SI (reg:SI 6 a2)) (reg:SI 30 $fp)) "
                  "(expr_list:REG_DEAD (reg:SI 30 $fp) (expr_list:REG_DEAD (reg:SI 6 a2) (nil)))",
              },
          .successors = {5},
          .has_label = true,
      },
      RtlBasicBlock{
          .id = 5,
          .instructions =
              {
                  "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
              },
          .has_label = true,
      },
  };
  SyncAllBlocks(&raw_fp_cfg);
  hooks_.ApplyCompilationProfile(o2_prof);
  regclass_init();
  ctx_.MaterializeFromCfg(raw_fp_cfg);
  const RtlControlFlowGraph fp_cfg = ctx_.DematerializeToCfg(ctx_.GetInsns(), RtlPassKind::kGreg);

  const RtlControlFlowGraph lifted_fp = InvertAlterReg(fp_cfg, o2_prof, 72);
  int count_hr30 = 0;
  for (const auto& [pseudo, hr] : lifted_fp.sideband.reg_renumber) {
    if (hr == 30) {
      ++count_hr30;
    }
  }
  EXPECT_EQ(count_hr30, 1) << lifted_fp.FormatSummary();
  for (const RtlBasicBlock& blk : lifted_fp.rpo_blocks) {
    for (const std::string& insn_s : blk.instructions) {
      const auto pn = ParsePatternAndNotes(insn_s);
      ASSERT_TRUE(pn.ok());
      pn->pattern.Visit([&](const RtlExpr& e) {
        if (e.IsPseudoReg()) {
          EXPECT_TRUE(lifted_fp.sideband.reg_renumber.contains(e.RegNo()))
              << "Orphaned pseudo " << e.RegNo() << " in:\n"
              << lifted_fp.FormatSummary();
        }
      });
    }
  }
  const RightInverseResult fp_res = verifier_.VerifyAlterRegRightInverse(fp_cfg);
  EXPECT_TRUE(fp_res.matches) << fp_res.diff_detail;
}

TEST_F(InvertAlterRegTest, DemotesFalsePreferenceConflictWebAndPreservesPinnedArithmeticRmw) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips1", "-funsigned-char"}, {}};

  // 1. Multi-block `QImode` web in `$6` feeds `(set (reg:SI 2 v0) (plus:SI (subreg:SI (reg:QI 6)
  //    0) 32))` where `$2` is pinned by `(set (mem:QI ...) (reg:QI 2 v0))`, while a cross-edge
  //    `$2` web (`B0[1] -> B1[0..1]`) overlaps `$6` without preferring `$2` itself.
  //    `InvertAlterReg` must demote the hoisted `B0[1] -> B1[0..1]` web back to `(reg:SI 2 v0)`
  //    while lifting `$6` (`QImode` global) and `$3` (`B1` local comparison) to pseudos.
  RtlControlFlowGraph raw_pref_cfg;
  raw_pref_cfg.pass = RtlPassKind::kGreg;
  raw_pref_cfg.rpo_blocks = {
      RtlBasicBlock{
          .id = 0,
          .instructions =
              {
                  "(set (reg:QI 6 a2) (mem:QI (reg:SI 4 a0)))",
                  "(set (reg:SI 2 v0) (plus:SI (subreg:SI (reg:QI 6 a2) 0) (const_int -65)))",
                  "(set (pc) (if_then_else (ne:SI (reg:SI 5 a1) (const_int 0)) "
                  "(label_ref L1) (pc)))",
              },
          .successors = {3, 1},
      },
      RtlBasicBlock{
          .id = 1,
          .instructions =
              {
                  "(set (reg:SI 3 v1) (ltu:SI (reg:SI 2 v0) (const_int 26)))",
                  "(set (mem:SI (reg:SI 5 a1)) (reg:SI 2 v0)) "
                  "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
                  "(set (pc) (if_then_else (eq:SI (reg:SI 3 v1) (const_int 0)) "
                  "(label_ref L1) (pc))) (expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
              },
          .successors = {3, 2},
      },
      RtlBasicBlock{
          .id = 2,
          .instructions =
              {
                  "(set (reg:SI 2 v0) (plus:SI (subreg:SI (reg:QI 6 a2) 0) (const_int 32))) "
                  "(expr_list:REG_DEAD (reg:QI 6 a2) (nil))",
                  "(set (mem:QI (reg:SI 4 a0)) (reg:QI 2 v0)) "
                  "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))",
              },
          .successors = {3},
      },
      RtlBasicBlock{
          .id = 3,
          .instructions =
              {
                  "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
              },
          .has_label = true,
      },
  };
  SyncAllBlocks(&raw_pref_cfg);
  hooks_.ApplyCompilationProfile(o2_prof);
  regclass_init();
  ctx_.MaterializeFromCfg(raw_pref_cfg);
  const RtlControlFlowGraph pref_cfg = ctx_.DematerializeToCfg(ctx_.GetInsns(), RtlPassKind::kGreg);

  const RtlControlFlowGraph lifted_pref = InvertAlterReg(pref_cfg, o2_prof, 72);
  int count_hr3 = 0;
  int count_hr6 = 0;
  int count_hr2 = 0;
  for (const auto& [pseudo, hr] : lifted_pref.sideband.reg_renumber) {
    if (hr == 3) ++count_hr3;
    if (hr == 6) ++count_hr6;
    if (hr == 2) ++count_hr2;
  }
  EXPECT_EQ(count_hr3, 1) << lifted_pref.FormatSummary();
  EXPECT_EQ(count_hr6, 1) << lifted_pref.FormatSummary();
  EXPECT_EQ(count_hr2, 0) << lifted_pref.FormatSummary();
  EXPECT_NE(lifted_pref.rpo_blocks[1].instructions[0].find("(reg:SI 2 v0)"), std::string::npos)
      << lifted_pref.FormatSummary();
  const RightInverseResult pref_res = verifier_.VerifyAlterRegRightInverse(pref_cfg);
  EXPECT_TRUE(pref_res.matches) << pref_res.diff_detail;

  // 2. Loop-carried non-`REG_DEAD` arithmetic RMW on an entry-pinned argument register (`$4 a0`)
  //    at `-O2` keeps `SET_DEST` pinned to `$4 a0` where it merges with entry `$4 a0` at the loop
  //    header rather than splitting off a conflicting pseudo.
  RtlControlFlowGraph raw_rmw_cfg;
  raw_rmw_cfg.pass = RtlPassKind::kGreg;
  raw_rmw_cfg.rpo_blocks = {
      RtlBasicBlock{
          .id = 0,
          .instructions =
              {
                  "(set (reg/i:SI 2 v0) (mem:SI (reg:SI 4 a0)))",
                  "(set (pc) (if_then_else (eq:SI (reg/i:SI 2 v0) (const_int 0)) "
                  "(label_ref L1) (pc)))",
              },
          .successors = {2, 1},
          .has_label = true,
      },
      RtlBasicBlock{
          .id = 1,
          .instructions =
              {
                  "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 4)))",
                  "(set (pc) (label_ref L0))",
              },
          .successors = {0},
      },
      RtlBasicBlock{
          .id = 2,
          .instructions =
              {
                  "(use (reg/i:SI 2 v0))",
              },
          .has_label = true,
      },
  };
  SyncAllBlocks(&raw_rmw_cfg);
  ctx_.MaterializeFromCfg(raw_rmw_cfg);
  const RtlControlFlowGraph rmw_cfg = ctx_.DematerializeToCfg(ctx_.GetInsns(), RtlPassKind::kGreg);
  const RtlControlFlowGraph lifted_rmw = InvertAlterReg(rmw_cfg, o2_prof, 72);
  EXPECT_TRUE(lifted_rmw.sideband.reg_renumber.empty()) << lifted_rmw.FormatSummary();
  const RightInverseResult rmw_res = verifier_.VerifyAlterRegRightInverse(rmw_cfg);
  EXPECT_TRUE(rmw_res.matches) << rmw_res.diff_detail;
}

TEST_F(InvertAlterRegTest,
       CoalesceSameRegRenumberRmwPseudosIsInvariantToIncomingRegDeadAndLiveAtStartSideband) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips1"}, {}};
  hooks_.ApplyCompilationProfile(o2_prof);

  auto strip_notes_and_live_at_start = [](const RtlControlFlowGraph& in) {
    RtlControlFlowGraph stripped = in;
    stripped.sideband.basic_block_live_at_start.clear();
    for (RtlBasicBlock& blk : stripped.rpo_blocks) {
      for (std::string& insn_str : blk.instructions) {
        auto pn = ParsePatternAndNotes(insn_str);
        EXPECT_TRUE(pn.ok()) << insn_str;
        if (pn.ok()) {
          pn->reg_notes.clear();
          insn_str = FormatGccPrintRtlPatternAndNotes(pn->pattern, pn->reg_notes,
                                                      pn->bracketed_notes, /*call_fusage=*/{});
        }
      }
      blk.SyncRtlInsnsFromInstructions();
    }
    return stripped;
  };

  // Case A (coalesces): `$v1` (`reg 3`) conflicts with global `$v0` (`reg 2`) across `B0 -> B1`
  // (`global_alloc` assigns `$v0 -> 2`, `$v1 -> 3`). After `$v0` dies in `B1`, `$v1` is updated
  // via a `PARALLEL` RMW (`p_r != p_w`, `!w_global`) and stored before `B2`; left uncoalesced,
  // `local_alloc` assigns the local RMW output `$v0` (`2 != 3`). Both with full `REG_DEAD` +
  // `basic_block_live_at_start` and with both stripped, `CoalesceRmwSameRegPseudosWithModel`
  // coalesces the RMW into the single global `$v1` pseudo (`73`) and matches live GCC `kAlterReg`,
  // `kBlockAlloc`, and `kGlobalAlloc`.
  RtlControlFlowGraph raw_coalesce;
  raw_coalesce.pass = RtlPassKind::kGreg;
  raw_coalesce.rpo_blocks = {
      RtlBasicBlock{
          .id = 0,
          .instructions =
              {
                  "(set (reg:SI 3 v1) (mem:SI (plus:SI (reg:SI 5 a1) (const_int 8))))",
                  "(set (reg:SI 2 v0) (mem:SI (reg:SI 5 a1)))",
                  "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 4 a0)))",
                  "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 11)))",
                  "(set (pc) (label_ref L0))",
              },
          .successors = {1},
          .has_trailing_barrier = true,
      },
      RtlBasicBlock{
          .id = 1,
          .instructions =
              {
                  "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (reg:SI 2 v0))) "
                  "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                  "(parallel[ (set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (reg:SI 4 a0))) "
                  "(clobber (reg:SI 1 at)) ] ) (expr_list:REG_DEAD (reg:SI 4 a0) "
                  "(expr_list:REG_UNUSED (reg:SI 1 at) (nil)))",
                  "(set (mem:SI (reg:SI 5 a1)) (reg:SI 3 v1)) "
                  "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
                  "(set (reg/i:SI 2 v0) (mem:SI (reg:SI 5 a1))) "
                  "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
                  "(set (pc) (label_ref L1))",
              },
          .successors = {2},
          .has_label = true,
          .has_trailing_barrier = true,
      },
      RtlBasicBlock{
          .id = 2,
          .instructions =
              {
                  "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))",
              },
          .has_label = true,
      },
  };
  SyncAllBlocks(&raw_coalesce);
  ctx_.MaterializeFromCfg(raw_coalesce);
  RtlControlFlowGraph coalesce_with_notes =
      ctx_.DematerializeToCfg(ctx_.GetInsns(), RtlPassKind::kGreg);
  coalesce_with_notes.sideband.basic_block_live_at_start = {
      {0, {4, 5}},
      {1, {2, 3, 4, 5}},
      {2, {2}},
  };
  const RtlControlFlowGraph coalesce_stripped = strip_notes_and_live_at_start(coalesce_with_notes);

  const RtlControlFlowGraph lifted_coalesce_notes =
      InvertAlterReg(coalesce_with_notes, o2_prof, 72);
  const RtlControlFlowGraph lifted_coalesce_stripped =
      InvertAlterReg(coalesce_stripped, o2_prof, 72);
  EXPECT_EQ(lifted_coalesce_notes.sideband.reg_renumber.size(), 2u);
  EXPECT_EQ(lifted_coalesce_stripped.sideband.reg_renumber,
            lifted_coalesce_notes.sideband.reg_renumber);
  ASSERT_EQ(lifted_coalesce_stripped.rpo_blocks.size(), lifted_coalesce_notes.rpo_blocks.size());
  for (size_t b = 0; b < lifted_coalesce_notes.rpo_blocks.size(); ++b) {
    ASSERT_EQ(lifted_coalesce_stripped.rpo_blocks[b].instructions.size(),
              lifted_coalesce_notes.rpo_blocks[b].instructions.size());
    for (size_t i = 0; i < lifted_coalesce_notes.rpo_blocks[b].instructions.size(); ++i) {
      auto pn_notes = ParsePatternAndNotes(lifted_coalesce_notes.rpo_blocks[b].instructions[i]);
      auto pn_strip = ParsePatternAndNotes(lifted_coalesce_stripped.rpo_blocks[b].instructions[i]);
      ASSERT_TRUE(pn_notes.ok() && pn_strip.ok());
      EXPECT_EQ(pn_strip->pattern.ToSexprString(), pn_notes->pattern.ToSexprString());
    }
  }
  auto rmw_pn = ParsePatternAndNotes(lifted_coalesce_notes.rpo_blocks[1].instructions[1]);
  ASSERT_TRUE(rmw_pn.ok());
  ASSERT_EQ(rmw_pn->pattern.op, RtlOp::kParallel);
  ASSERT_TRUE(rmw_pn->pattern.children[0].SetDest().IsPseudoReg());
  const int p_v1 = rmw_pn->pattern.children[0].SetDest().RegNo();
  EXPECT_EQ(lifted_coalesce_notes.sideband.reg_renumber.at(p_v1), 3);
  EXPECT_EQ(rmw_pn->pattern.children[0].SetSrc().children[0].RegNo(), p_v1);
  const RightInverseResult coal_notes_res =
      verifier_.VerifyAlterRegRightInverse(coalesce_with_notes);
  EXPECT_TRUE(coal_notes_res.matches) << coal_notes_res.diff_detail;
  const RightInverseResult coal_strip_res = verifier_.VerifyAlterRegRightInverse(coalesce_stripped);
  EXPECT_TRUE(coal_strip_res.matches) << coal_strip_res.diff_detail;

  // Non-vacuous live GCC `kBlockAlloc` + `kGlobalAlloc` verification (unwrapping
  // the synthetic `(clobber (reg:SI 1 at))` to `addsi3_internal` for `recog`).
  {
    RtlControlFlowGraph pre_lreg = lifted_coalesce_notes;
    pre_lreg.pass = RtlPassKind::kLreg;
    pre_lreg.sideband.reg_renumber.clear();
    pre_lreg.rpo_blocks[1].instructions[1] = "(set (reg:SI " + std::to_string(p_v1) +
                                             ") (plus:SI (reg:SI " + std::to_string(p_v1) +
                                             ") (reg:SI 4 a0))) (expr_list:REG_DEAD (reg:SI 4 a0) "
                                             "(nil))";
    SyncAllBlocks(&pre_lreg);
    const SubfunctionBoundarySnapshot bsnap = hooks_.ExecuteSubfunctionBoundary(
        SubfunctionId::kBlockAlloc, pre_lreg, {}, o2_prof.optimize_level, o2_prof.c_flags,
        o2_prof.gp_symbol_sizes);
    const SubfunctionBoundarySnapshot gsnap = hooks_.ExecuteSubfunctionBoundary(
        SubfunctionId::kGlobalAlloc, bsnap.post_state, {}, o2_prof.optimize_level, o2_prof.c_flags,
        o2_prof.gp_symbol_sizes);
    ASSERT_TRUE(gsnap.post_state.sideband.reg_renumber.contains(p_v1));
    EXPECT_EQ(gsnap.post_state.sideband.reg_renumber.at(p_v1), 3);
  }

  // Case B (must NOT coalesce): after the `PARALLEL` RMW on `$v0` in `B1` dies on a store, `B1`
  // defines a new `$v0` web that flows live into `B2`. Even when all `REG_DEAD` notes and
  // `basic_block_live_at_start` are stripped, `ReconstructRtlLiveness` detects `$v0` live-in at
  // `B2` and refuses to coalesce `p_w` into global `p_r`.
  RtlControlFlowGraph raw_split;
  raw_split.pass = RtlPassKind::kGreg;
  raw_split.rpo_blocks = {
      RtlBasicBlock{
          .id = 0,
          .instructions =
              {
                  "(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 3))) "
                  "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                  "(set (pc) (label_ref L0))",
              },
          .successors = {1},
          .has_trailing_barrier = true,
      },
      RtlBasicBlock{
          .id = 1,
          .instructions =
              {
                  "(parallel[ (set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 1))) "
                  "(clobber (reg:SI 1 at)) ] ) (expr_list:REG_UNUSED (reg:SI 1 at) (nil))",
                  "(set (mem:SI (reg:SI 5 a1)) (reg:SI 2 v0)) "
                  "(expr_list:REG_DEAD (reg:SI 5 a1) (expr_list:REG_DEAD (reg:SI 2 v0) (nil)))",
                  "(set (reg:SI 2 v0) (plus:SI (reg:SI 6 a2) (const_int 9))) "
                  "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))",
                  "(set (pc) (label_ref L1))",
              },
          .successors = {2},
          .has_label = true,
          .has_trailing_barrier = true,
      },
      RtlBasicBlock{
          .id = 2,
          .instructions =
              {
                  "(set (reg/i:SI 2 v0) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                  "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))",
              },
          .has_label = true,
      },
  };
  SyncAllBlocks(&raw_split);
  ctx_.MaterializeFromCfg(raw_split);
  RtlControlFlowGraph split_with_notes =
      ctx_.DematerializeToCfg(ctx_.GetInsns(), RtlPassKind::kGreg);
  split_with_notes.sideband.basic_block_live_at_start = {
      {0, {4, 5, 6}},
      {1, {2, 5, 6}},
      {2, {2}},
  };
  const RtlControlFlowGraph split_stripped = strip_notes_and_live_at_start(split_with_notes);

  const RtlControlFlowGraph lifted_split_notes = InvertAlterReg(split_with_notes, o2_prof, 72);
  const RtlControlFlowGraph lifted_split_stripped = InvertAlterReg(split_stripped, o2_prof, 72);
  EXPECT_EQ(lifted_split_notes.sideband.reg_renumber.size(), 3u);
  EXPECT_EQ(lifted_split_stripped.sideband.reg_renumber, lifted_split_notes.sideband.reg_renumber);
  ASSERT_EQ(lifted_split_stripped.rpo_blocks.size(), lifted_split_notes.rpo_blocks.size());
  for (size_t b = 0; b < lifted_split_notes.rpo_blocks.size(); ++b) {
    ASSERT_EQ(lifted_split_stripped.rpo_blocks[b].instructions.size(),
              lifted_split_notes.rpo_blocks[b].instructions.size());
    for (size_t i = 0; i < lifted_split_notes.rpo_blocks[b].instructions.size(); ++i) {
      auto pn_notes = ParsePatternAndNotes(lifted_split_notes.rpo_blocks[b].instructions[i]);
      auto pn_strip = ParsePatternAndNotes(lifted_split_stripped.rpo_blocks[b].instructions[i]);
      ASSERT_TRUE(pn_notes.ok() && pn_strip.ok());
      EXPECT_EQ(pn_strip->pattern.ToSexprString(), pn_notes->pattern.ToSexprString());
    }
  }
  const RightInverseResult split_notes_res = verifier_.VerifyAlterRegRightInverse(split_with_notes);
  EXPECT_TRUE(split_notes_res.matches) << split_notes_res.diff_detail;
  const RightInverseResult split_strip_res = verifier_.VerifyAlterRegRightInverse(split_stripped);
  EXPECT_TRUE(split_strip_res.matches) << split_strip_res.diff_detail;
}

TEST_F(
    InvertAlterRegTest,
    DemotesVictimWhenHigherPrioritySuggThiefStealsTargetAndDetectsCallCrossingSpillFalseCombine) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips1"}, {}};
  hooks_.ApplyCompilationProfile(o2_prof);
  regclass_init();

  // 1. `qty_sugg_compare` orders Loop 1 quantities strictly by suggestion count (`sugg_rank`)
  //    before `reg_n_refs`. Here `g_thief` (`$f4` = `36`, carrying `REG_EQUIV`) has 1 arithmetic
  //    suggestion (`$f2` = `34`, `sugg_rank = 68`), while overlapping `g_victim` (`$f2` = `34`) has
  //    2 arithmetic suggestions (`$f2` and busy `$f0` = `32`, `sugg_rank = 136`). `InvertAlterReg`
  //    must demote `g_victim` to `(reg:DF 34 $f2)` while keeping `g_thief` as a pseudo
  //    (`reg_renumber == 36`) with `REG_EQUIV` intact so `SubfunctionId::kBlockAlloc` reproduces
  //    `reg_renumber == 36`!
  RtlControlFlowGraph raw_thief_cfg;
  raw_thief_cfg.pass = RtlPassKind::kGreg;
  raw_thief_cfg.sideband.saved_gpr_regnos = {31};
  raw_thief_cfg.rpo_blocks.push_back(RtlBasicBlock{
      .id = 0,
      .instructions =
          {
              "(parallel[ (set (reg:DF 32 $f0) (call (mem:SI (symbol_ref:SI (\"pin_f0\"))) "
              "(const_int 0))) (clobber (reg:SI 31 ra)) ] )",
              "(set (reg:DF 34 $f2) (plus:DF (reg:DF 44 $f12) (reg:DF 32 $f0))) "
              "(expr_list:REG_DEAD (reg:DF 44 $f12) (nil))",
              "(set (reg:DF 36 $f4) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 16)))) "
              "(expr_list:REG_EQUIV (mem:DF (plus:SI (reg:SI 29 sp) (const_int 16))) (nil))",
              "(set (mem:DF (reg:SI 5 a1)) (reg:DF 36 $f4))",
              "(set (mem:DF (reg:SI 4 a0)) (reg:DF 34 $f2)) "
              "(expr_list:REG_DEAD (reg:DF 34 $f2) (nil))",
              "(set (reg:DF 34 $f2) (neg:DF (reg:DF 36 $f4))) "
              "(expr_list:REG_DEAD (reg:DF 36 $f4) (nil))",
              "(set (mem:SF (reg:SI 6 a2)) (reg:SF 34 $f2)) "
              "(expr_list:REG_DEAD (reg:SF 34 $f2) (nil))",
              "(set (reg/i:DF 32 $f0) (reg:DF 32 $f0)) "
              "(expr_list:REG_DEAD (reg:DF 32 $f0) (nil))",
              "(use (reg/i:DF 32 $f0))",
          },
  });
  SyncAllBlocks(&raw_thief_cfg);
  raw_thief_cfg.rpo_blocks[0].rtl_insns[0].has_explicit_call_fusage = true;
  ctx_.MaterializeFromCfg(raw_thief_cfg);
  RtlControlFlowGraph thief_cfg = ctx_.DematerializeToCfg(ctx_.GetInsns(), RtlPassKind::kGreg);
  thief_cfg.rpo_blocks[0].rtl_insns[0].has_explicit_call_fusage = true;

  const RtlControlFlowGraph lifted_thief = InvertAlterReg(thief_cfg, o2_prof, 72);
  bool found_thief_pseudo_36 = false;
  for (const auto& [pseudo, hr] : lifted_thief.sideband.reg_renumber) {
    if (hr == 36) {
      found_thief_pseudo_36 = true;
    }
  }
  EXPECT_TRUE(found_thief_pseudo_36) << lifted_thief.FormatSummary();
  EXPECT_NE(lifted_thief.rpo_blocks[0].instructions[2].find("REG_EQUIV"), std::string::npos)
      << lifted_thief.FormatSummary();
  EXPECT_NE(lifted_thief.rpo_blocks[0].instructions[1].find("(set (reg:DF 34 $f2)"),
            std::string::npos)
      << lifted_thief.FormatSummary();
  const RightInverseResult thief_res = verifier_.VerifyAlterRegRightInverse(thief_cfg);
  EXPECT_TRUE(thief_res.matches) << thief_res.diff_detail;

  RtlControlFlowGraph pre_block = lifted_thief;
  pre_block.pass = RtlPassKind::kLreg;
  pre_block.sideband.reg_renumber.clear();
  const SubfunctionBoundarySnapshot block_replay = hooks_.ExecuteSubfunctionBoundary(
      SubfunctionId::kBlockAlloc, pre_block, {}, o2_prof.optimize_level, o2_prof.c_flags, {});
  EXPECT_EQ(block_replay.post_state.sideband.reg_renumber, lifted_thief.sideband.reg_renumber)
      << lifted_thief.FormatSummary();

  // 2. `IsCallCrossingReloadSpillFalseCombine`: a value spilled to `$sp + 16` before a `CALL_INSN`
  //    and reloaded into `$2 v0` immediately before defining a local quantity in `$3 v1` (`$2`
  //    dying via `REG_DEAD`) would falsely combine in `local-alloc.c:combine_regs` once
  //    `InvertReload` unspills `$sp + 16` back to a call-crossing pseudo. Verify `InvertAlterReg`
  //    preserves the
  //    `$sp + 16` reload slot untouched at `-O2` and resolves the `$3 v1` def cleanly.
  RtlControlFlowGraph raw_spill_cfg;
  raw_spill_cfg.pass = RtlPassKind::kGreg;
  raw_spill_cfg.sideband.frame_size_bytes = 16;
  raw_spill_cfg.sideband.outgoing_args_size = 16;
  raw_spill_cfg.sideband.saved_gpr_regnos = {31};
  raw_spill_cfg.rpo_blocks.push_back(RtlBasicBlock{
      .id = 0,
      .instructions =
          {
              "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 4 a0)) "
              "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
              "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
              "(const_int 16))) (clobber (reg:SI 31 ra)) ] )",
              "(set (mem:SI (reg:SI 6 a2)) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
              "(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))",
              "(set (reg:SI 3 v1) (plus:SI (reg:SI 2 v0) (const_int 9))) "
              "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
              "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 3 v1) (reg:SI 7 a3))) "
              "(expr_list:REG_DEAD (reg:SI 3 v1) (expr_list:REG_DEAD (reg:SI 7 a3) (nil)))",
              "(use (reg/i:SI 2 v0))",
          },
  });
  SyncAllBlocks(&raw_spill_cfg);
  raw_spill_cfg.rpo_blocks[0].rtl_insns[1].has_explicit_call_fusage = true;

  const RtlControlFlowGraph lifted_spill = InvertAlterReg(raw_spill_cfg, o2_prof, 72);
  EXPECT_EQ(lifted_spill.sideband.frame_size_bytes, 16);
  EXPECT_TRUE(lifted_spill.sideband.reg_renumber.empty()) << lifted_spill.FormatSummary();
  const RightInverseResult spill_res = verifier_.VerifyAlterRegRightInverse(raw_spill_cfg);
  EXPECT_TRUE(spill_res.matches) << spill_res.diff_detail;
}

TEST_F(InvertAlterRegTest, OddFpRegsNotAllocatableUnderMfp32VsMfp64AndDyingLocalIntoSpillSlot) {
  // 1. `config/mips/mips.c:3448` (`HARD_REGNO_MODE_OK`): on `-mfp32`, odd FP
  //    registers (`$f1 = 33`, `$f3 = 35`, ...) are never valid for `SFmode`,
  //    so an `SFmode` local web allocated to `$f2 = 34` while `$f0 = 32` is
  //    busy must remain lifted as a pseudo (`reg_renumber == 34`) rather than
  //    being falsely demoted due to free odd `$f1`. Under `-mfp64`, odd `$f1`
  //    IS allocatable, so `$f2` requires local conflict resolution.
  RtlControlFlowGraph sf_cfg;
  sf_cfg.pass = RtlPassKind::kGreg;
  sf_cfg.rpo_blocks.push_back(RtlBasicBlock{
      .id = 0,
      .instructions =
          {
              "(set (reg:SF 32 $f0) (mem:SF (reg:SI 4 a0)))",
              "(set (reg:SF 34 $f2) (mem:SF (plus:SI (reg:SI 4 a0) (const_int 4)))) "
              "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
              "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 34 $f2))) "
              "(expr_list:REG_DEAD (reg:SF 32 $f0) (expr_list:REG_DEAD (reg:SF 34 $f2) (nil)))",
              "(use (reg/i:SF 32 $f0))",
          },
  });
  SyncAllBlocks(&sf_cfg);

  const CompilationProfile mfp32_prof{2, {"-O2", "-mips1", "-mfp32"}, {}};
  const RtlControlFlowGraph lifted_32 = InvertAlterReg(sf_cfg, mfp32_prof, 72);
  bool found_f2_pseudo_32 = false;
  for (const auto& [pseudo, hr] : lifted_32.sideband.reg_renumber) {
    if (hr == 34) {
      found_f2_pseudo_32 = true;
    }
  }
  EXPECT_TRUE(found_f2_pseudo_32) << "Expected $f2 SFmode web to stay lifted under -mfp32:\n"
                                  << lifted_32.FormatSummary();

  const CompilationProfile mfp64_prof{2, {"-O2", "-mips3", "-mfp64"}, {}};
  const RtlControlFlowGraph lifted_64 = InvertAlterReg(sf_cfg, mfp64_prof, 72);
  bool found_f2_pseudo_64 = false;
  for (const auto& [pseudo, hr] : lifted_64.sideband.reg_renumber) {
    if (hr == 34) {
      found_f2_pseudo_64 = true;
    }
  }
  EXPECT_FALSE(found_f2_pseudo_64) << "Expected $f2 SFmode web to resolve conflict with free $f1 "
                                      "under -mfp64:\n"
                                   << lifted_64.FormatSummary();

  // 2. `local-alloc.c:1722` (`combine_regs`): when local `$f2 = 34` dies into
  //    a computation stored immediately to a reload spill slot (`20($sp)`),
  //    `InvertReload` folds the spill into a spilled pseudo and `combine_regs`
  //    spills `$f2` during `block_alloc`, leaving `$f2` free for overlapping
  //    local `$f4 = 36`. `InvertAlterReg` must therefore resolve `$f4` when
  //    the spill slot is reloaded, while keeping `$f4` lifted when no spill
  //    slot exists.
  auto build_spill_overlap_cfg = [](bool with_spill_reload) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.saved_gpr_regnos = {31};
    std::vector<std::string> insns = {
        "(set (reg:SF 32 $f0) (mem:SF (reg:SI 4 a0)))",
        "(set (reg:SF 34 $f2) (mem:SF (plus:SI (reg:SI 4 a0) (const_int 4))))",
        "(set (reg:SF 36 $f4) (mem:SF (plus:SI (reg:SI 4 a0) (const_int 8)))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(set (reg:SF 34 $f2) (minus:SF (reg:SF 34 $f2) (reg:SF 32 $f0))) "
        "(expr_list:REG_DEAD (reg:SF 34 $f2) (nil))",
    };
    if (with_spill_reload) {
      insns.push_back(
          "(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SF 34 $f2)) "
          "(expr_list:REG_DEAD (reg:SF 34 $f2) (nil))");
    } else {
      insns.push_back(
          "(set (mem:SF (reg:SI 5 a1)) (reg:SF 34 $f2)) "
          "(expr_list:REG_DEAD (reg:SF 34 $f2) (nil))");
    }
    insns.push_back(
        "(set (reg:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 36 $f4))) "
        "(expr_list:REG_DEAD (reg:SF 32 $f0) (expr_list:REG_DEAD (reg:SF 36 $f4) "
        "(nil)))");
    if (with_spill_reload) {
      insns.push_back(
          "(parallel[ (set (reg:SF 32 $f0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
          "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
      insns.push_back("(set (reg:SF 38 $f6) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 20))))");
      insns.push_back(
          "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 38 $f6))) "
          "(expr_list:REG_DEAD (reg:SF 32 $f0) (expr_list:REG_DEAD (reg:SF 38 $f6) "
          "(nil)))");
    } else {
      insns.push_back(
          "(set (reg/i:SF 32 $f0) (reg:SF 32 $f0)) "
          "(expr_list:REG_DEAD (reg:SF 32 $f0) (nil))");
    }
    insns.push_back("(use (reg/i:SF 32 $f0))");
    cfg.rpo_blocks.push_back(RtlBasicBlock{.id = 0, .instructions = std::move(insns)});
    SyncAllBlocks(&cfg);
    if (with_spill_reload) {
      cfg.rpo_blocks[0].rtl_insns[6].has_explicit_call_fusage = true;
    }
    return cfg;
  };

  const RtlControlFlowGraph lifted_with_spill =
      InvertAlterReg(build_spill_overlap_cfg(/*with_spill_reload=*/true), mfp32_prof, 72);
  bool f4_lifted_with_spill = false;
  for (const auto& [pseudo, hr] : lifted_with_spill.sideband.reg_renumber) {
    if (hr == 36) {
      f4_lifted_with_spill = true;
    }
  }
  EXPECT_FALSE(f4_lifted_with_spill) << "Expected $f4 local to resolve conflict when overlapping "
                                        "$f2 dies into reload spill slot:\n"
                                     << lifted_with_spill.FormatSummary();

  const RtlControlFlowGraph lifted_no_spill =
      InvertAlterReg(build_spill_overlap_cfg(/*with_spill_reload=*/false), mfp32_prof, 72);
  bool f4_lifted_no_spill = false;
  for (const auto& [pseudo, hr] : lifted_no_spill.sideband.reg_renumber) {
    if (hr == 36) {
      f4_lifted_no_spill = true;
    }
  }
  EXPECT_TRUE(f4_lifted_no_spill)
      << "Expected $f4 local to stay lifted when overlapping $f2 is not spilled:\n"
      << lifted_no_spill.FormatSummary();
}

TEST_F(InvertAlterRegTest,
       LocalResolutionIgnoresReloadScratchesTiesModesAndAvoidsSelfDeadThiefDemotion) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips1", "-mfp32"}, {}};

  // 1. `toplev.c:3098-3142`, `local-alloc.c:1798, 1824`, `reload1.c:663`:
  //    A single-use GPR-to-FPR input reload scratch (`$f10 = 42` copying `a3`)
  //    is emitted by `reload()` after `local_alloc()` and must not inject a
  //    bogus `qty_phys_sugg` (`42`) into its consumer `$f4 = 36` during local
  //    resolution.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SF 32 $f0) (mem:SF (reg:SI 4 a0)))",
                "(set (reg:SF 34 $f2) (mem:SF (plus:SI (reg:SI 4 a0) (const_int 4))))",
                "(set (reg:SF 42 $f10) (reg:SF 7 a3)) (expr_list:REG_DEAD (reg:SF 7 a3) (nil))",
                "(set (reg:SF 36 $f4) (mult:SF (reg:SF 42 $f10) (reg:SF 34 $f2)))",
                "(set (mem:SF (reg:SI 4 a0)) (reg:SF 32 $f0)) "
                "(expr_list:REG_DEAD (reg:SF 32 $f0) (nil))",
                "(set (mem:SF (plus:SI (reg:SI 4 a0) (const_int 4))) (reg:SF 34 $f2)) "
                "(expr_list:REG_DEAD (reg:SF 34 $f2) (nil))",
                "(set (mem:SF (plus:SI (reg:SI 4 a0) (const_int 8))) (reg:SF 36 $f4)) "
                "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SF 36 $f4) (nil)))",
            },
    });
    SyncAllBlocks(&cfg);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    bool f4_lifted = false;
    bool f10_lifted = false;
    for (const auto& [pseudo, hr] : lifted.sideband.reg_renumber) {
      if (hr == 36) {
        f4_lifted = true;
      }
      if (hr == 42) {
        f10_lifted = true;
      }
    }
    EXPECT_TRUE(f4_lifted) << "Expected $f4 consumer of GPR->FPR reload scratch to stay lifted:\n"
                           << lifted.FormatSummary();
    EXPECT_FALSE(f10_lifted) << "Expected GPR->FPR reload scratch $f10 to be demoted:\n"
                             << lifted.FormatSummary();
  }

  // 2. `local-alloc.c:1750-1884` (`combine_regs`): a `QImode` local pseudo in
  //    `2 v0` dying via `(subreg:SI (reg:QI 2 v0) 0)` into chained `SImode`
  //    local pseudos in `2 v0` combines legally (`MODES_TIEABLE_P(QI, SI)` and
  //    `hd == hs == 2`) and must not be marked `false_pseudo_combine`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:QI 2 v0) (mem:QI (reg:SI 4 a0)))",
                "(set (reg:SI 2 v0) (and:SI (subreg:SI (reg:QI 2 v0) 0) (const_int 15))) "
                "(expr_list:REG_DEAD (reg:QI 2 v0) (nil))",
                "(set (reg:SI 2 v0) (ashift:SI (reg:SI 2 v0) (const_int 2))) "
                "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                "(set (mem:SI (reg:SI 4 a0)) (reg:SI 2 v0)) "
                "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 2 v0) (nil)))",
            },
    });
    SyncAllBlocks(&cfg);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    int v0_pseudos = 0;
    for (const auto& [pseudo, hr] : lifted.sideband.reg_renumber) {
      if (hr == 2) {
        ++v0_pseudos;
      }
    }
    EXPECT_EQ(v0_pseudos, 3)
        << "Expected QI->SI->SI tieable chain in v0 to stay fully lifted as 3 pseudos:\n"
        << lifted.FormatSummary();
    ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 4);
    EXPECT_EQ(lifted.rpo_blocks[0].instructions[1].find("2 v0"), std::string::npos)
        << lifted.FormatSummary();
    EXPECT_EQ(lifted.rpo_blocks[0].instructions[2].find("2 v0"), std::string::npos)
        << lifted.FormatSummary();
  }

  // 3. `flow.c:2507-2550` / `sched.c:2872` / `local-alloc.c:1633`: when
  //    `g_thief` (`3 v1`, `raw_sugg = {2 v0}`) steals `2 v0` from `g_victim`
  //    (`2 v0`, `raw_sugg = {7 a3, 2 v0}`), and demoting `g_victim` would create
  //    an illegal self-dead `REG_DEAD (reg:SI 2 v0)` on `(set (reg/i:SI 2 v0)
  //    ...)`, resolve `g_thief` (`3 v1`) instead so `g_victim` stays lifted.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 3 v1) (mem:SI (reg:SI 4 a0))) "
                "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                "(set (reg:SI 2 v0) (ashift:SI (reg:SI 7 a3) (const_int 3))) "
                "(expr_list:REG_DEAD (reg:SI 7 a3) (nil))",
                "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 3 v1) (reg:SI 2 v0))) "
                "(expr_list:REG_DEAD (reg:SI 3 v1) (expr_list:REG_DEAD (reg:SI 2 v0) (nil)))",
                "(use (reg/i:SI 2 v0))",
            },
    });
    SyncAllBlocks(&cfg);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    bool v0_lifted = false;
    bool v1_lifted = false;
    for (const auto& [pseudo, hr] : lifted.sideband.reg_renumber) {
      if (hr == 2) {
        v0_lifted = true;
      }
      if (hr == 3) {
        v1_lifted = true;
      }
    }
    EXPECT_TRUE(v0_lifted)
        << "Expected victim v0 to stay lifted to avoid self-dead REG_DEAD on reg/i v0:\n"
        << lifted.FormatSummary();
    EXPECT_FALSE(v1_lifted) << "Expected thief v1 to be demoted instead of victim v0:\n"
                            << lifted.FormatSummary();
    ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 4);
    EXPECT_EQ(lifted.rpo_blocks[0].instructions[2].find("REG_DEAD (reg:SI 2 v0)"),
              std::string::npos)
        << "Unexpected self-dead REG_DEAD (reg:SI 2 v0) on exit insn:\n"
        << lifted.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest, Case3QtySuggCompareLiteralIndexBugResolvesMiddleGroup) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-Wa,-g"}, {}};
  hooks_.ApplyCompilationProfile(o2_prof);

  // Positive case (`local-alloc.c:1442-1454` `case 3:` literal `qty_sugg_compare(0, 1)`
  // double-swap bug): 3 overlapping local webs:
  //   - g0 (`hr = 3 v1`, 2 refs): reads dying `$2 v0` -> `raw_sugg = {2 v0}`
  //   - g1 (`hr = 6 a2`, 2 refs): no dying hard-reg read -> `raw_sugg = {}`
  //   - g2 (`hr = 2 v0`, 3 refs): copies to `(reg/i:SI 2 v0)` -> `raw_copy_sugg = {2 v0}`
  // Because `next_qty == 3`, GCC 2.7.2 swaps `[0,1,2] -> [1,0,2] -> [0,1,2]`, so
  // `g0` runs before `g2` and steals `2 v0`. Demoting `g1` (`hr = 6 a2`) drops
  // `next_qty` to 2 (`case 2:`), so `g2` (3 refs) runs first and gets `2 v0`,
  // while `g0` runs second and gets `3 v1`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
                "(const_int 0))) (clobber (reg:SI 31 ra)) ] )",
                "(set (reg:SI 3 v1) (plus:SI (reg:SI 2 v0) (const_int 1))) "
                "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                "(set (reg:SI 6 a2) (mem:SI (reg:SI 16 s0)))",
                "(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 16 s0) (const_int 4))))",
                "(set (mem:SI (plus:SI (reg:SI 16 s0) (const_int 8))) (reg:SI 2 v0))",
                "(set (mem:SI (plus:SI (reg:SI 16 s0) (const_int 12))) (reg:SI 3 v1)) "
                "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
                "(set (mem:SI (plus:SI (reg:SI 16 s0) (const_int 16))) (reg:SI 6 a2)) "
                "(expr_list:REG_DEAD (reg:SI 16 s0) (expr_list:REG_DEAD (reg:SI 6 a2) (nil)))",
                "(set (reg/i:SI 2 v0) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                "(use (reg/i:SI 2 v0))",
            },
    });
    SyncAllBlocks(&cfg);
    cfg.rpo_blocks[0].rtl_insns[0].has_explicit_call_fusage = true;
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    bool v0_lifted = false;
    bool v1_lifted = false;
    bool a2_lifted = false;
    for (const auto& [pseudo, hr] : lifted.sideband.reg_renumber) {
      if (hr == 2) v0_lifted = true;
      if (hr == 3) v1_lifted = true;
      if (hr == 6) a2_lifted = true;
    }
    EXPECT_TRUE(v0_lifted) << lifted.FormatSummary();
    EXPECT_TRUE(v1_lifted) << lifted.FormatSummary();
    EXPECT_FALSE(a2_lifted)
        << "Expected middle unsuggested group g1 (6 a2) to be demoted under case 3 bug:\n"
        << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Negative contrast: when `g0` (`hr = 5 a1`) carries a raw suggestion `{5 a1}`
  // that does NOT overlap `g2.target_hr` (`2 v0`), all 3 local webs stay lifted
  // as pseudos and pass `VerifyAlterRegRightInverse`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 5 a1) (plus:SI (reg:SI 5 a1) (const_int 1))) "
                "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
                "(set (reg:SI 3 v1) (mem:SI (reg:SI 4 a0)))",
                "(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 4))))",
                "(set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 8))) (reg:SI 2 v0))",
                "(set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 12))) (reg:SI 5 a1)) "
                "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
                "(set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 16))) (reg:SI 3 v1)) "
                "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 3 v1) (nil)))",
                "(set (reg/i:SI 2 v0) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                "(use (reg/i:SI 2 v0))",
            },
    });
    SyncAllBlocks(&cfg);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    bool v0_lifted = false;
    bool v1_lifted = false;
    bool a1_lifted = false;
    for (const auto& [pseudo, hr] : lifted.sideband.reg_renumber) {
      if (hr == 2) v0_lifted = true;
      if (hr == 3) v1_lifted = true;
      if (hr == 5) a1_lifted = true;
    }
    EXPECT_TRUE(v0_lifted) << lifted.FormatSummary();
    EXPECT_TRUE(v1_lifted) << lifted.FormatSummary();
    EXPECT_TRUE(a1_lifted) << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST_F(InvertAlterRegTest, LocalResolutionDemotesNonEquivNonParallelQuantityMember) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000"}, {}};
  hooks_.ApplyCompilationProfile(o2_prof);

  // (a) Single-block local quantity `{p72, p73}` targeting `$3` while `$2` is
  //     free, where `p73` carries `REG_EQUIV (mem ...)` (`local-alloc.c:990-991,
  //     1020`). `SelectLocalResolutionDemoteMember` demotes plain non-`REG_EQUIV`
  //     producer `p72` to hard `$3`, which in turn gives `p73` a dying `$3`
  //     source (`just_try_suggested`) so the `REG_EQUIV` tail stays lifted as a
  //     pseudo (`reg_renumber -> 3`).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 3 v1) (plus:SI (reg:SI 4 a0) (const_int 7)))",
                "(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (const_int 1))) "
                "(expr_list:REG_DEAD (reg:SI 3 v1) "
                "(expr_list:REG_EQUIV (mem:SI (reg:SI 4 a0)) (nil)))",
                "(set (mem:SI (reg:SI 4 a0)) (reg:SI 3 v1)) "
                "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 3 v1) (nil)))",
                "(set (reg/i:SI 2 v0) (const_int 0))",
                "(use (reg/i:SI 2 v0))",
            },
    });
    SyncAllBlocks(&cfg);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    EXPECT_NE(lifted.rpo_blocks[0].instructions[0].find("(set (reg:SI 3 v1)"), std::string::npos)
        << lifted.FormatSummary();
    EXPECT_EQ(lifted.rpo_blocks[0].instructions[1].find("(set (reg:SI 3 v1)"), std::string::npos)
        << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // (b) Contrast: when the producer (`$4`) is a multi-clobber `PARALLEL`
  //     (`mulsi3_r4000`) combined into a quantity with conflicting `REG_EQUIV`
  //     tail (`$5`), demoting the `PARALLEL` would reverse `REG_UNUSED` scratch
  //     order under `flow.c:mark_set_1`, so it stays lifted as a pseudo while
  //     the tail (`$5`) is demoted instead!
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(parallel[ (set (reg:SI 4 a0) (mult:SI (reg:SI 4 a0) (reg:SI 6 a2))) "
                "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) "
                "(clobber (reg:SI 66 accum)) ] ) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                "(set (reg:SI 5 a1) (plus:SI (reg:SI 4 a0) (const_int 1))) "
                "(expr_list:REG_DEAD (reg:SI 4 a0) "
                "(expr_list:REG_EQUIV (mem:SI (reg:SI 7 a3)) (nil)))",
                "(set (mem:SI (reg:SI 7 a3)) (reg:SI 5 a1)) "
                "(expr_list:REG_DEAD (reg:SI 7 a3) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
                "(set (reg/i:SI 2 v0) (reg:SI 6 a2)) (expr_list:REG_DEAD (reg:SI 6 a2) (nil))",
                "(use (reg/i:SI 2 v0))",
            },
    });
    SyncAllBlocks(&cfg);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    EXPECT_EQ(lifted.rpo_blocks[0].instructions[0].find("(set (reg:SI 4 a0)"), std::string::npos)
        << lifted.FormatSummary();
    EXPECT_NE(lifted.rpo_blocks[0].instructions[1].find("(set (reg:SI 5 a1)"), std::string::npos)
        << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST_F(InvertAlterRegTest, LocalResolutionAvoidsDemotingMemberCreatingSelfSetRegDead) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000"}, {}};
  hooks_.ApplyCompilationProfile(o2_prof);

  // Positive: single-block local quantity `{p72, p73}` targeting `$3` (`v1`)
  // while `$2` (`v0`) is free, where `p73` dies on `(set (reg/i:SI 3 v1) ...)`
  // setting hard `$3` (`flow.c:2506-2515`, `sched.c:2872-2906`).
  // `WouldDemoteCreateSelfSetRegDead` rejects demoting `p73` so
  // `SelectLocalResolutionDemoteMember` demotes `p72` (`insn[0]`) instead,
  // keeping `p73` lifted and avoiding a self-setting `REG_DEAD (reg:SI 3 v1)`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 3 v1) (plus:SI (reg:SI 4 a0) (const_int 7))) "
                "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                "(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (const_int 1))) "
                "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
                "(set (reg/i:SI 3 v1) (mem:SI (reg:SI 3 v1))) "
                "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
                "(use (reg/i:SI 3 v1))",
            },
    });
    SyncAllBlocks(&cfg);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 4u);
    EXPECT_NE(lifted.rpo_blocks[0].instructions[0].find("(set (reg:SI 3 v1)"), std::string::npos)
        << lifted.FormatSummary();
    EXPECT_EQ(lifted.rpo_blocks[0].instructions[1].find("(set (reg:SI 3 v1)"), std::string::npos)
        << lifted.FormatSummary();
    EXPECT_EQ(lifted.rpo_blocks[0].instructions[2].find("REG_DEAD (reg:SI 3 v1)"),
              std::string::npos)
        << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Negative contrast: when `insn[2]` sets disjoint hard register `(reg/i:SI 2 v0)`,
  // demoting `p73` does NOT create a self-setting `REG_DEAD`, so
  // `SelectLocalResolutionDemoteMember` demotes the tail `p73` (`insn[1]`) while
  // keeping `p72` (`insn[0]`) lifted as a pseudo.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 3 v1) (plus:SI (reg:SI 4 a0) (const_int 7))) "
                "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                "(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (const_int 1))) "
                "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
                "(set (reg/i:SI 2 v0) (mem:SI (reg:SI 3 v1))) "
                "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
                "(use (reg/i:SI 2 v0))",
            },
    });
    SyncAllBlocks(&cfg);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 4u);
    EXPECT_EQ(lifted.rpo_blocks[0].instructions[0].find("(set (reg:SI 3 v1)"), std::string::npos)
        << lifted.FormatSummary();
    EXPECT_NE(lifted.rpo_blocks[0].instructions[1].find("(set (reg:SI 3 v1)"), std::string::npos)
        << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST_F(InvertAlterRegTest,
       LocalResolutionPreservesEarlyclobberFoldTargetAndDemotesLowerOrderBlocker) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000"}, {}};
  hooks_.ApplyCompilationProfile(o2_prof);

  // Positive (`reload1.c:5641`, `mips.md:3722-3896`, `flow.c:2505-2520`,
  // `local-alloc.c:1512, 1598`): when a short `$a0` (`4`) local web is defined
  // by an `"=&d"` earlyclobber output reload `(set (reg:DI 4 a0) (reg:DI 10 t2))`
  // whose preceding `ashift:DI` `PARALLEL` carries `REG_DEAD (reg:DI 4 a0)`,
  // `WouldEarlyclobberFoldCreateSelfSetRegDead` forbids demoting `$a0` and
  // `TryDemoteOverlappingLowerOrderBlocker` pins the overlapping longer `$v0`
  // (`2`) blocker (`insn[0]`) instead so `local_alloc` still assigns `$a0`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(parallel[ (set (reg:DI 2 v0) (ashift:DI (reg:DI 4 a0) (const_int 37))) "
                "(clobber (reg:SI 7 a3)) ] ) (expr_list:REG_UNUSED (reg:SI 7 a3) (nil))",
                "(parallel[ (set (reg:DI 8 t0) (ashift:DI (reg:DI 4 a0) (const_int 5))) "
                "(clobber (reg:SI 9 t1)) ] ) (expr_list:REG_UNUSED (reg:SI 9 t1) (nil))",
                "(set (reg:SI 6 a2) (and:SI (reg:SI 6 a2) (const_int 63)))",
                "(parallel[ (set (reg:DI 10 t2) (ashift:DI (reg:DI 4 a0) (reg:SI 6 a2))) "
                "(clobber (reg:SI 7 a3)) ] ) (expr_list:REG_DEAD (reg:DI 4 a0) "
                "(expr_list:REG_DEAD (reg:SI 6 a2) (expr_list:REG_UNUSED (reg:SI 7 a3) (nil))))",
                "(set (reg:DI 4 a0) (reg:DI 10 t2))",
                "(set (reg:DI 2 v0) (xor:DI (reg:DI 2 v0) (reg:DI 8 t0))) "
                "(expr_list:REG_DEAD (reg:DI 2 v0) (expr_list:REG_DEAD (reg:DI 8 t0) (nil)))",
                "(parallel[ (set (reg/i:DI 2 v0) (plus:DI (reg:DI 2 v0) (reg:DI 4 a0))) "
                "(clobber (reg:SI 6 a2)) ] ) (expr_list:REG_DEAD (reg:DI 2 v0) "
                "(expr_list:REG_DEAD (reg:DI 4 a0) (expr_list:REG_UNUSED (reg:SI 6 a2) (nil))))",
                "(use (reg/i:DI 2 v0))",
            },
    });
    SyncAllBlocks(&cfg);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 8u);
    EXPECT_NE(lifted.rpo_blocks[0].instructions[0].find("(set (reg:DI 2 v0)"), std::string::npos)
        << lifted.FormatSummary();
    EXPECT_EQ(lifted.rpo_blocks[0].instructions[4].find("(set (reg:DI 4 a0)"), std::string::npos)
        << lifted.FormatSummary();
    EXPECT_EQ(lifted.rpo_blocks[0].instructions[5].find("(set (reg:DI 2 v0)"), std::string::npos)
        << lifted.FormatSummary();
    bool has_lifted_a0 = false;
    for (const auto& [p, hr] : lifted.sideband.reg_renumber) {
      if (p >= 72 && hr == 4) {
        has_lifted_a0 = true;
      }
    }
    EXPECT_TRUE(has_lifted_a0) << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Negative contrast: when the short `$a0` web is defined by a plain op whose
  // dying input is a disjoint register (`$s0`), demoting `$a0` creates no
  // self-setting `REG_DEAD`, so `$a0` is demoted directly and `$v0` (`insn[0]`)
  // remains lifted as a pseudo.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(parallel[ (set (reg:DI 2 v0) (ashift:DI (reg:DI 4 a0) (const_int 37))) "
                "(clobber (reg:SI 7 a3)) ] ) (expr_list:REG_UNUSED (reg:SI 7 a3) (nil))",
                "(parallel[ (set (reg:DI 8 t0) (ashift:DI (reg:DI 4 a0) (const_int 5))) "
                "(clobber (reg:SI 9 t1)) ] ) (expr_list:REG_DEAD (reg:DI 4 a0) "
                "(expr_list:REG_UNUSED (reg:SI 9 t1) (nil)))",
                "(set (reg:DI 4 a0) (xor:DI (reg:DI 16 s0) (reg:DI 8 t0))) "
                "(expr_list:REG_DEAD (reg:DI 16 s0) (nil))",
                "(set (reg:DI 2 v0) (xor:DI (reg:DI 2 v0) (reg:DI 8 t0))) "
                "(expr_list:REG_DEAD (reg:DI 2 v0) (expr_list:REG_DEAD (reg:DI 8 t0) (nil)))",
                "(parallel[ (set (reg/i:DI 2 v0) (plus:DI (reg:DI 2 v0) (reg:DI 4 a0))) "
                "(clobber (reg:SI 6 a2)) ] ) (expr_list:REG_DEAD (reg:DI 2 v0) "
                "(expr_list:REG_DEAD (reg:DI 4 a0) (expr_list:REG_UNUSED (reg:SI 6 a2) (nil))))",
                "(use (reg/i:DI 2 v0))",
            },
    });
    SyncAllBlocks(&cfg);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 6u);
    EXPECT_EQ(lifted.rpo_blocks[0].instructions[0].find("(set (reg:DI 2 v0)"), std::string::npos)
        << lifted.FormatSummary();
    EXPECT_NE(lifted.rpo_blocks[0].instructions[2].find("(set (reg:DI 4 a0)"), std::string::npos)
        << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST_F(InvertAlterRegTest, LocalResolutionNoConflictLibcallAndDownstreamSuggGuard) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000"}, {}};
  hooks_.ApplyCompilationProfile(o2_prof);

  // 1. Positive (`local-alloc.c:1317-1352, 2282-2315` `no_conflict_p` +
  //    `combine_regs`): a `REG_LIBCALL` `(clobber (reg:DI 4 a0))` paired with
  //    `REG_NO_CONFLICT` subword writes and a closing `REG_RETVAL` +
  //    `REG_EQUAL (sign_extend:DI (reg:SI 4 a0))` unions the `SI` input pseudo
  //    and `DI` output pseudo into one `LocalQtyGroup` so both stay lifted onto
  //    hard reg `4 a0` without false conflict demotion.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 4 a0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                "(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1)))",
                "(clobber (reg:DI 4 a0)) (insn_list:REG_LIBCALL (nil))",
                "(set (subreg:SI (reg:DI 4 a0) 1) (reg:SI 4 a0)) "
                "(expr_list:REG_NO_CONFLICT (reg:SI 4 a0) (nil))",
                "(set (subreg:SI (reg:DI 4 a0) 0) (ashiftrt:SI (reg:SI 4 a0) (const_int 31))) "
                "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_NO_CONFLICT (reg:SI 4 a0) "
                "(nil)))",
                "(set (reg:DI 4 a0) (reg:DI 4 a0)) "
                "(insn_list:REG_RETVAL "
                "(expr_list:REG_EQUAL (sign_extend:DI (reg:SI 4 a0)) (nil)))",
                "(set (mem:DI (reg:SI 6 a2)) (reg:DI 4 a0)) "
                "(expr_list:REG_DEAD (reg:SI 6 a2) (expr_list:REG_DEAD (reg:DI 4 a0) (nil)))",
                "(set (reg/i:SI 2 v0) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                "(use (reg/i:SI 2 v0))",
            },
    });
    SyncAllBlocks(&cfg);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    int a0_pseudos = 0;
    for (const auto& [p, hr] : lifted.sideband.reg_renumber) {
      if (p >= 72 && hr == 4) {
        ++a0_pseudos;
      }
    }
    EXPECT_GE(a0_pseudos, 2) << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // 2. Positive (`local-alloc.c:1798, 1855`, `flow.c:2505-2520`): when a
  //    `false_pseudo_combine(src_p, cand_p)` target (`2 v0`) cannot be demoted
  //    due to Case-2 self-setting `REG_DEAD` on `(set (reg/i:SI 2 v0) ...)`,
  //    `TryDemoteFalseCombineSourceOrLowerOrderBlocker` breaks the tie by
  //    demoting the dying source `src_p` (`6 a2`) instead, keeping `cand_p`
  //    (`2 v0`) lifted without emitting self-setting `REG_DEAD (reg:SI 2 v0)`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 6 a2) (mem:SI (reg:SI 4 a0)))",
                "(set (reg:SI 2 v0) (plus:SI (reg:SI 6 a2) (const_int 1))) "
                "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))",
                "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 4 a0))) "
                "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))",
                "(use (reg/i:SI 2 v0))",
            },
    });
    SyncAllBlocks(&cfg);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 4u);
    EXPECT_NE(lifted.rpo_blocks[0].instructions[0].find("(set (reg:SI 6 a2)"), std::string::npos)
        << lifted.FormatSummary();
    EXPECT_EQ(lifted.rpo_blocks[0].instructions[2].find("REG_DEAD (reg:SI 2 v0)"),
              std::string::npos)
        << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // 3. Positive (`local-alloc.c:1266-1300` `poisons_downstream_sugg_member`):
  //    when upstream `p_up` (`$v1`) dies at downstream `p_dn`'s def (`$v1`)
  //    which also carries a conflicting dying hard reg (`4 a0`), demoting `p_up`
  //    first would poison `p_dn` with a Case-1 `(REG_DEAD 3 v1)` while leaving
  //    `p_dn`'s `4 a0` suggestion intact. Selecting `p_dn` (`insn[1]`) instead
  //    keeps `p_up` (`insn[0]`) lifted and passes `VerifyAlterRegRightInverse`
  //    (contrast with `LocalResolutionAvoidsDemotingMemberCreatingSelfSetRegDead`
  //    above where no conflicting hard `REG_DEAD` is present on `insn[1]`).
  {
    const CompilationProfile o1_prof{1, {"-O1", "-mips2", "-mcpu=r4000"}, {}};
    hooks_.ApplyCompilationProfile(o1_prof);
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 3 v1) (ashift:SI (reg:SI 4 a0) (const_int 1)))",
                "(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (reg:SI 4 a0))) "
                "(expr_list:REG_DEAD (reg:SI 3 v1) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))",
                "(set (reg/i:SI 3 v1) (mem:SI (reg:SI 3 v1))) "
                "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
                "(use (reg/i:SI 3 v1))",
            },
    });
    SyncAllBlocks(&cfg);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o1_prof, 72);
    ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 4u);
    EXPECT_EQ(lifted.rpo_blocks[0].instructions[0].find("(set (reg:SI 3 v1)"), std::string::npos)
        << lifted.FormatSummary();
    EXPECT_NE(lifted.rpo_blocks[0].instructions[1].find("(set (reg:SI 3 v1)"), std::string::npos)
        << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST_F(InvertAlterRegTest, LocalResolutionPreservesLiveTicksIntoCrossBlockSpillSlot) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000"}, {}};
  hooks_.ApplyCompilationProfile(o2_prof);

  // 1. Positive (`local-alloc.c:470-478, 1773-1774`): local pseudo `p` in `$2 v0`
  //    dies into `dst` (`$7 a3`) which is stored to a cross-block spill slot
  //    `24($sp)` (`reg_qty[sreg] == -1`), so `combine_regs` returns `0` and `p`
  //    continues to occupy `$2 v0` in `regs_live_at`. Overlapping local pseudo
  //    `q` in `$3 v1` therefore sees `$2 v0` occupied and stays lifted (`reg_renumber == 3`).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 32;
    cfg.rpo_blocks = {
        RtlBasicBlock{
            .id = 0,
            .instructions =
                {
                    "(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1)))",
                    "(set (reg:SI 3 v1) (plus:SI (reg:SI 5 a1) (const_int 2)))",
                    "(set (reg:SI 7 a3) (plus:SI (reg:SI 2 v0) (const_int 3))) "
                    "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                    "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 7 a3)) "
                    "(expr_list:REG_DEAD (reg:SI 7 a3) (nil))",
                    "(set (mem:SI (reg:SI 6 a2)) (reg:SI 3 v1)) "
                    "(expr_list:REG_DEAD (reg:SI 3 v1) (expr_list:REG_DEAD (reg:SI 6 a2) (nil)))",
                    "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
                    "(label_ref L0) (pc))) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                },
            .successors = {2, 1},
        },
        RtlBasicBlock{
            .id = 1,
            .instructions =
                {
                    "(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))",
                    "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 5 a1))) "
                    "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
                    "(use (reg/i:SI 2 v0))",
                    "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                },
        },
        RtlBasicBlock{
            .id = 2,
            .instructions =
                {
                    "(set (reg/i:SI 2 v0) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
                    "(use (reg/i:SI 2 v0))",
                    "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                },
            .has_label = true,
        },
    };
    SyncAllBlocks(&cfg);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 6u);
    EXPECT_EQ(lifted.rpo_blocks[0].instructions[1].find("(set (reg:SI 3 v1)"), std::string::npos)
        << "Overlapping local in $v1 should stay lifted when $v0 dies into cross-block spill:\n"
        << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // 2. Negative contrast (`local-alloc.c:470-478, 1773-1774`): when `24($sp)` is
  //    strictly single-block local with `reg_n_deaths == 1` (`reg_qty[sreg] == -2`),
  //    `combine_regs` combines `p` (`$2 v0`) into the spilled local quantity so
  //    `$2 v0` is free in `regs_live_at`, forcing `q` (`$3 v1`) to be demoted so
  //    `find_free_reg` will not reassign `q` to `$2 v0`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 32;
    cfg.rpo_blocks = {
        RtlBasicBlock{
            .id = 0,
            .instructions =
                {
                    "(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1))) "
                    "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                    "(set (reg:SI 3 v1) (plus:SI (reg:SI 5 a1) (const_int 2)))",
                    "(set (reg:SI 7 a3) (plus:SI (reg:SI 2 v0) (const_int 3))) "
                    "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                    "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 7 a3)) "
                    "(expr_list:REG_DEAD (reg:SI 7 a3) (nil))",
                    "(set (mem:SI (reg:SI 6 a2)) (reg:SI 3 v1)) "
                    "(expr_list:REG_DEAD (reg:SI 3 v1) (expr_list:REG_DEAD (reg:SI 6 a2) (nil)))",
                    "(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))",
                    "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 5 a1))) "
                    "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
                    "(use (reg/i:SI 2 v0))",
                },
        },
    };
    SyncAllBlocks(&cfg);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 8u);
    EXPECT_NE(lifted.rpo_blocks[0].instructions[1].find("(set (reg:SI 3 v1)"), std::string::npos)
        << "Overlapping local in $v1 should be demoted when $v0 combines into local spill:\n"
        << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST_F(InvertAlterRegTest, DemotesInheritedMultiUseFprOutputReloadScratchToHardReg) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000"}, {}};
  hooks_.ApplyCompilationProfile(o2_prof);

  // Order the two independent `mem/u` loads (`$f4` before `$f2`) so that the
  // remaining 3-quantity block (`q0=$f4`, `q1=$f2`, `q2=$f0`) is satisfiable
  // under GCC 2.7.2's `local-alloc.c:1489-1505` `case 3:` literal `(0, 1)`
  // comparator (`pri(q0) < pri(q1) < pri(q2)` -> `[2, 1, 0]`).
  auto build_cfg = [&](bool reader_has_dead_note, bool use_arg_gpr_copy) {
    RtlControlFlowGraph raw;
    raw.pass = RtlPassKind::kGreg;
    const std::string reader_insn =
        reader_has_dead_note ? "(set (reg:SF 34 $f2) (plus:SF (reg:SF 34 $f2) (reg:SF 32 $f0))) "
                               "(expr_list:REG_DEAD (reg:SF 32 $f0) (nil))"
                             : "(set (reg:SF 34 $f2) (plus:SF (reg:SF 34 $f2) (reg:SF 32 $f0)))";
    std::vector<std::string> insns = {
        "(set (reg:SF 36 $f4) (mem/u:SF (plus:SI (reg:SI 4 a0) (const_int 4)))) "
        "(expr_list:REG_EQUIV (mem/u:SF (plus:SI (reg:SI 4 a0) (const_int 4))) (nil))",
        "(set (reg:SF 34 $f2) (mem/u:SF (reg:SI 4 a0))) "
        "(expr_list:REG_EQUIV (mem/u:SF (reg:SI 4 a0)) (nil))",
        "(set (reg:SF 32 $f0) (mem/u:SF (plus:SI (reg:SI 4 a0) (const_int 8)))) "
        "(expr_list:REG_EQUIV (mem/u:SF (plus:SI (reg:SI 4 a0) (const_int 8))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil)))",
        "(set (reg:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 36 $f4))) "
        "(expr_list:REG_DEAD (reg:SF 32 $f0) (expr_list:REG_DEAD (reg:SF 36 $f4) (nil)))",
        use_arg_gpr_copy ? "(set (reg:SF 5 a1) (reg:SF 32 $f0))"
                         : "(set (reg:SF 16 s0) (reg:SF 32 $f0))",
        reader_insn,
        use_arg_gpr_copy
            ? "(set (mem:SF (reg:SI 6 a2)) (reg:SF 34 $f2)) "
              "(expr_list:REG_DEAD (reg:SF 34 $f2) (expr_list:REG_DEAD (reg:SI 6 a2) (nil)))"
            : "(set (mem:SF (reg:SI 5 a1)) (reg:SF 34 $f2)) "
              "(expr_list:REG_DEAD (reg:SF 34 $f2) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
        "(parallel[ (set (reg:SF 32 $f0) (call (mem:SI (symbol_ref:SI (\"SinkF\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )",
        use_arg_gpr_copy ? "(set (reg:SF 40 $f8) (reg:SF 32 $f0))"
                         : "(set (reg:SF 40 $f8) (reg:SF 16 s0))",
        use_arg_gpr_copy
            ? "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 40 $f8))) "
              "(expr_list:REG_DEAD (reg:SF 32 $f0) (expr_list:REG_DEAD (reg:SF 40 $f8) (nil)))"
            : "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 40 $f8))) "
              "(expr_list:REG_DEAD (reg:SF 32 $f0) (expr_list:REG_DEAD (reg:SF 16 s0) (nil)))",
        "(use (reg/i:SF 32 $f0))",
    };
    raw.rpo_blocks.push_back(RtlBasicBlock{.id = 0, .instructions = std::move(insns)});
    SyncAllBlocks(&raw);
    regclass_init();
    ctx_.MaterializeFromCfg(raw);
    return ctx_.DematerializeToCfg(ctx_.GetInsns(), RtlPassKind::kGreg);
  };

  // Positive (`reload1.c:5186-5249, 5641`): `$f0` produced by `add.s` and used
  // by note-free `mfc1 s0,$f0` plus inherited FP reader `add.s $f2,$f2,$f0`
  // must be demoted back to hard reg `32 $f0` so `InvertReload` can fold it.
  {
    const RtlControlFlowGraph cfg =
        build_cfg(/*reader_has_dead_note=*/false, /*use_arg_gpr_copy=*/false);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 11u);
    EXPECT_NE(lifted.rpo_blocks[0].instructions[3].find("(set (reg:SF 32 $f0)"), std::string::npos)
        << lifted.FormatSummary();
    EXPECT_NE(lifted.rpo_blocks[0].instructions[4].find("(reg:SF 32 $f0))"), std::string::npos)
        << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Negative 1: when the downstream FP reader carries `(REG_DEAD (reg:SF 32 $f0))`,
  // `$f0` is a normal allocated pseudo rather than a note-free output-reload
  // scratch and stays lifted as a pseudo verified by live GCC `kBlockAlloc`.
  {
    const RtlControlFlowGraph cfg =
        build_cfg(/*reader_has_dead_note=*/true, /*use_arg_gpr_copy=*/false);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 11u);
    EXPECT_EQ(lifted.rpo_blocks[0].instructions[3].find("(set (reg:SF 32 $f0)"), std::string::npos)
        << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;

    RtlControlFlowGraph pre_block = lifted;
    pre_block.sideband.reg_renumber.clear();
    const SubfunctionBoundarySnapshot block_snap = hooks_.ExecuteSubfunctionBoundary(
        SubfunctionId::kBlockAlloc, pre_block, {}, o2_prof.optimize_level, o2_prof.c_flags,
        o2_prof.gp_symbol_sizes);
    EXPECT_EQ(block_snap.post_state.sideband.reg_renumber, lifted.sideband.reg_renumber)
        << lifted.FormatSummary();
  }

  // Negative 2 (`cse.c:481-486`): when the cross-bank move targets an outgoing
  // call-arg hard register `$a1` (`5`) alongside a pure FP reader, `$f0` is a
  // multi-use `FP_REGS` pseudo copied to `$a1` and must stay lifted as a pseudo.
  {
    const RtlControlFlowGraph cfg =
        build_cfg(/*reader_has_dead_note=*/false, /*use_arg_gpr_copy=*/true);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 11u);
    EXPECT_EQ(lifted.rpo_blocks[0].instructions[3].find("(set (reg:SF 32 $f0)"), std::string::npos)
        << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST_F(InvertAlterRegTest, LocalResolutionSkipsUnallocatableCallCrossingGprFalseCombine) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000"}, {}};
  hooks_.ApplyCompilationProfile(o2_prof);

  auto build_cfg = [](bool occupy_all_callee_saved_gprs) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    std::vector<std::string> insns = {
        "(set (reg:SI 17 s1) (mem/u:SI (reg:SI 4 a0)))",
        "(set (reg:SI 18 s2) (mem/u:SI (plus:SI (reg:SI 4 a0) (const_int 4))))",
        "(set (reg:SI 19 s3) (mem/u:SI (plus:SI (reg:SI 4 a0) (const_int 8))))",
        "(set (reg:SI 20 s4) (mem/u:SI (plus:SI (reg:SI 4 a0) (const_int 12))))",
        "(set (reg:SI 21 s5) (mem/u:SI (plus:SI (reg:SI 4 a0) (const_int 16))))",
        "(set (reg:SI 22 s6) (mem/u:SI (plus:SI (reg:SI 4 a0) (const_int 20))))",
    };
    if (occupy_all_callee_saved_gprs) {
      insns.push_back("(set (reg:SI 23 s7) (mem/u:SI (plus:SI (reg:SI 4 a0) (const_int 24))))");
    }
    insns.push_back(
        "(set (reg:SI 3 v1) (mem/u:SI (plus:SI (reg:SI 4 a0) (const_int 28)))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    insns.push_back(
        "(set (reg:SI 16 s0) (plus:SI (reg:SI 3 v1) (const_int 5))) "
        "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
    insns.push_back(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Helper\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    insns.push_back(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 16 s0))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 16 s0) (nil)))");
    insns.push_back(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 17 s1))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 17 s1) (nil)))");
    insns.push_back(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 18 s2))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 18 s2) (nil)))");
    insns.push_back(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 19 s3))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 19 s3) (nil)))");
    insns.push_back(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 20 s4))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 20 s4) (nil)))");
    insns.push_back(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 21 s5))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 21 s5) (nil)))");
    if (occupy_all_callee_saved_gprs) {
      insns.push_back(
          "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 22 s6))) "
          "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 22 s6) (nil)))");
      insns.push_back(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 23 s7))) "
          "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 23 s7) (nil)))");
    } else {
      insns.push_back(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 22 s6))) "
          "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 22 s6) (nil)))");
    }
    insns.push_back("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks.push_back(RtlBasicBlock{.id = 0, .instructions = std::move(insns)});
    SyncAllBlocks(&cfg);
    const size_t call_idx = occupy_all_callee_saved_gprs ? 9 : 8;
    cfg.rpo_blocks[0].rtl_insns[call_idx].has_explicit_call_fusage = true;
    return cfg;
  };

  // Positive (`local-alloc.c:1525-1538, 1855-1870, 2106, 2121, 2205-2216`):
  // when all 8 callee-saved GPRs `$16..$23` are occupied over `[birth(ps),
  // death(pd)]` and `n_refs <= 4 * calls_crossed`, `local-alloc` leaves the
  // combined qty `{ps ($3 v1), pd ($16 s0)}` unallocated (`-1`) so `global-alloc`
  // allocates them separately; `pd` (`$16 s0`) stays lifted as a pseudo.
  {
    const RtlControlFlowGraph cfg = build_cfg(/*occupy_all_callee_saved_gprs=*/true);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    EXPECT_EQ(lifted.rpo_blocks[0].instructions[8].find("(set (reg:SI 16 s0)"), std::string::npos)
        << "Expected call-crossing $s0 to stay lifted when all $s0..$s7 are occupied:\n"
        << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Negative contrast: when `$23 s7` is free over `[birth(ps), death(pd)]`,
  // `local-alloc` would allocate the combined qty `{ps, pd}` to one callee-saved
  // hard reg (`hs == hd`), so `false_pseudo_combine` must break the combine
  // (`pd` demoted to hard `$16 s0` or `ps` demoted to hard `$3 v1`) and pass
  // `VerifyAlterRegRightInverse`.
  {
    const RtlControlFlowGraph cfg = build_cfg(/*occupy_all_callee_saved_gprs=*/false);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    const bool s0_demoted =
        lifted.rpo_blocks[0].instructions[7].find("(set (reg:SI 16 s0)") != std::string::npos;
    const bool v1_demoted =
        lifted.rpo_blocks[0].instructions[6].find("(set (reg:SI 3 v1)") != std::string::npos;
    EXPECT_TRUE(s0_demoted || v1_demoted)
        << "Expected false_pseudo_combine to demote $s0 or $v1 when $s7 is free:\n"
        << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST_F(InvertAlterRegTest, LocalResolutionLeftToRightSpillCombineAndLowerOrderDeferral) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000"}, {}};
  hooks_.ApplyCompilationProfile(o2_prof);

  // 1. `local-alloc.c:1241-1300` (`block_alloc` -> `combine_regs` left-to-right
  //    first-`win` `break`): when two dying same-bank local pseudos (`$a0` and
  //    `$v0`) feed a single-block spilled local `(set (reg:SI 7 a3) (plus:SI
  //    op1 op2))`, ONLY the leftmost dying operand (`op1`) combines into the
  //    spilled dest. When `$a0` (`4`, blocked below by `$v0`/`$v1`) is `op1`
  //    (positive), `$v0` remains uncombined and keeps occupying `$2 v0` in
  //    `regs_live_at`, so overlapping `$3 v1` stays lifted. Swapping to
  //    `(plus:SI $v0 $a0)` (negative) combines `$v0` into the spilled local and
  //    frees `$2 v0`, forcing `$3 v1` to be demoted.
  auto make_spill_combine_cfg = [](bool v0_is_second_operand) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 32;
    const std::string add_insn =
        v0_is_second_operand
            ? "(set (reg:SI 7 a3) (plus:SI (reg:SI 4 a0) (reg:SI 2 v0))) "
              "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 2 v0) (nil)))"
            : "(set (reg:SI 7 a3) (plus:SI (reg:SI 2 v0) (reg:SI 4 a0))) "
              "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))";
    cfg.rpo_blocks = {
        RtlBasicBlock{
            .id = 0,
            .instructions =
                {
                    "(set (reg:SI 2 v0) (mem/u:SI (reg:SI 16 s0)))",
                    "(set (reg:SI 3 v1) (mem/u:SI (plus:SI (reg:SI 16 s0) (const_int 4))))",
                    "(set (reg:SI 4 a0) (mem/u:SI (plus:SI (reg:SI 16 s0) (const_int 8))))",
                    add_insn,
                    "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 7 a3)) "
                    "(expr_list:REG_DEAD (reg:SI 7 a3) (nil))",
                    "(set (mem:SI (reg:SI 17 s1)) (reg:SI 3 v1)) "
                    "(expr_list:REG_DEAD (reg:SI 3 v1) (expr_list:REG_DEAD (reg:SI 17 s1) (nil)))",
                    "(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))",
                    "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 16 s0))) "
                    "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 16 s0) (nil)))",
                    "(use (reg/i:SI 2 v0))",
                },
        },
    };
    SyncAllBlocks(&cfg);
    return cfg;
  };
  {
    const RtlControlFlowGraph cfg = make_spill_combine_cfg(/*v0_is_second_operand=*/true);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 9u);
    EXPECT_EQ(lifted.rpo_blocks[0].instructions[1].find("(set (reg:SI 3 v1)"), std::string::npos)
        << "Expected $v1 to stay lifted when $a0 wins combine_regs ahead of $v0:\n"
        << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
  {
    const RtlControlFlowGraph cfg = make_spill_combine_cfg(/*v0_is_second_operand=*/false);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 9u);
    EXPECT_NE(lifted.rpo_blocks[0].instructions[1].find("(set (reg:SI 3 v1)"), std::string::npos)
        << "Expected $v1 to be demoted when $v0 wins combine_regs into local spill:\n"
        << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // 2. `local-alloc.c:2158-2181` (`HasOverlappingLowerOrderPendingResolution`)
  //    + `flow.c:2506-2515` (`CleanInvalidOrDuplicateRegDeadNotesOnInsn`):
  //    `$v1` (`3`, live `[0, 2]`) has `$v0` free over `[0, 2]` so it needs
  //    resolution; overlapping `$a0` (`4`, live `[1, 4]`) sees `$v0` occupied
  //    from `2..4` and only sees `$v1` (`3 < 4`) free until `$v1` resolves.
  //    Deferring `$a0` lets `$v1` resolve first so `$a0` stays lifted as a pseudo
  //    without spurious double-demotion.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 3 v1) (mem/u:SI (reg:SI 5 a1)))",
                "(set (reg:SI 4 a0) (mem/u:SI (plus:SI (reg:SI 5 a1) (const_int 4)))) "
                "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
                "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 3 v1) (const_int 9))) "
                "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
                "(set (mem:SI (reg:SI 6 a2)) (reg/i:SI 2 v0)) "
                "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))",
                "(set (reg/i:SI 2 v0) (plus:SI (reg/i:SI 2 v0) (reg:SI 4 a0))) "
                "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                "(use (reg/i:SI 2 v0))",
            },
    });
    SyncAllBlocks(&cfg);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 6u);
    EXPECT_NE(lifted.rpo_blocks[0].instructions[0].find("(set (reg:SI 3 v1)"), std::string::npos)
        << lifted.FormatSummary();
    EXPECT_EQ(lifted.rpo_blocks[0].instructions[1].find("(set (reg:SI 4 a0)"), std::string::npos)
        << "Expected higher-order $a0 to be deferred and stay lifted once $v1 resolves:\n"
        << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // 3. `reload1.c:2309-2400` (`PseudoTouchesReloadSpillSlot`): in a block that
  //    also holds a reload spill slot `24($sp)`, a non-spill local in `$v1` (`3`)
  //    whose lower-order reg `$v0` (`2`) is free over its own short span coalesces
  //    with an earlier disjoint non-spill `$v1` pseudo (staying lifted as a pseudo)
  //    instead of demoting to hard `$v1`; contrastingly, when the second `$v1`
  //    loads directly from the reload spill slot `24($sp)`, it is NOT coalesced
  //    into the earlier non-spill `$v1` pseudo.
  auto make_spill_coalesce_cfg = [](bool second_v1_loads_spill_slot) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 32;
    const std::string second_v1_def =
        second_v1_loads_spill_slot
            ? "(set (reg:SI 3 v1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))"
            : "(set (reg:SI 3 v1) (mem/u:SI (plus:SI (reg:SI 2 v0) (const_int 4)))) "
              "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))";
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 2 v0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                "(set (reg:SI 3 v1) (mem/u:SI (reg:SI 2 v0)))",
                "(set (mem:SI (reg:SI 16 s0)) (reg:SI 3 v1)) (expr_list:REG_DEAD (reg:SI 3 v1) "
                "(nil))",
                "(set (reg:SI 5 a1) (plus:SI (reg:SI 16 s0) (const_int 1)))",
                "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 5 a1)) "
                "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
                second_v1_def,
                "(set (mem:SI (plus:SI (reg:SI 16 s0) (const_int 4))) (reg:SI 3 v1)) "
                "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
                second_v1_loads_spill_slot
                    ? "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 7)))"
                    : "(set (reg/i:SI 2 v0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))",
                "(use (reg/i:SI 2 v0))",
            },
    });
    SyncAllBlocks(&cfg);
    return cfg;
  };
  {
    const RtlControlFlowGraph cfg = make_spill_coalesce_cfg(/*second_v1_loads_spill_slot=*/false);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 9u);
    auto p1 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[1]);
    auto p5 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[5]);
    ASSERT_TRUE(p1.ok() && p5.ok());
    ASSERT_TRUE(p1->pattern.IsSet() && p5->pattern.IsSet());
    EXPECT_TRUE(p1->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
    EXPECT_TRUE(p5->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
    EXPECT_EQ(p1->pattern.SetDest().RegNo(), p5->pattern.SetDest().RegNo())
        << "Expected second non-spill $v1 local to coalesce with first $v1:\n"
        << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
  {
    const RtlControlFlowGraph cfg = make_spill_coalesce_cfg(/*second_v1_loads_spill_slot=*/true);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 9u);
    auto p1 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[1]);
    auto p5 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[5]);
    ASSERT_TRUE(p1.ok() && p5.ok());
    ASSERT_TRUE(p1->pattern.IsSet() && p5->pattern.IsSet());
    EXPECT_NE(p1->pattern.SetDest().RegNo(), p5->pattern.SetDest().RegNo())
        << "Expected spill-slot load $v1 NOT to coalesce into earlier non-spill $v1:\n"
        << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST_F(InvertAlterRegTest, CrossClassReloadInheritedFprWebAndUnallocatableFpGprCombine) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000"}, {}};
  hooks_.ApplyCompilationProfile(o2_prof);

  // 1. `local-alloc.c:700-839, 1004-1007` (`optimize_reg_copy_1`) +
  //    `reload1.c:5186-5257` (`choose_reload_regs` reload inheritance):
  //    When `(set (reg:SF 16 s0) (reg:SF 32 $f0)) (REG_DEAD $f0)` is followed
  //    by an FPR-only consumer reading `$f0` with `$s0` and `$f0` unmodified in
  //    between (positive), `HasLaterCrossClassReloadInheritedFprRead` suppresses
  //    killing `$f0`'s web at the copy so both uses share the same pseudo.
  //    When `$s0` is modified before the later `$f0` read (negative), the
  //    `REG_DEAD $f0` kill IS honored.
  auto make_cross_class_inherit_cfg = [](bool clobber_s0_between) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    RtlBasicBlock b0{
        .id = 0,
        .instructions =
            {
                "(set (reg:SF 32 $f0) (plus:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))",
            },
        .successors = {1},
    };
    std::vector<std::string> b1_insns = {
        "(set (reg:SF 16 s0) (reg:SF 32 $f0)) (expr_list:REG_DEAD (reg:SF 32 $f0) (nil))",
    };
    if (clobber_s0_between) {
      b1_insns.push_back("(set (reg:SF 16 s0) (reg:SF 46 $f14))");
    }
    b1_insns.push_back(
        "(set (reg:SF 34 $f2) (plus:SF (reg:SF 32 $f0) (reg:SF 44 $f12))) "
        "(expr_list:REG_DEAD (reg:SF 44 $f12) (nil))");
    b1_insns.push_back(
        "(set (mem:SF (reg:SI 5 a1)) (reg:SF 34 $f2)) "
        "(expr_list:REG_DEAD (reg:SF 34 $f2) (nil))");
    const size_t call_idx = b1_insns.size();
    b1_insns.push_back("(call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 16))");
    b1_insns.push_back(
        "(set (mem:SF (plus:SI (reg:SI 5 a1) (const_int 4))) (reg:SF 16 s0)) "
        "(expr_list:REG_DEAD (reg:SF 16 s0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))");
    b1_insns.push_back(
        "(set (reg/i:SF 32 $f0) (reg:SF 46 $f14)) "
        "(expr_list:REG_DEAD (reg:SF 46 $f14) (nil))");
    b1_insns.push_back("(use (reg/i:SF 32 $f0))");
    RtlBasicBlock b1{.id = 1, .instructions = std::move(b1_insns), .has_label = true};
    cfg.rpo_blocks.push_back(std::move(b0));
    cfg.rpo_blocks.push_back(std::move(b1));
    SyncAllBlocks(&cfg);
    cfg.rpo_blocks[1].rtl_insns[call_idx].has_explicit_call_fusage = true;
    return cfg;
  };
  {
    const RtlControlFlowGraph cfg = make_cross_class_inherit_cfg(/*clobber_s0_between=*/false);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    ASSERT_EQ(lifted.rpo_blocks.size(), 2u);
    auto p0 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[0]);
    auto p1 = ParsePatternAndNotes(lifted.rpo_blocks[1].instructions[0]);
    auto p2 = ParsePatternAndNotes(lifted.rpo_blocks[1].instructions[1]);
    ASSERT_TRUE(p0.ok() && p1.ok() && p2.ok());
    const int def_pseudo = p0->pattern.SetDest().RegNo();
    EXPECT_GE(def_pseudo, 72) << lifted.FormatSummary();
    EXPECT_EQ(p1->pattern.SetSrc().RegNo(), def_pseudo) << lifted.FormatSummary();
    EXPECT_EQ(p2->pattern.SetSrc().children[0].RegNo(), def_pseudo)
        << "Expected reload-inherited FPR read to share the same pseudo web as $f0:\n"
        << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
  {
    const RtlControlFlowGraph cfg = make_cross_class_inherit_cfg(/*clobber_s0_between=*/true);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    ASSERT_EQ(lifted.rpo_blocks.size(), 2u);
    auto p0 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[0]);
    auto p3 = ParsePatternAndNotes(lifted.rpo_blocks[1].instructions[2]);
    ASSERT_TRUE(p0.ok() && p3.ok());
    // With `$s0` clobbered in between, `REG_DEAD $f0` killed the web at insn 0,
    // so insn 2's `$f0` read is NOT unified into block 0's pseudo.
    EXPECT_NE(p3->pattern.SetSrc().children[0].RegNo(), p0->pattern.SetDest().RegNo())
        << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // 2. `local-alloc.c:1525-1538, 1855-1870, 2106, 2121, 2205-2216` + `regs.h:165`:
  //    When a call-crossing `SF` pseudo in `$fp` (`30`) dies in the birth of a
  //    non-call-crossing `SF` pseudo in call-used `$f4` (`36`) while all
  //    callee-saved FPRs (`$f20..$f30`) AND all callee-saved GPRs (`$s0..$s7`)
  //    are live across the span and `combined_refs <= 4 * total_calls` (positive),
  //    `IsUnallocatableCallCrossingFpGprCombine` prevents combining `$fp` and
  //    `$f4` into one unallocatable local qty. When a callee-saved FPR (`$f20`)
  //    is free across the span (negative), the guard returns false.
  auto make_fp_gpr_combine_cfg = [](bool occupy_all_callee_saved) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    std::vector<std::string> insns;
    // Define `$fp` (`30`, SF) and all callee-saved GPRs (`$s0..$s7`, 16..23) +
    // callee-saved FPRs (`$f20..$f30`, 52..62 even), optionally omitting `$f20`.
    insns.push_back("(set (reg:SF 30 $fp) (mem/u:SF (reg:SI 4 a0)))");
    for (int s = 16; s <= 23; ++s) {
      insns.push_back("(set (reg:SI " + std::to_string(s) + " s" + std::to_string(s - 16) +
                      ") (mem/u:SI (plus:SI (reg:SI 4 a0) (const_int " +
                      std::to_string((s - 15) * 4) + "))))");
    }
    const int first_cs_fp = occupy_all_callee_saved ? 52 : 54;
    for (int f = first_cs_fp; f <= 62; f += 2) {
      insns.push_back("(set (reg:SF " + std::to_string(f) + " $f" + std::to_string(f - 32) +
                      ") (mem/u:SF (plus:SI (reg:SI 4 a0) (const_int " +
                      std::to_string((f - 32) * 4) + "))))");
    }
    // Call crossed by `$fp` (`30`) and all live callee-saved regs.
    const size_t call_idx = insns.size();
    insns.push_back("(call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 16))");
    // `$fp` (`30`) dies in the birth of non-call-crossing `$f4` (`36`, call-used).
    // Keep `$f0`/`$f2` busy across `[birth($f4), death($f4)]` so `$f4` stays lifted.
    insns.push_back("(set (reg:SF 32 $f0) (mem/u:SF (reg:SI 16 s0)))");
    insns.push_back("(set (reg:SF 34 $f2) (mem/u:SF (reg:SI 17 s1)))");
    insns.push_back(
        "(set (reg:SF 36 $f4) (plus:SF (reg:SF 30 $fp) (reg:SF 32 $f0))) "
        "(expr_list:REG_DEAD (reg:SF 30 $fp) (nil))");
    // Use all callee-saved GPRs, callee-saved FPRs, `$f0`, `$f2`, and `$f4`.
    insns.push_back(
        "(set (reg:SF 36 $f4) (plus:SF (reg:SF 36 $f4) (reg:SF 34 $f2))) "
        "(expr_list:REG_DEAD (reg:SF 34 $f2) (nil))");
    for (int f = first_cs_fp; f <= 62; f += 2) {
      insns.push_back("(set (reg:SF 36 $f4) (plus:SF (reg:SF 36 $f4) (reg:SF " + std::to_string(f) +
                      " $f" + std::to_string(f - 32) + "))) (expr_list:REG_DEAD (reg:SF " +
                      std::to_string(f) + " $f" + std::to_string(f - 32) + ") (nil))");
    }
    for (int s = 16; s <= 23; ++s) {
      insns.push_back("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int " +
                      std::to_string((s - 16) * 4) + "))) (reg:SI " + std::to_string(s) + " s" +
                      std::to_string(s - 16) + ")) (expr_list:REG_DEAD (reg:SI " +
                      std::to_string(s) + " s" + std::to_string(s - 16) + ") (nil))");
    }
    insns.push_back(
        "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 36 $f4))) "
        "(expr_list:REG_DEAD (reg:SF 36 $f4) (nil))");
    insns.push_back("(use (reg/i:SF 32 $f0))");
    RtlBasicBlock blk{.id = 0, .instructions = std::move(insns)};
    cfg.rpo_blocks.push_back(std::move(blk));
    SyncAllBlocks(&cfg);
    cfg.rpo_blocks[0].rtl_insns[call_idx].has_explicit_call_fusage = true;
    return cfg;
  };
  {
    const RtlControlFlowGraph cfg = make_fp_gpr_combine_cfg(/*occupy_all_callee_saved=*/true);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    // Find the `$fp` birth and the `$f4` birth (right after `call`, `$f0`, `$f2`).
    auto p_fp = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[0]);
    ASSERT_TRUE(p_fp.ok());
    const int fp_reg = p_fp->pattern.SetDest().RegNo();
    size_t f4_birth_idx = 0;
    for (size_t idx = 0; idx < lifted.rpo_blocks[0].instructions.size(); ++idx) {
      if (lifted.rpo_blocks[0].instructions[idx].find("(plus:SF ") != std::string::npos) {
        f4_birth_idx = idx;
        break;
      }
    }
    ASSERT_GT(f4_birth_idx, 0u);
    auto p_f4 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[f4_birth_idx]);
    ASSERT_TRUE(p_f4.ok());
    EXPECT_NE(p_f4->pattern.SetDest().RegNo(), fp_reg)
        << "Expected call-crossing $fp NOT to combine with non-call-crossing $f4 when all "
           "callee-saved FPRs/GPRs are occupied:\n"
        << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
  {
    const RtlControlFlowGraph cfg = make_fp_gpr_combine_cfg(/*occupy_all_callee_saved=*/false);
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST_F(InvertAlterRegTest, ResolveDeathlessLocalPseudosEnforcesLocalAllocBirthDeathInvariant) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000"}, {}};
  hooks_.ApplyCompilationProfile(o2_prof);

  // Positive 1: multi-SET `PARALLEL` (`udivmod`) reading `$2` and writing `$2`
  // with no `REG_DEAD $2` coalesces the two webs into one valid local pseudo
  // whose death note is on the final consumer.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0))) "
                "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                "(parallel[ (set (reg:SI 1 at) (udiv:SI (reg:SI 5 a1) (reg:SI 2 v0))) "
                "(set (reg:SI 2 v0) (umod:SI (reg:SI 5 a1) (reg:SI 2 v0))) "
                "(clobber (reg:SI 65 lo)) (clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] ) "
                "(expr_list:REG_DEAD (reg:SI 5 a1) (expr_list:REG_UNUSED (reg:SI 1 at) "
                "(expr_list:REG_UNUSED (reg:SI 66 accum) (expr_list:REG_UNUSED (reg:SI 64 hi) "
                "(expr_list:REG_UNUSED (reg:SI 65 lo) (nil))))))",
                "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 1))) "
                "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                "(use (reg/i:SI 2 v0))",
            },
    });
    SyncAllBlocks(&cfg);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 4u);
    // Coalesced into a single pseudo (reg:SI 72) with REG_DEAD on insn 2.
    EXPECT_NE(lifted.rpo_blocks[0].instructions[0].find("(set (reg:SI 72)"), std::string::npos)
        << lifted.FormatSummary();
    EXPECT_NE(lifted.rpo_blocks[0].instructions[1].find("(set (reg:SI 72) (umod:SI"),
              std::string::npos)
        << lifted.FormatSummary();
    EXPECT_NE(lifted.rpo_blocks[0].instructions[2].find("REG_DEAD (reg:SI 72)"), std::string::npos)
        << lifted.FormatSummary();
  }

  // Positive 2 vs Negative: single-block `$2` read by `(set (reg/i:SI 2 v0) ...)`
  // without `REG_DEAD $2` must be demoted back to hard reg `$2` so `block_alloc`
  // never aborts at `local-alloc.c:2093`; when `REG_DEAD $2` IS present, `$2`
  // remains lifted as a valid single-block pseudo.
  auto build_ret_cfg = [](bool has_dead_v0) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    const std::string ret_notes =
        has_dead_v0 ? "(expr_list:REG_DEAD (reg:SI 8 t0) (expr_list:REG_DEAD (reg:SI 2 v0) (nil)))"
                    : "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))";
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1))) "
                "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                "(set (reg:SI 2 v0) (plus:SI (reg:SI 5 a1) (const_int 2))) "
                "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
                "(set (reg/i:SI 2 v0) (xor:SI (reg:SI 8 t0) (reg:SI 2 v0))) " + ret_notes,
                "(use (reg/i:SI 2 v0))",
            },
    });
    SyncAllBlocks(&cfg);
    return cfg;
  };
  {
    const RtlControlFlowGraph lifted_demoted =
        InvertAlterReg(build_ret_cfg(/*has_dead_v0=*/false), o2_prof, 72);
    ASSERT_EQ(lifted_demoted.rpo_blocks[0].instructions.size(), 4u);
    EXPECT_NE(lifted_demoted.rpo_blocks[0].instructions[1].find("(set (reg:SI 2 v0)"),
              std::string::npos)
        << lifted_demoted.FormatSummary();
  }
  {
    const RtlControlFlowGraph lifted_kept =
        InvertAlterReg(build_ret_cfg(/*has_dead_v0=*/true), o2_prof, 72);
    ASSERT_EQ(lifted_kept.rpo_blocks[0].instructions.size(), 4u);
    EXPECT_EQ(lifted_kept.rpo_blocks[0].instructions[1].find("(set (reg:SI 2 v0)"),
              std::string::npos)
        << lifted_kept.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest, PrecomputePairedLibcallScopesPreservesCalleeSavedClobberAcrossCall) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000"}, {}};

  auto build_cfg = [](int target_reg, const char* reg_name) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    const std::string reg_str = "(reg:DI " + std::to_string(target_reg) + " " + reg_name + ")";
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(clobber " + reg_str + ")",
                "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"prep_fn\"))) "
                "(const_int 16))) (clobber (reg:SI 31 ra)) ] )",
                "(set (reg:SI 4 a0) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                "(parallel[ (set (reg:DI 2 v0) (call (mem:SI (symbol_ref:SI (\"__divdi3\"))) "
                "(const_int 16))) (clobber (reg:SI 31 ra)) ] )",
                "(set " + reg_str +
                    " (reg:DI 2 v0)) (expr_list:REG_DEAD (reg:DI 2 v0) "
                    "(expr_list:REG_RETVAL (const_int 0) (nil)))",
                "(set (reg/i:DI 2 v0) " + reg_str + ") (expr_list:REG_DEAD " + reg_str + " (nil))",
                "(use (reg/i:DI 2 v0))",
            },
    });
    SyncAllBlocks(&cfg);
    return cfg;
  };

  // Positive (`optabs.c:2485-2525` + `sched1` hoisting across an unrelated
  // call): a callee-saved `(clobber (reg:DI 16 s0))` survives across the
  // intervening `CALL_INSN`, so `PrecomputePairedLibcallScopes` pairs it with
  // the post-call `REG_RETVAL` into the SAME lifted pseudo (`reg:DI 72`).
  {
    const RtlControlFlowGraph lifted = InvertAlterReg(build_cfg(16, "s0"), o2_prof, 72);
    ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 7u);
    EXPECT_EQ(lifted.rpo_blocks[0].instructions[0], "(clobber (reg:DI 72))")
        << lifted.FormatSummary();
    EXPECT_NE(lifted.rpo_blocks[0].instructions[4].find("(set (reg:DI 72) (reg:DI 2 v0))"),
              std::string::npos)
        << lifted.FormatSummary();
  }

  // Negative: a call-clobbered `(clobber (reg:DI 8 t0))` cannot survive an
  // intervening `CALL_INSN`, so it is flushed at the call and does NOT pair
  // with the post-call `REG_RETVAL` (`instructions[0]` stays hard `8 t0`).
  {
    const RtlControlFlowGraph lifted = InvertAlterReg(build_cfg(8, "t0"), o2_prof, 72);
    ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 7u);
    EXPECT_EQ(lifted.rpo_blocks[0].instructions[0], "(clobber (reg:DI 8 t0))")
        << lifted.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest, PreservesDuplicateHardRegDeadNotesAndGuardsLiveThroughGlobalCoalesce) {
  const CompilationProfile o1_prof{1, {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"}, {}};

  // 1. Positive (`reload1.c:2309-2326` + `jump.c:452-459`): `InvertAlterReg`
  //    preserves duplicate hard-register `REG_DEAD` notes (e.g. compensation
  //    notes from `.11.jump2`) through scratch demotion so `alter_reg`
  //    right-inverse holds exactly.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 32;
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))",
                "(set (reg:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 6 a2))) "
                "(expr_list:REG_DEAD (reg:SI 6 a2) (expr_list:REG_DEAD (reg:SI 8 t0) "
                "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))))",
                "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 4 a0))) "
                "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                "(use (reg/i:SI 2 v0))",
            },
    });
    SyncAllBlocks(&cfg);
    hooks_.ApplyCompilationProfile(o1_prof);
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // 2. Positive + Negative (`local-alloc.c:472` + `global.c:1060-1210`):
  //    in `b > 0`, when a live-through multi-block global pseudo holds a higher
  //    `REG_ALLOC_ORDER` slot (`$6 a2`) than two disjoint local pseudos in `$3 v1`
  //    (where `$2 v0` is live across the first `$v1` local so it stays lifted),
  //    coalescing those locals would promote them from `local_alloc` to
  //    `global_alloc` and expose `$3 v1` to the live-through global; therefore
  //    the second `$3 v1` local is demoted instead of coalesced. Conversely,
  //    when no higher-order live-through global exists (only `$2 v0`),
  //    coalescing is safe.
  auto make_two_block_cfg = [](bool include_higher_order_live_through_global) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 32;
    std::vector<std::string> b0_insns;
    if (include_higher_order_live_through_global) {
      b0_insns.push_back("(set (reg:SI 6 a2) (plus:SI (reg:SI 5 a1) (const_int 5)))");
    } else {
      b0_insns.push_back("(set (reg:SI 7 a3) (plus:SI (reg:SI 5 a1) (const_int 5)))");
    }
    b0_insns.push_back(
        "(set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) (label_ref L1) (pc)))");
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions = std::move(b0_insns),
        .successors = {1},
    });
    std::vector<std::string> b1_insns = {
        "(set (reg:SI 2 v0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(set (reg:SI 3 v1) (mem/u:SI (reg:SI 2 v0)))",
        "(set (mem:SI (reg:SI 5 a1)) (reg:SI 3 v1)) (expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
        "(set (reg:SI 3 v1) (mem/u:SI (plus:SI (reg:SI 2 v0) (const_int 4)))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
        "(set (mem:SI (plus:SI (reg:SI 5 a1) (const_int 4))) (reg:SI 3 v1)) "
        "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
    };
    if (include_higher_order_live_through_global) {
      b1_insns.push_back(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 6 a2) (reg:SI 5 a1))) "
          "(expr_list:REG_DEAD (reg:SI 6 a2) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))");
    } else {
      b1_insns.push_back(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 5 a1) (const_int 1))) "
          "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    }
    b1_insns.push_back("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 1,
        .instructions = std::move(b1_insns),
        .has_label = true,
    });
    SyncAllBlocks(&cfg);
    return cfg;
  };

  {
    const RtlControlFlowGraph lifted = InvertAlterReg(
        make_two_block_cfg(/*include_higher_order_live_through_global=*/true), o1_prof, 72);
    auto p1 = ParsePatternAndNotes(lifted.rpo_blocks[1].instructions[1]);
    auto p3 = ParsePatternAndNotes(lifted.rpo_blocks[1].instructions[3]);
    ASSERT_TRUE(p1.ok() && p3.ok());
    EXPECT_TRUE(p1->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
    EXPECT_FALSE(p3->pattern.SetDest().IsPseudoReg())
        << "Expected higher-order live-through global ($a2) to prevent coalescing $v1 locals:\n"
        << lifted.FormatSummary();
  }
  {
    const RtlControlFlowGraph lifted = InvertAlterReg(
        make_two_block_cfg(/*include_higher_order_live_through_global=*/false), o1_prof, 72);
    auto p1 = ParsePatternAndNotes(lifted.rpo_blocks[1].instructions[1]);
    auto p3 = ParsePatternAndNotes(lifted.rpo_blocks[1].instructions[3]);
    ASSERT_TRUE(p1.ok() && p3.ok());
    EXPECT_TRUE(p1->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
    EXPECT_TRUE(p3->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
    EXPECT_EQ(p1->pattern.SetDest().RegNo(), p3->pattern.SetDest().RegNo())
        << "Expected absence of higher-order live-through global to allow coalescing $v1 locals:\n"
        << lifted.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest, CoalescesDisjointMultiBlockFprPseudosAndPromotesO0DiMdMemStore) {
  // 1. Disjoint multi-block same-reg `FP_REGS` (`32..63`, step 2) coalescing:
  //    web A in `$f2` (`34`, B0 -> B1) overlaps `$f0` (`32`), while disjoint
  //    web B in `$f2` (`34`, B1 -> B3 / B2 -> B3) has `$f0` free. Coalescing
  //    A and B into one pseudo carries A's conflict with `$f0` onto B so
  //    live GCC `global_alloc` keeps `$f2` instead of assigning `$f0`
  //    (positive); conversely, when B is operand 0 of `(set $f0 (plus B $f12))`,
  //    `global.c:1545-1598` (`set_preference`) gives B a full preference for
  //    `$f0` so coalescing A and B would trigger `global.c:871-881`
  //    (`prune_preferences`) to swap `($f0 <-> $f2)` and strictly regress
  //    `global_alloc` (negative).
  {
    const CompilationProfile o2_prof{2, {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"}, {}};
    hooks_.ApplyCompilationProfile(o2_prof);
    auto build_fpr_cfg = [&](const std::string& b3_add_insn) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kGreg;
      cfg.rpo_blocks = {
          RtlBasicBlock{
              .id = 0,
              .instructions =
                  {
                      "(set (reg:DF 32 $f0) (mem/u:DF (reg:SI 4 a0)))",
                      "(set (reg:DF 34 $f2) (mem/u:DF (plus:SI (reg:SI 4 a0) (const_int 8))))",
                      "(set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) "
                      "(label_ref L0) (pc)))",
                  },
              .successors = {2, 1},
          },
          RtlBasicBlock{
              .id = 1,
              .instructions =
                  {
                      "(set (reg:DF 32 $f0) (plus:DF (reg:DF 32 $f0) (reg:DF 34 $f2))) "
                      "(expr_list:REG_DEAD (reg:DF 34 $f2) (nil))",
                      "(set (mem:DF (reg:SI 4 a0)) (reg:DF 32 $f0)) "
                      "(expr_list:REG_DEAD (reg:DF 32 $f0) (nil))",
                      "(set (reg:DF 34 $f2) (mem/u:DF (plus:SI (reg:SI 4 a0) (const_int 16))))",
                      "(set (pc) (label_ref L1))",
                  },
              .successors = {3},
          },
          RtlBasicBlock{
              .id = 2,
              .instructions =
                  {
                      "(set (reg:DF 32 $f0) (mult:DF (reg:DF 32 $f0) (reg:DF 34 $f2))) "
                      "(expr_list:REG_DEAD (reg:DF 34 $f2) (nil))",
                      "(set (mem:DF (plus:SI (reg:SI 4 a0) (const_int 8))) (reg:DF 32 $f0)) "
                      "(expr_list:REG_DEAD (reg:DF 32 $f0) (nil))",
                      "(set (reg:DF 34 $f2) (mem/u:DF (plus:SI (reg:SI 4 a0) (const_int 24))))",
                  },
              .successors = {3},
              .has_label = true,
          },
          RtlBasicBlock{
              .id = 3,
              .instructions =
                  {
                      b3_add_insn,
                      "(use (reg/i:DF 32 $f0))",
                  },
              .has_label = true,
          },
      };
      SyncAllBlocks(&cfg);
      return cfg;
    };

    // Positive: `(plus:DF $f12 $f2)` has no `set_preference($f0, $f2)` so
    // coalescing A and B achieves 0 mismatches under live GCC `kGlobalAlloc`.
    {
      const RtlControlFlowGraph cfg = build_fpr_cfg(
          "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 44 $f12) (reg:DF 34 $f2))) "
          "(expr_list:REG_DEAD (reg:DF 44 $f12) (expr_list:REG_DEAD (reg:DF 34 $f2) (nil)))");
      const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
      auto p_f0 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[0]);
      auto p0 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[1]);
      auto p1 = ParsePatternAndNotes(lifted.rpo_blocks[1].instructions[2]);
      ASSERT_TRUE(p_f0.ok() && p0.ok() && p1.ok());
      ASSERT_TRUE(p_f0->pattern.SetDest().IsPseudoReg());
      ASSERT_TRUE(p0->pattern.SetDest().IsPseudoReg());
      ASSERT_TRUE(p1->pattern.SetDest().IsPseudoReg());
      EXPECT_EQ(p0->pattern.SetDest().RegNo(), p1->pattern.SetDest().RegNo())
          << "Expected disjoint multi-block $f2 webs to coalesce:\n"
          << lifted.FormatSummary();
      const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
      EXPECT_TRUE(res.matches) << res.diff_detail;

      // Non-vacuous live GCC `kGlobalAlloc` verification on the coalesced CFG.
      RtlControlFlowGraph pre_global = lifted;
      pre_global.pass = RtlPassKind::kLreg;
      pre_global.sideband.reg_renumber.clear();
      const SubfunctionBoundarySnapshot gsnap = hooks_.ExecuteSubfunctionBoundary(
          SubfunctionId::kGlobalAlloc, pre_global, {}, o2_prof.optimize_level, o2_prof.c_flags,
          o2_prof.gp_symbol_sizes);
      const int r_f0 = p_f0->pattern.SetDest().RegNo();
      const int r_f2 = p0->pattern.SetDest().RegNo();
      ASSERT_TRUE(gsnap.post_state.sideband.reg_renumber.contains(r_f0));
      ASSERT_TRUE(gsnap.post_state.sideband.reg_renumber.contains(r_f2));
      EXPECT_EQ(gsnap.post_state.sideband.reg_renumber.at(r_f0), 32);
      EXPECT_EQ(gsnap.post_state.sideband.reg_renumber.at(r_f2), 34);
    }

    // Negative: `(plus:DF $f2 $f12)` triggers `global.c:1545-1598`
    // (`set_preference`) so coalescing would trigger `global.c:871-881`
    // (`prune_preferences`) to swap `$f0 <-> $f2`; the model-driven pass
    // rejects the regressing coalesce while `kAlterReg` still matches.
    {
      const RtlControlFlowGraph cfg = build_fpr_cfg(
          "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 34 $f2) (reg:DF 44 $f12))) "
          "(expr_list:REG_DEAD (reg:DF 34 $f2) (expr_list:REG_DEAD (reg:DF 44 $f12) (nil)))");
      const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
      auto p0 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[1]);
      auto p1 = ParsePatternAndNotes(lifted.rpo_blocks[1].instructions[2]);
      ASSERT_TRUE(p0.ok() && p1.ok());
      ASSERT_TRUE(p0->pattern.SetDest().IsPseudoReg());
      ASSERT_TRUE(p1->pattern.SetDest().IsPseudoReg());
      EXPECT_NE(p0->pattern.SetDest().RegNo(), p1->pattern.SetDest().RegNo())
          << "Expected prune_preferences-regressing coalesce to be rejected:\n"
          << lifted.FormatSummary();
      const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
      EXPECT_TRUE(res.matches) << res.diff_detail;
    }
  }

  // 2. `-O0` `!gp64` `PromoteNonConflictingSingleBlockMdPseudos` on `mulsidi3`:
  //    `mult:DI -> 64 hi ; (set 10 t2 64 hi) ; (set mem:DI 10 t2)` promotes the
  //    pseudo to `reg_renumber == 64` and demotes `10 t2` back to hard reg
  //    (positive), whereas a non-`MEM` consumer does not promote at `-O0` (negative).
  {
    const CompilationProfile o0_prof{0, {"-O0", "-mips2", "-Wa,-g"}, {}};
    hooks_.ApplyCompilationProfile(o0_prof);
    auto make_o0_mul_cfg = [](bool mem_store) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kGreg;
      cfg.sideband.frame_pointer_needed = true;
      cfg.sideband.frame_size_bytes = 32;
      cfg.rpo_blocks.push_back(RtlBasicBlock{
          .id = 0,
          .instructions =
              {
                  "(set (reg:SI 2 v0) (mem:SI (reg:SI 30 $fp)))",
                  "(set (reg:SI 3 v1) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 4))))",
                  "(parallel[ (set (reg:DI 64 hi) (mult:DI (sign_extend:DI (reg:SI 2 v0)) "
                  "(sign_extend:DI (reg:SI 3 v1)))) (clobber (reg:SI 66 accum)) ] )",
                  "(set (reg:DI 10 t2) (reg:DI 64 hi))",
                  mem_store
                      ? "(set (mem:DI (plus:SI (reg:SI 30 $fp) (const_int 16))) (reg:DI 10 t2))"
                      : "(set (reg:DI 4 a0) (xor:DI (reg:DI 10 t2) (reg:DI 4 a0)))",
                  "(set (reg/i:DI 2 v0) (mem:DI (plus:SI (reg:SI 30 $fp) (const_int 16))))",
                  "(use (reg/i:DI 2 v0))",
              },
      });
      SyncAllBlocks(&cfg);
      return cfg;
    };
    const RtlControlFlowGraph pos =
        InvertAlterReg(make_o0_mul_cfg(/*mem_store=*/true), o0_prof, 72);
    bool found_64_pseudo = false;
    for (const auto& [p, hr] : pos.sideband.reg_renumber) {
      if (hr == 64) {
        found_64_pseudo = true;
      }
    }
    EXPECT_TRUE(found_64_pseudo) << pos.FormatSummary();
    EXPECT_NE(pos.rpo_blocks[0].instructions[3].find("(set (reg:DI 10 t2) (reg:DI "),
              std::string::npos)
        << pos.FormatSummary();

    const RtlControlFlowGraph neg =
        InvertAlterReg(make_o0_mul_cfg(/*mem_store=*/false), o0_prof, 72);
    bool neg_has_64_pseudo = false;
    for (const auto& [p, hr] : neg.sideband.reg_renumber) {
      if (hr == 64) {
        neg_has_64_pseudo = true;
      }
    }
    EXPECT_FALSE(neg_has_64_pseudo) << neg.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest,
       CoalesceDisjointMultiBlockFprRequiresMatchingModeAndPreservesPartialRegDead) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  hooks_.ApplyCompilationProfile(o2_prof);

  // 1. Negative for `CoalesceDisjointMultiBlockSameRegPseudos`
  //    (`config/mips/mips.h:1268-1279`): disjoint multi-block `kDF` (web A) and
  //    `kSF` (web B) pseudos both assigned to `$f2` (`34`) must NOT be coalesced
  //    into one pseudo.
  {
    const CompilationProfile mips1_prof{2, {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"}, {}};
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.rpo_blocks = {
        RtlBasicBlock{
            .id = 0,
            .instructions =
                {
                    "(set (reg:DF 32 $f0) (mem/u:DF (reg:SI 4 a0)))",
                    "(set (reg:DF 34 $f2) (mem/u:DF (plus:SI (reg:SI 4 a0) (const_int 8))))",
                    "(set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) "
                    "(label_ref L0) (pc)))",
                },
            .successors = {2, 1},
        },
        RtlBasicBlock{
            .id = 1,
            .instructions =
                {
                    "(set (reg:DF 32 $f0) (plus:DF (reg:DF 32 $f0) (reg:DF 34 $f2))) "
                    "(expr_list:REG_DEAD (reg:DF 34 $f2) (nil))",
                    "(set (mem:DF (reg:SI 4 a0)) (reg:DF 32 $f0)) "
                    "(expr_list:REG_DEAD (reg:DF 32 $f0) (nil))",
                    "(set (reg:SF 34 $f2) (mem/u:SF (plus:SI (reg:SI 4 a0) (const_int 16))))",
                    "(set (pc) (label_ref L1))",
                },
            .successors = {3},
        },
        RtlBasicBlock{
            .id = 2,
            .instructions =
                {
                    "(set (reg:DF 32 $f0) (mult:DF (reg:DF 32 $f0) (reg:DF 34 $f2))) "
                    "(expr_list:REG_DEAD (reg:DF 34 $f2) (nil))",
                    "(set (mem:DF (plus:SI (reg:SI 4 a0) (const_int 8))) (reg:DF 32 $f0)) "
                    "(expr_list:REG_DEAD (reg:DF 32 $f0) (nil))",
                    "(set (reg:SF 34 $f2) (mem/u:SF (plus:SI (reg:SI 4 a0) (const_int 24))))",
                },
            .successors = {3},
            .has_label = true,
        },
        RtlBasicBlock{
            .id = 3,
            .instructions =
                {
                    "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 34 $f2) (reg:SF 44 $f12))) "
                    "(expr_list:REG_DEAD (reg:SF 34 $f2) (expr_list:REG_DEAD (reg:SF 44 $f12) "
                    "(nil)))",
                    "(use (reg/i:SF 32 $f0))",
                },
            .successors = {},
            .has_label = true,
        },
    };
    for (auto& blk : cfg.rpo_blocks) {
      blk.SyncRtlInsnsFromInstructions();
    }
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, mips1_prof, 72);
    int f2_pseudos = 0;
    for (const auto& [p, hr] : lifted.sideband.reg_renumber) {
      if (hr == 34) {
        ++f2_pseudos;
      }
    }
    EXPECT_GE(f2_pseudos, 2) << lifted.FormatSummary();
  }

  // 2. `RewriteNoteDatumExpr` (`reload1.c:2309-2326`, `alter_reg`): `alter_reg`
  //    only mutates `REGNO (regno_reg_rtx[i]) = reg_renumber[i]` without
  //    altering `GET_MODE` or splitting a multi-word pseudo `REG_DEAD` into a
  //    partial-word hard register (`r + 1`).
  //    - Positive A (`DImode` + partial `(REG_DEAD (reg:SI 3 v1))`): must leave
  //      `(REG_DEAD (reg:SI 3 v1))` intact so live GCC `VerifyAlterRegRightInverse`
  //      passes.
  //    - Positive B (`DFmode` with both `(REG_DEAD (reg:DF 34 $f2))` and
  //      partial `(REG_DEAD (reg:SF 35 $f3))` on `float_truncate:SF`): lifts
  //      `(reg:DF 34 $f2)` to the `DF` pseudo while keeping `(reg:SF 35 $f3)`
  //      distinct (no duplicate `DF` death note), passing live GCC
  //      `VerifyAlterRegRightInverse`.
  //    - Negative (full-word `(REG_DEAD (reg:DI 2 v0))`): lifts the full-word
  //      death note to `(REG_DEAD (reg:DI p))` and passes live GCC
  //      `VerifyAlterRegRightInverse`.
  {
    auto build_di_cfg = [&](bool partial_word_dead) {
      RtlControlFlowGraph raw;
      raw.pass = RtlPassKind::kGreg;
      raw.rpo_blocks.resize(1);
      raw.rpo_blocks[0].id = 0;
      const std::string dead_note = partial_word_dead ? "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))"
                                                      : "(expr_list:REG_DEAD (reg:DI 2 v0) (nil))";
      raw.rpo_blocks[0].instructions = {
          "(set (reg:DI 2 v0) (mem:DI (plus:SI (reg:SI 0 argp) (const_int 16))))",
          "(set (reg:SI 4 a0) (plus:SI (subreg:SI (reg:DI 2 v0) 0) (reg:SI 16 s0)))",
          "(set (reg:SI 2 v0) (plus:SI (subreg:SI (reg:DI 2 v0) 1) (reg:SI 17 s1))) " + dead_note,
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 2 v0)))",
          "(use (reg/i:SI 2 v0))",
      };
      raw.rpo_blocks[0].SyncRtlInsnsFromInstructions();
      regclass_init();
      ctx_.MaterializeFromCfg(raw);
      return ctx_.DematerializeToCfg(ctx_.GetInsns(), RtlPassKind::kGreg);
    };

    const RtlControlFlowGraph partial_di = build_di_cfg(/*partial_word_dead=*/true);
    const RtlControlFlowGraph partial_di_lifted = InvertAlterReg(partial_di, o2_prof, 72);
    EXPECT_NE(partial_di_lifted.rpo_blocks[0].instructions[2].find("REG_DEAD (reg:SI 3 v1)"),
              std::string::npos)
        << partial_di_lifted.FormatSummary();
    const RightInverseResult partial_di_ver = verifier_.VerifyAlterRegRightInverse(partial_di);
    EXPECT_TRUE(partial_di_ver.matches) << partial_di_ver.diff_detail;

    const RtlControlFlowGraph full_di = build_di_cfg(/*partial_word_dead=*/false);
    const RtlControlFlowGraph full_di_lifted = InvertAlterReg(full_di, o2_prof, 72);
    auto full_def = ParsePatternAndNotes(full_di_lifted.rpo_blocks[0].instructions[0]);
    ASSERT_TRUE(full_def.ok() && full_def->pattern.SetDest().IsPseudoReg())
        << full_di_lifted.FormatSummary();
    const int di_pseudo = full_def->pattern.SetDest().RegNo();
    EXPECT_NE(full_di_lifted.rpo_blocks[0].instructions[2].find(
                  absl::StrCat("REG_DEAD (reg:DI ", di_pseudo, ")")),
              std::string::npos)
        << full_di_lifted.FormatSummary();
    const RightInverseResult full_di_ver = verifier_.VerifyAlterRegRightInverse(full_di);
    EXPECT_TRUE(full_di_ver.matches) << full_di_ver.diff_detail;
  }
  {
    RtlControlFlowGraph raw;
    raw.pass = RtlPassKind::kGreg;
    raw.rpo_blocks.resize(1);
    raw.rpo_blocks[0].id = 0;
    raw.rpo_blocks[0].instructions = {
        "(set (reg:DF 34 $f2) (float:DF (reg:SI 4 a0))) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(set (reg:SF 34 $f2) (float_truncate:SF (reg:DF 34 $f2))) "
        "(expr_list:REG_DEAD (reg:DF 34 $f2) (expr_list:REG_DEAD (reg:SF 35 $f3) (nil)))",
        "(set (reg/i:SF 32 $f0) (reg:SF 34 $f2)) (expr_list:REG_DEAD (reg:SF 34 $f2) (nil))",
        "(use (reg/i:SF 32 $f0))",
    };
    raw.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    regclass_init();
    ctx_.MaterializeFromCfg(raw);
    const RtlControlFlowGraph df_cfg = ctx_.DematerializeToCfg(ctx_.GetInsns(), RtlPassKind::kGreg);

    const RtlControlFlowGraph lifted = InvertAlterReg(df_cfg, o2_prof, 72);
    auto p0 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[0]);
    ASSERT_TRUE(p0.ok() && p0->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
    const int df_pseudo = p0->pattern.SetDest().RegNo();
    EXPECT_NE(lifted.rpo_blocks[0].instructions[1].find(
                  absl::StrCat("REG_DEAD (reg:DF ", df_pseudo, ")")),
              std::string::npos)
        << lifted.FormatSummary();
    EXPECT_NE(lifted.rpo_blocks[0].instructions[1].find("REG_DEAD (reg:SF 35 $f3)"),
              std::string::npos)
        << lifted.FormatSummary();
    const RightInverseResult df_ver = verifier_.VerifyAlterRegRightInverse(df_cfg);
    EXPECT_TRUE(df_ver.matches) << df_ver.diff_detail;
  }
}

TEST_F(InvertAlterRegTest, BaseLiveTicksRecordsUnusedHardRegWritePreventingCrossWriteCoalesce) {
  // Mirrors `global.c:729-767` (`global_conflicts`): `note_stores(...,
  // mark_reg_store)` records birth conflicts for every stored hard register
  // BEFORE `REG_UNUSED` kills it. When two disjoint single-block `$2 v0` webs
  // are separated by `(set (reg:DI 2 v0) (ashiftrt:DI (reg:DI 4 a0) 32))`
  // carrying `(REG_UNUSED (reg:SI 2 v0))` and the second `$2 v0` web reads dying
  // hard regs `$5 a1`/`$3 v1` (`local-alloc.c:1798` `qty_phys_sugg`),
  // `base_live_ticks[2*i+1]` must record `$2 v0` occupied so the two `$2 v0`
  // webs are NOT coalesced across the unused `$2 v0` write (positive). Without
  // the intervening `$2 v0` write (negative), coalescing is permitted.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  hooks_.ApplyCompilationProfile(o2_prof);

  auto make_cfg = [](bool include_unused_v0_di_write) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    std::vector<std::string> insns = {
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 16 s0) (const_int 7)))",
        "(set (reg:SI 16 s0) (and:SI (reg:SI 2 v0) (reg:SI 22 s6))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
        "(set (reg:DI 4 a0) (mem:DI (reg:SI 16 s0)))",
        "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (const_int 8)))",
    };
    if (include_unused_v0_di_write) {
      insns.push_back(
          "(parallel[ (set (reg:DI 2 v0) (ashiftrt:DI (reg:DI 4 a0) (const_int 32))) "
          "(clobber (reg:SI 6 a2)) ] ) (expr_list:REG_DEAD (reg:SI 4 a0) "
          "(expr_list:REG_UNUSED (reg:SI 2 v0) (expr_list:REG_UNUSED (reg:SI 6 a2) (nil))))");
      insns.push_back(
          "(set (reg:SI 2 v0) (xor:SI (reg:SI 5 a1) (reg:SI 3 v1))) "
          "(expr_list:REG_DEAD (reg:SI 5 a1) (expr_list:REG_DEAD (reg:SI 3 v1) (nil)))");
    } else {
      insns.push_back(
          "(set (reg:SI 2 v0) (xor:SI (reg:SI 5 a1) (reg:SI 4 a0))) "
          "(expr_list:REG_DEAD (reg:SI 5 a1) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))");
    }
    insns.push_back(
        "(set (reg:SI 17 s1) (plus:SI (reg:SI 17 s1) (reg:SI 2 v0))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    insns.push_back("(set (reg/i:SI 2 v0) (reg:SI 17 s1))");
    insns.push_back("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks.push_back(RtlBasicBlock{.id = 0, .instructions = std::move(insns)});
    SyncAllBlocks(&cfg);
    return cfg;
  };

  // Positive: intervening `(set (reg:DI 2 v0) ...) (REG_UNUSED (reg:SI 2 v0))`
  // prevents coalescing `[0]` and `[5]` into one pseudo.
  {
    const RtlControlFlowGraph cfg = make_cfg(/*include_unused_v0_di_write=*/true);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    auto p0 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[0]);
    auto p5 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[5]);
    ASSERT_TRUE(p0.ok() && p5.ok());
    EXPECT_NE(p0->pattern.SetDest().RegNo(), p5->pattern.SetDest().RegNo())
        << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Negative: without the intervening `$2 v0` write, `InvertAlterReg` still
  // produces a valid `alter_reg` preimage.
  {
    const RtlControlFlowGraph cfg = make_cfg(/*include_unused_v0_di_write=*/false);
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST_F(InvertAlterRegTest, LocalStackArrayNotTreatedAsReloadSpillSlotPositiveAndNegative) {
  // Mirrors `reload1.c:2352-2358` + `function.c:682-704` (`assign_stack_local(..., -1)`):
  // 1. Positive: a local `s32[2]` array accessing both `0($sp)` and `4($sp)` inside
  //    the same 8-byte slot (`frame_size_bytes = 8`) is NOT a `reload` spill slot,
  //    so `InvertAlterReg` must keep an overlapping `$v1` local lifted rather than
  //    demoting it due to a false local-spill `combine_regs`.
  // 2. Negative (contrast): an upper 8-byte big-endian reload spill slot at `12($sp)`
  //    above the `0($sp)/4($sp)` local array (`frame_size_bytes = 16`) IS still
  //    recognized as a local reload spill slot and demotes overlapping `$v1`.
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  hooks_.ApplyCompilationProfile(o2_prof);

  auto make_cfg = [](bool use_upper_spill_slot) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = use_upper_spill_slot ? 16 : 8;
    const std::string slot_expr = use_upper_spill_slot
                                      ? "(mem:SI (plus:SI (reg:SI 29 sp) (const_int 12)))"
                                      : "(mem:SI (plus:SI (reg:SI 29 sp) (const_int 4)))";
    cfg.rpo_blocks = {
        RtlBasicBlock{
            .id = 0,
            .instructions =
                {
                    "(set (mem:SI (reg:SI 29 sp)) (reg:SI 6 a2))",
                    "(set (reg:SI 8 t0) (mem:SI (reg:SI 29 sp)))",
                    "(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 8 t0))) "
                    "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 8 t0) (nil)))",
                    "(set (reg:SI 3 v1) (plus:SI (reg:SI 5 a1) (const_int 2)))",
                    "(set (reg:SI 7 a3) (plus:SI (reg:SI 2 v0) (const_int 3))) "
                    "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                    "(set " + slot_expr +
                        " (reg:SI 7 a3)) (expr_list:REG_DEAD (reg:SI 7 a3) (nil))",
                    "(set (mem:SI (reg:SI 6 a2)) (reg:SI 3 v1)) "
                    "(expr_list:REG_DEAD (reg:SI 3 v1) (expr_list:REG_DEAD (reg:SI 6 a2) (nil)))",
                    "(set (reg:SI 2 v0) " + slot_expr + ")",
                    "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 5 a1))) "
                    "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
                    "(use (reg/i:SI 2 v0))",
                },
        },
    };
    SyncAllBlocks(&cfg);
    return cfg;
  };

  // Positive: `4($sp)` shares 8-byte slot 0 with `0($sp)` -> NOT a spill slot -> `$v1` stays
  // lifted.
  {
    const RtlControlFlowGraph cfg = make_cfg(/*use_upper_spill_slot=*/false);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 10u);
    EXPECT_EQ(lifted.rpo_blocks[0].instructions[3].find("(set (reg:SI 3 v1)"), std::string::npos)
        << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Negative (contrast): `12($sp)` is a valid upper 8-byte big-endian reload spill slot -> `$v1`
  // demoted.
  {
    const RtlControlFlowGraph cfg = make_cfg(/*use_upper_spill_slot=*/true);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 10u);
    EXPECT_NE(lifted.rpo_blocks[0].instructions[3].find("(set (reg:SI 3 v1)"), std::string::npos)
        << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST_F(InvertAlterRegTest, DemoteDeleteOutputReloadPseudosOnPureSpillRegsPositiveAndNegative) {
  // Mirrors `reload1.c:3445-3508` (`spill_hard_reg`) + `reload1.c:6929-6974`
  // (`delete_output_reload`):
  // 1. Positive: a single-block, single-def, single-use computed `DImode` value
  //    on pure-spill pair `8..9 (t0:t1)` feeding a consumer with `(REG_DEAD (reg:DI 8 t0))`
  //    that writes `(reg:DI 8 t0)` straight to a proven spill slot `(mem:DI [sp+16])`
  //    is demoted in both patterns to `(reg:DI 8 t0)` while keeping an orphan
  //    `REG_DEAD` pseudo in `reg_renumber` with `reg_n_sets >= 1`.
  // 2. Negative (contrast): an identical value on non-spill pair `10..11 (t2:t3)`
  //    stays lifted as a normal pattern pseudo.
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  hooks_.ApplyCompilationProfile(o2_prof);

  auto make_cfg = [](bool use_pure_spill_pair) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 24;
    const std::string r_pair = use_pure_spill_pair ? "(reg:DI 8 t0)" : "(reg:DI 10 t2)";
    cfg.rpo_blocks = {
        RtlBasicBlock{
            .id = 0,
            .instructions =
                {
                    "(parallel[ (set " + r_pair +
                        " (plus:DI (reg:DI 4 a0) (reg:DI 6 a2))) (clobber (reg:SI 2 v0)) ] ) "
                        "(expr_list:REG_UNUSED (reg:SI 2 v0) (nil))",
                    "(parallel[ (set (reg:DI 8 t0) (plus:DI " + r_pair +
                        " (const_int 19))) (clobber (reg:SI 2 v0)) ] ) "
                        "(expr_list:REG_DEAD " +
                        r_pair + " (expr_list:REG_UNUSED (reg:SI 2 v0) (nil)))",
                    "(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:DI 8 t0))",
                    "(parallel[ (set (reg:DI 8 t0) (minus:DI (reg:DI 4 a0) (reg:DI 6 a2))) "
                    "(clobber (reg:SI 2 v0)) ] ) (expr_list:REG_UNUSED (reg:SI 2 v0) (nil))",
                    "(set (mem:DI (reg:SI 29 sp)) (reg:DI 8 t0))",
                    "(set (reg:DI 8 t0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))))",
                    "(set (reg/i:DI 2 v0) (xor:DI (reg:DI 4 a0) (reg:DI 8 t0))) "
                    "(expr_list:REG_DEAD (reg:DI 4 a0) (expr_list:REG_DEAD (mem:DI (plus:SI "
                    "(reg:SI 29 sp) (const_int 16))) (nil)))",
                    "(set (reg:DI 8 t0) (mem:DI (reg:SI 29 sp)))",
                    "(set (reg/i:DI 2 v0) (ior:DI (reg/i:DI 2 v0) (reg:DI 8 t0))) "
                    "(expr_list:REG_DEAD (mem:DI (reg:SI 29 sp)) (nil))",
                    "(use (reg/i:DI 2 v0))",
                },
        },
    };
    SyncAllBlocks(&cfg);
    return cfg;
  };

  {
    const RtlControlFlowGraph cfg = make_cfg(/*use_pure_spill_pair=*/true);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 10u);
    EXPECT_NE(lifted.rpo_blocks[0].instructions[0].find("(set (reg:DI 8 t0)"), std::string::npos)
        << lifted.FormatSummary();
    EXPECT_NE(lifted.rpo_blocks[0].instructions[1].find("(plus:DI (reg:DI 8 t0)"),
              std::string::npos)
        << lifted.FormatSummary();
    EXPECT_EQ(lifted.rpo_blocks[0].instructions[1].find("REG_DEAD (reg:DI 8 t0)"),
              std::string::npos)
        << lifted.FormatSummary();
    bool found_orphan = false;
    for (const auto& [p, hr] : lifted.sideband.reg_renumber) {
      if (p >= kMipsFirstPseudoRegister && hr == 8) {
        found_orphan = true;
        ASSERT_TRUE(lifted.sideband.reg_n_sets.contains(p));
        EXPECT_GE(lifted.sideband.reg_n_sets.at(p), 1);
      }
    }
    EXPECT_TRUE(found_orphan) << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  {
    const RtlControlFlowGraph cfg = make_cfg(/*use_pure_spill_pair=*/false);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 10u);
    EXPECT_EQ(lifted.rpo_blocks[0].instructions[0].find("(set (reg:DI 10 t2)"), std::string::npos)
        << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST_F(InvertAlterRegTest,
       O0MdSecondarySpillSlotInvalidatedAndScratchesDemotedPositiveAndNegative) {
  // Mirrors `reload1.c:2363-2401, 3445-3508` (`alter_reg`, `spill_hard_reg`) and
  // `config/mips/mips.h` (`SECONDARY_OUTPUT_RELOAD_CLASS(MD_REGS) == GR_REGS`):
  // 1. Positive: at `-O0`, a top-of-frame `$fp` slot written via the 3-insn
  //    `smulsi3_highpart` -> `mflo/mfhi` -> `sw` secondary-reload chain must NOT
  //    be lifted to an unallocated pseudo, and both its output-spill and
  //    input-reload GPR scratches must be demoted back to hard regs.
  // 2. Negative (contrast): at `-O0`, an identical top-of-frame `$fp` slot
  //    written by a plain `plus:SI` arithmetic store IS lifted into an
  //    unallocated pseudo (`reg_renumber == -1`).
  const CompilationProfile o0_prof{.optimize_level = 0, .c_flags = {"-O0", "-mips2"}};
  hooks_.ApplyCompilationProfile(o0_prof);

  auto make_cfg = [](bool use_md_secondary_spill) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.frame_size_bytes = 8;
    RtlBasicBlock b0;
    b0.id = 0;
    if (use_md_secondary_spill) {
      b0.instructions = {
          "(parallel[ (set (reg:SI 64 hi) (truncate:SI (lshiftrt:DI (mult:DI "
          "(sign_extend:DI (reg:SI 4 a0)) (sign_extend:DI (reg:SI 5 a1))) (const_int 32)))) "
          "(clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] )",
          "(set (reg:SI 8 t0) (reg:SI 64 hi))",
          "(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 4))) (reg:SI 8 t0))",
          "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 4))))",
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 9 t1) (reg:SI 4 a0)))",
          "(use (reg/i:SI 2 v0))",
      };
    } else {
      b0.instructions = {
          "(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (reg:SI 5 a1)))",
          "(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 4))) (reg:SI 8 t0))",
          "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 4))))",
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 9 t1) (reg:SI 4 a0)))",
          "(use (reg/i:SI 2 v0))",
      };
    }
    cfg.rpo_blocks = {std::move(b0)};
    SyncAllBlocks(&cfg);
    return cfg;
  };

  {
    const RtlControlFlowGraph cfg = make_cfg(/*use_md_secondary_spill=*/true);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o0_prof, 72);
    EXPECT_EQ(lifted.sideband.frame_size_bytes, 8);
    EXPECT_NE(lifted.rpo_blocks[0].instructions[1].find("(set (reg:SI 8 t0) (reg:SI 64 hi))"),
              std::string::npos)
        << lifted.FormatSummary();
    EXPECT_NE(lifted.rpo_blocks[0].instructions[2].find(
                  "(mem:SI (plus:SI (reg:SI 30 $fp) (const_int 4)))"),
              std::string::npos)
        << lifted.FormatSummary();
    EXPECT_NE(lifted.rpo_blocks[0].instructions[3].find("(set (reg:SI 9 t1)"), std::string::npos)
        << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  {
    const RtlControlFlowGraph cfg = make_cfg(/*use_md_secondary_spill=*/false);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o0_prof, 72);
    EXPECT_EQ(lifted.sideband.frame_size_bytes, 0);
    EXPECT_EQ(lifted.FormatSummary().find("(mem:SI (plus:SI (reg:SI 30 $fp) (const_int 4)))"),
              std::string::npos)
        << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

class InvertAlterRegCorpusTest : public ::testing::TestWithParam<RoundTripTestCase> {
 protected:
  static void SetUpTestSuite() {
    ctx = new GccContext();
    hooks = new FunctionHooks(ctx);
    provider = new ProductionAlterRegProvider();
    verifier = new RightInverseVerifier(ctx, hooks, provider);
  }

  static void TearDownTestSuite() {
    delete verifier;
    delete provider;
    delete hooks;
    delete ctx;
  }

  static GccContext* ctx;
  static FunctionHooks* hooks;
  static ProductionAlterRegProvider* provider;
  static RightInverseVerifier* verifier;
};

GccContext* InvertAlterRegCorpusTest::ctx = nullptr;
FunctionHooks* InvertAlterRegCorpusTest::hooks = nullptr;
ProductionAlterRegProvider* InvertAlterRegCorpusTest::provider = nullptr;
RightInverseVerifier* InvertAlterRegCorpusTest::verifier = nullptr;

TEST_P(InvertAlterRegCorpusTest, All4172CasesSatisfyBoundaryAndFreshGregRightInverse) {
  const RoundTripTestCase& tc = GetParam();
  const absl::StatusOr<const FunctionCompilationTrace*> cached_trace =
      gcc_harness::GetCachedSharedCorpusTrace(tc.test_name);
  ASSERT_TRUE(cached_trace.ok()) << tc.test_name << ": " << cached_trace.status();
  const FunctionCompilationTrace& trace = **cached_trace;

  ctx->BeginFunction("harness_func");
  hooks->ApplyCompilationProfile(trace.stage0_input.profile);
  regclass_init();
  ASSERT_FALSE(trace.subfunction_snapshots.empty())
      << "Failed to capture snapshots for " << tc.test_name;

  // 1. Verify isolated `SubfunctionId::kAlterReg` boundary right-inverse
  //    (`f(g(x)) == x`) across every corpus snapshot.
  bool found_alter_reg = false;
  for (const SubfunctionBoundarySnapshot& snap : trace.subfunction_snapshots) {
    if (snap.subfunction_id != SubfunctionId::kAlterReg) {
      continue;
    }
    found_alter_reg = true;
    const RightInverseResult res = verifier->VerifySubfunctionBoundaryRightInverse(snap);
    EXPECT_TRUE(res.matches) << "SubfunctionId::kAlterReg right-inverse mismatch on "
                             << tc.test_name << ": " << res.diff_detail << "\nexpected:\n"
                             << res.expected_summary << "\nactual:\n"
                             << res.actual_summary;

    const CompilationProfile snap_profile{snap.optimize_level, snap.c_flags, snap.gp_symbol_sizes};
    ParsedCompilerFlags snap_flags;
    snap_flags.ApplyOptimizationLevelDefaults(snap.optimize_level);
    if (!snap.c_flags.empty()) {
      snap_flags = ParsedCompilerFlags::Parse(snap.c_flags);
    }
    const bool snap_fp_is_fixed =
        !snap_flags.flag_omit_frame_pointer || snap.post_state.sideband.frame_pointer_needed;
    const RtlControlFlowGraph lifted_snap = InvertAlterReg(snap.post_state, snap_profile, 72);
    ASSERT_FALSE(lifted_snap.rpo_blocks.empty()) << "Empty lifted_snap on " << tc.test_name;
    for (const auto& [pseudo, hard] : lifted_snap.sideband.reg_renumber) {
      EXPECT_GE(pseudo, 72) << tc.test_name;
      EXPECT_TRUE(IsValidRecoveredHardRegHome(hard, snap_fp_is_fixed))
          << "Invalid hard reg " << hard << " on " << tc.test_name;
      if (hard >= 0) {
        ASSERT_TRUE(lifted_snap.sideband.reg_n_sets.contains(pseudo)) << tc.test_name;
        EXPECT_GE(lifted_snap.sideband.reg_n_sets.at(pseudo), 1)
            << "Snapshot pseudo " << pseudo << " (hard " << hard << ") has 0 sets on "
            << tc.test_name;
      }
      if (snap.optimize_level > 0) {
        EXPECT_NE(hard, -1) << "Touched reload stack slot at opt_level > 0 on " << tc.test_name;
      }
    }
  }
  EXPECT_TRUE(found_alter_reg) << "Missing SubfunctionId::kAlterReg snapshot in " << tc.test_name;

  // 2. Fresh-lifted `.09.greg` composition check (`Pass00 -> Pass01 -> Pass02 -> Pass03`
  //    followed by `InvertAlterReg` and `ExecuteSubfunctionBoundary(kAlterReg)`), plus
  //    structural ABI / pseudo / stack-local invariants across all 4,172 cases.
  const RtlControlFlowGraph y0 = InvertFinalAndGasFunction(trace.stage0_input);
  ASSERT_FALSE(y0.rpo_blocks.empty()) << "Empty Pass00 CFG on " << tc.test_name;
  const RtlControlFlowGraph y1 = InvertPass01DbrSchedule(y0, trace.stage0_input.profile);
  ASSERT_FALSE(y1.rpo_blocks.empty()) << "Empty Pass01 CFG on " << tc.test_name;
  const RtlControlFlowGraph y2 = InvertPass02Jump2CrossJump(y1, trace.stage0_input.profile);
  ASSERT_FALSE(y2.rpo_blocks.empty()) << "Empty Pass02 CFG on " << tc.test_name;
  const RtlControlFlowGraph fresh_greg =
      InvertPass03Sched2PostReload(y2, trace.stage0_input.profile);
  ASSERT_FALSE(fresh_greg.rpo_blocks.empty()) << "Empty Pass03 .09.greg CFG on " << tc.test_name;

  const RtlControlFlowGraph lifted_pre_alter =
      InvertAlterReg(fresh_greg, trace.stage0_input.profile, 72);
  ASSERT_FALSE(lifted_pre_alter.rpo_blocks.empty())
      << "Empty InvertAlterReg on fresh .09.greg for " << tc.test_name;

  ParsedCompilerFlags fresh_flags;
  fresh_flags.ApplyOptimizationLevelDefaults(trace.stage0_input.profile.optimize_level);
  if (!trace.stage0_input.profile.c_flags.empty()) {
    fresh_flags = ParsedCompilerFlags::Parse(trace.stage0_input.profile.c_flags);
  }
  const bool fresh_fp_is_fixed =
      !fresh_flags.flag_omit_frame_pointer || fresh_greg.sideband.frame_pointer_needed;
  for (const auto& [pseudo, hard] : lifted_pre_alter.sideband.reg_renumber) {
    EXPECT_GE(pseudo, 72) << tc.test_name;
    EXPECT_TRUE(IsValidRecoveredHardRegHome(hard, fresh_fp_is_fixed))
        << "Invalid hard reg " << hard << " in fresh .09.greg for " << tc.test_name;
    ASSERT_TRUE(lifted_pre_alter.sideband.reg_n_refs.contains(pseudo)) << tc.test_name;
    EXPECT_GE(lifted_pre_alter.sideband.reg_n_refs.at(pseudo), 1) << tc.test_name;
    if (hard >= 0) {
      ASSERT_TRUE(lifted_pre_alter.sideband.reg_n_sets.contains(pseudo)) << tc.test_name;
      EXPECT_GE(lifted_pre_alter.sideband.reg_n_sets.at(pseudo), 1)
          << "Pseudo " << pseudo << " (hard " << hard << ") has 0 sets on " << tc.test_name
          << "\nfresh_greg:\n"
          << fresh_greg.FormatSummary() << "\nlifted_pre_alter:\n"
          << lifted_pre_alter.FormatSummary();
    }
    if (trace.stage0_input.profile.optimize_level > 0) {
      EXPECT_NE(hard, -1) << "Touched reload stack slot at opt_level > 0 on " << tc.test_name;
    }
  }
  if (trace.stage0_input.profile.optimize_level > 0) {
    EXPECT_EQ(lifted_pre_alter.sideband.frame_size_bytes, fresh_greg.sideband.frame_size_bytes)
        << "Mutated reload stack frame size at opt_level > 0 on " << tc.test_name;
  }

  // ABI preservation checks on fresh `.09.greg`:
  // - All `reg/i` function return value nodes remain hardware registers `< 68`.
  // - All `CALL_INSN` return destinations `(set (reg:M r) (call ...))` remain `< 68`.
  // - All upward-exposed entry parameter reads in block 0 remain `< 68`.
  EXPECT_EQ(CountIntegratedRegNodesInCfg(lifted_pre_alter),
            CountIntegratedRegNodesInCfg(fresh_greg))
      << "Lifted /i return register to pseudo on " << tc.test_name;
  EXPECT_EQ(CountCallHardReturnDestNodesInCfg(lifted_pre_alter),
            CountCallHardReturnDestNodesInCfg(fresh_greg))
      << "Lifted CALL_INSN return register to pseudo on " << tc.test_name;
  ExpectBlockZeroUpwardExposedEntryArgReadsPreserved(fresh_greg, lifted_pre_alter, tc.test_name);

  hooks->ApplyCompilationProfile(trace.stage0_input.profile);
  const RightInverseResult fresh_ver_res = verifier->VerifyAlterRegRightInverse(fresh_greg);
  EXPECT_TRUE(fresh_ver_res.matches)
      << "Fresh .09.greg -> VerifyAlterRegRightInverse mismatch on " << tc.test_name << ":\n"
      << fresh_ver_res.diff_detail << "\nexpected (.09.greg):\n"
      << fresh_ver_res.expected_summary << "\nactual (.09.greg):\n"
      << fresh_ver_res.actual_summary << "\nlifted pre-alter:\n"
      << lifted_pre_alter.FormatSummary();

  ctx->MaterializeFromCfg(fresh_greg);
  const RtlControlFlowGraph canonical_fresh_greg =
      ctx->DematerializeToCfg(ctx->GetInsns(), RtlPassKind::kGreg);

  const SubfunctionBoundarySnapshot replayed = hooks->ExecuteSubfunctionBoundary(
      SubfunctionId::kAlterReg, lifted_pre_alter, {}, trace.stage0_input.profile.optimize_level,
      trace.stage0_input.profile.c_flags, trace.stage0_input.profile.gp_symbol_sizes);
  const RtlCfgPassComparison cmp = replayed.post_state.CompareAgainst(canonical_fresh_greg);
  EXPECT_TRUE(cmp.MatchesExactly())
      << "Fresh .09.greg -> InvertAlterReg -> ExecuteSubfunctionBoundary(kAlterReg) mismatch on "
      << tc.test_name << ":\n"
      << cmp.mismatch_detail << "\nexpected (.09.greg):\n"
      << canonical_fresh_greg.FormatSummary() << "\nactual (.09.greg):\n"
      << replayed.post_state.FormatSummary() << "\nlifted pre-alter:\n"
      << lifted_pre_alter.FormatSummary();
}

TEST_F(InvertAlterRegTest, ResolveDeathlessLocalPseudosPreservesIndirectCallTargetPseudo) {
  // Mirrors `calls.c:emit_call_1` + `flow.c:2504-2515`: a local GPR web feeding
  // an indirect `CALL_INSN` callee address `(call (mem:SI (reg:SI 3 v1)) ...)`
  // lacks `(REG_DEAD 3 v1)` on the `CALL_INSN` in Stage 0, yet must remain a
  // pseudo rather than being demoted by `ResolveDeathlessLocalPseudos`.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  hooks_.ApplyCompilationProfile(o2_prof);

  auto make_cfg = [](bool use_in_indirect_call) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    std::vector<std::string> insns = {
        "(set (reg:SI 16 s0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Prep\"))) (const_int 16))) "
        "(clobber (reg:SI 31 ra)) ] )",
        "(set (reg:SI 3 v1) (mem:SI (reg:SI 16 s0))) (expr_list:REG_DEAD (reg:SI 16 s0) (nil))",
        "(set (reg:SI 4 a0) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
    };
    if (use_in_indirect_call) {
      insns.push_back(
          "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (reg:SI 3 v1)) (const_int 16))) "
          "(clobber (reg:SI 31 ra)) ] )");
      insns.push_back("(set (reg/i:SI 2 v0) (reg:SI 2 v0))");
    } else {
      insns.push_back("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 3 v1) (reg:SI 4 a0)))");
    }
    insns.push_back("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks.push_back(RtlBasicBlock{.id = 0, .instructions = std::move(insns)});
    SyncAllBlocks(&cfg);
    return cfg;
  };

  // Positive: indirect call target `$3 v1` stays lifted as a pseudo (`>= 68`).
  {
    const RtlControlFlowGraph lifted =
        InvertAlterReg(make_cfg(/*use_in_indirect_call=*/true), o2_prof, 72);
    auto p2 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[2]);
    ASSERT_TRUE(p2.ok());
    EXPECT_TRUE(p2->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
  }

  // Negative: deathless non-call consumer without `REG_DEAD` still demotes `$3 v1`.
  {
    const RtlControlFlowGraph lifted =
        InvertAlterReg(make_cfg(/*use_in_indirect_call=*/false), o2_prof, 72);
    auto p2 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[2]);
    ASSERT_TRUE(p2.ok());
    EXPECT_TRUE(p2->pattern.SetDest().IsHardReg()) << lifted.FormatSummary();
    EXPECT_EQ(p2->pattern.SetDest().RegNo(), 3) << lifted.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest,
       GlobalPrefShieldingPrefersSched1AchievableCandidateOverBirthingBreakingCandidate) {
  // Mirrors `sched.c:2469-2549` (`birthing_insn_p`): when global preference
  // shielding for `p_other` (allocated `$f20`, preferring `$f0` via call-return
  // copy `(set $f20 $f0)`) has two conflicting `$f0` pseudos — `q_break` in
  // `B2` whose demotion to `$f0` (`reg_n_sets[32] >= 3`) destroys
  // `birthing_insn_p` and breaks `Im(F_sched1)`, and `q_safe` in `B1` whose
  // demotion keeps `B1` in `Im(F_sched1)` — `-O2` (`RunsSched1()`) selects
  // `q_safe` while `-O1` (`!RunsSched1()`) keeps the default higher-regno
  // candidate `q_break`.
  const CompilationProfile o2_mips1{2, {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"}, {}};
  const CompilationProfile o1_mips1{1, {"-O1", "-mips1", "-funsigned-char", "-Wa,-O2"}, {}};

  auto build_cfg = []() {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    // B0: `p_other` (`$f20`) receives call-return `$f0` (`pref = $f0`).
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(parallel[ (set (reg:SF 32 $f0) (call (mem:SI (symbol_ref:SI (\"InitF\"))) "
                "(const_int 16))) (clobber (reg:SI 31 ra)) ] )",
                "(set (reg:SF 52 $f20) (reg:SF 32 $f0)) (expr_list:REG_DEAD (reg:SF 32 $f0) (nil))",
                "(set (pc) (if_then_else (eq:SI (reg:SI 17 s1) (const_int 0)) "
                "(label_ref L2) (pc)))",
            },
        .successors = {1, 2},
    });
    // B1 -> B3: global `q_safe` (`$f0`, 2 blocks, read in def block) remains
    // `sched1`-achievable when demoted to hard reg `32 $f0`.
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 1,
        .instructions =
            {
                "(set (reg:SF 32 $f0) (mem/u:SF (reg:SI 18 s2)))",
                "(set (reg:SF 52 $f20) (plus:SF (reg:SF 52 $f20) (reg:SF 32 $f0)))",
            },
        .successors = {3},
    });
    // B2 -> B4: global `q_break` (`$f0`, 2 blocks, read in def block, higher
    // regno than `q_safe`) sits in a block whose order (`abs:SF` latency 1
    // before `const_double` load latency 2) is NOT in `Im(F_sched1)` on
    // `-mips1`, so `-O2` skips `q_break` in favor of `q_safe`.
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 2,
        .instructions =
            {
                "(set (reg:SF 34 $f2) (mem/u:SF (reg:SI 18 s2)))",
                "(set (reg:SF 34 $f2) (abs:SF (reg:SF 34 $f2)))",
                "(set (reg:SF 32 $f0) (const_double:SF (cc0) 0 1070596096))",
                "(set (reg:SF 52 $f20) (plus:SF (reg:SF 34 $f2) (reg:SF 32 $f0))) "
                "(expr_list:REG_DEAD (reg:SF 34 $f2) (nil))",
            },
        .successors = {4},
    });
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 3,
        .instructions =
            {
                "(set (reg:SF 52 $f20) (plus:SF (reg:SF 52 $f20) (reg:SF 32 $f0))) "
                "(expr_list:REG_DEAD (reg:SF 32 $f0) (nil))",
                "(set (pc) (label_ref L5))",
            },
        .successors = {5},
    });
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 4,
        .instructions =
            {
                "(set (reg:SF 52 $f20) (plus:SF (reg:SF 52 $f20) (reg:SF 32 $f0))) "
                "(expr_list:REG_DEAD (reg:SF 32 $f0) (nil))",
            },
        .successors = {5},
    });
    // B5: returns `$f20` via `(reg/i:SF 32 $f0)` (`reg_n_sets[32] >= 3` if
    // either `$f0` candidate is demoted).
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 5,
        .instructions =
            {
                "(set (reg/i:SF 32 $f0) (reg:SF 52 $f20)) "
                "(expr_list:REG_DEAD (reg:SF 52 $f20) (nil))",
                "(use (reg/i:SF 32 $f0))",
            },
        .successors = {},
    });
    SyncAllBlocks(&cfg);
    return cfg;
  };

  // Positive (`-O2`): `q_break` in B2 stays lifted as a pseudo while `q_safe`
  // in B1 shields `$f0`.
  {
    const RtlControlFlowGraph lifted = InvertAlterReg(build_cfg(), o2_mips1, 72);
    auto b1_0 = ParsePatternAndNotes(lifted.rpo_blocks[1].instructions[0]);
    auto b2_2 = ParsePatternAndNotes(lifted.rpo_blocks[2].instructions[2]);
    ASSERT_TRUE(b1_0.ok());
    ASSERT_TRUE(b2_2.ok());
    EXPECT_TRUE(b1_0->pattern.SetDest().IsHardReg()) << lifted.FormatSummary();
    EXPECT_EQ(b1_0->pattern.SetDest().RegNo(), 32) << lifted.FormatSummary();
    EXPECT_TRUE(b2_2->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
  }

  // Negative (`-O1`, `!RunsSched1()`): default tie-break picks the higher
  // pseudo `q_break` in B2 without running `sched1` achievability checks.
  {
    const RtlControlFlowGraph lifted = InvertAlterReg(build_cfg(), o1_mips1, 72);
    auto b1_0 = ParsePatternAndNotes(lifted.rpo_blocks[1].instructions[0]);
    auto b2_2 = ParsePatternAndNotes(lifted.rpo_blocks[2].instructions[2]);
    ASSERT_TRUE(b1_0.ok());
    ASSERT_TRUE(b2_2.ok());
    EXPECT_TRUE(b1_0->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
    EXPECT_TRUE(b2_2->pattern.SetDest().IsHardReg()) << lifted.FormatSummary();
    EXPECT_EQ(b2_2->pattern.SetDest().RegNo(), 32) << lifted.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest, DemotesPostSetupSaveAreasSpillSlotAboveCallerSaveSlot) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips2"}, {}};

  // Positive (`reload1.c:658, 1446, 2253, 3499`): an 8-byte aligned big-endian
  // reload spill slot `[sp+28]` allocated AFTER `setup_save_areas` (above a
  // caller-save save/restore slot at `[sp+20]`) is still discovered by
  // `FindProvenReloadSpillSlots`, demoting the no-`REG_DEAD` reload scratch
  // `$f0` (32) back to a hard register.
  auto make_cfg = [&](bool add_reg_dead_on_use) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_size_bytes = 16;  // [sp+16..sp+32): [sp+20] caller-save, [sp+28] spill
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SF 34 $f2) (plus:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))",
                // Caller-save save/restore of `$f2` around a call at `[sp+20]`.
                "(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SF 34 $f2))",
                "(parallel[ (set (reg:SF 32 $f0) "
                "(call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 16))) "
                "(clobber (reg:SI 31 ra)) ] )",
                "(set (reg:SF 34 $f2) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 20))))",
                // Post-`setup_save_areas` output-reload spill into `[sp+28]` + input reload.
                "(set (reg:SF 32 $f0) (mult:SF (reg:SF 32 $f0) (reg:SF 34 $f2)))",
                "(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SF 32 $f0))",
                "(set (reg:SF 32 $f0) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 28))))",
                add_reg_dead_on_use
                    ? "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 34 $f2))) "
                      "(expr_list:REG_DEAD (reg:SF 32 $f0) "
                      "(expr_list:REG_DEAD (reg:SF 34 $f2) (nil)))"
                    : "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 34 $f2))) "
                      "(expr_list:REG_DEAD (reg:SF 34 $f2) (nil))",
                "(use (reg/i:SF 32 $f0))",
            },
    });
    SyncAllBlocks(&cfg);
    return cfg;
  };

  {
    const RtlControlFlowGraph lifted =
        InvertAlterReg(make_cfg(/*add_reg_dead_on_use=*/false), o2_prof, 72);
    auto load_pn = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[6]);
    ASSERT_TRUE(load_pn.ok());
    EXPECT_TRUE(load_pn->pattern.SetDest().IsHardReg()) << lifted.FormatSummary();
    EXPECT_EQ(load_pn->pattern.SetDest().RegNo(), 32) << lifted.FormatSummary();
  }

  // Negative: when the last use carries `(REG_DEAD (reg:SF 32 $f0))`, the load
  // destination is a real pre-reload pseudo rather than an un-noted reload
  // scratch, so it stays lifted as a pseudo.
  {
    const RtlControlFlowGraph lifted =
        InvertAlterReg(make_cfg(/*add_reg_dead_on_use=*/true), o2_prof, 72);
    auto load_pn = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[6]);
    ASSERT_TRUE(load_pn.ok());
    EXPECT_TRUE(load_pn->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest, DemotesMultiUseCalleeSavedGprToFprAndSelfLoopConstDoubleReloads) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips2"}, {}};

  // Exercises BOTH:
  // 1. `reload1.c:5186-5258` (`choose_reload_regs`) multi-use inherited copy
  //    from callee-saved GPR `$s0` (16) -> call-used FPR `$f4` (36) in B0
  //    (2 FP arithmetic uses, no `REG_DEAD`), which registers `$f4` as a
  //    proven call-used FP spill register in `DemoteReloadAndCallerSaveHardScratches`.
  // 2. `reload1.c:517-524, 566-573, 2769-2782, 6583` (`reg_equiv_constant`):
  //    in both self-loop and non-self-loop blocks, a note-free rematerialized
  //    `const_double:SF` into proven FP spill reg `$f4` (36) with no `REG_DEAD`
  //    on its consumer is demoted early into `demoted_reload_scratch_masks` so
  //    `ResolveLocalFalseCombineAndSuggPseudos` does NOT inject a false
  //    `qty_phys_sugg = 36` onto local pseudo `q` (`B1[1]`, allocated to `32 $f0`).
  auto make_cfg = [](const char* b0_src_gpr, bool is_self_loop, bool add_cd_reg_equiv = false) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.rpo_blocks.resize(3);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[0].instructions = {
        std::string("(set (reg:SF 36 $f4) (reg:SF ") + b0_src_gpr + "))",
        "(set (reg:SF 34 $f2) (plus:SF (reg:SF 36 $f4) (reg:SF 44 $f12)))",
        "(set (reg:SF 34 $f2) (mult:SF (reg:SF 34 $f2) (reg:SF 36 $f4)))",
    };
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].successors =
        is_self_loop ? std::vector<size_t>{1, 2} : std::vector<size_t>{2};
    cfg.rpo_blocks[1].instructions = {
        add_cd_reg_equiv ? "(set (reg:SF 36 $f4) (const_double:SF (cc0) 0 1070596096)) "
                           "(expr_list:REG_EQUIV (const_double:SF (cc0) 0 1070596096) (nil))"
                         : "(set (reg:SF 36 $f4) (const_double:SF (cc0) 0 1070596096))",
        "(set (reg:SF 32 $f0) (plus:SF (reg:SF 36 $f4) (reg:SF 34 $f2)))",
        "(set (reg:SF 34 $f2) (plus:SF (reg:SF 34 $f2) (reg:SF 32 $f0))) "
        "(expr_list:REG_DEAD (reg:SF 32 $f0) (nil))",
        "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int -1)))",
        "(set (pc) (if_then_else (ne:SI (reg:SI 4 a0) (const_int 0)) (label_ref L1) (pc)))",
    };
    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].instructions = {
        "(set (reg/i:SF 32 $f0) (reg:SF 34 $f2)) (expr_list:REG_DEAD (reg:SF 34 $f2) (nil))",
        "(use (reg/i:SF 32 $f0))",
    };
    SyncAllBlocks(&cfg);
    return cfg;
  };

  // Positive 1: multi-use callee-saved GPR `$s0` -> `$f4` in B0 + self-loop B1
  // demotes both reload scratches into `demoted_reload_scratch_masks`, so local
  // pseudo `B1[1]` (`32 $f0`) receives no false `qty_phys_sugg = 36` and stays
  // lifted as a pseudo.
  {
    const RtlControlFlowGraph lifted =
        InvertAlterReg(make_cfg("16 s0", /*is_self_loop=*/true), o2_prof, 72);
    auto b0_copy = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[0]);
    auto b1_cd = ParsePatternAndNotes(lifted.rpo_blocks[1].instructions[0]);
    auto b1_real_q = ParsePatternAndNotes(lifted.rpo_blocks[1].instructions[1]);
    ASSERT_TRUE(b0_copy.ok());
    ASSERT_TRUE(b1_cd.ok());
    ASSERT_TRUE(b1_real_q.ok());
    EXPECT_TRUE(b0_copy->pattern.SetDest().IsHardReg()) << lifted.FormatSummary();
    EXPECT_EQ(b0_copy->pattern.SetDest().RegNo(), 36) << lifted.FormatSummary();
    EXPECT_TRUE(b1_cd->pattern.SetDest().IsHardReg()) << lifted.FormatSummary();
    EXPECT_EQ(b1_cd->pattern.SetDest().RegNo(), 36) << lifted.FormatSummary();
    EXPECT_TRUE(b1_real_q->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
  }

  // Positive 2: when B1 is NOT a self-loop, `DemoteRematerializedConstDoubleScratches`
  // still demotes the note-free rematerialized `const_double` into proven FP
  // spill reg `$f4` (`reload1.c:517-524, 566-573, 2769-2782`), keeping `B1[1]`
  // lifted as a pseudo without false `qty_phys_sugg = 36`.
  {
    const RtlControlFlowGraph lifted =
        InvertAlterReg(make_cfg("16 s0", /*is_self_loop=*/false), o2_prof, 72);
    auto b1_cd = ParsePatternAndNotes(lifted.rpo_blocks[1].instructions[0]);
    auto b1_real_q = ParsePatternAndNotes(lifted.rpo_blocks[1].instructions[1]);
    ASSERT_TRUE(b1_cd.ok());
    ASSERT_TRUE(b1_real_q.ok());
    EXPECT_TRUE(b1_cd->pattern.SetDest().IsHardReg()) << lifted.FormatSummary();
    EXPECT_EQ(b1_cd->pattern.SetDest().RegNo(), 36) << lifted.FormatSummary();
    EXPECT_TRUE(b1_real_q->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
  }

  // Negative 1 (Rule 2a): multi-use copy from call-used GPR `$a0` (4) in B0 is
  // NOT demoted by Rule 2a, so `$f4` is not a proven FP spill reg, B1's
  // `const_double` is not marked in `demoted_reload_scratch_masks`, and it
  // injects false `qty_phys_sugg = 36` onto `B1[1]`, demoting `B1[1]`.
  {
    const RtlControlFlowGraph lifted =
        InvertAlterReg(make_cfg("4 a0", /*is_self_loop=*/true), o2_prof, 72);
    auto b1_real_q = ParsePatternAndNotes(lifted.rpo_blocks[1].instructions[1]);
    ASSERT_TRUE(b1_real_q.ok());
    EXPECT_TRUE(b1_real_q->pattern.SetDest().IsHardReg()) << lifted.FormatSummary();
  }

  // Negative 2 (Step 4): when `B1[0]` carries `(REG_EQUIV (const_double ...))`,
  // it is not a note-free post-reload rematerialization, so
  // `DemoteRematerializedConstDoubleScratches` refuses to mark it in
  // `demoted_reload_scratch_masks`, leaving raw `$f4` exposed in `sim_view`
  // which injects false `qty_phys_sugg = 36` onto `B1[1]` and demotes `B1[1]`.
  {
    const RtlControlFlowGraph lifted = InvertAlterReg(
        make_cfg("16 s0", /*is_self_loop=*/false, /*add_cd_reg_equiv=*/true), o2_prof, 72);
    auto b1_real_q = ParsePatternAndNotes(lifted.rpo_blocks[1].instructions[1]);
    ASSERT_TRUE(b1_real_q.ok());
    EXPECT_TRUE(b1_real_q->pattern.SetDest().IsHardReg()) << lifted.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest, ModelDrivenFalseCombineAndQtySuggLocalResolution) {
  const CompilationProfile o2_mips1{2, {"-O2", "-mips1"}, {}};
  hooks_.ApplyCompilationProfile(o2_mips1);

  // Two overlapping single-block local webs:
  //   - outer `$3 v1` (`born=0`, `dead=6`): insns 0..3
  //   - inner `$2 v0` (`born=2`, `dead=4`): insns 1..2
  // By `local-alloc.c:1579-1595`, shorter `inner` gets Pass-2 priority over
  // longer `outer`, so without suggestions `inner` gets `$2 v0` and `outer`
  // gets `$3 v1`. When `outer` is copied into `(reg/i:SI 2 v0)` at insn 3,
  // `combine_regs` (`local-alloc.c:1824-1838`) records `qty_phys_copy_sugg = 2`
  // on `outer`, causing Pass 1 (`local-alloc.c:1469-1477`) to steal `$2 v0`
  // from `inner`. `ResolveLocalFalseCombineAndSuggPseudos` must resolve the
  // tier-0 `qty_phys_copy_sugg` steal so live GCC `kBlockAlloc` and `kAlterReg`
  // both match.
  auto make_cfg = [&](bool add_copy_sugg_steal) {
    RtlControlFlowGraph raw;
    raw.pass = RtlPassKind::kGreg;
    raw.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 3 v1) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 4))))",
                "(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 8))))",
                "(set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 12))) (reg:SI 2 v0)) "
                "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                add_copy_sugg_steal
                    ? "(set (reg/i:SI 2 v0) (reg:SI 3 v1)) "
                      "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))"
                    : "(set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 16))) (reg:SI 3 v1)) "
                      "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
                "(set (mem:SI (reg:SI 4 a0)) (const_int 0))",
                add_copy_sugg_steal ? "(use (reg/i:SI 2 v0))"
                                    : "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
            },
    });
    SyncAllBlocks(&raw);
    regclass_init();
    ctx_.MaterializeFromCfg(raw);
    return ctx_.DematerializeToCfg(ctx_.GetInsns(), RtlPassKind::kGreg);
  };

  // Positive: `qty_phys_copy_sugg = 2` steal on outer `$3 v1` is demoted back
  // to hard reg `3 v1` while inner `$2 v0` stays lifted as a pseudo, and both
  // live GCC `kAlterReg` and `kBlockAlloc` reproduce the exact target homes.
  {
    const RtlControlFlowGraph cfg = make_cfg(/*add_copy_sugg_steal=*/true);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_mips1, 72);
    auto outer_def = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[0]);
    auto inner_def = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[1]);
    ASSERT_TRUE(outer_def.ok());
    ASSERT_TRUE(inner_def.ok());
    EXPECT_TRUE(outer_def->pattern.SetDest().IsHardReg()) << lifted.FormatSummary();
    EXPECT_EQ(outer_def->pattern.SetDest().RegNo(), 3) << lifted.FormatSummary();
    EXPECT_TRUE(inner_def->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
    EXPECT_EQ(lifted.sideband.reg_renumber.at(inner_def->pattern.SetDest().RegNo()), 2)
        << lifted.FormatSummary();

    const RightInverseResult alter_res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(alter_res.matches) << alter_res.diff_detail;

    RtlControlFlowGraph pre_block = lifted;
    pre_block.sideband.reg_renumber.clear();
    const SubfunctionBoundarySnapshot block_snap = hooks_.ExecuteSubfunctionBoundary(
        SubfunctionId::kBlockAlloc, pre_block, {}, o2_mips1.optimize_level, o2_mips1.c_flags,
        o2_mips1.gp_symbol_sizes);
    EXPECT_EQ(block_snap.post_state.sideband.reg_renumber, lifted.sideband.reg_renumber)
        << lifted.FormatSummary();
  }

  // Negative: without the conflicting copy suggestion, both outer `$3 v1` and
  // inner `$2 v0` match Pass-2 `local_alloc` order and stay lifted as pseudos.
  {
    const RtlControlFlowGraph cfg = make_cfg(/*add_copy_sugg_steal=*/false);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_mips1, 72);
    auto outer_def = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[0]);
    auto inner_def = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[1]);
    ASSERT_TRUE(outer_def.ok());
    ASSERT_TRUE(inner_def.ok());
    EXPECT_TRUE(outer_def->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
    EXPECT_TRUE(inner_def->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
    EXPECT_EQ(lifted.sideband.reg_renumber.at(outer_def->pattern.SetDest().RegNo()), 3)
        << lifted.FormatSummary();
    EXPECT_EQ(lifted.sideband.reg_renumber.at(inner_def->pattern.SetDest().RegNo()), 2)
        << lifted.FormatSummary();

    const RightInverseResult alter_res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(alter_res.matches) << alter_res.diff_detail;

    RtlControlFlowGraph pre_block = lifted;
    pre_block.sideband.reg_renumber.clear();
    const SubfunctionBoundarySnapshot block_snap = hooks_.ExecuteSubfunctionBoundary(
        SubfunctionId::kBlockAlloc, pre_block, {}, o2_mips1.optimize_level, o2_mips1.c_flags,
        o2_mips1.gp_symbol_sizes);
    EXPECT_EQ(block_snap.post_state.sideband.reg_renumber, lifted.sideband.reg_renumber)
        << lifted.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest, ModelDrivenDeathlessLocalPseudoResolution) {
  const CompilationProfile o2_mips1{2, {"-O2", "-mips1"}, {}};
  hooks_.ApplyCompilationProfile(o2_mips1);

  // Exercises `ResolveDeathlessLocalPseudos` enforcing `local-alloc.c:2092-2093`
  // (`born_index >= 0 && born_index <= dead_index`) via
  // `BuildSingleBlockLocalAllocModel(..., &unclosed_pseudos)`:
  //   - outer `$3 v1` carries a closing `(REG_DEAD (reg:SI 3 v1))` note
  //   - inner `$2 v0` either omits its `REG_DEAD` note (Positive: unclosed qty
  //     must be demoted to hard reg `2 v0`) or carries `(REG_DEAD (reg:SI 2 v0))`
  //     (Negative: both webs stay lifted and pass live GCC `kBlockAlloc`).
  auto make_cfg = [&](bool inner_has_reg_dead) {
    RtlControlFlowGraph raw;
    raw.pass = RtlPassKind::kGreg;
    raw.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 3 v1) (plus:SI (reg:SI 5 a1) (const_int 1)))",
                "(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 5)))",
                inner_has_reg_dead ? "(set (mem:SI (reg:SI 7 a3)) (reg:SI 2 v0)) "
                                     "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))"
                                   : "(set (mem:SI (reg:SI 7 a3)) (reg:SI 2 v0))",
                "(set (mem:SI (reg:SI 6 a2)) (reg:SI 3 v1)) "
                "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
                "(set (mem:SI (reg:SI 4 a0)) (reg:SI 5 a1))",
                "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
            },
    });
    SyncAllBlocks(&raw);
    regclass_init();
    ctx_.MaterializeFromCfg(raw);
    return ctx_.DematerializeToCfg(ctx_.GetInsns(), RtlPassKind::kGreg);
  };

  // Positive: inner `$2 v0` lacks a closing `REG_DEAD` note -> demoted to hard
  // reg `2 v0`, while outer `$3 v1` stays lifted and passes live `kBlockAlloc`.
  {
    const RtlControlFlowGraph cfg = make_cfg(/*inner_has_reg_dead=*/false);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_mips1, 72);
    auto outer_def = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[0]);
    auto inner_def = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[1]);
    ASSERT_TRUE(outer_def.ok());
    ASSERT_TRUE(inner_def.ok());
    EXPECT_TRUE(outer_def->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
    EXPECT_EQ(lifted.sideband.reg_renumber.at(outer_def->pattern.SetDest().RegNo()), 3)
        << lifted.FormatSummary();
    EXPECT_TRUE(inner_def->pattern.SetDest().IsHardReg()) << lifted.FormatSummary();
    EXPECT_EQ(inner_def->pattern.SetDest().RegNo(), 2) << lifted.FormatSummary();

    const RightInverseResult alter_res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(alter_res.matches) << alter_res.diff_detail;

    RtlControlFlowGraph pre_block = lifted;
    pre_block.sideband.reg_renumber.clear();
    const SubfunctionBoundarySnapshot block_snap = hooks_.ExecuteSubfunctionBoundary(
        SubfunctionId::kBlockAlloc, pre_block, {}, o2_mips1.optimize_level, o2_mips1.c_flags,
        o2_mips1.gp_symbol_sizes);
    EXPECT_EQ(block_snap.post_state.sideband.reg_renumber, lifted.sideband.reg_renumber)
        << lifted.FormatSummary();
  }

  // Negative: when inner `$2 v0` carries `(REG_DEAD (reg:SI 2 v0))`, both webs
  // close cleanly and stay lifted as pseudos verified by live GCC `kBlockAlloc`.
  {
    const RtlControlFlowGraph cfg = make_cfg(/*inner_has_reg_dead=*/true);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_mips1, 72);
    auto outer_def = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[0]);
    auto inner_def = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[1]);
    ASSERT_TRUE(outer_def.ok());
    ASSERT_TRUE(inner_def.ok());
    EXPECT_TRUE(outer_def->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
    EXPECT_TRUE(inner_def->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
    EXPECT_EQ(lifted.sideband.reg_renumber.at(outer_def->pattern.SetDest().RegNo()), 3)
        << lifted.FormatSummary();
    EXPECT_EQ(lifted.sideband.reg_renumber.at(inner_def->pattern.SetDest().RegNo()), 2)
        << lifted.FormatSummary();

    const RightInverseResult alter_res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(alter_res.matches) << alter_res.diff_detail;

    RtlControlFlowGraph pre_block = lifted;
    pre_block.sideband.reg_renumber.clear();
    const SubfunctionBoundarySnapshot block_snap = hooks_.ExecuteSubfunctionBoundary(
        SubfunctionId::kBlockAlloc, pre_block, {}, o2_mips1.optimize_level, o2_mips1.c_flags,
        o2_mips1.gp_symbol_sizes);
    EXPECT_EQ(block_snap.post_state.sideband.reg_renumber, lifted.sideband.reg_renumber)
        << lifted.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest, ModelDrivenSingleBlockMdPseudoPromotion) {
  const CompilationProfile o2_mips1{2, {"-O2", "-mips1"}, {}};
  hooks_.ApplyCompilationProfile(o2_mips1);

  // Exercises `PromoteNonConflictingSingleBlockMdPseudos` +
  // `VerifyBlockMdPromotionsWithGlobalModel` (`local-alloc.c:472-474`
  // `CLASS_LIKELY_SPILLED_P`, `config/mips/mips.md:848-853` `mulsi3_internal`,
  // `1285-1295` `divmodsi4`, `reload1.c:1611-1890, 3445` `spill_hard_reg`).
  auto make_cfg = [&](bool add_competing_divmod) {
    RtlControlFlowGraph raw;
    raw.pass = RtlPassKind::kGreg;
    std::vector<std::string> insns = {
        "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )",
        "(set (reg:SI 2 v0) (reg:SI 65 lo))",
        "(set (reg:SI 3 v1) (plus:SI (reg:SI 2 v0) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 65 lo) (nil))",
    };
    if (add_competing_divmod) {
      insns.push_back(
          "(parallel[ (set (reg:SI 7 a3) (div:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
          "(set (reg:SI 6 a2) (mod:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
          "(clobber (reg:SI 65 lo)) (clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] ) "
          "(expr_list:REG_UNUSED (reg:SI 66 accum) (expr_list:REG_UNUSED (reg:SI 64 hi) "
          "(expr_list:REG_UNUSED (reg:SI 65 lo) (nil))))");
      insns.push_back(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 3 v1) (reg:SI 7 a3))) "
          "(expr_list:REG_DEAD (reg:SI 3 v1) (expr_list:REG_DEAD (reg:SI 7 a3) (nil)))");
    } else {
      insns.push_back(
          "(set (reg/i:SI 2 v0) (reg:SI 3 v1)) (expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
    }
    insns.push_back("(use (reg/i:SI 2 v0))");
    raw.rpo_blocks.push_back(RtlBasicBlock{.id = 0, .instructions = std::move(insns)});
    SyncAllBlocks(&raw);
    regclass_init();
    ctx_.MaterializeFromCfg(raw);
    return ctx_.DematerializeToCfg(ctx_.GetInsns(), RtlPassKind::kGreg);
  };

  // Positive: non-conflicting `mulsi3_internal` promotes `65 lo` to a `LO_REG`
  // pseudo (`reg_renumber[p] == 65`) with reload move `(set (reg:SI 2 v0) p)`.
  // Verified against live GCC `kAlterReg`, `kBlockAlloc` (skips likely-spilled
  // `LO_REG` pseudo), and `kGlobalAlloc` (assigns `p -> 65`).
  {
    const RtlControlFlowGraph cfg = make_cfg(/*add_competing_divmod=*/false);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_mips1, 72);
    auto prod_pn = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[0]);
    auto mv_pn = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[1]);
    ASSERT_TRUE(prod_pn.ok());
    ASSERT_TRUE(mv_pn.ok());
    ASSERT_EQ(prod_pn->pattern.op, RtlOp::kParallel);
    ASSERT_TRUE(prod_pn->pattern.children[0].SetDest().IsPseudoReg()) << lifted.FormatSummary();
    const int p_lo = prod_pn->pattern.children[0].SetDest().RegNo();
    ASSERT_TRUE(lifted.sideband.reg_renumber.contains(p_lo)) << lifted.FormatSummary();
    EXPECT_EQ(lifted.sideband.reg_renumber.at(p_lo), 65) << lifted.FormatSummary();
    EXPECT_TRUE(mv_pn->pattern.SetDest().IsHardReg()) << lifted.FormatSummary();
    EXPECT_EQ(mv_pn->pattern.SetDest().RegNo(), 2) << lifted.FormatSummary();
    EXPECT_TRUE(mv_pn->pattern.SetSrc().IsPseudoReg()) << lifted.FormatSummary();
    EXPECT_EQ(mv_pn->pattern.SetSrc().RegNo(), p_lo) << lifted.FormatSummary();

    const RightInverseResult alter_res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(alter_res.matches) << alter_res.diff_detail;

    // Build pre-reload `.08.lreg` CFG (fold reload copy insn 1, restore
    // `match_scratch` clobbers) and verify live GCC `kBlockAlloc` skips `p_lo`
    // while live GCC `kGlobalAlloc` allocates `p_lo -> 65`.
    RtlControlFlowGraph pre_reload = lifted;
    pre_reload.pass = RtlPassKind::kLreg;
    pre_reload.sideband.reg_renumber.clear();
    auto& insns = pre_reload.rpo_blocks[0].instructions;
    insns[0] = "(parallel[ (set (reg:SI " + std::to_string(p_lo) +
               ") (mult:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
               "(clobber (scratch:SI)) (clobber (scratch:SI)) ] )";
    auto use_pn = ParsePatternAndNotes(insns[2]);
    ASSERT_TRUE(use_pn.ok());
    use_pn->pattern.Mutate([&](RtlExpr& e) {
      if (e.IsHardReg() && e.RegNo() == 2) {
        e = RtlExpr::MakeReg(RtlMachineMode::kSI, p_lo);
      }
    });
    insns[2] = FormatGccPrintRtlPatternAndNotes(use_pn->pattern, use_pn->reg_notes,
                                                use_pn->bracketed_notes, use_pn->call_fusage);
    insns.erase(insns.begin() + 1);
    SyncAllBlocks(&pre_reload);

    const SubfunctionBoundarySnapshot block_snap = hooks_.ExecuteSubfunctionBoundary(
        SubfunctionId::kBlockAlloc, pre_reload, {}, o2_mips1.optimize_level, o2_mips1.c_flags,
        o2_mips1.gp_symbol_sizes);
    EXPECT_FALSE(block_snap.post_state.sideband.reg_renumber.contains(p_lo))
        << "Expected local_alloc to skip CLASS_LIKELY_SPILLED_P(LO_REG) pseudo";

    const SubfunctionBoundarySnapshot global_snap = hooks_.ExecuteSubfunctionBoundary(
        SubfunctionId::kGlobalAlloc, block_snap.post_state, {}, o2_mips1.optimize_level,
        o2_mips1.c_flags, o2_mips1.gp_symbol_sizes);
    ASSERT_TRUE(global_snap.post_state.sideband.reg_renumber.contains(p_lo));
    EXPECT_EQ(global_snap.post_state.sideband.reg_renumber.at(p_lo), 65);
  }

  // Negative: when a competing `divmodsi4` in the same block requires a
  // `LO_REG` scratch clobber, `VerifyBlockMdPromotionsWithGlobalModel` rejects
  // promotion (keeping `65 lo` as hard reg) and live GCC `kAlterReg` matches.
  {
    const RtlControlFlowGraph cfg = make_cfg(/*add_competing_divmod=*/true);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_mips1, 72);
    auto prod_pn = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[0]);
    ASSERT_TRUE(prod_pn.ok());
    ASSERT_EQ(prod_pn->pattern.op, RtlOp::kParallel);
    EXPECT_TRUE(prod_pn->pattern.children[0].SetDest().IsHardReg()) << lifted.FormatSummary();
    EXPECT_EQ(prod_pn->pattern.children[0].SetDest().RegNo(), 65) << lifted.FormatSummary();
    for (const auto& [pseudo, hr] : lifted.sideband.reg_renumber) {
      EXPECT_NE(hr, 65) << "Unexpected LO_REG promotion for r" << pseudo << "\n"
                        << lifted.FormatSummary();
    }

    const RightInverseResult alter_res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(alter_res.matches) << alter_res.diff_detail;
  }
}

TEST_F(InvertAlterRegTest, ModelDrivenGlobalPreferenceConflictResolution) {
  const CompilationProfile o2_mips1{2, {"-O2", "-mips1"}, {}};
  hooks_.ApplyCompilationProfile(o2_mips1);

  // Exercises `ResolveGlobalPreferenceConflictsWithModel` (`global.c:834-883`
  // `prune_preferences`, `global.c:1535-1619` `set_preference`):
  // - `q` (`$f0` = 32, 9 refs across B1/B2/B3) has strictly higher global
  //   priority than `p_other` (`$f2` = 34, 4 refs across B0/B1/B2/B3).
  // - Positive (`copy_from_f0 = true`): `p_other` copies from call-return `$f0`
  //   in B0, so `global.c:871-881` puts `$f0` in `regs_someone_prefers[q]`,
  //   forcing `global_alloc` to swap `(q -> $f2, p_other -> $f0)` unless `q` is
  //   demoted to hard reg `32 $f0`.
  // - Negative (`copy_from_f0 = false`): `p_other` loads from memory with no
  //   preference for `$f0`, so `global_alloc` already assigns `(q -> $f0,
  //   p_other -> $f2)` with 0 mismatches and both stay lifted as pseudos.
  auto make_cfg = [&](bool copy_from_f0) {
    RtlControlFlowGraph raw;
    raw.pass = RtlPassKind::kGreg;
    std::vector<std::string> b0_insns;
    if (copy_from_f0) {
      b0_insns.push_back(
          "(parallel[ (set (reg:SF 32 $f0) (call (mem:SI (symbol_ref:SI (\"InitF\"))) "
          "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
      b0_insns.push_back(
          "(set (reg:SF 34 $f2) (reg:SF 32 $f0)) (expr_list:REG_DEAD (reg:SF 32 $f0) (nil))");
    } else {
      b0_insns.push_back("(set (reg:SF 34 $f2) (mem/u:SF (plus:SI (reg:SI 5 a1) (const_int 8))))");
    }
    b0_insns.push_back(
        "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L2) (pc)))");
    raw.rpo_blocks = {
        RtlBasicBlock{
            .id = 0,
            .instructions = std::move(b0_insns),
            .successors = {1, 2},
        },
        RtlBasicBlock{
            .id = 1,
            .instructions =
                {
                    "(set (reg:SF 32 $f0) (mem/u:SF (reg:SI 5 a1)))",
                    "(set (reg:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 34 $f2)))",
                    "(set (mem:SF (reg:SI 5 a1)) (reg:SF 32 $f0))",
                    "(set (pc) (label_ref L3))",
                },
            .successors = {3},
        },
        RtlBasicBlock{
            .id = 2,
            .instructions =
                {
                    "(set (reg:SF 32 $f0) (mem/u:SF (plus:SI (reg:SI 5 a1) (const_int 4))))",
                    "(set (reg:SF 32 $f0) (mult:SF (reg:SF 32 $f0) (reg:SF 34 $f2)))",
                    "(set (mem:SF (plus:SI (reg:SI 5 a1) (const_int 4))) (reg:SF 32 $f0))",
                },
            .successors = {3},
            .has_label = true,
        },
        RtlBasicBlock{
            .id = 3,
            .instructions =
                {
                    "(set (mem:SF (plus:SI (reg:SI 5 a1) (const_int 12))) (reg:SF 32 $f0)) "
                    "(expr_list:REG_DEAD (reg:SF 32 $f0) (nil))",
                    "(set (mem:SF (plus:SI (reg:SI 5 a1) (const_int 16))) (reg:SF 34 $f2)) "
                    "(expr_list:REG_DEAD (reg:SF 34 $f2) (nil))",
                    "(set (reg/i:SI 2 v0) (const_int 0))",
                    "(use (reg/i:SI 2 v0))",
                },
            .has_label = true,
        },
    };
    SyncAllBlocks(&raw);
    regclass_init();
    ctx_.MaterializeFromCfg(raw);
    return ctx_.DematerializeToCfg(ctx_.GetInsns(), RtlPassKind::kGreg);
  };

  // Positive: unpruned `$f0` preference forces `q` to shield as hard reg `32`.
  {
    const RtlControlFlowGraph cfg = make_cfg(/*copy_from_f0=*/true);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_mips1, 72);
    auto p_other_pn = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[1]);
    auto q_b1_pn = ParsePatternAndNotes(lifted.rpo_blocks[1].instructions[0]);
    ASSERT_TRUE(p_other_pn.ok() && q_b1_pn.ok());
    ASSERT_TRUE(p_other_pn->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
    const int p_other = p_other_pn->pattern.SetDest().RegNo();
    EXPECT_TRUE(q_b1_pn->pattern.SetDest().IsHardReg()) << lifted.FormatSummary();
    EXPECT_EQ(q_b1_pn->pattern.SetDest().RegNo(), 32) << lifted.FormatSummary();

    const RightInverseResult alter_res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(alter_res.matches) << alter_res.diff_detail;

    RtlControlFlowGraph pre_global = lifted;
    pre_global.pass = RtlPassKind::kLreg;
    pre_global.sideband.reg_renumber.clear();
    const SubfunctionBoundarySnapshot gsnap = hooks_.ExecuteSubfunctionBoundary(
        SubfunctionId::kGlobalAlloc, pre_global, {}, o2_mips1.optimize_level, o2_mips1.c_flags,
        o2_mips1.gp_symbol_sizes);
    ASSERT_TRUE(gsnap.post_state.sideband.reg_renumber.contains(p_other));
    EXPECT_EQ(gsnap.post_state.sideband.reg_renumber.at(p_other), 34);
  }

  // Negative: without `$f0` preference, both `p_other` (`$f2`) and `q` (`$f0`)
  // stay lifted as pseudos and match live GCC `kAlterReg` + `kGlobalAlloc`.
  {
    const RtlControlFlowGraph cfg = make_cfg(/*copy_from_f0=*/false);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_mips1, 72);
    auto p_other_pn = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[0]);
    auto q_b1_pn = ParsePatternAndNotes(lifted.rpo_blocks[1].instructions[0]);
    ASSERT_TRUE(p_other_pn.ok() && q_b1_pn.ok());
    ASSERT_TRUE(p_other_pn->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
    ASSERT_TRUE(q_b1_pn->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
    const int p_other = p_other_pn->pattern.SetDest().RegNo();
    const int q = q_b1_pn->pattern.SetDest().RegNo();
    EXPECT_NE(p_other, q);

    const RightInverseResult alter_res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(alter_res.matches) << alter_res.diff_detail;

    RtlControlFlowGraph pre_global = lifted;
    pre_global.pass = RtlPassKind::kLreg;
    pre_global.sideband.reg_renumber.clear();
    const SubfunctionBoundarySnapshot gsnap = hooks_.ExecuteSubfunctionBoundary(
        SubfunctionId::kGlobalAlloc, pre_global, {}, o2_mips1.optimize_level, o2_mips1.c_flags,
        o2_mips1.gp_symbol_sizes);
    ASSERT_TRUE(gsnap.post_state.sideband.reg_renumber.contains(p_other));
    ASSERT_TRUE(gsnap.post_state.sideband.reg_renumber.contains(q));
    EXPECT_EQ(gsnap.post_state.sideband.reg_renumber.at(p_other), 34);
    EXPECT_EQ(gsnap.post_state.sideband.reg_renumber.at(q), 32);
  }
}

TEST_F(InvertAlterRegTest, ModelDrivenSameHardRegDisjointLocalGlobalCoalescing) {
  const CompilationProfile o2_mips1{2, {"-O2", "-mips1"}, {}};
  hooks_.ApplyCompilationProfile(o2_mips1);

  // Exercises `CoalesceDisjointSameHardRegPseudosWithModel` Phase B (same-block
  // disjoint local + global):
  // - `B0 -> B1` carries two conflicting global FPRs (`$f0` = 32 and `$f2` = 34)
  //   that both die at B1 insn 0.
  // - Positive (`local_on_f2 = true`): a disjoint single-block local web in B1
  //   uses `$f2` (`34`). Left separate, `local_alloc` assigns it `$f0` (`32 !=
  //   34`); coalescing it into the global `$f2` web carries the `$f0` conflict
  //   so live GCC `kBlockAlloc` + `kGlobalAlloc` assigns `34`.
  // - Negative (`local_on_f2 = false`): a disjoint single-block local web in B1
  //   uses `$f0` (`32`). `local_alloc` already assigns it `$f0` (`32`) with 0
  //   mismatches, so the local and global `$f0` webs stay distinct pseudos.
  auto make_cfg = [&](bool local_on_f2) {
    const std::string loc_reg = local_on_f2 ? "(reg:SF 34 $f2)" : "(reg:SF 32 $f0)";
    RtlControlFlowGraph raw;
    raw.pass = RtlPassKind::kGreg;
    raw.rpo_blocks = {
        RtlBasicBlock{
            .id = 0,
            .instructions =
                {
                    "(set (reg:SF 32 $f0) (mem/u:SF (reg:SI 4 a0)))",
                    "(set (reg:SF 34 $f2) (mem/u:SF (plus:SI (reg:SI 4 a0) (const_int 4))))",
                    "(set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) "
                    "(label_ref L2) (pc)))",
                },
            .successors = {1, 2},
        },
        RtlBasicBlock{
            .id = 1,
            .instructions =
                {
                    "(set (reg:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 34 $f2))) "
                    "(expr_list:REG_DEAD (reg:SF 34 $f2) (nil))",
                    "(set (reg:SF 32 $f0) (abs:SF (reg:SF 32 $f0)))",
                    "(set (mem:SF (reg:SI 4 a0)) (reg:SF 32 $f0)) "
                    "(expr_list:REG_DEAD (reg:SF 32 $f0) (nil))",
                    "(set " + loc_reg + " (mem:SF (plus:SI (reg:SI 4 a0) (const_int 8))))",
                    "(set (reg:SF 44 $f12) (plus:SF (reg:SF 44 $f12) " + loc_reg +
                        ")) (expr_list:REG_DEAD " + loc_reg + " (nil))",
                    "(set (mem:SF (plus:SI (reg:SI 4 a0) (const_int 4))) (reg:SF 44 $f12)) "
                    "(expr_list:REG_DEAD (reg:SF 44 $f12) (nil))",
                    "(set (reg/i:SI 2 v0) (const_int 0))",
                    "(set (pc) (label_ref L3))",
                },
            .successors = {3},
            .has_trailing_barrier = true,
        },
        RtlBasicBlock{
            .id = 2,
            .instructions =
                {
                    "(set (reg:SF 32 $f0) (mult:SF (reg:SF 32 $f0) (reg:SF 34 $f2))) "
                    "(expr_list:REG_DEAD (reg:SF 34 $f2) (nil))",
                    "(set (reg:SF 32 $f0) (abs:SF (reg:SF 32 $f0)))",
                    "(set (mem:SF (plus:SI (reg:SI 4 a0) (const_int 12))) (reg:SF 32 $f0)) "
                    "(expr_list:REG_DEAD (reg:SF 32 $f0) (nil))",
                    "(set (reg/i:SI 2 v0) (const_int 1))",
                },
            .successors = {3},
            .has_label = true,
        },
        RtlBasicBlock{
            .id = 3,
            .instructions =
                {
                    "(use (reg/i:SI 2 v0))",
                },
            .has_label = true,
        },
    };
    SyncAllBlocks(&raw);
    regclass_init();
    ctx_.MaterializeFromCfg(raw);
    return ctx_.DematerializeToCfg(ctx_.GetInsns(), RtlPassKind::kGreg);
  };

  // Positive: disjoint local `$f2` in B1 coalesces into global `$f2`.
  {
    const RtlControlFlowGraph cfg = make_cfg(/*local_on_f2=*/true);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_mips1, 72);
    auto b0_f0 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[0]);
    auto b0_f2 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[1]);
    auto b1_loc = ParsePatternAndNotes(lifted.rpo_blocks[1].instructions[3]);
    ASSERT_TRUE(b0_f0.ok() && b0_f2.ok() && b1_loc.ok());
    ASSERT_TRUE(b0_f0->pattern.SetDest().IsPseudoReg());
    ASSERT_TRUE(b0_f2->pattern.SetDest().IsPseudoReg());
    ASSERT_TRUE(b1_loc->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
    const int p_f0 = b0_f0->pattern.SetDest().RegNo();
    const int p_f2 = b0_f2->pattern.SetDest().RegNo();
    EXPECT_EQ(b1_loc->pattern.SetDest().RegNo(), p_f2)
        << "Expected mismatched local $f2 to coalesce into global $f2:\n"
        << lifted.FormatSummary();

    const RightInverseResult alter_res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(alter_res.matches) << alter_res.diff_detail;

    RtlControlFlowGraph pre_lreg = lifted;
    pre_lreg.pass = RtlPassKind::kLreg;
    pre_lreg.sideband.reg_renumber.clear();
    const SubfunctionBoundarySnapshot bsnap = hooks_.ExecuteSubfunctionBoundary(
        SubfunctionId::kBlockAlloc, pre_lreg, {}, o2_mips1.optimize_level, o2_mips1.c_flags,
        o2_mips1.gp_symbol_sizes);
    const SubfunctionBoundarySnapshot gsnap = hooks_.ExecuteSubfunctionBoundary(
        SubfunctionId::kGlobalAlloc, bsnap.post_state, {}, o2_mips1.optimize_level,
        o2_mips1.c_flags, o2_mips1.gp_symbol_sizes);
    ASSERT_TRUE(gsnap.post_state.sideband.reg_renumber.contains(p_f0));
    ASSERT_TRUE(gsnap.post_state.sideband.reg_renumber.contains(p_f2));
    EXPECT_EQ(gsnap.post_state.sideband.reg_renumber.at(p_f0), 32);
    EXPECT_EQ(gsnap.post_state.sideband.reg_renumber.at(p_f2), 34);
  }

  // Negative: already-satisfied local `$f0` in B1 stays distinct from global `$f0`.
  {
    const RtlControlFlowGraph cfg = make_cfg(/*local_on_f2=*/false);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_mips1, 72);
    auto b0_f0 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[0]);
    auto b1_loc = ParsePatternAndNotes(lifted.rpo_blocks[1].instructions[3]);
    ASSERT_TRUE(b0_f0.ok() && b1_loc.ok());
    ASSERT_TRUE(b0_f0->pattern.SetDest().IsPseudoReg());
    ASSERT_TRUE(b1_loc->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
    const int p_f0 = b0_f0->pattern.SetDest().RegNo();
    const int p_loc = b1_loc->pattern.SetDest().RegNo();
    EXPECT_NE(p_loc, p_f0) << "Expected already-satisfied local $f0 to remain distinct:\n"
                           << lifted.FormatSummary();

    const RightInverseResult alter_res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(alter_res.matches) << alter_res.diff_detail;

    RtlControlFlowGraph pre_lreg = lifted;
    pre_lreg.pass = RtlPassKind::kLreg;
    pre_lreg.sideband.reg_renumber.clear();
    const SubfunctionBoundarySnapshot bsnap = hooks_.ExecuteSubfunctionBoundary(
        SubfunctionId::kBlockAlloc, pre_lreg, {}, o2_mips1.optimize_level, o2_mips1.c_flags,
        o2_mips1.gp_symbol_sizes);
    ASSERT_TRUE(bsnap.post_state.sideband.reg_renumber.contains(p_loc));
    EXPECT_EQ(bsnap.post_state.sideband.reg_renumber.at(p_loc), 32);
    const SubfunctionBoundarySnapshot gsnap = hooks_.ExecuteSubfunctionBoundary(
        SubfunctionId::kGlobalAlloc, bsnap.post_state, {}, o2_mips1.optimize_level,
        o2_mips1.c_flags, o2_mips1.gp_symbol_sizes);
    ASSERT_TRUE(gsnap.post_state.sideband.reg_renumber.contains(p_f0));
    EXPECT_EQ(gsnap.post_state.sideband.reg_renumber.at(p_f0), 32);
  }
}

TEST_F(InvertAlterRegTest, JointlyDemotesPoisonedConsumerAcrossSpilledBridge) {
  const CompilationProfile o2_mips1{2, {"-O2", "-mips1"}, {}};
  hooks_.ApplyCompilationProfile(o2_mips1);
  regclass_init();

  // Mirrors `global.c:781-824` (`expand_preferences`), `global.c:962-988`
  // (`find_reg`), `local-alloc.c:1019-1022`, `reload1.c:550-562`, and
  // `flow.c:2504-2515`:
  // - When insn 2 loads into `$3 v1` (with `REG_EQUIV`) while `$2 v0` is free
  //   and feeds a call-crossing spill slot `16($sp)` (insns 3..4), the
  //   unspilled bridge forces that operand into `global_alloc`, where free `$2`
  //   makes `$3` unreachable unless demoted.
  // - Demoting insn 2's `$3 v1` alone injects `hard_reg_preferences |= {$3}`
  //   into the spilled bridge, which `expand_preferences` propagates to the
  //   downstream single-block `$2 v0` consumer at insn 8 (whose use at insn 9
  //   is operand 1 of `plus`, carrying no `$2` preference).
  // `InvertAlterReg` must jointly demote both insn 2 (`$3 v1`, preserving
  // `REG_EQUIV` for bit-exact `kAlterReg` per `reload1.c:550-562`) and the
  // poisoned `$2 v0` consumer at insn 8 (cleaning self-setting `REG_DEAD` on
  // insn 9 per `flow.c:2504-2515`), whereas when insn 2 uses `$2 v0` both webs
  // stay lifted as pseudos.
  auto make_cfg = [&](bool load_into_v1) {
    const std::string src_reg = load_into_v1 ? "(reg:SI 3 v1)" : "(reg:SI 2 v0)";
    const std::string reload_reg = load_into_v1 ? "(reg:SI 2 v0)" : "(reg:SI 3 v1)";
    const std::string xor_dead = load_into_v1 ? "" : " (expr_list:REG_DEAD (reg:SI 3 v1) (nil))";
    RtlControlFlowGraph raw;
    raw.pass = RtlPassKind::kGreg;
    raw.sideband.frame_size_bytes = 24;
    raw.sideband.outgoing_args_size = 16;
    raw.sideband.saved_gpr_regnos = {16, 17, 31};
    raw.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 16 s0) (reg:SI 4 a0)) "
                "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                "(set (reg:SI 17 s1) (reg:SI 5 a1)) "
                "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
                "(set " + src_reg +
                    " (mem:SI (plus:SI (reg:SI 16 s0) (const_int 20)))) "
                    "(expr_list:REG_EQUIV (mem:SI (plus:SI (reg:SI 16 s0) (const_int 20))) (nil))",
                "(set " + src_reg + " (plus:SI " + src_reg + " (const_int 7)))",
                "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) " + src_reg +
                    ") (expr_list:REG_DEAD " + src_reg + " (nil))",
                "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
                "(const_int 16))) (clobber (reg:SI 31 ra)) ] )",
                "(set (mem:SI (reg:SI 16 s0)) (reg:SI 2 v0)) "
                "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 16 s0) (nil)))",
                "(set " + reload_reg + " (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))",
                "(set (reg:SI 2 v0) (xor:SI " + reload_reg + " (reg:SI 17 s1)))" + xor_dead,
                "(set (reg:SI 4 a0) (plus:SI (reg:SI 17 s1) (reg:SI 2 v0))) "
                "(expr_list:REG_DEAD (reg:SI 17 s1) (expr_list:REG_DEAD (reg:SI 2 v0) (nil)))",
                "(set (reg/i:SI 2 v0) (reg:SI 4 a0)) "
                "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                "(use (reg/i:SI 2 v0))",
            },
    });
    SyncAllBlocks(&raw);
    raw.rpo_blocks[0].rtl_insns[5].has_explicit_call_fusage = true;
    ctx_.MaterializeFromCfg(raw);
    RtlControlFlowGraph cfg = ctx_.DematerializeToCfg(ctx_.GetInsns(), RtlPassKind::kGreg);
    cfg.rpo_blocks[0].rtl_insns[5].has_explicit_call_fusage = true;
    return cfg;
  };

  // Positive: `$3 v1` load + poisoned `$2 v0` consumer jointly demote cleanly.
  {
    const RtlControlFlowGraph cfg = make_cfg(/*load_into_v1=*/true);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_mips1, 72);
    ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 12u);
    EXPECT_NE(lifted.rpo_blocks[0].instructions[2].find("(set (reg:SI 3 v1)"), std::string::npos)
        << lifted.FormatSummary();
    EXPECT_NE(lifted.rpo_blocks[0].instructions[2].find("REG_EQUIV"), std::string::npos)
        << lifted.FormatSummary();
    EXPECT_NE(lifted.rpo_blocks[0].instructions[8].find("(set (reg:SI 2 v0)"), std::string::npos)
        << lifted.FormatSummary();
    const RightInverseResult alter_res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(alter_res.matches) << alter_res.diff_detail;
  }

  // Control: when insn 2 uses `$2 v0` (no forced-spill mismatch), both insn 2
  // and insn 8 remain lifted as pseudos.
  {
    const RtlControlFlowGraph cfg = make_cfg(/*load_into_v1=*/false);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_mips1, 72);
    ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 12u);
    auto pn2 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[2]);
    auto pn8 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[8]);
    ASSERT_TRUE(pn2.ok() && pn8.ok());
    EXPECT_TRUE(pn2->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
    EXPECT_TRUE(pn8->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
    const RightInverseResult alter_res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(alter_res.matches) << alter_res.diff_detail;
  }
}

TEST_F(InvertAlterRegTest, PreservesCalleeSavedPseudosAboveEscapedLocalArrayAndSpillSlots) {
  // Mirrors `function.c:698-722` (`assign_stack_local`, upward MIPS frame
  // growth), `reload1.c:2352-2358` (`alter_reg`), and `global.c:446-448,
  // 1102-1157` (`if (regs_ever_live[i]) local_reg_n_refs[i] = 0`): when an
  // address-taken local array starts at `fp+16` and `alter_reg` spill slots sit
  // above it (`fp+36`, `fp+44`, `fp+52`) alongside two disjoint call-crossing
  // webs with unblocked callee-saved regs (`s0` free in web 0, `s1` free in
  // web 1), `CollectReloadSpillSlotOffsets` must detect the upper spill slots
  // and `DemotionsPreserveGlobalPreferences` must keep `s0`/`s1` lifted as
  // pseudos so `InvertGlobalAlloc` retains local-eviction freedom.
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000"}, {}};
  hooks_.ApplyCompilationProfile(o2_prof);

  RtlControlFlowGraph raw;
  raw.pass = RtlPassKind::kGreg;
  raw.sideband.frame_pointer_needed = true;
  raw.sideband.frame_size_bytes = 40;  // fp+16..55 (fp+16..31 local array, fp+32..55 spill slots)
  raw.sideband.outgoing_args_size = 16;
  raw.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
  raw.rpo_blocks.push_back(RtlBasicBlock{
      .id = 0,
      .instructions =
          {
              // Local array element + address escape at lower frame offset `fp+16`.
              "(set (mem/s:SI (plus:SI (reg:SI 30 $fp) (const_int 16))) (reg:SI 4 a0)) "
              "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
              // Whole-block spilled pseudo at `fp+36`.
              "(set (reg:SI 8 t0) (plus:SI (reg:SI 5 a1) (reg:SI 6 a2))) "
              "(expr_list:REG_DEAD (reg:SI 5 a1) (expr_list:REG_DEAD (reg:SI 6 a2) (nil)))",
              "(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 36))) (reg:SI 8 t0))",
              // Web 0: spills `p0_0` (`fp+44`), uses `s1..s7` (`s0` unused in web 0).
              "(set (reg:SI 9 t1) (mem:SI (symbol_ref:SI (\"w0_0\"))))",
              "(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 44))) (reg:SI 9 t1))",
              "(set (reg:SI 17 s1) (mem:SI (symbol_ref:SI (\"w0_1\"))))",
              "(set (reg:SI 18 s2) (mem:SI (symbol_ref:SI (\"w0_2\"))))",
              "(set (reg:SI 19 s3) (mem:SI (symbol_ref:SI (\"w0_3\"))))",
              "(set (reg:SI 20 s4) (mem:SI (symbol_ref:SI (\"w0_4\"))))",
              "(set (reg:SI 21 s5) (mem:SI (symbol_ref:SI (\"w0_5\"))))",
              "(set (reg:SI 22 s6) (mem:SI (symbol_ref:SI (\"w0_6\"))))",
              "(set (reg:SI 23 s7) (mem:SI (symbol_ref:SI (\"w0_7\"))))",
              "(parallel[ (call (mem:SI (symbol_ref:SI (\"call_w0\"))) (const_int 0)) "
              "(clobber (reg:SI 31 ra)) ] )",
              "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 44))))",
              "(set (reg:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 17 s1))) "
              "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 44))) "
              "(expr_list:REG_DEAD (reg:SI 17 s1) (nil)))",
              "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 18 s2))) "
              "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 18 s2) (nil)))",
              "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 19 s3))) "
              "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 19 s3) (nil)))",
              "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 20 s4))) "
              "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 20 s4) (nil)))",
              "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 21 s5))) "
              "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 21 s5) (nil)))",
              "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 22 s6))) "
              "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 22 s6) (nil)))",
              "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 23 s7))) "
              "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 23 s7) (nil)))",
              "(set (mem:SI (symbol_ref:SI (\"out0\"))) (reg:SI 2 v0)) "
              "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
              // Web 1: spills `p1_0` (`fp+52`), uses `s0, s2..s7` (`s1` unused in web 1).
              "(set (reg:SI 8 t0) (mem:SI (symbol_ref:SI (\"w1_0\"))))",
              "(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 52))) (reg:SI 8 t0))",
              "(set (reg:SI 16 s0) (mem:SI (symbol_ref:SI (\"w1_1\"))))",
              "(set (reg:SI 18 s2) (mem:SI (symbol_ref:SI (\"w1_2\"))))",
              "(set (reg:SI 19 s3) (mem:SI (symbol_ref:SI (\"w1_3\"))))",
              "(set (reg:SI 20 s4) (mem:SI (symbol_ref:SI (\"w1_4\"))))",
              "(set (reg:SI 21 s5) (mem:SI (symbol_ref:SI (\"w1_5\"))))",
              "(set (reg:SI 22 s6) (mem:SI (symbol_ref:SI (\"w1_6\"))))",
              "(set (reg:SI 23 s7) (mem:SI (symbol_ref:SI (\"w1_7\"))))",
              "(parallel[ (call (mem:SI (symbol_ref:SI (\"call_w1\"))) (const_int 0)) "
              "(clobber (reg:SI 31 ra)) ] )",
              "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 52))))",
              "(set (reg:SI 2 v0) (plus:SI (reg:SI 9 t1) (reg:SI 16 s0))) "
              "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 52))) "
              "(expr_list:REG_DEAD (reg:SI 16 s0) (nil)))",
              "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 18 s2))) "
              "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 18 s2) (nil)))",
              "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 19 s3))) "
              "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 19 s3) (nil)))",
              "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 20 s4))) "
              "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 20 s4) (nil)))",
              "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 21 s5))) "
              "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 21 s5) (nil)))",
              "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 22 s6))) "
              "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 22 s6) (nil)))",
              "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 23 s7))) "
              "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 23 s7) (nil)))",
              "(set (mem:SI (symbol_ref:SI (\"out1\"))) (reg:SI 2 v0)) "
              "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
              // Escape the lower local array address `fp+16` into `$a0` and reload `fp+36`.
              "(set (reg:SI 4 a0) (plus:SI (reg:SI 30 $fp) (const_int 16)))",
              "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"use_buf\"))) "
              "(const_int 16))) (clobber (reg:SI 31 ra)) ] )",
              "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 36))))",
              "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 8 t0))) "
              "(expr_list:REG_DEAD (reg:SI 2 v0) "
              "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 36))) (nil)))",
              "(use (reg/i:SI 2 v0))",
          },
  });
  SyncAllBlocks(&raw);
  raw.rpo_blocks[0].rtl_insns[12].has_explicit_call_fusage = true;
  raw.rpo_blocks[0].rtl_insns[31].has_explicit_call_fusage = true;
  raw.rpo_blocks[0].rtl_insns[42].has_explicit_call_fusage = true;
  ctx_.MaterializeFromCfg(raw);
  RtlControlFlowGraph cfg = ctx_.DematerializeToCfg(ctx_.GetInsns(), RtlPassKind::kGreg);
  cfg.rpo_blocks[0].rtl_insns[12].has_explicit_call_fusage = true;
  cfg.rpo_blocks[0].rtl_insns[31].has_explicit_call_fusage = true;
  cfg.rpo_blocks[0].rtl_insns[42].has_explicit_call_fusage = true;

  const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
  bool has_s0_pseudo = false;
  bool has_s1_pseudo = false;
  for (const auto& [p, hr] : lifted.sideband.reg_renumber) {
    if (p >= 72 && hr == 16) has_s0_pseudo = true;
    if (p >= 72 && hr == 17) has_s1_pseudo = true;
  }
  EXPECT_TRUE(has_s0_pseudo) << "Expected s0 to stay lifted as pseudo:\n" << lifted.FormatSummary();
  EXPECT_TRUE(has_s1_pseudo) << "Expected s1 to stay lifted as pseudo:\n" << lifted.FormatSummary();
  const RightInverseResult alter_res = verifier_.VerifyAlterRegRightInverse(cfg);
  EXPECT_TRUE(alter_res.matches) << alter_res.diff_detail;
}

TEST_F(InvertAlterRegTest, ShieldsSelfSetReturnPoisonedConsumerViaPreferenceDominanceCoalesce) {
  // Mirrors `global.c:781-824` (`expand_preferences`), `global.c:1005-1071`
  // (`find_reg` ascending preference scan), `global.c:1535-1599`
  // (`set_preference` unwrapping `(mem (reg base))`), `flow.c:2504-2515`
  // (`!dead_or_set_p`), and `sched.c:2872-2873` (`attach_deaths`):
  // - Insn 1 loads `$4 a0` from `(mem/u (reg 2 v0))` (while `$3 v1` is live in
  //   insn 2..5), giving spilled `sp+20` a `{2 v0}` preference propagated to
  //   post-call `$2 v0` consumer `p_partner` (insn 17).
  // - Insn 6 loads `$3 v1` from `(mem/u (+ (reg 2 v0) 24))` while killing
  //   `(reg 2 v0)` (`REG_DEAD 2 v0`), so `$2 v0` is free for `local_alloc` on
  //   insn 6 unless insn 6 is demoted to `$3 v1`.
  // - Demoting insn 6 to `$3 v1` propagates preference `{3 v1}` through
  //   spilled `fp+28` onto the final `$2 v0` consumer `p_ret` (insn 27), which
  //   dies on the self-setting return insn 28 `(set (reg/i:SI 2 v0) (plus
  //   (reg:SI 16 s0) (reg:SI 2 v0))) (REG_DEAD 2 v0)` and therefore CANNOT be
  //   demoted without emitting a self-setting hard-reg `REG_DEAD` outside
  //   `Im(F_sched1)`.
  // `InvertAlterReg` must demote insn 6 (`$3 v1`) while coalescing `p_ret`
  // (insn 27) with `p_partner` (insn 19) so `find_reg` selects `2 v0` ahead of
  // `3 v1` (`2 < 3`) and insn 28 retains a pseudo operand + `REG_DEAD`.
  const CompilationProfile o2_mips1{2, {"-O2", "-mips1"}, {}};
  hooks_.ApplyCompilationProfile(o2_mips1);
  regclass_init();

  RtlControlFlowGraph raw;
  raw.pass = RtlPassKind::kGreg;
  raw.sideband.frame_pointer_needed = true;
  raw.sideband.frame_size_bytes = 32;
  raw.sideband.outgoing_args_size = 16;
  raw.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
  raw.rpo_blocks.push_back(RtlBasicBlock{
      .id = 0,
      .instructions =
          {
              // 0: base pointer `$2 v0`
              "(set (reg:SI 2 v0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
              // 1..5: load `0($2)` -> `$4 a0` (overlapping `$3 v1` so `$4` is legal) -> spill
              // `fp+20` (carries `{2 v0}` pref via `mem (reg 2)`).
              "(set (reg:SI 4 a0) (mem/u:SI (reg:SI 2 v0))) "
              "(expr_list:REG_EQUIV (mem/u:SI (reg:SI 2 v0)) (nil))",
              "(set (reg:SI 3 v1) (mem/u:SI (plus:SI (reg:SI 2 v0) (const_int 28)))) "
              "(expr_list:REG_EQUIV (mem/u:SI (plus:SI (reg:SI 2 v0) (const_int 28))) (nil))",
              "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 3))) "
              "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
              "(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 20))) (reg:SI 4 a0))",
              "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (reg:SI 3 v1))) "
              "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
              // 6..8: load `24($2)` -> `$3 v1` killing `$2 v0` -> spill `fp+28`
              "(set (reg:SI 3 v1) (mem/u:SI (plus:SI (reg:SI 2 v0) (const_int 24)))) "
              "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
              "(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (const_int 19))) "
              "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
              "(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 28))) (reg:SI 3 v1))",
              // 9..16: occupy all callee-saved regs `s0..s7` across the call so `fp+20`/`fp+28`
              // genuinely spill in `global_alloc`.
              "(set (reg:SI 17 s1) (mem/u:SI (symbol_ref:SI (\"g1\"))))",
              "(set (reg:SI 18 s2) (mem/u:SI (symbol_ref:SI (\"g2\"))))",
              "(set (reg:SI 19 s3) (mem/u:SI (symbol_ref:SI (\"g3\"))))",
              "(set (reg:SI 20 s4) (mem/u:SI (symbol_ref:SI (\"g4\"))))",
              "(set (reg:SI 21 s5) (mem/u:SI (symbol_ref:SI (\"g5\"))))",
              "(set (reg:SI 22 s6) (mem/u:SI (symbol_ref:SI (\"g6\"))))",
              "(set (reg:SI 23 s7) (mem/u:SI (symbol_ref:SI (\"g7\"))))",
              "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
              "(const_int 16))) (clobber (reg:SI 31 ra)) ] )",
              "(set (reg:SI 16 s0) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
              // 18..20: reload `fp+20` -> post-call `$2 v0` consumer `p_partner` (prefers `2 v0`)
              "(set (reg:SI 7 a3) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 20))))",
              "(set (reg:SI 2 v0) (xor:SI (reg:SI 7 a3) (reg:SI 17 s1))) "
              "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 20))) "
              "(expr_list:REG_DEAD (reg:SI 17 s1) (nil)))",
              "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 2 v0))) "
              "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
              // 21..25: consume `s2..s6`
              "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 18 s2))) "
              "(expr_list:REG_DEAD (reg:SI 18 s2) (nil))",
              "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 19 s3))) "
              "(expr_list:REG_DEAD (reg:SI 19 s3) (nil))",
              "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 20 s4))) "
              "(expr_list:REG_DEAD (reg:SI 20 s4) (nil))",
              "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 21 s5))) "
              "(expr_list:REG_DEAD (reg:SI 21 s5) (nil))",
              "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 22 s6))) "
              "(expr_list:REG_DEAD (reg:SI 22 s6) (nil))",
              // 26..29: reload `fp+28` -> return-dying `$2 v0` consumer `p_ret`
              "(set (reg:SI 7 a3) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 28))))",
              "(set (reg:SI 2 v0) (xor:SI (reg:SI 7 a3) (reg:SI 23 s7))) "
              "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 28))) "
              "(expr_list:REG_DEAD (reg:SI 23 s7) (nil)))",
              "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 2 v0))) "
              "(expr_list:REG_DEAD (reg:SI 16 s0) (expr_list:REG_DEAD (reg:SI 2 v0) (nil)))",
              "(use (reg/i:SI 2 v0))",
          },
  });
  SyncAllBlocks(&raw);
  raw.rpo_blocks[0].rtl_insns[16].has_explicit_call_fusage = true;
  ctx_.MaterializeFromCfg(raw);
  RtlControlFlowGraph cfg = ctx_.DematerializeToCfg(ctx_.GetInsns(), RtlPassKind::kGreg);
  cfg.rpo_blocks[0].rtl_insns[16].has_explicit_call_fusage = true;

  const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_mips1, 72);
  ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 30u);
  // Insn 6 must be demoted to `$3 v1` so `local_alloc` cannot assign `$2 v0`.
  EXPECT_NE(lifted.rpo_blocks[0].instructions[6].find("(set (reg:SI 3 v1)"), std::string::npos)
      << lifted.FormatSummary();
  // Both post-call `$2 v0` consumers (insns 19 and 27) must stay lifted and
  // share the same coalesced pseudo ID, keeping insn 28 free of a self-setting
  // hard-reg `REG_DEAD (reg:SI 2 v0)`.
  auto pn19 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[19]);
  auto pn27 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[27]);
  ASSERT_TRUE(pn19.ok() && pn27.ok());
  ASSERT_TRUE(pn19->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
  ASSERT_TRUE(pn27->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
  EXPECT_EQ(pn19->pattern.SetDest().RegNo(), pn27->pattern.SetDest().RegNo())
      << lifted.FormatSummary();
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[28].find("REG_DEAD (reg:SI 2 v0)"), std::string::npos)
      << lifted.FormatSummary();
  const RightInverseResult alter_res = verifier_.VerifyAlterRegRightInverse(cfg);
  EXPECT_TRUE(alter_res.matches) << alter_res.diff_detail;
}

TEST_F(InvertAlterRegTest, ReordersAllocatedGlobalPseudosForEqualPriorityAllocnoTies) {
  // Mirrors `global.c:384-397` (`reg_allocno[i] = max_allocno++`),
  // `global.c:586-608` (`allocno_compare`: `if (pri2 - pri1) return pri2 - pri1;
  // return *v1 - *v2;`), and `global.c:1005-1155` (`find_reg` ascending scan):
  // when two overlapping global webs have identical `(n_refs, live_length,
  // size)` priority, with the earlier-born web in `$6 a2` and the later-born
  // web in `$3 v1` while `$2, $4, $5` are occupied, ascending pseudo IDs
  // tie-break to `$3 v1` for the earlier web and `$6 a2` for the later web.
  // `TryReorderAllocatedPseudosForGlobalAllocTies` must permute the allocated
  // pseudos' IDs (`p_v1 < p_a2`) so `global_alloc` matches both without
  // demoting either pseudo.
  const CompilationProfile o2_mips1{2, {"-O2", "-mips1"}, {}};
  hooks_.ApplyCompilationProfile(o2_mips1);
  regclass_init();

  RtlControlFlowGraph raw;
  raw.pass = RtlPassKind::kGreg;
  raw.sideband.frame_pointer_needed = true;
  raw.sideband.frame_size_bytes = 32;
  raw.sideband.outgoing_args_size = 16;
  raw.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
  raw.rpo_blocks.push_back(RtlBasicBlock{
      .id = 0,
      .instructions =
          {
              // 0: copy base pointer `$2 v0`, keeping `$4 a0` and `$5 a1` live across insns 1..6.
              "(set (reg:SI 2 v0) (reg:SI 4 a0))",
              // 1..6: earlier overlapping load `$6 a2`, later overlapping load `$3 v1`,
              // both feeding call-crossing spilled pseudos (`fp+20`, `fp+28`) with
              // identical `live_length` and `n_refs = 2`.
              "(set (reg:SI 6 a2) (mem/u:SI (plus:SI (reg:SI 2 v0) (const_int 20)))) "
              "(expr_list:REG_EQUIV (mem/u:SI (plus:SI (reg:SI 2 v0) (const_int 20))) (nil))",
              "(set (reg:SI 3 v1) (mem/u:SI (plus:SI (reg:SI 2 v0) (const_int 16)))) "
              "(expr_list:REG_EQUIV (mem/u:SI (plus:SI (reg:SI 2 v0) (const_int 16))) (nil))",
              "(set (reg:SI 6 a2) (plus:SI (reg:SI 6 a2) (const_int -17))) "
              "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))",
              "(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 20))) (reg:SI 6 a2))",
              "(set (reg:SI 3 v1) (xor:SI (reg:SI 3 v1) (const_int 13))) "
              "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
              "(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 28))) (reg:SI 3 v1))",
              // 7..16: consume `$2, $4, $5` after insns 1..6 and occupy `s0..s7` across the call.
              "(set (reg:SI 16 s0) (plus:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
              "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
              "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 2 v0))) "
              "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
              "(set (reg:SI 17 s1) (mem/u:SI (symbol_ref:SI (\"g1\"))))",
              "(set (reg:SI 18 s2) (mem/u:SI (symbol_ref:SI (\"g2\"))))",
              "(set (reg:SI 19 s3) (mem/u:SI (symbol_ref:SI (\"g3\"))))",
              "(set (reg:SI 20 s4) (mem/u:SI (symbol_ref:SI (\"g4\"))))",
              "(set (reg:SI 21 s5) (mem/u:SI (symbol_ref:SI (\"g5\"))))",
              "(set (reg:SI 22 s6) (mem/u:SI (symbol_ref:SI (\"g6\"))))",
              "(set (reg:SI 23 s7) (mem/u:SI (symbol_ref:SI (\"g7\"))))",
              "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
              "(const_int 16))) (clobber (reg:SI 31 ra)) ] )",
              "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 2 v0))) "
              "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
              "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 17 s1))) "
              "(expr_list:REG_DEAD (reg:SI 17 s1) (nil))",
              "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 18 s2))) "
              "(expr_list:REG_DEAD (reg:SI 18 s2) (nil))",
              "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 19 s3))) "
              "(expr_list:REG_DEAD (reg:SI 19 s3) (nil))",
              "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 20 s4))) "
              "(expr_list:REG_DEAD (reg:SI 20 s4) (nil))",
              "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 21 s5))) "
              "(expr_list:REG_DEAD (reg:SI 21 s5) (nil))",
              "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 22 s6))) "
              "(expr_list:REG_DEAD (reg:SI 22 s6) (nil))",
              "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 23 s7))) "
              "(expr_list:REG_DEAD (reg:SI 23 s7) (nil))",
              // 25..29: reload both spilled pseudos and return.
              "(set (reg:SI 7 a3) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 20))))",
              "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 28))))",
              "(set (reg:SI 2 v0) (xor:SI (reg:SI 7 a3) (reg:SI 8 t0))) "
              "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 20))) "
              "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 28))) (nil)))",
              "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 2 v0))) "
              "(expr_list:REG_DEAD (reg:SI 16 s0) (expr_list:REG_DEAD (reg:SI 2 v0) (nil)))",
              "(use (reg/i:SI 2 v0))",
          },
  });
  SyncAllBlocks(&raw);
  raw.rpo_blocks[0].rtl_insns[16].has_explicit_call_fusage = true;
  ctx_.MaterializeFromCfg(raw);
  RtlControlFlowGraph cfg = ctx_.DematerializeToCfg(ctx_.GetInsns(), RtlPassKind::kGreg);
  cfg.rpo_blocks[0].rtl_insns[16].has_explicit_call_fusage = true;

  const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_mips1, 72);
  ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 30u);
  auto pn1 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[1]);
  auto pn2 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[2]);
  ASSERT_TRUE(pn1.ok() && pn2.ok());
  ASSERT_TRUE(pn1->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
  ASSERT_TRUE(pn2->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
  EXPECT_LT(pn2->pattern.SetDest().RegNo(), pn1->pattern.SetDest().RegNo())
      << "Expected equal-priority `$3 v1` pseudo to sort before `$6 a2` pseudo:\n"
      << lifted.FormatSummary();
  const RightInverseResult alter_res = verifier_.VerifyAlterRegRightInverse(cfg);
  EXPECT_TRUE(alter_res.matches) << alter_res.diff_detail;
}

TEST_F(InvertAlterRegTest,
       FindProvenReloadSpillSlotsExcludesRegEquivStackSlotsPositiveAndNegative) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips2"}, {}};

  // Mirrors `local-alloc.c:990-1055`: a top-of-frame stack slot referenced by a
  // `REG_EQUIV` note predates `reload1.c:658` (`alter_reg`) and must NOT be
  // treated by `FindProvenReloadSpillSlots` as a reload spill slot.
  auto build_cfg = [](bool add_reg_equiv) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_size_bytes = 16;  // [sp+16..sp+32): [sp+20] caller-save, [sp+28] slot
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SF 34 $f2) (plus:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))",
                "(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SF 34 $f2))",
                "(parallel[ (set (reg:SF 32 $f0) "
                "(call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 16))) "
                "(clobber (reg:SI 31 ra)) ] )",
                "(set (reg:SF 34 $f2) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 20))))",
                add_reg_equiv
                    ? "(set (reg:SF 34 $f2) (mult:SF (reg:SF 32 $f0) (reg:SF 34 $f2))) "
                      "(expr_list:REG_EQUIV (mem:SF (plus:SI (reg:SI 29 sp) (const_int 28))) (nil))"
                    : "(set (reg:SF 34 $f2) (mult:SF (reg:SF 32 $f0) (reg:SF 34 $f2)))",
                "(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SF 34 $f2))",
                "(set (reg:SF 34 $f2) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 28))))",
                "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 34 $f2)))",
                "(use (reg/i:SF 32 $f0))",
            },
    });
    SyncAllBlocks(&cfg);
    return cfg;
  };

  // Positive: `REG_EQUIV (mem:SF (+ sp 28))` invalidates `[sp+28]` as a spill
  // slot, so the load destination stays a lifted pseudo instead of being demoted.
  {
    const RtlControlFlowGraph lifted =
        InvertAlterReg(build_cfg(/*add_reg_equiv=*/true), o2_prof, 72);
    auto load_pn = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[6]);
    ASSERT_TRUE(load_pn.ok());
    EXPECT_TRUE(load_pn->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
  }

  // Negative control: without `REG_EQUIV`, `[sp+28]` is a proven reload spill
  // slot and the deathless input-reload scratch `$f2` is demoted to hard reg 34.
  {
    const RtlControlFlowGraph lifted =
        InvertAlterReg(build_cfg(/*add_reg_equiv=*/false), o2_prof, 72);
    auto load_pn = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[6]);
    ASSERT_TRUE(load_pn.ok());
    EXPECT_TRUE(load_pn->pattern.SetDest().IsHardReg()) << lifted.FormatSummary();
    EXPECT_EQ(load_pn->pattern.SetDest().RegNo(), 34) << lifted.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest, CoalescesDisjointBlockCalleeSavedGlobalWithCallCrossingLocal) {
  // Mirrors `global.c:384-448, 927-988` and `local-alloc.c:2106`:
  // - Positive (`use_s0_in_b0_b2 = true`): a multi-block non-call-crossing web
  //   in `{B0, B2}` uses callee-saved `$s0` (`16`) and a disjoint single-block
  //   call-crossing web in `{B3}` also uses `$s0` (`16`). Left separate,
  //   `global_alloc` gives `{B0, B2}` caller-saved `$t0`/`$v0`; Phase C of
  //   `CoalesceDisjointSameHardRegPseudosWithModel` merges them into one pseudo
  //   crossing `B3`'s call so live GCC `kBlockAlloc` + `kGlobalAlloc` allocates
  //   `$s0` (`16`).
  // - Negative (`use_s0_in_b0_b2 = false`): when `{B0, B2}` uses caller-saved
  //   `$t0` (`8`) while `{B3}` uses `$s0` (`16`), the two webs stay distinct.
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000"}, {}};
  hooks_.ApplyCompilationProfile(o2_prof);

  auto make_cfg = [&](bool use_s0_in_b0_b2) {
    const std::string g_reg = use_s0_in_b0_b2 ? "(reg:SI 16 s0)" : "(reg:SI 8 t0)";
    RtlControlFlowGraph raw;
    raw.pass = RtlPassKind::kGreg;
    raw.sideband.frame_size_bytes = 24;
    raw.sideband.outgoing_args_size = 16;
    raw.sideband.saved_gpr_regnos = {16, 31};
    raw.rpo_blocks = {
        RtlBasicBlock{
            .id = 0,
            .instructions =
                {
                    "(set " + g_reg + " (const_int 0))",
                    "(set (reg:SI 2 v0) (lt:SI (reg:SI 5 a1) (const_int 100)))",
                    "(set (pc) (if_then_else (ne:SI (reg:SI 2 v0) (const_int 0)) "
                    "(label_ref L2) (pc))) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                },
            .successors = {2, 1},
        },
        RtlBasicBlock{
            .id = 1,
            .instructions = {"(set (reg:SI 5 a1) (const_int 100))"},
            .successors = {2},
        },
        RtlBasicBlock{
            .id = 2,
            .instructions =
                {
                    "(set (reg:SI 2 v0) (lt:SI " + g_reg +
                        " (reg:SI 5 a1))) "
                        "(expr_list:REG_DEAD " +
                        g_reg + " (nil))",
                    "(set (pc) (if_then_else (eq:SI (reg:SI 2 v0) (const_int 0)) "
                    "(label_ref L4) (pc))) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                },
            .successors = {4, 3},
            .has_label = true,
        },
        RtlBasicBlock{
            .id = 3,
            .instructions =
                {
                    "(set (mem:SI (reg:SI 4 a0)) (reg:SI 5 a1)) "
                    "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
                },
            .successors = {4},
        },
        RtlBasicBlock{
            .id = 4,
            .instructions =
                {
                    "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee1\"))) "
                    "(const_int 16))) (clobber (reg:SI 31 ra)) ] )",
                    "(set (reg:SI 16 s0) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                    "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee2\"))) "
                    "(const_int 16))) (clobber (reg:SI 31 ra)) ] )",
                    "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 2 v0))) "
                    "(expr_list:REG_DEAD (reg:SI 16 s0) (expr_list:REG_DEAD (reg:SI 2 v0) (nil)))",
                    "(use (reg/i:SI 2 v0))",
                },
            .has_label = true,
        },
    };
    SyncAllBlocks(&raw);
    raw.rpo_blocks[4].rtl_insns[0].has_explicit_call_fusage = true;
    raw.rpo_blocks[4].rtl_insns[2].has_explicit_call_fusage = true;
    regclass_init();
    ctx_.MaterializeFromCfg(raw);
    RtlControlFlowGraph cfg = ctx_.DematerializeToCfg(ctx_.GetInsns(), RtlPassKind::kGreg);
    cfg.rpo_blocks[4].rtl_insns[0].has_explicit_call_fusage = true;
    cfg.rpo_blocks[4].rtl_insns[2].has_explicit_call_fusage = true;
    return cfg;
  };

  // Positive: `{B0, B2}` `$s0` coalesces with disjoint `{B4}` call-crossing `$s0`.
  {
    const RtlControlFlowGraph cfg = make_cfg(/*use_s0_in_b0_b2=*/true);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    auto b0_pn = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[0]);
    auto b4_pn = ParsePatternAndNotes(lifted.rpo_blocks[4].instructions[1]);
    ASSERT_TRUE(b0_pn.ok() && b4_pn.ok());
    ASSERT_TRUE(b0_pn->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
    ASSERT_TRUE(b4_pn->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
    const int p_shared = b0_pn->pattern.SetDest().RegNo();
    EXPECT_EQ(b4_pn->pattern.SetDest().RegNo(), p_shared)
        << "Expected disjoint-block global $s0 and call-crossing local $s0 to coalesce:\n"
        << lifted.FormatSummary();

    const RightInverseResult alter_res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(alter_res.matches) << alter_res.diff_detail;

    RtlControlFlowGraph pre_lreg = lifted;
    pre_lreg.pass = RtlPassKind::kLreg;
    pre_lreg.sideband.reg_renumber.clear();
    const SubfunctionBoundarySnapshot bsnap = hooks_.ExecuteSubfunctionBoundary(
        SubfunctionId::kBlockAlloc, pre_lreg, {}, o2_prof.optimize_level, o2_prof.c_flags,
        o2_prof.gp_symbol_sizes);
    const SubfunctionBoundarySnapshot gsnap = hooks_.ExecuteSubfunctionBoundary(
        SubfunctionId::kGlobalAlloc, bsnap.post_state, {}, o2_prof.optimize_level, o2_prof.c_flags,
        o2_prof.gp_symbol_sizes);
    ASSERT_TRUE(gsnap.post_state.sideband.reg_renumber.contains(p_shared));
    EXPECT_EQ(gsnap.post_state.sideband.reg_renumber.at(p_shared), 16);
  }

  // Negative: `{B0, B2}` `$t0` stays distinct from `{B4}` `$s0`.
  {
    const RtlControlFlowGraph cfg = make_cfg(/*use_s0_in_b0_b2=*/false);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    auto b0_pn = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[0]);
    auto b4_pn = ParsePatternAndNotes(lifted.rpo_blocks[4].instructions[1]);
    ASSERT_TRUE(b0_pn.ok() && b4_pn.ok());
    ASSERT_TRUE(b0_pn->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
    ASSERT_TRUE(b4_pn->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
    EXPECT_NE(b0_pn->pattern.SetDest().RegNo(), b4_pn->pattern.SetDest().RegNo())
        << lifted.FormatSummary();
    const RightInverseResult alter_res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(alter_res.matches) << alter_res.diff_detail;
  }
}

TEST_F(InvertAlterRegTest, NestedSpilledPointerMemInsideRegEquivAddressDoesNotInvalidateSpillSlot) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}, {}};

  // Mirrors `reload1.c:2331-2358` (`alter_reg`), `reload1.c:2689-2707` (`eliminate_regs`),
  // `reload1.c:3380-3381` (`eliminate_regs_in_insn`), and `local-alloc.c:990-1055`:
  // - Positive (`nested_in_addr == true`): `(expr_list:REG_EQUIV (mem:SI (mem:SI [sp+20])))`
  //   references a spilled pointer slot inside the address of an outer `REG_EQUIV (mem ...)` and
  //   must NOT invalidate `[sp+20]` as a pre-reload local; the reload scratch `$v1` stays physical.
  // - Negative (`nested_in_addr == false`): a top-level `(expr_list:REG_EQUIV (mem:SI [sp+20]))`
  //   proves `[sp+20]` predated `alter_reg`, invalidating it as a spill slot so `$v1` is lifted.
  auto make_cfg = [&](bool nested_in_addr) {
    RtlControlFlowGraph raw;
    raw.pass = RtlPassKind::kGreg;
    raw.sideband.frame_pointer_needed = false;
    raw.sideband.outgoing_args_size = 16;
    raw.sideband.frame_size_bytes = 8;
    const std::string equiv_note =
        nested_in_addr
            ? " (expr_list:REG_DEAD (reg:SI 3 v1) (expr_list:REG_EQUIV (mem:SI (mem:SI (plus:SI "
              "(reg:SI 29 sp) (const_int 20)))) (nil)))"
            : " (expr_list:REG_DEAD (reg:SI 3 v1) (expr_list:REG_EQUIV (mem:SI (plus:SI (reg:SI "
              "29 sp) (const_int 20))) (nil)))";
    raw.rpo_blocks = {
        RtlBasicBlock{
            .id = 0,
            .instructions =
                {
                    "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 4 a0)) "
                    "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                    "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"_setjmp\"))) "
                    "(const_int 16))) (clobber (reg:SI 31 ra)) ] )",
                    "(set (reg:SI 3 v1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))",
                    "(set (reg:SI 16 s0) (mem:SI (reg:SI 3 v1)))" + equiv_note,
                    "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 2 v0))) "
                    "(expr_list:REG_DEAD (reg:SI 16 s0) (expr_list:REG_DEAD (reg:SI 2 v0) (nil)))",
                    "(use (reg/i:SI 2 v0))",
                },
        },
    };
    SyncAllBlocks(&raw);
    raw.rpo_blocks[0].rtl_insns[1].has_explicit_call_fusage = true;
    hooks_.ApplyCompilationProfile(o2_prof);
    regclass_init();
    ctx_.MaterializeFromCfg(raw);
    RtlControlFlowGraph cfg = ctx_.DematerializeToCfg(ctx_.GetInsns(), RtlPassKind::kGreg);
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_size_bytes = 8;
    cfg.rpo_blocks[0].rtl_insns[1].has_explicit_call_fusage = true;
    return cfg;
  };

  {
    const RtlControlFlowGraph cfg = make_cfg(/*nested_in_addr=*/true);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    auto pn = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[2]);
    ASSERT_TRUE(pn.ok()) << lifted.FormatSummary();
    EXPECT_TRUE(pn->pattern.SetDest().IsHardReg()) << lifted.FormatSummary();
    EXPECT_EQ(pn->pattern.SetDest().RegNo(), 3) << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
  {
    const RtlControlFlowGraph cfg = make_cfg(/*nested_in_addr=*/false);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    auto pn = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[2]);
    ASSERT_TRUE(pn.ok()) << lifted.FormatSummary();
    EXPECT_TRUE(pn->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST_F(InvertAlterRegTest, SharedMdGprInputAndSpilledOutputScratch) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2"}};
  auto make_cfg = [&](bool shared_spilled_out) {
    ctx_.BeginFunction(shared_spilled_out ? "md_shared_spill_pos" : "md_shared_spill_neg");
    RtlControlFlowGraph raw;
    raw.pass = RtlPassKind::kGreg;
    raw.sideband.frame_pointer_needed = true;
    raw.sideband.frame_size_bytes = 8;
    raw.sideband.outgoing_args_size = 16;
    raw.sideband.basic_block_live_at_start[0] = {4, 5, 29, 30, 31};
    std::vector<std::string> insns = {
        "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )",
        "(set (reg:SI 8 t0) (reg:SI 65 lo))",
        "(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (const_int 7))) "
        "(expr_list:REG_DEAD (reg:SI 65 lo) (nil))",
    };
    if (shared_spilled_out) {
      // Positive (`reload1.c:4903, 5641`): `t0` (`def_count == 2`) is shared
      // between the `MD_REGS -> GR_REGS` input reload and the following spill
      // store to `[fp+16]`. Both `.pattern` and `REG_DEAD` on insn 3 must keep
      // hard reg `8 t0` while insn 0 promotes `65 lo` to a pseudo.
      insns.push_back(
          "(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 16))) (reg:SI 8 t0)) "
          "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
      insns.push_back("(set (reg/i:SI 2 v0) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 16))))");
    } else {
      // Negative: `t0` still has `def_count == 2`, but its second def flows
      // into a plain register move instead of a spilled `MEM` store, so `lo`
      // must NOT be promoted via `shared_output_store_idx`.
      insns.push_back(
          "(set (reg/i:SI 2 v0) (reg:SI 8 t0)) (expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    }
    insns.push_back("(use (reg/i:SI 2 v0))");
    raw.rpo_blocks = {RtlBasicBlock{.id = 0, .instructions = std::move(insns)}};
    SyncAllBlocks(&raw);
    hooks_.ApplyCompilationProfile(o2_prof);
    regclass_init();
    ctx_.MaterializeFromCfg(raw);
    RtlControlFlowGraph cfg = ctx_.DematerializeToCfg(ctx_.GetInsns(), RtlPassKind::kGreg);
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.outgoing_args_size = 16;
    return cfg;
  };

  for (bool shared_spilled_out : {true, false}) {
    const RtlControlFlowGraph cfg = make_cfg(shared_spilled_out);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    auto pn0 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[0]);
    auto pn3 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[3]);
    ASSERT_TRUE(pn0.ok() && pn3.ok()) << lifted.FormatSummary();
    const RtlExpr& prod_dst = pn0->pattern.children[0].SetDest();
    if (shared_spilled_out) {
      ASSERT_TRUE(prod_dst.IsPseudoReg()) << lifted.FormatSummary();
      const auto ren_it = lifted.sideband.reg_renumber.find(prod_dst.RegNo());
      ASSERT_NE(ren_it, lifted.sideband.reg_renumber.end()) << lifted.FormatSummary();
      EXPECT_EQ(ren_it->second, 65) << lifted.FormatSummary();
      // Insn 3 (`shared_output_store_idx`) must keep hard reg `8 t0` in BOTH
      // `.pattern` and `REG_DEAD` (not a dangling promoted `lo` pseudo).
      EXPECT_TRUE(pn3->pattern.SetSrc().IsHardReg()) << lifted.FormatSummary();
      EXPECT_EQ(pn3->pattern.SetSrc().RegNo(), 8) << lifted.FormatSummary();
      bool saw_hard_t0_dead = false;
      for (const RtlRegNote& note : pn3->reg_notes) {
        if (note.kind == RtlMachineMode::kRegDead && note.datum.IsHardReg() &&
            note.datum.RegNo() == 8) {
          saw_hard_t0_dead = true;
        }
        EXPECT_FALSE(note.datum.IsPseudoReg() && note.datum.RegNo() == prod_dst.RegNo())
            << lifted.FormatSummary();
      }
      EXPECT_TRUE(saw_hard_t0_dead) << lifted.FormatSummary();
    } else {
      EXPECT_TRUE(prod_dst.IsHardReg()) << lifted.FormatSummary();
      EXPECT_EQ(prod_dst.RegNo(), 65) << lifted.FormatSummary();
    }
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << "shared_spilled_out=" << shared_spilled_out << ":\n"
                             << res.diff_detail;
  }
}

TEST_F(InvertAlterRegTest, OptimizedLeadingUninitializedScopeUseUnification) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2"}};
  auto run_case = [&](bool has_prior_def) {
    ctx_.BeginFunction(has_prior_def ? "opt_scope_use_neg" : "opt_scope_use_pos");
    RtlControlFlowGraph raw;
    raw.pass = RtlPassKind::kGreg;
    raw.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    std::vector<std::string> insns;
    if (has_prior_def) {
      insns.push_back(
          "(set (reg:SI 16 s0) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    }
    insns.push_back("(use (reg:SI 16 s0))");
    insns.push_back(
        "(set (reg:SI 16 s0) (plus:SI (reg:SI 4 a0) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    insns.push_back(
        "(set (reg/i:SI 2 v0) (reg:SI 16 s0)) (expr_list:REG_DEAD (reg:SI 16 s0) (nil))");
    insns.push_back("(use (reg/i:SI 2 v0))");
    raw.rpo_blocks = {RtlBasicBlock{.id = 0, .instructions = std::move(insns)}};
    SyncAllBlocks(&raw);
    hooks_.ApplyCompilationProfile(o2_prof);
    regclass_init();
    ctx_.MaterializeFromCfg(raw);
    RtlControlFlowGraph cfg = ctx_.DematerializeToCfg(ctx_.GetInsns(), RtlPassKind::kGreg);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    const size_t use_idx = has_prior_def ? 1u : 0u;
    const size_t def_idx = has_prior_def ? 2u : 1u;
    auto pn_use = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[use_idx]);
    auto pn_def = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[def_idx]);
    ASSERT_TRUE(pn_use.ok() && pn_def.ok()) << lifted.FormatSummary();
    if (!has_prior_def) {
      // Positive: leading uninitialized `(use (reg:SI 16 s0))` unifies with
      // the following pseudo def (`stmt.c:3498-3499`, `regclass.c:736-739`).
      EXPECT_TRUE(pn_use->pattern.children[0].IsPseudoReg()) << lifted.FormatSummary();
      EXPECT_EQ(pn_use->pattern.children[0].RegNo(), pn_def->pattern.SetDest().RegNo())
          << lifted.FormatSummary();
    } else {
      // Negative: when `s0` already has an explicit prior def before `(use)`,
      // `(use (reg:SI 16 s0))` is NOT unified as an uninitialized scope-start
      // pseudo def (it stays bound to the prior def's hard register).
      EXPECT_TRUE(pn_use->pattern.children[0].IsHardReg()) << lifted.FormatSummary();
    }
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << "has_prior_def=" << has_prior_def << ":\n" << res.diff_detail;
  };
  run_case(/*has_prior_def=*/false);
  run_case(/*has_prior_def=*/true);
}

TEST_F(InvertAlterRegTest, CompactAndRefreshPreAlterSidebandReservesGapForNonPrologueSpillStore) {
  auto run_case = [&](int opt_level, bool prologue_saved_src) {
    const CompilationProfile prof{
        .optimize_level = opt_level,
        .c_flags = {opt_level == 0 ? "-O0" : "-O2"},
    };
    ctx_.BeginFunction(prologue_saved_src ? "spill_gap_prologue" : "spill_gap_non_prologue");
    RtlControlFlowGraph raw;
    raw.pass = RtlPassKind::kGreg;
    raw.sideband.basic_block_live_at_start[0] = {4, 5, 6, 29, 31};
    // Pin incoming `(reg:SI 4 a0)` via a stack spill store `[sp+20]` (inside
    // local spill frame `[16..24)`) between two overlapping local pseudos
    // (`$v0` then `$v1`). When `prologue_saved_src` is true, `4` is listed in
    // `saved_gpr_regnos` so B0 treats the store as a prologue save instead of a
    // spilled pseudo store.
    std::vector<std::string> insns = {
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1)))",
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 4 a0)) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(set (reg:SI 3 v1) (plus:SI (reg:SI 5 a1) (const_int 3)))",
        "(set (mem:SI (reg:SI 6 a2)) (reg:SI 2 v0)) "
        "(expr_list:REG_DEAD (reg:SI 6 a2) (expr_list:REG_DEAD (reg:SI 2 v0) (nil)))",
        "(set (mem:SI (reg:SI 5 a1)) (reg:SI 3 v1)) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (expr_list:REG_DEAD (reg:SI 3 v1) (nil)))",
        "(set (reg/i:SI 2 v0) (const_int 0))",
        "(use (reg/i:SI 2 v0))",
    };
    raw.rpo_blocks = {RtlBasicBlock{.id = 0, .instructions = std::move(insns)}};
    SyncAllBlocks(&raw);
    hooks_.ApplyCompilationProfile(prof);
    regclass_init();
    ctx_.MaterializeFromCfg(raw);
    RtlControlFlowGraph cfg = ctx_.DematerializeToCfg(ctx_.GetInsns(), RtlPassKind::kGreg);
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.outgoing_args_size = 16;
    if (prologue_saved_src) {
      cfg.sideband.saved_gpr_regnos.push_back(4);
    }
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, prof, 72);
    auto pn0 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[0]);
    auto pn2 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[2]);
    ASSERT_TRUE(pn0.ok() && pn2.ok()) << lifted.FormatSummary();
    ASSERT_TRUE(pn0->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
    ASSERT_TRUE(pn2->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
    const int p0 = pn0->pattern.SetDest().RegNo();
    const int p1 = pn2->pattern.SetDest().RegNo();
    if (opt_level > 0 && !prologue_saved_src) {
      // Positive: `-O2` non-prologue pinned stack spill store reserves gap
      // regno `p0 + 1` (`73`) between `p0` (`72`) and `p1` (`74`).
      EXPECT_EQ(p0, 72) << lifted.FormatSummary();
      EXPECT_EQ(p1, 74) << lifted.FormatSummary();
      EXPECT_FALSE(lifted.sideband.reg_renumber.contains(73)) << lifted.FormatSummary();
    } else {
      // Negative: `-O0` or B0 prologue callee-save store reserves zero gaps.
      EXPECT_EQ(p0, 72) << lifted.FormatSummary();
      EXPECT_EQ(p1, 73) << lifted.FormatSummary();
    }
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << "opt=" << opt_level << " prologue_saved_src=" << prologue_saved_src
                             << ":\n"
                             << res.diff_detail;
  };
  run_case(/*opt_level=*/2, /*prologue_saved_src=*/false);
  run_case(/*opt_level=*/2, /*prologue_saved_src=*/true);
  run_case(/*opt_level=*/0, /*prologue_saved_src=*/false);
}

TEST_F(InvertAlterRegTest, UnifyCombineBlockHeadDeadUseWebsPositiveAndNegative) {
  // Mirrors `combine.c:10831-10846`: a dead `(use (reg:SI 8 t0)) (REG_DEAD 8)`
  // at the head of a non-entry block with no reaching def of `$8` must unify
  // with the subsequent `$8` def in that block (positive), while a block with a
  // real reaching def from `B0` keeps the dead `(use)` bound to `B0`'s web
  // instead of unifying with `B1`'s new def (negative).
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1"}};
  auto run_case = [&](bool has_reaching_def_from_b0) {
    ctx_.BeginFunction(has_reaching_def_from_b0 ? "combine_use_neg" : "combine_use_pos");
    RtlControlFlowGraph raw;
    raw.pass = RtlPassKind::kGreg;
    raw.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1, 2};
    if (has_reaching_def_from_b0) {
      b0.instructions = {
          "(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1)))",
          "(set (reg/i:SI 2 v0) (const_int 0))",
          "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L2) (pc)))",
      };
    } else {
      b0.instructions = {
          "(set (reg/i:SI 2 v0) (const_int 0))",
          "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L2) (pc)))",
      };
    }
    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.successors = {2};
    b1.instructions = {
        "(use (reg:SI 8 t0)) (expr_list:REG_DEAD (reg:SI 8 t0) (nil))",
        "(set (reg:SI 8 t0) (plus:SI (reg:SI 5 a1) (const_int 2)))",
        "(set (reg/i:SI 2 v0) (reg:SI 8 t0)) (expr_list:REG_DEAD (reg:SI 8 t0) (nil))",
    };
    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.instructions = {
        "(use (reg/i:SI 2 v0))",
    };
    raw.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    SyncAllBlocks(&raw);
    hooks_.ApplyCompilationProfile(o1_prof);
    regclass_init();
    ctx_.MaterializeFromCfg(raw);
    RtlControlFlowGraph cfg = ctx_.DematerializeToCfg(ctx_.GetInsns(), RtlPassKind::kGreg);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o1_prof, 72);
    ASSERT_EQ(lifted.rpo_blocks.size(), 3u);
    auto pn_use = ParsePatternAndNotes(lifted.rpo_blocks[1].instructions[0]);
    auto pn_def = ParsePatternAndNotes(lifted.rpo_blocks[1].instructions[1]);
    ASSERT_TRUE(pn_use.ok() && pn_def.ok()) << lifted.FormatSummary();
    ASSERT_TRUE(pn_use->pattern.children[0].IsPseudoReg()) << lifted.FormatSummary();
    if (!has_reaching_def_from_b0) {
      ASSERT_TRUE(pn_def->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
      EXPECT_EQ(pn_use->pattern.children[0].RegNo(), pn_def->pattern.SetDest().RegNo())
          << lifted.FormatSummary();
    } else {
      auto pn_b0_def = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[0]);
      ASSERT_TRUE(pn_b0_def.ok() && pn_b0_def->pattern.SetDest().IsPseudoReg())
          << lifted.FormatSummary();
      EXPECT_EQ(pn_use->pattern.children[0].RegNo(), pn_b0_def->pattern.SetDest().RegNo())
          << lifted.FormatSummary();
      EXPECT_TRUE(!pn_def->pattern.SetDest().IsPseudoReg() ||
                  pn_def->pattern.SetDest().RegNo() != pn_use->pattern.children[0].RegNo())
          << lifted.FormatSummary();
    }
  };
  run_case(/*has_reaching_def_from_b0=*/false);
  run_case(/*has_reaching_def_from_b0=*/true);

  // Negative 2: a real call-return `$2` (`kPinnedAbiToken`, non-incoming-arg)
  // reaching B1's block-head `(use (reg:SI 2 v0)) (REG_DEAD 2)` must NOT be
  // treated as uninitialized or unified with B1's subsequent `$2` definition.
  {
    ctx_.BeginFunction("combine_use_call_ret_neg");
    RtlControlFlowGraph raw;
    raw.pass = RtlPassKind::kGreg;
    raw.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.instructions = {
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )",
    };
    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.instructions = {
        "(use (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 5 a1) (const_int 2)))",
        "(set (reg/i:SI 2 v0) (reg:SI 2 v0))",
        "(use (reg/i:SI 2 v0))",
    };
    raw.rpo_blocks = {std::move(b0), std::move(b1)};
    SyncAllBlocks(&raw);
    hooks_.ApplyCompilationProfile(o1_prof);
    regclass_init();
    ctx_.MaterializeFromCfg(raw);
    RtlControlFlowGraph cfg = ctx_.DematerializeToCfg(ctx_.GetInsns(), RtlPassKind::kGreg);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o1_prof, 72);
    ASSERT_EQ(lifted.rpo_blocks.size(), 2u);
    auto pn_use = ParsePatternAndNotes(lifted.rpo_blocks[1].instructions[0]);
    auto pn_def = ParsePatternAndNotes(lifted.rpo_blocks[1].instructions[1]);
    ASSERT_TRUE(pn_use.ok() && pn_def.ok()) << lifted.FormatSummary();
    EXPECT_TRUE(pn_use->pattern.children[0].IsHardReg() ||
                !pn_def->pattern.SetDest().IsPseudoReg() ||
                pn_use->pattern.children[0].RegNo() != pn_def->pattern.SetDest().RegNo())
        << lifted.FormatSummary();
  }
}

TEST(InvertAlterRegUnitTest, PairedLibcallClobberScanStopsAtSubsequentClobberAndNonSubregWrite) {
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mcpu=r4000"}};

  // Positive: first `(clobber (reg:DI 4 a0))` has unwrapped `SImode` writes and
  // is followed by a second `(clobber (reg:DI 4 a0))` owning wrapped `SUBREG`
  // writes (`optabs.c:2488`). The first clobber must NOT steal the second's
  // `SUBREG` scope; the second clobber and its subreg writes must share one
  // `DImode` pseudo distinct from the first clobber's pseudo.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.basic_block_live_at_start[0] = {8, 9, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {10, 11, 12, 13, 29, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(clobber (reg:DI 12 t4)) (insn_list:REG_LIBCALL (nil))");
    b0.AddPatternOnly("(set (reg:SI 12 t4) (reg:SI 8 t0))");
    b0.AddPatternOnly("(set (reg:SI 13 t5) (const_int 0))");
    b0.AddPatternOnly(
        "(set (reg:DI 10 t2) (plus:DI (reg:DI 12 t4) (reg:DI 12 t4))) "
        "(expr_list:REG_DEAD (reg:DI 12 t4) (nil))");
    b0.AddPatternOnly("(clobber (reg:DI 12 t4)) (insn_list:REG_LIBCALL (nil))");
    b0.AddPatternOnly(
        "(set (subreg:SI (reg:DI 12 t4) 1) (reg:SI 9 t1)) "
        "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))");
    b0.AddPatternOnly("(set (subreg:SI (reg:DI 12 t4) 0) (const_int 0))");
    b0.SyncRtlInsnsFromInstructions();
    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    b1.AddPatternOnly(
        "(set (reg/i:DI 2 v0) (plus:DI (reg:DI 10 t2) (reg:DI 12 t4))) "
        "(expr_list:REG_DEAD (reg:DI 10 t2) (expr_list:REG_DEAD (reg:DI 12 t4) (nil)))");
    b1.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o1_prof, 72);
    ASSERT_EQ(lifted.rpo_blocks.size(), 2u);
    auto cl1 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[0]);
    auto cl2 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[4]);
    auto sr1 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[5]);
    auto sr0 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[6]);
    ASSERT_TRUE(cl1.ok() && cl2.ok() && sr1.ok() && sr0.ok()) << lifted.FormatSummary();
    ASSERT_TRUE(cl2->pattern.children[0].IsPseudoReg()) << lifted.FormatSummary();
    ASSERT_EQ(sr1->pattern.SetDest().op, RtlOp::kSubreg) << lifted.FormatSummary();
    ASSERT_EQ(sr0->pattern.SetDest().op, RtlOp::kSubreg) << lifted.FormatSummary();
    EXPECT_EQ(cl2->pattern.children[0].RegNo(), sr1->pattern.SetDest().children[0].RegNo())
        << lifted.FormatSummary();
    EXPECT_EQ(cl2->pattern.children[0].RegNo(), sr0->pattern.SetDest().children[0].RegNo())
        << lifted.FormatSummary();
    EXPECT_NE(cl1->pattern.children[0].RegNo(), cl2->pattern.children[0].RegNo())
        << lifted.FormatSummary();
  }

  // Negative: a single `(clobber (reg:DI 12 t4))` directly owning both wrapped
  // `SUBREG` writes still pairs cleanly onto one `DImode` pseudo.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.basic_block_live_at_start[0] = {9, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {12, 13, 29, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(clobber (reg:DI 12 t4)) (insn_list:REG_LIBCALL (nil))");
    b0.AddPatternOnly(
        "(set (subreg:SI (reg:DI 12 t4) 1) (reg:SI 9 t1)) "
        "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))");
    b0.AddPatternOnly("(set (subreg:SI (reg:DI 12 t4) 0) (const_int 0))");
    b0.SyncRtlInsnsFromInstructions();
    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    b1.AddPatternOnly(
        "(set (reg/i:DI 2 v0) (reg:DI 12 t4)) (expr_list:REG_DEAD (reg:DI 12 t4) (nil))");
    b1.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o1_prof, 72);
    auto cl = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[0]);
    auto sr1 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[1]);
    auto sr0 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[2]);
    ASSERT_TRUE(cl.ok() && sr1.ok() && sr0.ok()) << lifted.FormatSummary();
    ASSERT_TRUE(cl->pattern.children[0].IsPseudoReg()) << lifted.FormatSummary();
    EXPECT_EQ(cl->pattern.children[0].RegNo(), sr1->pattern.SetDest().children[0].RegNo())
        << lifted.FormatSummary();
    EXPECT_EQ(cl->pattern.children[0].RegNo(), sr0->pattern.SetDest().children[0].RegNo())
        << lifted.FormatSummary();
  }
}

TEST(InvertAlterRegUnitTest,
     DiModeSpillBucketNarrowedBigEndianSubregAndInOutScratchPositiveAndNegative) {
  // Mirrors `reload1.c:2309-2420, 2941-2970` (`alter_reg`, `eliminate_regs`
  // `case SUBREG`) and `reload1.c:5733-5751` (`RELOAD_READ_WRITE`): an 8-byte
  // big-endian `DImode` spill bucket (`sp+24`) with narrowed `SImode` subreg
  // accesses (`sp+24`, `sp+28`) validates as a proven `DImode` spill slot,
  // demoting its `RELOAD_READ_WRITE` in-out reload scratch `$v1` (`def=2, use=2`)
  // back to hard reg `(reg:SI 3 v1)` (positive). Without a `DImode` access,
  // two equal-width `SImode` slots in the same 8-byte bucket (`wide_count == 2`)
  // fail `ValidateSpillBucketAccesses` so `$v1` stays lifted to a pseudo (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_case = [&](bool with_dimode_access) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    // Keep `$v0` (2) live across the RMW so `$v1` (3) is the lowest free GPR
    // in `REG_ALLOC_ORDER` (`local-alloc` keeps `$v1` lifted as a pseudo unless
    // `DemoteProvenReloadSpillScratches` explicitly demotes it).
    b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 7)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 4 a0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 5 a1))");
    if (with_dimode_access) {
      b0.AddPatternOnly("(use (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))))");
    }
    // `RELOAD_READ_WRITE` in-out reload on word 1 (`sp+28`) using `$v1` (3).
    b0.AddPatternOnly("(set (reg:SI 3 v1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    b0.AddPatternOnly("(set (reg:SI 3 v1) (xor:SI (reg:SI 3 v1) (const_int 1)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 3 v1))");
    if (with_dimode_access) {
      b0.AddPatternOnly("(set (reg:DI 8 t0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))))");
      b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 9 t1)))");
      b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    } else {
      b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))");
      b0.AddPatternOnly("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
      b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 8 t0)))");
      b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 9 t1)))");
      b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    }
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return InvertAlterReg(cfg, o2_prof, 72);
  };

  // Positive: `$v1` is demoted as a `RELOAD_READ_WRITE` scratch on `sp+28`.
  const RtlControlFlowGraph pos = run_case(/*with_dimode_access=*/true);
  const std::string pos_s = pos.FormatSummary();
  EXPECT_NE(pos_s.find("(set (reg:SI 3 v1) (xor:SI (reg:SI 3 v1) (const_int 1)))"),
            std::string::npos)
      << pos_s;

  // Negative: two equal-width `SImode` slots in `sp+24..31` fail spill-bucket
  // validation so `$v1` is lifted to a pseudo register (`>= 72`), not demoted.
  const RtlControlFlowGraph neg = run_case(/*with_dimode_access=*/false);
  const std::string neg_s = neg.FormatSummary();
  EXPECT_EQ(neg_s.find("(set (reg:SI 3 v1) (xor:SI (reg:SI 3 v1) (const_int 1)))"),
            std::string::npos)
      << neg_s;
  EXPECT_NE(neg_s.find("(xor:SI (reg:SI "), std::string::npos) << neg_s;
}

TEST(InvertAlterRegUnitTest,
     CoalesceDisjointSameHrPseudosForSched1BirthingInsnPositiveAndNegative) {
  // Mirrors `sched.c:2469-2549` (`birthing_insn_p`, `adjust_priority`): because
  // `sched1` schedules each block backwards, `birthing_insn_p` boosts a
  // single-def pseudo (`reg_n_sets == 1`) to `max_priority` so it emits closer
  // to the end of the block (AFTER non-birthing multi-set defs in forward
  // order). When `B0` has `[v0 = a0 + a1; v1 = a2 + 1]` in forward order and
  // `B0`'s `v0` is split from a disjoint `$2 v0` web in `B1`/`B2`, `B0` is
  // unachievable under `kSched1`; `InvertAlterReg` coalesces the disjoint
  // `$2 v0` pseudos so `reg_n_sets >= 2` restores `kSched1` achievability
  // (positive). When `B0` already orders `[v1 = a2 + 1; v0 = a0 + a1]`, `B0`
  // is `kSched1`-achievable and the disjoint `$2 v0` webs stay distinct (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_case = [&](bool v0_before_v1) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 7, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {2, 3, 29, 31};
    cfg.sideband.basic_block_live_at_start[2] = {3, 4, 29, 31};
    cfg.sideband.basic_block_live_at_start[3] = {2, 3, 29, 31};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {2, 1};
    const char* set_v1 =
        "(set (reg:SI 3 v1) (plus:SI (reg:SI 6 a2) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))";
    const char* set_v0 =
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))";
    b0.AddPatternOnly(v0_before_v1 ? set_v0 : set_v1);
    b0.AddPatternOnly(v0_before_v1 ? set_v1 : set_v0);
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 7 a3) (const_int 0)) (label_ref L2) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 7 a3) (nil))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    b1.successors = {3};
    b1.AddPatternOnly(
        "(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (reg:SI 2 v0))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    b1.AddPatternOnly("(set (reg:SI 2 v0) (const_int 11))");
    b1.AddPatternOnly("(set (pc) (label_ref L3))");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0};
    b2.successors = {3};
    b2.AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (const_int 3)))");
    b2.AddPatternOnly(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 7))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b2.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b3;
    b3.id = 3;
    b3.has_label = true;
    b3.predecessors = {1, 2};
    b3.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1))) "
        "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
    b3.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b3.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2), std::move(b3)};
    return InvertAlterReg(cfg, o2_prof, 72);
  };

  // Positive: unachievable `B0` (`v0` before `v1`) coalesces `B0`'s `v0` def
  // with the disjoint `B2` `v0` def into a single pseudo (`reg_n_sets >= 2`).
  {
    const RtlControlFlowGraph pos = run_case(/*v0_before_v1=*/true);
    auto b0_v0 = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[0]);
    auto b2_v0 = ParsePatternAndNotes(pos.rpo_blocks[2].instructions[1]);
    ASSERT_TRUE(b0_v0.ok() && b2_v0.ok()) << pos.FormatSummary();
    ASSERT_TRUE(b0_v0->pattern.SetDest().IsPseudoReg()) << pos.FormatSummary();
    ASSERT_TRUE(b2_v0->pattern.SetDest().IsPseudoReg()) << pos.FormatSummary();
    EXPECT_EQ(b0_v0->pattern.SetDest().RegNo(), b2_v0->pattern.SetDest().RegNo())
        << pos.FormatSummary();
  }

  // Negative: already `kSched1`-achievable `B0` (`v1` before `v0`) does NOT
  // spuriously coalesce the disjoint `B0` and `B2` `$2 v0` webs.
  {
    const RtlControlFlowGraph neg = run_case(/*v0_before_v1=*/false);
    auto b0_v0 = ParsePatternAndNotes(neg.rpo_blocks[0].instructions[1]);
    auto b2_v0 = ParsePatternAndNotes(neg.rpo_blocks[2].instructions[1]);
    ASSERT_TRUE(b0_v0.ok() && b2_v0.ok()) << neg.FormatSummary();
    ASSERT_TRUE(b0_v0->pattern.SetDest().IsPseudoReg()) << neg.FormatSummary();
    ASSERT_TRUE(b2_v0->pattern.SetDest().IsPseudoReg()) << neg.FormatSummary();
    EXPECT_NE(b0_v0->pattern.SetDest().RegNo(), b2_v0->pattern.SetDest().RegNo())
        << neg.FormatSummary();
  }
}

TEST(InvertAlterRegUnitTest,
     CoalesceDisjointSameHrPseudosForSched1SelectsLowestPartnerPseudoDeterministically) {
  // Regression test for deterministic ascending `partner_pseudos` ordering in
  // `TryCoalesceDisjointSameHrPseudosForSched1`: when `B0`'s single-def `$2 v0`
  // pseudo `p` has TWO disjoint qualifying same-`hr` partner webs (`q_low` first
  // defined in `B1`/`B3`->`B4` and `q_high` first defined in `B2`->`B3`), `p`
  // must deterministically coalesce with the lowest partner pseudo `q_low`.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto make_cfg = [](bool v0_before_v1) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 7, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {2, 3, 29, 31};
    cfg.sideband.basic_block_live_at_start[2] = {3, 4, 29, 31};
    cfg.sideband.basic_block_live_at_start[3] = {2, 3, 4, 29, 31};
    cfg.sideband.basic_block_live_at_start[4] = {2, 3, 29, 31};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {2, 1};
    const char* set_v1 =
        "(set (reg:SI 3 v1) (plus:SI (reg:SI 6 a2) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))";
    const char* set_v0 =
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))";
    b0.AddPatternOnly(v0_before_v1 ? set_v0 : set_v1);
    b0.AddPatternOnly(v0_before_v1 ? set_v1 : set_v0);
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 7 a3) (const_int 0)) (label_ref L2) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 7 a3) (nil))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    b1.successors = {4};
    b1.AddPatternOnly(
        "(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (reg:SI 2 v0))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    b1.AddPatternOnly("(set (reg:SI 2 v0) (const_int 11))");
    b1.AddPatternOnly("(set (pc) (label_ref L4))");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0};
    b2.successors = {3};
    b2.AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (const_int 3)))");
    b2.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 7)))");
    b2.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b3;
    b3.id = 3;
    b3.predecessors = {2};
    b3.successors = {4};
    b3.AddPatternOnly(
        "(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (reg:SI 2 v0))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    b3.AddPatternOnly(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 13))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b3.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b4;
    b4.id = 4;
    b4.has_label = true;
    b4.predecessors = {1, 3};
    b4.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1))) "
        "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
    b4.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b4.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2), std::move(b3), std::move(b4)};
    return cfg;
  };

  // Baseline (`v1` before `v0`): verify `q_low` (`B1`/`B3`->`B4`) and `q_high`
  // (`B2`->`B3`) are distinct `$2 v0` pseudos with `q_low < q_high`.
  const RtlControlFlowGraph baseline =
      InvertAlterReg(make_cfg(/*v0_before_v1=*/false), o2_prof, 72);
  auto base_b0 = ParsePatternAndNotes(baseline.rpo_blocks[0].instructions[1]);
  auto base_b1 = ParsePatternAndNotes(baseline.rpo_blocks[1].instructions[1]);
  auto base_b2 = ParsePatternAndNotes(baseline.rpo_blocks[2].instructions[1]);
  ASSERT_TRUE(base_b0.ok() && base_b1.ok() && base_b2.ok()) << baseline.FormatSummary();
  ASSERT_TRUE(base_b0->pattern.SetDest().IsPseudoReg());
  ASSERT_TRUE(base_b1->pattern.SetDest().IsPseudoReg());
  ASSERT_TRUE(base_b2->pattern.SetDest().IsPseudoReg());
  EXPECT_LT(base_b0->pattern.SetDest().RegNo(), base_b1->pattern.SetDest().RegNo())
      << baseline.FormatSummary();
  EXPECT_LT(base_b1->pattern.SetDest().RegNo(), base_b2->pattern.SetDest().RegNo())
      << baseline.FormatSummary();

  // Trigger (`v0` before `v1`): `B0`'s `p` must deterministically coalesce with
  // the lowest partner `q_low` (`B1`/`B3`), leaving `q_high` (`B2`) distinct.
  const RtlControlFlowGraph pos = InvertAlterReg(make_cfg(/*v0_before_v1=*/true), o2_prof, 72);
  auto pos_b0 = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[0]);
  auto pos_b1 = ParsePatternAndNotes(pos.rpo_blocks[1].instructions[1]);
  auto pos_b2 = ParsePatternAndNotes(pos.rpo_blocks[2].instructions[1]);
  ASSERT_TRUE(pos_b0.ok() && pos_b1.ok() && pos_b2.ok()) << pos.FormatSummary();
  ASSERT_TRUE(pos_b0->pattern.SetDest().IsPseudoReg());
  ASSERT_TRUE(pos_b1->pattern.SetDest().IsPseudoReg());
  ASSERT_TRUE(pos_b2->pattern.SetDest().IsPseudoReg());
  EXPECT_EQ(pos_b0->pattern.SetDest().RegNo(), pos_b1->pattern.SetDest().RegNo())
      << pos.FormatSummary();
  EXPECT_NE(pos_b0->pattern.SetDest().RegNo(), pos_b2->pattern.SetDest().RegNo())
      << pos.FormatSummary();
}

TEST_F(InvertAlterRegTest, MultiSetParallelRmwAndMultiWriteDiRotateClobberSpanPositiveAndNegative) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}, {}};

  // 1. `local-alloc.c:1241-1300` + `reload1.c:2309-2326`: multi-SET `divmodsi4`
  //    `PARALLEL` reading `$2 v0` and setting both `$2 v0` (live) and `$3 v1`
  //    (live) without `REG_DEAD $2` unions `$2`'s input and output webs into
  //    one pseudo (positive); with `REG_DEAD $2` present, input and output are
  //    distinct webs (negative).
  auto run_parallel_rmw = [&](bool has_dead_v0) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    const std::string dm_notes =
        has_dead_v0
            ? "(expr_list:REG_DEAD (reg:SI 5 a1) (expr_list:REG_DEAD (reg:SI 2 v0) "
              "(expr_list:REG_UNUSED (reg:SI 66 accum) (expr_list:REG_UNUSED (reg:SI 64 hi) "
              "(expr_list:REG_UNUSED (reg:SI 65 lo) (nil))))))"
            : "(expr_list:REG_DEAD (reg:SI 5 a1) (expr_list:REG_UNUSED (reg:SI 66 accum) "
              "(expr_list:REG_UNUSED (reg:SI 64 hi) (expr_list:REG_UNUSED (reg:SI 65 lo) "
              "(nil)))))";
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0))) "
                "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                "(parallel[ (set (reg:SI 2 v0) (div:SI (reg:SI 5 a1) (reg:SI 2 v0))) "
                "(set (reg:SI 3 v1) (mod:SI (reg:SI 5 a1) (reg:SI 2 v0))) "
                "(clobber (reg:SI 65 lo)) (clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] "
                ") " +
                    dm_notes,
                "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1))) "
                "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
                "(use (reg/i:SI 2 v0))",
            },
    });
    SyncAllBlocks(&cfg);
    return InvertAlterReg(cfg, o2_prof, 72);
  };
  {
    const RtlControlFlowGraph pos = run_parallel_rmw(/*has_dead_v0=*/false);
    auto p0 = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[0]);
    auto p1 = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[1]);
    ASSERT_TRUE(p0.ok() && p1.ok());
    EXPECT_EQ(p0->pattern.SetDest().RegNo(), p1->pattern.children[0].SetDest().RegNo())
        << pos.FormatSummary();
  }
  {
    const RtlControlFlowGraph neg = run_parallel_rmw(/*has_dead_v0=*/true);
    auto p0 = ParsePatternAndNotes(neg.rpo_blocks[0].instructions[0]);
    auto p1 = ParsePatternAndNotes(neg.rpo_blocks[0].instructions[1]);
    ASSERT_TRUE(p0.ok() && p1.ok());
    EXPECT_NE(p0->pattern.SetDest().RegNo(), p1->pattern.children[0].SetDest().RegNo())
        << neg.FormatSummary();
  }

  // 2. `optabs.c:2485-2526`: an unpaired `REG_LIBCALL` `(clobber (reg:DI 2 v0))`
  //    followed by a 4-write `[word0, word0, word1, word1]` `rotldi3` `subreg:SI`
  //    span keeps all 4 subreg writes on the same `DImode` pseudo (positive);
  //    without the `REG_LIBCALL` note, the clobber does not pair the span (negative).
  auto run_rotate_clobber = [&](bool with_libcall_note) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                with_libcall_note ? "(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))"
                                  : "(clobber (reg:DI 2 v0))",
                "(set (subreg:SI (reg:DI 2 v0) 0) (ashift:SI (subreg:SI (reg:DI 4 a0) 0) "
                "(const_int 13)))",
                "(set (subreg:SI (reg:DI 2 v0) 0) (ior:SI (subreg:SI (reg:DI 2 v0) 0) "
                "(reg:SI 6 a2))) (expr_list:REG_DEAD (reg:SI 6 a2) (nil))",
                "(set (subreg:SI (reg:DI 2 v0) 1) (ashift:SI (subreg:SI (reg:DI 4 a0) 1) "
                "(const_int 13)))",
                "(set (subreg:SI (reg:DI 2 v0) 1) (ior:SI (subreg:SI (reg:DI 2 v0) 1) "
                "(reg:SI 7 a3))) (expr_list:REG_DEAD (reg:SI 7 a3) (nil))",
                "(set (reg/i:DI 2 v0) (ior:DI (reg:DI 2 v0) (reg:DI 4 a0))) "
                "(expr_list:REG_DEAD (reg:DI 2 v0) (expr_list:REG_DEAD (reg:DI 4 a0) (nil)))",
                "(use (reg/i:DI 2 v0))",
            },
    });
    SyncAllBlocks(&cfg);
    return InvertAlterReg(cfg, o2_prof, 72);
  };
  {
    const RtlControlFlowGraph pos = run_rotate_clobber(/*with_libcall_note=*/true);
    auto pc = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[0]);
    auto pw0 = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[1]);
    auto pw1 = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[4]);
    ASSERT_TRUE(pc.ok() && pw0.ok() && pw1.ok());
    const int p_clob = pc->pattern.children[0].RegNo();
    EXPECT_GE(p_clob, 72) << pos.FormatSummary();
    EXPECT_EQ(pw0->pattern.SetDest().children[0].RegNo(), p_clob) << pos.FormatSummary();
    EXPECT_EQ(pw1->pattern.SetDest().children[0].RegNo(), p_clob) << pos.FormatSummary();
  }
  {
    const RtlControlFlowGraph neg = run_rotate_clobber(/*with_libcall_note=*/false);
    auto pc = ParsePatternAndNotes(neg.rpo_blocks[0].instructions[0]);
    ASSERT_TRUE(pc.ok());
    EXPECT_EQ(pc->pattern.children[0].RegNo(), 2) << neg.FormatSummary();
  }
}

TEST(InvertAlterRegUnitTest, ParallelClobberOnlyScratchBlockedFromCrossBlockCoalescing) {
  // Mirrors `config/mips/mips.md:386-405` (`adddi3`/`subdi3` `gen_reg_rtx`
  // scratch clobbers): a pseudo whose sole pattern occurrence is `(clobber
  // (reg:M p))` inside a non-call `PARALLEL` (with zero reads/`SET`s) is a
  // dedicated single-insn scratch and must NEVER be coalesced across disjoint
  // blocks with a value-carrying `$a0` web (e.g. a fallthrough reload scratch)
  // even when `global_alloc_model` would score the merge favorably (positive).
  // When `B2`'s `$a0` is instead a genuine value-carrying `SET` + read web,
  // cross-block coalescing remains permitted (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_case = [&](bool clobber_only_b2) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 0;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.basic_block_live_at_start[0] = {5, 6, 7, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {4, 6, 7, 29, 31};
    cfg.sideband.basic_block_live_at_start[2] = {6, 7, 29, 31};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {2, 1};
    b0.AddPatternOnly("(set (reg:SI 4 a0) (plus:SI (reg:SI 5 a1) (const_int 3)))");
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (le:SI (reg:SI 5 a1) (const_int 0)) (label_ref L2) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_out1\"))) (reg:SI 4 a0)) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0, 1};
    // Occupy `$v0/$v1` (`2/3`) across `B2`'s `$a0` (`4`) so `global_alloc`
    // assigns `B0->B1` alone to `$v0` (`2`, mismatching `4`), while merging
    // `B2`'s `$a0` forces `$a0` (`4`, 0 mismatches).
    b2.AddPatternOnly("(set (reg:DI 2 v0) (mem:DI (symbol_ref:SI (\"g_di\"))))");
    if (clobber_only_b2) {
      b2.AddPatternOnly(
          "(parallel[ (set (reg:DI 8 t0) (plus:DI (reg:DI 2 v0) (reg:DI 6 a2))) "
          "(clobber (reg:SI 4 a0)) ] ) "
          "(expr_list:REG_DEAD (reg:DI 6 a2) (expr_list:REG_UNUSED (reg:SI 4 a0) (nil)))");
      b2.AddPatternOnly(
          "(set (mem:DI (symbol_ref:SI (\"g_di_out2\"))) (reg:DI 2 v0)) "
          "(expr_list:REG_DEAD (reg:DI 2 v0) (nil))");
      b2.AddPatternOnly(
          "(set (mem:DI (symbol_ref:SI (\"g_di_out\"))) (reg:DI 8 t0)) "
          "(expr_list:REG_DEAD (reg:DI 8 t0) (nil))");
      b2.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    } else {
      b2.AddPatternOnly("(set (reg:SI 4 a0) (plus:SI (reg:SI 6 a2) (const_int 7)))");
      b2.AddPatternOnly(
          "(set (mem:DI (symbol_ref:SI (\"g_di_out\"))) (reg:DI 2 v0)) "
          "(expr_list:REG_DEAD (reg:DI 2 v0) (nil))");
      b2.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 7 a3))) "
          "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 7 a3) (nil)))");
    }
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    return InvertAlterReg(cfg, o2_prof, 72);
  };

  // Positive: `PARALLEL` `(clobber (reg:SI ...))` in `B2` is lifted as its own
  // pseudo (`>= 72`) and must NOT coalesce with `B0->B1`'s `$a0` web (`>= 72`).
  {
    const RtlControlFlowGraph pos = run_case(/*clobber_only_b2=*/true);
    auto b0_a0 = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[0]);
    auto b2_par = ParsePatternAndNotes(pos.rpo_blocks[2].instructions[1]);
    ASSERT_TRUE(b0_a0.ok() && b2_par.ok()) << pos.FormatSummary();
    ASSERT_EQ(b2_par->pattern.op, RtlOp::kParallel);
    ASSERT_EQ(b2_par->pattern.children.size(), 2u);
    const RtlExpr& clob_reg = b2_par->pattern.children[1].children[0];
    ASSERT_TRUE(b0_a0->pattern.SetDest().IsPseudoReg()) << pos.FormatSummary();
    ASSERT_TRUE(clob_reg.IsPseudoReg()) << pos.FormatSummary();
    EXPECT_NE(clob_reg.RegNo(), b0_a0->pattern.SetDest().RegNo()) << pos.FormatSummary();
  }

  // Negative: when `B2`'s `$a0` is a real `SET` + read web (not clobber-only),
  // `TryCoalesceDisjointBlockGlobalWithLocal` coalesces it with `B0->B1`'s `$a0`.
  {
    const RtlControlFlowGraph neg = run_case(/*clobber_only_b2=*/false);
    auto b0_a0 = ParsePatternAndNotes(neg.rpo_blocks[0].instructions[0]);
    auto b2_a0 = ParsePatternAndNotes(neg.rpo_blocks[2].instructions[1]);
    ASSERT_TRUE(b0_a0.ok() && b2_a0.ok()) << neg.FormatSummary();
    ASSERT_TRUE(b0_a0->pattern.SetDest().IsPseudoReg()) << neg.FormatSummary();
    ASSERT_TRUE(b2_a0->pattern.SetDest().IsPseudoReg()) << neg.FormatSummary();
    EXPECT_EQ(b2_a0->pattern.SetDest().RegNo(), b0_a0->pattern.SetDest().RegNo())
        << neg.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest, StandaloneDeadHardClobberLiftsOnlyWithMatchingRegUnused) {
  CompilationProfile o2_prof;
  o2_prof.optimize_level = 2;
  o2_prof.c_flags = {"-O2", "-G0", "-mips2"};

  auto run_case = [&](bool with_reg_unused) -> RtlControlFlowGraph {
    RtlControlFlowGraph cfg;
    cfg.sideband.frame_pointer_needed = false;
    RtlBasicBlock b0;
    b0.id = 0;
    if (with_reg_unused) {
      b0.AddPatternOnly("(clobber (reg:DI 64 hi)) (expr_list:REG_UNUSED (reg:DI 64 hi) (nil))");
    } else {
      b0.AddPatternOnly("(clobber (reg:DI 64 hi))");
    }
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return InvertAlterReg(cfg, o2_prof, 72);
  };

  // Positive: standalone `(clobber (reg:DI 64 hi))` with matching `REG_UNUSED`
  // lifts to a fresh pseudo allocated to `64` (`HI`).
  {
    const RtlControlFlowGraph pos = run_case(/*with_reg_unused=*/true);
    auto clob = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[0]);
    ASSERT_TRUE(clob.ok()) << pos.FormatSummary();
    ASSERT_EQ(clob->pattern.op, RtlOp::kClobber);
    ASSERT_TRUE(clob->pattern.children[0].IsPseudoReg()) << pos.FormatSummary();
    const int p = clob->pattern.children[0].RegNo();
    ASSERT_TRUE(pos.sideband.reg_renumber.contains(p));
    EXPECT_EQ(pos.sideband.reg_renumber.at(p), 64);
    ASSERT_EQ(clob->reg_notes.size(), 1u);
    EXPECT_EQ(clob->reg_notes[0].kind, RtlMachineMode::kRegUnused);
    EXPECT_EQ(clob->reg_notes[0].datum.RegNo(), p);
  }

  // Negative: without matching `REG_UNUSED`, standalone `(clobber (reg:DI 64 hi))`
  // remains on the physical `64 hi` hard register.
  {
    const RtlControlFlowGraph neg = run_case(/*with_reg_unused=*/false);
    auto clob = ParsePatternAndNotes(neg.rpo_blocks[0].instructions[0]);
    ASSERT_TRUE(clob.ok()) << neg.FormatSummary();
    ASSERT_EQ(clob->pattern.op, RtlOp::kClobber);
    EXPECT_TRUE(clob->pattern.children[0].IsHardReg()) << neg.FormatSummary();
    EXPECT_EQ(clob->pattern.children[0].RegNo(), 64);
  }
}

TEST_F(InvertAlterRegTest, DeathlessBracketedLocalCopyCoalescesIntoOuterPseudo) {
  CompilationProfile o2_prof;
  o2_prof.optimize_level = 2;
  o2_prof.c_flags = {"-O2", "-G0", "-mips2"};

  auto run_case = [&](bool inner_has_reg_dead) -> RtlControlFlowGraph {
    RtlControlFlowGraph cfg;
    cfg.sideband.frame_pointer_needed = false;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly(
        "(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b0.successors = {1};
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.AddPatternOnly("(set (reg:SI 8 t0) (reg:SI 8 t0))");
    b1.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (const_int 5)))");
    if (inner_has_reg_dead) {
      b1.AddPatternOnly(
          "(set (reg:SI 8 t0) (reg:SI 8 t0)) (expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    } else {
      b1.AddPatternOnly("(set (reg:SI 8 t0) (reg:SI 8 t0))");
    }
    b1.AddPatternOnly(
        "(set (pc) (if_then_else (ne:SI (reg:SI 8 t0) (const_int 0)) (label_ref L0) (pc)))");
    b1.successors = {1, 2};
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (reg:SI 8 t0)) (expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    return InvertAlterReg(cfg, o2_prof, 72);
  };

  // Positive: deathless inner pseudo bracketed by self-moves `(set p p2)` /
  // `(set p2 p)` on the same hard reg coalesces back into outer pseudo `p2`.
  {
    const RtlControlFlowGraph pos = run_case(/*inner_has_reg_dead=*/false);
    auto b0_def = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[0]);
    auto copy_in = ParsePatternAndNotes(pos.rpo_blocks[1].instructions[0]);
    auto copy_out = ParsePatternAndNotes(pos.rpo_blocks[1].instructions[2]);
    ASSERT_TRUE(b0_def.ok() && copy_in.ok() && copy_out.ok()) << pos.FormatSummary();
    ASSERT_TRUE(b0_def->pattern.SetDest().IsPseudoReg()) << pos.FormatSummary();
    const int p_outer = b0_def->pattern.SetDest().RegNo();
    EXPECT_EQ(copy_in->pattern.SetDest().RegNo(), p_outer) << pos.FormatSummary();
    EXPECT_EQ(copy_in->pattern.SetSrc().RegNo(), p_outer) << pos.FormatSummary();
    EXPECT_EQ(copy_out->pattern.SetDest().RegNo(), p_outer) << pos.FormatSummary();
    EXPECT_EQ(copy_out->pattern.SetSrc().RegNo(), p_outer) << pos.FormatSummary();
  }

  // Negative 1: when the closing copy carries `REG_DEAD` (inner pseudo is NOT
  // deathless), the inner pseudo remains distinct from `p_outer`.
  {
    const RtlControlFlowGraph neg = run_case(/*inner_has_reg_dead=*/true);
    auto b0_def = ParsePatternAndNotes(neg.rpo_blocks[0].instructions[0]);
    auto copy_in = ParsePatternAndNotes(neg.rpo_blocks[1].instructions[0]);
    ASSERT_TRUE(b0_def.ok() && copy_in.ok()) << neg.FormatSummary();
    ASSERT_TRUE(b0_def->pattern.SetDest().IsPseudoReg()) << neg.FormatSummary();
    EXPECT_NE(copy_in->pattern.SetDest().RegNo(), b0_def->pattern.SetDest().RegNo())
        << neg.FormatSummary();
  }

  // Negative 2 (B4): if deathless inner pseudo `r73` is redefined AFTER the
  // closing `(set r72 r73)` copy (or if outer `r72` appears in a `REG_EQUAL`
  // note strictly between `fi` and `ri`), coalescing `r73 -> r72` would clobber
  // live `r72` and MUST NOT happen.
  for (bool test_redef_after_ri : {true, false}) {
    RtlControlFlowGraph cfg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.max_regno = 74;
    cfg.sideband.reg_renumber[72] = 8;
    cfg.sideband.reg_renumber[73] = 8;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly(
        "(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b0.successors = {1};
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.AddPatternOnly("(set (reg:SI 73) (reg:SI 72))");
    if (test_redef_after_ri) {
      b1.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 73) (const_int 5)))");
      b1.AddPatternOnly("(set (reg:SI 72) (reg:SI 73))");
      b1.AddPatternOnly("(set (reg:SI 73) (const_int 99))");
    } else {
      b1.AddPatternOnly(
          "(set (reg:SI 73) (plus:SI (reg:SI 73) (const_int 5))) "
          "(expr_list:REG_EQUAL (plus:SI (reg:SI 72) (const_int 5)) (nil))");
      b1.AddPatternOnly("(set (reg:SI 72) (reg:SI 73))");
    }
    b1.AddPatternOnly(
        "(set (pc) (if_then_else (ne:SI (reg:SI 72) (const_int 0)) (label_ref L0) (pc)))");
    b1.successors = {1, 2};
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 72)) (expr_list:REG_DEAD (reg:SI 72) (nil))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    const RtlControlFlowGraph res = InvertAlterReg(cfg, o2_prof, 74);
    auto copy_in = ParsePatternAndNotes(res.rpo_blocks[1].instructions[0]);
    ASSERT_TRUE(copy_in.ok()) << res.FormatSummary();
    EXPECT_NE(copy_in->pattern.SetDest().RegNo(), copy_in->pattern.SetSrc().RegNo())
        << "test_redef_after_ri=" << test_redef_after_ri << "\n"
        << res.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest, O0BackEdgeLinearSuidBlocksCallClobberAndUnifiesCleanBackEdge) {
  const CompilationProfile o0_prof{.optimize_level = 0, .c_flags = {"-O0"}};
  auto run_case = [&](bool insert_call_between) -> RtlControlFlowGraph {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.max_regno = 72;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 2 v0) (const_int 1))");
    b0.successors = {1};
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"g_sink\"))) (reg:SI 2 v0))");
    if (insert_call_between) {
      b1.AddPatternOnly(
          "(parallel[ (call (mem:SI (symbol_ref:SI (\"Helper\"))) (const_int 16)) "
          "(clobber (reg:SI 31 ra)) ] )");
    }
    b1.AddPatternOnly("(set (reg:SI 2 v0) (const_int 2))");
    b1.AddPatternOnly(
        "(set (pc) (if_then_else (ne:SI (reg:SI 4 a0) (const_int 0)) "
        "(label_ref L0) (pc)))");
    b1.successors = {1, 2};
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    return InvertAlterReg(cfg, o0_prof, 72);
  };

  // Positive: at `-O0` (`stupid.c:142-239`), a call-used hard reg (`2 v0`)
  // cannot unify across a back-edge `[use_suid, def_suid)` containing a
  // `CALL_INSN`, so the loop-tail def stays a distinct pseudo from `B0`/`B1[0]`.
  {
    const RtlControlFlowGraph res = run_case(/*insert_call_between=*/true);
    auto b0_def = ParsePatternAndNotes(res.rpo_blocks[0].instructions[0]);
    auto b1_use = ParsePatternAndNotes(res.rpo_blocks[1].instructions[0]);
    auto b1_def = ParsePatternAndNotes(res.rpo_blocks[1].instructions[2]);
    ASSERT_TRUE(b0_def.ok() && b1_use.ok() && b1_def.ok()) << res.FormatSummary();
    ASSERT_TRUE(b0_def->pattern.SetDest().IsPseudoReg());
    ASSERT_TRUE(b1_use->pattern.SetSrc().IsPseudoReg());
    ASSERT_TRUE(b1_def->pattern.SetDest().IsPseudoReg());
    EXPECT_EQ(b0_def->pattern.SetDest().RegNo(), b1_use->pattern.SetSrc().RegNo());
    EXPECT_NE(b1_def->pattern.SetDest().RegNo(), b1_use->pattern.SetSrc().RegNo());
  }

  // Negative: without the intervening call, the back-edge def reaches `B1[0]`
  // over a clean linear-SUID span and unifies into the same pseudo web.
  {
    const RtlControlFlowGraph res = run_case(/*insert_call_between=*/false);
    auto b0_def = ParsePatternAndNotes(res.rpo_blocks[0].instructions[0]);
    auto b1_use = ParsePatternAndNotes(res.rpo_blocks[1].instructions[0]);
    auto b1_def = ParsePatternAndNotes(res.rpo_blocks[1].instructions[1]);
    ASSERT_TRUE(b0_def.ok() && b1_use.ok() && b1_def.ok()) << res.FormatSummary();
    ASSERT_TRUE(b0_def->pattern.SetDest().IsPseudoReg());
    ASSERT_TRUE(b1_use->pattern.SetSrc().IsPseudoReg());
    ASSERT_TRUE(b1_def->pattern.SetDest().IsPseudoReg());
    EXPECT_EQ(b0_def->pattern.SetDest().RegNo(), b1_use->pattern.SetSrc().RegNo());
    EXPECT_EQ(b1_def->pattern.SetDest().RegNo(), b1_use->pattern.SetSrc().RegNo());
  }

  // Sole back-edge def (`!has_fwd_same_sig && !has_uninit_entry`, `B0 -> B2 -> B1 -> B3`):
  // when `B2` defines `2 v0` and jumps back to `B1` (`u_suid < call_suid < d_suid`)
  // where `B1` reads `2 v0` before calling `Helper`, `ResolvePendingO0BackEdgeUses`
  // must pin `2 v0` as a physical hard reg rather than splitting it into an
  // uninitialized pseudo + dead pseudo.
  {
    auto run_sole_back_edge = [&](bool insert_call_in_b1) -> RtlControlFlowGraph {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kGreg;
      cfg.sideband.frame_pointer_needed = true;
      cfg.sideband.max_regno = 72;

      RtlBasicBlock b0;
      b0.id = 0;
      b0.AddPatternOnly("(set (pc) (label_ref L2))");
      b0.successors = {2};
      b0.SyncRtlInsnsFromInstructions();

      RtlBasicBlock b1;
      b1.id = 1;
      b1.has_label = true;
      b1.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"g_sink\"))) (reg:SI 2 v0))");
      if (insert_call_in_b1) {
        b1.AddPatternOnly(
            "(parallel[ (call (mem:SI (symbol_ref:SI (\"Helper\"))) (const_int 16)) "
            "(clobber (reg:SI 31 ra)) ] )");
      }
      b1.AddPatternOnly("(set (pc) (label_ref L3))");
      b1.successors = {3};
      b1.SyncRtlInsnsFromInstructions();

      RtlBasicBlock b2;
      b2.id = 2;
      b2.has_label = true;
      b2.AddPatternOnly("(set (reg:SI 2 v0) (const_int 42))");
      b2.AddPatternOnly("(set (pc) (label_ref L1))");
      b2.successors = {1};
      b2.SyncRtlInsnsFromInstructions();

      RtlBasicBlock b3;
      b3.id = 3;
      b3.has_label = true;
      b3.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
      b3.AddPatternOnly("(use (reg/i:SI 2 v0))");
      b3.SyncRtlInsnsFromInstructions();

      cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2), std::move(b3)};
      return InvertAlterReg(cfg, o0_prof, 72);
    };

    const RtlControlFlowGraph pinned = run_sole_back_edge(/*insert_call_in_b1=*/true);
    auto b1_use = ParsePatternAndNotes(pinned.rpo_blocks[1].instructions[0]);
    auto b2_def = ParsePatternAndNotes(pinned.rpo_blocks[2].instructions[0]);
    ASSERT_TRUE(b1_use.ok() && b2_def.ok()) << pinned.FormatSummary();
    EXPECT_TRUE(b1_use->pattern.SetSrc().IsHardReg()) << pinned.FormatSummary();
    EXPECT_EQ(b1_use->pattern.SetSrc().RegNo(), 2);
    EXPECT_TRUE(b2_def->pattern.SetDest().IsHardReg()) << pinned.FormatSummary();
    EXPECT_EQ(b2_def->pattern.SetDest().RegNo(), 2);

    const RtlControlFlowGraph unified = run_sole_back_edge(/*insert_call_in_b1=*/false);
    auto u_use = ParsePatternAndNotes(unified.rpo_blocks[1].instructions[0]);
    auto u_def = ParsePatternAndNotes(unified.rpo_blocks[2].instructions[0]);
    ASSERT_TRUE(u_use.ok() && u_def.ok()) << unified.FormatSummary();
    ASSERT_TRUE(u_use->pattern.SetSrc().IsPseudoReg()) << unified.FormatSummary();
    ASSERT_TRUE(u_def->pattern.SetDest().IsPseudoReg()) << unified.FormatSummary();
    EXPECT_EQ(u_use->pattern.SetSrc().RegNo(), u_def->pattern.SetDest().RegNo());
  }
}

TEST_F(InvertAlterRegTest, O0OverlappingLinearSuidWebsUnifyWhileDisjointStaySplit) {
  const CompilationProfile o0_prof{.optimize_level = 0, .c_flags = {"-O0"}};
  auto run_case = [&](bool make_overlapping) -> RtlControlFlowGraph {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.max_regno = 72;

    // Two CFG-disjoint branches `B0 -> {B1, B2} -> B3` using `2 v0`: when `B1`
    // defines `2 v0` and `B3` reads `2 v0` while `B2` (linearly between `B1`
    // and `B3`) defines and uses `2 v0`, their linear SUID `[born, dead)`
    // intervals overlap (`stupid.c:353-395, 462-540`) and MUST unify. When `B1`
    // uses its own `2 v0` inside `B1` before `B2`, their intervals are disjoint
    // and stay separate pseudos.
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (ne:SI (reg:SI 4 a0) (const_int 0)) "
        "(label_ref L1) (pc)))");
    b0.successors = {1, 2};
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.AddPatternOnly("(set (reg:SI 2 v0) (const_int 10))");
    if (!make_overlapping) {
      b1.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"g_a\"))) (reg:SI 2 v0))");
    }
    b1.AddPatternOnly("(set (pc) (label_ref L2))");
    b1.successors = {3};
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.AddPatternOnly("(set (reg:SI 2 v0) (const_int 20))");
    b2.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"g_b\"))) (reg:SI 2 v0))");
    b2.successors = {3};
    b2.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b3;
    b3.id = 3;
    b3.has_label = true;
    if (make_overlapping) {
      b3.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"g_c\"))) (reg:SI 2 v0))");
    }
    b3.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    b3.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b3.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2), std::move(b3)};
    return InvertAlterReg(cfg, o0_prof, 72);
  };

  {
    const RtlControlFlowGraph pos = run_case(/*make_overlapping=*/true);
    auto b1_def = ParsePatternAndNotes(pos.rpo_blocks[1].instructions[0]);
    auto b2_def = ParsePatternAndNotes(pos.rpo_blocks[2].instructions[0]);
    ASSERT_TRUE(b1_def.ok() && b2_def.ok()) << pos.FormatSummary();
    ASSERT_TRUE(b1_def->pattern.SetDest().IsPseudoReg());
    ASSERT_TRUE(b2_def->pattern.SetDest().IsPseudoReg());
    EXPECT_EQ(b1_def->pattern.SetDest().RegNo(), b2_def->pattern.SetDest().RegNo());
  }
  {
    const RtlControlFlowGraph neg = run_case(/*make_overlapping=*/false);
    auto b1_def = ParsePatternAndNotes(neg.rpo_blocks[1].instructions[0]);
    auto b2_def = ParsePatternAndNotes(neg.rpo_blocks[2].instructions[0]);
    ASSERT_TRUE(b1_def.ok() && b2_def.ok()) << neg.FormatSummary();
    ASSERT_TRUE(b1_def->pattern.SetDest().IsPseudoReg());
    ASSERT_TRUE(b2_def->pattern.SetDest().IsPseudoReg());
    EXPECT_NE(b1_def->pattern.SetDest().RegNo(), b2_def->pattern.SetDest().RegNo());
  }
}

TEST_F(InvertAlterRegTest, SelectLocalDemotionProtectsMdOutputReloadTargetHardReg) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2"}};
  auto run_case = [&](bool has_md_output_on_t0) -> RtlControlFlowGraph {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.max_regno = 72;

    RtlBasicBlock b0;
    b0.id = 0;
    if (has_md_output_on_t0) {
      b0.AddPatternOnly(
          "(parallel[ (set (reg:SI 64 hi) (truncate:SI (lshiftrt:DI "
          "(mult:DI (zero_extend:DI (reg:SI 4 a0)) (zero_extend:DI (reg:SI 5 a1))) "
          "(const_int 32)))) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] ) "
          "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) "
          "(expr_list:REG_UNUSED (reg:SI 65 lo) (expr_list:REG_UNUSED (reg:SI 66 accum) "
          "(nil)))))");
      b0.AddPatternOnly("(set (reg:SI 8 t0) (reg:SI 64 hi))");
      b0.AddPatternOnly(
          "(set (mem:SI (symbol_ref:SI (\"g_hi\"))) (reg:SI 8 t0)) "
          "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    }
    // Single-block local assigned to `8 t0` (which `local_alloc` would assign
    // to `2 v0` since `2 v0` is free): must NOT be demoted to explicit `8 t0`
    // when an MD output-reload pseudo targets `8 t0` (`reload1.c:486, 709`).
    b0.AddPatternOnly("(set (reg:SI 8 t0) (symbol_ref:SI (\"g_ptr\")))");
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (mem:SI (reg:SI 8 t0))) (expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return InvertAlterReg(cfg, o2_prof, 72);
  };

  // Positive: with MD output reload `(set t0 hi)` targeting `8 t0`, the later
  // `(set ... (symbol_ref "g_ptr"))` stays a pseudo (`reg_renumber == 8`) rather
  // than becoming an explicit hard reg `8 t0` in `bad_spill_regs`.
  {
    const RtlControlFlowGraph pos = run_case(/*has_md_output_on_t0=*/true);
    auto ptr_def = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[3]);
    ASSERT_TRUE(ptr_def.ok()) << pos.FormatSummary();
    ASSERT_TRUE(ptr_def->pattern.SetDest().IsPseudoReg()) << pos.FormatSummary();
    const int p = ptr_def->pattern.SetDest().RegNo();
    ASSERT_TRUE(pos.sideband.reg_renumber.contains(p));
    EXPECT_EQ(pos.sideband.reg_renumber.at(p), 8);
  }

  // Negative: without an MD output reload targeting `8 t0`, `SelectLocalDemotionWithModel`
  // demotes the mismatched `8 t0` local back to explicit hard reg `8 t0`.
  {
    const RtlControlFlowGraph neg = run_case(/*has_md_output_on_t0=*/false);
    auto ptr_def = ParsePatternAndNotes(neg.rpo_blocks[0].instructions[0]);
    ASSERT_TRUE(ptr_def.ok()) << neg.FormatSummary();
    EXPECT_TRUE(ptr_def->pattern.SetDest().IsHardReg()) << neg.FormatSummary();
    EXPECT_EQ(ptr_def->pattern.SetDest().RegNo(), 8);
  }

  // Multi-word positive (`HardRegnoNregs`): a `DImode` MD output reload
  // targeting `8 t0` spans `{8 t0, 9 t1}` in 32-bit `-O2`, so a later `SImode`
  // local on word-1 `9 t1` must also stay a pseudo (`reg_renumber == 9`).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.max_regno = 72;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly(
        "(set (reg:DI 66 accum) "
        "(mult:DI (zero_extend:DI (reg:SI 4 a0)) (zero_extend:DI (reg:SI 5 a1)))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))");
    b0.AddPatternOnly("(set (reg:DI 8 t0) (reg:DI 66 accum))");
    b0.AddPatternOnly(
        "(set (mem:DI (symbol_ref:SI (\"g_acc\"))) (reg:DI 8 t0)) "
        "(expr_list:REG_DEAD (reg:DI 8 t0) (nil))");
    b0.AddPatternOnly("(set (reg:SI 9 t1) (symbol_ref:SI (\"g_ptr\")))");
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (mem:SI (reg:SI 9 t1))) (expr_list:REG_DEAD (reg:SI 9 t1) (nil))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};

    const RtlControlFlowGraph di_pos = InvertAlterReg(cfg, o2_prof, 72);
    auto ptr_def = ParsePatternAndNotes(di_pos.rpo_blocks[0].instructions[3]);
    ASSERT_TRUE(ptr_def.ok()) << di_pos.FormatSummary();
    ASSERT_TRUE(ptr_def->pattern.SetDest().IsPseudoReg()) << di_pos.FormatSummary();
    const int p = ptr_def->pattern.SetDest().RegNo();
    ASSERT_TRUE(di_pos.sideband.reg_renumber.contains(p));
    EXPECT_EQ(di_pos.sideband.reg_renumber.at(p), 9);
  }
}

TEST(InvertAlterRegUnitTest,
     SubregDestRmwUnificationAndStandaloneRegUnusedClobberNSetsPositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  // Part 1 (`flow.c:2506-2515` + `rtlanal.c:1151-1160`): an in-place RMW
  // writing `(subreg:QI (reg:SI 2 v0) 0)` while reading `(subreg:QI (reg:SI 2 v0) 0)`
  // without `REG_DEAD` unifies the destination and reading webs into a single
  // `SImode` pseudo (positive); with `REG_DEAD (reg:SI 2 v0)` on the RMW insn,
  // the destination splits into a distinct pseudo (negative).
  auto run_subreg_rmw = [&](bool with_reg_dead) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 29, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0)))");
    b0.AddPatternOnly(with_reg_dead
                          ? "(set (subreg:QI (reg:SI 2 v0) 0) (plus:QI (subreg:QI (reg:SI 2 v0) 0) "
                            "(reg:QI 6 a2))) (expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD "
                            "(reg:QI 6 a2) (nil)))"
                          : "(set (subreg:QI (reg:SI 2 v0) 0) (plus:QI (subreg:QI (reg:SI 2 v0) 0) "
                            "(reg:QI 6 a2))) (expr_list:REG_DEAD (reg:QI 6 a2) (nil))");
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (xor:SI (reg:SI 2 v0) (reg:SI 4 a0))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return InvertAlterReg(cfg, o2_prof, 72);
  };
  {
    const RtlControlFlowGraph pos = run_subreg_rmw(/*with_reg_dead=*/false);
    auto p_def = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[0]);
    auto p_rmw = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[1]);
    ASSERT_TRUE(p_def.ok() && p_rmw.ok()) << pos.FormatSummary();
    ASSERT_TRUE(p_def->pattern.SetDest().IsPseudoReg()) << pos.FormatSummary();
    ASSERT_EQ(p_rmw->pattern.SetDest().op, RtlOp::kSubreg) << pos.FormatSummary();
    EXPECT_EQ(p_rmw->pattern.SetDest().children[0].RegNo(), p_def->pattern.SetDest().RegNo())
        << pos.FormatSummary();
  }
  {
    const RtlControlFlowGraph neg = run_subreg_rmw(/*with_reg_dead=*/true);
    auto p_def = ParsePatternAndNotes(neg.rpo_blocks[0].instructions[0]);
    auto p_rmw = ParsePatternAndNotes(neg.rpo_blocks[0].instructions[1]);
    ASSERT_TRUE(p_def.ok() && p_rmw.ok()) << neg.FormatSummary();
    ASSERT_TRUE(p_def->pattern.SetDest().IsPseudoReg()) << neg.FormatSummary();
    ASSERT_EQ(p_rmw->pattern.SetDest().op, RtlOp::kSubreg) << neg.FormatSummary();
    EXPECT_NE(p_rmw->pattern.SetDest().children[0].RegNo(), p_def->pattern.SetDest().RegNo())
        << neg.FormatSummary();
  }

  // Part 2 (`flow.c:1916-1917, 2065, 2099-2101`): at `-O2`, a standalone dead
  // `(clobber (reg:DI 64 hi))` carrying `REG_UNUSED` retains `reg_n_sets[p] == 1`
  // after `CompactAndRefreshPreAlterSideband` (positive), whereas an
  // `emit_no_conflict_block` `(clobber (reg:DI 8 t0)) (REG_LIBCALL)` without
  // `REG_UNUSED` followed by two subreg word writes does NOT double-count the
  // clobber (`reg_n_sets[p] == 2`, negative).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(clobber (reg:DI 64 hi)) (expr_list:REG_UNUSED (reg:DI 64 hi) (nil))");
    b0.AddPatternOnly("(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))");
    b0.AddPatternOnly(
        "(set (subreg:SI (reg:DI 2 v0) 1) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b0.AddPatternOnly("(set (subreg:SI (reg:DI 2 v0) 0) (const_int 0))");
    b0.AddPatternOnly(
        "(set (reg/i:DI 2 v0) (xor:DI (reg:DI 2 v0) (reg:DI 6 a2))) "
        "(expr_list:REG_DEAD (reg:DI 2 v0) (expr_list:REG_DEAD (reg:DI 6 a2) (nil)))");
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    auto p_hi = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[0]);
    auto p_di = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[1]);
    ASSERT_TRUE(p_hi.ok() && p_di.ok()) << lifted.FormatSummary();
    ASSERT_TRUE(p_hi->pattern.children[0].IsPseudoReg()) << lifted.FormatSummary();
    ASSERT_TRUE(p_di->pattern.children[0].IsPseudoReg()) << lifted.FormatSummary();
    const int hi_p = p_hi->pattern.children[0].RegNo();
    const int di_p = p_di->pattern.children[0].RegNo();
    ASSERT_TRUE(lifted.sideband.reg_n_sets.contains(hi_p)) << lifted.FormatSummary();
    ASSERT_TRUE(lifted.sideband.reg_n_sets.contains(di_p)) << lifted.FormatSummary();
    EXPECT_EQ(lifted.sideband.reg_n_sets.at(hi_p), 1) << lifted.FormatSummary();
    EXPECT_EQ(lifted.sideband.reg_n_sets.at(di_p), 2) << lifted.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest,
       TryCoalesceMismatchedLocalQtyMixedBaseAtomicityAndSpillGuardPositiveAndNegative) {
  // Mirrors `local-alloc.c:1541-1565` + `global.c:614-775`:
  // 1. `TryCoalesceMismatchedLocalQty` + `AddMixedBaseLocalQtyMembers`:
  //    `$v1 (3)` and `$a1..$a3 (5..7)` stay live across the block while `$v0 (2)`
  //    is free during web 1 (causing `local-alloc` to mismatch web 1 to `$v0`)
  //    but busy during web 2 (`$t0 (8)`).
  //    - Positive (`chain_mixed_base_a0_into_t0 = false`): web 1 is a standalone
  //      single-member `$t0 (8)` local quantity, so `TryCoalesceMismatchedLocalQty`
  //      coalesces web 1 and web 2 into ONE `$t0 (8)` pseudo (`p_first == p_second`,
  //      `reg_renumber == 8`) that conflicts with `$v0 (2)` in `global_alloc`.
  //    - Negative (`chain_mixed_base_a0_into_t0 = true`): feeding web 1 from a
  //      dying `$a0 (4)` local forms a mixed-base `combine_regs` quantity
  //      `{a0 (4), t0 (8)}` (`AddMixedBaseLocalQtyMembers`), so single-member
  //      local coalescing is skipped (`p_first` is not coalesced with `p_second`)
  //      and the mixed-base quantity is resolved atomically instead.
  // 2. Mixed-base local quantity (`$a0 -> $t0`) + call-crossing spill slot at
  //    `20($sp)` at `-O1` (`count_allocated_spilled_pseudos`): verifies
  //    `VerifyAlterRegRightInverse` passes without allocating or perturbing the
  //    call-crossing spill slot.
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  auto run_mixed_base_case = [&](bool chain_mixed_base_a0_into_t0) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 7, 29, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 3 v1) (mem:SI (symbol_ref:SI (\"g_live_v1\"))))");
    size_t first_t0_idx = 0;
    if (chain_mixed_base_a0_into_t0) {
      // Single-block `$a0 (4)` local that dies directly into web 1 (`$t0 (8)`),
      // creating a mixed-base `combine_regs` local quantity `{4, 8}`.
      b0.AddPatternOnly(
          "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 3))) "
          "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
      first_t0_idx = b0.instructions.size();
      b0.AddPatternOnly(
          "(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (reg:SI 6 a2))) "
          "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    } else {
      first_t0_idx = b0.instructions.size();
      b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (reg:SI 4 a0)))");
    }
    b0.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g0\"))) (reg:SI 8 t0)) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    // `$v0 (2)` (and `$a0 (4)` in the mixed-base case) is live across web 2 so
    // web 2 matches `$t0 (8)` in both cases.
    b0.AddPatternOnly("(set (reg:SI 2 v0) (mem:SI (reg:SI 5 a1)))");
    if (chain_mixed_base_a0_into_t0) {
      b0.AddPatternOnly("(set (reg:SI 4 a0) (mem:SI (symbol_ref:SI (\"g_a0_reload\"))))");
    }
    const size_t second_t0_idx = b0.instructions.size();
    b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 6 a2) (reg:SI 7 a3)))");
    b0.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g2\"))) (reg:SI 8 t0)) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    b0.AddPatternOnly(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 3 v1) (nil)))");
    b0.AddPatternOnly(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 4 a0))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))");
    b0.AddPatternOnly(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))");
    b0.AddPatternOnly(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 6 a2))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 6 a2) (nil)))");
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 7 a3))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 7 a3) (nil)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o1_prof, 72);
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail << "\nlifted:\n" << lifted.FormatSummary();
    return std::tuple{lifted, first_t0_idx, second_t0_idx};
  };

  // Positive: standalone mismatched `$t0 (8)` web coalesces with web 2 into
  // one `$t0 (8)` pseudo spanning the `$v0`-busy gap.
  {
    const auto [pos, first_idx, second_idx] =
        run_mixed_base_case(/*chain_mixed_base_a0_into_t0=*/false);
    auto p1 = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[first_idx]);
    auto p2 = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[second_idx]);
    ASSERT_TRUE(p1.ok() && p2.ok()) << pos.FormatSummary();
    ASSERT_TRUE(p1->pattern.SetDest().IsPseudoReg()) << pos.FormatSummary();
    ASSERT_TRUE(p2->pattern.SetDest().IsPseudoReg()) << pos.FormatSummary();
    EXPECT_EQ(p1->pattern.SetDest().RegNo(), p2->pattern.SetDest().RegNo()) << pos.FormatSummary();
    EXPECT_EQ(pos.sideband.reg_renumber.at(p1->pattern.SetDest().RegNo()), 8)
        << pos.FormatSummary();
  }

  // Negative: chaining a dying `$a0 (4)` local into web 1 puts web 1 in a
  // mixed-base local quantity (`AddMixedBaseLocalQtyMembers`), so web 1 is NOT
  // coalesced with web 2.
  {
    const auto [neg, first_idx, second_idx] =
        run_mixed_base_case(/*chain_mixed_base_a0_into_t0=*/true);
    auto p1 = ParsePatternAndNotes(neg.rpo_blocks[0].instructions[first_idx]);
    auto p2 = ParsePatternAndNotes(neg.rpo_blocks[0].instructions[second_idx]);
    ASSERT_TRUE(p1.ok() && p2.ok()) << neg.FormatSummary();
    if (p1->pattern.SetDest().IsPseudoReg() && p2->pattern.SetDest().IsPseudoReg()) {
      EXPECT_NE(p1->pattern.SetDest().RegNo(), p2->pattern.SetDest().RegNo())
          << neg.FormatSummary();
    }
  }

  // Part 2: Mixed-base local quantity (`$a0` dying into `$t0`) + call-crossing
  // spill slot in the same block at `-O1`: verify right-inverse and that the
  // spill slot at `20($sp)` remains preserved.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 7, 29, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 5 a1)) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    b0.AddPatternOnly(
        "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 3))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b0.AddPatternOnly(
        "(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (reg:SI 6 a2))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 6 a2) (nil)))");
    b0.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_mixed\"))) (reg:SI 8 t0)) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 8 t0))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 8 t0) (nil)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    b0.rtl_insns[4].has_explicit_call_fusage = true;
    cfg.rpo_blocks = {std::move(b0)};
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o1_prof, 72);
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail << "\nlifted:\n" << lifted.FormatSummary();
    EXPECT_NE(lifted.rpo_blocks[0].instructions[0].find("(const_int 20)"), std::string::npos)
        << lifted.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest, O0CrossBlockScopeStartUseAndUnreachableScopeEndUse) {
  const CompilationProfile o0_prof{.optimize_level = 0, .c_flags = {"-O0"}};

  // Positive: `-O0` `B0` scope-start `(use (reg:SI 16 s0))` whose first write
  // is in successor `B1` (`flag == 2` cross-block BFS) plus an unreachable
  // scope-end block `B3` containing `(use (reg:SI 16 s0))` unifies all `s0`
  // occurrences (`B0[0]`, `B1[0]`, `B2[0]`, `B3[0]`) into one unpinned pseudo.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.max_regno = 72;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(use (reg:SI 16 s0))");
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (ne:SI (reg:SI 4 a0) (const_int 0)) (label_ref L0) (pc)))");
    b0.successors = {2, 1};
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.AddPatternOnly("(set (reg:SI 16 s0) (const_int 11))");
    b1.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"g_x\"))) (reg:SI 16 s0))");
    b1.successors = {2};
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.AddPatternOnly("(set (reg:SI 16 s0) (const_int 22))");
    b2.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"g_y\"))) (reg:SI 16 s0))");
    b2.AddPatternOnly("(set (pc) (label_ref L2))");
    b2.successors = {4};
    b2.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b3;
    b3.id = 3;
    b3.has_label = true;
    b3.AddPatternOnly("(use (reg:SI 16 s0))");
    b3.successors = {4};
    b3.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b4;
    b4.id = 4;
    b4.has_label = true;
    b4.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    b4.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b4.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2), std::move(b3), std::move(b4)};
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o0_prof, 72);
    auto u0 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[0]);
    auto d1 = ParsePatternAndNotes(lifted.rpo_blocks[1].instructions[0]);
    auto d2 = ParsePatternAndNotes(lifted.rpo_blocks[2].instructions[0]);
    auto u3 = ParsePatternAndNotes(lifted.rpo_blocks[3].instructions[0]);
    ASSERT_TRUE(u0.ok() && d1.ok() && d2.ok() && u3.ok()) << lifted.FormatSummary();
    ASSERT_TRUE(u0->pattern.children[0].IsPseudoReg()) << lifted.FormatSummary();
    ASSERT_TRUE(d1->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
    ASSERT_TRUE(d2->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
    ASSERT_TRUE(u3->pattern.children[0].IsPseudoReg()) << lifted.FormatSummary();
    EXPECT_EQ(u0->pattern.children[0].RegNo(), d1->pattern.SetDest().RegNo());
    EXPECT_EQ(d1->pattern.SetDest().RegNo(), d2->pattern.SetDest().RegNo());
    EXPECT_EQ(d2->pattern.SetDest().RegNo(), u3->pattern.children[0].RegNo());
  }

  // Negative: when an incoming ABI register (`$4 a0`) has a non-`USE` read
  // reachable in `B1` BEFORE any write, `B0`'s `(use (reg:SI 4 a0))` is NOT a
  // cross-block scope-start definition and `$4 a0` remains pinned on the ABI reg.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.max_regno = 72;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(use (reg:SI 4 a0))");
    b0.successors = {1};
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"g_z\"))) (reg:SI 4 a0))");
    b1.AddPatternOnly("(set (reg:SI 4 a0) (const_int 9))");
    b1.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 4 a0))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o0_prof, 72);
    auto rd = ParsePatternAndNotes(lifted.rpo_blocks[1].instructions[0]);
    ASSERT_TRUE(rd.ok()) << lifted.FormatSummary();
    EXPECT_TRUE(rd->pattern.SetSrc().IsHardReg()) << lifted.FormatSummary();
    EXPECT_EQ(rd->pattern.SetSrc().RegNo(), 4) << lifted.FormatSummary();
  }

  // Negative 2: two sequential disjoint scopes on `$16 s0` where Scope 1 opens
  // with scope-start `USE`, writes `11`, and closes normally with a reachable
  // `USE`, while Scope 2 writes `22` and ends with an unreachable `USE` must
  // NOT merge Scope 1 and Scope 2 into one pseudo (`stmt.c:3498-3502`).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.max_regno = 72;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(use (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (const_int 11))");
    b0.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"g_s1\"))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(use (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (const_int 22))");
    b0.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"g_s2\"))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (pc) (label_ref L1))");
    b0.successors = {2};
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.AddPatternOnly("(use (reg:SI 16 s0))");
    b1.successors = {2};
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o0_prof, 72);
    auto d1 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[1]);
    auto d2 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[4]);
    auto u_unreach = ParsePatternAndNotes(lifted.rpo_blocks[1].instructions[0]);
    ASSERT_TRUE(d1.ok() && d2.ok() && u_unreach.ok()) << lifted.FormatSummary();
    ASSERT_TRUE(d1->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
    ASSERT_TRUE(d2->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
    ASSERT_TRUE(u_unreach->pattern.children[0].IsPseudoReg()) << lifted.FormatSummary();
    EXPECT_NE(d1->pattern.SetDest().RegNo(), d2->pattern.SetDest().RegNo())
        << lifted.FormatSummary();
    EXPECT_EQ(d2->pattern.SetDest().RegNo(), u_unreach->pattern.children[0].RegNo())
        << lifted.FormatSummary();
  }

  // Negative 3: a downstream `CALL_INSN` in `B1` without explicit `call_fusage`
  // whose reconstructed outgoing `$4 a0` arg read precedes any write to `$4 a0`
  // must prevent `B0`'s `(use (reg:SI 4 a0))` from becoming a scope-start def.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.max_regno = 72;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(use (reg:SI 4 a0))");
    b0.successors = {1};
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    b1.AddPatternOnly("(set (reg:SI 4 a0) (const_int 7))");
    b1.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 4 a0)))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o0_prof, 72);
    auto u0 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[0]);
    ASSERT_TRUE(u0.ok()) << lifted.FormatSummary();
    EXPECT_TRUE(u0->pattern.children[0].IsHardReg()) << lifted.FormatSummary();
    EXPECT_EQ(u0->pattern.children[0].RegNo(), 4) << lifted.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest, UnifyInPlaceSetDestWithMatchingReadsIgnoresUnrelatedLibcallClobber) {
  // Mirrors `optabs.c:2487-2523` + `flow.c:2506-2515`: an active `NO_CONFLICT`
  // `REG_LIBCALL` clobber on `$a2` (`6..7`) must NOT prevent in-place RMW
  // unification on an unrelated `DImode` register `$t0` (`8..9`) with no
  // `REG_DEAD`, while still blocking unification on `$a2` itself or when
  // explicit `REG_DEAD` marks the input dead.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_case = [&](const std::string& rmw_insn, bool target_is_a2) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.max_regno = 72;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly(target_is_a2 ? "(set (reg:DI 6 a2) (const_int 11))"
                                   : "(set (reg:DI 8 t0) (const_int 11))");
    b0.AddPatternOnly("(set (reg:DI 10 t2) (const_int 7))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.has_label = true;
    b1.AddPatternOnly("(clobber (reg:DI 6 a2)) (insn_list:REG_LIBCALL (nil))");
    b1.AddPatternOnly(rmw_insn);
    b1.AddPatternOnly(
        "(set (subreg:SI (reg:DI 6 a2) 1) (const_int 3)) "
        "(expr_list:REG_NO_CONFLICT (reg:DI 10 t2) (nil))");
    b1.AddPatternOnly(
        "(set (subreg:SI (reg:DI 6 a2) 0) (const_int 0)) (insn_list:REG_RETVAL (nil))");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.predecessors = {1};
    b2.has_label = true;
    b2.AddPatternOnly(target_is_a2
                          ? "(set (reg/i:DI 2 v0) (reg:DI 6 a2)) "
                            "(expr_list:REG_DEAD (reg:DI 6 a2) (nil))"
                          : "(set (reg/i:DI 2 v0) (xor:DI (reg:DI 8 t0) (reg:DI 6 a2))) "
                            "(expr_list:REG_DEAD (reg:DI 8 t0) (expr_list:REG_DEAD (reg:DI 6 a2) "
                            "(nil)))");
    b2.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b2.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    return InvertAlterReg(cfg, o2_prof, 72);
  };

  // Positive: unrelated `DImode` `PARALLEL` RMW on `$t0` with no `REG_DEAD`
  // unifies input and output `$t0` into the same pseudo.
  {
    const RtlControlFlowGraph pos = run_case(
        "(parallel[ (set (reg:DI 8 t0) (plus:DI (reg:DI 8 t0) (reg:DI 10 t2))) "
        "(clobber (reg:SI 4 a0)) ] ) "
        "(expr_list:REG_DEAD (reg:DI 10 t2) (expr_list:REG_UNUSED (reg:SI 4 a0) (nil)))",
        /*target_is_a2=*/false);
    auto pn = ParsePatternAndNotes(pos.rpo_blocks[1].instructions[1]);
    ASSERT_TRUE(pn.ok()) << pos.FormatSummary();
    ASSERT_EQ(pn->pattern.op, RtlOp::kParallel);
    const RtlExpr& s = pn->pattern.children[0];
    EXPECT_TRUE(s.SetDest().IsPseudoReg()) << pos.FormatSummary();
    EXPECT_EQ(s.SetDest().RegNo(), s.SetSrc().children[0].RegNo()) << pos.FormatSummary();
  }

  // Negative 1: explicit `(REG_DEAD (reg:DI 8 t0))` proves input and output
  // were distinct pre-`alter_reg` pseudos and must NOT unify.
  {
    const RtlControlFlowGraph neg = run_case(
        "(parallel[ (set (reg:DI 8 t0) (plus:DI (reg:DI 8 t0) (reg:DI 10 t2))) "
        "(clobber (reg:SI 4 a0)) ] ) "
        "(expr_list:REG_DEAD (reg:DI 8 t0) (expr_list:REG_DEAD (reg:DI 10 t2) "
        "(expr_list:REG_UNUSED (reg:SI 4 a0) (nil))))",
        /*target_is_a2=*/false);
    auto pn = ParsePatternAndNotes(neg.rpo_blocks[1].instructions[1]);
    ASSERT_TRUE(pn.ok()) << neg.FormatSummary();
    ASSERT_EQ(pn->pattern.op, RtlOp::kParallel);
    const RtlExpr& s = pn->pattern.children[0];
    EXPECT_TRUE(s.SetDest().IsPseudoReg()) << neg.FormatSummary();
    EXPECT_NE(s.SetDest().RegNo(), s.SetSrc().children[0].RegNo()) << neg.FormatSummary();
  }

  // Negative 2: RMW overlapping the active `NO_CONFLICT` clobber register `$a2`
  // (`6..7`) must remain suppressed even without `REG_DEAD`.
  {
    const RtlControlFlowGraph neg2 = run_case(
        "(parallel[ (set (reg:DI 6 a2) (plus:DI (reg:DI 6 a2) (reg:DI 10 t2))) "
        "(clobber (reg:SI 4 a0)) ] ) "
        "(expr_list:REG_DEAD (reg:DI 10 t2) (expr_list:REG_UNUSED (reg:SI 4 a0) (nil)))",
        /*target_is_a2=*/true);
    auto pn = ParsePatternAndNotes(neg2.rpo_blocks[1].instructions[1]);
    ASSERT_TRUE(pn.ok()) << neg2.FormatSummary();
    ASSERT_EQ(pn->pattern.op, RtlOp::kParallel);
    const RtlExpr& s = pn->pattern.children[0];
    EXPECT_TRUE(s.SetDest().IsPseudoReg()) << neg2.FormatSummary();
    EXPECT_NE(s.SetDest().RegNo(), s.SetSrc().children[0].RegNo()) << neg2.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest, PrecomputePairedLibcallScopesPairsReorderedZeroExtendSidi2) {
  const CompilationProfile o2_mips1{2, {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"}, {}};

  auto run_case = [&](const std::string& word0_src) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))");
    b0.AddPatternOnly("(set (subreg:SI (reg:DI 2 v0) 0) " + word0_src + ")");
    b0.AddPatternOnly(
        "(set (subreg:SI (reg:DI 2 v0) 1) (reg:SI 4 a0)) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b0.AddPatternOnly(
        "(set (mem:DI (reg:SI 5 a1)) (reg:DI 2 v0)) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (expr_list:REG_DEAD (reg:DI 2 v0) (nil)))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return InvertAlterReg(cfg, o2_mips1, 72);
  };

  // Positive (`optabs.c:2485-2526` + `sched.c`): when big-endian
  // `zero_extendsidi2` schedules `(set (subreg:SI (reg:DI 2 v0) 0) (const_int 0))`
  // ahead of the word-1 write, `(clobber (reg:DI 2 v0)) (REG_LIBCALL)` still
  // pairs with the subword writes into the same lifted pseudo.
  {
    const RtlControlFlowGraph pos = run_case("(const_int 0)");
    ASSERT_EQ(pos.rpo_blocks[0].instructions.size(), 6u);
    auto c0 = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[0]);
    auto s0 = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[1]);
    ASSERT_TRUE(c0.ok() && s0.ok()) << pos.FormatSummary();
    ASSERT_EQ(c0->pattern.op, RtlOp::kClobber);
    ASSERT_TRUE(s0->pattern.IsSet() && s0->pattern.SetDest().op == RtlOp::kSubreg);
    EXPECT_TRUE(c0->pattern.children[0].IsPseudoReg()) << pos.FormatSummary();
    EXPECT_EQ(c0->pattern.children[0].RegNo(), s0->pattern.SetDest().children[0].RegNo())
        << pos.FormatSummary();
  }

  // Negative: a non-zero word-0 write ahead of word 1 is not a reordered
  // `zero_extendsidi2` (`saw_word1_before_word0 == false && !saw_const_zero_word0`),
  // so `(clobber (reg:DI 2 v0))` is NOT paired into the subword pseudo.
  {
    const RtlControlFlowGraph neg = run_case("(const_int 1)");
    ASSERT_EQ(neg.rpo_blocks[0].instructions.size(), 6u);
    auto c0 = ParsePatternAndNotes(neg.rpo_blocks[0].instructions[0]);
    ASSERT_TRUE(c0.ok()) << neg.FormatSummary();
    ASSERT_EQ(c0->pattern.op, RtlOp::kClobber);
    EXPECT_FALSE(c0->pattern.children[0].IsPseudoReg()) << neg.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest, DemotesMultiSetParallelOutputReloadAndSpilledParallelClobber) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips1"}, {}};

  auto run_case = [&](bool add_reg_dead_on_store, bool add_surviving_user_on_v1) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    // Big-endian 4-byte `SImode` spill slot inside the 8-byte bucket
    // `[sp+16..sp+24)` sits at `sp + 16 + (8 - 4) = sp + 20`.
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    // Explicit `(reg/i:SI 2 v0)` stays live across `b0 -> b1`, occupying `$v0`
    // in `local-alloc` so `$v1 (3)` (which has no explicit hard-reg use
    // anywhere) is the #1 available `REG_ALLOC_ORDER` register in `b0`.
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 16 s0) (plus:DI (reg:DI 6 a2) (reg:DI 18 s2))) "
        "(clobber (reg:SI 3 v1)) ] ) "
        "(expr_list:REG_DEAD (reg:DI 6 a2) (expr_list:REG_DEAD (reg:DI 18 s2) "
        "(expr_list:REG_UNUSED (reg:SI 3 v1) (nil))))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 3 v1) (div:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(set (reg:SI 9 t1) (mod:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) ] ) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) "
        "(expr_list:REG_UNUSED (reg:SI 64 hi) (expr_list:REG_UNUSED (reg:SI 65 lo) (nil)))))");
    b0.AddPatternOnly(add_reg_dead_on_store
                          ? "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 3 v1)) "
                            "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))"
                          : "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 3 v1))");
    if (add_surviving_user_on_v1) {
      b0.AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 9 t1) (const_int 3)))");
      b0.AddPatternOnly(
          "(set (reg:SI 9 t1) (plus:SI (reg:SI 9 t1) (reg:SI 3 v1))) "
          "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
    }
    b0.AddPatternOnly("(set (reg:SI 3 v1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    b0.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 9 t1) (reg:SI 3 v1)))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg/i:SI 2 v0) (reg:SI 9 t1))) "
        "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))");
    b1.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg/i:SI 2 v0) (subreg:SI (reg:DI 16 s0) 1))) "
        "(expr_list:REG_DEAD (reg:DI 16 s0) (nil))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    return InvertAlterReg(cfg, o2_prof, 72);
  };

  // Positive: multi-SET `PARALLEL` (`divmodsi4`) output `$v1` stored to a
  // proven spill slot without `REG_DEAD` is demoted to raw `(reg:SI 3 v1)`,
  // and the single-insn non-call `PARALLEL` `(clobber (reg:SI 3 v1))` on the
  // same non-explicit `pure_spill_hrs` hard register is also demoted.
  {
    const RtlControlFlowGraph pos =
        run_case(/*add_reg_dead_on_store=*/false, /*add_surviving_user_on_v1=*/false);
    auto p0 = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[1]);
    auto p1 = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[2]);
    ASSERT_TRUE(p0.ok() && p1.ok()) << pos.FormatSummary();
    ASSERT_EQ(p0->pattern.op, RtlOp::kParallel);
    ASSERT_EQ(p1->pattern.op, RtlOp::kParallel);
    EXPECT_TRUE(p1->pattern.children[0].SetDest().IsHardReg()) << pos.FormatSummary();
    EXPECT_EQ(p1->pattern.children[0].SetDest().RegNo(), 3) << pos.FormatSummary();
    EXPECT_TRUE(p1->pattern.children[1].SetDest().IsPseudoReg()) << pos.FormatSummary();
    EXPECT_TRUE(p0->pattern.children[1].children[0].IsHardReg()) << pos.FormatSummary();
    EXPECT_EQ(p0->pattern.children[1].children[0].RegNo(), 3) << pos.FormatSummary();
  }

  // Negative 1: when the spill store carries `REG_DEAD (reg:SI 3 v1)`, the
  // multi-SET `PARALLEL` output `$v1` is a normal pseudo, NOT an output reload,
  // and `DemoteSpilledParallelClobberPseudos` keeps `(clobber (reg:SI p))` lifted.
  {
    const RtlControlFlowGraph neg =
        run_case(/*add_reg_dead_on_store=*/true, /*add_surviving_user_on_v1=*/false);
    auto p0 = ParsePatternAndNotes(neg.rpo_blocks[0].instructions[1]);
    auto p1 = ParsePatternAndNotes(neg.rpo_blocks[0].instructions[2]);
    ASSERT_TRUE(p0.ok() && p1.ok()) << neg.FormatSummary();
    ASSERT_EQ(p1->pattern.op, RtlOp::kParallel);
    EXPECT_TRUE(p1->pattern.children[0].SetDest().IsPseudoReg()) << neg.FormatSummary();
    EXPECT_TRUE(p0->pattern.children[1].children[0].IsPseudoReg()) << neg.FormatSummary();
  }

  // Negative 2: when another surviving non-clobber pseudo occupies `$v1`,
  // `DemoteSpilledParallelClobberPseudos` keeps `(clobber (reg:SI p))` lifted.
  {
    const RtlControlFlowGraph neg2 =
        run_case(/*add_reg_dead_on_store=*/false, /*add_surviving_user_on_v1=*/true);
    auto p0 = ParsePatternAndNotes(neg2.rpo_blocks[0].instructions[1]);
    auto p1 = ParsePatternAndNotes(neg2.rpo_blocks[0].instructions[2]);
    ASSERT_TRUE(p0.ok() && p1.ok()) << neg2.FormatSummary();
    EXPECT_TRUE(p1->pattern.children[0].SetDest().IsHardReg()) << neg2.FormatSummary();
    EXPECT_TRUE(p0->pattern.children[1].children[0].IsPseudoReg()) << neg2.FormatSummary();
  }

  // Negative 3 (`reload.c:1662-1703`, `reload1.c:486, 3651-3661`): an
  // explicit-hard-reg `find_dummy_reload` reusing `(reg/i:SI 2 v0)` must NOT
  // mark `$v0` in `pure_spill_hrs` or demote a `PARALLEL` `(clobber $v0)`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 16 s0) (plus:DI (reg:DI 6 a2) (reg:DI 18 s2))) "
        "(clobber (reg:SI 2 v0)) ] ) "
        "(expr_list:REG_DEAD (reg:DI 6 a2) (expr_list:REG_DEAD (reg:DI 18 s2) "
        "(expr_list:REG_UNUSED (reg:SI 2 v0) (nil))))");
    b0.AddPatternOnly(
        "(set (reg:SI 9 t1) (plus:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 9 t1))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (subreg:SI (reg:DI 16 s0) 1))) "
        "(expr_list:REG_DEAD (reg:DI 16 s0) (nil))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};

    const RtlControlFlowGraph neg3 = InvertAlterReg(cfg, o2_prof, 72);
    auto p0 = ParsePatternAndNotes(neg3.rpo_blocks[0].instructions[0]);
    auto load = ParsePatternAndNotes(neg3.rpo_blocks[0].instructions[3]);
    ASSERT_TRUE(p0.ok() && load.ok()) << neg3.FormatSummary();
    EXPECT_TRUE(load->pattern.SetDest().IsHardReg()) << neg3.FormatSummary();
    EXPECT_EQ(load->pattern.SetDest().RegNo(), 2) << neg3.FormatSummary();
    EXPECT_TRUE(p0->pattern.children[1].children[0].IsPseudoReg()) << neg3.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest, MergesFindDummyReloadOutputPseudoInputReload) {
  const CompilationProfile o1_prof{1, {"-O1", "-mips1"}, {}};

  auto run_case = [&](bool output_also_spilled) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly(
        "(set (reg:DI 10 t2) (plus:DI (reg:DI 4 a0) (reg:DI 6 a2))) "
        "(expr_list:REG_DEAD (reg:DI 4 a0) (nil))");
    b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:DI 10 t2))");
    b0.AddPatternOnly("(set (reg:DI 16 s0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))))");
    b0.AddPatternOnly(
        "(set (reg:DI 16 s0) (ior:DI (reg:DI 16 s0) (reg:DI 6 a2))) "
        "(expr_list:REG_DEAD (reg:DI 6 a2) (nil))");
    if (output_also_spilled) {
      b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:DI 16 s0))");
    }
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"ext_fn\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    if (output_also_spilled) {
      b1.AddPatternOnly("(set (reg:DI 16 s0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))))");
      b1.AddPatternOnly("(set (reg/i:DI 2 v0) (reg:DI 16 s0))");
    } else {
      b1.AddPatternOnly(
          "(set (reg/i:DI 2 v0) (reg:DI 16 s0)) "
          "(expr_list:REG_DEAD (reg:DI 16 s0) (nil))");
    }
    b1.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    return InvertAlterReg(cfg, o1_prof, 72);
  };

  // Positive 1 (`reload.c:1311-1326`): when the input reload `(set $s0 [sp+16])`
  // feeds a single-`SET` consumer whose multi-block output pseudo `p_out`
  // survives on `$s0`, it merges into `p_out` rather than demoting to raw `$s0`.
  {
    const RtlControlFlowGraph pos = run_case(/*output_also_spilled=*/false);
    auto load = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[2]);
    auto cons = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[3]);
    ASSERT_TRUE(load.ok() && cons.ok()) << pos.FormatSummary();
    EXPECT_TRUE(load->pattern.SetDest().IsPseudoReg()) << pos.FormatSummary();
    EXPECT_TRUE(cons->pattern.SetDest().IsPseudoReg()) << pos.FormatSummary();
    EXPECT_EQ(load->pattern.SetDest().RegNo(), cons->pattern.SetDest().RegNo())
        << pos.FormatSummary();
  }

  // Positive 2 (`reload1.c:5641` + `ProjectReloadSpillSlotsInSimBlock` step 1a):
  // a multi-`SET` `PARALLEL` (`divmodsi4`) consumer reusing single-block `p_out`
  // on `$v0 (2)` folds its adjacent input reload from a call-crossing spill slot
  // in `sim_blocks` so `p_out` does not coalesce with the call-crossing spill
  // pseudo in `local-alloc` and stays lifted on `$v0 (2)`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly(
        "(set (reg:SI 17 s1) (reg:SI 6 a2)) (expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
    b0.AddPatternOnly(
        "(set (reg:SI 10 t2) (plus:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 10 t2))");
    b0.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"ext_fn\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (div:SI (reg:SI 2 v0) (reg:SI 17 s1))) "
        "(set (reg:SI 16 s0) (mod:SI (reg:SI 2 v0) (reg:SI 17 s1))) "
        "(clobber (reg:SI 65 lo)) (clobber (reg:SI 64 hi)) (clobber (reg:SI 66 hilo)) ] ) "
        "(expr_list:REG_UNUSED (reg:SI 65 lo) (expr_list:REG_UNUSED (reg:SI 64 hi) "
        "(expr_list:REG_UNUSED (reg:SI 66 hilo) (nil))))");
    b0.AddPatternOnly(
        "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 2 v0))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 17 s1))) "
        "(expr_list:REG_DEAD (reg:SI 16 s0) (expr_list:REG_DEAD (reg:SI 17 s1) (nil)))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    const RtlControlFlowGraph pos2 = InvertAlterReg(cfg, o1_prof, 72);
    auto load = ParsePatternAndNotes(pos2.rpo_blocks[0].instructions[4]);
    auto cons = ParsePatternAndNotes(pos2.rpo_blocks[0].instructions[5]);
    ASSERT_TRUE(load.ok() && cons.ok()) << pos2.FormatSummary();
    ASSERT_EQ(cons->pattern.op, RtlOp::kParallel);
    EXPECT_TRUE(load->pattern.SetDest().IsPseudoReg()) << pos2.FormatSummary();
    EXPECT_TRUE(cons->pattern.children[0].SetDest().IsPseudoReg()) << pos2.FormatSummary();
    EXPECT_EQ(load->pattern.SetDest().RegNo(), cons->pattern.children[0].SetDest().RegNo())
        << pos2.FormatSummary();
  }

  // Negative 1: when the consumer's `$s0` output is itself demoted as an output
  // reload to `[sp+24]`, `MergeOutputPseudoInputReloads` skips merging and the
  // input reload is demoted to raw `(reg:DI 16 s0)`.
  {
    const RtlControlFlowGraph neg = run_case(/*output_also_spilled=*/true);
    auto load = ParsePatternAndNotes(neg.rpo_blocks[0].instructions[2]);
    auto cons = ParsePatternAndNotes(neg.rpo_blocks[0].instructions[3]);
    ASSERT_TRUE(load.ok() && cons.ok()) << neg.FormatSummary();
    EXPECT_TRUE(load->pattern.SetDest().IsHardReg()) << neg.FormatSummary();
    EXPECT_TRUE(cons->pattern.SetDest().IsHardReg()) << neg.FormatSummary();
  }

  // Negative 2: an intervening unrelated user insn (killing `$v0` rival) +
  // store to `[sp+20]` stops `ProjectReloadSpillSlotsInSimBlock` step 1a from
  // folding `(set $v1 [sp+20])` into the later `ior` consumer. Preserving
  // `p_out`'s live start at `b1[1]` keeps `p_out` (`$v1=3`) overlapping
  // `p_rival` (`$v0=2`, dead at `b1[2]`) so both stay lifted pseudos.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly(
        "(set (reg:SI 10 t2) (plus:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 10 t2))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 6 a2) (const_int 7)))");
    b1.AddPatternOnly("(set (reg:SI 3 v1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    b1.AddPatternOnly(
        "(set (reg:SI 11 t3) (plus:SI (reg:SI 6 a2) (reg:SI 2 v0))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 11 t3))");
    b1.AddPatternOnly("(set (reg:SI 3 v1) (ior:SI (reg:SI 3 v1) (reg:SI 6 a2)))");
    b1.AddPatternOnly(
        "(set (reg:SI 9 t1) (plus:SI (reg:SI 3 v1) (const_int 3))) "
        "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {1};
    b2.AddPatternOnly(
        "(set (reg:SI 9 t1) (plus:SI (reg:SI 9 t1) (reg:SI 6 a2))) "
        "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
    b2.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 9 t1) (reg:SI 11 t3))) "
        "(expr_list:REG_DEAD (reg:SI 9 t1) (expr_list:REG_DEAD (reg:SI 11 t3) (nil)))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    const RtlControlFlowGraph neg2 = InvertAlterReg(cfg, o1_prof, 72);
    auto rival = ParsePatternAndNotes(neg2.rpo_blocks[1].instructions[0]);
    auto load = ParsePatternAndNotes(neg2.rpo_blocks[1].instructions[1]);
    auto cons = ParsePatternAndNotes(neg2.rpo_blocks[1].instructions[4]);
    ASSERT_TRUE(rival.ok() && load.ok() && cons.ok()) << neg2.FormatSummary();
    EXPECT_TRUE(rival->pattern.SetDest().IsPseudoReg()) << neg2.FormatSummary();
    EXPECT_TRUE(load->pattern.SetDest().IsPseudoReg()) << neg2.FormatSummary();
    EXPECT_TRUE(cons->pattern.SetDest().IsPseudoReg()) << neg2.FormatSummary();
    EXPECT_EQ(load->pattern.SetDest().RegNo(), cons->pattern.SetDest().RegNo())
        << neg2.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest, ProtectsDedicatedUnusedMultiSetParallelPseudoFromCoalescing) {
  // Mirrors `expmed.c:3194-3209` (`expand_divmod`) + `config/mips/mips.md:1285-1369`:
  // a `REG_UNUSED` output arm (`$v0 = 2`) of a multi-`SET` `PARALLEL` (`divmodsi4`)
  // was allocated its own dedicated pseudo and must NOT coalesce with a later
  // value in `$v0` (`2`), whereas a non-unused arm that feeds the next insn
  // remains eligible for normal coalescing (negative).
  const CompilationProfile mips1_o2{2, {"-O2", "-mips1", "-Wa,-O2"}, {}};

  auto run_case = [&](bool div_arm_unused) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.frame_pointer_needed = false;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 3)))");
    b0.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 5 a1) (const_int 5)))");
    if (div_arm_unused) {
      b0.AddPatternOnly(
          "(parallel[ (set (reg:SI 2 v0) (div:SI (reg:SI 8 t0) (reg:SI 9 t1))) "
          "(set (reg:SI 3 v1) (mod:SI (reg:SI 8 t0) (reg:SI 9 t1))) "
          "(clobber (reg:SI 65 lo)) (clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] ) "
          "(expr_list:REG_DEAD (reg:SI 8 t0) (expr_list:REG_DEAD (reg:SI 9 t1) "
          "(expr_list:REG_UNUSED (reg:SI 2 v0) (expr_list:REG_UNUSED (reg:SI 65 lo) "
          "(expr_list:REG_UNUSED (reg:SI 64 hi) (expr_list:REG_UNUSED (reg:SI 66 accum) "
          "(nil)))))))");
      b0.AddPatternOnly(
          "(set (reg:SI 2 v0) (plus:SI (reg:SI 6 a2) (const_int 1))) "
          "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
    } else {
      b0.AddPatternOnly(
          "(parallel[ (set (reg:SI 2 v0) (div:SI (reg:SI 8 t0) (reg:SI 9 t1))) "
          "(set (reg:SI 3 v1) (mod:SI (reg:SI 8 t0) (reg:SI 9 t1))) "
          "(clobber (reg:SI 65 lo)) (clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] ) "
          "(expr_list:REG_DEAD (reg:SI 8 t0) (expr_list:REG_DEAD (reg:SI 9 t1) "
          "(expr_list:REG_UNUSED (reg:SI 65 lo) (expr_list:REG_UNUSED (reg:SI 64 hi) "
          "(expr_list:REG_UNUSED (reg:SI 66 accum) (nil))))))");
      b0.AddPatternOnly(
          "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 6 a2))) "
          "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
    }
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.AddPatternOnly(
        "(set (reg:SI 8 t0) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 3 v1) (nil)))");
    b1.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (reg:SI 8 t0)) (expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    return InvertAlterReg(cfg, mips1_o2, 72);
  };

  // Positive: `REG_UNUSED` `div` arm pseudo stays distinct from the later `$v0` pseudo.
  {
    const RtlControlFlowGraph pos = run_case(/*div_arm_unused=*/true);
    auto divmod = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[2]);
    auto next_v0 = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[3]);
    ASSERT_TRUE(divmod.ok() && next_v0.ok()) << pos.FormatSummary();
    ASSERT_EQ(divmod->pattern.op, RtlOp::kParallel);
    ASSERT_TRUE(divmod->pattern.children[0].SetDest().IsPseudoReg()) << pos.FormatSummary();
    ASSERT_TRUE(next_v0->pattern.SetDest().IsPseudoReg()) << pos.FormatSummary();
    const int div_p = divmod->pattern.children[0].SetDest().RegNo();
    const int next_p = next_v0->pattern.SetDest().RegNo();
    EXPECT_NE(div_p, next_p) << pos.FormatSummary();
    EXPECT_EQ(pos.sideband.reg_renumber.at(div_p), 2);
    EXPECT_EQ(pos.sideband.reg_renumber.at(next_p), 2);
  }

  // Negative: when the `div` arm is live (NOT `REG_UNUSED`) and updated in-place,
  // it shares the pseudo with the in-place consumer.
  {
    const RtlControlFlowGraph neg = run_case(/*div_arm_unused=*/false);
    auto divmod = ParsePatternAndNotes(neg.rpo_blocks[0].instructions[2]);
    auto next_v0 = ParsePatternAndNotes(neg.rpo_blocks[0].instructions[3]);
    ASSERT_TRUE(divmod.ok() && next_v0.ok()) << neg.FormatSummary();
    ASSERT_TRUE(divmod->pattern.children[0].SetDest().IsPseudoReg()) << neg.FormatSummary();
    ASSERT_TRUE(next_v0->pattern.SetDest().IsPseudoReg()) << neg.FormatSummary();
    EXPECT_EQ(divmod->pattern.children[0].SetDest().RegNo(), next_v0->pattern.SetDest().RegNo())
        << neg.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest, DemotionAvoidsBreakingSched1RegEquivBeforeRegDeadOrder) {
  // Mirrors `sched.c:2770-2772, 3566-3611` + `local-alloc.c:1019-1022`:
  // demoting a single-block local pseudo whose defining insn carries
  // `REG_EQUIV` ahead of `REG_DEAD` (where `local-alloc` added `REG_EQUIV`
  // after `sched1`) leaves `REG_EQUIV` ahead of `REG_DEAD` in `p5`, which
  // `sched1` cannot preserve when `REG_DEAD` is re-prepended. Positive: when
  // `t0`'s def has `REG_EQUIV` ahead of `REG_DEAD`, `SelectLocalDemotionWithModel`
  // keeps it as a pseudo rather than demoting it to explicit hard reg `t0`
  // (demoting the non-`REG_EQUIV` rival instead). Negative: when `REG_DEAD`
  // precedes `REG_EQUIV` (or no `REG_EQUIV` is present), normal demotion applies.
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2"}};
  auto run_case = [&](std::string_view v1_notes) -> RtlControlFlowGraph {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.max_regno = 72;

    RtlBasicBlock b0;
    b0.id = 0;
    // `b0[0]` defines pinned call-return hard reg `2 v0`. `b0[1]` (`72`,
    // targeting `3 v1`) kills `2 v0`, so `combine_regs` sets
    // `qty_phys_sugg = 2 v0` and `72` steals `2 v0` from `b0[2]` (`73`,
    // targeting `2 v0`), producing 2 mismatches. Demoting EITHER `72 -> 3 v1`
    // or `73 -> 2 v0` yields 0 mismatches; both carry `REG_EQUIV` (`not_clean`),
    // so `breaks_sched1_equiv_note_order` decides the winner.
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Cal\"))) (const_int 0))) "
        "(clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly(std::string("(set (reg:SI 3 v1) (plus:SI (reg:SI 2 v0) (const_int 1))) ") +
                      std::string(v1_notes));
    b0.AddPatternOnly(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 16 s0) (const_int 7))) "
        "(expr_list:REG_EQUIV (mem:SI (plus:SI (reg:SI 17 s1) (const_int 4))) (nil))");
    b0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 17 s1) (const_int 4))) (reg:SI 2 v0)) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    b0.AddPatternOnly(
        "(set (mem:SI (reg:SI 17 s1)) (reg:SI 3 v1)) "
        "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");
    b0.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0)};
    return InvertAlterReg(cfg, o2_prof, 72);
  };

  // Positive: `REG_EQUIV` precedes `REG_DEAD` on `3 v1`'s def (`b0[1]`) — keep
  // it as a pseudo (`IsPseudoReg()`) and demote `2 v0` (`b0[2]`) instead.
  {
    const RtlControlFlowGraph pos = run_case(
        "(expr_list:REG_EQUIV (mem:SI (reg:SI 17 s1)) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil)))");
    auto def0 = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[1]);
    auto def1 = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[2]);
    ASSERT_TRUE(def0.ok() && def1.ok()) << pos.FormatSummary();
    EXPECT_TRUE(def0->pattern.SetDest().IsPseudoReg()) << pos.FormatSummary();
    EXPECT_TRUE(def1->pattern.SetDest().IsHardReg()) << pos.FormatSummary();
    EXPECT_EQ(def1->pattern.SetDest().RegNo(), 2);
  }

  // Negative: when `REG_DEAD` already precedes `REG_EQUIV`, `sched1` preserves
  // note order, so `SelectLocalDemotionWithModel` demotes `3 v1` (`b0[1]`,
  // lower regno / in-target tie-break) and keeps `2 v0` (`b0[2]`) as a pseudo.
  {
    const RtlControlFlowGraph neg = run_case(
        "(expr_list:REG_DEAD (reg:SI 2 v0) "
        "(expr_list:REG_EQUIV (mem:SI (reg:SI 17 s1)) (nil)))");
    auto def0 = ParsePatternAndNotes(neg.rpo_blocks[0].instructions[1]);
    auto def1 = ParsePatternAndNotes(neg.rpo_blocks[0].instructions[2]);
    ASSERT_TRUE(def0.ok() && def1.ok()) << neg.FormatSummary();
    EXPECT_TRUE(def0->pattern.SetDest().IsHardReg()) << neg.FormatSummary();
    EXPECT_EQ(def0->pattern.SetDest().RegNo(), 3);
    EXPECT_TRUE(def1->pattern.SetDest().IsPseudoReg()) << neg.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest, SelectLocalDemotionSkipsMatchingMemberOfUnallocatedQuantity) {
  // Mirrors `local-alloc.c:1266-1300, 1855-1860`: when `target_qty` is left
  // unallocated by `local_alloc` (`sim_hr[first_reg] < 0`, e.g., a call-crossing
  // single-block pseudo targeting a callee-saved GPR), an already-matching
  // sibling pseudo inside `target_qty` must NOT be needlessly demoted to a raw
  // hard register unless doing so strictly reduces `total_mismatches` (positive),
  // whereas when the sibling itself mismatches and demotion strictly reduces
  // mismatches, demotion still proceeds (negative/contrast).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_case = [&](bool make_target_unallocated_with_matching_member) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.sideband.max_regno = 72;

    RtlBasicBlock b0;
    b0.id = 0;
    if (make_target_unallocated_with_matching_member) {
      // Single-block `$f0 (32)` dies into a call-crossing FP pseudo in `$f20 (52)`
      // (occupying callee-saved `$f20..$f30` across the call so `local_alloc`
      // leaves the call-crossing quantity unallocated for `global_alloc`), while
      // the pre-call FP temp in `$f0` already matches `$f0` (should stay pseudo).
      b0.AddPatternOnly("(set (reg:SF 32 $f0) (plus:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))");
      b0.AddPatternOnly(
          "(set (reg:SF 52 $f20) (plus:SF (reg:SF 32 $f0) (reg:SF 44 $f12))) "
          "(expr_list:REG_DEAD (reg:SF 32 $f0) (nil))");
      b0.AddPatternOnly(
          "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Cal\"))) "
          "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
      b0.AddPatternOnly(
          "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 52 $f20) (reg:SF 46 $f14))) "
          "(expr_list:REG_DEAD (reg:SF 52 $f20) (nil))");
      b0.AddPatternOnly("(use (reg/i:SF 32 $f0))");
    } else {
      // Mismatched pair: call-return pinned `$v0` dies into `$v1`, giving
      // `qty_phys_sugg = $v0` so `$v1` steals `$v0` from the next def -> 2
      // mismatches, strictly reduced to 0 by demoting one member.
      b0.AddPatternOnly(
          "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Cal\"))) "
          "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
      b0.AddPatternOnly(
          "(set (reg:SI 3 v1) (plus:SI (reg:SI 2 v0) (const_int 1))) "
          "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
      b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 16 s0) (const_int 7)))");
      b0.AddPatternOnly(
          "(set (mem:SI (reg:SI 17 s1)) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
      b0.AddPatternOnly(
          "(set (mem:SI (plus:SI (reg:SI 17 s1) (const_int 4))) (reg:SI 3 v1)) "
          "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
      b0.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
      b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    }
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return InvertAlterReg(cfg, o2_prof, 72);
  };

  // Positive: already-matching call-crossing member (`$f20`, `instructions[1]`)
  // of `local_alloc`-unallocated `target_qty` stays a lifted pseudo rather than
  // being needlessly demoted to raw hard reg `$f20`.
  const RtlControlFlowGraph pos = run_case(/*make_target_unallocated_with_matching_member=*/true);
  auto p1 = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[1]);
  ASSERT_TRUE(p1.ok()) << pos.FormatSummary();
  EXPECT_TRUE(p1->pattern.SetDest().IsPseudoReg()) << pos.FormatSummary();

  // Negative/contrast: mismatched `v1`/`v0` conflict still demotes to resolve mismatch.
  const RtlControlFlowGraph neg = run_case(/*make_target_unallocated_with_matching_member=*/false);
  auto n1 = ParsePatternAndNotes(neg.rpo_blocks[0].instructions[1]);
  auto n2 = ParsePatternAndNotes(neg.rpo_blocks[0].instructions[2]);
  ASSERT_TRUE(n1.ok() && n2.ok()) << neg.FormatSummary();
  EXPECT_TRUE(n1->pattern.SetDest().IsHardReg() || n2->pattern.SetDest().IsHardReg())
      << neg.FormatSummary();
}

TEST_F(InvertAlterRegTest, AssignPseudosStripsSelfSetPseudoRegDeadWhilePreservingNonSelfDead) {
  // Mirrors `flow.c:2506-2515` (`!dead_or_set_p`): when one sibling branch
  // (`B2`) carries `(REG_DEAD t0)` on an in-place RMW of `t0` while the other
  // sibling (`B1`) preserves `t0` without `REG_DEAD` into the same join `B3`,
  // union-find merges `B0`'s def and `B3`'s use into a single pseudo `P`;
  // `AssignPseudosAndRewriteCfg` must strip the stale self-set `(REG_DEAD P)`
  // on `B2` (positive) while keeping non-self `(REG_DEAD Q)` intact (contrast).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"}};
  hooks_.ApplyCompilationProfile(o2_prof);

  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kGreg;
  cfg.rpo_blocks.resize(4);
  cfg.rpo_blocks[0].id = 0;
  cfg.rpo_blocks[0].successors = {1, 2};
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 5 a1) (const_int 2)))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (pc) (if_then_else (eq:SI (reg:SI 6 a2) (const_int 0)) (label_ref L2) (pc))) "
      "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))");

  cfg.rpo_blocks[1].id = 1;
  cfg.rpo_blocks[1].predecessors = {0};
  cfg.rpo_blocks[1].successors = {3};
  cfg.rpo_blocks[1].AddPatternOnly(
      "(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (reg:SI 9 t1))) "
      "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))");
  cfg.rpo_blocks[1].AddPatternOnly("(set (pc) (label_ref L3))");

  cfg.rpo_blocks[2].id = 2;
  cfg.rpo_blocks[2].has_label = true;
  cfg.rpo_blocks[2].predecessors = {0};
  cfg.rpo_blocks[2].successors = {3};
  // Stale `(REG_DEAD (reg:SI 8 t0))` alongside valid non-self `(REG_DEAD (reg:SI 9 t1))`.
  cfg.rpo_blocks[2].AddPatternOnly(
      "(set (reg:SI 8 t0) (xor:SI (reg:SI 8 t0) (reg:SI 9 t1))) "
      "(expr_list:REG_DEAD (reg:SI 8 t0) (expr_list:REG_DEAD (reg:SI 9 t1) (nil)))");

  cfg.rpo_blocks[3].id = 3;
  cfg.rpo_blocks[3].has_label = true;
  cfg.rpo_blocks[3].predecessors = {1, 2};
  cfg.rpo_blocks[3].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (reg:SI 8 t0)) (expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
  cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:SI 2 v0))");
  SyncAllBlocks(&cfg);

  const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
  ASSERT_EQ(lifted.rpo_blocks.size(), 4u);
  auto p_b2 = ParsePatternAndNotes(lifted.rpo_blocks[2].instructions[0]);
  ASSERT_TRUE(p_b2.ok()) << lifted.FormatSummary();
  ASSERT_TRUE(p_b2->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
  const int p_self = p_b2->pattern.SetDest().RegNo();
  const int p_other = p_b2->pattern.SetSrc().children[1].RegNo();
  ASSERT_NE(p_self, p_other);
  bool has_self_dead = false;
  bool has_other_dead = false;
  for (const RtlRegNote& n : p_b2->reg_notes) {
    if (n.kind == RtlMachineMode::kRegDead && n.datum.IsPseudoReg()) {
      if (n.datum.RegNo() == p_self) has_self_dead = true;
      if (n.datum.RegNo() == p_other) has_other_dead = true;
    }
  }
  EXPECT_FALSE(has_self_dead) << lifted.rpo_blocks[2].instructions[0];
  EXPECT_TRUE(has_other_dead) << lifted.rpo_blocks[2].instructions[0];
}

TEST_F(InvertAlterRegTest, CoalesceUsesSimViewSched1AchievabilityAcrossFoldedSpillReload) {
  // Mirrors `sched.c:2469-2501` (`birthing_insn_p`) + `reload1.c`: in `B1`, a
  // cross-block spill reload `mem[sp+24] -> t3` sits immediately before its
  // `-mips1` ALU consumer `v1 = v1 + t3` (so the unfolded raw `*out` CFG fails
  // `ArePreAllocBlocksSched1Achievable` due to the unfilled load-delay slot,
  // whereas `view.sim_cfg` folds the spill load into `v1 = v1 + p_spill`).
  // - Positive (`v0_before_v1=true`): in `sim_view`, `B1`'s `[set v0, set v1]`
  //   before the branch is `kSched1`-unachievable while `v0` is single-set
  //   (`birthing`) ahead of multi-set `v1`; `IsSimViewBlocksSched1Achievable`
  //   detects that coalescing `B1`'s local `v0` into global `v0` restores
  //   `kSched1` achievability on `trial_view` and merges them into one pseudo.
  // - Negative (`v0_before_v1=false`): `[set v1, set v0]` is already
  //   `kSched1`-achievable on `sim_view`, so local `v0` and global `v0` stay
  //   distinct pseudos.
  const CompilationProfile o2_mips1{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"},
  };
  auto run_case = [&](bool v0_before_v1) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 7, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {3, 4, 5, 6, 7, 29, 31};
    cfg.sideband.basic_block_live_at_start[2] = {2, 3, 29, 31};
    cfg.sideband.basic_block_live_at_start[3] = {2, 3, 29, 31};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 9)))");
    b0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 2 v0)) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    b0.AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 5 a1) (const_int 2)))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.successors = {3, 2};
    // Disjoint local `$v0` (`p_loc`) dying inside `B1` (`v1` is live-through,
    // conflicting with `$v0` so `global_alloc` places `v1` in `$v1`).
    b1.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 3)))");
    b1.AddPatternOnly(
        "(set (mem:SI (reg:SI 4 a0)) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    // Unfilled `-mips1` spill reload-use pair (fails raw `kSched1`, folded in `sim_view`).
    b1.AddPatternOnly("(set (reg:SI 11 t3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))");
    b1.AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (reg:SI 11 t3)))");
    const char* set_v0 =
        "(set (reg:SI 2 v0) (xor:SI (reg:SI 5 a1) (reg:SI 7 a3))) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (expr_list:REG_DEAD (reg:SI 7 a3) (nil)))";
    const char* set_v1 =
        "(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (reg:SI 6 a2))) "
        "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))";
    b1.AddPatternOnly(v0_before_v1 ? set_v0 : set_v1);
    b1.AddPatternOnly(v0_before_v1 ? set_v1 : set_v0);
    b1.AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L3) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.predecessors = {1};
    b2.successors = {3};
    b2.AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (const_int 1)))");
    b2.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b3;
    b3.id = 3;
    b3.has_label = true;
    b3.predecessors = {1, 2};
    b3.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1))) "
        "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
    b3.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b3.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2), std::move(b3)};
    return InvertAlterReg(cfg, o2_mips1, 72);
  };

  {
    const RtlControlFlowGraph pos = run_case(/*v0_before_v1=*/true);
    auto loc_def = ParsePatternAndNotes(pos.rpo_blocks[1].instructions[0]);
    auto glob_def = ParsePatternAndNotes(pos.rpo_blocks[1].instructions[4]);
    ASSERT_TRUE(loc_def.ok() && glob_def.ok()) << pos.FormatSummary();
    ASSERT_TRUE(loc_def->pattern.SetDest().IsPseudoReg()) << pos.FormatSummary();
    ASSERT_TRUE(glob_def->pattern.SetDest().IsPseudoReg()) << pos.FormatSummary();
    EXPECT_EQ(loc_def->pattern.SetDest().RegNo(), glob_def->pattern.SetDest().RegNo())
        << pos.FormatSummary();
  }
  {
    const RtlControlFlowGraph neg = run_case(/*v0_before_v1=*/false);
    auto loc_def = ParsePatternAndNotes(neg.rpo_blocks[1].instructions[0]);
    auto glob_def = ParsePatternAndNotes(neg.rpo_blocks[1].instructions[5]);
    ASSERT_TRUE(loc_def.ok() && glob_def.ok()) << neg.FormatSummary();
    ASSERT_TRUE(loc_def->pattern.SetDest().IsPseudoReg()) << neg.FormatSummary();
    ASSERT_TRUE(glob_def->pattern.SetDest().IsPseudoReg()) << neg.FormatSummary();
    EXPECT_NE(loc_def->pattern.SetDest().RegNo(), glob_def->pattern.SetDest().RegNo())
        << neg.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest,
       ProjectMultiSetParallelOutputSpillAndPartialSubregGuardPositiveAndNegative) {
  // Mirrors `reload1.c:2928-2970, 5186-5258, 5641` + `sched.c:2469-2501`:
  // 1. Multi-`SET` `PARALLEL` `divmodsi4` writing hard reg `$t3` followed by
  //    spill store `[sp+24] = $t3` (`t3` reloaded in `B3`):
  //    `ProjectReloadSpillSlotsInSimBlock` uses `FindMutableSetForRegInPattern`
  //    and `CheckInsnHardRegReadWrite` to fold `[sp+24] = $t3` into
  //    `divmodsi4`'s quotient `SET`, keeping `sim_view` `kSched1`-achievable so
  //    `InvertAlterReg` coalesces `B1`'s local `$v0` with global `$v0` when
  //    `[set v0, set v1]` needs `birthing_insn_p` suppression (positive) and
  //    leaves them distinct when `[set v1, set v0]` is already achievable
  //    (negative).
  // 2. Partial-word overwrite `(set (reg:SI 10 t2) ...)` after a `DI` spill
  //    load `(set (reg:DI 10 t2) (mem:DI [sp+32]))` must NOT falsely mark the
  //    full `DI` span `{t2, t3}` overwritten in `CheckInsnHardRegReadWrite`,
  //    preserving the live high-word read `(reg:SI 11 t3)`.
  const CompilationProfile o2_mips1{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"},
  };

  auto run_divmod_spill_case = [&](bool v0_before_v1) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 7, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {3, 4, 5, 6, 7, 29, 31};
    cfg.sideband.basic_block_live_at_start[2] = {2, 3, 29, 31};
    cfg.sideband.basic_block_live_at_start[3] = {2, 3, 29, 31};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    // Define `$v1` live across a local `$v0` def/use in `B0` so `global_alloc`
    // always conflicts `$v1` with `$v0` (`$v1` gets `$3`, `$v0` gets `$2`).
    b0.AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 5 a1) (const_int 2)))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 9)))");
    b0.AddPatternOnly(
        "(set (mem:SI (reg:SI 4 a0)) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.successors = {3, 2};
    // Local `$v0` (`p_loc`) dying at `*a0 = v0`, followed by `v1 += 1` (raising
    // `set_v1`'s backward `sched1` priority to `2` to match coalesced `set_v0`),
    // `[set_v0, set_v1]`, and a multi-`SET` `PARALLEL` `divmodsi4` reading `$v1`
    // followed immediately by its big-endian output spill store `[sp+28] = $t3`
    // (`35`-cycle `-mips1` latency stalls raw `sim_view` unless folded by
    // `FindMutableSetForRegInPattern`).
    b1.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 3)))");
    b1.AddPatternOnly(
        "(set (mem:SI (reg:SI 4 a0)) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    b1.AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (const_int 1)))");
    const char* set_v0 =
        "(set (reg:SI 2 v0) (xor:SI (reg:SI 5 a1) (reg:SI 7 a3))) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (expr_list:REG_DEAD (reg:SI 7 a3) (nil)))";
    const char* set_v1 =
        "(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (reg:SI 6 a2))) "
        "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))";
    b1.AddPatternOnly(v0_before_v1 ? set_v0 : set_v1);
    b1.AddPatternOnly(v0_before_v1 ? set_v1 : set_v0);
    b1.AddPatternOnly(
        "(parallel[ (set (reg:SI 11 t3) (div:SI (reg:SI 3 v1) (reg:SI 4 a0))) "
        "(set (reg:SI 8 t0) (mod:SI (reg:SI 3 v1) (reg:SI 4 a0))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] ) "
        "(expr_list:REG_UNUSED (reg:SI 8 t0) (nil))");
    b1.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 11 t3)) "
        "(expr_list:REG_DEAD (reg:SI 11 t3) (nil))");
    b1.AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L3) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.predecessors = {1};
    b2.successors = {3};
    b2.AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (const_int 1)))");
    b2.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b3;
    b3.id = 3;
    b3.has_label = true;
    b3.predecessors = {1, 2};
    b3.AddPatternOnly("(set (reg:SI 11 t3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    b3.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1))) "
        "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
    b3.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg/i:SI 2 v0) (reg:SI 11 t3)))");
    b3.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b3.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2), std::move(b3)};
    return InvertAlterReg(cfg, o2_mips1, 72);
  };

  {
    const RtlControlFlowGraph pos = run_divmod_spill_case(/*v0_before_v1=*/true);
    auto loc_def = ParsePatternAndNotes(pos.rpo_blocks[1].instructions[0]);
    auto glob_def = ParsePatternAndNotes(pos.rpo_blocks[1].instructions[3]);
    ASSERT_TRUE(loc_def.ok() && glob_def.ok()) << pos.FormatSummary();
    ASSERT_TRUE(loc_def->pattern.SetDest().IsPseudoReg()) << pos.FormatSummary();
    ASSERT_TRUE(glob_def->pattern.SetDest().IsPseudoReg()) << pos.FormatSummary();
    EXPECT_EQ(loc_def->pattern.SetDest().RegNo(), glob_def->pattern.SetDest().RegNo())
        << pos.FormatSummary();
  }
  {
    const RtlControlFlowGraph neg = run_divmod_spill_case(/*v0_before_v1=*/false);
    auto loc_def = ParsePatternAndNotes(neg.rpo_blocks[1].instructions[0]);
    auto glob_def = ParsePatternAndNotes(neg.rpo_blocks[1].instructions[4]);
    ASSERT_TRUE(loc_def.ok() && glob_def.ok()) << neg.FormatSummary();
    ASSERT_TRUE(loc_def->pattern.SetDest().IsPseudoReg()) << neg.FormatSummary();
    ASSERT_TRUE(glob_def->pattern.SetDest().IsPseudoReg()) << neg.FormatSummary();
    EXPECT_NE(loc_def->pattern.SetDest().RegNo(), glob_def->pattern.SetDest().RegNo())
        << neg.FormatSummary();
  }

  // Part 2: partial-word vs split full-word overwrite after a `DI` output spill
  // store `(set (mem:DI [sp+32]) (reg:DI 10 t2))` (no `REG_DEAD`):
  // - Positive (split full overwrite: `t2 = ...; t3 = ...; *a0 = t3`):
  //   `HardRegUsedLaterBeforeDef` clears both `{10, 11}` across the two `SI`
  //   writes before the read of `t3`, so Step 1b folds `[sp+32] = t2` into the
  //   `mult:DI` producer and `InvertAlterReg` coalesces `B1`'s `$v0` webs.
  // - Negative (partial overwrite only: `t2 = ...; *a0 = t3` with `t3` still
  //   holding the spilled high word): `HardRegUsedLaterBeforeDef` sees bit 11
  //   read before full overwrite and Step 1b refuses to fold across the partial
  //   overwrite, leaving `[sp+32] = t2` unfolded so `B1` does not coalesce `$v0`.
  auto run_di_partial_vs_full_overwrite = [&](bool full_split_overwrite) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 7, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {3, 4, 5, 6, 7, 29, 31};
    cfg.sideband.basic_block_live_at_start[2] = {2, 3, 29, 31};
    cfg.sideband.basic_block_live_at_start[3] = {2, 3, 29, 31};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 5 a1) (const_int 2)))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 9)))");
    b0.AddPatternOnly(
        "(set (mem:SI (reg:SI 4 a0)) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.successors = {3, 2};
    b1.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 3)))");
    b1.AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (const_int 1)))");
    b1.AddPatternOnly(
        "(set (mem:SI (reg:SI 4 a0)) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    b1.AddPatternOnly(
        "(set (reg:SI 2 v0) (xor:SI (reg:SI 5 a1) (reg:SI 7 a3))) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (expr_list:REG_DEAD (reg:SI 7 a3) (nil)))");
    b1.AddPatternOnly(
        "(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (reg:SI 6 a2))) "
        "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
    b1.AddPatternOnly(
        "(set (reg:DI 8 t0) (mult:DI (sign_extend:DI (reg:SI 2 v0)) "
        "(sign_extend:DI (reg:SI 3 v1))))");
    b1.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:DI 8 t0))");
    b1.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 2 v0) (const_int 1)))");
    if (full_split_overwrite) {
      b1.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 8 t0) (const_int 2)))");
    }
    b1.AddPatternOnly(
        "(set (reg:SI 12 t4) (plus:SI (reg:SI 2 v0) (const_int 7))) "
        "(expr_list:REG_UNUSED (reg:SI 12 t4) (nil))");
    b1.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 4))) (reg:SI 9 t1)) "
        "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))");
    b1.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 12))) (reg:SI 8 t0)) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    b1.AddPatternOnly("(set (reg:DI 10 t2) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 32))))");
    b1.AddPatternOnly(
        "(set (mem:DI (plus:SI (reg:SI 4 a0) (const_int 16))) (reg:DI 10 t2)) "
        "(expr_list:REG_DEAD (reg:DI 10 t2) (nil))");
    b1.AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L3) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.predecessors = {1};
    b2.successors = {3};
    b2.AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (const_int 1)))");
    b2.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b3;
    b3.id = 3;
    b3.has_label = true;
    b3.predecessors = {1, 2};
    b3.AddPatternOnly("(set (reg:DI 8 t0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 32))))");
    b3.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1))) "
        "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
    b3.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg/i:SI 2 v0) (reg:SI 9 t1)))");
    b3.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b3.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2), std::move(b3)};
    return InvertAlterReg(cfg, o2_mips1, 72);
  };
  {
    const RtlControlFlowGraph pos = run_di_partial_vs_full_overwrite(/*full_split_overwrite=*/true);
    auto loc_def = ParsePatternAndNotes(pos.rpo_blocks[1].instructions[0]);
    auto glob_def = ParsePatternAndNotes(pos.rpo_blocks[1].instructions[3]);
    ASSERT_TRUE(loc_def.ok() && glob_def.ok()) << pos.FormatSummary();
    ASSERT_TRUE(loc_def->pattern.SetDest().IsPseudoReg()) << pos.FormatSummary();
    ASSERT_TRUE(glob_def->pattern.SetDest().IsPseudoReg()) << pos.FormatSummary();
    EXPECT_EQ(loc_def->pattern.SetDest().RegNo(), glob_def->pattern.SetDest().RegNo())
        << pos.FormatSummary();
  }
  {
    const RtlControlFlowGraph neg =
        run_di_partial_vs_full_overwrite(/*full_split_overwrite=*/false);
    auto loc_def = ParsePatternAndNotes(neg.rpo_blocks[1].instructions[0]);
    auto glob_def = ParsePatternAndNotes(neg.rpo_blocks[1].instructions[3]);
    ASSERT_TRUE(loc_def.ok() && glob_def.ok()) << neg.FormatSummary();
    ASSERT_TRUE(loc_def->pattern.SetDest().IsPseudoReg()) << neg.FormatSummary();
    ASSERT_TRUE(glob_def->pattern.SetDest().IsPseudoReg()) << neg.FormatSummary();
    EXPECT_NE(loc_def->pattern.SetDest().RegNo(), glob_def->pattern.SetDest().RegNo())
        << neg.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest,
       SelectLocalDemotionRejectsSplitThatIncreasesUnallocWithoutReducingMismatches) {
  // Mirrors `local-alloc.c:1469-1565, 2158-2217` + `SelectLocalDemotionWithModel`:
  // with `frame_pointer_needed = true` (`$30` fixed), `$16..$22` occupied by
  // high-ref call-crossing locals, and `$2..$15` occupied by high-ref
  // non-call-crossing locals, only `$23 (s7)` and `$24 (t8)` remain free:
  // - Call-crossing `B = {b0}` in `$23 (s7)` crosses three calls (`n_refs = 12
  //   <= 4 * 3`, not caller-save profitable) and dies right before `p1a` is
  //   born; `B` strictly outranks combined
  //   `A = {p0a($24), p0b($24), p1a($23), p1b($23)}`.
  // - Combined `A` crosses `Cal1` via `p1b` (`n_refs = 8 > 4 * 1`, caller-save
  //   profitable) and overlaps `B` during `{p0a, p0b}`, so `B` takes `$23` (0
  //   mismatches) and `A` takes `$24` (`p0a, p0b` match; `p1a, p1b` mismatch ->
  //   `total_mismatches = 2`, `unalloc_locals = 0`).
  // - Demoting clean `p1a -> $23` splits `A` into `{p0a($24), p0b($24)}` (which
  //   gets Pass-1 `phys_sugg = $23` from `p1a`, steals `$23` in Pass 1 before
  //   `B` runs in Pass 2, causing 2 mismatches on `p0a, p0b` and evicting `B`
  //   into `unalloc_locals`) and `{p1b($23)}`: `total_mismatches` stays `2`
  //   while `unalloc_locals.size()` rises `0 -> 1`.
  // - Without the monotonic `(total_mismatches, unalloc_locals.size())` guard,
  //   clean `p1a` (`not_clean = 0`) would outrank `REG_EQUIV`-annotated `p0b`
  //   (`not_clean = 1`) and be demoted. With the guard, `p1a` is rejected and
  //   `p0b -> $24` is demoted instead (resolving all mismatches to `0`), keeping
  //   `p0a`, `p1a`, `p1b`, and `b0` lifted as pseudos.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-fno-schedule-insns"}};
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kGreg;
  cfg.sideband.frame_pointer_needed = true;
  cfg.sideband.frame_size_bytes = 8;
  cfg.sideband.outgoing_args_size = 16;
  cfg.sideband.saved_gpr_regnos = {30, 31};
  cfg.sideband.max_regno = 72;
  cfg.sideband.basic_block_live_at_start[0] = {29, 30, 31};

  RtlBasicBlock b0;
  b0.id = 0;
  b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))");
  b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 31 ra))");
  b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 30 $fp))");
  // Occupy `$16..$22` with high-ref (`n_refs = 20`) call-crossing block-locals
  // so they always allocate first into `$16..$22`.
  for (int r = 16; r <= 22; ++r) {
    b0.AddPatternOnly(absl::StrCat("(set (reg:SI ", r, " r", r,
                                   ") (plus:SI (reg:SI 30 $fp) (const_int ", r, ")))"));
  }
  // Call-crossing `B = {b0}` in `$23 (s7)` crossing 3 calls (`n_refs = 12 <=
  // 4 * 3`, not caller-save profitable, strictly higher priority than `A`).
  const size_t b0_idx = b0.instructions.size();
  b0.AddPatternOnly("(set (reg:SI 23 s7) (plus:SI (reg:SI 30 $fp) (const_int 2)))");
  for (int k = 0; k < 10; ++k) {
    b0.AddPatternOnly(absl::StrCat("(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int ", 100 + k * 4,
                                   "))) (reg:SI 23 s7))"));
  }
  // Three calls crossed by `$16..$22` and `B`.
  b0.AddPatternOnly(
      "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Cal0a\"))) "
      "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
  b0.AddPatternOnly(
      "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Cal0b\"))) "
      "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
  b0.AddPatternOnly(
      "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Cal0c\"))) "
      "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
  // Occupy `$2..$15` with high-ref (`n_refs = 16`) non-call-crossing
  // block-locals; place their 14 extra stores inside `p0a`'s span.
  for (int r = 2; r <= 15; ++r) {
    b0.AddPatternOnly(absl::StrCat("(set (reg:SI ", r, " r", r,
                                   ") (plus:SI (reg:SI 30 $fp) (const_int ", 100 + r, ")))"));
  }
  // Chain `A = {p0a($24), p0b($24), p1a($23), p1b($23)}`: `p0a`, `p0b`, `p1b`
  // carry `REG_EQUIV` (`not_clean = 1`), leaving `p1a` as the sole clean
  // (`not_clean = 0`) member.
  const size_t p0a_idx = b0.instructions.size();
  b0.AddPatternOnly(
      "(set (reg:SI 24 t8) (plus:SI (reg:SI 30 $fp) (const_int 1))) "
      "(expr_list:REG_EQUIV (const_int 11) (nil))");
  for (int r = 2; r <= 15; ++r) {
    for (int k = 0; k < 14; ++k) {
      b0.AddPatternOnly(absl::StrCat("(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int ",
                                     400 + r * 64 + k * 4, "))) (reg:SI ", r, " r", r, "))"));
    }
  }
  const size_t p0b_idx = b0.instructions.size();
  b0.AddPatternOnly(
      "(set (reg:SI 24 t8) (plus:SI (reg:SI 24 t8) (const_int 2))) "
      "(expr_list:REG_DEAD (reg:SI 24 t8) (expr_list:REG_EQUIV (const_int 22) (nil)))");
  // `B` (`$23 s7`) dies right before `p1a`, overlapping `{p0a, p0b}` while
  // freeing `$23` for `{p1a, p1b}`.
  b0.AddPatternOnly(
      "(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 144))) (reg:SI 23 s7)) "
      "(expr_list:REG_DEAD (reg:SI 23 s7) (nil))");
  // Clean member `p1a` (`$23`, `not_clean = 0`): demoting `p1a -> $23` gives
  // `{p0a, p0b}` Pass-1 `phys_sugg = $23`, stealing `$23` and evicting `B`.
  const size_t p1a_idx = b0.instructions.size();
  b0.AddPatternOnly(
      "(set (reg:SI 23 s7) (plus:SI (reg:SI 24 t8) (const_int 5))) "
      "(expr_list:REG_DEAD (reg:SI 24 t8) (nil))");
  // Final member `p1b` (`$23`, `REG_EQUIV` -> `not_clean = 1`) crossing `Cal1`.
  const size_t p1b_idx = b0.instructions.size();
  b0.AddPatternOnly(
      "(set (reg:SI 23 s7) (xor:SI (reg:SI 23 s7) (const_int 3))) "
      "(expr_list:REG_DEAD (reg:SI 23 s7) (expr_list:REG_EQUIV (const_int 77) (nil)))");
  // Consume `$2..$15` right before `Cal1`.
  for (int r = 2; r <= 15; ++r) {
    b0.AddPatternOnly(absl::StrCat("(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int ", 200 + r * 4,
                                   "))) (reg:SI ", r, " r", r, ")) (expr_list:REG_DEAD (reg:SI ", r,
                                   " r", r, ") (nil))"));
  }
  b0.AddPatternOnly(
      "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Cal1\"))) "
      "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
  b0.AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 23 s7))) "
      "(expr_list:REG_DEAD (reg:SI 23 s7) (nil))");
  // Extra stores + post-call deaths of `$16..$22` (`n_refs = 20`).
  for (int r = 16; r <= 22; ++r) {
    for (int k = 0; k < 18; ++k) {
      b0.AddPatternOnly(absl::StrCat("(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int ",
                                     3000 + (r - 16) * 80 + k * 4, "))) (reg:SI ", r, " r", r,
                                     "))"));
    }
    b0.AddPatternOnly(absl::StrCat("(set (reg/i:SI 2 v0) (plus:SI (reg/i:SI 2 v0) (reg:SI ", r,
                                   " r", r, "))) (expr_list:REG_DEAD (reg:SI ", r, " r", r,
                                   ") (nil))"));
  }
  b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
  b0.SyncRtlInsnsFromInstructions();
  cfg.rpo_blocks = {std::move(b0)};

  const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
  auto p0a_parsed = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[p0a_idx]);
  auto p0b_parsed = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[p0b_idx]);
  auto p1a_parsed = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[p1a_idx]);
  auto p1b_parsed = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[p1b_idx]);
  auto b0_parsed = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[b0_idx]);
  ASSERT_TRUE(p0a_parsed.ok() && p0b_parsed.ok() && p1a_parsed.ok() && p1b_parsed.ok() &&
              b0_parsed.ok())
      << lifted.FormatSummary();
  EXPECT_TRUE(p0a_parsed->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
  EXPECT_TRUE(p0b_parsed->pattern.SetDest().IsHardReg()) << lifted.FormatSummary();
  EXPECT_TRUE(p1a_parsed->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
  EXPECT_TRUE(p1b_parsed->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
  EXPECT_TRUE(b0_parsed->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
}

TEST_F(InvertAlterRegTest, ReconcilesNoConflictNotesAcrossHoistedAndSunkSubregSiblings) {
  // Mirrors `optabs.c:2485-2526` (`emit_no_conflict_block`):
  // - Positive: two interleaved `emit_no_conflict_block` sequences where
  //   `(subreg:SI (reg:DI 4 a0) 0) = 0` is hoisted BEFORE `$6`'s definition and
  //   `(subreg:SI (reg:DI 2 v0) 0) = 0` is sunk AFTER `$6` is overwritten by a
  //   subsequent `DI` load. `InvertAlterReg` must rewrite BOTH `REG_NO_CONFLICT`
  //   note datums to the exact `src` pseudo of their respective `(subreg ... 1)`
  //   sibling (neither hard reg `$6` nor the overwriting pseudo).
  // - Negative: when `(subreg ... 1)` carries no `REG_NO_CONFLICT` note, a
  //   separate `(subreg ... 0)` instruction is left untouched.
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000"}, {}};
  hooks_.ApplyCompilationProfile(o2_prof);

  auto run_case = [&](bool attach_nc_on_subreg1) {
    RtlControlFlowGraph raw;
    raw.pass = RtlPassKind::kGreg;
    const std::string nc6 = " (expr_list:REG_NO_CONFLICT (reg:SI 6 a2) (nil))";
    const std::string dead6_nc6 =
        attach_nc_on_subreg1
            ? " (expr_list:REG_DEAD (reg:SI 6 a2) (expr_list:REG_NO_CONFLICT (reg:SI 6 a2) (nil)))"
            : " (expr_list:REG_DEAD (reg:SI 6 a2) (nil))";
    raw.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(clobber (reg:DI 4 a0)) (insn_list:REG_LIBCALL (nil))",
                "(set (subreg:SI (reg:DI 4 a0) 0) (const_int 0))" + nc6,
                "(set (reg:SI 6 a2) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 8))))",
                "(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))",
                "(set (subreg:SI (reg:DI 2 v0) 1) (reg:SI 6 a2))" + dead6_nc6,
                "(set (reg:SI 6 a2) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 12))))",
                "(set (subreg:SI (reg:DI 4 a0) 1) (reg:SI 6 a2))" + dead6_nc6,
                "(set (reg:DI 6 a2) (mem:DI (plus:SI (reg:SI 30 $fp) (const_int 16))))",
                "(set (subreg:SI (reg:DI 2 v0) 0) (const_int 0))" + nc6,
                "(parallel[ (set (reg:DI 2 v0) (minus:DI (reg:DI 2 v0) (reg:DI 4 a0))) "
                "(clobber (reg:SI 8 t0)) ] ) "
                "(expr_list:REG_DEAD (reg:DI 4 a0) (expr_list:REG_UNUSED (reg:SI 8 t0) (nil)))",
                "(set (reg/i:DI 2 v0) (xor:DI (reg:DI 2 v0) (reg:DI 6 a2))) "
                "(expr_list:REG_DEAD (reg:DI 6 a2) (nil))",
                "(use (reg/i:DI 2 v0))",
            },
    });
    SyncAllBlocks(&raw);
    regclass_init();
    ctx_.MaterializeFromCfg(raw);
    const RtlControlFlowGraph cfg = ctx_.DematerializeToCfg(ctx_.GetInsns(), RtlPassKind::kGreg);
    return InvertAlterReg(cfg, o2_prof, 72);
  };

  auto extract_nc_regno = [](const RtlPatternAndNotes& pn) -> int {
    for (const RtlRegNote& note : pn.reg_notes) {
      if (note.kind == RtlMachineMode::kRegNoConflict && note.datum.IsReg()) {
        return note.datum.RegNo();
      }
    }
    return -1;
  };

  // Positive: hoisted `subreg 0` [1] matches `subreg 1` [6]'s src pseudo, and
  // sunk `subreg 0` [8] matches `subreg 1` [4]'s src pseudo (NOT `$6` or [7]'s `DI` pseudo).
  {
    const RtlControlFlowGraph lifted = run_case(/*attach_nc_on_subreg1=*/true);
    auto p1 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[1]);
    auto p4 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[4]);
    auto p6 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[6]);
    auto p8 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[8]);
    ASSERT_TRUE(p1.ok() && p4.ok() && p6.ok() && p8.ok()) << lifted.FormatSummary();
    ASSERT_TRUE(p4->pattern.SetSrc().IsPseudoReg());
    ASSERT_TRUE(p6->pattern.SetSrc().IsPseudoReg());
    const int src_v0 = p4->pattern.SetSrc().RegNo();
    const int src_a0 = p6->pattern.SetSrc().RegNo();
    EXPECT_NE(src_v0, src_a0);
    EXPECT_EQ(extract_nc_regno(*p1), src_a0) << lifted.FormatSummary();
    EXPECT_EQ(extract_nc_regno(*p6), src_a0) << lifted.FormatSummary();
    EXPECT_EQ(extract_nc_regno(*p8), src_v0) << lifted.FormatSummary();
    EXPECT_EQ(extract_nc_regno(*p4), src_v0) << lifted.FormatSummary();
  }

  // Negative: without `REG_NO_CONFLICT` on `subreg 1` siblings, hoisted [1] is
  // NOT reconciled against [6]'s source pseudo (remains hard reg 6).
  {
    const RtlControlFlowGraph lifted = run_case(/*attach_nc_on_subreg1=*/false);
    auto p1 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[1]);
    ASSERT_TRUE(p1.ok()) << lifted.FormatSummary();
    EXPECT_EQ(extract_nc_regno(*p1), 6) << lifted.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest,
       ReconcileNoConflictBlockNotesPreservesUnownedPseudosAndDistinctHardRegs) {
  // Mirrors `reload1.c:2309-2326` (`alter_reg`) + `optabs.c:2485-2526`:
  // - Positive 1: an unowned pre-existing pseudo (`reg_renumber[122] < 0`) left
  //   in `(REG_NO_CONFLICT (reg:SI 122))` on `(set (subreg:SI (reg:DI 2 v0) 1)
  //   (reg:SI 6 a2))` must NOT be overwritten with `$a2`'s lifted pseudo, and
  //   must satisfy live GCC `VerifyAlterRegRightInverse`.
  // - Positive 2: a hoisted `(subreg:SI (reg:DI 2 v0) 0)` carrying
  //   `(REG_NO_CONFLICT (reg:SI 7 a3))` (distinct hard reg `7 != 6`) must NOT be
  //   rewritten to `$a2`'s lifted pseudo, and must satisfy live GCC
  //   `VerifyAlterRegRightInverse`.
  // - Negative: when both `subreg 0` and `subreg 1` carry `(REG_NO_CONFLICT
  //   (reg:SI 6 a2))` matching `$a2`'s hard reg `6`, hoisted `subreg 0` IS
  //   reconciled to `$a2`'s lifted pseudo and passes `VerifyAlterRegRightInverse`.
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000"}, {}};
  hooks_.ApplyCompilationProfile(o2_prof);

  auto extract_nc_regno = [](const RtlPatternAndNotes& pn) -> int {
    for (const RtlRegNote& note : pn.reg_notes) {
      if (note.kind == RtlMachineMode::kRegNoConflict && note.datum.IsReg()) {
        return note.datum.RegNo();
      }
    }
    return -1;
  };

  auto build_cfg = [&](const std::string& nc_sub0, const std::string& nc_sub1) {
    RtlControlFlowGraph raw;
    raw.pass = RtlPassKind::kGreg;
    raw.sideband.max_regno = 123;
    raw.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))",
                "(set (subreg:SI (reg:DI 2 v0) 0) (const_int 0))" + nc_sub0,
                "(set (reg:SI 6 a2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))",
                "(set (subreg:SI (reg:DI 2 v0) 1) (reg:SI 6 a2))" + nc_sub1,
                "(set (reg:DI 2 v0) (reg:DI 2 v0)) "
                "(insn_list:REG_RETVAL (expr_list:REG_EQUAL (zero_extend:DI (reg:SI 6 a2)) (nil)))",
                "(set (reg/i:DI 2 v0) (reg:DI 2 v0))",
                "(use (reg/i:DI 2 v0))",
            },
    });
    SyncAllBlocks(&raw);
    regclass_init();
    ctx_.MaterializeFromCfg(raw);
    return ctx_.DematerializeToCfg(ctx_.GetInsns(), RtlPassKind::kGreg);
  };

  // Positive 1: unowned pseudo 122 in `REG_NO_CONFLICT` is preserved untouched.
  {
    const RtlControlFlowGraph cfg =
        build_cfg("", " (expr_list:REG_NO_CONFLICT (reg:SI 122) (nil))");
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    auto p3 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[3]);
    ASSERT_TRUE(p3.ok() && p3->pattern.SetSrc().IsPseudoReg()) << lifted.FormatSummary();
    EXPECT_EQ(extract_nc_regno(*p3), 122) << lifted.FormatSummary();
    EXPECT_NE(p3->pattern.SetSrc().RegNo(), 122) << lifted.FormatSummary();
    const RightInverseResult ver = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(ver.matches) << ver.diff_detail;
  }

  // Positive 2: distinct hard reg `$7 a3` on hoisted `subreg 0` is preserved.
  {
    const RtlControlFlowGraph cfg = build_cfg(" (expr_list:REG_NO_CONFLICT (reg:SI 7 a3) (nil))",
                                              " (expr_list:REG_NO_CONFLICT (reg:SI 6 a2) (nil))");
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    auto p1 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[1]);
    auto p3 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[3]);
    ASSERT_TRUE(p1.ok() && p3.ok() && p3->pattern.SetSrc().IsPseudoReg()) << lifted.FormatSummary();
    EXPECT_EQ(extract_nc_regno(*p1), 7) << lifted.FormatSummary();
    EXPECT_EQ(extract_nc_regno(*p3), p3->pattern.SetSrc().RegNo()) << lifted.FormatSummary();
    const RightInverseResult ver = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(ver.matches) << ver.diff_detail;
  }

  // Negative: matching hard reg `$6 a2` on hoisted `subreg 0` IS reconciled.
  {
    const RtlControlFlowGraph cfg = build_cfg(" (expr_list:REG_NO_CONFLICT (reg:SI 6 a2) (nil))",
                                              " (expr_list:REG_NO_CONFLICT (reg:SI 6 a2) (nil))");
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    auto p1 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[1]);
    auto p3 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[3]);
    ASSERT_TRUE(p1.ok() && p3.ok() && p3->pattern.SetSrc().IsPseudoReg()) << lifted.FormatSummary();
    EXPECT_EQ(extract_nc_regno(*p1), p3->pattern.SetSrc().RegNo()) << lifted.FormatSummary();
    EXPECT_EQ(extract_nc_regno(*p3), p3->pattern.SetSrc().RegNo()) << lifted.FormatSummary();
    const RightInverseResult ver = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(ver.matches) << ver.diff_detail;
  }
}

TEST_F(InvertAlterRegTest, PreservesUneliminatedSoftFpInMemEquivNotesWhenFpAllocatedToGprPseudo) {
  // Mirrors `reload1.c:3378-3381` (`eliminate_regs` skipped on `REG_NOTES` when
  // the insn pattern itself triggers no elimination): under `!fp_is_fixed`,
  // when `$30 $fp` is allocated to a GPR pseudo and the block accesses
  // `[sp+80]` (eliminated frame slot, no `$30+80` mem in patterns), a
  // `REG_EQUIV (mem:DI (+ $fp 80))` preserves soft `(reg:SI 30 $fp)`
  // unrewritten (positive). When a pattern in the block genuinely dereferences
  // `(mem:DI (+ $fp 80))`, `$30` inside `REG_EQUIV` IS lifted to the GPR
  // pointer pseudo (negative).
  CompilationProfile o1_prof;
  o1_prof.optimize_level = 1;
  o1_prof.c_flags = {"-O1", "-mips2"};

  auto run_case = [&](bool use_fp_mem_in_pattern) {
    RtlControlFlowGraph raw;
    raw.pass = RtlPassKind::kGreg;
    raw.sideband.frame_size_bytes = 96;
    raw.sideband.outgoing_args_size = 16;
    raw.sideband.frame_pointer_needed = false;
    raw.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 30 $fp) (plus:SI (reg:SI 4 a0) (const_int 5)))",
                use_fp_mem_in_pattern
                    ? "(set (reg:DI 2 v0) (mem:DI (plus:SI (reg:SI 30 $fp) (const_int 80))))"
                    : "(set (reg:DI 2 v0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 80))))",
                "(set (reg:DI 8 t0) (plus:DI (reg:DI 2 v0) (reg:DI 6 a2))) "
                "(expr_list:REG_EQUIV (mem:DI (plus:SI (reg:SI 30 $fp) (const_int 80))) (nil))",
                "(set (reg:SI 2 v0) (plus:SI (reg:SI 30 $fp) (subreg:SI (reg:DI 8 t0) 1))) "
                "(expr_list:REG_DEAD (reg:SI 30 $fp) (expr_list:REG_DEAD (reg:DI 8 t0) (nil)))",
                "(use (reg/i:SI 2 v0))",
            },
    });
    SyncAllBlocks(&raw);
    regclass_init();
    ctx_.MaterializeFromCfg(raw);
    const RtlControlFlowGraph cfg = ctx_.DematerializeToCfg(ctx_.GetInsns(), RtlPassKind::kGreg);
    return InvertAlterReg(cfg, o1_prof, 72);
  };

  auto extract_equiv_base_regno = [](const RtlPatternAndNotes& pn) -> int {
    for (const RtlRegNote& note : pn.reg_notes) {
      if (note.kind == RtlMachineMode::kRegEquiv && note.datum.op == RtlOp::kMem &&
          note.datum.children.size() == 1 && note.datum.children[0].op == RtlOp::kPlus &&
          note.datum.children[0].children.size() == 2 &&
          note.datum.children[0].children[0].IsReg()) {
        return note.datum.children[0].children[0].RegNo();
      }
    }
    return -1;
  };

  // Positive: uneliminated soft `$fp + 80` stays hard reg `30` while `$30`'s
  // GPR def lifts to a pseudo `>= 72`.
  {
    const RtlControlFlowGraph lifted = run_case(/*use_fp_mem_in_pattern=*/false);
    const auto p0 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[0]);
    const auto p2 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[2]);
    ASSERT_TRUE(p0.ok() && p2.ok()) << lifted.FormatSummary();
    ASSERT_TRUE(p0->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
    EXPECT_EQ(extract_equiv_base_regno(*p2), 30) << lifted.FormatSummary();
  }

  // Negative: genuine `$30`-pointer mem dereference lifts `$30` in `REG_EQUIV`
  // to the pointer pseudo.
  {
    const RtlControlFlowGraph lifted = run_case(/*use_fp_mem_in_pattern=*/true);
    const auto p0 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[0]);
    const auto p2 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[2]);
    ASSERT_TRUE(p0.ok() && p2.ok()) << lifted.FormatSummary();
    ASSERT_TRUE(p0->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
    EXPECT_EQ(extract_equiv_base_regno(*p2), p0->pattern.SetDest().RegNo())
        << lifted.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest, DemotesCrossBlockFallthroughFprInputReloadScratchPositiveAndNegative) {
  // Mirrors `reload1.c:3965-3981, 5186-5258`: a cross-bank callee-saved-GPR ->
  // call-used-FPR input reload `(set (reg:SF 38 $f6) (reg:SF 16 s0))` in `B0`
  // inherited across an unlabeled fallthrough `B0 -> B1` with no `REG_DEAD $f6`
  // is demoted back to physical `(reg:SF 38 $f6)` (positive); when `B1` has a
  // `CODE_LABEL`, reload inheritance cannot cross `B1`, so `$f6` remains a
  // pseudo (negative).
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_case = [&](bool b1_has_label) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 0;
    cfg.sideband.saved_gpr_regnos = {16};
    cfg.sideband.saved_fpr_regnos = {52};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {2, 1};
    b0.instructions = {
        "(set (reg:SF 16 s0) (reg:SF 4 a0)) (expr_list:REG_DEAD (reg:SF 4 a0) (nil))",
        "(set (reg:SF 52 $f20) (reg:SF 5 a1)) (expr_list:REG_DEAD (reg:SF 5 a1) (nil))",
        "(set (reg:SF 38 $f6) (reg:SF 16 s0))",
        "(set (reg:CC_FP 67 $fcr31) (lt:CC_FP (reg:SF 52 $f20) (reg:SF 38 $f6)))",
        "(set (pc) (if_then_else (eq:CC_FP (reg:CC_FP 67 $fcr31) (const_int 0)) "
        "(label_ref L2) (pc))) (expr_list:REG_DEAD (reg:CC_FP 67 $fcr31) (nil))",
    };
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = b1_has_label;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.instructions = {
        "(set (reg/i:SF 32 $f0) (minus:SF (reg:SF 52 $f20) (reg:SF 38 $f6))) "
        "(expr_list:REG_DEAD (reg:SF 16 s0) (expr_list:REG_DEAD (reg:SF 52 $f20) (nil)))",
        "(set (pc) (label_ref L2))",
    };
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0, 1};
    b2.instructions = {
        "(use (reg/i:SF 32 $f0))",
    };
    b2.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    return InvertAlterReg(cfg, o1_prof, 72);
  };

  const RtlControlFlowGraph pos = run_case(/*b1_has_label=*/false);
  EXPECT_NE(pos.rpo_blocks[0].instructions[2].find("(set (reg:SF 38 $f6) (reg:SF 16 s0))"),
            std::string::npos)
      << pos.FormatSummary();
  EXPECT_NE(pos.rpo_blocks[1].instructions[0].find("(minus:SF (reg:SF 72) (reg:SF 38 $f6))"),
            std::string::npos)
      << pos.FormatSummary();

  const RtlControlFlowGraph neg = run_case(/*b1_has_label=*/true);
  EXPECT_EQ(neg.rpo_blocks[0].instructions[2].find("(set (reg:SF 38 $f6)"), std::string::npos)
      << neg.FormatSummary();
}

TEST_F(InvertAlterRegTest, CrossBankFpMoveOnActiveDiWebAndSubwordUnificationPositiveAndNegative) {
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-G0", "-mips2", "-mcpu=r4000"}};

  // 1. `TryCollectActiveDiPairTokensForCrossBankMove`: a cross-bank `SF`
  //    GPR->FPR move touching one word of an active `DI` GPR web (`reg:DI 2 v0`,
  //    low word `reg:SF 3 v1`) keeps the cross-bank GPR source pinned as a bare
  //    hard reg WITHOUT pinning the `DI` web (positive); when the reaching GPR
  //    definition is a plain `SImode` web (not a `DI` pair), the mode mismatch
  //    pins BOTH the GPR definition and the cross-bank source (negative).
  {
    auto build_xbank_cfg = [](bool use_di_pair) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kGreg;
      cfg.sideband.frame_pointer_needed = false;
      RtlBasicBlock b0;
      b0.id = 0;
      b0.successors = {1};
      b0.instructions = {
          use_di_pair
              ? "(set (reg:DI 2 v0) (mem:DI (reg:SI 4 a0))) (expr_list:REG_DEAD (reg:SI 4 a0) "
                "(nil))"
              : "(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0))) (expr_list:REG_DEAD (reg:SI 4 a0) "
                "(nil))",
      };
      b0.SyncRtlInsnsFromInstructions();

      RtlBasicBlock b1;
      b1.id = 1;
      b1.has_label = true;
      b1.predecessors = {0};
      b1.instructions = {
          use_di_pair ? "(set (reg:SF 32 $f0) (reg:SF 3 v1))"
                      : "(set (reg:SF 32 $f0) (reg:SF 2 v0))",
          "(set (reg:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 44 $f12))) "
          "(expr_list:REG_DEAD (reg:SF 44 $f12) (nil))",
          "(set (mem:SF (reg:SI 6 a2)) (reg:SF 32 $f0)) (expr_list:REG_DEAD (reg:SF 32 $f0) (nil))",
          use_di_pair
              ? "(set (mem:DI (reg:SI 6 a2)) (reg:DI 2 v0)) "
                "(expr_list:REG_DEAD (reg:DI 2 v0) (expr_list:REG_DEAD (reg:SI 6 a2) (nil)))"
              : "(set (mem:SI (reg:SI 6 a2)) (reg:SI 2 v0)) "
                "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 6 a2) (nil)))",
          "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
      };
      b1.SyncRtlInsnsFromInstructions();
      cfg.rpo_blocks = {std::move(b0), std::move(b1)};
      return cfg;
    };

    const RtlControlFlowGraph pos =
        InvertAlterReg(build_xbank_cfg(/*use_di_pair=*/true), o1_prof, 72);
    auto def_di = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[0]);
    auto xbank = ParsePatternAndNotes(pos.rpo_blocks[1].instructions[0]);
    ASSERT_TRUE(def_di.ok() && xbank.ok()) << pos.FormatSummary();
    EXPECT_TRUE(def_di->pattern.SetDest().IsPseudoReg()) << pos.FormatSummary();
    EXPECT_TRUE(xbank->pattern.SetSrc().IsHardReg()) << pos.FormatSummary();
    EXPECT_EQ(xbank->pattern.SetSrc().RegNo(), 3) << pos.FormatSummary();

    const RtlControlFlowGraph neg =
        InvertAlterReg(build_xbank_cfg(/*use_di_pair=*/false), o1_prof, 72);
    auto neg_def = ParsePatternAndNotes(neg.rpo_blocks[0].instructions[0]);
    auto neg_xbank = ParsePatternAndNotes(neg.rpo_blocks[1].instructions[0]);
    ASSERT_TRUE(neg_def.ok() && neg_xbank.ok()) << neg.FormatSummary();
    EXPECT_TRUE(neg_def->pattern.SetDest().IsHardReg()) << neg.FormatSummary();
    EXPECT_TRUE(neg_xbank->pattern.SetSrc().IsHardReg()) << neg.FormatSummary();
  }

  // 2. `StepSetDestWrite` (`case RtlOp::kSubreg`, `flow.c:2560-2585`): outside
  //    an active `REG_NO_CONFLICT` libcall clobber, a strict subword write
  //    unifies with live unwritten sibling word(s) into the same `DI` pseudo
  //    even after a partial `REG_DEAD` kills the written word (positive);
  //    inside an active `REG_NO_CONFLICT` libcall clobber, it starts a
  //    distinct `DI` pseudo web (negative).
  auto run_subword_case = [&](bool inside_libcall_clobber) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1, 2};
    b0.instructions = {
        "(set (reg:DI 2 v0) (mem:DI (reg:SI 4 a0))) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(set (mem:SI (reg:SI 7 a3)) (subreg:SI (reg:DI 2 v0) 1)) "
        "(expr_list:REG_DEAD (reg:SI 3 v1) (expr_list:REG_DEAD (reg:SI 7 a3) (nil)))",
        "(set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) (label_ref L2) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
    };
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = false;
    b1.predecessors = {0};
    if (inside_libcall_clobber) {
      b1.instructions.push_back("(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))");
      b1.instructions.push_back(
          "(set (subreg:SI (reg:DI 2 v0) 1) (reg:SI 6 a2)) "
          "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
      b1.instructions.push_back("(set (subreg:SI (reg:DI 2 v0) 0) (const_int 0))");
      b1.instructions.push_back(
          "(set (reg:DI 2 v0) (reg:DI 2 v0)) "
          "(insn_list:REG_RETVAL (expr_list:REG_EQUAL (zero_extend:DI (reg:SI 6 a2)) (nil)))");
    } else {
      b1.instructions.push_back(
          "(set (subreg:SI (reg:DI 2 v0) 1) (reg:SI 6 a2)) "
          "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
    }
    b1.instructions.push_back("(set (reg/i:DI 2 v0) (reg:DI 2 v0))");
    b1.instructions.push_back("(use (reg/i:DI 2 v0))");
    b1.instructions.push_back("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0};
    b2.instructions = {
        "(set (reg/i:SI 2 v0) (subreg:SI (reg:DI 2 v0) 0))",
        "(use (reg/i:SI 2 v0))",
        "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
    };
    b2.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    return InvertAlterReg(cfg, o1_prof, 72);
  };
  {
    const RtlControlFlowGraph pos = run_subword_case(/*inside_libcall_clobber=*/false);
    auto d0 = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[0]);
    auto d1 = ParsePatternAndNotes(pos.rpo_blocks[1].instructions[0]);
    ASSERT_TRUE(d0.ok() && d1.ok()) << pos.FormatSummary();
    ASSERT_TRUE(d0->pattern.SetDest().IsPseudoReg()) << pos.FormatSummary();
    ASSERT_TRUE(d1->pattern.SetDest().IsSubreg()) << pos.FormatSummary();
    EXPECT_EQ(d1->pattern.SetDest().children[0].RegNo(), d0->pattern.SetDest().RegNo())
        << pos.FormatSummary();

    const RtlControlFlowGraph neg = run_subword_case(/*inside_libcall_clobber=*/true);
    auto nd0 = ParsePatternAndNotes(neg.rpo_blocks[0].instructions[0]);
    auto nd1 = ParsePatternAndNotes(neg.rpo_blocks[1].instructions[1]);
    ASSERT_TRUE(nd0.ok() && nd1.ok()) << neg.FormatSummary();
    ASSERT_TRUE(nd0->pattern.SetDest().IsPseudoReg()) << neg.FormatSummary();
    ASSERT_TRUE(nd1->pattern.SetDest().IsSubreg()) << neg.FormatSummary();
    EXPECT_NE(nd1->pattern.SetDest().children[0].RegNo(), nd0->pattern.SetDest().RegNo())
        << neg.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest,
       IncomingArgSpillSlotFallthroughAndMultiDefOutputChainDemotionPositiveAndNegative) {
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-G0", "-mips2"}};

  // 1. `FindProvenReloadSpillSlots` incoming arg + `IsFallthroughSingleDefScratch`:
  //    unmodified incoming-arg slot `sp+96` carrying `(use (mem:DI sp+96))`
  //    (never in `REG_EQUIV`) is recognized as a spill slot, and a single-def
  //    reload into `t1` inherited into an unlabeled single-pred fallthrough
  //    block `B1` demotes to bare `t1` (positive); with `B1.has_label = true`,
  //    cross-block fallthrough demotion does NOT fire (negative).
  auto run_fallthrough_case = [&](bool b1_has_label) {
    RtlControlFlowGraph cfg;
    cfg.sideband.frame_size_bytes = 80;
    cfg.sideband.saved_gpr_regnos = {16};
    cfg.sideband.frame_pointer_needed = false;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {2, 1};
    b0.instructions = {
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -80)))",
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))) (reg:SI 16 s0))",
        "(use (mem:DI (plus:SI (reg:SI 29 sp) (const_int 96))))",
        "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 96))))",
        "(set (reg:SI 2 v0) (ltu:SI (reg:SI 9 t1) (reg:SI 4 a0)))",
        "(set (pc) (if_then_else (ne:SI (reg:SI 2 v0) (const_int 0)) (label_ref L2) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
    };
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = b1_has_label;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.instructions = {
        "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 9 t1)))",
    };
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0, 1};
    b2.instructions = {
        "(set (reg/i:SI 2 v0) (reg:SI 16 s0)) (expr_list:REG_DEAD (reg:SI 16 s0) (nil))",
        "(use (reg/i:SI 2 v0))",
        "(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))))",
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 80)))",
        "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
    };
    b2.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    return InvertAlterReg(cfg, o1_prof, 72);
  };
  {
    const RtlControlFlowGraph pos = run_fallthrough_case(/*b1_has_label=*/false);
    EXPECT_NE(pos.rpo_blocks[0].instructions[3].find("(set (reg:SI 9 t1)"), std::string::npos)
        << pos.FormatSummary();
    EXPECT_NE(pos.rpo_blocks[1].instructions[0].find("(reg:SI 9 t1)"), std::string::npos)
        << pos.FormatSummary();

    const RtlControlFlowGraph neg = run_fallthrough_case(/*b1_has_label=*/true);
    EXPECT_EQ(neg.rpo_blocks[0].instructions[3].find("(set (reg:SI 9 t1)"), std::string::npos)
        << neg.FormatSummary();
  }

  // 2. `TryDemoteMultiDefSpillOutputChain` (`reload1.c:5186-5250, 6583-6640`):
  //    a multi-def `DImode` output-reload chain on `t0` preceded by an
  //    unrelated `(clobber (reg:SI 8 t0))` and followed by an inherited read of
  //    `t0` after the spill store demotes cleanly to bare `t0` (positive); when
  //    the spill store carries `(REG_DEAD (reg:DI 8 t0))`, it is NOT a
  //    multi-def output-reload chain and stays lifted as a pseudo (negative).
  auto run_multidef_case = [&](bool store_has_reg_dead) {
    RtlControlFlowGraph cfg;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.saved_gpr_regnos = {16};
    cfg.sideband.frame_pointer_needed = false;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.instructions = {
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -64)))",
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 16 s0))",
        "(parallel[ (set (reg:DI 14 t6) (plus:DI (reg:DI 4 a0) (const_int 1))) "
        "(clobber (reg:SI 8 t0)) ] ) (expr_list:REG_UNUSED (reg:SI 8 t0) (nil))",
        "(parallel[ (set (reg:DI 8 t0) (lshiftrt:DI (reg:DI 4 a0) (const_int 11))) "
        "(clobber (reg:SI 2 v0)) ] ) (expr_list:REG_UNUSED (reg:SI 2 v0) (nil))",
        "(set (mem:DI (reg:SI 29 sp)) (reg:DI 8 t0))",
        "(set (reg:DI 8 t0) (ior:DI (reg:DI 8 t0) (reg:DI 6 a2)))",
        store_has_reg_dead
            ? "(set (mem:DI (reg:SI 29 sp)) (reg:DI 8 t0)) (expr_list:REG_DEAD (reg:DI 8 t0) (nil))"
            : "(set (mem:DI (reg:SI 29 sp)) (reg:DI 8 t0))",
        "(set (reg:DI 10 t2) (mem:DI (reg:SI 29 sp)))",
        "(set (reg/i:DI 2 v0) (xor:DI (reg:DI 14 t6) (reg:DI 10 t2))) "
        "(expr_list:REG_DEAD (reg:DI 14 t6) (expr_list:REG_DEAD (reg:DI 10 t2) (nil)))",
        "(use (reg/i:DI 2 v0))",
        "(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))))",
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 64)))",
        "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
    };
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return InvertAlterReg(cfg, o1_prof, 72);
  };
  {
    const RtlControlFlowGraph pos = run_multidef_case(/*store_has_reg_dead=*/false);
    EXPECT_NE(pos.rpo_blocks[0].instructions[3].find("(set (reg:DI 8 t0)"), std::string::npos)
        << pos.FormatSummary();
    EXPECT_NE(pos.rpo_blocks[0].instructions[5].find("(set (reg:DI 8 t0)"), std::string::npos)
        << pos.FormatSummary();

    const RtlControlFlowGraph neg = run_multidef_case(/*store_has_reg_dead=*/true);
    EXPECT_EQ(neg.rpo_blocks[0].instructions[3].find("(set (reg:DI 8 t0)"), std::string::npos)
        << neg.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest,
       DemotionsPreserveGlobalPreferencesRecomputesFloatClassForSubregSfPseudo) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}, {}};

  // Regression for Bug 5A (`DemotionsPreserveGlobalPreferences` `can_reuse_summary`):
  // An integer-mode pseudo (`reg:SI` assigned `$16 s0`) also used via
  // `(subreg:SF (reg:SI ...))` is tracked in `float_pseudo_reg_classes` even
  // though its bare `reg:SI` occurrence in a rewritten demotion insn is
  // `SImode`. Recomputing the summary (instead of reusing stale
  // `float_pseudo_reg_classes`) must preserve `VerifyAlterRegRightInverse` and
  // live GCC `kBlockAlloc` -> `kGlobalAlloc` assignment.
  auto run_subreg_sf_case = [&](bool include_local_demote_cand) {
    ctx_.BeginFunction(include_local_demote_cand ? "subreg_sf_demote_pos" : "subreg_sf_demote_neg");
    RtlControlFlowGraph raw;
    raw.pass = RtlPassKind::kGreg;
    raw.sideband.frame_pointer_needed = false;
    raw.sideband.basic_block_live_at_start[0] = {4, 5, 6, 7, 29, 31, 44};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1, 2};
    b0.instructions = {
        "(set (reg:SI 16 s0) (mem:SI (reg:SI 4 a0))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
    };
    if (include_local_demote_cand) {
      b0.instructions.push_back(
          "(set (reg:SI 3 v1) (plus:SI (reg:SI 5 a1) (const_int 1))) "
          "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
      b0.instructions.push_back(
          "(set (reg:SI 16 s0) (xor:SI (reg:SI 16 s0) (reg:SI 3 v1))) "
          "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
    }
    b0.instructions.push_back(
        "(set (reg:SF 32 $f0) (plus:SF (subreg:SF (reg:SI 16 s0) 0) (reg:SF 44 $f12))) "
        "(expr_list:REG_DEAD (reg:SF 44 $f12) (nil))");
    b0.instructions.push_back(
        "(set (pc) (if_then_else (eq:SI (reg:SI 7 a3) (const_int 0)) (label_ref L2) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 7 a3) (nil))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.instructions = {
        "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (const_int 7)))",
    };
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0, 1};
    b2.instructions = {
        "(set (mem:SI (reg:SI 6 a2)) (reg:SI 16 s0)) "
        "(expr_list:REG_DEAD (reg:SI 16 s0) (expr_list:REG_DEAD (reg:SI 6 a2) (nil)))",
        "(use (reg/i:SF 32 $f0))",
    };
    b2.SyncRtlInsnsFromInstructions();

    raw.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    hooks_.ApplyCompilationProfile(o2_prof);
    regclass_init();
    ctx_.MaterializeFromCfg(raw);
    RtlControlFlowGraph cfg = ctx_.DematerializeToCfg(ctx_.GetInsns(), RtlPassKind::kGreg);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    ASSERT_FALSE(lifted.rpo_blocks.empty());

    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << "include_local_demote_cand=" << include_local_demote_cand << ":\n"
                             << res.diff_detail;

    auto pn0 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[0]);
    ASSERT_TRUE(pn0.ok()) << lifted.FormatSummary();
    ASSERT_TRUE(pn0->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
    const int p_s0 = pn0->pattern.SetDest().RegNo();
    ASSERT_TRUE(lifted.sideband.reg_renumber.contains(p_s0));
    EXPECT_EQ(lifted.sideband.reg_renumber.at(p_s0), 16);
  };
  run_subreg_sf_case(/*include_local_demote_cand=*/true);
  run_subreg_sf_case(/*include_local_demote_cand=*/false);
}

TEST_F(InvertAlterRegTest,
       Sched1PreFilterBypassForPrefixFlowLinksCallAndRegKnownValueInvalidation) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}, {}};

  // Regression for Bug 5B (i): block 0 with incoming parameter-copy
  // `prefix_flow_links` and a `CALL_INSN` (`sched.c:1704`) must bypass the
  // Phase-2 forced-replay pre-filter so call/prefix conflicts never mask a
  // resolvable second conflict.
  {
    ctx_.BeginFunction("sched1_prefilter_prefix_call_bypass");
    RtlControlFlowGraph raw;
    raw.pass = RtlPassKind::kGreg;
    raw.sideband.frame_pointer_needed = false;
    raw.sideband.outgoing_args_size = 16;
    raw.sideband.basic_block_live_at_start[0] = {4, 5, 6, 29, 31};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.instructions = {
        "(set (reg:SI 16 s0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(set (reg:SI 17 s1) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
        "(set (reg:SI 8 t0) (plus:SI (reg:SI 16 s0) (const_int 3)))",
        "(set (reg:SI 4 a0) (xor:SI (reg:SI 8 t0) (reg:SI 6 a2))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (expr_list:REG_DEAD (reg:SI 6 a2) (nil)))",
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"ext_fn\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )",
        "(set (reg:SI 8 t0) (plus:SI (reg:SI 17 s1) (reg:SI 2 v0))) "
        "(expr_list:REG_DEAD (reg:SI 17 s1) (expr_list:REG_DEAD (reg:SI 2 v0) (nil)))",
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 16 s0))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (expr_list:REG_DEAD (reg:SI 16 s0) (nil)))",
        "(use (reg/i:SI 2 v0))",
    };
    b0.SyncRtlInsnsFromInstructions();
    b0.rtl_insns[4].has_explicit_call_fusage = true;
    raw.rpo_blocks = {std::move(b0)};
    hooks_.ApplyCompilationProfile(o2_prof);
    regclass_init();
    ctx_.MaterializeFromCfg(raw);
    RtlControlFlowGraph cfg = ctx_.DematerializeToCfg(ctx_.GetInsns(), RtlPassKind::kGreg);
    cfg.sideband.outgoing_args_size = 16;
    cfg.rpo_blocks[0].rtl_insns[4].has_explicit_call_fusage = true;

    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    ASSERT_FALSE(lifted.rpo_blocks.empty());
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Regression for Bug 5B (ii): CFG-wide `REG_EQUAL` / `reg_known_value`
  // invalidation when coalescing disjoint same-hard-reg pseudos transitions
  // `reg_n_sets` from `1 -> 2` (`sched.c:398-439`).
  {
    ctx_.BeginFunction("sched1_prefilter_reg_known_value_invalidation");
    RtlControlFlowGraph raw;
    raw.pass = RtlPassKind::kGreg;
    raw.sideband.frame_pointer_needed = false;
    raw.sideband.basic_block_live_at_start[0] = {4, 5, 6, 29, 31};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1, 2};
    b0.instructions = {
        "(set (reg:SI 16 s0) (symbol_ref:SI (\"g_tbl\"))) "
        "(expr_list:REG_EQUAL (symbol_ref:SI (\"g_tbl\")) (nil))",
        "(set (reg:SI 8 t0) (mem:SI (reg:SI 16 s0)))",
        "(set (mem:SI (reg:SI 5 a1)) (reg:SI 4 a0)) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 16 s0) (const_int 4)))) "
        "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))",
        "(set (reg:SI 17 s1) (plus:SI (reg:SI 8 t0) (reg:SI 9 t1))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (expr_list:REG_DEAD (reg:SI 9 t1) (nil)))",
        "(set (pc) (if_then_else (eq:SI (reg:SI 6 a2) (const_int 0)) (label_ref L2) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))",
    };
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.instructions = {
        "(set (reg:SI 17 s1) (plus:SI (reg:SI 17 s1) (const_int 5)))",
    };
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0, 1};
    b2.instructions = {
        "(set (reg:SI 16 s0) (mem:SI (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
        "(set (reg/i:SI 2 v0) (xor:SI (reg:SI 17 s1) (reg:SI 16 s0))) "
        "(expr_list:REG_DEAD (reg:SI 17 s1) (expr_list:REG_DEAD (reg:SI 16 s0) (nil)))",
        "(use (reg/i:SI 2 v0))",
    };
    b2.SyncRtlInsnsFromInstructions();

    raw.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    hooks_.ApplyCompilationProfile(o2_prof);
    regclass_init();
    ctx_.MaterializeFromCfg(raw);
    RtlControlFlowGraph cfg = ctx_.DematerializeToCfg(ctx_.GetInsns(), RtlPassKind::kGreg);

    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    ASSERT_FALSE(lifted.rpo_blocks.empty());
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Regression for Bug 5B (iii): post-call `sched.c:1704` callee-saved hard-reg
  // anti-dependence artifact (`CallArtifactMayAffectReplay`) in a non-entry
  // block (both with and without an additional post-artifact instruction chain)
  // plus in-block RMW `REG_DEAD` preservation (`RewritePreservesSchedBlockRegDead`).
  auto run_call_artifact_case = [&](bool include_trailing_chain) {
    ctx_.BeginFunction(include_trailing_chain ? "sched1_call_art_trailing"
                                              : "sched1_call_art_direct");
    RtlControlFlowGraph raw;
    raw.pass = RtlPassKind::kGreg;
    raw.sideband.frame_pointer_needed = false;
    raw.sideband.outgoing_args_size = 16;
    raw.sideband.basic_block_live_at_start[0] = {4, 5, 6, 29, 31};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1, 2};
    b0.instructions = {
        "(set (reg:SI 16 s0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(set (reg:SI 17 s1) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
        "(set (pc) (if_then_else (eq:SI (reg:SI 6 a2) (const_int 0)) (label_ref L2) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))",
    };
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.instructions = {
        "(set (reg:SI 4 a0) (plus:SI (reg:SI 16 s0) (const_int 1)))",
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"ext_fn\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )",
        "(set (reg:SI 18 s2) (plus:SI (reg:SI 17 s1) (const_int 9)))",
        "(set (reg:SI 8 t0) (xor:SI (reg:SI 2 v0) (reg:SI 18 s2))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 18 s2) (nil)))",
    };
    if (include_trailing_chain) {
      b1.instructions.push_back("(set (reg:SI 9 t1) (plus:SI (reg:SI 16 s0) (const_int 3)))");
      b1.instructions.push_back(
          "(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (reg:SI 9 t1))) "
          "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))");
    }
    b1.instructions.push_back(
        "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 8 t0))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    b1.SyncRtlInsnsFromInstructions();
    b1.rtl_insns[1].has_explicit_call_fusage = true;

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0, 1};
    b2.instructions = {
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 17 s1))) "
        "(expr_list:REG_DEAD (reg:SI 16 s0) (expr_list:REG_DEAD (reg:SI 17 s1) (nil)))",
        "(use (reg/i:SI 2 v0))",
    };
    b2.SyncRtlInsnsFromInstructions();

    raw.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    hooks_.ApplyCompilationProfile(o2_prof);
    regclass_init();
    ctx_.MaterializeFromCfg(raw);
    RtlControlFlowGraph cfg = ctx_.DematerializeToCfg(ctx_.GetInsns(), RtlPassKind::kGreg);
    cfg.sideband.outgoing_args_size = 16;
    cfg.rpo_blocks[1].rtl_insns[1].has_explicit_call_fusage = true;

    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    ASSERT_FALSE(lifted.rpo_blocks.empty());
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << "include_trailing_chain=" << include_trailing_chain << ":\n"
                             << res.diff_detail;
  };
  run_call_artifact_case(/*include_trailing_chain=*/false);
  run_call_artifact_case(/*include_trailing_chain=*/true);
}

TEST_F(InvertAlterRegTest, CallArtifactForwardPriorityChainBypassesForcedReplayFilter) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips1", "-mfp32"}, {}};
  const sched_model::MachineModel mm = sched_model::MachineModel::FromProfile(o2_prof);

  // Regression for Bug F3-5b-1 (`sched.c:1424-1500` forward `priority()`
  // propagation + `sched.c:1704` pure call-artifact edges):
  // - Block `b1` has a 10-insn sequence `[0, 1, 2(c), 3(w0), 4(v), 5(w1),
  //   6(w1b), 7(w2), 8(u), 9(x=t)]`:
  //   - `0 -> 1 -> c(2)` raises `priority(c) = 3`.
  //   - `c(2) -> w0(3) -> w1(5) -> w1b(6) -> w2(7) -> x(9=t)` has `pri(x) = 5`
  //     with `w_min(c) = 3 < t = 9`.
  //   - Positive (`callee_saved_artifact == true`): `v(4)` is a callee-saved
  //     `$f20` `mult:SF` (`cost = 4`, pure `sched.c:1704` artifact `c(2) -> v(4)`
  //     with `v = 4 < t = 9`) feeding `u(8)` (`plus:SF`), inflating
  //     `pri_full(u) = 6 > pri(x) = 5` and triggering an unrelaxed replay
  //     conflict at `target = 9, competitor = 8` even though `v < t` and
  //     `w_min(c) < t`. Relaxing `c(2) -> v(4)` (hoisting `v(4)` ahead of `c(2)`)
  //     drops `pri(v) = 1` and `pri(u) = 4 < pri(x) = 5`, making
  //     `sched_model::IsAchievable(kSched1)` TRUE and allowing `InvertAlterReg`
  //     + live GCC `VerifyAlterRegRightInverse` to succeed.
  // - Negative (`callee_saved_artifact == false`): when `v(4)` instead writes
  //   call-used `$f0 (32)`, `c(2) -> v(4)` is a genuine call-clobber
  //   anti-dependence (`IsPureSched1704CallArtifactEdge == false`), so relaxing
  //   `c(2) -> v(4)` is illegal and `sched_model::IsAchievable(kSched1)` is FALSE.
  auto build_block_and_cfg = [&](bool callee_saved_artifact) {
    const std::string v_reg = callee_saved_artifact ? "(reg:SF 52 $f20)" : "(reg:SF 32 $f0)";
    RtlControlFlowGraph raw;
    raw.pass = RtlPassKind::kGreg;
    raw.sideband.frame_pointer_needed = false;
    raw.sideband.outgoing_args_size = 16;
    raw.sideband.basic_block_live_at_start[0] = {4, 5, 6, 52, 54, 29, 31};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1, 2};
    b0.instructions = {
        "(set (reg:SI 16 s0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(set (reg:SI 17 s1) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
        "(set (pc) (if_then_else (eq:SI (reg:SI 6 a2) (const_int 0)) (label_ref L2) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))",
    };
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.instructions = {
        // 0 -> 1 -> c(2): chain of loads raising `priority(c) = 3`.
        "(set (reg:SI 4 a0) (mem:SI (reg:SI 16 s0)))",
        "(set (reg:SI 4 a0) (mem:SI (reg:SI 4 a0)))",
        // 2 (`c`): CALL_INSN reading `$4 a0`, writing `$2 v0`.
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"ext_fn\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )",
        // 3 (`w0`): non-artifact consumer of `c` (`w_min(c) = 3 < t = 9`, load latency 2).
        "(set (reg:SI 8 t0) (mem:SI (reg:SI 2 v0))) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
        // 4 (`v`): FP multiply on callee-saved `$f20` (positive) vs call-used `$f0` (negative).
        "(set " + v_reg + " (mult:SF (reg:SF 52 $f20) (reg:SF 54 $f22)))",
        // 5 (`w1`) -> 6 (`w1b`) -> 7 (`w2`): chain feeding `x(9=t)` with `pri(x) = 5`.
        "(set (reg:SI 9 t1) (plus:SI (reg:SI 8 t0) (const_int 4))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))",
        "(set (reg:SI 10 t2) (plus:SI (reg:SI 9 t1) (const_int 4))) "
        "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))",
        "(set (reg:SI 11 t3) (mem:SI (reg:SI 10 t2))) (expr_list:REG_DEAD (reg:SI 10 t2) (nil))",
        // 8 (`u`): forward descendant of `v(4)` (`pri_full = 6`, `pri_lo = 4`).
        "(set (reg:SF 54 $f22) (plus:SF " + v_reg + " (reg:SF 54 $f22))) (expr_list:REG_DEAD " +
            v_reg + " (nil))",
        // 9 (`x = t`): consumer of `w2(7)` (`pri = 5`), loses to `u(8)` iff `c->v` inflates `u`.
        "(set (reg:SI 17 s1) (plus:SI (reg:SI 17 s1) (reg:SI 11 t3))) "
        "(expr_list:REG_DEAD (reg:SI 11 t3) (nil))",
    };
    b1.SyncRtlInsnsFromInstructions();
    const auto use_a0 = ParsePatternAndNotes("(use (reg:SI 4 a0))");
    b1.rtl_insns[2].has_explicit_call_fusage = true;
    b1.rtl_insns[2].call_fusage = {use_a0->pattern};

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0, 1};
    b2.instructions = {
        "(set (mem:SF (reg:SI 16 s0)) (reg:SF 54 $f22)) "
        "(expr_list:REG_DEAD (reg:SF 54 $f22) (nil))",
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 17 s1))) "
        "(expr_list:REG_DEAD (reg:SI 16 s0) (expr_list:REG_DEAD (reg:SI 17 s1) (nil)))",
        "(use (reg/i:SI 2 v0))",
    };
    b2.SyncRtlInsnsFromInstructions();

    raw.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    return raw;
  };

  // Positive case: pure `sched.c:1704` artifact `c(2) -> v(4)` propagates forward
  // into `u(8)` and creates a spurious unrelaxed replay conflict at `t = 9 > max(v=4, w0=3)`,
  // yet `sched_model::IsAchievable` is TRUE and live GCC `VerifyAlterRegRightInverse` passes.
  {
    ctx_.BeginFunction("sched1_call_art_fwd_pri_pos");
    RtlControlFlowGraph raw = build_block_and_cfg(/*callee_saved_artifact=*/true);
    const sched_model::ParsedSchedRegion reg = sched_model::ParseBlockForSchedModel(
        raw.rpo_blocks[1], /*block_idx=*/1, sched_model::Phase::kSched1);
    ASSERT_TRUE(reg.valid);
    ASSERT_EQ(reg.sched_block.size(), 10u);
    sched_model::RegFacts facts;
    facts.max_reg_num = 72;
    const absl::btree_set<int> live_end = {16, 17, 54};
    const sched_model::DepGraph g =
        sched_model::Analyze(reg.sched_block, facts, mm, sched_model::Phase::kSched1);
    EXPECT_TRUE(sched_model::detail::IsPureSched1704CallArtifactEdge(reg.sched_block, g,
                                                                     /*call_idx=*/2,
                                                                     /*insn_idx=*/4, mm));
    const sched_model::detail::ForcedReplayResult replay = sched_model::detail::RunForcedReplay(
        reg.sched_block, g, facts, mm, sched_model::Phase::kSched1, live_end,
        /*continue_on_conflict=*/false);
    EXPECT_TRUE(replay.had_conflict);
    EXPECT_EQ(replay.first_conflict_target, 9);
    EXPECT_EQ(replay.first_conflict_competitor, 8);
    EXPECT_TRUE(sched_model::IsAchievable(reg.sched_block, facts, mm, sched_model::Phase::kSched1,
                                          live_end));

    hooks_.ApplyCompilationProfile(o2_prof);
    regclass_init();
    ctx_.MaterializeFromCfg(raw);
    RtlControlFlowGraph cfg = ctx_.DematerializeToCfg(ctx_.GetInsns(), RtlPassKind::kGreg);
    cfg.sideband.outgoing_args_size = 16;
    const auto use_a0 = ParsePatternAndNotes("(use (reg:SI 4 a0))");
    ASSERT_TRUE(use_a0.ok());
    cfg.rpo_blocks[1].rtl_insns[2].has_explicit_call_fusage = true;
    cfg.rpo_blocks[1].rtl_insns[2].call_fusage = {use_a0->pattern};

    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    ASSERT_FALSE(lifted.rpo_blocks.empty());
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Negative contrast: writing call-used `$f0 (32)` in `v(4)` makes `c(2) -> v(4)`
  // a genuine non-artifact anti-dependence (`IsPureSched1704CallArtifactEdge == false`),
  // so the forward priority conflict at `t = 9` is unrelaxable (`IsAchievable == false`).
  {
    RtlControlFlowGraph raw = build_block_and_cfg(/*callee_saved_artifact=*/false);
    const sched_model::ParsedSchedRegion reg = sched_model::ParseBlockForSchedModel(
        raw.rpo_blocks[1], /*block_idx=*/1, sched_model::Phase::kSched1);
    ASSERT_TRUE(reg.valid);
    ASSERT_EQ(reg.sched_block.size(), 10u);
    sched_model::RegFacts facts;
    facts.max_reg_num = 72;
    const absl::btree_set<int> live_end = {16, 17, 54};
    const sched_model::DepGraph g =
        sched_model::Analyze(reg.sched_block, facts, mm, sched_model::Phase::kSched1);
    EXPECT_FALSE(sched_model::detail::IsPureSched1704CallArtifactEdge(reg.sched_block, g,
                                                                      /*call_idx=*/2,
                                                                      /*insn_idx=*/4, mm));
    const sched_model::detail::ForcedReplayResult replay = sched_model::detail::RunForcedReplay(
        reg.sched_block, g, facts, mm, sched_model::Phase::kSched1, live_end,
        /*continue_on_conflict=*/false);
    EXPECT_TRUE(replay.had_conflict);
    EXPECT_EQ(replay.first_conflict_target, 9);
    EXPECT_EQ(replay.first_conflict_competitor, 8);
    EXPECT_FALSE(sched_model::IsAchievable(reg.sched_block, facts, mm, sched_model::Phase::kSched1,
                                           live_end));
  }
}

TEST_F(InvertAlterRegTest, DemoteReloadSpillScratchAcceptsMultiBlockDyingInputWithRegDead) {
  // Mirrors `reload.c:1311-1326, 1662-1703` (`find_dummy_reload`) +
  // `reload1.c:4470-4520` (`choose_reload_regs`): when an output-reload
  // instruction in `B1` writes `$2 v0` into a proven reload spill slot `[sp+36]`
  // and its RHS reads a multi-block pseudo in `$2 v0` carrying `(REG_DEAD
  // (reg:SI 2 v0))`, `DemoteProvenReloadSpillScratches` MUST demote the output
  // reload def+store back to bare `(reg:SI 2 v0)` while keeping the multi-block
  // input as a pseudo (positive). When `$2 v0` does NOT die at `B1[0]` (read
  // again later in `B2`), `B1[0]`'s `$2 v0` stays promoted as the multi-block
  // pseudo (negative).
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000"}};
  auto run_case = [&](bool v0_dies_at_b1_0) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 88;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.rpo_blocks.resize(3);

    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -88)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 3)))");
    b0.SyncRtlInsnsFromInstructions();

    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.AddPatternOnly(v0_dies_at_b1_0
                          ? "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 5 a1))) "
                            "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))"
                          : "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 5 a1)))");
    b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 2 v0))");
    b1.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    b1.AddPatternOnly("(set (mem:SI (reg:SI 6 a2)) (reg:SI 8 t0))");
    b1.SyncRtlInsnsFromInstructions();

    auto& b2 = cfg.rpo_blocks[2];
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {1};
    b2.AddPatternOnly(v0_dies_at_b1_0
                          ? "(set (reg/i:SI 2 v0) (const_int 0))"
                          : "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 1)))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b2.SyncRtlInsnsFromInstructions();

    return InvertAlterReg(cfg, o1_prof, 72);
  };

  // Positive: `B1[0]` output-reload `$2 v0` is demoted to bare `(reg:SI 2 v0)`
  // while the dying multi-block input operand on the RHS stays a pseudo.
  {
    const RtlControlFlowGraph pos = run_case(/*v0_dies_at_b1_0=*/true);
    ASSERT_EQ(pos.rpo_blocks.size(), 3u);
    const auto pn0 = ParsePatternAndNotes(pos.rpo_blocks[1].instructions[0]);
    ASSERT_TRUE(pn0.ok());
    ASSERT_TRUE(pn0->pattern.IsSet());
    EXPECT_TRUE(pn0->pattern.SetDest().IsHardReg()) << pos.FormatSummary();
    EXPECT_EQ(pn0->pattern.SetDest().RegNo(), 2) << pos.FormatSummary();
    const auto pn1 = ParsePatternAndNotes(pos.rpo_blocks[1].instructions[1]);
    ASSERT_TRUE(pn1.ok());
    ASSERT_TRUE(pn1->pattern.IsSet());
    EXPECT_TRUE(pn1->pattern.SetSrc().IsHardReg()) << pos.FormatSummary();
    EXPECT_EQ(pn1->pattern.SetSrc().RegNo(), 2) << pos.FormatSummary();
  }

  // Negative: without `REG_DEAD` (value stays live into `B2`), `B1[0]`'s dest
  // remains the promoted multi-block pseudo rather than bare `(reg:SI 2 v0)`.
  {
    const RtlControlFlowGraph neg = run_case(/*v0_dies_at_b1_0=*/false);
    ASSERT_EQ(neg.rpo_blocks.size(), 3u);
    const auto pn0 = ParsePatternAndNotes(neg.rpo_blocks[1].instructions[0]);
    ASSERT_TRUE(pn0.ok());
    ASSERT_TRUE(pn0->pattern.IsSet());
    EXPECT_TRUE(pn0->pattern.SetDest().IsPseudoReg()) << neg.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest, DemoteReloadSpillScratchAcceptsSameSizeGpFpModePunnedSpillSlot) {
  // Mirrors `reload1.c:2309-2420, 5641-6160` (`alter_reg` / `emit_reload_insns`):
  // a proven 8-byte spill slot accessed in same-size punned scalar modes
  // (`SF <-> SI`) must still match `proven_spill_offs` in
  // `DemoteProvenReloadSpillScratches` regardless of whether `SI` or `SF` was
  // chosen as the slot's canonical mode (positive 1 & 2); whereas a non-spill
  // `mem/s` slot leaves the load destination promoted as a pseudo (negative 1 & 2).
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000"}};
  auto run_case = [&](const std::string& store_insn, const std::string& load_insn,
                      const std::string& use_insn) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.outgoing_args_size = 16;
    cfg.rpo_blocks.resize(1);

    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly(store_insn);
    b0.AddPatternOnly(load_insn);
    b0.AddPatternOnly(use_insn);
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    return InvertAlterReg(cfg, o1_prof, 72);
  };

  // Positive 1: `SF` store + `SI` load on proven spill slot `sp+20` demotes `$2 v0`.
  {
    const RtlControlFlowGraph pos =
        run_case("(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SF 44 $f12))",
                 "(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))",
                 "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 1)))");
    const auto pn = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[1]);
    ASSERT_TRUE(pn.ok());
    ASSERT_TRUE(pn->pattern.IsSet());
    EXPECT_TRUE(pn->pattern.SetDest().IsHardReg()) << pos.FormatSummary();
    EXPECT_EQ(pn->pattern.SetDest().RegNo(), 2) << pos.FormatSummary();
  }
  // Positive 2: `SI` store + `SF` load on proven spill slot `sp+20` demotes `$32 $f0`.
  {
    const RtlControlFlowGraph pos =
        run_case("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 4 a0))",
                 "(set (reg:SF 32 $f0) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 20))))",
                 "(set (reg/i:SI 2 v0) (fix:SI (reg:SF 32 $f0)))");
    const auto pn = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[1]);
    ASSERT_TRUE(pn.ok());
    ASSERT_TRUE(pn->pattern.IsSet());
    EXPECT_TRUE(pn->pattern.SetDest().IsHardReg()) << pos.FormatSummary();
    EXPECT_EQ(pn->pattern.SetDest().RegNo(), 32) << pos.FormatSummary();
  }
  // Negative 1: non-spill `mem/s` slot keeps `SI` load dest `$2 v0` promoted as a pseudo.
  {
    const RtlControlFlowGraph neg =
        run_case("(set (mem/s:SF (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SF 44 $f12))",
                 "(set (reg:SI 2 v0) (mem/s:SI (plus:SI (reg:SI 29 sp) (const_int 20))))",
                 "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 1)))");
    const auto pn = ParsePatternAndNotes(neg.rpo_blocks[0].instructions[1]);
    ASSERT_TRUE(pn.ok());
    ASSERT_TRUE(pn->pattern.IsSet());
    EXPECT_TRUE(pn->pattern.SetDest().IsPseudoReg()) << neg.FormatSummary();
  }
  // Negative 2: non-spill `mem/s` slot keeps `SF` load dest `$32 $f0` promoted as a pseudo.
  {
    const RtlControlFlowGraph neg =
        run_case("(set (mem/s:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 4 a0))",
                 "(set (reg:SF 32 $f0) (mem/s:SF (plus:SI (reg:SI 29 sp) (const_int 20))))",
                 "(set (reg/i:SI 2 v0) (fix:SI (reg:SF 32 $f0)))");
    const auto pn = ParsePatternAndNotes(neg.rpo_blocks[0].instructions[1]);
    ASSERT_TRUE(pn.ok());
    ASSERT_TRUE(pn->pattern.IsSet());
    EXPECT_TRUE(pn->pattern.SetDest().IsPseudoReg()) << neg.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest, ForcedCalleeSavedLocalIntoGlobalCoalesceMergesWithoutDummyMismatch) {
  // Mirrors `local-alloc.c:2103-2182` (`find_free_reg`) + `global.c:962-990`:
  // a single-block non-call-crossing local `$17 s1` that `local_alloc` places in
  // a call-used reg coalesces into a disjoint multi-block global `$17 s1` even
  // when merging bumps `p_glob`'s raw Stage 2 priority above `$16 s0` (with NO
  // dummy unrelated mismatch and NO strict `g_birth == l_death + 1` adjacency
  // requirement; positive). When a third multi-block global targeting `$17 s1`
  // overlaps `p_loc` (or an unrelated insn clobbers `$17` across the span via a
  // call-clobbered mismatch), conflicting globals reject coalescing (negative).
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000"}};
  auto run_case = [&](bool make_p_loc_call_crossing_conflict) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 40;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 31};
    cfg.rpo_blocks.resize(2);

    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    // Competing call-crossing global on `$16 s0` (3 refs, priority > unmerged
    // `$17 s1` with 2 refs, < merged `$17 s1` with 4 refs -> raw global priority
    // swap without any dummy `$18` mismatch!).
    b0.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 6 a2) (const_int 9)))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (const_int 1)))");
    // Single-block local on `$17 s1` (`p_loc`), separated from `g_birth` by an
    // independent insn (`g_birth != l_death + 1`).
    b0.AddPatternOnly("(set (reg:SI 17 s1) (plus:SI (reg:SI 5 a1) (const_int 7)))");
    if (make_p_loc_call_crossing_conflict) {
      // Making `p_loc` cross a call causes `local_alloc` to assign `p_loc` to a
      // callee-saved reg (`!IsCallUsedHardReg(lit->second)`), and it overlaps
      // `$16`'s priority cleanly without needing forced call-used-to-CS merge.
      b0.AddPatternOnly(
          "(parallel[ (call (mem:SI (symbol_ref:SI (\"mid_callee\"))) (const_int 16)) "
          "(clobber (reg:SI 31 ra)) ] )");
    }
    b0.AddPatternOnly(
        "(set (reg:SI 8 t0) (mult:SI (reg:SI 17 s1) (const_int 3))) "
        "(expr_list:REG_DEAD (reg:SI 17 s1) (nil))");
    b0.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 4 a0) (const_int 11)))");
    b0.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_sep\"))) (reg:SI 9 t1)) "
        "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))");
    // Multi-block global birth on `$17 s1` (`p_glob`).
    b0.AddPatternOnly(
        "(set (reg:SI 17 s1) (minus:SI (reg:SI 5 a1) (reg:SI 8 t0))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    b0.SyncRtlInsnsFromInstructions();

    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    b1.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 17 s1))) "
        "(expr_list:REG_DEAD (reg:SI 16 s0) (expr_list:REG_DEAD (reg:SI 17 s1) (nil)))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b1.SyncRtlInsnsFromInstructions();

    return InvertAlterReg(cfg, o1_prof, 72);
  };

  auto s1_local_merged_with_global = [](const RtlControlFlowGraph& cfg) -> bool {
    if (cfg.rpo_blocks.empty() || cfg.rpo_blocks[0].instructions.size() < 4) {
      return false;
    }
    const auto first_pn = ParsePatternAndNotes(cfg.rpo_blocks[0].instructions[2]);
    const auto last_pn = ParsePatternAndNotes(cfg.rpo_blocks[0].instructions.back());
    if (!first_pn.ok() || !last_pn.ok() || !first_pn->pattern.IsSet() ||
        !last_pn->pattern.IsSet()) {
      return false;
    }
    return first_pn->pattern.SetDest().IsPseudoReg() && last_pn->pattern.SetDest().IsPseudoReg() &&
           first_pn->pattern.SetDest().RegNo() == last_pn->pattern.SetDest().RegNo();
  };

  // Positive: non-call-crossing local `$17 s1` merges with non-adjacent global
  // `$17 s1` even without any dummy unrelated global mismatch.
  const RtlControlFlowGraph pos = run_case(/*make_p_loc_call_crossing_conflict=*/false);
  EXPECT_TRUE(s1_local_merged_with_global(pos)) << pos.FormatSummary();

  // Negative: when `p_loc` crosses a call (`local_alloc` already gives it
  // callee-saved `$17`, 0 local mismatches), forced coalescing does NOT fire.
  const RtlControlFlowGraph neg = run_case(/*make_p_loc_call_crossing_conflict=*/true);
  EXPECT_FALSE(s1_local_merged_with_global(neg)) << neg.FormatSummary();
}

TEST_F(InvertAlterRegTest, PhaseCPreservesMatchingLocalCombineRegsChain) {
  // Mirrors `local-alloc.c:1211-1297` (`combine_regs`) + `sched.c:2469-2501`
  // (`birthing_insn_p`, `L2490`): Phase C (`TryCoalesceDisjointBlockGlobalWithLocal`)
  // must NOT rip an already-matching local pseudo out of a multi-pseudo
  // `combine_regs` chain into a disjoint-block global (which would raise
  // `reg_n_sets[p_loc] > 1` and disable `birthing_insn_p`), while a matching
  // single-pseudo standalone local remains eligible when coalescing improves
  // global allocation priority.
  const CompilationProfile o2_mips1{2, {"-O2", "-mips1"}, {}};
  auto run_case = [&](bool local_in_combine_chain) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.saved_gpr_regnos = {16, 17, 31};
    cfg.rpo_blocks.resize(3);

    // B0 -> {B1, B2}: global `$16 s0` (live across B0 -> B1) and competing
    // global `$17 s1` (live across B0 -> B1) so coalescing B2's local `$17`
    // into B0/B1's global `$17` would boost `$17`'s global priority.
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1, 2};
    b0.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.AddPatternOnly("(set (reg:SI 17 s1) (plus:SI (reg:SI 5 a1) (const_int 2)))");
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 6 a2) (const_int 0)) (label_ref L2) (pc)))");
    b0.SyncRtlInsnsFromInstructions();

    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    b1.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 17 s1))) "
        "(expr_list:REG_DEAD (reg:SI 16 s0) (expr_list:REG_DEAD (reg:SI 17 s1) (nil)))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b1.SyncRtlInsnsFromInstructions();

    // B2: disjoint from B0/B1's `$17 s1` global (`s0`/`s1` dead at B2 entry).
    // When `local_in_combine_chain == true`, `$17 s1` participates in a
    // 2-pseudo `combine_regs` chain (`def -> plus (REG_DEAD s1) -> and`) that
    // already matches `local_alloc` on `$17 s1` (crosses a call so `$17` is
    // chosen locally).
    auto& b2 = cfg.rpo_blocks[2];
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0};
    b2.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 4 a0) (const_int 5)))");
    b2.AddPatternOnly("(set (reg:SI 17 s1) (mem:SI (reg:SI 5 a1)))");
    if (local_in_combine_chain) {
      b2.AddPatternOnly(
          "(set (reg:SI 17 s1) (plus:SI (reg:SI 17 s1) (const_int 1))) "
          "(expr_list:REG_DEAD (reg:SI 17 s1) (nil))");
    }
    b2.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee2\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    b2.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 17 s1))) "
        "(expr_list:REG_DEAD (reg:SI 16 s0) (expr_list:REG_DEAD (reg:SI 17 s1) (nil)))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b2.SyncRtlInsnsFromInstructions();

    return InvertAlterReg(cfg, o2_mips1, 72);
  };

  // Positive: in the 2-pseudo `combine_regs` chain in B2, the local pseudo at
  // `B2[2]` stays distinct from B0's global `$17 s1` pseudo (`reg_n_sets == 1`).
  const RtlControlFlowGraph pos = run_case(/*local_in_combine_chain=*/true);
  const auto b0_s1 = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[1]);
  const auto b2_chain_1 = ParsePatternAndNotes(pos.rpo_blocks[2].instructions[1]);
  const auto b2_chain_2 = ParsePatternAndNotes(pos.rpo_blocks[2].instructions[2]);
  ASSERT_TRUE(b0_s1.ok() && b2_chain_1.ok() && b2_chain_2.ok());
  ASSERT_TRUE(b0_s1->pattern.SetDest().IsPseudoReg());
  ASSERT_TRUE(b2_chain_1->pattern.SetDest().IsPseudoReg());
  ASSERT_TRUE(b2_chain_2->pattern.SetDest().IsPseudoReg());
  EXPECT_NE(b2_chain_1->pattern.SetDest().RegNo(), b0_s1->pattern.SetDest().RegNo())
      << pos.FormatSummary();
  EXPECT_NE(b2_chain_2->pattern.SetDest().RegNo(), b0_s1->pattern.SetDest().RegNo())
      << pos.FormatSummary();
  EXPECT_NE(b2_chain_1->pattern.SetDest().RegNo(), b2_chain_2->pattern.SetDest().RegNo())
      << pos.FormatSummary();

  // Negative/contrast: standalone single-pseudo `$17 s1` in B2 remains clean
  // and passes `InvertAlterReg` without dropping its pseudo identity.
  const RtlControlFlowGraph neg = run_case(/*local_in_combine_chain=*/false);
  const auto neg_b2_s1 = ParsePatternAndNotes(neg.rpo_blocks[2].instructions[1]);
  ASSERT_TRUE(neg_b2_s1.ok());
  EXPECT_TRUE(neg_b2_s1->pattern.SetDest().IsPseudoReg()) << neg.FormatSummary();
}

TEST_F(InvertAlterRegTest, PhaseCAllowsCoalesceOutOfMismatchedFalseCombineChain) {
  // Mirrors `local-alloc.c:1211-1297` (`combine_regs`) + `global.c:614-1193`:
  // when a local call-crossing `$16 s0` pseudo in a disjoint block is falsely
  // combined by `local_alloc_model` with a different-target pseudo (`$3 v1 != $16 s0`),
  // that qty is a MISMATCHED false combine chain, so Phase C
  // (`TryCoalesceDisjointBlockGlobalWithLocal`) MUST remain allowed to coalesce
  // `$16 s0` with the disjoint non-call-crossing `$16 s0` global web (contrast
  // with `PhaseCPreservesMatchingLocalCombineRegsChain`, where all qty members
  // match their target hard register).
  const CompilationProfile o2_mips1{2, {"-O2", "-mips1"}, {}};
  auto run_case = [&](bool make_false_combine_mismatch) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.is_leaf_function = false;
    cfg.rpo_blocks.resize(3);

    // B0 -> {B1, B2}: non-call-crossing global `$16 s0` defined in B0, dies in B1.
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1, 2};
    b0.AddPatternOnly("(set (reg:SI 16 s0) (const_int 0))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (lt:SI (reg:SI 5 a1) (const_int 100)))");
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 2 v0) (const_int 0)) (label_ref L2) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    b0.SyncRtlInsnsFromInstructions();

    // B1: consumes `$16 s0` (dies here) and returns.
    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 16 s0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b1.SyncRtlInsnsFromInstructions();

    // B2: disjoint call-crossing `$16 s0` local web. When
    // `make_false_combine_mismatch == true`, its dying read feeds a `$3 v1`
    // pseudo (`v1 != s0`), forming a mismatched false `combine_regs` chain
    // `{p_s0(16), p_v1(3)}`. When `false`, the consumer writes `$16 s0` itself,
    // forming a matching 2-pseudo `combine_regs` chain `{p_s0_a(16), p_s0_b(16)}`.
    auto& b2 = cfg.rpo_blocks[2];
    b2.id = 2;
    b2.has_label = true;
    b2.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"ExtFn\"))) (const_int 0))) "
        "(clobber (reg:SI 31 ra)) ] )");
    b2.AddPatternOnly(
        "(set (reg:SI 16 s0) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    b2.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"ExtFn\"))) (const_int 0))) "
        "(clobber (reg:SI 31 ra)) ] )");
    if (make_false_combine_mismatch) {
      b2.AddPatternOnly(
          "(set (reg:SI 3 v1) (plus:SI (reg:SI 16 s0) (reg:SI 2 v0))) "
          "(expr_list:REG_DEAD (reg:SI 16 s0) (expr_list:REG_DEAD (reg:SI 2 v0) (nil)))");
      b2.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 3 v1) (const_int 7))) "
          "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
    } else {
      b2.AddPatternOnly(
          "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 2 v0))) "
          "(expr_list:REG_DEAD (reg:SI 16 s0) (expr_list:REG_DEAD (reg:SI 2 v0) (nil)))");
      b2.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (const_int 7))) "
          "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))");
    }
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b2.SyncRtlInsnsFromInstructions();

    return InvertAlterReg(cfg, o2_mips1, 72);
  };

  // Positive: false combine chain `{s0(16), v1(3)}` does NOT block Phase C —
  // B2's `$16 s0` coalesces with B0's global `$16 s0` so the unified web crosses a call.
  {
    const RtlControlFlowGraph pos = run_case(/*make_false_combine_mismatch=*/true);
    const auto b0_s0 = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[0]);
    const auto b2_s0 = ParsePatternAndNotes(pos.rpo_blocks[2].instructions[1]);
    ASSERT_TRUE(b0_s0.ok() && b2_s0.ok());
    ASSERT_TRUE(b0_s0->pattern.SetDest().IsPseudoReg());
    ASSERT_TRUE(b2_s0->pattern.SetDest().IsPseudoReg());
    EXPECT_EQ(b0_s0->pattern.SetDest().RegNo(), b2_s0->pattern.SetDest().RegNo())
        << pos.FormatSummary();
  }

  // Negative/contrast: matching 2-pseudo `combine_regs` chain `{s0_a(16), s0_b(16)}`
  // remains protected and stays distinct from B0's global `$16 s0`.
  {
    const RtlControlFlowGraph neg = run_case(/*make_false_combine_mismatch=*/false);
    const auto b0_s0 = ParsePatternAndNotes(neg.rpo_blocks[0].instructions[0]);
    const auto b2_s0 = ParsePatternAndNotes(neg.rpo_blocks[2].instructions[1]);
    ASSERT_TRUE(b0_s0.ok() && b2_s0.ok());
    ASSERT_TRUE(b0_s0->pattern.SetDest().IsPseudoReg());
    ASSERT_TRUE(b2_s0->pattern.SetDest().IsPseudoReg());
    EXPECT_NE(b0_s0->pattern.SetDest().RegNo(), b2_s0->pattern.SetDest().RegNo())
        << neg.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest, NarrowingPartialSubregWriteUnifiesLiveDiPairOnlyUnderOptWhenLive) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  const CompilationProfile o0_prof{.optimize_level = 0,
                                   .c_flags = {"-O0", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_case = [&](const CompilationProfile& prof, bool with_prior_reg_dead) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.is_leaf_function = true;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (subreg:SI (reg:DI 8 t0) 0) (reg:SI 4 a0))");
    b0.AddPatternOnly("(set (subreg:SI (reg:DI 8 t0) 1) (reg:SI 5 a1))");
    b0.AddPatternOnly(with_prior_reg_dead ? "(set (reg:DI 16 s0) (reg:DI 8 t0)) "
                                            "(expr_list:REG_DEAD (reg:DI 8 t0) (nil))"
                                          : "(set (reg:DI 16 s0) (reg:DI 8 t0))");
    b0.AddPatternOnly("(set (subreg:SI (reg:DI 8 t0) 0) (reg:SI 6 a2))");
    b0.AddPatternOnly("(set (subreg:SI (reg:DI 8 t0) 1) (reg:SI 7 a3))");
    b0.AddPatternOnly(
        "(set (reg/i:DI 2 v0) (plus:DI (reg:DI 16 s0) (reg:DI 8 t0))) "
        "(expr_list:REG_DEAD (reg:DI 8 t0) (nil))");
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return InvertAlterReg(cfg, prof, 72);
  };

  // Positive: under `-O2` while sibling word 1 (`$t1`) remains live (no
  // `REG_DEAD` on prior read), a partial write to already-defined word 0
  // `(set (subreg:SI (reg:DI 8 t0) 0) ...)` unifies with the live `DImode`
  // pseudo (`reload1.c:2309-2326`, `flow.c:1943-1958`).
  {
    const RtlControlFlowGraph pos = run_case(o2_prof, /*with_prior_reg_dead=*/false);
    ASSERT_FALSE(pos.rpo_blocks.empty());
    const auto p0 = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[0]);
    const auto p3 = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[3]);
    ASSERT_TRUE(p0.ok() && p3.ok()) << pos.FormatSummary();
    ASSERT_TRUE(p0->pattern.SetDest().IsSubreg() && p0->pattern.SetDest().children[0].IsPseudoReg())
        << pos.FormatSummary();
    ASSERT_TRUE(p3->pattern.SetDest().IsSubreg() && p3->pattern.SetDest().children[0].IsPseudoReg())
        << pos.FormatSummary();
    EXPECT_EQ(p0->pattern.SetDest().children[0].RegNo(), p3->pattern.SetDest().children[0].RegNo())
        << pos.FormatSummary();
  }

  // Negative 1: when the prior `DImode` pair is killed by `REG_DEAD`, no
  // live sibling token remains and the subsequent subreg writes split.
  {
    const RtlControlFlowGraph neg = run_case(o2_prof, /*with_prior_reg_dead=*/true);
    ASSERT_FALSE(neg.rpo_blocks.empty());
    const auto p0 = ParsePatternAndNotes(neg.rpo_blocks[0].instructions[0]);
    const auto p3 = ParsePatternAndNotes(neg.rpo_blocks[0].instructions[3]);
    ASSERT_TRUE(p0.ok() && p3.ok()) << neg.FormatSummary();
    ASSERT_TRUE(p0->pattern.SetDest().IsSubreg() && p0->pattern.SetDest().children[0].IsPseudoReg())
        << neg.FormatSummary();
    ASSERT_TRUE(p3->pattern.SetDest().IsSubreg() && p3->pattern.SetDest().children[0].IsPseudoReg())
        << neg.FormatSummary();
    EXPECT_NE(p0->pattern.SetDest().children[0].RegNo(), p3->pattern.SetDest().children[0].RegNo())
        << neg.FormatSummary();
  }

  // Negative 2: under `-O0` (`!is_optimized`), the optimized live-sibling
  // unification path stays disabled so the subsequent word pair splits.
  {
    const RtlControlFlowGraph neg_o0 = run_case(o0_prof, /*with_prior_reg_dead=*/false);
    ASSERT_FALSE(neg_o0.rpo_blocks.empty());
    const auto p0 = ParsePatternAndNotes(neg_o0.rpo_blocks[0].instructions[0]);
    const auto p3 = ParsePatternAndNotes(neg_o0.rpo_blocks[0].instructions[3]);
    ASSERT_TRUE(p0.ok() && p3.ok()) << neg_o0.FormatSummary();
    ASSERT_TRUE(p0->pattern.SetDest().IsSubreg() && p0->pattern.SetDest().children[0].IsPseudoReg())
        << neg_o0.FormatSummary();
    ASSERT_TRUE(p3->pattern.SetDest().IsSubreg() && p3->pattern.SetDest().children[0].IsPseudoReg())
        << neg_o0.FormatSummary();
    EXPECT_NE(p0->pattern.SetDest().children[0].RegNo(), p3->pattern.SetDest().children[0].RegNo())
        << neg_o0.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest, DedicatedParallelClobberPseudoNotCoalescedPositiveAndNegative) {
  // Mirrors `local-alloc.c:1165-1190` & `global.c:390-415`: a single-insn
  // non-call `PARALLEL` `(clobber (reg:SI p))` scratch stays local
  // (`reg_allocno == -1`) and must NEVER be coalesced with another pseudo
  // sharing the same hard reg (`IsDedicatedParallelClobberPseudo`), whereas an
  // ordinary disjoint non-clobber pseudo sharing `$16 s0` across a call MAY
  // coalesce under Phase C (`TryCoalesceDisjointSameHrPseudosForSched1`).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"}};
  auto run_case = [&](bool b2_is_parallel_clobber) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.is_leaf_function = false;
    cfg.sideband.saved_gpr_regnos = {16, 31};
    cfg.rpo_blocks.resize(3);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1, 2};
    // Global web on `$2 v0` (`B0 -> B1`, dies in `B1`) plus `$16 s0` live to `B2`.
    b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 5 a1) (const_int 2)))");
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (eq (reg:SI 5 a1) (const_int 0)) (label_ref L2) (pc)))");
    b0.SyncRtlInsnsFromInstructions();

    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.AddPatternOnly(
        "(set (reg:SI 16 s0) (plus:SI (reg:SI 2 v0) (reg:SI 16 s0))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    b1.SyncRtlInsnsFromInstructions();

    auto& b2 = cfg.rpo_blocks[2];
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0, 1};
    // At `B2[0]`, `$2 v0` is the very first free GPR in `local_alloc` (and
    // `$8:$9` is the first free `DI` pair when `$4:$5, $6:$7` are inputs), so
    // `adddi3`'s `(clobber (reg:SI 2 v0))` lifts cleanly without demotion.
    if (b2_is_parallel_clobber) {
      b2.AddPatternOnly(
          "(parallel[ (set (reg:DI 8 t0) (plus:DI (reg:DI 4 a0) (reg:DI 6 a2))) "
          "(clobber (reg:SI 2 v0)) ] ) (expr_list:REG_UNUSED (reg:SI 2 v0) (nil))");
      b2.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (subreg:SI (reg:DI 8 t0) 1))) "
          "(expr_list:REG_DEAD (reg:DI 8 t0) (expr_list:REG_DEAD (reg:SI 16 s0) (nil)))");
    } else {
      b2.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 7)))");
      b2.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 16 s0))) "
          "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 16 s0) (nil)))");
    }
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b2.SyncRtlInsnsFromInstructions();
    return InvertAlterReg(cfg, o2_prof, 72);
  };

  // Positive: non-call `PARALLEL` `(clobber (reg:SI 2 v0))` gets its own
  // dedicated pseudo distinct from B0's `$2 v0`.
  {
    const RtlControlFlowGraph pos = run_case(/*b2_is_parallel_clobber=*/true);
    const auto b0_p = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[0]);
    const auto b2_p = ParsePatternAndNotes(pos.rpo_blocks[2].instructions[0]);
    ASSERT_TRUE(b0_p.ok() && b2_p.ok()) << pos.FormatSummary();
    ASSERT_TRUE(b0_p->pattern.SetDest().IsPseudoReg()) << pos.FormatSummary();
    ASSERT_EQ(b2_p->pattern.op, RtlOp::kParallel) << pos.FormatSummary();
    ASSERT_EQ(b2_p->pattern.children[1].op, RtlOp::kClobber) << pos.FormatSummary();
    ASSERT_TRUE(b2_p->pattern.children[1].children[0].IsPseudoReg()) << pos.FormatSummary();
    EXPECT_NE(b0_p->pattern.SetDest().RegNo(), b2_p->pattern.children[1].children[0].RegNo())
        << pos.FormatSummary();
  }

  // Negative/contrast: ordinary non-clobber `$2 v0` set/use in B2 coalesces
  // with B0's `$2 v0` under Phase C (`TryCoalesceDisjointSameHrPseudosForSched1`).
  {
    const RtlControlFlowGraph neg = run_case(/*b2_is_parallel_clobber=*/false);
    const auto b0_p = ParsePatternAndNotes(neg.rpo_blocks[0].instructions[0]);
    const auto b2_p = ParsePatternAndNotes(neg.rpo_blocks[2].instructions[0]);
    ASSERT_TRUE(b0_p.ok() && b2_p.ok()) << neg.FormatSummary();
    ASSERT_TRUE(b0_p->pattern.SetDest().IsPseudoReg()) << neg.FormatSummary();
    ASSERT_TRUE(b2_p->pattern.SetDest().IsPseudoReg()) << neg.FormatSummary();
    EXPECT_EQ(b0_p->pattern.SetDest().RegNo(), b2_p->pattern.SetDest().RegNo())
        << neg.FormatSummary();
  }

  // `TryCoalesceMismatchedLocalQty` partner asymmetry: when an ordinary
  // mismatched local pseudo `p` on `$10 t2` searches for a same-block
  // same-`target_hr` partner, a single-insn dedicated `PARALLEL` clobber
  // pseudo on `$10 t2` is an admissible `partner` (the merged pseudo has
  // `reg_n_deaths == 2`, `flow.c:2093-2101`, so it becomes a `global_alloc`
  // allocno whose `target_hr` assignment under simulated reload spills is
  // verified), exactly like an ordinary non-clobber pseudo in the same slot.
  // The dedicated-clobber guard applies only to `p` itself (covered above).
  auto run_same_block_partner = [&](bool partner_is_parallel_clobber) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.is_leaf_function = true;
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    // Keep `$2, $3, $4, $5, $6, $7, $8, $9` live across insn 2 so `$10 t2` is
    // the lowest free GPR at insn 2 (`partner`), then free `$2, $3` before
    // insn 5 so `p` (on `$10 t2`) mismatches `local_alloc`'s `$2`/`$3` choice
    // and invokes `TryCoalesceMismatchedLocalQty` with `partner` on `$10 t2`.
    b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 5 a1) (const_int 2)))");
    const size_t partner_idx = b0.instructions.size();
    if (partner_is_parallel_clobber) {
      b0.AddPatternOnly(
          "(parallel[ (set (reg:DI 8 t0) (plus:DI (reg:DI 4 a0) (reg:DI 6 a2))) "
          "(clobber (reg:SI 10 t2)) ] ) (expr_list:REG_UNUSED (reg:SI 10 t2) (nil))");
    } else {
      b0.AddPatternOnly("(set (reg:SI 10 t2) (plus:SI (reg:SI 4 a0) (const_int 3)))");
      b0.AddPatternOnly("(set (reg:DI 8 t0) (plus:DI (reg:DI 4 a0) (reg:DI 6 a2)))");
      b0.AddPatternOnly(
          "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 10 t2))) "
          "(expr_list:REG_DEAD (reg:SI 10 t2) (nil))");
    }
    b0.AddPatternOnly(
        "(set (reg:SI 4 a0) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 3 v1) (nil)))");
    const size_t p_idx = b0.instructions.size();
    b0.AddPatternOnly("(set (reg:SI 10 t2) (plus:SI (reg:SI 4 a0) (const_int 7)))");
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 10 t2) (subreg:SI (reg:DI 8 t0) 1))) "
        "(expr_list:REG_DEAD (reg:SI 10 t2) (expr_list:REG_DEAD (reg:DI 8 t0) (nil)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    return std::tuple<RtlControlFlowGraph, size_t, size_t>(InvertAlterReg(cfg, o2_prof, 72),
                                                           partner_idx, p_idx);
  };
  {
    const auto [out, partner_idx, p_idx] =
        run_same_block_partner(/*partner_is_parallel_clobber=*/true);
    const auto partner_pn = ParsePatternAndNotes(out.rpo_blocks[0].instructions[partner_idx]);
    const auto p_pn = ParsePatternAndNotes(out.rpo_blocks[0].instructions[p_idx]);
    ASSERT_TRUE(partner_pn.ok() && p_pn.ok()) << out.FormatSummary();
    ASSERT_EQ(partner_pn->pattern.op, RtlOp::kParallel) << out.FormatSummary();
    ASSERT_EQ(partner_pn->pattern.children[1].op, RtlOp::kClobber) << out.FormatSummary();
    ASSERT_TRUE(partner_pn->pattern.children[1].children[0].IsPseudoReg()) << out.FormatSummary();
    const int clob_reg = partner_pn->pattern.children[1].children[0].RegNo();
    ASSERT_TRUE(p_pn->pattern.SetDest().IsPseudoReg()) << out.FormatSummary();
    EXPECT_EQ(p_pn->pattern.SetDest().RegNo(), clob_reg) << out.FormatSummary();
  }
  {
    const auto [out, partner_idx, p_idx] =
        run_same_block_partner(/*partner_is_parallel_clobber=*/false);
    const auto partner_pn = ParsePatternAndNotes(out.rpo_blocks[0].instructions[partner_idx]);
    const auto p_pn = ParsePatternAndNotes(out.rpo_blocks[0].instructions[p_idx]);
    ASSERT_TRUE(partner_pn.ok() && p_pn.ok()) << out.FormatSummary();
    ASSERT_TRUE(partner_pn->pattern.SetDest().IsPseudoReg()) << out.FormatSummary();
    ASSERT_TRUE(p_pn->pattern.SetDest().IsPseudoReg()) << out.FormatSummary();
    EXPECT_EQ(partner_pn->pattern.SetDest().RegNo(), p_pn->pattern.SetDest().RegNo())
        << out.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest, DisjointBlockGlobalLocalCoalesceGuardsBirthingSingleSetSched1Order) {
  // Mirrors `sched.c:2469-2501, 2538-2546` (`birthing_insn_p` +
  // `adjust_priority`): in a 3-block diamond/chain CFG (`B0 -> B1 -> B2` and
  // `B0 -> B2`) under `-O2` (`RunsSched1() == true`), merging a single-set
  // already-matching local pseudo `p_loc` on `$8 t0` in `B1` into a disjoint
  // single-set global pseudo `p_glob` on `$8 t0` (`B0, B2`) raises `reg_n_sets`
  // from `1` to `2` and disables `BirthingInsnP` priority promotion on `p_loc`'s
  // birth in `B1`. When `B1` is not yet `kSched1`-achievable and losing
  // `BirthingInsnP` changes `B1`'s `Phase::kSched1` schedule (`comp` outranks
  // `p_loc`'s unpromoted birth), `TryCoalesceDisjointBlockGlobalWithLocal`
  // rejects coalescing `p_loc` with `p_glob` (negative); when `comp` depends on
  // `p_loc`'s consumer so `Phase::kSched1` order is invariant to `reg_n_sets`,
  // coalescing succeeds and reconciles `p_glob`'s global priority against `$9`
  // (positive).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};

  auto build_and_run = [&](bool make_b2_sched1_invariant) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.is_leaf_function = true;
    cfg.rpo_blocks.resize(3);

    // B0 (`successors = {1, 2}`): leaf function where `$4, $5` are unmodified
    // incoming parameter hard regs live across `B0 -> B1`, `$2, $3` are high-ref
    // globals taking `$2, $3`, leaving `$6 a2` (`p_glob`, 2 refs) and `$7 a3`
    // (`p_comp`, 3 refs) contesting `$6`:
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1, 2};
    // Keep `B0` in exact `Phase::kSched1` order (`priority == 2` producers
    // `$2, $3, $7` ahead of `priority == 1` stores and `$6`).
    b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 5 a1) (const_int 2)))");
    b0.AddPatternOnly("(set (reg:SI 7 a3) (plus:SI (reg:SI 5 a1) (const_int 20)))");
    const size_t b0_glob_idx = b0.instructions.size();
    b0.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 4 a0) (const_int 10)))");
    b0.AddPatternOnly("(set (mem:SI (reg:SI 4 a0)) (reg:SI 2 v0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 4))) (reg:SI 2 v0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 8))) (reg:SI 2 v0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 12))) (reg:SI 3 v1))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 16))) (reg:SI 3 v1))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 20))) (reg:SI 3 v1))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 24))) (reg:SI 7 a3))");
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (eq (reg:SI 5 a1) (const_int 0)) (label_ref L2) (pc)))");

    // B1 (`0 -> 1 -> 2`): kills `$2, $3`, then pads `25` stores before killing
    // `$6 (p_glob), $7 (p_comp), $5` so `density(p_glob + p_loc) = 5 / 38 <
    // 4 / 26` cannot evict `B2`'s `local_alloc` occupants on `$2, $3, $5` in
    // `global.c:1102-1157` (`find_reg`), while `allocno_compare` priority
    // `2 * 5 / 38 = 0.263 > 1 * 3 / 31 = 0.097` cleanly outranks `p_comp`!
    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 28))) (reg:SI 2 v0)) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    b1.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 32))) (reg:SI 3 v1)) "
        "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
    // Pad `B1` with 30 independent stores so `p_glob` (`$6 a2`) has a long
    // live range (`len >= 43`) and `global_alloc` priority `(1000*5)/43 = 116`,
    // strictly below all of `B2`'s remaining locals (`>= 230`) even if merged.
    for (int k = 0; k < 30; ++k) {
      b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 4 a0) (const_int " +
                        std::to_string(64 + 4 * k) + "))) (reg:SI 4 a0))");
    }
    b1.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 36))) (reg:SI 6 a2)) "
        "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
    b1.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 40))) (reg:SI 7 a3)) "
        "(expr_list:REG_DEAD (reg:SI 7 a3) (nil))");
    b1.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 44))) (reg:SI 5 a1)) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");

    // B2 (`L2`, single exit block, `predecessors = {0, 1}`): all stores chain
    // through `REG_DEP_OUTPUT` (`cost = 1`), ending at `sw 44($4), $2`, so the
    // store order is uniquely fixed and `b2_sched` is fixed-point idempotent.
    // 4 overlapping local webs have strict density order `83 (333) -> $2 v0`,
    // `82 (300) -> $3 v1`, `81 (272) -> $5 a1`, `80 (176) -> $6 a2` (`p_loc`).
    RtlControlFlowGraph b2_pre;
    b2_pre.pass = RtlPassKind::kCombine;
    b2_pre.rpo_blocks.resize(1);
    RtlBasicBlock& pre_blk = b2_pre.rpo_blocks[0];
    pre_blk.id = 0;
    pre_blk.AddPatternOnly("(set (reg:SI 81) (mem/u:SI (plus:SI (reg:SI 4 a0) (const_int 48))))");
    pre_blk.AddPatternOnly("(set (reg:SI 83) (plus:SI (reg:SI 4 a0) (const_int 20)))");
    pre_blk.AddPatternOnly("(set (reg:SI 83) (plus:SI (reg:SI 83) (const_int 2)))");
    pre_blk.AddPatternOnly("(set (reg:SI 83) (plus:SI (reg:SI 83) (const_int 4)))");
    pre_blk.AddPatternOnly("(set (reg:SI 83) (plus:SI (reg:SI 83) (const_int 8)))");
    if (make_b2_sched1_invariant) {
      // `add 80` depends directly on `lw/u 82, 0(83)`, serializing both `82`
      // and `83` behind `add 80` while `lw/u 81, 48($4)` is held on `kUnitMemory`.
      pre_blk.AddPatternOnly("(set (reg:SI 82) (mem/u:SI (reg:SI 83)))");
      pre_blk.AddPatternOnly("(set (reg:SI 80) (plus:SI (reg:SI 82) (const_int 7)))");
      pre_blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 44))) (reg:SI 80))");
      pre_blk.AddPatternOnly(
          "(set (mem:SI (reg:SI 83)) (reg:SI 4 a0)) "
          "(expr_list:REG_DEAD (reg:SI 83) (nil))");
    } else {
      // `sw 0(83), 80` holds `lw/u 81, 48($4)` (`pri = 7`) at `ready[0]` on
      // `kUnitMemory` while simultaneously unblocking `add 83, 8` (`pri = 3`,
      // `BirthingInsnP == false`) and `add 80` (`base pri = 1`, promoted to `7`
      // iff `reg_n_sets[80] == 1`).
      pre_blk.AddPatternOnly("(set (reg:SI 80) (plus:SI (reg:SI 4 a0) (const_int 7)))");
      pre_blk.AddPatternOnly("(set (mem:SI (reg:SI 83)) (reg:SI 80))");
    }
    for (int k = 0; k < 5; ++k) {
      pre_blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 44))) (reg:SI 4 a0))");
    }
    pre_blk.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 44))) (reg:SI 80)) "
        "(expr_list:REG_DEAD (reg:SI 80) (nil))");
    for (int k = 0; k < 2; ++k) {
      pre_blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 44))) (reg:SI 81))");
    }
    pre_blk.AddPatternOnly("(set (reg:SI 81) (mem/u:SI (reg:SI 81)))");
    if (!make_b2_sched1_invariant) {
      pre_blk.AddPatternOnly(
          "(set (reg:SI 82) (mem/u:SI (reg:SI 83))) "
          "(expr_list:REG_DEAD (reg:SI 83) (nil))");
    }
    for (int k = 0; k < 3; ++k) {
      pre_blk.AddPatternOnly("(set (reg:SI 82) (plus:SI (reg:SI 82) (const_int 1)))");
    }
    pre_blk.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (mem/u:SI (reg:SI 81))) "
        "(expr_list:REG_DEAD (reg:SI 81) (nil))");
    pre_blk.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 44))) (reg:SI 82)) "
        "(expr_list:REG_DEAD (reg:SI 82) (nil))");
    pre_blk.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 44))) (reg/i:SI 2 v0)) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    pre_blk.AddPatternOnly("(use (reg/i:SI 2 v0))");
    pre_blk.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    pre_blk.SyncRtlInsnsFromInstructions();

    const RtlControlFlowGraph b2_sched =
        sched_model::RunScheduleInsns(b2_pre, o2_prof, sched_model::Phase::kSched1);
    auto& b2 = cfg.rpo_blocks[2];
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0, 1};
    // Post-`kSched1` live-length density order in `B2`:
    // `83` (`4` refs in `mult` stall, `len <= 7`) -> `$2 v0` (dead long before
    // `(set (reg/i:SI 2 v0) ...)` at the end of `B2`!),
    // `81` (`5` refs across `mult`) -> `$3 v1`,
    // `82` (`4` refs across `mult`) -> `$5 a1`,
    // `80` (`p_loc`, `3` refs) -> `$6 a2` (last!).
    auto replace_all = [](std::string s, std::string_view from, std::string_view to) {
      size_t pos = 0;
      while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
      }
      return s;
    };
    size_t b2_loc_idx = 0;
    for (const std::string& raw : b2_sched.rpo_blocks[0].instructions) {
      std::string mapped = replace_all(raw, "(reg:SI 83)", "(reg:SI 2 v0)");
      mapped = replace_all(mapped, "(reg:SI 82)", "(reg:SI 3 v1)");
      mapped = replace_all(mapped, "(reg:SI 81)", "(reg:SI 5 a1)");
      mapped = replace_all(mapped, "(reg:SI 80)", "(reg:SI 6 a2)");
      auto pn = ParsePatternAndNotes(mapped);
      if (pn.ok() && pn->pattern.IsSet() && pn->pattern.SetDest().IsHardReg() &&
          pn->pattern.SetDest().RegNo() == 6) {
        b2_loc_idx = b2.instructions.size();
      }
      b2.AddPatternOnly(mapped);
    }

    SyncAllBlocks(&cfg);
    RtlControlFlowGraph out = InvertAlterReg(cfg, o2_prof, 72);
    const auto p_glob_pn = ParsePatternAndNotes(out.rpo_blocks[0].instructions[b0_glob_idx]);
    const auto p_loc_pn = ParsePatternAndNotes(out.rpo_blocks[2].instructions[b2_loc_idx]);
    return std::tuple<RtlControlFlowGraph, int, int>(
        std::move(out), p_glob_pn.ok() ? p_glob_pn->pattern.SetDest().RegNo() : -1,
        p_loc_pn.ok() ? p_loc_pn->pattern.SetDest().RegNo() : -1);
  };

  // Negative: losing `BirthingInsnP` (`reg_n_sets: 1 -> 2`) flips `B1`'s
  // `Phase::kSched1` order, so `TryCoalesceDisjointBlockGlobalWithLocal`
  // rejects merging `p_loc` into `p_glob` (`loc_reg != glob_reg`).
  {
    const auto [out, glob_reg, loc_reg] = build_and_run(/*make_b1_sched1_invariant=*/false);
    ASSERT_GE(glob_reg, 68) << out.FormatSummary();
    ASSERT_GE(loc_reg, 68) << out.FormatSummary();
    EXPECT_NE(glob_reg, loc_reg) << out.FormatSummary();
  }

  // Positive: when `B1`'s `Phase::kSched1` order is invariant to `reg_n_sets`,
  // `p_loc` coalesces into `p_glob` to resolve `p_glob`'s `$8` vs `$9` priority.
  {
    const auto [out, glob_reg, loc_reg] = build_and_run(/*make_b1_sched1_invariant=*/true);
    ASSERT_GE(glob_reg, 68) << out.FormatSummary();
    ASSERT_GE(loc_reg, 68) << out.FormatSummary();
    EXPECT_EQ(glob_reg, loc_reg) << out.FormatSummary();
  }
}

TEST(InvertAlterRegUnitTest, CrossBlockHardReg30MemOffsetDisambiguatesUneliminatedFpRegEquivNote) {
  // Mirrors `reload1.c:1917-1929, 2598-2620`: when `!frame_pointer_needed`,
  // an uneliminated `(reg:SI 30 $fp)` inside a `REG_EQUIV (mem (+ $fp 24))`
  // note in `B0` (paired with a `$sp+24` stack `MEM` in `B0`) stays `(reg:SI 30 $fp)`
  // when no pattern in the function dereferences `(+ $30 24)` (negative for
  // pseudo rewrite), whereas if `B1` dereferences `(mem (+ $30 24))` via a
  // pointer pseudo allocated to `$30` (`func_fp_mem_offsets.contains(24)`),
  // `B0`'s note datum rewrites `$30` to that pointer pseudo (positive).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto run_case = [&](bool b1_derefs_r30_plus_24) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 48;
    cfg.rpo_blocks.resize(2);
    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly(
        "(set (reg:SI 30 $fp) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))");
    b0.AddPatternOnly(
        "(set (reg:SI 9 t1) (plus:SI (reg:SI 8 t0) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) "
        "(expr_list:REG_EQUIV (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 24))) (nil)))");
    RtlBasicBlock& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.predecessors = {0};
    if (b1_derefs_r30_plus_24) {
      b1.AddPatternOnly(
          "(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 24)))) "
          "(expr_list:REG_DEAD (reg:SI 30 $fp) (nil))");
    } else {
      b1.AddPatternOnly(
          "(set (reg:SI 2 v0) (plus:SI (reg:SI 30 $fp) (const_int 5))) "
          "(expr_list:REG_DEAD (reg:SI 30 $fp) (nil))");
    }
    b1.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 9 t1))) "
        "(expr_list:REG_DEAD (reg:SI 9 t1) (expr_list:REG_DEAD (reg:SI 2 v0) (nil)))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    SyncAllBlocks(&cfg);
    return InvertAlterReg(cfg, o2_prof, 72);
  };

  const RtlControlFlowGraph unelim_out = run_case(/*b1_derefs_r30_plus_24=*/false);
  EXPECT_NE(unelim_out.rpo_blocks[0].instructions[2].find("(reg:SI 30 $fp)"), std::string::npos)
      << unelim_out.FormatSummary();

  const RtlControlFlowGraph ptr_out = run_case(/*b1_derefs_r30_plus_24=*/true);
  EXPECT_EQ(ptr_out.rpo_blocks[0].instructions[2].find("(reg:SI 30 $fp)"), std::string::npos)
      << ptr_out.FormatSummary();
}

TEST_F(InvertAlterRegTest,
       RewriteNoConflictNotePrefersCloserPostClobberReachAndFallsBackWhenTargetOverlaps) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000"}, {}};

  // Positive (`optabs.c:2485-2526`, `local-alloc.c:2282-2312`): when
  // `(clobber (reg:DI 18 s2)) (REG_LIBCALL)` is hoisted above the producer of
  // `src = $2` (`cur_reach_pseudo != target_pseudo`), `hi`'s
  // `(REG_NO_CONFLICT (reg:SI 2 v0))` (which does not read `$2` in its pattern)
  // must rewrite to the post-clobber `$2` pseudo rather than an earlier
  // pre-clobber `$2` pseudo.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 29, 31};
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.AddPatternOnly(
        "(set (mem:SI (reg:SI 5 a1)) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    b0.AddPatternOnly("(clobber (reg:DI 18 s2)) (insn_list:REG_LIBCALL (nil))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (ior:SI (reg:SI 6 a2) (const_int 5)))");
    b0.AddPatternOnly(
        "(set (subreg:SI (reg:DI 18 s2) 1) (reg:SI 2 v0)) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_NO_CONFLICT (reg:SI 2 v0) (nil)))");
    b0.AddPatternOnly(
        "(set (subreg:SI (reg:DI 18 s2) 0) (const_int 0)) "
        "(expr_list:REG_NO_CONFLICT (reg:SI 2 v0) (nil))");
    b0.AddPatternOnly("(set (reg:DI 18 s2) (reg:DI 18 s2)) (insn_list:REG_RETVAL (nil))");
    b0.AddPatternOnly("(set (reg/i:DI 2 v0) (reg:DI 18 s2))");
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    SyncAllBlocks(&cfg);

    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    auto p_def_new = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[3]);
    auto p_hi = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[5]);
    ASSERT_TRUE(p_def_new.ok() && p_hi.ok());
    ASSERT_TRUE(p_def_new->pattern.IsSet() && p_def_new->pattern.SetDest().IsReg());
    const int post_clobber_pseudo = p_def_new->pattern.SetDest().RegNo();
    int hi_nc_reg = -1;
    for (const RtlRegNote& rn : p_hi->reg_notes) {
      if (rn.kind == RtlMachineMode::kRegNoConflict && rn.datum.IsReg()) {
        hi_nc_reg = rn.datum.RegNo();
      }
    }
    EXPECT_EQ(hi_nc_reg, post_clobber_pseudo) << lifted.FormatSummary();
  }

  // Negative (`src == dh`, `cur_reach_pseudo == target_pseudo`): when `src`
  // overlaps `dh` (`$2` inside `(clobber (reg:DI 2 v0))`), `hi`'s
  // `(REG_NO_CONFLICT (reg:SI 2 v0))` falls back to `active_libcall_scope->pre_reach`
  // (the pre-clobber `$2` pseudo) instead of self-referencing `target_pseudo`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 3)))");
    b0.AddPatternOnly("(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))");
    b0.AddPatternOnly(
        "(set (subreg:SI (reg:DI 2 v0) 1) (reg:SI 2 v0)) "
        "(expr_list:REG_NO_CONFLICT (reg:SI 2 v0) (nil))");
    b0.AddPatternOnly(
        "(set (subreg:SI (reg:DI 2 v0) 0) (const_int 0)) "
        "(expr_list:REG_NO_CONFLICT (reg:SI 2 v0) (nil))");
    b0.AddPatternOnly("(set (reg:DI 2 v0) (reg:DI 2 v0)) (insn_list:REG_RETVAL (nil))");
    b0.AddPatternOnly("(set (mem:DI (reg:SI 5 a1)) (reg:DI 2 v0))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    SyncAllBlocks(&cfg);

    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_prof, 72);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    auto p_pre = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[0]);
    auto p_clob = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[1]);
    auto p_hi = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[3]);
    ASSERT_TRUE(p_pre.ok() && p_clob.ok() && p_hi.ok());
    const int pre_pseudo = p_pre->pattern.SetDest().RegNo();
    const int target_pseudo = p_clob->pattern.children[0].RegNo();
    ASSERT_NE(pre_pseudo, target_pseudo) << lifted.FormatSummary();
    int hi_nc_reg = -1;
    for (const RtlRegNote& rn : p_hi->reg_notes) {
      if (rn.kind == RtlMachineMode::kRegNoConflict && rn.datum.IsReg()) {
        hi_nc_reg = rn.datum.RegNo();
      }
    }
    EXPECT_EQ(hi_nc_reg, pre_pseudo) << lifted.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest, SameSizeGprSiSfUnionPunLiftsToSiPseudoWithSubregSf) {
  // Mirrors `stor-layout.c:893-925`, `config/mips/mips.h:1255-1258, 2914-2929`,
  // `config/mips/mips.c:3445-3446`, `regclass.c:958-976`,
  // `reload.c:1010-1026`, `reload1.c:2309-2326, 5704-5707`, and
  // `final.c:2095-2107`:
  // 1. Positive (valid post-reload MIPS RTL): a same-size `SImode`/`SFmode`
  //    union-punned GPR web on `$30 $fp` (under `!frame_pointer_needed`)
  //    unifies into one `SImode` pseudo `p` with `(subreg:SF (reg:SI p) 0)` at
  //    `SFmode` pattern operands and inside `REG_EQUAL` FP subexpressions, and
  //    bare `(reg:SI p)` at `SImode` operands and top-level `REG_DEAD` notes,
  //    verified via live GCC `VerifyGlobalReloadStageRightInverse` and
  //    `VerifyAlterRegRightInverse`.
  // 2. `-mips1` / `!mem_move_cost_6` (`PinNonMemMoveCost6GprFloatWebs`): a pure
  //    `SFmode` GPR web feeding `mtc1 -> add.s` stays pinned as a hard reg,
  //    while a union-punned `SI`/`SF` web still lifts.
  // 3. Negative (mixed-`volatil` transitive merge guard): `/v:SI` and `:SI`
  //    occurrences reaching through unflagged `:SF` stay pinned rather than
  //    merging into one pseudo component.
  // 4. Negative (pure `SFmode` GPR web under `mem_move_cost_6`) and Negative 5
  //    (mismatched `DImode`/`SFmode` pair) never wrap in `(subreg:SF (reg:SI))`
  //    and pass `VerifyAlterRegRightInverse`.
  const CompilationProfile o2_r4000{2, {"-O2", "-mips1", "-mcpu=r4000", "-Wa,-O2"}, {}};
  hooks_.ApplyCompilationProfile(o2_r4000);

  // Positive 1: valid post-reload MIPS RTL (`sub.s` -> `mfc1` into `$30 $fp` ->
  // `and:SI` -> `sw` -> `mtc1` into `$f16` -> `add.s` carrying `REG_DEAD` and
  // `REG_EQUAL` FP subexpression), plus live GCC right-inverse verification.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.basic_block_live_at_start[0] = {4, 29, 31, 44, 46};
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SF 36 $f4) (minus:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))",
                "(set (reg:SF 30 $fp) (reg:SF 36 $f4))",
                "(set (reg:SI 2 v0) (and:SI (reg:SI 30 $fp) (const_int 4095)))",
                "(set (mem:SI (reg:SI 4 a0)) (reg:SI 2 v0)) "
                "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))",
                "(set (reg:SF 48 $f16) (reg:SF 30 $fp))",
                "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 44 $f12) (reg:SF 48 $f16))) "
                "(expr_list:REG_DEAD (reg:SF 44 $f12) (expr_list:REG_DEAD (reg:SI 30 $fp) "
                "(expr_list:REG_EQUAL (plus:SF (reg:SF 44 $f12) (reg:SF 30 $fp)) (nil))))",
                "(use (reg/i:SF 32 $f0))",
            },
    });
    SyncAllBlocks(&cfg);

    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_r4000, 72);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    auto p_def = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[1]);
    auto p_and = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[2]);
    auto p_mtc = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[4]);
    auto p_add = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[5]);
    ASSERT_TRUE(p_def.ok() && p_and.ok() && p_mtc.ok() && p_add.ok());

    // Mirrors `reload.c:1013-1025` (`push_reload`) + `reload1.c:2309-2326`
    // (`alter_reg`): `mfc1` and `mtc1` stay bare hard `(reg:SF 30 $fp)` in
    // Stage 6 `pre_alter` while the downstream `SImode` reads and `REG_DEAD`
    // lift into a single unpinned `SImode` pseudo with `reg_n_sets[p] >= 1`
    // (Stage 5 `InvertReload` restores `(subreg:SF (reg:SI p) 0)`).
    ASSERT_TRUE(p_def->pattern.SetDest().IsHardReg()) << lifted.FormatSummary();
    EXPECT_EQ(p_def->pattern.SetDest().RegNo(), 30) << lifted.FormatSummary();
    EXPECT_EQ(p_def->pattern.SetDest().mode, RtlMachineMode::kSf) << lifted.FormatSummary();

    // `and:SI` reads `(reg:SI pun_pseudo)` directly.
    ASSERT_EQ(p_and->pattern.SetSrc().children.size(), 2u);
    ASSERT_TRUE(p_and->pattern.SetSrc().children[0].IsPseudoReg()) << lifted.FormatSummary();
    const int pun_pseudo = p_and->pattern.SetSrc().children[0].RegNo();
    EXPECT_EQ(p_and->pattern.SetSrc().children[0].mode, RtlMachineMode::kSi)
        << lifted.FormatSummary();
    ASSERT_TRUE(lifted.sideband.reg_renumber.contains(pun_pseudo)) << lifted.FormatSummary();
    EXPECT_EQ(lifted.sideband.reg_renumber.at(pun_pseudo), 30) << lifted.FormatSummary();
    ASSERT_TRUE(lifted.sideband.reg_n_sets.contains(pun_pseudo)) << lifted.FormatSummary();
    EXPECT_GE(lifted.sideband.reg_n_sets.at(pun_pseudo), 1) << lifted.FormatSummary();

    // `mtc1` keeps bare hard `(reg:SF 30 $fp)` in Stage 6 `pre_alter`.
    EXPECT_TRUE(p_mtc->pattern.SetSrc().IsHardReg()) << lifted.FormatSummary();
    EXPECT_EQ(p_mtc->pattern.SetSrc().RegNo(), 30) << lifted.FormatSummary();
    EXPECT_EQ(p_mtc->pattern.SetSrc().mode, RtlMachineMode::kSf) << lifted.FormatSummary();

    // `add.s` carries top-level `(REG_DEAD (reg:SI pun_pseudo))` AND keeps
    // bare `(reg:SF 30 $fp)` in `REG_EQUAL` at Stage 6 `pre_alter`.
    bool saw_si_dead = false;
    bool saw_bare_equal = false;
    for (const RtlRegNote& rn : p_add->reg_notes) {
      if (rn.kind == RtlMachineMode::kRegDead && rn.datum.IsPseudoReg() &&
          rn.datum.RegNo() == pun_pseudo && rn.datum.mode == RtlMachineMode::kSi) {
        saw_si_dead = true;
      }
      if (rn.kind == RtlMachineMode::kRegEqual && rn.datum.op == RtlOp::kPlus &&
          rn.datum.mode == RtlMachineMode::kSf && rn.datum.children.size() == 2 &&
          rn.datum.children[1].IsHardReg() && rn.datum.children[1].RegNo() == 30 &&
          rn.datum.children[1].mode == RtlMachineMode::kSf) {
        saw_bare_equal = true;
      }
    }
    EXPECT_TRUE(saw_si_dead) << lifted.FormatSummary();
    EXPECT_TRUE(saw_bare_equal) << lifted.FormatSummary();
    const RightInverseResult pos1_res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(pos1_res.matches) << pos1_res.diff_detail;

    // Live GCC `global_alloc + reload` round-trip on the unfolded pre-reload
    // union-punned CFG proves `reload.c:1010-1026` produces valid post-reload
    // RTL with bare `(reg:SF 3 v1)` on `mfc1` + `(reg:SI 3 v1)` on `and:SI` and
    // `(REG_DEAD (reg:SI 3 v1))` on `add.s`, which `InvertAlterReg` lifts to
    // `(subreg:SF (reg:SI p) 0)`.
    RtlControlFlowGraph pre_global;
    pre_global.pass = RtlPassKind::kLreg;
    pre_global.sideband.frame_pointer_needed = false;
    pre_global.sideband.basic_block_live_at_start[0] = {4, 29, 31, 44, 46};
    pre_global.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (subreg:SF (reg:SI 72) 0) (minus:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))",
                "(set (reg:SI 73) (and:SI (reg:SI 72) (const_int 4095)))",
                "(set (mem:SI (reg:SI 4 a0)) (reg:SI 73)) "
                "(expr_list:REG_DEAD (reg:SI 73) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))",
                "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 44 $f12) (subreg:SF (reg:SI 72) 0))) "
                "(expr_list:REG_DEAD (reg:SF 44 $f12) (expr_list:REG_DEAD (reg:SI 72) (nil)))",
                "(use (reg/i:SF 32 $f0))",
            },
    });
    pre_global.sideband.max_regno = 74;
    pre_global.sideband.reg_renumber = {{72, -1}, {73, 2}};
    pre_global.sideband.reg_n_refs = {{72, 3}, {73, 2}};
    pre_global.sideband.reg_n_sets = {{72, 1}, {73, 1}};
    pre_global.sideband.reg_n_deaths = {{72, 1}, {73, 1}};
    pre_global.sideband.reg_live_length = {{72, 4}, {73, 2}};
    SyncAllBlocks(&pre_global);

    RtlControlFlowGraph expected_greg;
    expected_greg.pass = RtlPassKind::kGreg;
    expected_greg.sideband.frame_pointer_needed = false;
    expected_greg.sideband.basic_block_live_at_start[0] = {4, 29, 31, 44, 46};
    expected_greg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SF 34 $f2) (minus:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))",
                "(set (reg:SF 3 v1) (reg:SF 34 $f2))",
                "(set (reg:SI 2 v0) (and:SI (reg:SI 3 v1) (const_int 4095)))",
                "(set (mem:SI (reg:SI 4 a0)) (reg:SI 2 v0)) "
                "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))",
                "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 44 $f12) (reg:SF 34 $f2))) "
                "(expr_list:REG_DEAD (reg:SF 44 $f12) (expr_list:REG_DEAD (reg:SI 3 v1) (nil)))",
                "(use (reg/i:SF 32 $f0))",
            },
    });
    SyncAllBlocks(&expected_greg);
    const RightInverseResult stage_res =
        verifier_.VerifyGlobalReloadStageRightInverse(expected_greg, pre_global);
    EXPECT_TRUE(stage_res.matches) << stage_res.diff_detail;
    const RtlControlFlowGraph fwd_lifted = InvertAlterReg(expected_greg, o2_r4000, 72);
    auto fwd_mfc = ParsePatternAndNotes(fwd_lifted.rpo_blocks[0].instructions[1]);
    auto fwd_and = ParsePatternAndNotes(fwd_lifted.rpo_blocks[0].instructions[2]);
    ASSERT_TRUE(fwd_mfc.ok() && fwd_and.ok());
    EXPECT_TRUE(fwd_mfc->pattern.SetDest().IsHardReg()) << fwd_lifted.FormatSummary();
    EXPECT_EQ(fwd_mfc->pattern.SetDest().RegNo(), 3) << fwd_lifted.FormatSummary();
    ASSERT_TRUE(fwd_and->pattern.SetSrc().children[0].IsPseudoReg()) << fwd_lifted.FormatSummary();
    const int fwd_p = fwd_and->pattern.SetSrc().children[0].RegNo();
    EXPECT_EQ(fwd_lifted.sideband.reg_renumber.at(fwd_p), 3) << fwd_lifted.FormatSummary();
    EXPECT_GE(fwd_lifted.sideband.reg_n_sets.at(fwd_p), 1) << fwd_lifted.FormatSummary();
    const RightInverseResult fwd_alter_res = verifier_.VerifyAlterRegRightInverse(expected_greg);
    EXPECT_TRUE(fwd_alter_res.matches) << fwd_alter_res.diff_detail;

    // Direct `VerifyAlterRegRightInverse` on a non-reloaded `(subreg:SF (reg:SI
    // 30 $fp) 0)` post-`alter_reg` CFG.
    RtlControlFlowGraph subreg_cfg;
    subreg_cfg.pass = RtlPassKind::kGreg;
    subreg_cfg.sideband.frame_pointer_needed = false;
    subreg_cfg.sideband.basic_block_live_at_start[0] = {4, 29, 31, 44};
    subreg_cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (subreg:SF (reg:SI 30 $fp) 0) (reg:SF 44 $f12))",
                "(set (reg:SI 2 v0) (and:SI (reg:SI 30 $fp) (const_int 4095))) "
                "(expr_list:REG_DEAD (reg:SI 30 $fp) (nil))",
                "(set (reg/i:SI 2 v0) (reg:SI 2 v0))",
                "(use (reg/i:SI 2 v0))",
            },
    });
    SyncAllBlocks(&subreg_cfg);
    const RightInverseResult alter_res = verifier_.VerifyAlterRegRightInverse(subreg_cfg);
    EXPECT_TRUE(alter_res.matches) << alter_res.diff_detail;
  }

  // Case 2: `-mips1` / `!mem_move_cost_6` (R3000) exercises
  // `PinNonMemMoveCost6GprFloatWebs`: pure `SFmode` GPR web feeding `mtc1 ->
  // add.s` MUST stay pinned as hard reg `$16 s0` (passing
  // `VerifyAlterRegRightInverse`), whereas a union-punned `SI`/`SF` web on
  // `$16 s0` is NOT pinned and lifts to `(subreg:SF (reg:SI p) 0)`.
  {
    const CompilationProfile o2_r3000{2, {"-O2", "-mips1"}, {}};
    hooks_.ApplyCompilationProfile(o2_r3000);

    RtlControlFlowGraph pure_sf_cfg;
    pure_sf_cfg.pass = RtlPassKind::kGreg;
    pure_sf_cfg.sideband.basic_block_live_at_start[0] = {29, 31, 44, 46};
    pure_sf_cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SF 16 s0) (reg:SF 44 $f12))",
                "(set (reg:SF 48 $f16) (reg:SF 16 s0))",
                "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 48 $f16) (reg:SF 46 $f14))) "
                "(expr_list:REG_DEAD (reg:SF 16 s0) (expr_list:REG_DEAD (reg:SF 46 $f14) (nil)))",
                "(use (reg/i:SF 32 $f0))",
            },
    });
    SyncAllBlocks(&pure_sf_cfg);
    const RtlControlFlowGraph pinned_sf = InvertAlterReg(pure_sf_cfg, o2_r3000, 72);
    for (const auto& [pseudo, hr] : pinned_sf.sideband.reg_renumber) {
      EXPECT_NE(hr, 16) << "Expected pure SF GPR web pinned under -mips1 (R3000): "
                        << pinned_sf.FormatSummary();
    }
    const RightInverseResult r3k_res = verifier_.VerifyAlterRegRightInverse(pure_sf_cfg);
    EXPECT_TRUE(r3k_res.matches) << r3k_res.diff_detail;

    // Standalone `mfc1` from FP argument `$f12` is NOT a proven FP ALU output
    // reload (`IsProvenFpAluMfc1OutputReload` returns false), so `$16 s0` stays
    // pinned across the mode mismatch.
    RtlControlFlowGraph standalone_mfc_cfg;
    standalone_mfc_cfg.pass = RtlPassKind::kGreg;
    standalone_mfc_cfg.sideband.basic_block_live_at_start[0] = {4, 29, 31, 44, 46};
    standalone_mfc_cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SF 16 s0) (reg:SF 44 $f12))",
                "(set (reg:SI 2 v0) (and:SI (reg:SI 16 s0) (const_int 4095)))",
                "(set (mem:SI (reg:SI 4 a0)) (reg:SI 2 v0)) "
                "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))",
                "(set (reg:SF 48 $f16) (reg:SF 16 s0))",
                "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 48 $f16) (reg:SF 46 $f14))) "
                "(expr_list:REG_DEAD (reg:SI 16 s0) (expr_list:REG_DEAD (reg:SF 46 $f14) (nil)))",
                "(use (reg/i:SF 32 $f0))",
            },
    });
    SyncAllBlocks(&standalone_mfc_cfg);
    const RtlControlFlowGraph pinned_standalone = InvertAlterReg(standalone_mfc_cfg, o2_r3000, 72);
    for (const auto& [pseudo, hr] : pinned_standalone.sideband.reg_renumber) {
      EXPECT_NE(hr, 16) << "Standalone mfc1 from $f12 must stay pinned: "
                        << pinned_standalone.FormatSummary();
    }
    const RightInverseResult standalone_res =
        verifier_.VerifyAlterRegRightInverse(standalone_mfc_cfg);
    EXPECT_TRUE(standalone_res.matches) << standalone_res.diff_detail;

    // Proven FP ALU `mfc1` under `-mips1` (R3000): `mfc1` stays bare `(reg:SF 3 v1)`
    // in Stage 6 `pre_alter` while downstream `SImode` reads and `REG_DEAD` lift
    // cleanly into an unpinned `SImode` pseudo with `reg_n_sets >= 1`.
    RtlControlFlowGraph pun_sf_cfg;
    pun_sf_cfg.pass = RtlPassKind::kGreg;
    pun_sf_cfg.sideband.basic_block_live_at_start[0] = {4, 29, 31, 44, 46};
    pun_sf_cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SF 34 $f2) (minus:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))",
                "(set (reg:SF 3 v1) (reg:SF 34 $f2))",
                "(set (reg:SI 2 v0) (and:SI (reg:SI 3 v1) (const_int 4095)))",
                "(set (mem:SI (reg:SI 4 a0)) (reg:SI 2 v0)) "
                "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))",
                "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 44 $f12) (reg:SF 34 $f2))) "
                "(expr_list:REG_DEAD (reg:SF 44 $f12) (expr_list:REG_DEAD (reg:SI 3 v1) (nil)))",
                "(use (reg/i:SF 32 $f0))",
            },
    });
    SyncAllBlocks(&pun_sf_cfg);
    const RtlControlFlowGraph lifted_pun = InvertAlterReg(pun_sf_cfg, o2_r3000, 72);
    auto pun_and = ParsePatternAndNotes(lifted_pun.rpo_blocks[0].instructions[2]);
    ASSERT_TRUE(pun_and.ok());
    ASSERT_TRUE(pun_and->pattern.SetSrc().children[0].IsPseudoReg()) << lifted_pun.FormatSummary();
    const int pun_p = pun_and->pattern.SetSrc().children[0].RegNo();
    EXPECT_EQ(lifted_pun.sideband.reg_renumber.at(pun_p), 3) << lifted_pun.FormatSummary();
    EXPECT_GE(lifted_pun.sideband.reg_n_sets.at(pun_p), 1) << lifted_pun.FormatSummary();
    const RightInverseResult r3k_pun_res = verifier_.VerifyAlterRegRightInverse(pun_sf_cfg);
    EXPECT_TRUE(r3k_pun_res.matches) << r3k_pun_res.diff_detail;

    hooks_.ApplyCompilationProfile(o2_r4000);
  }

  // Negative 1 (ambiguous mixed-`volatil` integer reads after proven FP ALU
  // `mfc1`): an unflagged `SFmode` output reload on `$3 v1` reaching both
  // non-`/v` `(reg:SI 3 v1)` and `/v` `(reg/v:SI 3 v1)` sets
  // `pun_output_reload_ambiguous` and keeps both integer webs pinned.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.basic_block_live_at_start[0] = {29, 31, 44, 46};
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SF 34 $f2) (minus:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))",
                "(set (reg:SF 3 v1) (reg:SF 34 $f2))",
                "(set (reg:SI 2 v0) (and:SI (reg:SI 3 v1) (const_int 4095)))",
                "(set (reg:SI 8 t0) (ior:SI (reg/v:SI 3 v1) (const_int 1))) "
                "(expr_list:REG_DEAD (reg/v:SI 3 v1) (nil))",
                "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 8 t0))) "
                "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))",
                "(use (reg/i:SI 2 v0))",
            },
    });
    SyncAllBlocks(&cfg);

    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_r4000, 72);
    for (const auto& [pseudo, hr] : lifted.sideband.reg_renumber) {
      EXPECT_NE(hr, 3) << "Mixed-volatil SI/SF component must stay pinned: "
                       << lifted.FormatSummary();
    }
    EXPECT_EQ(lifted.FormatSummary().find("(subreg:SF (reg"), std::string::npos)
        << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Negative 2: pure `SFmode` GPR web on `$16 s0` (no `SImode` read/def) under
  // `mem_move_cost_6` never wraps in `(subreg:SF (reg:SI ...))`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.basic_block_live_at_start[0] = {29, 31, 44, 46};
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SF 16 s0) (reg:SF 44 $f12))",
                "(set (reg:SF 48 $f16) (reg:SF 16 s0))",
                "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 48 $f16) (reg:SF 46 $f14))) "
                "(expr_list:REG_DEAD (reg:SF 16 s0) (expr_list:REG_DEAD (reg:SF 46 $f14) (nil)))",
                "(use (reg/i:SF 32 $f0))",
            },
    });
    SyncAllBlocks(&cfg);

    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_r4000, 72);
    EXPECT_EQ(lifted.FormatSummary().find("(subreg:SF (reg:SI"), std::string::npos)
        << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Negative 3: mismatched `DImode`/`SFmode` pair on `$16 s0` is NOT unified
  // by `IsSameSizeGprIntFloatPunPair` (`DImode` != `SImode`).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.basic_block_live_at_start[0] = {4, 29, 31, 44};
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:DI 16 s0) (mem:DI (reg:SI 4 a0)))",
                "(set (reg:SF 48 $f16) (reg:SF 16 s0))",
                "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 48 $f16) (reg:SF 44 $f12))) "
                "(expr_list:REG_DEAD (reg:SF 44 $f12) (nil))",
                "(use (reg/i:SF 32 $f0))",
            },
    });
    SyncAllBlocks(&cfg);

    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_r4000, 72);
    EXPECT_EQ(lifted.FormatSummary().find("(subreg:SF (reg:SI"), std::string::npos)
        << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Negative 4: a pure-float `DFmode` GPR-allocated pseudo written by an FP ALU
  // `dmfc1` output reload and read ONLY in `DFmode` (never `DImode`) across a
  // call (when callee-saved FPRs `$f20-$f30` are exhausted) MUST stay unpinned
  // as a `DFmode` pseudo (not eagerly pinned by `pun_output_reload_def`).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.basic_block_live_at_start[0] = {4, 29, 31, 44, 46};
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:DF 34 $f2) (plus:DF (reg:DF 44 $f12) (reg:DF 46 $f14))) "
                "(expr_list:REG_DEAD (reg:DF 44 $f12) (expr_list:REG_DEAD (reg:DF 46 $f14) (nil)))",
                "(set (reg:DF 16 s0) (reg:DF 34 $f2))",
                "(set (reg:DF 62 $f30) (mem:DF (plus:SI (reg:SI 4 a0) (const_int 40))))",
                "(set (reg:DF 60 $f28) (mem:DF (plus:SI (reg:SI 4 a0) (const_int 32))))",
                "(set (reg:DF 58 $f26) (mem:DF (plus:SI (reg:SI 4 a0) (const_int 24))))",
                "(set (reg:DF 56 $f24) (mem:DF (plus:SI (reg:SI 4 a0) (const_int 16))))",
                "(set (reg:DF 54 $f22) (mem:DF (plus:SI (reg:SI 4 a0) (const_int 8))))",
                "(set (reg:DF 52 $f20) (mem:DF (reg:SI 4 a0))) "
                "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee_fp\"))) (const_int 16)) "
                "(clobber (reg:SI 31 ra)) ] )",
                "(set (reg:DF 38 $f6) (plus:DF (reg:DF 52 $f20) (reg:DF 52 $f20))) "
                "(expr_list:REG_DEAD (reg:DF 52 $f20) (nil))",
                "(set (reg:DF 38 $f6) (plus:DF (reg:DF 38 $f6) (reg:DF 54 $f22))) "
                "(expr_list:REG_DEAD (reg:DF 54 $f22) (nil))",
                "(set (reg:DF 38 $f6) (plus:DF (reg:DF 38 $f6) (reg:DF 56 $f24))) "
                "(expr_list:REG_DEAD (reg:DF 56 $f24) (nil))",
                "(set (reg:DF 38 $f6) (plus:DF (reg:DF 38 $f6) (reg:DF 58 $f26))) "
                "(expr_list:REG_DEAD (reg:DF 58 $f26) (nil))",
                "(set (reg:DF 38 $f6) (plus:DF (reg:DF 38 $f6) (reg:DF 60 $f28))) "
                "(expr_list:REG_DEAD (reg:DF 60 $f28) (nil))",
                "(set (reg:DF 38 $f6) (plus:DF (reg:DF 38 $f6) (reg:DF 62 $f30))) "
                "(expr_list:REG_DEAD (reg:DF 62 $f30) (nil))",
                "(set (reg:DF 36 $f4) (reg:DF 16 s0))",
                "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 38 $f6) (reg:DF 36 $f4))) "
                "(expr_list:REG_DEAD (reg:DF 16 s0) (nil))",
                "(use (reg/i:DF 32 $f0))",
            },
    });
    SyncAllBlocks(&cfg);
    cfg.rpo_blocks[0].rtl_insns[8].has_explicit_call_fusage = true;

    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_r4000, 72);
    auto mfc_pn = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[1]);
    auto mtc_pn = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[15]);
    ASSERT_TRUE(mfc_pn.ok() && mtc_pn.ok());
    ASSERT_TRUE(mfc_pn->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
    EXPECT_EQ(mfc_pn->pattern.SetDest().mode, RtlMachineMode::kDF) << lifted.FormatSummary();
    EXPECT_EQ(mtc_pn->pattern.SetSrc().RegNo(), mfc_pn->pattern.SetDest().RegNo())
        << lifted.FormatSummary();
    EXPECT_EQ(lifted.sideband.reg_renumber.at(mfc_pn->pattern.SetDest().RegNo()), 16)
        << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST_F(InvertAlterRegTest, SymmetricIntToFloatMtc1ReloadPunLiftsWithoutFloatRegDeadAndPinsWithIt) {
  // Mirrors `reload.c:1010-1026`, `reload1.c:2309-2326, 5704-5707`,
  // `final.c:2095-2107`, and `config/mips/mips.md:2485-2575` (`fix_trunc*`):
  // 1. Positive (single-SET `plus:SF`): `SImode`-defined `$2 v0` read in
  //    `SFmode` via reload `mtc1` `(set (reg:SF 34 $f2) (reg:SF 2 v0))`
  //    WITHOUT float `(REG_DEAD (reg:SF 2 v0))` while the consuming `plus:SF`
  //    carries integer `(REG_DEAD (reg:SI 2 v0))` lifts `$2 v0`'s `SImode` def
  //    and `REG_DEAD` into an unpinned `SImode` pseudo while leaving the
  //    `mtc1` source as bare `(reg:SF 2 v0)` in Stage 6 `pre_alter` (Stage 5
  //    `InvertReload` reconstructs `(subreg:SF (reg:SI p) 0)`), matching live
  //    GCC `VerifyGlobalReloadStageRightInverse`.
  // 2. Positive (`PARALLEL` `fix_truncsfsi2`): same lift when the first FP
  //    consumer is a `PARALLEL` carrying `(REG_DEAD (reg:SI 2 v0))`, verified
  //    against live GCC `VerifyGlobalReloadStageRightInverse`.
  // 3. Negative 1: when the `mtc1` move itself carries float `(REG_DEAD (reg:SF
  //    2 v0))`, `$2 v0` stays pinned and passes `VerifyAlterRegRightInverse`.
  // 4. Negative 2: when neither `mtc1` nor its consumer carries integer
  //    `(REG_DEAD (reg:SI 2 v0))`, `$2 v0` stays pinned and passes
  //    `VerifyAlterRegRightInverse`.
  // 5. Negative 3 (`PARALLEL` non-scan-past): when the first FP consumer is a
  //    `PARALLEL` `fix_truncsfsi2` WITHOUT `(REG_DEAD (reg:SI 2 v0))`, we do
  //    NOT scan past it to a later `plus:SF` carrying `(REG_DEAD (reg:SI 2
  //    v0))`; `$2 v0` stays pinned and passes `VerifyAlterRegRightInverse`.
  // 6. Negative 4 (fixed `$fp`): when `r_gpr == 30 ($fp)` with
  //    `frame_pointer_needed = true`, `$30 $fp` stays pinned and passes
  //    `VerifyAlterRegRightInverse`.
  const CompilationProfile o2_r4000{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  hooks_.ApplyCompilationProfile(o2_r4000);

  auto build_greg = [](bool mtc1_has_float_dead, bool consumer_has_int_dead) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31, 44};
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 2 v0) (xor:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
                "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
                mtc1_has_float_dead ? "(set (reg:SF 34 $f2) (reg:SF 2 v0)) "
                                      "(expr_list:REG_DEAD (reg:SF 2 v0) (nil))"
                                    : "(set (reg:SF 34 $f2) (reg:SF 2 v0))",
                consumer_has_int_dead
                    ? "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 44 $f12) (reg:SF 34 $f2))) "
                      "(expr_list:REG_DEAD (reg:SF 44 $f12) (expr_list:REG_DEAD (reg:SI 2 v0) "
                      "(nil)))"
                    : "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 44 $f12) (reg:SF 34 $f2))) "
                      "(expr_list:REG_DEAD (reg:SF 44 $f12) (nil))",
                "(use (reg/i:SF 32 $f0))",
            },
    });
    SyncAllBlocks(&cfg);
    return cfg;
  };

  {
    const RtlControlFlowGraph pos_cfg =
        build_greg(/*mtc1_has_float_dead=*/false, /*consumer_has_int_dead=*/true);
    const RtlControlFlowGraph pos = InvertAlterReg(pos_cfg, o2_r4000, 72);
    auto def_pn = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[0]);
    auto mtc_pn = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[1]);
    auto add_pn = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[2]);
    ASSERT_TRUE(def_pn.ok() && mtc_pn.ok() && add_pn.ok());
    ASSERT_TRUE(def_pn->pattern.SetDest().IsPseudoReg()) << pos.FormatSummary();
    const int p_si = def_pn->pattern.SetDest().RegNo();
    EXPECT_EQ(pos.sideband.reg_renumber.at(p_si), 2) << pos.FormatSummary();
    // `mtc1` stays bare `(reg:SF 2 v0)` in Stage 6 `pre_alter`; `REG_DEAD` lifts
    // to `(reg:SI p_si)`.
    EXPECT_TRUE(mtc_pn->pattern.SetSrc().IsHardReg()) << pos.FormatSummary();
    EXPECT_EQ(mtc_pn->pattern.SetSrc().RegNo(), 2) << pos.FormatSummary();
    bool saw_dead_p = false;
    for (const RtlRegNote& rn : add_pn->reg_notes) {
      if (rn.kind == RtlMachineMode::kRegDead && rn.datum.IsPseudoReg() &&
          rn.datum.RegNo() == p_si && rn.datum.mode == RtlMachineMode::kSi) {
        saw_dead_p = true;
      }
    }
    EXPECT_TRUE(saw_dead_p) << pos.FormatSummary();
    const RightInverseResult alter_res = verifier_.VerifyAlterRegRightInverse(pos_cfg);
    EXPECT_TRUE(alter_res.matches) << alter_res.diff_detail;

    RtlControlFlowGraph pre_global;
    pre_global.pass = RtlPassKind::kLreg;
    pre_global.sideband.frame_pointer_needed = false;
    pre_global.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31, 44};
    pre_global.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 72) (xor:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
                "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
                "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 44 $f12) (subreg:SF (reg:SI 72) 0))) "
                "(expr_list:REG_DEAD (reg:SF 44 $f12) (expr_list:REG_DEAD (reg:SI 72) (nil)))",
                "(use (reg/i:SF 32 $f0))",
            },
    });
    pre_global.sideband.max_regno = 73;
    pre_global.sideband.reg_renumber = {{72, 2}};
    pre_global.sideband.reg_n_refs = {{72, 2}};
    pre_global.sideband.reg_n_sets = {{72, 1}};
    pre_global.sideband.reg_n_deaths = {{72, 1}};
    pre_global.sideband.reg_live_length = {{72, 2}};
    SyncAllBlocks(&pre_global);

    RtlControlFlowGraph expected_greg;
    expected_greg.pass = RtlPassKind::kGreg;
    expected_greg.sideband.frame_pointer_needed = false;
    expected_greg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31, 44};
    expected_greg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 2 v0) (xor:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
                "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
                "(set (reg:SF 34 $f2) (reg:SF 2 v0))",
                "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 44 $f12) (reg:SF 34 $f2))) "
                "(expr_list:REG_DEAD (reg:SF 44 $f12) (expr_list:REG_DEAD (reg:SI 2 v0) (nil)))",
                "(use (reg/i:SF 32 $f0))",
            },
    });
    SyncAllBlocks(&expected_greg);
    const RightInverseResult stage_res =
        verifier_.VerifyGlobalReloadStageRightInverse(expected_greg, pre_global);
    EXPECT_TRUE(stage_res.matches) << stage_res.diff_detail;
  }

  // PARALLEL (`fix_truncsfsi2`) positive + negative (non-scan-past).
  {
    RtlControlFlowGraph pos_par_cfg;
    pos_par_cfg.pass = RtlPassKind::kGreg;
    pos_par_cfg.sideband.frame_pointer_needed = false;
    pos_par_cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    pos_par_cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 2 v0) (xor:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
                "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
                "(set (reg:SF 32 $f0) (reg:SF 2 v0))",
                "(parallel[ (set (reg/i:SI 2 v0) (fix:SI (reg:SF 32 $f0))) "
                "(clobber (reg:SI 3 v1)) (clobber (reg:SF 32 $f0)) ] ) "
                "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                "(use (reg/i:SI 2 v0))",
            },
    });
    SyncAllBlocks(&pos_par_cfg);
    const RtlControlFlowGraph pos_par = InvertAlterReg(pos_par_cfg, o2_r4000, 72);
    auto par_def_pn = ParsePatternAndNotes(pos_par.rpo_blocks[0].instructions[0]);
    auto par_mtc_pn = ParsePatternAndNotes(pos_par.rpo_blocks[0].instructions[1]);
    auto par_fix_pn = ParsePatternAndNotes(pos_par.rpo_blocks[0].instructions[2]);
    ASSERT_TRUE(par_def_pn.ok() && par_mtc_pn.ok() && par_fix_pn.ok());
    ASSERT_TRUE(par_def_pn->pattern.SetDest().IsPseudoReg()) << pos_par.FormatSummary();
    const int p_par = par_def_pn->pattern.SetDest().RegNo();
    EXPECT_EQ(pos_par.sideband.reg_renumber.at(p_par), 2) << pos_par.FormatSummary();
    EXPECT_TRUE(par_mtc_pn->pattern.SetSrc().IsHardReg()) << pos_par.FormatSummary();
    EXPECT_EQ(par_mtc_pn->pattern.SetSrc().RegNo(), 2) << pos_par.FormatSummary();
    bool saw_par_dead_p = false;
    for (const RtlRegNote& rn : par_fix_pn->reg_notes) {
      if (rn.kind == RtlMachineMode::kRegDead && rn.datum.IsPseudoReg() &&
          rn.datum.RegNo() == p_par && rn.datum.mode == RtlMachineMode::kSi) {
        saw_par_dead_p = true;
      }
    }
    EXPECT_TRUE(saw_par_dead_p) << pos_par.FormatSummary();
    const RightInverseResult par_alter_res = verifier_.VerifyAlterRegRightInverse(pos_par_cfg);
    EXPECT_TRUE(par_alter_res.matches) << par_alter_res.diff_detail;

    RtlControlFlowGraph pre_par_global;
    pre_par_global.pass = RtlPassKind::kLreg;
    pre_par_global.sideband.frame_pointer_needed = false;
    pre_par_global.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    pre_par_global.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 72) (xor:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
                "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
                "(parallel[ (set (reg/i:SI 2 v0) (fix:SI (subreg:SF (reg:SI 72) 0))) "
                "(clobber (scratch:SI)) (clobber (scratch:SF)) ] ) "
                "(expr_list:REG_DEAD (reg:SI 72) (nil))",
                "(use (reg/i:SI 2 v0))",
            },
    });
    pre_par_global.sideband.max_regno = 73;
    pre_par_global.sideband.reg_renumber = {{72, 2}};
    pre_par_global.sideband.reg_n_refs = {{72, 2}};
    pre_par_global.sideband.reg_n_sets = {{72, 1}};
    pre_par_global.sideband.reg_n_deaths = {{72, 1}};
    pre_par_global.sideband.reg_live_length = {{72, 2}};
    SyncAllBlocks(&pre_par_global);

    RtlControlFlowGraph expected_par_greg;
    expected_par_greg.pass = RtlPassKind::kGreg;
    expected_par_greg.sideband.frame_pointer_needed = false;
    expected_par_greg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    expected_par_greg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 2 v0) (xor:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
                "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
                "(set (reg:SF 32 $f0) (reg:SF 2 v0))",
                "(parallel[ (set (reg/i:SI 2 v0) (fix:SI (reg:SF 32 $f0))) "
                "(clobber (reg:SI 3 v1)) (clobber (reg:SF 32 $f0)) ] ) "
                "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                "(use (reg/i:SI 2 v0))",
            },
    });
    SyncAllBlocks(&expected_par_greg);
    const RightInverseResult stage_res =
        verifier_.VerifyGlobalReloadStageRightInverse(expected_par_greg, pre_par_global);
    EXPECT_TRUE(stage_res.matches) << stage_res.diff_detail;
  }
  {
    RtlControlFlowGraph neg_par_cfg;
    neg_par_cfg.pass = RtlPassKind::kGreg;
    neg_par_cfg.sideband.frame_pointer_needed = false;
    neg_par_cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31, 44};
    neg_par_cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 2 v0) (xor:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
                "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
                "(set (reg:SF 34 $f2) (reg:SF 2 v0))",
                "(parallel[ (set (reg:SI 8 t0) (fix:SI (reg:SF 34 $f2))) "
                "(clobber (reg:SI 3 v1)) (clobber (reg:SF 36 $f4)) ] ) "
                "(expr_list:REG_UNUSED (reg:SI 3 v1) (expr_list:REG_UNUSED (reg:SF 36 $f4) (nil)))",
                "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 44 $f12) (reg:SF 34 $f2))) "
                "(expr_list:REG_DEAD (reg:SF 44 $f12) (expr_list:REG_DEAD (reg:SI 2 v0) (nil)))",
                "(use (reg/i:SF 32 $f0))",
            },
    });
    SyncAllBlocks(&neg_par_cfg);
    const RtlControlFlowGraph neg_par = InvertAlterReg(neg_par_cfg, o2_r4000, 72);
    auto neg_par_def = ParsePatternAndNotes(neg_par.rpo_blocks[0].instructions[0]);
    ASSERT_TRUE(neg_par_def.ok());
    EXPECT_TRUE(neg_par_def->pattern.SetDest().IsHardReg()) << neg_par.FormatSummary();
    EXPECT_EQ(neg_par_def->pattern.SetDest().RegNo(), 2) << neg_par.FormatSummary();
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(neg_par_cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  for (bool float_dead : {true, false}) {
    const RtlControlFlowGraph neg_cfg =
        build_greg(/*mtc1_has_float_dead=*/float_dead, /*consumer_has_int_dead=*/false);
    const RtlControlFlowGraph neg = InvertAlterReg(neg_cfg, o2_r4000, 72);
    auto neg_def = ParsePatternAndNotes(neg.rpo_blocks[0].instructions[0]);
    ASSERT_TRUE(neg_def.ok());
    EXPECT_TRUE(neg_def->pattern.SetDest().IsHardReg()) << neg.FormatSummary();
    EXPECT_EQ(neg_def->pattern.SetDest().RegNo(), 2) << neg.FormatSummary();
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(neg_cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Negative 4: `$30 $fp` with `frame_pointer_needed = true` stays pinned.
  {
    RtlControlFlowGraph neg_fp_cfg;
    neg_fp_cfg.pass = RtlPassKind::kGreg;
    neg_fp_cfg.sideband.frame_pointer_needed = true;
    neg_fp_cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 30, 31, 44};
    neg_fp_cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SF 48 $f16) (reg:SF 30 $fp))",
                "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 44 $f12) (reg:SF 48 $f16))) "
                "(expr_list:REG_DEAD (reg:SF 44 $f12) (expr_list:REG_DEAD (reg:SI 30 $fp) (nil)))",
                "(use (reg/i:SF 32 $f0))",
            },
    });
    SyncAllBlocks(&neg_fp_cfg);
    const RtlControlFlowGraph neg_fp = InvertAlterReg(neg_fp_cfg, o2_r4000, 72);
    for (const auto& [pseudo, hr] : neg_fp.sideband.reg_renumber) {
      EXPECT_NE(hr, 30) << neg_fp.FormatSummary();
    }
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(neg_fp_cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST_F(InvertAlterRegTest, DemoteRematerializedConstDoubleScratchesNonSelfLoopPositiveAndNegative) {
  const CompilationProfile o2_mips1{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips1", "-funsigned-char"}};
  auto build_cfg = [](bool has_equiv_or_dead) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 96;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.basic_block_live_at_start[0] = {4, 29, 31, 44, 46};
    cfg.sideband.basic_block_live_at_start[1] = {29, 31, 44, 46};
    // Non-self-loop 2-block CFG: B0 proves `$f0` (reg 32) as an FP reload spill
    // register via a stack spill store/load; B1 rematerializes `const_double`
    // into `$f0` (first free call-used FPR in B1 so `local_alloc` allocates
    // `$f0` when it is NOT demoted as a reload scratch).
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.instructions = {
        "(set (reg:DF 32 $f0) (plus:DF (reg:DF 44 $f12) (reg:DF 46 $f14)))",
        "(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:DF 32 $f0))",
        "(set (reg:DF 32 $f0) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 32))))",
        "(set (reg:DF 44 $f12) (plus:DF (reg:DF 44 $f12) (reg:DF 32 $f0))) "
        "(expr_list:REG_DEAD (mem:DF (plus:SI (reg:SI 29 sp) (const_int 32))) (nil))",
    };
    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    b1.instructions = {
        has_equiv_or_dead ? "(set (reg:DF 32 $f0) (const_double:DF (cc0) 0 0)) "
                            "(expr_list:REG_EQUIV (const_double:DF (cc0) 0 0) (nil))"
                          : "(set (reg:DF 32 $f0) (const_double:DF (cc0) 0 0))",
        has_equiv_or_dead
            ? "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 44 $f12) (reg:DF 32 $f0))) "
              "(expr_list:REG_DEAD (reg:DF 44 $f12) (expr_list:REG_DEAD (reg:DF 32 $f0) (nil)))"
            : "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 44 $f12) (reg:DF 32 $f0))) "
              "(expr_list:REG_DEAD (reg:DF 44 $f12) (nil))",
        "(use (reg/i:DF 32 $f0))",
    };
    cfg.rpo_blocks.push_back(std::move(b0));
    cfg.rpo_blocks.push_back(std::move(b1));
    SyncAllBlocks(&cfg);
    return cfg;
  };

  // Positive: in non-self-loop B1, note-free `(set (reg:DF 32 $f0) (const_double ...))`
  // into proven FP spill reg `$f0` with no `(REG_DEAD $f0)` on consumer is
  // demoted back to raw hard reg `(reg:DF 32 $f0)` (reload scratch).
  const RtlControlFlowGraph pos =
      InvertAlterReg(build_cfg(/*has_equiv_or_dead=*/false), o2_mips1, 72);
  ASSERT_EQ(pos.rpo_blocks.size(), 2u);
  auto pos_cd = ParsePatternAndNotes(pos.rpo_blocks[1].instructions[0]);
  ASSERT_TRUE(pos_cd.ok());
  EXPECT_TRUE(pos_cd->pattern.SetDest().IsHardReg()) << pos.FormatSummary();
  EXPECT_EQ(pos_cd->pattern.SetDest().RegNo(), 32) << pos.FormatSummary();

  // Negative: with `(REG_EQUIV (const_double ...))` and `(REG_DEAD $f0)`, `$f0`
  // is a real allocated pseudo (`reg_renumber[p] == 32`), NOT demoted.
  const RtlControlFlowGraph neg =
      InvertAlterReg(build_cfg(/*has_equiv_or_dead=*/true), o2_mips1, 72);
  ASSERT_EQ(neg.rpo_blocks.size(), 2u);
  auto neg_cd = ParsePatternAndNotes(neg.rpo_blocks[1].instructions[0]);
  ASSERT_TRUE(neg_cd.ok());
  ASSERT_TRUE(neg_cd->pattern.SetDest().IsPseudoReg()) << neg.FormatSummary();
  const int neg_p = neg_cd->pattern.SetDest().RegNo();
  ASSERT_TRUE(neg.sideband.reg_renumber.contains(neg_p)) << neg.FormatSummary();
  EXPECT_EQ(neg.sideband.reg_renumber.at(neg_p), 32) << neg.FormatSummary();
}

TEST_F(InvertAlterRegTest, FoldReloadScratchesPinnedCrossBankMtc1SubregPositiveAndNegative) {
  const CompilationProfile o2_mips1{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips1", "-funsigned-char"}};
  // Helper building a single-block CFG where `$f8` (`40`) is already pinned as
  // a raw hard register during web construction (mixed `DF`/`SF` without a
  // `REG_DEAD` boundary on the `DF` store, so `DemoteCrossBankFprReloadScratches`
  // never lifts or demotes `$f8` and `demoted_reload_scratch_masks` is zero).
  // After the call, an `mtc1` cross-bank input reload into `$f8` feeds
  // `(set (reg:SF 32 $f0) (plus:SF (reg:SF 52 $f20) (reg:SF 40 $f8)))`.
  auto build_cfg = [](bool use_frame_pointer_src) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = use_frame_pointer_src;
    cfg.sideband.frame_size_bytes = 96;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 29, 30, 31, 44, 46};
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 16 s0) (xor:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
                "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
                "(set (reg:SI 17 s1) (reg:SI 6 a2)) (expr_list:REG_DEAD (reg:SI 6 a2) (nil))",
                "(set (reg:SF 52 $f20) (plus:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))",
                "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee_fn\"))) (const_int 16)) "
                "(clobber (reg:SI 31 ra)) ] )",
                "(set (reg:DF 40 $f8) (plus:DF (reg:DF 44 $f12) (reg:DF 46 $f14))) "
                "(expr_list:REG_DEAD (reg:DF 44 $f12) (expr_list:REG_DEAD (reg:DF 46 $f14) (nil)))",
                "(set (mem:DF (reg:SI 17 s1)) (reg:DF 40 $f8))",
                use_frame_pointer_src ? "(set (reg:SF 40 $f8) (subreg:SF (reg:SI 30 $fp) 0))"
                                      : "(set (reg:SF 40 $f8) (reg:SF 16 s0))",
                use_frame_pointer_src
                    ? "(set (reg:SF 32 $f0) (plus:SF (reg:SF 52 $f20) (reg:SF 40 $f8)))"
                    : "(set (reg:SF 32 $f0) (plus:SF (reg:SF 52 $f20) (reg:SF 40 $f8))) "
                      "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))",
                "(set (mem:SF (plus:SI (reg:SI 17 s1) (const_int 8))) (reg:SF 32 $f0)) "
                "(expr_list:REG_DEAD (reg:SF 32 $f0) (nil))",
                "(set (mem:SF (plus:SI (reg:SI 17 s1) (const_int 12))) (reg:SF 52 $f20)) "
                "(expr_list:REG_DEAD (reg:SF 52 $f20) (expr_list:REG_DEAD (reg:SI 17 s1) (nil)))",
            },
    });
    SyncAllBlocks(&cfg);
    cfg.rpo_blocks[0].rtl_insns[3].has_explicit_call_fusage = true;
    return cfg;
  };

  // Positive: `mtc1` stays bare `(set (reg:SF 40 $f8) (reg:SF 16 s0))` in
  // Stage 6 `pre_alter` while Step 3b reconstructs `(subreg:SF (reg:SI p) 0)`
  // in `sim_view` and folds it into `plus:SF`, eliminating the phantom
  // `qty_phys_sugg = $f8` on `$f0` so `local-alloc` lifts `$f0` cleanly to a
  // pseudo (`reg_renumber == 32`).
  {
    const RtlControlFlowGraph out = InvertAlterReg(build_cfg(false), o2_mips1, 72);
    ASSERT_EQ(out.rpo_blocks.size(), 1u);
    auto def_pn = ParsePatternAndNotes(out.rpo_blocks[0].instructions[0]);
    auto mtc_pn = ParsePatternAndNotes(out.rpo_blocks[0].instructions[6]);
    auto add_pn = ParsePatternAndNotes(out.rpo_blocks[0].instructions[7]);
    ASSERT_TRUE(def_pn.ok() && mtc_pn.ok() && add_pn.ok());
    ASSERT_TRUE(def_pn->pattern.SetDest().IsPseudoReg()) << out.FormatSummary();
    EXPECT_EQ(out.sideband.reg_renumber.at(def_pn->pattern.SetDest().RegNo()), 16)
        << out.FormatSummary();
    EXPECT_TRUE(mtc_pn->pattern.SetDest().IsHardReg()) << out.FormatSummary();
    EXPECT_EQ(mtc_pn->pattern.SetDest().RegNo(), 40) << out.FormatSummary();
    EXPECT_TRUE(mtc_pn->pattern.SetSrc().IsHardReg()) << out.FormatSummary();
    EXPECT_EQ(mtc_pn->pattern.SetSrc().RegNo(), 16) << out.FormatSummary();
    ASSERT_TRUE(add_pn->pattern.SetDest().IsPseudoReg()) << out.FormatSummary();
    EXPECT_EQ(out.sideband.reg_renumber.at(add_pn->pattern.SetDest().RegNo()), 32)
        << out.FormatSummary();
  }

  // Negative 1: when the `mtc1` source is `$30 ($fp)` with
  // `frame_pointer_needed = true`, Step 3b's `!frame_pointer_needed` gate
  // refuses to fold `$f8`, leaving raw `$f8` exposed in `sim_view` so
  // `local-alloc` predicts `$f8` (`qty_phys_sugg`) instead of `$f0` and
  // `ResolveLocalFalseCombineAndSuggPseudos` demotes `$f0` back to hard reg `32`.
  {
    const RtlControlFlowGraph out = InvertAlterReg(build_cfg(true), o2_mips1, 72);
    ASSERT_EQ(out.rpo_blocks.size(), 1u);
    auto mtc_pn = ParsePatternAndNotes(out.rpo_blocks[0].instructions[6]);
    auto add_pn = ParsePatternAndNotes(out.rpo_blocks[0].instructions[7]);
    ASSERT_TRUE(mtc_pn.ok() && add_pn.ok());
    EXPECT_TRUE(mtc_pn->pattern.SetDest().IsHardReg()) << out.FormatSummary();
    EXPECT_EQ(mtc_pn->pattern.SetSrc().op, RtlOp::kSubreg) << out.FormatSummary();
    EXPECT_TRUE(add_pn->pattern.SetDest().IsHardReg()) << out.FormatSummary();
    EXPECT_EQ(add_pn->pattern.SetDest().RegNo(), 32) << out.FormatSummary();
  }

  // Negative 2 (Live-out pinned FPR copy): when the pinned cross-bank `mtc1`
  // writes `$f0` (`32`) and `$f0` is live-out to Block 1 (not redefined before
  // block exit), Step 3b MUST NOT fold/delete the `mtc1` in `sim_view`; if it
  // did, `$f0`'s live-out from Block 1 would leak backwards through the earlier
  // local `$f0` pseudo (`p_early`) in Block 0 and force `p_early` to demote.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 96;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 29, 31, 44, 46};
    cfg.sideband.basic_block_live_at_start[1] = {17, 29, 31, 32};
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 16 s0) (xor:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
                "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
                "(set (reg:SI 17 s1) (reg:SI 6 a2)) (expr_list:REG_DEAD (reg:SI 6 a2) (nil))",
                "(set (reg:SF 52 $f20) (plus:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))",
                "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee_fn\"))) (const_int 16)) "
                "(clobber (reg:SI 31 ra)) ] )",
                "(set (reg:SF 32 $f0) (plus:SF (reg:SF 52 $f20) (reg:SF 52 $f20)))",
                "(set (mem:SF (reg:SI 17 s1)) (reg:SF 32 $f0)) "
                "(expr_list:REG_DEAD (reg:SF 32 $f0) (nil))",
                "(set (reg:SF 32 $f0) (reg:SF 16 s0))",
                "(set (reg:SF 34 $f2) (plus:SF (reg:SF 52 $f20) (reg:SF 32 $f0))) "
                "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))",
                "(set (mem:SF (plus:SI (reg:SI 17 s1) (const_int 4))) (reg:SF 34 $f2)) "
                "(expr_list:REG_DEAD (reg:SF 34 $f2) (nil))",
                "(set (mem:SF (plus:SI (reg:SI 17 s1) (const_int 8))) (reg:SF 52 $f20)) "
                "(expr_list:REG_DEAD (reg:SF 52 $f20) (nil))",
            },
        .successors = {1},
    });
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 1,
        .instructions =
            {
                "(set (mem:DF (plus:SI (reg:SI 17 s1) (const_int 16))) (reg:DF 32 $f0)) "
                "(expr_list:REG_DEAD (reg:DF 32 $f0) (expr_list:REG_DEAD (reg:SI 17 s1) (nil)))",
            },
        .predecessors = {0},
    });
    SyncAllBlocks(&cfg);
    cfg.rpo_blocks[0].rtl_insns[3].has_explicit_call_fusage = true;

    const RtlControlFlowGraph out = InvertAlterReg(cfg, o2_mips1, 72);
    ASSERT_EQ(out.rpo_blocks.size(), 2u);
    auto early_pn = ParsePatternAndNotes(out.rpo_blocks[0].instructions[4]);
    auto mtc_pn = ParsePatternAndNotes(out.rpo_blocks[0].instructions[6]);
    ASSERT_TRUE(early_pn.ok() && mtc_pn.ok());
    EXPECT_TRUE(mtc_pn->pattern.SetDest().IsHardReg()) << out.FormatSummary();
    EXPECT_EQ(mtc_pn->pattern.SetDest().RegNo(), 32) << out.FormatSummary();
    ASSERT_TRUE(early_pn->pattern.SetDest().IsPseudoReg()) << out.FormatSummary();
    EXPECT_EQ(out.sideband.reg_renumber.at(early_pn->pattern.SetDest().RegNo()), 32)
        << out.FormatSummary();
  }

  // Negative 3 (`call_fusage`-live `$f12` pinned FPR copy): when the pinned
  // cross-bank `mtc1` writes `$f12` (`44`) and a subsequent `CALL_INSN` reads
  // `(use (reg:SF 44 $f12))` via `call_fusage`, `HardRegUsedLaterBeforeDef`
  // MUST inspect `call_fusage` before returning `false` on `ContainsCallOp` so
  // Step 3b refuses to fold/delete the `mtc1`; otherwise `$f12`'s `call_fusage`
  // liveness leaks backwards through the earlier `$f12` local pseudo (`insn 0`)
  // and forces it to demote to raw hard reg `44`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 96;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 29, 31, 44, 46};
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SF 44 $f12) (plus:SF (reg:SF 44 $f12) (reg:SF 46 $f14))) "
                "(expr_list:REG_DEAD (reg:SF 44 $f12) (expr_list:REG_DEAD (reg:SF 46 $f14) (nil)))",
                "(set (mem:SF (reg:SI 6 a2)) (reg:SF 44 $f12)) "
                "(expr_list:REG_DEAD (reg:SF 44 $f12) (nil))",
                "(set (reg:SI 16 s0) (xor:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
                "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
                "(set (reg:SI 17 s1) (reg:SI 6 a2)) (expr_list:REG_DEAD (reg:SI 6 a2) (nil))",
                "(set (reg:SF 52 $f20) (mem:SF (reg:SI 17 s1)))",
                "(set (reg:SF 44 $f12) (reg:SF 16 s0))",
                "(set (reg:SF 32 $f0) (plus:SF (reg:SF 52 $f20) (reg:SF 44 $f12))) "
                "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))",
                "(set (mem:SF (plus:SI (reg:SI 17 s1) (const_int 4))) (reg:SF 32 $f0)) "
                "(expr_list:REG_DEAD (reg:SF 32 $f0) (nil))",
                "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee_f12\"))) (const_int 16)) "
                "(clobber (reg:SI 31 ra)) ] )",
                "(set (mem:SF (plus:SI (reg:SI 17 s1) (const_int 8))) (reg:SF 52 $f20)) "
                "(expr_list:REG_DEAD (reg:SF 52 $f20) (expr_list:REG_DEAD (reg:SI 17 s1) (nil)))",
            },
    });
    SyncAllBlocks(&cfg);
    auto use_f12 = ParsePatternAndNotes("(use (reg:SF 44 $f12))");
    ASSERT_TRUE(use_f12.ok());
    cfg.rpo_blocks[0].rtl_insns[8].has_explicit_call_fusage = true;
    cfg.rpo_blocks[0].rtl_insns[8].call_fusage = {use_f12->pattern};

    const RtlControlFlowGraph out = InvertAlterReg(cfg, o2_mips1, 72);
    ASSERT_EQ(out.rpo_blocks.size(), 1u);
    auto early_f12_pn = ParsePatternAndNotes(out.rpo_blocks[0].instructions[0]);
    auto mtc_f12_pn = ParsePatternAndNotes(out.rpo_blocks[0].instructions[5]);
    ASSERT_TRUE(early_f12_pn.ok() && mtc_f12_pn.ok());
    EXPECT_TRUE(mtc_f12_pn->pattern.SetDest().IsHardReg()) << out.FormatSummary();
    EXPECT_EQ(mtc_f12_pn->pattern.SetDest().RegNo(), 44) << out.FormatSummary();
    ASSERT_TRUE(early_f12_pn->pattern.SetDest().IsPseudoReg()) << out.FormatSummary();
    EXPECT_EQ(out.sideband.reg_renumber.at(early_f12_pn->pattern.SetDest().RegNo()), 44)
        << out.FormatSummary();
  }

  // Negative 4 (Multi-word `SUBREG` source clobber): when `mtc1` reads
  // `(subreg:SF (reg:DI 16 s0) 1)` (spanning `$16..$17` under `!gp64`) and an
  // intervening instruction overwrites `$17 (s1)` before the FP consumer, Step
  // 3b MUST compute `src_nw` from `inner_src->mode` (`DImode` -> 2 words) and
  // refuse to fold `$f8`, leaving `$f0` demoted to raw hard reg `32`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 96;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 7, 29, 31, 44, 46};
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:DI 16 s0) (mem:DI (reg:SI 4 a0))) "
                "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                "(set (reg:SI 18 s2) (reg:SI 6 a2)) (expr_list:REG_DEAD (reg:SI 6 a2) (nil))",
                "(set (reg:SF 52 $f20) (plus:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))",
                "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee_fn\"))) (const_int 16)) "
                "(clobber (reg:SI 31 ra)) ] )",
                "(set (reg:DF 40 $f8) (plus:DF (reg:DF 44 $f12) (reg:DF 46 $f14))) "
                "(expr_list:REG_DEAD (reg:DF 44 $f12) (expr_list:REG_DEAD (reg:DF 46 $f14) (nil)))",
                "(set (mem:DF (reg:SI 18 s2)) (reg:DF 40 $f8))",
                "(set (reg:SF 40 $f8) (subreg:SF (reg:DI 16 s0) 1))",
                "(set (reg:SI 17 s1) (const_int 0))",
                "(set (mem:SI (plus:SI (reg:SI 18 s2) (const_int 16))) (reg:SI 17 s1)) "
                "(expr_list:REG_DEAD (reg:SI 17 s1) (nil))",
                "(set (reg:SF 32 $f0) (plus:SF (reg:SF 52 $f20) (reg:SF 40 $f8)))",
                "(set (mem:SF (plus:SI (reg:SI 18 s2) (const_int 8))) (reg:SF 32 $f0)) "
                "(expr_list:REG_DEAD (reg:SF 32 $f0) (nil))",
                "(set (mem:SF (plus:SI (reg:SI 18 s2) (const_int 12))) (reg:SF 52 $f20)) "
                "(expr_list:REG_DEAD (reg:SF 52 $f20) (expr_list:REG_DEAD (reg:SI 18 s2) (nil)))",
            },
    });
    SyncAllBlocks(&cfg);
    cfg.rpo_blocks[0].rtl_insns[3].has_explicit_call_fusage = true;

    const RtlControlFlowGraph out = InvertAlterReg(cfg, o2_mips1, 72);
    ASSERT_EQ(out.rpo_blocks.size(), 1u);
    auto add_pn = ParsePatternAndNotes(out.rpo_blocks[0].instructions[9]);
    ASSERT_TRUE(add_pn.ok());
    EXPECT_TRUE(add_pn->pattern.SetDest().IsHardReg()) << out.FormatSummary();
    EXPECT_EQ(add_pn->pattern.SetDest().RegNo(), 32) << out.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest,
       FoldReloadScratchesMultiWordLiveOutAndCallFusageClobberPositiveAndNegative) {
  const CompilationProfile o2_mips1{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips1", "-funsigned-char"}};

  // 1. Multi-word `!fp64` `DFmode` pseudo live-out: Block 1's
  //    `basic_block_live_at_start[1]` holds the lifted `DFmode` pseudo mapped
  //    to `$f20/$f21` (`52/53`) when `df_live_out=true` (vs an `SFmode` pseudo
  //    mapped to `$f20` (`52`) only when `df_live_out=false`), with NO raw `52`
  //    or `53` in `basic_block_live_at_start[1]`. In Block 0, `p_early` is a
  //    call-crossing `DFmode` local pseudo on `$f20/$f21` (`52/53`), followed
  //    by a pinned cross-bank `mtc1` writing upper word `$f21` (`53`) and a
  //    Block 1 raw read of `$f21` (`53`).
  //    - `df_live_out=true`: `ProjectPostReloadArtifactsOntoSimBlocks` expands
  //      the live-in `DFmode` pseudo via `HardRegSpanMask64(52, DF, false,
  //      false)` to bits `{52, 53}`, so Step 3b refuses to fold/delete the
  //      `$f21` `mtc1` in `sim_view`; `$f21` stays blocked at the `mtc1` and
  //      `p_early` stays a pseudo (`reg_renumber == 52`).
  //    - `df_live_out=false`: the live-in `SFmode` pseudo covers only bit `52`,
  //      so Step 3b deletes the `$f21` `mtc1` in `sim_view`, allowing Block 1's
  //      raw `$f21` liveness to leak backwards across `p_early` (`52/53`) and
  //      demote `p_early` to raw hard reg `52`.
  auto build_multiword_liveout_cfg = [](bool df_live_out) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 96;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 29, 31, 44, 46};
    // Pseudo `77` is the lifted `$f20` (`52`) pseudo in Block 1 (`DFmode` when
    // `df_live_out=true`, `SFmode` when `df_live_out=false`). Deliberately omit
    // raw `52`/`53` so `live_out_mask` bit `53` can come ONLY from expanding
    // pseudo `77` with `HardRegSpanMask64`.
    cfg.sideband.basic_block_live_at_start[1] = {17, 29, 31, 77};
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 16 s0) (xor:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
                "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
                "(set (reg:SI 17 s1) (reg:SI 6 a2)) (expr_list:REG_DEAD (reg:SI 6 a2) (nil))",
                "(set (reg:SF 54 $f22) (plus:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))",
                "(set (reg:DF 52 $f20) (plus:DF (reg:DF 44 $f12) (reg:DF 46 $f14))) "
                "(expr_list:REG_DEAD (reg:DF 44 $f12) (expr_list:REG_DEAD (reg:DF 46 $f14) (nil)))",
                "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee_0\"))) (const_int 16)) "
                "(clobber (reg:SI 31 ra)) ] )",
                "(set (mem:DF (reg:SI 17 s1)) (reg:DF 52 $f20)) "
                "(expr_list:REG_DEAD (reg:DF 52 $f20) (nil))",
                "(set (reg:SF 53 $f21) (reg:SF 16 s0))",
                "(set (reg:SF 32 $f0) (plus:SF (reg:SF 54 $f22) (reg:SF 53 $f21))) "
                "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))",
                "(set (mem:SF (plus:SI (reg:SI 17 s1) (const_int 8))) (reg:SF 32 $f0)) "
                "(expr_list:REG_DEAD (reg:SF 32 $f0) (nil))",
                "(set (mem:SF (plus:SI (reg:SI 17 s1) (const_int 12))) (reg:SF 54 $f22)) "
                "(expr_list:REG_DEAD (reg:SF 54 $f22) (nil))",
            },
        .successors = {1},
    });
    const std::string b1_load_f20 =
        df_live_out ? "(set (reg:DF 52 $f20) (mem:DF (plus:SI (reg:SI 17 s1) (const_int 24))))"
                    : "(set (reg:SF 52 $f20) (mem:SF (plus:SI (reg:SI 17 s1) (const_int 24))))";
    const std::string b1_store_f20 =
        df_live_out
            ? "(set (mem:DF (plus:SI (reg:SI 17 s1) (const_int 32))) (reg:DF 52 $f20)) "
              "(expr_list:REG_DEAD (reg:DF 52 $f20) (expr_list:REG_DEAD (reg:SI 17 s1) (nil)))"
            : "(set (mem:SF (plus:SI (reg:SI 17 s1) (const_int 32))) (reg:SF 52 $f20)) "
              "(expr_list:REG_DEAD (reg:SF 52 $f20) (expr_list:REG_DEAD (reg:SI 17 s1) (nil)))";
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 1,
        .instructions =
            {
                "(set (mem:SI (plus:SI (reg:SI 17 s1) (const_int 16))) (reg:SI 53 $f21)) "
                "(expr_list:REG_DEAD (reg:SI 53 $f21) (nil))",
                b1_load_f20,
                "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee_1\"))) (const_int 16)) "
                "(clobber (reg:SI 31 ra)) ] )",
                b1_store_f20,
            },
        .predecessors = {0},
    });
    SyncAllBlocks(&cfg);
    cfg.rpo_blocks[0].rtl_insns[4].has_explicit_call_fusage = true;
    cfg.rpo_blocks[1].rtl_insns[2].has_explicit_call_fusage = true;
    return cfg;
  };

  {
    const RtlControlFlowGraph out =
        InvertAlterReg(build_multiword_liveout_cfg(/*df_live_out=*/true), o2_mips1, 72);
    ASSERT_EQ(out.rpo_blocks.size(), 2u);
    auto b1_f20_pn = ParsePatternAndNotes(out.rpo_blocks[1].instructions[1]);
    ASSERT_TRUE(b1_f20_pn.ok());
    ASSERT_TRUE(b1_f20_pn->pattern.SetDest().IsPseudoReg()) << out.FormatSummary();
    const int p_df = b1_f20_pn->pattern.SetDest().RegNo();
    EXPECT_EQ(p_df, 77) << out.FormatSummary();
    EXPECT_EQ(out.sideband.reg_renumber.at(p_df), 52) << out.FormatSummary();
    EXPECT_TRUE(out.sideband.basic_block_live_at_start.at(1).contains(p_df)) << out.FormatSummary();
    auto early_pn = ParsePatternAndNotes(out.rpo_blocks[0].instructions[3]);
    ASSERT_TRUE(early_pn.ok());
    ASSERT_TRUE(early_pn->pattern.SetDest().IsPseudoReg()) << out.FormatSummary();
    EXPECT_EQ(out.sideband.reg_renumber.at(early_pn->pattern.SetDest().RegNo()), 52)
        << out.FormatSummary();
  }
  {
    const RtlControlFlowGraph out =
        InvertAlterReg(build_multiword_liveout_cfg(/*df_live_out=*/false), o2_mips1, 72);
    ASSERT_EQ(out.rpo_blocks.size(), 2u);
    auto b1_f20_pn = ParsePatternAndNotes(out.rpo_blocks[1].instructions[1]);
    ASSERT_TRUE(b1_f20_pn.ok());
    ASSERT_TRUE(b1_f20_pn->pattern.SetDest().IsPseudoReg()) << out.FormatSummary();
    EXPECT_EQ(out.sideband.reg_renumber.at(b1_f20_pn->pattern.SetDest().RegNo()), 52)
        << out.FormatSummary();
    auto early_pn = ParsePatternAndNotes(out.rpo_blocks[0].instructions[3]);
    ASSERT_TRUE(early_pn.ok());
    EXPECT_TRUE(early_pn->pattern.SetDest().IsHardReg()) << out.FormatSummary();
    EXPECT_EQ(early_pn->pattern.SetDest().RegNo(), 52) << out.FormatSummary();
  }

  // 2. `call_fusage` `(clobber (reg:SF 52 $f20))` kills callee-saved `$f20` in
  //    `HardRegUsedLaterBeforeDef` (`sched.c:2044-2051`):
  //    - With `(clobber (reg:SF 52 $f20))` on `callee_2`, Step 3b folds and
  //      deletes the pinned `$f20` `mtc1` in `sim_view`, allowing post-call raw
  //      `$f20` liveness to reach backwards across `p_early` (insn 3) and
  //      demote `p_early` to raw hard reg `52`.
  //    - Without that `call_fusage` `CLOBBER`, `HardRegUsedLaterBeforeDef` sees
  //      the post-call read of callee-saved `$f20`, keeps the `mtc1` barrier in
  //      `sim_view`, and `p_early` stays a pseudo (`reg_renumber == 52`).
  auto build_fusage_reg_clobber_cfg = [](bool has_f20_clobber) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 96;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 29, 31, 44, 46};
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 16 s0) (xor:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
                "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
                "(set (reg:SI 17 s1) (reg:SI 6 a2)) (expr_list:REG_DEAD (reg:SI 6 a2) (nil))",
                "(set (reg:SF 54 $f22) (plus:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))",
                "(set (reg:SF 52 $f20) (mult:SF (reg:SF 44 $f12) (reg:SF 46 $f14))) "
                "(expr_list:REG_DEAD (reg:SF 44 $f12) (expr_list:REG_DEAD (reg:SF 46 $f14) (nil)))",
                "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee_1\"))) (const_int 16)) "
                "(clobber (reg:SI 31 ra)) ] )",
                "(set (mem:SF (reg:SI 17 s1)) (reg:SF 52 $f20)) "
                "(expr_list:REG_DEAD (reg:SF 52 $f20) (nil))",
                "(set (reg:SF 52 $f20) (reg:SF 16 s0))",
                "(set (reg:SF 32 $f0) (plus:SF (reg:SF 54 $f22) (reg:SF 52 $f20))) "
                "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))",
                "(set (mem:SF (plus:SI (reg:SI 17 s1) (const_int 4))) (reg:SF 32 $f0)) "
                "(expr_list:REG_DEAD (reg:SF 32 $f0) (nil))",
                "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee_2\"))) (const_int 16)) "
                "(clobber (reg:SI 31 ra)) ] )",
                "(set (mem:DF (plus:SI (reg:SI 17 s1) (const_int 8))) (reg:DF 52 $f20)) "
                "(expr_list:REG_DEAD (reg:DF 52 $f20) (nil))",
                "(set (mem:SF (plus:SI (reg:SI 17 s1) (const_int 16))) (reg:SF 54 $f22)) "
                "(expr_list:REG_DEAD (reg:SF 54 $f22) (expr_list:REG_DEAD (reg:SI 17 s1) (nil)))",
            },
    });
    SyncAllBlocks(&cfg);
    cfg.rpo_blocks[0].rtl_insns[4].has_explicit_call_fusage = true;
    cfg.rpo_blocks[0].rtl_insns[9].has_explicit_call_fusage = true;
    if (has_f20_clobber) {
      auto clobber_f20 = ParsePatternAndNotes("(clobber (reg:SF 52 $f20))");
      EXPECT_TRUE(clobber_f20.ok());
      cfg.rpo_blocks[0].rtl_insns[9].call_fusage = {clobber_f20->pattern};
    }
    return cfg;
  };

  {
    const RtlControlFlowGraph out =
        InvertAlterReg(build_fusage_reg_clobber_cfg(/*has_f20_clobber=*/true), o2_mips1, 72);
    ASSERT_EQ(out.rpo_blocks.size(), 1u);
    auto early_pn = ParsePatternAndNotes(out.rpo_blocks[0].instructions[3]);
    ASSERT_TRUE(early_pn.ok());
    EXPECT_TRUE(early_pn->pattern.SetDest().IsHardReg()) << out.FormatSummary();
    EXPECT_EQ(early_pn->pattern.SetDest().RegNo(), 52) << out.FormatSummary();
  }
  {
    const RtlControlFlowGraph out =
        InvertAlterReg(build_fusage_reg_clobber_cfg(/*has_f20_clobber=*/false), o2_mips1, 72);
    ASSERT_EQ(out.rpo_blocks.size(), 1u);
    auto early_pn = ParsePatternAndNotes(out.rpo_blocks[0].instructions[3]);
    ASSERT_TRUE(early_pn.ok());
    ASSERT_TRUE(early_pn->pattern.SetDest().IsPseudoReg()) << out.FormatSummary();
    EXPECT_EQ(out.sideband.reg_renumber.at(early_pn->pattern.SetDest().RegNo()), 52)
        << out.FormatSummary();
  }

  // 3. `call_fusage` `(clobber (mem:SI (reg:SI 16 s0)))` reads `$16` in
  //    `HardRegUsedLaterBeforeDef` (`flow.c:2369-2374`, `sched.c:1736-1786,
  //    2044-2051`):
  //    - With `(clobber (mem:SI (reg:SI 16 s0)))`, `HardRegUsedLaterBeforeDef`
  //      reports `$16` read at the call, preventing Step 4a of
  //      `FoldReloadScratchesInSimBlock` from folding the `!gp64` `DImode`
  //      earlyclobber output reload `(reg:DI 16 s0)` into `(reg:DI 20 s4)`;
  //      raw `$16/$17` stays live across `p_s2` (insn 0, target `18`), so
  //      `p_s2` stays a pseudo (`reg_renumber == 18`).
  //    - Without that `call_fusage` `MEM` clobber, Step 4a folds `$16/$17` out
  //      of `sim_view`, freeing `$16` across `p_s2` so `local_alloc` predicts
  //      `16` instead of `18` and `p_s2` demotes to raw hard reg `18`.
  auto build_fusage_mem_clobber_cfg = [](bool has_mem_clobber_s0) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 7, 29, 31};
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 18 s2) (xor:SI (reg:SI 4 a0) (reg:SI 5 a1)))",
                "(parallel[ (set (reg:DI 16 s0) (plus:DI (reg:DI 4 a0) (reg:DI 6 a2))) "
                "(clobber (reg:SI 2 v0)) ] ) "
                "(expr_list:REG_DEAD (reg:DI 4 a0) "
                "(expr_list:REG_DEAD (reg:DI 6 a2) "
                "(expr_list:REG_UNUSED (reg:SI 2 v0) (nil))))",
                "(set (reg:DI 20 s4) (reg:DI 16 s0))",
                "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee_mem_clobber\"))) (const_int "
                "16)) "
                "(clobber (reg:SI 31 ra)) ] )",
                "(set (mem:SI (symbol_ref:SI (\"sink_si\"))) (reg:SI 18 s2)) "
                "(expr_list:REG_DEAD (reg:SI 18 s2) (nil))",
                "(set (mem:DI (symbol_ref:SI (\"sink_di\"))) (reg:DI 20 s4)) "
                "(expr_list:REG_DEAD (reg:DI 20 s4) (nil))",
            },
    });
    SyncAllBlocks(&cfg);
    cfg.rpo_blocks[0].rtl_insns[3].has_explicit_call_fusage = true;
    if (has_mem_clobber_s0) {
      auto clobber_mem_s0 = ParsePatternAndNotes("(clobber (mem:SI (reg:SI 16 s0)))");
      EXPECT_TRUE(clobber_mem_s0.ok());
      cfg.rpo_blocks[0].rtl_insns[3].call_fusage = {clobber_mem_s0->pattern};
    }
    return cfg;
  };

  {
    const RtlControlFlowGraph out =
        InvertAlterReg(build_fusage_mem_clobber_cfg(/*has_mem_clobber_s0=*/true), o2_mips1, 72);
    ASSERT_EQ(out.rpo_blocks.size(), 1u);
    auto s2_pn = ParsePatternAndNotes(out.rpo_blocks[0].instructions[0]);
    ASSERT_TRUE(s2_pn.ok());
    ASSERT_TRUE(s2_pn->pattern.SetDest().IsPseudoReg()) << out.FormatSummary();
    EXPECT_EQ(out.sideband.reg_renumber.at(s2_pn->pattern.SetDest().RegNo()), 18)
        << out.FormatSummary();
  }
  {
    const RtlControlFlowGraph out =
        InvertAlterReg(build_fusage_mem_clobber_cfg(/*has_mem_clobber_s0=*/false), o2_mips1, 72);
    ASSERT_EQ(out.rpo_blocks.size(), 1u);
    auto s2_pn = ParsePatternAndNotes(out.rpo_blocks[0].instructions[0]);
    ASSERT_TRUE(s2_pn.ok());
    EXPECT_TRUE(s2_pn->pattern.SetDest().IsHardReg()) << out.FormatSummary();
    EXPECT_EQ(s2_pn->pattern.SetDest().RegNo(), 18) << out.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest, ProjectReloadSpillSlotsCallReturnSpillBarrierPositiveAndNegative) {
  const CompilationProfile o2_mips1{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips1", "-funsigned-char"}};
  // Helper building a 2-block CFG with a proven `DFmode` reload spill slot at
  // `[sp+24]`. Block 0 defines `(reg:DF 32 $f0)` via either a `CALL_INSN`
  // (`call_producer=true`) or a non-call FP ALU op (`call_producer=false`),
  // computes an intervening `$f2` (`34`) FP op, and then spills `$f0` to
  // `[sp+24]` (loaded back in Block 1).
  // - When `call_producer=true`, GCC's `calls.c:397-398, 2039, 2114` keeps
  //   `valreg` (`$f0`) live in `regs_live_at` (`local-alloc.c:2108-2109`) across
  //   the intervening pseudo def, so `ProjectReloadSpillSlotsInSimBlock` must
  //   NOT fold the spill store into `CALL_INSN` and `$f2` stays a pseudo.
  // - When `call_producer=false`, the spill store is a `reload1.c` output
  //   reload of `p_spill`, so `ProjectReloadSpillSlotsInSimBlock` folds it into
  //   the ALU producer, `$f0` is free at `mult:DF`, and `$f2` demotes to hard
  //   reg `34`.
  auto build_cfg = [](bool call_producer, bool store_before_intervening_def) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.basic_block_live_at_start[0] = {29, 31, 44, 46};
    cfg.sideband.basic_block_live_at_start[1] = {29, 31, 54};
    std::vector<std::string> b0_insns;
    b0_insns.push_back(
        "(set (reg:DF 52 $f20) (plus:DF (reg:DF 44 $f12) (reg:DF 46 $f14))) "
        "(expr_list:REG_DEAD (reg:DF 44 $f12) (expr_list:REG_DEAD (reg:DF 46 $f14) (nil)))");
    if (call_producer) {
      b0_insns.push_back(
          "(parallel[ (set (reg:DF 32 $f0) (call (mem:SI (symbol_ref:SI (\"helper_df\"))) "
          "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    } else {
      b0_insns.push_back("(set (reg:DF 32 $f0) (plus:DF (reg:DF 52 $f20) (reg:DF 52 $f20)))");
    }
    const std::string spill_store =
        "(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:DF 32 $f0)) "
        "(expr_list:REG_DEAD (reg:DF 32 $f0) (nil))";
    const std::string intervening_mul =
        "(set (reg:DF 34 $f2) (mult:DF (reg:DF 52 $f20) (reg:DF 52 $f20)))";
    if (store_before_intervening_def) {
      b0_insns.push_back(spill_store);
      b0_insns.push_back(intervening_mul);
    } else {
      b0_insns.push_back(intervening_mul);
      b0_insns.push_back(spill_store);
    }
    b0_insns.push_back(
        "(set (reg:DF 54 $f22) (plus:DF (reg:DF 52 $f20) (reg:DF 34 $f2))) "
        "(expr_list:REG_DEAD (reg:DF 52 $f20) (expr_list:REG_DEAD (reg:DF 34 $f2) (nil)))");
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions = std::move(b0_insns),
        .successors = {1},
    });
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 1,
        .instructions =
            {
                "(set (reg:DF 32 $f0) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24))))",
                "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 32 $f0) (reg:DF 54 $f22))) "
                "(expr_list:REG_DEAD (reg:DF 54 $f22) (nil))",
                "(use (reg/i:DF 32 $f0))",
            },
        .predecessors = {0},
    });
    SyncAllBlocks(&cfg);
    if (call_producer) {
      cfg.rpo_blocks[0].rtl_insns[1].has_explicit_call_fusage = true;
    }
    return cfg;
  };

  // Positive: `CALL_INSN` + intervening `$f2` pseudo def + post-call spill
  // store keeps `$f0` live in `sim_view`, so `$f2` remains a pseudo (`34`).
  {
    const RtlControlFlowGraph out = InvertAlterReg(
        build_cfg(/*call_producer=*/true, /*store_before_intervening_def=*/false), o2_mips1, 72);
    auto mul_pn = ParsePatternAndNotes(out.rpo_blocks[0].instructions[2]);
    ASSERT_TRUE(mul_pn.ok());
    ASSERT_TRUE(mul_pn->pattern.SetDest().IsPseudoReg()) << out.FormatSummary();
    EXPECT_EQ(out.sideband.reg_renumber.at(mul_pn->pattern.SetDest().RegNo()), 34)
        << out.FormatSummary();
  }

  // Negative 1: when the post-call spill store happens BEFORE `mult:DF` (no
  // intervening pseudo def in `(d, k)`), `$f0` is genuinely free at `mult:DF`
  // and `$f2` is demoted to raw hard reg `34`.
  {
    const RtlControlFlowGraph out = InvertAlterReg(
        build_cfg(/*call_producer=*/true, /*store_before_intervening_def=*/true), o2_mips1, 72);
    auto mul_pn = ParsePatternAndNotes(out.rpo_blocks[0].instructions[3]);
    ASSERT_TRUE(mul_pn.ok());
    EXPECT_TRUE(mul_pn->pattern.SetDest().IsHardReg()) << out.FormatSummary();
    EXPECT_EQ(mul_pn->pattern.SetDest().RegNo(), 34) << out.FormatSummary();
  }

  // Negative 2: when the spilled producer is a non-call ALU op (not a
  // `CALL_INSN`), `ProjectReloadSpillSlotsInSimBlock` folds the output reload
  // into `p_spill`, leaving `$f0` free at `mult:DF` so `$f2` demotes to `34`.
  {
    const RtlControlFlowGraph out = InvertAlterReg(
        build_cfg(/*call_producer=*/false, /*store_before_intervening_def=*/false), o2_mips1, 72);
    auto mul_pn = ParsePatternAndNotes(out.rpo_blocks[0].instructions[2]);
    ASSERT_TRUE(mul_pn.ok());
    EXPECT_TRUE(mul_pn->pattern.SetDest().IsHardReg()) << out.FormatSummary();
    EXPECT_EQ(mul_pn->pattern.SetDest().RegNo(), 34) << out.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest, CheckInsnHardRegReadWriteAsmOperandsParallelClobberPositiveAndNegative) {
  const CompilationProfile o2_mips1{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips1", "-funsigned-char"}};
  // Mirrors `stmt.c:1638-1672`, `flow.c:1916-1927, 2369-2675`, and
  // `sched.c:2026-2041`: a `PARALLEL` containing a bare `(asm_operands ...)`
  // alongside `(clobber (reg:SF 52 $f20))` must dispatch `CLOBBER` as a write
  // and `asm_operands` as reads (no narrow `PARALLEL` allowlist).
  // - Positive (`asm_reads_f20=false`): `(clobber (reg:SF 52 $f20))` kills
  //   `$f20` without reading it (stopping `HardRegUsedLaterBeforeDef` before
  //   the trailing raw `$f20` read), so Step 3b folds the pinned cross-bank
  //   `$f20` `mtc1` scratch; `$f20` is free across call-crossing `p_f22` (`54`),
  //   so `p_f22` demotes to raw hard reg `54`.
  // - Negative (`asm_reads_f20=true`): `(asm_operands ... (reg:SF 52 $f20) ...)`
  //   reads `$f20` before the clobber, so Step 3b refuses to fold; raw `$f20`
  //   stays live across `p_f22` and `p_f22` remains a pseudo (`reg_renumber 54`).
  auto build_cfg = [](bool asm_reads_f20) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 96;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 29, 31, 44, 46};
    const std::string asm_parallel =
        asm_reads_f20 ? "(parallel[ (asm_operands (\"nop\") (\"\") 0[ (reg:SF 52 $f20) ] "
                        "[ (asm_input:SF (\"f\")) ] (\"t.c\") 1) (clobber (reg:SF 52 $f20)) ] )"
                      : "(parallel[ (asm_operands (\"nop\") (\"\") 0[ ] [ ] (\"t.c\") 1) "
                        "(clobber (reg:SF 52 $f20)) ] )";
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 16 s0) (xor:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
                "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
                "(set (reg:SI 17 s1) (reg:SI 6 a2)) (expr_list:REG_DEAD (reg:SI 6 a2) (nil))",
                "(set (reg:SF 54 $f22) (plus:SF (reg:SF 44 $f12) (reg:SF 46 $f14))) "
                "(expr_list:REG_DEAD (reg:SF 44 $f12) (expr_list:REG_DEAD (reg:SF 46 $f14) (nil)))",
                "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee_0\"))) (const_int 16)) "
                "(clobber (reg:SI 31 ra)) ] )",
                "(set (reg:SF 52 $f20) (reg:SF 16 s0))",
                "(set (reg:SF 32 $f0) (plus:SF (reg:SF 54 $f22) (reg:SF 52 $f20))) "
                "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))",
                "(set (mem:SF (plus:SI (reg:SI 17 s1) (const_int 4))) (reg:SF 32 $f0)) "
                "(expr_list:REG_DEAD (reg:SF 32 $f0) (nil))",
                "(set (mem:SF (plus:SI (reg:SI 17 s1) (const_int 8))) (reg:SF 54 $f22)) "
                "(expr_list:REG_DEAD (reg:SF 54 $f22) (nil))",
                asm_parallel,
                "(set (mem:DF (plus:SI (reg:SI 17 s1) (const_int 16))) (reg:DF 52 $f20)) "
                "(expr_list:REG_DEAD (reg:DF 52 $f20) (expr_list:REG_DEAD (reg:SI 17 s1) (nil)))",
            },
    });
    SyncAllBlocks(&cfg);
    cfg.rpo_blocks[0].rtl_insns[3].has_explicit_call_fusage = true;
    return cfg;
  };

  {
    const RtlControlFlowGraph out =
        InvertAlterReg(build_cfg(/*asm_reads_f20=*/false), o2_mips1, 72);
    ASSERT_EQ(out.rpo_blocks.size(), 1u);
    auto mtc_pn = ParsePatternAndNotes(out.rpo_blocks[0].instructions[4]);
    auto f22_pn = ParsePatternAndNotes(out.rpo_blocks[0].instructions[2]);
    ASSERT_TRUE(mtc_pn.ok() && f22_pn.ok());
    EXPECT_TRUE(mtc_pn->pattern.SetDest().IsHardReg()) << out.FormatSummary();
    EXPECT_EQ(mtc_pn->pattern.SetDest().RegNo(), 52) << out.FormatSummary();
    EXPECT_TRUE(f22_pn->pattern.SetDest().IsHardReg()) << out.FormatSummary();
    EXPECT_EQ(f22_pn->pattern.SetDest().RegNo(), 54) << out.FormatSummary();
  }
  {
    const RtlControlFlowGraph out = InvertAlterReg(build_cfg(/*asm_reads_f20=*/true), o2_mips1, 72);
    ASSERT_EQ(out.rpo_blocks.size(), 1u);
    auto mtc_pn = ParsePatternAndNotes(out.rpo_blocks[0].instructions[4]);
    auto f22_pn = ParsePatternAndNotes(out.rpo_blocks[0].instructions[2]);
    ASSERT_TRUE(mtc_pn.ok() && f22_pn.ok());
    EXPECT_TRUE(mtc_pn->pattern.SetDest().IsHardReg()) << out.FormatSummary();
    EXPECT_EQ(mtc_pn->pattern.SetDest().RegNo(), 52) << out.FormatSummary();
    ASSERT_TRUE(f22_pn->pattern.SetDest().IsPseudoReg()) << out.FormatSummary();
    EXPECT_EQ(out.sideband.reg_renumber.at(f22_pn->pattern.SetDest().RegNo()), 54)
        << out.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest, BlockLiveOutMasksStep4bExcludesOnlyDestPseudoPositiveAndNegative) {
  const CompilationProfile o2_mips1{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips1", "-funsigned-char"}};

  // 1. 2-block CFG exercising `BlockLiveOutMasks::MaskExcludingPseudo(dst_r)`
  //    in Step 4b (`FoldReloadScratchesInSimBlock`):
  //    - Block 0 has call-crossing local `p_probe` on `$f22` (`54`), spanning a
  //      Step 4b FPR output reload pair `(set (reg:SF 52 $f20) (plus:SF ...))`
  //      (pinned raw `$f20` via `/v` mismatch with insn 4's source) followed by
  //      `(set (reg:SF dst_r) (reg/v:SF 52 $f20))` where global pseudo `dst_r`
  //      is mapped to `$f20` (`52`) and live into Block 1.
  //    - Block 1 also defines a call-crossing sibling pseudo `q != dst_r`
  //      mapped to `$f20` (`52`).
  //    - Positive (only `dst_r` live-out): `MaskExcludingPseudo(dst_r)` clears
  //      bit `52`, so Step 4b folds cleanly -> `$f20` is free across `p_probe`
  //      -> `p_probe` demotes to raw hard reg `54`.
  //    - Negative A (`dst_r` AND raw `52` live-out): `raw_and_exit_mask` keeps
  //      bit `52` -> Step 4b refuses to fold -> `p_probe` stays a pseudo (`54`).
  //    - Negative B (`dst_r` AND sibling pseudo `q` live-out): `pseudo_masks[q]`
  //      keeps bit `52` -> Step 4b refuses to fold -> `p_probe` stays a pseudo.
  auto build_step4b_cfg = [](bool include_raw_f20, int extra_live_pseudo) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 96;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.basic_block_live_at_start[0] = {6, 29, 31, 44, 46};
    cfg.sideband.basic_block_live_at_start[1] = {17, 29, 31};
    if (include_raw_f20) {
      cfg.sideband.basic_block_live_at_start[1].insert(52);
    }
    if (extra_live_pseudo >= 0) {
      cfg.sideband.basic_block_live_at_start[1].insert(extra_live_pseudo);
    }
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 17 s1) (reg:SI 6 a2)) (expr_list:REG_DEAD (reg:SI 6 a2) (nil))",
                "(set (reg:SF 54 $f22) (plus:SF (reg:SF 44 $f12) (reg:SF 46 $f14))) "
                "(expr_list:REG_DEAD (reg:SF 44 $f12) (expr_list:REG_DEAD (reg:SF 46 $f14) (nil)))",
                "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee_0\"))) (const_int 16)) "
                "(clobber (reg:SI 31 ra)) ] )",
                "(set (reg:SF 52 $f20) (plus:SF (reg:SF 54 $f22) (reg:SF 54 $f22)))",
                "(set (reg:SF 52 $f20) (reg/v:SF 52 $f20)) "
                "(expr_list:REG_DEAD (reg/v:SF 52 $f20) (nil))",
                "(set (mem:SF (reg:SI 17 s1)) (reg:SF 54 $f22)) "
                "(expr_list:REG_DEAD (reg:SF 54 $f22) (nil))",
            },
        .successors = {1},
    });
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 1,
        .instructions =
            {
                "(set (mem:SF (plus:SI (reg:SI 17 s1) (const_int 4))) (reg:SF 52 $f20)) "
                "(expr_list:REG_DEAD (reg:SF 52 $f20) (nil))",
                "(set (reg/v:SF 52 $f20) (mem:SF (plus:SI (reg:SI 17 s1) (const_int 8))))",
                "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee_1\"))) (const_int 16)) "
                "(clobber (reg:SI 31 ra)) ] )",
                "(set (mem:SF (plus:SI (reg:SI 17 s1) (const_int 12))) (reg/v:SF 52 $f20)) "
                "(expr_list:REG_DEAD (reg/v:SF 52 $f20) (expr_list:REG_DEAD (reg:SI 17 s1) (nil)))",
            },
        .predecessors = {0},
    });
    SyncAllBlocks(&cfg);
    cfg.rpo_blocks[0].rtl_insns[2].has_explicit_call_fusage = true;
    cfg.rpo_blocks[1].rtl_insns[2].has_explicit_call_fusage = true;
    return cfg;
  };

  // Discover the pre-demotion lifted pseudo numbers `dst_r` and `sib_q` (both
  // mapped to `$f20` = `52`, distinct via `/v`) from the `include_raw_f20=true`
  // run where `p_probe` is not demoted (so final pseudo numbering matches the
  // pre-reload `sim_view` numbering).
  const RtlControlFlowGraph probe = build_step4b_cfg(/*include_raw_f20=*/true, -1);
  const RtlControlFlowGraph probe_out = InvertAlterReg(probe, o2_mips1, 72);
  auto dst_pn = ParsePatternAndNotes(probe_out.rpo_blocks[0].instructions[4]);
  auto sib_pn = ParsePatternAndNotes(probe_out.rpo_blocks[1].instructions[1]);
  auto alu_pn = ParsePatternAndNotes(probe_out.rpo_blocks[0].instructions[3]);
  ASSERT_TRUE(dst_pn.ok() && sib_pn.ok() && alu_pn.ok());
  ASSERT_TRUE(alu_pn->pattern.SetDest().IsHardReg()) << probe_out.FormatSummary();
  EXPECT_EQ(alu_pn->pattern.SetDest().RegNo(), 52);
  ASSERT_TRUE(dst_pn->pattern.SetDest().IsPseudoReg()) << probe_out.FormatSummary();
  ASSERT_TRUE(sib_pn->pattern.SetDest().IsPseudoReg()) << probe_out.FormatSummary();
  const int dst_r = dst_pn->pattern.SetDest().RegNo();
  const int sib_q = sib_pn->pattern.SetDest().RegNo();
  ASSERT_NE(dst_r, sib_q);
  ASSERT_EQ(probe_out.sideband.reg_renumber.at(dst_r), 52);
  ASSERT_EQ(probe_out.sideband.reg_renumber.at(sib_q), 52);

  // Positive: ONLY `dst_r` is in `basic_block_live_at_start[1]` -> Step 4b folds
  // -> `p_probe` (insn 1) demotes to raw hard reg `54`.
  {
    RtlControlFlowGraph cfg = build_step4b_cfg(/*include_raw_f20=*/false, dst_r);
    const RtlControlFlowGraph out = InvertAlterReg(cfg, o2_mips1, 72);
    auto p_probe_pn = ParsePatternAndNotes(out.rpo_blocks[0].instructions[1]);
    ASSERT_TRUE(p_probe_pn.ok());
    EXPECT_TRUE(p_probe_pn->pattern.SetDest().IsHardReg()) << out.FormatSummary();
    EXPECT_EQ(p_probe_pn->pattern.SetDest().RegNo(), 54) << out.FormatSummary();
  }
  // Negative A: BOTH `dst_r` AND raw `52` are live-out -> Step 4b MUST NOT fold
  // -> `p_probe` (insn 1) remains a pseudo (`reg_renumber == 54`).
  {
    RtlControlFlowGraph cfg = build_step4b_cfg(/*include_raw_f20=*/true, dst_r);
    const RtlControlFlowGraph out = InvertAlterReg(cfg, o2_mips1, 72);
    auto p_probe_pn = ParsePatternAndNotes(out.rpo_blocks[0].instructions[1]);
    ASSERT_TRUE(p_probe_pn.ok());
    ASSERT_TRUE(p_probe_pn->pattern.SetDest().IsPseudoReg()) << out.FormatSummary();
    EXPECT_EQ(out.sideband.reg_renumber.at(p_probe_pn->pattern.SetDest().RegNo()), 54)
        << out.FormatSummary();
  }
  // Negative B: BOTH `dst_r` AND sibling pseudo `sib_q != dst_r` (also mapped
  // to `52`) are live-out -> Step 4b MUST NOT fold -> `p_probe` remains pseudo.
  {
    RtlControlFlowGraph cfg = build_step4b_cfg(/*include_raw_f20=*/false, dst_r);
    cfg.sideband.basic_block_live_at_start[1].insert(sib_q);
    const RtlControlFlowGraph out = InvertAlterReg(cfg, o2_mips1, 72);
    auto p_probe_pn = ParsePatternAndNotes(out.rpo_blocks[0].instructions[1]);
    ASSERT_TRUE(p_probe_pn.ok());
    ASSERT_TRUE(p_probe_pn->pattern.SetDest().IsPseudoReg()) << out.FormatSummary();
    EXPECT_EQ(out.sideband.reg_renumber.at(p_probe_pn->pattern.SetDest().RegNo()), 54)
        << out.FormatSummary();
  }

  // 2. Exit-block `exit_live_mask` protection in Step 4b:
  //    In exit block B1 (`successors = {}`), `p_probe` (`$f2` = `34`) spans an
  //    FPR output reload `(set (reg:SF 32 $f0) (mult:SF ...)) ; (set (reg:SF 36
  //    $f4) (reg/v:SF 32 $f0))` (`dst_r` mapped to `$f4` = `36`).
  //    - Positive (`returns_f0=false`, B2 returns `reg/i:SI 2 v0`): `$f0` is NOT
  //      in `exit_live_mask`, so Step 4b folds -> `$f0` (`32`) is free across
  //      `p_probe` (`34`) -> `p_probe` demotes to raw hard reg `34`.
  //    - Negative (`returns_f0=true`, B2 returns `reg/i:SF 32 $f0`): `$f0` IS in
  //      `exit_live_mask` (`raw_and_exit_mask`), so `MaskExcludingPseudo(dst_r)`
  //      preserves bit `32` and Step 4b MUST NOT fold -> raw `$f0` stays live
  //      across `p_probe` (`34`) -> `p_probe` stays a pseudo (`34`).
  auto build_exit_mask_cfg = [](bool returns_f0) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31, 44, 46};
    cfg.sideband.basic_block_live_at_start[1] = {4, 29, 31, 44, 46};
    cfg.sideband.basic_block_live_at_start[2] = {5, 29, 31, 44};
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) "
                "(label_ref L1) (pc)))",
            },
        .successors = {1, 2},
    });
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 1,
        .instructions =
            {
                "(set (reg:SF 34 $f2) (plus:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))",
                "(set (reg:SF 32 $f0) (mult:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))",
                "(set (reg:SF 36 $f4) (reg/v:SF 32 $f0)) "
                "(expr_list:REG_DEAD (reg/v:SF 32 $f0) (nil))",
                "(set (mem:SF (reg:SI 4 a0)) (reg:SF 34 $f2)) "
                "(expr_list:REG_DEAD (reg:SF 34 $f2) (nil))",
                "(set (mem:SF (plus:SI (reg:SI 4 a0) (const_int 12))) (reg:SF 36 $f4)) "
                "(expr_list:REG_DEAD (reg:SF 36 $f4) (nil))",
                "(set (mem:SF (plus:SI (reg:SI 4 a0) (const_int 4))) (reg:SF 44 $f12)) "
                "(expr_list:REG_DEAD (reg:SF 44 $f12) (nil))",
                "(set (mem:SF (plus:SI (reg:SI 4 a0) (const_int 8))) (reg:SF 46 $f14)) "
                "(expr_list:REG_DEAD (reg:SF 46 $f14) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))",
            },
        .predecessors = {0},
    });
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 2,
        .instructions =
            returns_f0 ? std::vector<std::string>{"(set (reg/i:SF 32 $f0) (reg:SF 44 $f12)) "
                                                  "(expr_list:REG_DEAD (reg:SF 44 $f12) (nil))",
                                                  "(use (reg/i:SF 32 $f0))"}
                       : std::vector<std::string>{"(set (reg/i:SI 2 v0) (reg:SI 5 a1)) "
                                                  "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
                                                  "(use (reg/i:SI 2 v0))"},
        .predecessors = {0},
    });
    SyncAllBlocks(&cfg);
    return cfg;
  };

  {
    const RtlControlFlowGraph out =
        InvertAlterReg(build_exit_mask_cfg(/*returns_f0=*/false), o2_mips1, 72);
    auto alu_f0_pn = ParsePatternAndNotes(out.rpo_blocks[1].instructions[1]);
    auto probe_f2_pn = ParsePatternAndNotes(out.rpo_blocks[1].instructions[0]);
    ASSERT_TRUE(alu_f0_pn.ok() && probe_f2_pn.ok());
    EXPECT_TRUE(alu_f0_pn->pattern.SetDest().IsHardReg()) << out.FormatSummary();
    EXPECT_EQ(alu_f0_pn->pattern.SetDest().RegNo(), 32) << out.FormatSummary();
    EXPECT_TRUE(probe_f2_pn->pattern.SetDest().IsHardReg()) << out.FormatSummary();
    EXPECT_EQ(probe_f2_pn->pattern.SetDest().RegNo(), 34) << out.FormatSummary();
  }
  {
    const RtlControlFlowGraph out =
        InvertAlterReg(build_exit_mask_cfg(/*returns_f0=*/true), o2_mips1, 72);
    auto alu_f0_pn = ParsePatternAndNotes(out.rpo_blocks[1].instructions[1]);
    auto probe_f2_pn = ParsePatternAndNotes(out.rpo_blocks[1].instructions[0]);
    ASSERT_TRUE(alu_f0_pn.ok() && probe_f2_pn.ok());
    EXPECT_TRUE(alu_f0_pn->pattern.SetDest().IsHardReg()) << out.FormatSummary();
    EXPECT_EQ(alu_f0_pn->pattern.SetDest().RegNo(), 32) << out.FormatSummary();
    ASSERT_TRUE(probe_f2_pn->pattern.SetDest().IsPseudoReg()) << out.FormatSummary();
    EXPECT_EQ(out.sideband.reg_renumber.at(probe_f2_pn->pattern.SetDest().RegNo()), 34)
        << out.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest, BlockLiveOutMasksStep4aAndStep3AndStep1bLiveOutPositiveAndNegative) {
  const CompilationProfile o2_mips1{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips1", "-funsigned-char"}};

  // 1. Step 4a (`!gp64` `DImode` earlyclobber output reload `(reg:DI 16 s0)` ->
  //    `(reg:DI 20 s4)`):
  //    - Positive (dead at B0 exit): Step 4a folds -> `$16/$17` freed across
  //      `p_s2` (`18`) -> `p_s2` demotes to raw hard reg `18`.
  //    - Negative A (raw second word `17` = `dst_hr + 1` live-out in B1): Step
  //      4a refuses to fold -> `p_s2` stays a pseudo (`reg_renumber == 18`).
  //    - Negative B (sibling pseudo `q` mapped to `17` live-out in B1): Step 4a
  //      refuses to fold -> `p_s2` stays a pseudo (`reg_renumber == 18`).
  auto build_step4a_cfg = [](bool raw_s1_live_out, int sib_live_pseudo) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 7, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {20, 21, 29, 31};
    if (raw_s1_live_out) cfg.sideband.basic_block_live_at_start[1].insert(17);
    if (sib_live_pseudo >= 0) cfg.sideband.basic_block_live_at_start[1].insert(sib_live_pseudo);
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 18 s2) (xor:SI (reg:SI 4 a0) (reg:SI 5 a1)))",
                "(parallel[ (set (reg:DI 16 s0) (plus:DI (reg:DI 4 a0) (reg:DI 6 a2))) "
                "(clobber (reg:SI 2 v0)) ] ) "
                "(expr_list:REG_DEAD (reg:DI 4 a0) "
                "(expr_list:REG_DEAD (reg:DI 6 a2) "
                "(expr_list:REG_UNUSED (reg:SI 2 v0) (nil))))",
                "(set (reg:DI 20 s4) (reg/v:DI 16 s0)) "
                "(expr_list:REG_DEAD (reg/v:DI 16 s0) (nil))",
                "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee_0\"))) (const_int 16)) "
                "(clobber (reg:SI 31 ra)) ] )",
                "(set (mem:SI (symbol_ref:SI (\"sink_si\"))) (reg:SI 18 s2)) "
                "(expr_list:REG_DEAD (reg:SI 18 s2) (nil))",
            },
        .successors = {1},
    });
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 1,
        .instructions =
            {
                "(set (mem:DI (symbol_ref:SI (\"sink_di\"))) (reg:DI 20 s4)) "
                "(expr_list:REG_DEAD (reg:DI 20 s4) (nil))",
                "(set (reg:SI 16 s0) (mem:SI (symbol_ref:SI (\"src_s0\"))))",
                "(set (reg:SI 17 s1) (mem:SI (symbol_ref:SI (\"src_s1\"))))",
                "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee_1\"))) (const_int 16)) "
                "(clobber (reg:SI 31 ra)) ] )",
                "(set (mem:SI (symbol_ref:SI (\"out_s0\"))) (reg:SI 16 s0)) "
                "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))",
                "(set (mem:SI (symbol_ref:SI (\"out_s1\"))) (reg:SI 17 s1)) "
                "(expr_list:REG_DEAD (reg:SI 17 s1) (nil))",
            },
        .predecessors = {0},
    });
    SyncAllBlocks(&cfg);
    cfg.rpo_blocks[0].rtl_insns[3].has_explicit_call_fusage = true;
    cfg.rpo_blocks[1].rtl_insns[3].has_explicit_call_fusage = true;
    return cfg;
  };

  {
    const RtlControlFlowGraph pos = InvertAlterReg(build_step4a_cfg(false, -1), o2_mips1, 72);
    auto s2_pn = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[0]);
    ASSERT_TRUE(s2_pn.ok());
    EXPECT_TRUE(s2_pn->pattern.SetDest().IsHardReg()) << pos.FormatSummary();
    EXPECT_EQ(s2_pn->pattern.SetDest().RegNo(), 18) << pos.FormatSummary();

    const RtlControlFlowGraph neg_raw = InvertAlterReg(build_step4a_cfg(true, -1), o2_mips1, 72);
    auto neg_raw_s2 = ParsePatternAndNotes(neg_raw.rpo_blocks[0].instructions[0]);
    auto neg_raw_s4 = ParsePatternAndNotes(neg_raw.rpo_blocks[0].instructions[2]);
    auto b1_s1_pn = ParsePatternAndNotes(neg_raw.rpo_blocks[1].instructions[2]);
    ASSERT_TRUE(neg_raw_s2.ok() && neg_raw_s4.ok() && b1_s1_pn.ok());
    ASSERT_TRUE(neg_raw_s2->pattern.SetDest().IsPseudoReg()) << neg_raw.FormatSummary();
    EXPECT_EQ(neg_raw.sideband.reg_renumber.at(neg_raw_s2->pattern.SetDest().RegNo()), 18)
        << neg_raw.FormatSummary();
    ASSERT_TRUE(neg_raw_s4->pattern.SetDest().IsPseudoReg()) << neg_raw.FormatSummary();
    EXPECT_EQ(neg_raw.sideband.reg_renumber.at(neg_raw_s4->pattern.SetDest().RegNo()), 20)
        << neg_raw.FormatSummary();
    ASSERT_TRUE(b1_s1_pn->pattern.SetDest().IsPseudoReg()) << neg_raw.FormatSummary();
    const int sib_s1 = b1_s1_pn->pattern.SetDest().RegNo();
    ASSERT_EQ(neg_raw.sideband.reg_renumber.at(sib_s1), 17);

    const RtlControlFlowGraph neg_sib =
        InvertAlterReg(build_step4a_cfg(false, sib_s1), o2_mips1, 72);
    auto neg_sib_s2 = ParsePatternAndNotes(neg_sib.rpo_blocks[0].instructions[0]);
    ASSERT_TRUE(neg_sib_s2.ok());
    ASSERT_TRUE(neg_sib_s2->pattern.SetDest().IsPseudoReg()) << neg_sib.FormatSummary();
    EXPECT_EQ(neg_sib.sideband.reg_renumber.at(neg_sib_s2->pattern.SetDest().RegNo()), 18)
        << neg_sib.FormatSummary();
  }

  // 2. Step 3 (MD-promoted GPR reload `(set (reg:SI 16 s0) (reg:SI p_md))`
  //    where `reg_renumber[p_md] == 65` (`lo`)):
  //    - Positive (`16` dead at B0 exit): Step 3 folds -> `$16` freed across
  //      call-crossing `p_s1` (`17`) -> `p_s1` demotes to raw hard reg `17`.
  //    - Negative (`16` live-out in B1): Step 3 refuses to fold -> raw `$16`
  //      stays live across `p_s1` -> `p_s1` remains a pseudo (`17`).
  auto build_step3_cfg = [](bool s0_live_out) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {29, 31};
    if (s0_live_out) cfg.sideband.basic_block_live_at_start[1].insert(16);
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 17 s1) (xor:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
                "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
                "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee_0\"))) (const_int 16)) "
                "(clobber (reg:SI 31 ra)) ] )",
                "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 17 s1) (reg:SI 17 s1))) "
                "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] ) "
                "(expr_list:REG_UNUSED (reg:SI 64 hi) (expr_list:REG_UNUSED (reg:SI 66 accum) "
                "(nil)))",
                "(set (reg:SI 16 s0) (reg:SI 65 lo))",
                "(set (reg:SI 2 v0) (plus:SI (reg:SI 16 s0) (const_int 1))) "
                "(expr_list:REG_DEAD (reg:SI 65 lo) (nil))",
                "(set (mem:SI (symbol_ref:SI (\"sink_v0\"))) (reg:SI 2 v0)) "
                "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                "(set (mem:SI (symbol_ref:SI (\"sink_s1\"))) (reg:SI 17 s1)) "
                "(expr_list:REG_DEAD (reg:SI 17 s1) (nil))",
            },
        .successors = {1},
    });
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 1,
        .instructions =
            {
                "(set (mem:SI (symbol_ref:SI (\"sink_b1\"))) (const_int 0))",
            },
        .predecessors = {0},
    });
    SyncAllBlocks(&cfg);
    cfg.rpo_blocks[0].rtl_insns[1].has_explicit_call_fusage = true;
    return cfg;
  };

  {
    const RtlControlFlowGraph pos = InvertAlterReg(build_step3_cfg(false), o2_mips1, 72);
    auto md_pn = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[2]);
    auto mv_pn = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[3]);
    auto s1_pn = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[0]);
    ASSERT_TRUE(md_pn.ok() && mv_pn.ok() && s1_pn.ok());
    ASSERT_TRUE(md_pn->pattern.children[0].SetDest().IsPseudoReg()) << pos.FormatSummary();
    EXPECT_EQ(pos.sideband.reg_renumber.at(md_pn->pattern.children[0].SetDest().RegNo()), 65);
    EXPECT_TRUE(mv_pn->pattern.SetDest().IsHardReg()) << pos.FormatSummary();
    EXPECT_EQ(mv_pn->pattern.SetDest().RegNo(), 16);
    EXPECT_TRUE(s1_pn->pattern.SetDest().IsHardReg()) << pos.FormatSummary();
    EXPECT_EQ(s1_pn->pattern.SetDest().RegNo(), 17) << pos.FormatSummary();

    const RtlControlFlowGraph neg = InvertAlterReg(build_step3_cfg(true), o2_mips1, 72);
    auto neg_md_pn = ParsePatternAndNotes(neg.rpo_blocks[0].instructions[2]);
    auto neg_s1_pn = ParsePatternAndNotes(neg.rpo_blocks[0].instructions[0]);
    ASSERT_TRUE(neg_md_pn.ok() && neg_s1_pn.ok());
    ASSERT_TRUE(neg_md_pn->pattern.children[0].SetDest().IsPseudoReg()) << neg.FormatSummary();
    EXPECT_EQ(neg.sideband.reg_renumber.at(neg_md_pn->pattern.children[0].SetDest().RegNo()), 65);
    ASSERT_TRUE(neg_s1_pn->pattern.SetDest().IsPseudoReg()) << neg.FormatSummary();
    EXPECT_EQ(neg.sideband.reg_renumber.at(neg_s1_pn->pattern.SetDest().RegNo()), 17)
        << neg.FormatSummary();
  }

  // 3. Step 1b (`ProjectReloadSpillSlotsInSimBlock` spill-store folding live-out
  //    guard):
  //    - Positive (`32/33` dead at B0 exit): Step 1b folds the spill store into
  //      `(set (reg:DF 32 $f0) ...)` -> `$f0` freed across `p_f2` (`34`) ->
  //      `p_f2` demotes to raw hard reg `34`.
  //    - Negative (`32` live-out in B1): Step 1b refuses to fold -> raw `$f0`
  //      stays live across `p_f2` -> `p_f2` remains a pseudo (`34`).
  auto build_step1b_cfg = [](bool f0_live_out) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.basic_block_live_at_start[0] = {29, 31, 44, 46};
    cfg.sideband.basic_block_live_at_start[1] = {29, 31};
    if (f0_live_out) cfg.sideband.basic_block_live_at_start[1].insert(32);
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:DF 34 $f2) (plus:DF (reg:DF 44 $f12) (reg:DF 46 $f14)))",
                "(set (reg:DF 32 $f0) (mult:DF (reg:DF 44 $f12) (reg:DF 46 $f14)))",
                "(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:DF 32 $f0))",
                "(set (mem:DF (symbol_ref:SI (\"sink_f2\"))) (reg:DF 34 $f2)) "
                "(expr_list:REG_DEAD (reg:DF 34 $f2) (nil))",
                "(set (mem:DF (symbol_ref:SI (\"sink_f12\"))) (reg:DF 44 $f12)) "
                "(expr_list:REG_DEAD (reg:DF 44 $f12) (nil))",
                "(set (mem:DF (symbol_ref:SI (\"sink_f14\"))) (reg:DF 46 $f14)) "
                "(expr_list:REG_DEAD (reg:DF 46 $f14) (nil))",
            },
        .successors = {1},
    });
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 1,
        .instructions =
            {
                "(set (reg:DF 32 $f0) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24))))",
                "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 32 $f0) (reg:DF 32 $f0)))",
                "(use (reg/i:DF 32 $f0))",
            },
        .predecessors = {0},
    });
    SyncAllBlocks(&cfg);
    return cfg;
  };

  {
    const RtlControlFlowGraph pos = InvertAlterReg(build_step1b_cfg(false), o2_mips1, 72);
    auto f2_pn = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[0]);
    ASSERT_TRUE(f2_pn.ok());
    EXPECT_TRUE(f2_pn->pattern.SetDest().IsHardReg()) << pos.FormatSummary();
    EXPECT_EQ(f2_pn->pattern.SetDest().RegNo(), 34) << pos.FormatSummary();

    const RtlControlFlowGraph neg = InvertAlterReg(build_step1b_cfg(true), o2_mips1, 72);
    auto neg_f2_pn = ParsePatternAndNotes(neg.rpo_blocks[0].instructions[0]);
    ASSERT_TRUE(neg_f2_pn.ok());
    ASSERT_TRUE(neg_f2_pn->pattern.SetDest().IsPseudoReg()) << neg.FormatSummary();
    EXPECT_EQ(neg.sideband.reg_renumber.at(neg_f2_pn->pattern.SetDest().RegNo()), 34)
        << neg.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest, FoldReloadScratchesLiveOutConsumerOverwritePositiveAndNegative) {
  // Mirrors `reload.c:1311-1326`, `reload1.c:4768, 5641`: non-earlyclobber
  // consumers can reuse their destination's hard register for an input reload
  // even when that hard register is live-out at block exit.
  const CompilationProfile o2_mips1{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips1", "-funsigned-char"}};

  // 1. Step 3 (MD-promoted GPR reload into live-out `$16 s0`):
  //    - Positive (`consumer_overwrites_s0=true`): consumer overwrites `$16 s0`
  //      while killing `p_s1` (`17`) on input, so Step 3 folds the reload into
  //      the consumer; `p_s1` no longer conflicts with `$16` and demotes.
  //    - Negative (`consumer_overwrites_s0=false`): consumer writes `$2 v0`
  //      instead of live-out `$16 s0`, so Step 3 refuses to fold; `$16` stays
  //      live before `p_s1` dies and `p_s1` remains a pseudo (`17`).
  auto build_step3_overwrite_cfg = [](bool consumer_overwrites_s0) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {16, 29, 31};
    std::vector<std::string> b0_insns = {
        "(set (reg:SI 17 s1) (xor:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee_0\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )",
        "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 17 s1) (reg:SI 17 s1))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] ) "
        "(expr_list:REG_UNUSED (reg:SI 64 hi) (expr_list:REG_UNUSED (reg:SI 66 accum) (nil)))",
        "(set (reg:SI 16 s0) (reg:SI 65 lo))",
    };
    if (consumer_overwrites_s0) {
      b0_insns.push_back(
          "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 17 s1))) "
          "(expr_list:REG_DEAD (reg:SI 65 lo) (expr_list:REG_DEAD (reg:SI 17 s1) (nil)))");
      b0_insns.push_back("(set (mem:SI (symbol_ref:SI (\"sink_s0\"))) (reg:SI 16 s0))");
    } else {
      b0_insns.push_back(
          "(set (reg:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 17 s1))) "
          "(expr_list:REG_DEAD (reg:SI 65 lo) (expr_list:REG_DEAD (reg:SI 17 s1) (nil)))");
      b0_insns.push_back(
          "(set (mem:SI (symbol_ref:SI (\"sink_v0\"))) (reg:SI 2 v0)) "
          "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    }
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions = std::move(b0_insns),
        .successors = {1},
    });
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 1,
        .instructions =
            {
                "(set (mem:SI (symbol_ref:SI (\"sink_b1\"))) (const_int 0))",
            },
        .predecessors = {0},
    });
    SyncAllBlocks(&cfg);
    cfg.rpo_blocks[0].rtl_insns[1].has_explicit_call_fusage = true;
    return cfg;
  };
  {
    const RtlControlFlowGraph pos = InvertAlterReg(build_step3_overwrite_cfg(true), o2_mips1, 72);
    auto pos_s1 = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[0]);
    ASSERT_TRUE(pos_s1.ok());
    EXPECT_TRUE(pos_s1->pattern.SetDest().IsHardReg()) << pos.FormatSummary();
    EXPECT_EQ(pos_s1->pattern.SetDest().RegNo(), 17) << pos.FormatSummary();

    const RtlControlFlowGraph neg = InvertAlterReg(build_step3_overwrite_cfg(false), o2_mips1, 72);
    auto neg_s1 = ParsePatternAndNotes(neg.rpo_blocks[0].instructions[0]);
    ASSERT_TRUE(neg_s1.ok());
    ASSERT_TRUE(neg_s1->pattern.SetDest().IsPseudoReg()) << neg.FormatSummary();
    EXPECT_EQ(neg.sideband.reg_renumber.at(neg_s1->pattern.SetDest().RegNo()), 17)
        << neg.FormatSummary();
  }

  // 2. Step 3b (pinned cross-bank `mtc1` into live-out `$f0` (`32`)):
  //    - Positive (`consumer_overwrites_f0=true`): consumer overwrites `$f0`
  //      while killing `p_f2` (`34`) on input, so Step 3b folds `mtc1` in
  //      `sim_view`; `p_f2` no longer conflicts with `$f0` and demotes.
  //    - Negative (`consumer_overwrites_f0=false`): consumer writes `$f4`
  //      instead of live-out `$f0`, so Step 3b refuses to fold; `$f0` stays
  //      live across `p_f2` and `p_f2` remains a pseudo (`34`).
  auto build_step3b_overwrite_cfg = [](bool consumer_overwrites_f0) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31, 44, 46};
    cfg.sideband.basic_block_live_at_start[1] = {29, 31, 32};
    std::vector<std::string> b0_insns = {
        "(set (reg:SI 2 v0) (xor:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
        "(set (reg:SF 34 $f2) (plus:SF (reg:SF 44 $f12) (reg:SF 46 $f14))) "
        "(expr_list:REG_DEAD (reg:SF 44 $f12) (expr_list:REG_DEAD (reg:SF 46 $f14) (nil)))",
        "(set (reg:SF 32 $f0) (reg:SF 2 v0))",
    };
    if (consumer_overwrites_f0) {
      b0_insns.push_back(
          "(set (reg:SF 32 $f0) (plus:SF (reg:SF 34 $f2) (reg:SF 32 $f0))) "
          "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SF 34 $f2) (nil)))");
    } else {
      b0_insns.push_back(
          "(set (reg:SF 34 $f2) (plus:SF (reg:SF 34 $f2) (reg:SF 32 $f0))) "
          "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SF 34 $f2) (nil)))");
      b0_insns.push_back(
          "(set (mem:SF (symbol_ref:SI (\"sink_f2\"))) (reg:SF 34 $f2)) "
          "(expr_list:REG_DEAD (reg:SF 34 $f2) (nil))");
    }
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions = std::move(b0_insns),
        .successors = {1},
    });
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 1,
        .instructions =
            {
                "(set (mem:SI (symbol_ref:SI (\"sink_f0_raw\"))) (reg:SI 32 $f0)) "
                "(expr_list:REG_DEAD (reg:SI 32 $f0) (nil))",
            },
        .predecessors = {0},
    });
    SyncAllBlocks(&cfg);
    return cfg;
  };
  {
    const RtlControlFlowGraph pos = InvertAlterReg(build_step3b_overwrite_cfg(true), o2_mips1, 72);
    auto pos_f2 = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[1]);
    ASSERT_TRUE(pos_f2.ok());
    EXPECT_TRUE(pos_f2->pattern.SetDest().IsHardReg()) << pos.FormatSummary();
    EXPECT_EQ(pos_f2->pattern.SetDest().RegNo(), 34) << pos.FormatSummary();

    const RtlControlFlowGraph neg = InvertAlterReg(build_step3b_overwrite_cfg(false), o2_mips1, 72);
    auto neg_f2 = ParsePatternAndNotes(neg.rpo_blocks[0].instructions[1]);
    ASSERT_TRUE(neg_f2.ok());
    ASSERT_TRUE(neg_f2->pattern.SetDest().IsPseudoReg()) << neg.FormatSummary();
    EXPECT_EQ(neg.sideband.reg_renumber.at(neg_f2->pattern.SetDest().RegNo()), 34)
        << neg.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest, ProjectReloadSpillSlotsCallFusageAndTerminatorGuardPositiveAndNegative) {
  // Mirrors `reload1.c:5186-5258`: `ProjectReloadSpillSlotsInSimBlock` must not
  // fold/delete a spill-slot load or store scratch when a subsequent `CALL_INSN`
  // reads the scratch via `call_fusage` or when a block terminator `(use ...)`
  // reads it.
  const CompilationProfile o2_mips1{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips1", "-funsigned-char"}};

  // 1. Spill-slot load into `$4 a0` followed by a `CALL_INSN`:
  //    - Negative (`call_reads_a0=true`): `call_fusage` contains `(use (reg:SI
  //      4 a0))`, blocking deletion of the spill load -> `$4` stays live across
  //      `p_a1` (`5`)? Use `$2 v0` vs `$3 v1`: `$2 v0` is live across `p_v1`
  //      (`3`) so `p_v1` stays a pseudo (`reg_renumber == 3`).
  //    - Positive (`call_reads_a0=false`): empty `call_fusage` kills `$2 v0` at
  //      the call -> spill load folds and deletes -> `$2` freed across `p_v1`
  //      (`3`) -> `p_v1` demotes to hard reg `3`.
  auto build_call_fusage_cfg = [](bool call_reads_v0) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {29, 31};
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
                "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
                "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 2 v0))",
                "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee_0\"))) (const_int 16)) "
                "(clobber (reg:SI 31 ra)) ] )",
            },
        .successors = {1},
    });
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 1,
        .instructions =
            {
                "(set (reg:SI 3 v1) (mem:SI (symbol_ref:SI (\"src_v1\"))))",
                "(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))",
                "(set (reg:SI 3 v1) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1))) "
                "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
                "(set (mem:SI (symbol_ref:SI (\"sink_v1\"))) (reg:SI 3 v1)) "
                "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
                "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee_1\"))) (const_int 16)) "
                "(clobber (reg:SI 31 ra)) ] )",
            },
        .predecessors = {0},
    });
    SyncAllBlocks(&cfg);
    cfg.rpo_blocks[0].rtl_insns[2].has_explicit_call_fusage = true;
    cfg.rpo_blocks[1].rtl_insns[4].has_explicit_call_fusage = true;
    if (call_reads_v0) {
      auto fu = ParsePatternAndNotes("(use (reg:SI 2 v0))");
      EXPECT_TRUE(fu.ok());
      cfg.rpo_blocks[1].rtl_insns[4].call_fusage.push_back(fu->pattern);
    }
    return cfg;
  };
  {
    const RtlControlFlowGraph pos = InvertAlterReg(build_call_fusage_cfg(false), o2_mips1, 72);
    auto pos_sum = ParsePatternAndNotes(pos.rpo_blocks[1].instructions[2]);
    ASSERT_TRUE(pos_sum.ok());
    EXPECT_TRUE(pos_sum->pattern.SetDest().IsHardReg()) << pos.FormatSummary();
    EXPECT_EQ(pos_sum->pattern.SetDest().RegNo(), 3) << pos.FormatSummary();

    const RtlControlFlowGraph neg = InvertAlterReg(build_call_fusage_cfg(true), o2_mips1, 72);
    auto neg_v1 = ParsePatternAndNotes(neg.rpo_blocks[1].instructions[0]);
    auto neg_sum = ParsePatternAndNotes(neg.rpo_blocks[1].instructions[2]);
    ASSERT_TRUE(neg_v1.ok() && neg_sum.ok());
    ASSERT_TRUE(neg_v1->pattern.SetDest().IsPseudoReg()) << neg.FormatSummary();
    EXPECT_EQ(neg.sideband.reg_renumber.at(neg_v1->pattern.SetDest().RegNo()), 3)
        << neg.FormatSummary();
    ASSERT_TRUE(neg_sum->pattern.SetDest().IsPseudoReg()) << neg.FormatSummary();
    EXPECT_EQ(neg.sideband.reg_renumber.at(neg_sum->pattern.SetDest().RegNo()), 3)
        << neg.FormatSummary();
  }

  // 2. Step 1b (`ProjectReloadSpillSlotsInSimBlock` spill-store folding with a
  //    real scratch-marked inherited read of `$f0` before `(use ...)`):
  //    - Positive (`use_reads_f0=false`): mid-block non-overlapping
  //      `(use (reg:DF 36 $f4))` continues cleanly without early-break -> Step
  //      1b folds the spill store and inherited read -> `$f0` freed -> `p_f2`
  //      (`34`) demotes.
  //    - Negative (`use_reads_f0=true`): `(use (reg:DF 32 $f0))` after the
  //      scratch-marked inherited read genuinely triggers `!reads_up` -> Step
  //      1b refuses to fold -> `$f0` stays live across `p_f2` (`34`) -> `p_f2`
  //      stays a pseudo (`reg_renumber == 34`).
  auto build_terminator_use_cfg = [](bool use_reads_f0) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.basic_block_live_at_start[0] = {29, 31, 44, 46};
    cfg.sideband.basic_block_live_at_start[1] = {29, 31};
    std::vector<std::string> b0_insns = {
        "(set (reg:DF 34 $f2) (plus:DF (reg:DF 44 $f12) (reg:DF 46 $f14)))",
        "(set (reg:DF 32 $f0) (mult:DF (reg:DF 44 $f12) (reg:DF 46 $f14)))",
        "(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:DF 32 $f0))",
        "(set (mem:DF (symbol_ref:SI (\"sink_f0_inh\"))) (reg:DF 32 $f0))",
        use_reads_f0 ? "(use (reg:DF 32 $f0))" : "(use (reg:DF 36 $f4))",
        "(set (mem:DF (symbol_ref:SI (\"sink_f2\"))) (reg:DF 34 $f2)) "
        "(expr_list:REG_DEAD (reg:DF 34 $f2) (nil))",
        "(set (mem:DF (symbol_ref:SI (\"sink_f12\"))) (reg:DF 44 $f12)) "
        "(expr_list:REG_DEAD (reg:DF 44 $f12) (nil))",
        "(set (mem:DF (symbol_ref:SI (\"sink_f14\"))) (reg:DF 46 $f14)) "
        "(expr_list:REG_DEAD (reg:DF 46 $f14) (nil))",
    };
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions = std::move(b0_insns),
        .successors = {1},
    });
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 1,
        .instructions =
            {
                "(set (reg:DF 32 $f0) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24))))",
                "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 32 $f0) (reg:DF 32 $f0)))",
                "(use (reg/i:DF 32 $f0))",
            },
        .predecessors = {0},
    });
    SyncAllBlocks(&cfg);
    return cfg;
  };
  {
    const RtlControlFlowGraph pos = InvertAlterReg(build_terminator_use_cfg(false), o2_mips1, 72);
    auto pos_f2 = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[0]);
    ASSERT_TRUE(pos_f2.ok());
    EXPECT_TRUE(pos_f2->pattern.SetDest().IsHardReg()) << pos.FormatSummary();
    EXPECT_EQ(pos_f2->pattern.SetDest().RegNo(), 34) << pos.FormatSummary();

    const RtlControlFlowGraph neg = InvertAlterReg(build_terminator_use_cfg(true), o2_mips1, 72);
    auto neg_f2 = ParsePatternAndNotes(neg.rpo_blocks[0].instructions[0]);
    ASSERT_TRUE(neg_f2.ok());
    ASSERT_TRUE(neg_f2->pattern.SetDest().IsPseudoReg()) << neg.FormatSummary();
    EXPECT_EQ(neg.sideband.reg_renumber.at(neg_f2->pattern.SetDest().RegNo()), 34)
        << neg.FormatSummary();
  }

  // 3. Step 1a (`ProjectReloadSpillSlotsInSimBlock` spill-load folding
  //    `live_out_mask` protection + mid-block non-overlapping `kUse` continue):
  //    - Positive (`v0_live_out=false`): `$2 v0` is dead at B1 exit and a
  //      mid-block `(use (reg:SI 8 t0))` does not read `$2` -> Step 1a folds
  //      the spill load -> `$2` freed across `p_v1` (`3`) -> `p_v1` demotes.
  //    - Negative (`v0_live_out=true`): `$2 v0` is live-out into B2 -> Step 1a
  //      refuses to fold -> `$2` stays live across `p_v1` (`3`) -> `p_v1`
  //      stays a pseudo (`reg_renumber == 3`).
  auto build_step1a_live_out_cfg = [](bool v0_live_out) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {29, 31};
    cfg.sideband.basic_block_live_at_start[2] = {29, 31};
    if (v0_live_out) cfg.sideband.basic_block_live_at_start[2].insert(2);
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
                "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
                "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 2 v0))",
                "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee_0\"))) (const_int 16)) "
                "(clobber (reg:SI 31 ra)) ] )",
            },
        .successors = {1},
    });
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 1,
        .instructions =
            {
                "(set (reg:SI 3 v1) (mem:SI (symbol_ref:SI (\"src_v1\"))))",
                "(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))",
                "(use (reg:SI 8 t0))",
                "(set (reg:SI 3 v1) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1))) "
                "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
                "(set (mem:SI (symbol_ref:SI (\"sink_v1\"))) (reg:SI 3 v1)) "
                "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
            },
        .successors = {2},
        .predecessors = {0},
    });
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 2,
        .instructions =
            {
                v0_live_out ? "(use (reg/i:SI 2 v0))" : "(set (reg/i:SI 2 v0) (const_int 0))",
                "(use (reg/i:SI 2 v0))",
            },
        .predecessors = {1},
    });
    if (v0_live_out) {
      cfg.rpo_blocks.back().instructions.pop_back();
    }
    SyncAllBlocks(&cfg);
    cfg.rpo_blocks[0].rtl_insns[2].has_explicit_call_fusage = true;
    return cfg;
  };
  {
    const RtlControlFlowGraph pos = InvertAlterReg(build_step1a_live_out_cfg(false), o2_mips1, 72);
    auto pos_sum = ParsePatternAndNotes(pos.rpo_blocks[1].instructions[3]);
    ASSERT_TRUE(pos_sum.ok());
    EXPECT_TRUE(pos_sum->pattern.SetDest().IsHardReg()) << pos.FormatSummary();
    EXPECT_EQ(pos_sum->pattern.SetDest().RegNo(), 3) << pos.FormatSummary();

    const RtlControlFlowGraph neg = InvertAlterReg(build_step1a_live_out_cfg(true), o2_mips1, 72);
    auto neg_sum = ParsePatternAndNotes(neg.rpo_blocks[1].instructions[3]);
    ASSERT_TRUE(neg_sum.ok());
    ASSERT_TRUE(neg_sum->pattern.SetDest().IsPseudoReg()) << neg.FormatSummary();
    EXPECT_EQ(neg.sideband.reg_renumber.at(neg_sum->pattern.SetDest().RegNo()), 3)
        << neg.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest, PropagatedPunNSetsAndInheritedFprOutputReloadCallFusageGuards) {
  const CompilationProfile o2_mips1{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips1", "-funsigned-char"}};

  // 1. Finding 2 (Exact propagated `pun_n_sets` through
  //    `CompactAndRefreshPreAlterSideband`):
  //    - Positive: `p` in `$16 s0` has BOTH an explicit integer `SET` (in B0)
  //      AND a proven FP-ALU `mfc1` def `(set (reg:SF 16 s0) (reg:SF 32 $f0))`
  //      (in B1) reaching integer read `(reg:SI 16 s0)` -> `reg_n_sets[p] == 2`
  //      (preserved across compaction!).
  //    - Negative: uninitialized zero-set `SImode` pseudo `p` in `$16 s0`
  //      (only read in B0) plus an unrelated standalone non-FP-ALU `mfc1`
  //      into `$16 s0` in B1 -> `reg_n_sets[p] == 0` (no heuristic fabrication!).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31, 44, 46};
    cfg.sideband.basic_block_live_at_start[1] = {4, 29, 31, 44, 46};
    cfg.sideband.basic_block_live_at_start[2] = {16, 29, 31};
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 16 s0) (plus:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
                "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
                "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
                "(label_ref L2) (pc))) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
            },
        .successors = {2, 1},
    });
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 1,
        .instructions =
            {
                "(set (reg:SF 32 $f0) (plus:SF (reg:SF 44 $f12) (reg:SF 46 $f14))) "
                "(expr_list:REG_DEAD (reg:SF 44 $f12) (expr_list:REG_DEAD (reg:SF 46 $f14) (nil)))",
                "(set (reg:SF 16 s0) (reg:SF 32 $f0)) (expr_list:REG_DEAD (reg:SF 32 $f0) (nil))",
            },
        .successors = {2},
        .predecessors = {0},
    });
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 2,
        .instructions =
            {
                "(set (reg/i:SI 2 v0) (xor:SI (reg:SI 16 s0) (const_int 1))) "
                "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))",
                "(use (reg/i:SI 2 v0))",
            },
        .predecessors = {0, 1},
        .has_label = true,
    });
    SyncAllBlocks(&cfg);

    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_mips1, 72);
    auto b2_use = ParsePatternAndNotes(lifted.rpo_blocks[2].instructions[0]);
    ASSERT_TRUE(b2_use.ok());
    ASSERT_EQ(b2_use->pattern.SetSrc().op, RtlOp::kXor);
    ASSERT_TRUE(b2_use->pattern.SetSrc().children[0].IsPseudoReg()) << lifted.FormatSummary();
    const int p_s0 = b2_use->pattern.SetSrc().children[0].RegNo();
    ASSERT_TRUE(lifted.sideband.reg_renumber.contains(p_s0));
    EXPECT_EQ(lifted.sideband.reg_renumber.at(p_s0), 16);
    ASSERT_TRUE(lifted.sideband.reg_n_sets.contains(p_s0));
    EXPECT_EQ(lifted.sideband.reg_n_sets.at(p_s0), 2) << lifted.FormatSummary();
  }
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.basic_block_live_at_start[0] = {16, 29, 31, 44};
    cfg.sideband.basic_block_live_at_start[1] = {29, 31, 44};
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (mem:SI (symbol_ref:SI (\"sink_u\"))) (reg:SI 16 s0)) "
                "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))",
            },
        .successors = {1},
    });
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 1,
        .instructions =
            {
                "(set (reg:SF 16 s0) (reg:SF 44 $f12)) (expr_list:REG_DEAD (reg:SF 44 $f12) (nil))",
                "(set (mem:SF (symbol_ref:SI (\"sink_f\"))) (reg:SF 16 s0)) "
                "(expr_list:REG_DEAD (reg:SF 16 s0) (nil))",
            },
        .predecessors = {0},
    });
    SyncAllBlocks(&cfg);

    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_mips1, 72);
    auto b0_use = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[0]);
    ASSERT_TRUE(b0_use.ok());
    ASSERT_TRUE(b0_use->pattern.SetSrc().IsPseudoReg()) << lifted.FormatSummary();
    const int p_uninit = b0_use->pattern.SetSrc().RegNo();
    ASSERT_TRUE(lifted.sideband.reg_n_sets.contains(p_uninit));
    EXPECT_EQ(lifted.sideband.reg_n_sets.at(p_uninit), 0) << lifted.FormatSummary();
  }

  // 2. Finding 3 (`TryFoldInheritedFprOutputReloadInSimBlock` `CALL_INSN`
  //    `call_fusage` guard + post-`(REG_DEAD p)` clean break):
  //    - Positive (`call_reads_f0=false`): `p` (`s0`) dies on the inherited read
  //      of `$f0` at insn 4 before a legal post-death overwrite of `s0` at insn
  //      5, and `CALL_INSN` at insn 9 has empty `call_fusage` -> `sim_view`
  //      breaks cleanly at insn 4 and folds `$f0` -> `$f0` freed across `$f2`
  //      (`34`, insn 3..6) -> `$f2` demotes to hard reg `34`.
  //    - Negative (`call_reads_f0=true`): `CALL_INSN`'s `call_fusage` reads
  //      `$f0` (`32`), so `HardRegUsedLaterBeforeDef` prevents early break at
  //      insn 4 and `CallReadsHardRegMask` rejects folding at insn 9 -> `$f0`
  //      stays live across `$f2` (`34`) -> `$f2` stays a pseudo (`reg_renumber == 34`).
  auto build_inherited_mfc1_call_cfg = [](bool call_reads_f0) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.basic_block_live_at_start[0] = {29, 31, 44, 46};
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SF 32 $f0) (plus:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))",
                "(set (reg:SF 16 s0) (reg:SF 32 $f0))",
                "(set (mem:SI (symbol_ref:SI (\"sink_s0\"))) (reg:SI 16 s0))",
                "(set (reg:SF 34 $f2) (neg:SF (reg:SF 46 $f14)))",
                "(set (mem:SF (symbol_ref:SI (\"sink_f0\"))) (reg:SF 32 $f0)) "
                "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))",
                "(set (reg:SI 16 s0) (const_int 99))",
                "(set (mem:SF (symbol_ref:SI (\"sink_f2\"))) (reg:SF 34 $f2)) "
                "(expr_list:REG_DEAD (reg:SF 34 $f2) (nil))",
                "(set (mem:SF (symbol_ref:SI (\"sink_f12\"))) (reg:SF 44 $f12)) "
                "(expr_list:REG_DEAD (reg:SF 44 $f12) (nil))",
                "(set (mem:SF (symbol_ref:SI (\"sink_f14\"))) (reg:SF 46 $f14)) "
                "(expr_list:REG_DEAD (reg:SF 46 $f14) (nil))",
                "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee_fp\"))) (const_int 16)) "
                "(clobber (reg:SI 31 ra)) ] )",
                "(set (reg/i:SI 2 v0) (reg:SI 16 s0)) (expr_list:REG_DEAD (reg:SI 16 s0) (nil))",
                "(use (reg/i:SI 2 v0))",
            },
    });
    SyncAllBlocks(&cfg);
    cfg.rpo_blocks[0].rtl_insns[9].has_explicit_call_fusage = true;
    if (call_reads_f0) {
      auto fu = ParsePatternAndNotes("(use (reg:SF 32 $f0))");
      EXPECT_TRUE(fu.ok());
      cfg.rpo_blocks[0].rtl_insns[9].call_fusage.push_back(fu->pattern);
    }
    return cfg;
  };
  {
    const RtlControlFlowGraph pos =
        InvertAlterReg(build_inherited_mfc1_call_cfg(false), o2_mips1, 72);
    auto pos_f2 = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[3]);
    ASSERT_TRUE(pos_f2.ok());
    EXPECT_TRUE(pos_f2->pattern.SetDest().IsHardReg()) << pos.FormatSummary();
    EXPECT_EQ(pos_f2->pattern.SetDest().RegNo(), 34) << pos.FormatSummary();

    const RtlControlFlowGraph neg =
        InvertAlterReg(build_inherited_mfc1_call_cfg(true), o2_mips1, 72);
    auto neg_f2 = ParsePatternAndNotes(neg.rpo_blocks[0].instructions[3]);
    ASSERT_TRUE(neg_f2.ok());
    ASSERT_TRUE(neg_f2->pattern.SetDest().IsPseudoReg()) << neg.FormatSummary();
    EXPECT_EQ(neg.sideband.reg_renumber.at(neg_f2->pattern.SetDest().RegNo()), 34)
        << neg.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest, FoldReloadScratchesStep2WrappedDestClobberBelow64PositiveAndNegative) {
  // Mirrors `reload1.c:5186-5258`: Step 2 of `FoldReloadScratchesInSimBlock`
  // must reject folding a demoted input reload `(set (reg:SF 32 $f0) (reg:SF 4 a0))`
  // across an intervening `< 64` wrapped-dest write `(set (subreg:QI (reg:SI 4 a0) 0) ...)`
  // (or `strict_low_part` / `zero_extract`), while still folding when the
  // intervening wrapped-dest write targets an unrelated hard register (`5 a1`).
  const CompilationProfile o2_mips1{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips1", "-funsigned-char"}};
  auto build_cfg = [](bool clobber_a0_subreg) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31, 44, 46};
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SF 32 $f0) (reg:SF 4 a0))",
                "(set (reg:SF 34 $f2) (plus:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))",
                clobber_a0_subreg
                    ? "(set (strict_low_part (subreg:QI (reg:SI 4 a0) 0)) (const_int 1))"
                    : "(set (strict_low_part (subreg:QI (reg:SI 5 a1) 0)) (const_int 1))",
                "(set (reg:SF 36 $f4) (neg:SF (reg:SF 32 $f0)))",
                "(set (mem:SF (symbol_ref:SI (\"sink_f4\"))) (reg:SF 36 $f4)) "
                "(expr_list:REG_DEAD (reg:SF 36 $f4) (nil))",
                "(set (mem:SF (symbol_ref:SI (\"sink_f2\"))) (reg:SF 34 $f2)) "
                "(expr_list:REG_DEAD (reg:SF 34 $f2) (nil))",
                "(set (mem:SI (symbol_ref:SI (\"sink_a0\"))) (reg:SI 4 a0)) "
                "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                "(set (mem:SI (symbol_ref:SI (\"sink_a1\"))) (reg:SI 5 a1)) "
                "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
                "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 44 $f12) (reg:SF 46 $f14))) "
                "(expr_list:REG_DEAD (reg:SF 44 $f12) (expr_list:REG_DEAD (reg:SF 46 $f14) (nil)))",
                "(use (reg/i:SF 32 $f0))",
            },
    });
    SyncAllBlocks(&cfg);
    return cfg;
  };

  // Positive: intervening `strict_low_part`/`subreg` writes `$5 a1` (`!= 4 a0`),
  // so Step 2 folds `$f0` into insn 3 and frees `$f0` across `$f2` (insn 1),
  // causing `local_alloc` to prefer `$f0` and demote `$f2` to raw hard reg `34`.
  const RtlControlFlowGraph pos =
      InvertAlterReg(build_cfg(/*clobber_a0_subreg=*/false), o2_mips1, 72);
  auto pos_f2 = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[1]);
  ASSERT_TRUE(pos_f2.ok());
  EXPECT_TRUE(pos_f2->pattern.SetDest().IsHardReg()) << pos.FormatSummary();
  EXPECT_EQ(pos_f2->pattern.SetDest().RegNo(), 34) << pos.FormatSummary();

  // Negative: intervening `strict_low_part`/`subreg` writes `$4 a0` (`< 64`),
  // clobbering `src_hard_regs` (`{4}`), so Step 2 MUST refuse to fold `$f0`;
  // `$f0` stays live across insn 1 and `$f2` stays a pseudo (`reg_renumber == 34`).
  const RtlControlFlowGraph neg =
      InvertAlterReg(build_cfg(/*clobber_a0_subreg=*/true), o2_mips1, 72);
  auto neg_f2 = ParsePatternAndNotes(neg.rpo_blocks[0].instructions[1]);
  ASSERT_TRUE(neg_f2.ok());
  ASSERT_TRUE(neg_f2->pattern.SetDest().IsPseudoReg()) << neg.FormatSummary();
  EXPECT_EQ(neg.sideband.reg_renumber.at(neg_f2->pattern.SetDest().RegNo()), 34)
      << neg.FormatSummary();
}

TEST_F(InvertAlterRegTest, O0BackEdgeStupidFindRegLowerFreeRegPositiveAndNegative) {
  // Mirrors `stupid.c:287-306, 353-396` (`stupid_find_reg`): in `-O0`,
  // `ResolvePendingO0BackEdgeUses` must reject uniting a back-edge reaching def
  // of hard reg `hr` (`3 v1`) with an earlier use when a lower same-class
  // allocatable hard reg (`2 v0`) is completely free across `[union_born,
  // union_dead)`, while allowing the union when `2 v0` is occupied across that
  // linear span.
  const CompilationProfile o0_mips1{.optimize_level = 0, .c_flags = {"-O0", "-mips1"}};
  auto build_cfg = [](bool occupy_v0_across_loop) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 30, 31};
    if (occupy_v0_across_loop) {
      cfg.sideband.basic_block_live_at_start[1] = {2, 3, 4, 5, 29, 30, 31};
      cfg.sideband.basic_block_live_at_start[2] = {2, 4, 29, 30, 31};
    } else {
      cfg.sideband.basic_block_live_at_start[1] = {3, 4, 5, 29, 30, 31};
      cfg.sideband.basic_block_live_at_start[2] = {4, 29, 30, 31};
    }
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    if (occupy_v0_across_loop) {
      b0.instructions.push_back("(set (reg:SI 2 v0) (reg:SI 5 a1))");
    }
    b0.instructions.push_back("(set (reg:SI 3 v1) (const_int 1))");
    cfg.rpo_blocks.push_back(std::move(b0));

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0, 1};
    b1.successors = {1, 2};
    b1.instructions = {
        "(set (mem:SI (reg:SI 4 a0)) (reg:SI 3 v1))",
        "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 4)))",
        "(set (reg:SI 3 v1) (const_int 2))",
        "(set (pc) (if_then_else (ne (reg:SI 4 a0) (const_int 0)) (label_ref 1) (pc)))",
    };
    cfg.rpo_blocks.push_back(std::move(b1));

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {1};
    if (!occupy_v0_across_loop) {
      b2.instructions.push_back("(set (reg/i:SI 2 v0) (const_int 0))");
    }
    b2.instructions.push_back("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks.push_back(std::move(b2));
    SyncAllBlocks(&cfg);
    return cfg;
  };

  // Positive: `$2 v0` is free across the loop span `[use_suid, def_suid)`, so
  // `stupid_find_reg` would assign a united web to `$2` instead of `$3`; the
  // back-edge union is rejected and B1's earlier use and later def get distinct
  // pseudos.
  const RtlControlFlowGraph pos =
      InvertAlterReg(build_cfg(/*occupy_v0_across_loop=*/false), o0_mips1, 72);
  auto pos_use = ParsePatternAndNotes(pos.rpo_blocks[1].instructions[0]);
  auto pos_def = ParsePatternAndNotes(pos.rpo_blocks[1].instructions[2]);
  ASSERT_TRUE(pos_use.ok() && pos_def.ok());
  ASSERT_TRUE(pos_use->pattern.SetSrc().IsPseudoReg()) << pos.FormatSummary();
  ASSERT_TRUE(pos_def->pattern.SetDest().IsPseudoReg()) << pos.FormatSummary();
  EXPECT_NE(pos_use->pattern.SetSrc().RegNo(), pos_def->pattern.SetDest().RegNo())
      << pos.FormatSummary();

  // Negative: `$2 v0` is live across the loop span (pinned entry-arg copy to
  // exit return value), blocking `$2` in `stupid_find_reg`; the back-edge def
  // unifies with the earlier use into a single pseudo assigned `$3 v1`.
  const RtlControlFlowGraph neg =
      InvertAlterReg(build_cfg(/*occupy_v0_across_loop=*/true), o0_mips1, 72);
  auto neg_use = ParsePatternAndNotes(neg.rpo_blocks[1].instructions[0]);
  auto neg_def = ParsePatternAndNotes(neg.rpo_blocks[1].instructions[2]);
  ASSERT_TRUE(neg_use.ok() && neg_def.ok());
  ASSERT_TRUE(neg_use->pattern.SetSrc().IsPseudoReg()) << neg.FormatSummary();
  ASSERT_TRUE(neg_def->pattern.SetDest().IsPseudoReg()) << neg.FormatSummary();
  EXPECT_EQ(neg_use->pattern.SetSrc().RegNo(), neg_def->pattern.SetDest().RegNo())
      << neg.FormatSummary();
}

TEST_F(InvertAlterRegTest, PhaseACoalesceIncomingArgMemRegEquivUserVarPositiveAndNegative) {
  // Mirrors `function.c:3803-3835` (`assign_parms`), `local-alloc.c:1049-1083`
  // (`update_equiv_regs`), and `reload1.c:546-580`: Phase A disjoint global
  // coalescing allows coalescing a B0 `REG_USERVAR_P` (`/v`) incoming-arg
  // `REG_EQUIV (mem [sp+off])` pseudo with a disjoint matching `/v` pseudo on
  // the same callee-saved hard reg (`16 s0`), while refusing to coalesce when
  // the `REG_EQUIV` note is a constant (non-stack-memory) equivalence.
  const CompilationProfile o2_mips1{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  auto build_cfg = [](bool incoming_stack_mem_equiv) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {16, 17, 29, 31};
    cfg.sideband.basic_block_live_at_start[2] = {17, 29, 31};
    cfg.sideband.basic_block_live_at_start[3] = {16, 17, 29, 31};

    // B0: defines `p1` (`16 s0`, `/v`, `REG_EQUIV`, `n=3`, `FloorLog2=1`) and
    // `p_other` (`17 s1`, `n=4`, `FloorLog2=2`). With equal spans `L1 == L2`
    // and `Lo ~= 2*L1`, `prio(p1) = prio(p2) = 3/L1 < prio(p_other) = 4/L1 <
    // prio(p1+p2) = 6/L1` (because `FloorLog2(6)=2` jumps over `FloorLog2(3)=1`),
    // so coalescing `p1+p2` wins `$16 s0` and puts `p_other` on `$17 s1`.
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.instructions = {
        incoming_stack_mem_equiv
            ? "(set (reg/v:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48)))) "
              "(expr_list:REG_EQUIV (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (nil))"
            : "(set (reg/v:SI 16 s0) (const_int 12345)) "
              "(expr_list:REG_EQUIV (const_int 12345) (nil))",
        "(set (reg/v:SI 17 s1) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(set (mem:SI (symbol_ref:SI (\"s1_a\"))) (reg/v:SI 17 s1))",
        "(set (mem:SI (symbol_ref:SI (\"s1_b\"))) (reg/v:SI 17 s1))",
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"bar\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )",
    };
    cfg.rpo_blocks.push_back(std::move(b0));

    // B1: `p1` (`16 s0`) is read twice and dies (`n_refs(p1) == 3`).
    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.instructions = {
        "(set (mem:SI (symbol_ref:SI (\"s0_a1\"))) (reg/v:SI 16 s0))",
        "(set (mem:SI (symbol_ref:SI (\"s0_a2\"))) (reg/v:SI 16 s0)) "
        "(expr_list:REG_DEAD (reg/v:SI 16 s0) (nil))",
    };
    cfg.rpo_blocks.push_back(std::move(b1));

    // B2: disjoint `p2` (`16 s0`, `/v`, non-`REG_EQUIV`, `n_refs(p2) == 3`) is
    // born and crosses a call with matching span length.
    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {1};
    b2.successors = {3};
    b2.instructions = {
        "(set (reg/v:SI 16 s0) (mem:SI (symbol_ref:SI (\"g_val\"))))",
        "(set (mem:SI (symbol_ref:SI (\"s0_b\"))) (reg/v:SI 16 s0))",
        "(set (mem:SI (symbol_ref:SI (\"pad_b2_0\"))) (const_int 0))",
        "(set (mem:SI (symbol_ref:SI (\"pad_b2_1\"))) (const_int 0))",
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"bar\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )",
    };
    cfg.rpo_blocks.push_back(std::move(b2));

    // B3: both `p2` (`16 s0`) and `p_other` (`17 s1`) die.
    RtlBasicBlock b3;
    b3.id = 3;
    b3.has_label = true;
    b3.predecessors = {2};
    b3.instructions = {
        "(set (reg/i:SI 2 v0) (plus:SI (reg/v:SI 16 s0) (reg/v:SI 17 s1))) "
        "(expr_list:REG_DEAD (reg/v:SI 16 s0) (expr_list:REG_DEAD (reg/v:SI 17 s1) (nil)))",
        "(use (reg/i:SI 2 v0))",
    };
    cfg.rpo_blocks.push_back(std::move(b3));
    SyncAllBlocks(&cfg);
    return cfg;
  };

  // Positive: `p1` is a B0 `reg/v` incoming-arg stack-mem `REG_EQUIV`, so Phase A
  // coalesces `p1` and `p2` into a single pseudo (raising its priority above
  // `p_other` so `p1` wins `$16 s0` and `p_other` gets `$17 s1`).
  const RtlControlFlowGraph pos =
      InvertAlterReg(build_cfg(/*incoming_stack_mem_equiv=*/true), o2_mips1, 72);
  auto pos_p1 = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[0]);
  auto pos_p2 = ParsePatternAndNotes(pos.rpo_blocks[2].instructions[0]);
  ASSERT_TRUE(pos_p1.ok() && pos_p2.ok());
  ASSERT_TRUE(pos_p1->pattern.SetDest().IsPseudoReg()) << pos.FormatSummary();
  ASSERT_TRUE(pos_p2->pattern.SetDest().IsPseudoReg()) << pos.FormatSummary();
  EXPECT_EQ(pos_p1->pattern.SetDest().RegNo(), pos_p2->pattern.SetDest().RegNo())
      << pos.FormatSummary();

  // Negative: `p1` carries a constant `REG_EQUIV (const_int 12345)`, not an
  // incoming stack-parameter `MEM`, so `IsIncomingArgMemRegEquivPseudo` returns
  // false and Phase A keeps `p1` and `p2` distinct.
  const RtlControlFlowGraph neg =
      InvertAlterReg(build_cfg(/*incoming_stack_mem_equiv=*/false), o2_mips1, 72);
  auto neg_p1 = ParsePatternAndNotes(neg.rpo_blocks[0].instructions[0]);
  auto neg_p2 = ParsePatternAndNotes(neg.rpo_blocks[2].instructions[0]);
  ASSERT_TRUE(neg_p1.ok() && neg_p2.ok());
  ASSERT_TRUE(neg_p1->pattern.SetDest().IsPseudoReg()) << neg.FormatSummary();
  ASSERT_TRUE(neg_p2->pattern.SetDest().IsPseudoReg()) << neg.FormatSummary();
  EXPECT_NE(neg_p1->pattern.SetDest().RegNo(), neg_p2->pattern.SetDest().RegNo())
      << neg.FormatSummary();
}

TEST_F(InvertAlterRegTest, PhaseACoalesceJointPreferencePoisonedGlobalPairPositiveAndNegative) {
  // Mirrors `global.c:1535-1618` (`set_preference`): when a disjoint global
  // pair `(p1, p2)` on target `hr` (`3 v1`) only reaches `0` mismatches if
  // coalesced AND a direct `set_preference` local feeder `p_loc` (on `got_hr = 5
  // a1`) is simultaneously unallocated, Phase A's joint `pair_poison` check
  // coalesces `(p1, p2)`. When the feeder is a pinned incoming hard register
  // (`5 a1` live at entry, not an erasable local pseudo), Phase A refuses.
  const CompilationProfile o2_mips1{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  auto build_cfg = [](bool feeder_is_local_pseudo) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    if (feeder_is_local_pseudo) {
      cfg.sideband.basic_block_live_at_start[0] = {29, 31};
    } else {
      cfg.sideband.basic_block_live_at_start[0] = {5, 29, 31};
    }
    cfg.sideband.basic_block_live_at_start[1] = {2, 3, 4, 29, 31};
    cfg.sideband.basic_block_live_at_start[2] = {2, 4, 29, 31};
    cfg.sideband.basic_block_live_at_start[3] = {2, 3, 4, 29, 31};

    // B0: three single-block locals (`$2 v0`, `$3 v1`, `$4 a0`) shield `p_loc`
    // (`$5 a1`) so `local_alloc` naturally assigns `p_loc -> $5 a1` without
    // demoting it. `p_loc` directly feeds `p1` (`$3 v1`), seeding
    // `hard_reg_preferences[p1] |= {$5}`. Then globals `p_v0` (`$2 v0`, highest
    // priority) and `p_other` (`$4 a0`, higher priority than `p1` or `p2` alone
    // but lower than coalesced `p1+p2`) span B0..B3.
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.instructions.push_back("(set (reg:SI 2 v0) (mem:SI (symbol_ref:SI (\"loc_v0\"))))");
    b0.instructions.push_back("(set (mem:SI (symbol_ref:SI (\"loc_v0_1\"))) (reg:SI 2 v0))");
    b0.instructions.push_back("(set (mem:SI (symbol_ref:SI (\"loc_v0_2\"))) (reg:SI 2 v0))");
    b0.instructions.push_back("(set (reg:SI 3 v1) (mem:SI (symbol_ref:SI (\"loc_v1\"))))");
    b0.instructions.push_back("(set (mem:SI (symbol_ref:SI (\"loc_v1_1\"))) (reg:SI 3 v1))");
    b0.instructions.push_back("(set (reg:SI 4 a0) (mem:SI (symbol_ref:SI (\"loc_a0\"))))");
    b0.instructions.push_back("(set (mem:SI (symbol_ref:SI (\"loc_a0_1\"))) (reg:SI 4 a0))");
    if (feeder_is_local_pseudo) {
      b0.instructions.push_back("(set (reg:SI 5 a1) (mem:SI (symbol_ref:SI (\"g_a1\"))))");
    }
    b0.instructions.push_back(
        "(set (mem:SI (symbol_ref:SI (\"loc_v0_end\"))) (reg:SI 2 v0)) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    b0.instructions.push_back(
        "(set (mem:SI (symbol_ref:SI (\"loc_v1_end\"))) (reg:SI 3 v1)) "
        "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
    b0.instructions.push_back(
        "(set (mem:SI (symbol_ref:SI (\"loc_a0_end\"))) (reg:SI 4 a0)) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b0.instructions.push_back(
        "(set (reg:SI 3 v1) (plus:SI (reg:SI 5 a1) (const_int 11))) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    b0.instructions.push_back("(set (reg:SI 2 v0) (mem:SI (symbol_ref:SI (\"g_v0\"))))");
    b0.instructions.push_back("(set (reg:SI 4 a0) (mem:SI (symbol_ref:SI (\"g_a0\"))))");
    b0.instructions.push_back("(set (mem:SI (symbol_ref:SI (\"v0_1\"))) (reg:SI 2 v0))");
    b0.instructions.push_back("(set (mem:SI (symbol_ref:SI (\"v0_2\"))) (reg:SI 2 v0))");
    b0.instructions.push_back("(set (mem:SI (symbol_ref:SI (\"a0_1\"))) (reg:SI 4 a0))");
    b0.instructions.push_back("(set (mem:SI (symbol_ref:SI (\"a0_2\"))) (reg:SI 4 a0))");
    b0.instructions.push_back("(set (mem:SI (symbol_ref:SI (\"p1_1\"))) (reg:SI 3 v1))");
    cfg.rpo_blocks.push_back(std::move(b0));

    // B1: `p1` (`$3 v1`, `n_refs == 3`, `len == 8`) dies.
    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.instructions = {
        "(set (mem:SI (symbol_ref:SI (\"p1_out\"))) (reg:SI 3 v1)) "
        "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
    };
    cfg.rpo_blocks.push_back(std::move(b1));

    // B2: disjoint `p2` (`$3 v1`, `n_refs == 3`, `len == 8`) is born.
    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {1};
    b2.successors = {3};
    b2.instructions = {
        "(set (reg:SI 3 v1) (mem:SI (symbol_ref:SI (\"g_p2\"))))",
        "(set (mem:SI (symbol_ref:SI (\"v0_3\"))) (reg:SI 2 v0))",
        "(set (mem:SI (symbol_ref:SI (\"v0_4\"))) (reg:SI 2 v0))",
        "(set (mem:SI (symbol_ref:SI (\"v0_5\"))) (reg:SI 2 v0))",
        "(set (mem:SI (symbol_ref:SI (\"v0_6\"))) (reg:SI 2 v0))",
        "(set (mem:SI (symbol_ref:SI (\"v0_7\"))) (reg:SI 2 v0))",
        "(set (mem:SI (symbol_ref:SI (\"p2_1\"))) (reg:SI 3 v1))",
    };
    cfg.rpo_blocks.push_back(std::move(b2));

    // B3: `p_low`, `p_other`, and `p2` die.
    RtlBasicBlock b3;
    b3.id = 3;
    b3.has_label = true;
    b3.predecessors = {2};
    b3.instructions = {
        "(set (mem:SI (symbol_ref:SI (\"p2_out\"))) (reg:SI 3 v1)) "
        "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 4 a0))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(use (reg/i:SI 2 v0))",
    };
    cfg.rpo_blocks.push_back(std::move(b3));
    SyncAllBlocks(&cfg);
    return cfg;
  };

  // Positive: `p_loc` (`$5 a1`) is a local pseudo; unallocating `p_loc` jointly
  // with coalescing `(p1, p2)` fixes `p1 -> $3` and `p_other -> $4`, so Phase A
  // coalesces `p1` and `p2` into one pseudo.
  const RtlControlFlowGraph pos =
      InvertAlterReg(build_cfg(/*feeder_is_local_pseudo=*/true), o2_mips1, 72);
  auto pos_p1 = ParsePatternAndNotes(pos.rpo_blocks[1].instructions[0]);
  auto pos_p2 = ParsePatternAndNotes(pos.rpo_blocks[2].instructions[0]);
  ASSERT_TRUE(pos_p1.ok() && pos_p2.ok());
  ASSERT_TRUE(pos_p1->pattern.SetSrc().IsPseudoReg()) << pos.FormatSummary();
  ASSERT_TRUE(pos_p2->pattern.SetDest().IsPseudoReg()) << pos.FormatSummary();
  EXPECT_EQ(pos_p1->pattern.SetSrc().RegNo(), pos_p2->pattern.SetDest().RegNo())
      << pos.FormatSummary();

  // Negative: `$5 a1` is a pinned entry-arg hard register (not an erasable local
  // pseudo), so `p1` keeps its hard-reg preference for `$5 a1` even after
  // coalescing; `pair_poison` is empty and Phase A keeps `p1` and `p2` distinct.
  const RtlControlFlowGraph neg =
      InvertAlterReg(build_cfg(/*feeder_is_local_pseudo=*/false), o2_mips1, 72);
  auto neg_p1 = ParsePatternAndNotes(neg.rpo_blocks[1].instructions[0]);
  auto neg_p2 = ParsePatternAndNotes(neg.rpo_blocks[2].instructions[0]);
  ASSERT_TRUE(neg_p1.ok() && neg_p2.ok());
  ASSERT_TRUE(neg_p1->pattern.SetSrc().IsPseudoReg()) << neg.FormatSummary();
  ASSERT_TRUE(neg_p2->pattern.SetDest().IsPseudoReg()) << neg.FormatSummary();
  EXPECT_NE(neg_p1->pattern.SetSrc().RegNo(), neg_p2->pattern.SetDest().RegNo())
      << neg.FormatSummary();
}

TEST_F(InvertAlterRegTest, LocalDemotionEarlierPrefCatch22PositiveAndNegative) {
  // Mirrors `global.c:614-824, 962-1044, 1535-1619`
  // (`DemotionCreatesCrossBlockLocalPrefCatch22`): demoting a single-block
  // local pseudo `p_cand` to hard reg `dhr` in block `b` when `p_cand` is
  // paired with global `g` (`target_hr == dhr`) must be rejected if ANY other
  // block `b_other != b` (either earlier `b_other < b` or later `b_other > b`)
  // has a single-block local `p_other` on `h_other < dhr` paired with `g` via a
  // non-conflicting `REG_DEAD` `expand_preferences` edge and `dhr` is usable
  // for `p_other`. Conversely, when `dhr` is occupied in `p_other`'s live
  // range, when `p_other` conflicts with `g` (no `REG_DEAD` edge), or when
  // `p_other` crosses a `CALL_INSN` and `dhr` is call-used, no catch-22 exists
  // and demotion proceeds.
  const CompilationProfile o2_mips1{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  auto build_cfg = [](bool occupy_v1_during_b0_local, bool p_prev_conflicts_with_g = false) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {3, 4, 29, 31};

    // B0: local `p_prev` (`$2 v0`) feeds global `g` (`reg/v:SI 3 v1`).
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    if (occupy_v1_during_b0_local) {
      b0.instructions = {
          "(set (reg:SI 2 v0) (mem:SI (symbol_ref:SI (\"v0_init\"))))",
          "(set (reg:SI 3 v1) (mem:SI (symbol_ref:SI (\"v1_tmp\"))))",
          "(set (mem:SI (symbol_ref:SI (\"v1_sink\"))) (reg:SI 3 v1)) "
          "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
          "(set (reg/v:SI 3 v1) (plus:SI (reg:SI 2 v0) (const_int 7))) "
          "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
      };
    } else if (p_prev_conflicts_with_g) {
      // `p_prev` stays live across `g`'s definition (`REG_DEAD` is on the later
      // store, NOT on `g`'s def), so `p_prev` conflicts with `g`
      // (`global.c:796-802`) and `expand_preferences` cannot propagate `$3`.
      b0.instructions = {
          "(set (reg:SI 2 v0) (mem:SI (symbol_ref:SI (\"v0_init\"))))",
          "(set (reg/v:SI 3 v1) (plus:SI (reg:SI 2 v0) (const_int 7)))",
          "(set (mem:SI (symbol_ref:SI (\"v0_sink\"))) (reg:SI 2 v0)) "
          "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
      };
    } else {
      b0.instructions = {
          "(set (reg:SI 2 v0) (mem:SI (symbol_ref:SI (\"v0_init\"))))",
          "(set (reg/v:SI 3 v1) (plus:SI (reg:SI 2 v0) (const_int 7))) "
          "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
      };
    }
    cfg.rpo_blocks.push_back(std::move(b0));

    // B1: global `g` (`reg/v:SI 3 v1`) dies at insn 1 while defining single-block
    // local `p_cand` (`reg:SI 3 v1`); `$2 v0` is free across `p_cand`, so
    // `local_alloc` would assign `$2` to `p_cand` instead of `$3`, forcing
    // `SelectLocalDemotionWithModel` to evaluate demoting `p_cand` to raw `$3`.
    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.instructions = {
        "(set (mem:SI (symbol_ref:SI (\"g_sink\"))) (reg/v:SI 3 v1))",
        "(set (reg:SI 3 v1) (plus:SI (reg/v:SI 3 v1) (const_int 3))) "
        "(expr_list:REG_DEAD (reg/v:SI 3 v1) (nil))",
        "(set (mem:SI (symbol_ref:SI (\"cand_sink\"))) (reg:SI 3 v1))",
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 3 v1) (reg:SI 4 a0))) "
        "(expr_list:REG_DEAD (reg:SI 3 v1) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))",
        "(use (reg/i:SI 2 v0))",
    };
    cfg.rpo_blocks.push_back(std::move(b1));
    SyncAllBlocks(&cfg);
    return cfg;
  };

  // Positive 1 (earlier block `b_other = 0 < b = 1`): `$3 v1` is free during
  // `p_prev`'s live range in B0 -> demotion of `p_cand` to raw `$3 v1` is
  // rejected, keeping `p_cand` as a pseudo (`reg_renumber == 3`).
  const RtlControlFlowGraph pos =
      InvertAlterReg(build_cfg(/*occupy_v1_during_b0_local=*/false), o2_mips1, 72);
  auto pos_cand = ParsePatternAndNotes(pos.rpo_blocks[1].instructions[1]);
  ASSERT_TRUE(pos_cand.ok());
  ASSERT_TRUE(pos_cand->pattern.SetDest().IsPseudoReg()) << pos.FormatSummary();
  EXPECT_EQ(pos.sideband.reg_renumber.at(pos_cand->pattern.SetDest().RegNo()), 3)
      << pos.FormatSummary();

  // Negative 1: a distinct `reg:SI 3 v1` occupies `$3 v1` during `p_prev`'s
  // live range in B0 -> no catch-22 exists, so `SelectLocalDemotionWithModel`
  // safely demotes `p_cand` to raw hard register `$3 v1`.
  const RtlControlFlowGraph neg =
      InvertAlterReg(build_cfg(/*occupy_v1_during_b0_local=*/true), o2_mips1, 72);
  auto neg_cand = ParsePatternAndNotes(neg.rpo_blocks[1].instructions[1]);
  ASSERT_TRUE(neg_cand.ok());
  EXPECT_TRUE(neg_cand->pattern.SetDest().IsHardReg()) << neg.FormatSummary();
  EXPECT_EQ(neg_cand->pattern.SetDest().RegNo(), 3) << neg.FormatSummary();

  // Negative 2 (`global.c:796-802` conflict / no `REG_DEAD` edge): `p_prev`
  // stays live across `g`'s definition in B0, so `p_prev` conflicts with `g`
  // and `expand_preferences` cannot propagate `$3` -> demotion proceeds.
  const RtlControlFlowGraph neg_conflict = InvertAlterReg(
      build_cfg(/*occupy_v1_during_b0_local=*/false, /*p_prev_conflicts_with_g=*/true), o2_mips1,
      72);
  auto neg_conflict_cand = ParsePatternAndNotes(neg_conflict.rpo_blocks[1].instructions[1]);
  ASSERT_TRUE(neg_conflict_cand.ok());
  EXPECT_TRUE(neg_conflict_cand->pattern.SetDest().IsHardReg()) << neg_conflict.FormatSummary();
  EXPECT_EQ(neg_conflict_cand->pattern.SetDest().RegNo(), 3) << neg_conflict.FormatSummary();

  // Positive 2 (later block `b_other = 1 > b = 0`, `global.c:614-824`):
  // `p_cand` (`$3 v1`) in B0 feeds global `g` (`reg/v:SI 3 v1`), while LATER
  // block B1 has local `p_other` (`$2 v0`) with a non-conflicting `REG_DEAD`
  // edge to `g` and `$3 v1` free -> demoting `p_cand` in B0 is rejected.
  {
    RtlControlFlowGraph later_cfg;
    later_cfg.pass = RtlPassKind::kGreg;
    later_cfg.sideband.frame_pointer_needed = false;
    later_cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    later_cfg.sideband.basic_block_live_at_start[1] = {3, 4, 29, 31};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.instructions = {
        "(set (reg:SI 3 v1) (mem:SI (symbol_ref:SI (\"cand_init\"))))",
        "(set (mem:SI (symbol_ref:SI (\"cand_sink\"))) (reg:SI 3 v1))",
        "(set (reg/v:SI 3 v1) (plus:SI (reg:SI 3 v1) (const_int 3))) "
        "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
    };
    later_cfg.rpo_blocks.push_back(std::move(b0));

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.instructions = {
        "(set (mem:SI (symbol_ref:SI (\"g_sink\"))) (reg/v:SI 3 v1))",
        "(set (reg:SI 2 v0) (plus:SI (reg/v:SI 3 v1) (const_int 7))) "
        "(expr_list:REG_DEAD (reg/v:SI 3 v1) (nil))",
        "(set (mem:SI (symbol_ref:SI (\"v0_sink\"))) (reg:SI 2 v0))",
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 4 a0))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))",
        "(use (reg/i:SI 2 v0))",
    };
    later_cfg.rpo_blocks.push_back(std::move(b1));
    SyncAllBlocks(&later_cfg);

    const RtlControlFlowGraph res = InvertAlterReg(later_cfg, o2_mips1, 72);
    auto b0_cand = ParsePatternAndNotes(res.rpo_blocks[0].instructions[0]);
    ASSERT_TRUE(b0_cand.ok());
    ASSERT_TRUE(b0_cand->pattern.SetDest().IsPseudoReg()) << res.FormatSummary();
    EXPECT_EQ(res.sideband.reg_renumber.at(b0_cand->pattern.SetDest().RegNo()), 3)
        << res.FormatSummary();
  }

  // Negative 3 (`CallUsedRegSet(mips_cfg)`): `p_prev` on callee-saved `$16 s0`
  // crosses a `CALL_INSN` in B0 while global `g` and B1 local `p_cand` use
  // call-used `$24 t8` (`16 < 24`, same class `GR_REGS`, `$24` not syntactically
  // referenced in B0). Because `p_prev` crosses a call, `$24` is blocked by
  // `CallUsedRegSet` -> no catch-22 -> demotion of `p_cand` to raw `$24` proceeds.
  {
    RtlControlFlowGraph call_cfg;
    call_cfg.pass = RtlPassKind::kGreg;
    call_cfg.sideband.frame_pointer_needed = false;
    call_cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    call_cfg.sideband.basic_block_live_at_start[1] = {24, 4, 29, 31};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.instructions = {
        "(set (reg:SI 16 s0) (mem:SI (symbol_ref:SI (\"s0_init\"))))",
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"clobber_t8\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )",
        "(set (reg/v:SI 24 t8) (plus:SI (reg:SI 16 s0) (const_int 7))) "
        "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))",
    };
    call_cfg.rpo_blocks.push_back(std::move(b0));

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.instructions = {
        "(set (mem:SI (symbol_ref:SI (\"g_sink\"))) (reg/v:SI 24 t8))",
        "(set (reg:SI 24 t8) (plus:SI (reg/v:SI 24 t8) (const_int 3))) "
        "(expr_list:REG_DEAD (reg/v:SI 24 t8) (nil))",
        "(set (mem:SI (symbol_ref:SI (\"cand_sink\"))) (reg:SI 24 t8))",
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 24 t8) (reg:SI 4 a0))) "
        "(expr_list:REG_DEAD (reg:SI 24 t8) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))",
        "(use (reg/i:SI 2 v0))",
    };
    call_cfg.rpo_blocks.push_back(std::move(b1));
    SyncAllBlocks(&call_cfg);

    const RtlControlFlowGraph res = InvertAlterReg(call_cfg, o2_mips1, 72);
    auto b1_cand = ParsePatternAndNotes(res.rpo_blocks[1].instructions[1]);
    ASSERT_TRUE(b1_cand.ok());
    EXPECT_TRUE(b1_cand->pattern.SetDest().IsHardReg()) << res.FormatSummary();
    EXPECT_EQ(b1_cand->pattern.SetDest().RegNo(), 24) << res.FormatSummary();
  }
}

TEST_F(InvertAlterRegTest, CoalescesNonCallCrossingCalleeSavedWebAndTwoStepSched1PositiveAndNeg) {
  const CompilationProfile o2_mips1{2, {"-O2", "-mips1"}, {}};
  const CompilationProfile o2_mips2{2, {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}, {}};

  // 1. `CountNonCallCrossingCalleeSavedMismatches` (`global.c:find_reg`):
  //    In `B0 -> B1`, web 1 (`$16 s0`) crosses a call (`calls_crossed = 1`)
  //    and dies in `B0`, while disjoint global web 2 (`$16 s0`, live `B0 -> B1`)
  //    crosses NO call (`calls_crossed = 0`). With call-used regs free,
  //    `find_reg` cannot assign web 2 to `$16 s0` unless coalesced into web 1
  //    (positive). When web 2 uses call-used `$8 t0` instead, the two webs stay
  //    distinct (negative).
  auto run_cs_case = [&](bool web2_uses_s0) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.saved_gpr_regnos = {16, 31};
    cfg.sideband.basic_block_live_at_start[0] = {4, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {web2_uses_s0 ? 16 : 8, 29, 31};
    const std::string w2_reg = web2_uses_s0 ? "(reg:SI 16 s0)" : "(reg:SI 8 t0)";

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.instructions = {
        "(set (reg:SI 16 s0) (mem:SI (symbol_ref:SI (\"g_a\"))))",
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )",
        "(set (mem:SI (symbol_ref:SI (\"out0\"))) (reg:SI 16 s0)) "
        "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))",
        "(set " + w2_reg + " (mem:SI (symbol_ref:SI (\"g_b\"))))",
    };
    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.instructions = {
        "(set (reg/i:SI 2 v0) (plus:SI " + w2_reg +
            " (const_int 7))) "
            "(expr_list:REG_DEAD " +
            w2_reg + " (nil))",
        "(use (reg/i:SI 2 v0))",
    };
    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    SyncAllBlocks(&cfg);
    cfg.rpo_blocks[0].rtl_insns[1].has_explicit_call_fusage = true;
    return cfg;
  };
  {
    hooks_.ApplyCompilationProfile(o2_mips1);
    const RtlControlFlowGraph cfg = run_cs_case(/*web2_uses_s0=*/true);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_mips1, 72);
    auto pn0 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[0]);
    auto pn3 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[3]);
    ASSERT_TRUE(pn0.ok() && pn3.ok()) << lifted.FormatSummary();
    ASSERT_TRUE(pn0->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
    ASSERT_TRUE(pn3->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
    EXPECT_EQ(pn0->pattern.SetDest().RegNo(), pn3->pattern.SetDest().RegNo())
        << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
  {
    hooks_.ApplyCompilationProfile(o2_mips1);
    const RtlControlFlowGraph cfg = run_cs_case(/*web2_uses_s0=*/false);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_mips1, 72);
    auto pn0 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[0]);
    auto pn3 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[3]);
    ASSERT_TRUE(pn0.ok() && pn3.ok()) << lifted.FormatSummary();
    ASSERT_TRUE(pn0->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
    ASSERT_TRUE(pn3->pattern.SetDest().IsPseudoReg()) << lifted.FormatSummary();
    EXPECT_NE(pn0->pattern.SetDest().RegNo(), pn3->pattern.SetDest().RegNo())
        << lifted.FormatSummary();
  }

  // 2. `TryComposeTwoStepSched1Coalesce` (`sched.c:2469-2549`):
  //    `B0` contains TWO independent single-def `birthing_insn_p` conflicts
  //    (`$2 v0` before multi-set `$16 s0`, and `$17 s1` before multi-set
  //    `$18 s2`), each with a disjoint in-block same-hard-reg partner web.
  //    Coalescing either pair alone leaves `B0` unachievable under `kSched1`,
  //    so atomic 2-step composition coalesces BOTH pairs and passes live GCC
  //    `VerifyAlterRegRightInverse` (positive). When `v0_b` carries `REG_EQUIV`
  //    (`view->equiv_pseudos`), `v0_a` and `v0_b` are NOT coalesced (negative).
  auto run_dual_birthing_case = [&](bool block_v0b_with_reg_equiv) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 31};
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 7, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {16, 18, 29, 31};
    cfg.sideband.basic_block_live_at_start[2] = {16, 18, 29, 31};
    cfg.sideband.basic_block_live_at_start[3] = {16, 18, 29, 31};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {2, 1};
    b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 5 a1)))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 6 a2) (const_int 1)))");
    b0.AddPatternOnly("(set (mem/s:SI (symbol_ref:SI (\"sink_s0\"))) (reg:SI 16 s0))");
    b0.AddPatternOnly(
        "(set (mem/s:SI (symbol_ref:SI (\"sink_v0a\"))) (reg:SI 2 v0)) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    b0.AddPatternOnly(block_v0b_with_reg_equiv
                          ? "(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 11))) "
                            "(expr_list:REG_EQUIV (const_int 11) (nil))"
                          : "(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 11)))");
    b0.AddPatternOnly(
        "(set (mem/s:SI (symbol_ref:SI (\"sink_v0b\"))) (reg:SI 2 v0)) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    b0.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"barrier0\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly("(set (reg:SI 17 s1) (plus:SI (reg:SI 16 s0) (const_int 3)))");
    b0.AddPatternOnly("(set (reg:SI 18 s2) (plus:SI (reg:SI 16 s0) (const_int 5)))");
    b0.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"barrier1\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly(
        "(set (mem/s:SI (symbol_ref:SI (\"sink_s1a\"))) (reg:SI 17 s1)) "
        "(expr_list:REG_DEAD (reg:SI 17 s1) (nil))");
    b0.AddPatternOnly("(set (reg:SI 17 s1) (plus:SI (reg:SI 16 s0) (const_int 13)))");
    b0.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"barrier2\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly(
        "(set (mem/s:SI (symbol_ref:SI (\"sink_s1b\"))) (reg:SI 17 s1)) "
        "(expr_list:REG_DEAD (reg:SI 17 s1) (nil))");
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 16 s0) (const_int 0)) (label_ref L0) (pc)))");

    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    b1.successors = {3};
    b1.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (const_int 5)))");
    b1.AddPatternOnly("(set (reg:SI 18 s2) (plus:SI (reg:SI 18 s2) (const_int 7)))");
    b1.AddPatternOnly("(set (pc) (label_ref L1))");

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0};
    b2.successors = {3};
    b2.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (const_int 9)))");
    b2.AddPatternOnly("(set (reg:SI 18 s2) (plus:SI (reg:SI 18 s2) (const_int 11)))");

    RtlBasicBlock b3;
    b3.id = 3;
    b3.has_label = true;
    b3.predecessors = {1, 2};
    b3.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 18 s2))) "
        "(expr_list:REG_DEAD (reg:SI 16 s0) (expr_list:REG_DEAD (reg:SI 18 s2) (nil)))");
    b3.AddPatternOnly("(use (reg/i:SI 2 v0))");

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2), std::move(b3)};
    SyncAllBlocks(&cfg);
    cfg.rpo_blocks[0].rtl_insns[6].has_explicit_call_fusage = true;
    cfg.rpo_blocks[0].rtl_insns[9].has_explicit_call_fusage = true;
    cfg.rpo_blocks[0].rtl_insns[12].has_explicit_call_fusage = true;
    return cfg;
  };
  {
    hooks_.ApplyCompilationProfile(o2_mips2);
    const RtlControlFlowGraph cfg = run_dual_birthing_case(/*block_v0b_with_reg_equiv=*/false);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_mips2, 72);
    auto v0_a = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[0]);
    auto v0_b = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[4]);
    auto s1_a = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[7]);
    auto s1_b = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[11]);
    ASSERT_TRUE(v0_a.ok() && v0_b.ok() && s1_a.ok() && s1_b.ok()) << lifted.FormatSummary();
    ASSERT_TRUE(v0_a->pattern.SetDest().IsPseudoReg() && v0_b->pattern.SetDest().IsPseudoReg())
        << lifted.FormatSummary();
    ASSERT_TRUE(s1_a->pattern.SetDest().IsPseudoReg() && s1_b->pattern.SetDest().IsPseudoReg())
        << lifted.FormatSummary();
    EXPECT_EQ(v0_a->pattern.SetDest().RegNo(), v0_b->pattern.SetDest().RegNo())
        << lifted.FormatSummary();
    EXPECT_EQ(s1_a->pattern.SetDest().RegNo(), s1_b->pattern.SetDest().RegNo())
        << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
  {
    hooks_.ApplyCompilationProfile(o2_mips2);
    const RtlControlFlowGraph cfg = run_dual_birthing_case(/*block_v0b_with_reg_equiv=*/true);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o2_mips2, 72);
    auto v0_a = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[0]);
    auto v0_b = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[4]);
    ASSERT_TRUE(v0_a.ok() && v0_b.ok()) << lifted.FormatSummary();
    EXPECT_FALSE(v0_a->pattern.SetDest().IsPseudoReg() && v0_b->pattern.SetDest().IsPseudoReg() &&
                 v0_a->pattern.SetDest().RegNo() == v0_b->pattern.SetDest().RegNo())
        << lifted.FormatSummary();
    const RightInverseResult res = verifier_.VerifyAlterRegRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST_F(InvertAlterRegTest, ProtectsO1RegEquivBeforeDeadAndUnunusedDiLibcallClobberPseudos) {
  const CompilationProfile o1_mips2{1, {"-O1", "-mips2"}, {}};

  // 1. `HasRegEquivBeforeRegDeadOnDef` at `-O1` (`!runs_sched1`,
  //    `local-alloc.c:1019-1022`): when `b0[1]` (`3 v1`) steals `$2 v0` from
  //    `b0[2]` (`2 v0`) via `combine_regs` (`qty_phys_sugg`), placing
  //    `REG_EQUIV` before `REG_DEAD` on `b0[1]` keeps `b0[1]` lifted as a
  //    pseudo and demotes `b0[2]` (positive), whereas placing `REG_DEAD` before
  //    `REG_EQUIV` demotes `b0[1]` and keeps `b0[2]` lifted (negative).
  auto run_o1_equiv_tiebreak = [&](bool equiv_before_dead_on_v1) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.max_regno = 72;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Cal\"))) (const_int 0))) "
        "(clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly(equiv_before_dead_on_v1
                          ? "(set (reg:SI 3 v1) (plus:SI (reg:SI 2 v0) (const_int 1))) "
                            "(expr_list:REG_EQUIV (mem:SI (reg:SI 17 s1)) "
                            "(expr_list:REG_DEAD (reg:SI 2 v0) (nil)))"
                          : "(set (reg:SI 3 v1) (plus:SI (reg:SI 2 v0) (const_int 1))) "
                            "(expr_list:REG_DEAD (reg:SI 2 v0) "
                            "(expr_list:REG_EQUIV (mem:SI (reg:SI 17 s1)) (nil)))");
    b0.AddPatternOnly(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 16 s0) (const_int 7))) "
        "(expr_list:REG_EQUIV (mem:SI (plus:SI (reg:SI 17 s1) (const_int 4))) (nil))");
    b0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 17 s1) (const_int 4))) (reg:SI 2 v0)) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    b0.AddPatternOnly(
        "(set (mem:SI (reg:SI 17 s1)) (reg:SI 3 v1)) "
        "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");
    cfg.rpo_blocks = {std::move(b0)};
    SyncAllBlocks(&cfg);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o1_mips2, 72);
    auto def_v1 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[1]);
    auto def_v0 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[2]);
    ASSERT_TRUE(def_v1.ok() && def_v0.ok()) << lifted.FormatSummary();
    EXPECT_EQ(def_v1->pattern.SetDest().IsPseudoReg(), equiv_before_dead_on_v1)
        << "equiv_before_dead_on_v1=" << equiv_before_dead_on_v1 << "\n"
        << lifted.FormatSummary();
    EXPECT_EQ(def_v0->pattern.SetDest().IsHardReg(), equiv_before_dead_on_v1)
        << "equiv_before_dead_on_v1=" << equiv_before_dead_on_v1 << "\n"
        << lifted.FormatSummary();
  };
  run_o1_equiv_tiebreak(/*equiv_before_dead_on_v1=*/true);
  run_o1_equiv_tiebreak(/*equiv_before_dead_on_v1=*/false);

  // 2. `IsProtectedNoConflictLibcallPseudo` overlap-input protection
  //    (`flow.c:2103-2114`): even without explicit `REG_NO_CONFLICT` notes on
  //    subword writes inside a `(clobber (reg:DI hr)) (REG_LIBCALL)` block, an
  //    overlapping same-base-hard-reg `SI` input and `DI` output stay lifted
  //    together (`a0_pseudos >= 2`, positive), whereas a non-overlapping `SI`
  //    input (`4 a0`) into `(clobber (reg:DI 8 t0))` without `REG_NO_CONFLICT`
  //    is not protected by the overlap rule (negative).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 4 a0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                "(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1)))",
                "(clobber (reg:DI 4 a0)) (insn_list:REG_LIBCALL (nil))",
                "(set (subreg:SI (reg:DI 4 a0) 1) (reg:SI 4 a0))",
                "(set (subreg:SI (reg:DI 4 a0) 0) (ashiftrt:SI (reg:SI 4 a0) (const_int 31))) "
                "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                "(set (reg:DI 4 a0) (reg:DI 4 a0)) "
                "(insn_list:REG_RETVAL "
                "(expr_list:REG_EQUAL (sign_extend:DI (reg:SI 4 a0)) (nil)))",
                "(set (mem:DI (reg:SI 6 a2)) (reg:DI 4 a0)) "
                "(expr_list:REG_DEAD (reg:SI 6 a2) (expr_list:REG_DEAD (reg:DI 4 a0) (nil)))",
                "(set (reg/i:SI 2 v0) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                "(use (reg/i:SI 2 v0))",
            },
    });
    SyncAllBlocks(&cfg);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o1_mips2, 72);
    int a0_pseudos = 0;
    for (const auto& [p, hr] : lifted.sideband.reg_renumber) {
      if (p >= 72 && hr == 4) {
        ++a0_pseudos;
      }
    }
    EXPECT_GE(a0_pseudos, 2) << lifted.FormatSummary();
  }
  {
    // Negative: when the `SI` input is on a non-overlapping hard reg (`8 t0`
    // instead of `4 a0`) without `REG_NO_CONFLICT`, `overlap_input` does not
    // protect `8 t0`, so `SelectLocalDemotionWithModel` demotes `8 t0` when
    // `local_alloc` would otherwise assign it `$2 v0`.
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 8 t0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                "(clobber (reg:DI 4 a0)) (insn_list:REG_LIBCALL (nil))",
                "(set (subreg:SI (reg:DI 4 a0) 1) (reg:SI 8 t0))",
                "(set (subreg:SI (reg:DI 4 a0) 0) (ashiftrt:SI (reg:SI 8 t0) (const_int 31))) "
                "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))",
                "(set (reg:DI 4 a0) (reg:DI 4 a0)) "
                "(insn_list:REG_RETVAL "
                "(expr_list:REG_EQUAL (sign_extend:DI (reg:SI 8 t0)) (nil)))",
                "(set (mem:DI (reg:SI 6 a2)) (reg:DI 4 a0)) "
                "(expr_list:REG_DEAD (reg:SI 6 a2) (expr_list:REG_DEAD (reg:DI 4 a0) (nil)))",
                "(set (reg/i:SI 2 v0) (const_int 0))",
                "(use (reg/i:SI 2 v0))",
            },
    });
    SyncAllBlocks(&cfg);
    const RtlControlFlowGraph lifted = InvertAlterReg(cfg, o1_mips2, 72);
    auto def_t0 = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[0]);
    ASSERT_TRUE(def_t0.ok()) << lifted.FormatSummary();
    EXPECT_TRUE(def_t0->pattern.SetDest().IsHardReg()) << lifted.FormatSummary();
  }
}

INSTANTIATE_TEST_SUITE_P(All4172Cases, InvertAlterRegCorpusTest,
                         ::testing::ValuesIn(GetSharedRoundTripTestCases()),
                         [](const ::testing::TestParamInfo<RoundTripTestCase>& info) {
                           return info.param.test_name;
                         });

}  // namespace
}  // namespace rom_nom_nom::lifter
