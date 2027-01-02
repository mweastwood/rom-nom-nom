#include "lifter/pipeline_search.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/strings/str_cat.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "gtest/gtest.h"

namespace rom_nom_nom::lifter {
namespace {

RtlControlFlowGraph MakeTaggedCfg(size_t num_blocks, const std::vector<size_t>& block_tags,
                                  RtlPassKind pass = RtlPassKind::kDbr) {
  RtlControlFlowGraph cfg;
  cfg.pass = pass;
  cfg.rpo_blocks.resize(num_blocks);
  for (size_t b = 0; b < num_blocks; ++b) {
    cfg.rpo_blocks[b].id = static_cast<uint32_t>(b);
    const size_t tag = (b < block_tags.size()) ? block_tags[b] : 0;
    cfg.rpo_blocks[b].AddPatternOnly(absl::StrCat("(set (reg:SI 2 v0) (const_int ", tag, "))"));
  }
  return cfg;
}

size_t ReadBlockTag(const RtlControlFlowGraph& cfg, size_t block_idx) {
  if (block_idx >= cfg.rpo_blocks.size() || cfg.rpo_blocks[block_idx].instructions.empty()) {
    return 0;
  }
  const auto parsed = RtlExpr::Parse(cfg.rpo_blocks[block_idx].instructions[0]);
  if (!parsed.ok() || !parsed->IsSet() || !parsed->SetSrc().IsConstInt()) {
    return 0;
  }
  return static_cast<size_t>(parsed->SetSrc().int_val);
}

std::unique_ptr<PipelineStageAdapter> MakePassthroughStage(PipelineStage stage, RtlPassKind pass) {
  return MakePipelineStageAdapter(
      stage, [pass](const RtlControlFlowGraph& in, const StageAssignments& /*assignments*/) {
        StageStepOutput out;
        out.ok = true;
        out.cfg = in;
        out.cfg.pass = pass;
        return out;
      });
}

TEST(PipelineSearchTest, ChoiceScopeOverlapsAndPipelineStageNames) {
  ChoiceScope s1;
  s1.block_indices = {1, 3};
  s1.hard_regs = {16};
  s1.pseudo_regs = {72};

  ConflictWitness w_block;
  w_block.blamed_blocks = {3};
  EXPECT_TRUE(s1.Overlaps(w_block));

  ConflictWitness w_hr;
  w_hr.blamed_hard_regs = {16};
  EXPECT_TRUE(s1.Overlaps(w_hr));

  ConflictWitness w_pseudo;
  w_pseudo.blamed_pseudos = {72};
  EXPECT_TRUE(s1.Overlaps(w_pseudo));

  ConflictWitness w_disjoint;
  w_disjoint.blamed_blocks = {0, 2};
  w_disjoint.blamed_hard_regs = {17};
  w_disjoint.blamed_pseudos = {73};
  EXPECT_FALSE(s1.Overlaps(w_disjoint));

  w_disjoint.is_global_conflict = true;
  EXPECT_TRUE(s1.Overlaps(w_disjoint));

  ChoiceScope s2;
  s2.block_indices = {2, 4};
  EXPECT_FALSE(s1.OverlapsScope(s2));
  s2.hard_regs = {16};
  EXPECT_TRUE(s1.OverlapsScope(s2));

  EXPECT_EQ(PipelineStageName(PipelineStage::kStage0FinalAndGas), "Stage0FinalAndGas");
  EXPECT_EQ(PipelineStageName(PipelineStage::kStage6Sched1PreAlloc), "Stage6Sched1PreAlloc");
  EXPECT_EQ(PipelineStageName(PipelineStage::kStage7Combine), "Stage7Combine");
  EXPECT_EQ(PipelineStageName(PipelineStage::kStage13Expand), "Stage13Expand");
}

TEST(PipelineSearchTest, FastPathZeroBacktracksAndExactPerStageEvals) {
  auto stage0 = MakeSingleCandidateStage0Adapter([](const Stage0FunctionInput& /*in*/) {
    return MakeTaggedCfg(2, {10, 20}, RtlPassKind::kDbr);
  });
  std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
  stages.push_back(MakeSingleCandidateStageAdapter(PipelineStage::kStage1DbrSchedule,
                                                   [](const RtlControlFlowGraph& in) {
                                                     RtlControlFlowGraph out = in;
                                                     out.pass = RtlPassKind::kJump2;
                                                     return out;
                                                   }));
  stages.push_back(MakeSingleCandidateStageAdapter(PipelineStage::kStage2Jump2CrossJump,
                                                   [](const RtlControlFlowGraph& in) {
                                                     RtlControlFlowGraph out = in;
                                                     out.pass = RtlPassKind::kSched2;
                                                     return out;
                                                   }));
  stages.push_back(MakeSingleCandidateStageAdapter(PipelineStage::kStage3Sched2PostReload,
                                                   [](const RtlControlFlowGraph& in) {
                                                     RtlControlFlowGraph out = in;
                                                     out.pass = RtlPassKind::kGreg;
                                                     return out;
                                                   }));

  PipelineSolver solver(std::move(stage0), std::move(stages));
  const PipelineSearchResult res = solver.SolveFromStage0(Stage0FunctionInput{});
  ASSERT_TRUE(res.ok);
  EXPECT_EQ(res.stats.backtracks, 0u);
  EXPECT_EQ(res.stats.stage_evals, 4u);
  EXPECT_EQ(res.stats.nogood_prunes, 0u);
  EXPECT_EQ(res.stats.per_stage_evals.at(PipelineStage::kStage0FinalAndGas), 1u);
  EXPECT_EQ(res.stats.per_stage_evals.at(PipelineStage::kStage1DbrSchedule), 1u);
  EXPECT_EQ(res.stats.per_stage_evals.at(PipelineStage::kStage2Jump2CrossJump), 1u);
  EXPECT_EQ(res.stats.per_stage_evals.at(PipelineStage::kStage3Sched2PostReload), 1u);
  EXPECT_EQ(res.final_cfg.pass, RtlPassKind::kGreg);
  EXPECT_EQ(res.stage_cfgs.size(), 4u);

  // `SolveFromCfg` skips Stage 0 and runs stages 1..3 cleanly.
  const PipelineSearchResult cfg_res =
      solver.SolveFromCfg(MakeTaggedCfg(2, {10, 20}, RtlPassKind::kDbr));
  ASSERT_TRUE(cfg_res.ok);
  EXPECT_EQ(cfg_res.stats.stage_evals, 3u);
  EXPECT_EQ(cfg_res.stats.backtracks, 0u);

  // Empty CFG-only solver is a clean passthrough; missing Stage 0 returns failure.
  PipelineSolver empty_solver({});
  const PipelineSearchResult empty_cfg_res =
      empty_solver.SolveFromCfg(MakeTaggedCfg(1, {7}, RtlPassKind::kGreg));
  EXPECT_TRUE(empty_cfg_res.ok);
  EXPECT_EQ(empty_cfg_res.stats.stage_evals, 0u);
  const PipelineSearchResult missing_s0 = empty_solver.SolveFromStage0(Stage0FunctionInput{});
  EXPECT_FALSE(missing_s0.ok);
  EXPECT_EQ(missing_s0.last_conflict.failing_stage, PipelineStage::kStage0FinalAndGas);
}

TEST(PipelineSearchTest, PrefixCachingDoesNotReEvaluateEarlierStages) {
  auto stage0 = MakeSingleCandidateStage0Adapter([](const Stage0FunctionInput& /*in*/) {
    return MakeTaggedCfg(2, {0, 0}, RtlPassKind::kDbr);
  });

  std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
  stages.push_back(MakePassthroughStage(PipelineStage::kStage1DbrSchedule, RtlPassKind::kJump2));
  stages.push_back(
      MakePassthroughStage(PipelineStage::kStage2Jump2CrossJump, RtlPassKind::kSched2));

  // Stage 3 exposes a 3-alternative choice on block 1; Stage 4 requires alt == 2.
  stages.push_back(MakePipelineStageAdapter(
      PipelineStage::kStage3Sched2PostReload,
      [](const RtlControlFlowGraph& in, const StageAssignments& assignments) {
        const size_t alt = LookupChoiceAssignment(assignments, /*choice_id=*/10);
        StageStepOutput out;
        out.ok = true;
        out.cfg = MakeTaggedCfg(in.BlockCount(), {0, alt}, RtlPassKind::kGreg);
        ChoicePoint cp;
        cp.stage = PipelineStage::kStage3Sched2PostReload;
        cp.choice_id = 10;
        cp.scope.block_indices = {1};
        cp.num_alternatives = 3;
        cp.debug_label = "sched2_b1";
        out.choice_points.push_back(std::move(cp));
        return out;
      }));

  stages.push_back(MakePipelineStageAdapter(
      PipelineStage::kStage4GregReload,
      [](const RtlControlFlowGraph& in, const StageAssignments& /*assignments*/) {
        StageStepOutput out;
        if (ReadBlockTag(in, 1) != 2) {
          out.ok = false;
          out.conflict.failing_stage = PipelineStage::kStage4GregReload;
          out.conflict.blamed_blocks = {1};
          out.conflict.reason = "reload rejected block 1 schedule";
          return out;
        }
        out.ok = true;
        out.cfg = in;
        out.cfg.pass = RtlPassKind::kLreg;
        return out;
      }));

  PipelineSolver solver(std::move(stage0), std::move(stages));
  const PipelineSearchResult res = solver.SolveFromStage0(Stage0FunctionInput{});
  ASSERT_TRUE(res.ok);
  EXPECT_EQ(res.stats.backtracks, 2u);
  // Stages 0, 1, 2 ran ONCE thanks to prefix caching; Stages 3 and 4 ran 3 times.
  EXPECT_EQ(res.stats.per_stage_evals.at(PipelineStage::kStage0FinalAndGas), 1u);
  EXPECT_EQ(res.stats.per_stage_evals.at(PipelineStage::kStage1DbrSchedule), 1u);
  EXPECT_EQ(res.stats.per_stage_evals.at(PipelineStage::kStage2Jump2CrossJump), 1u);
  EXPECT_EQ(res.stats.per_stage_evals.at(PipelineStage::kStage3Sched2PostReload), 3u);
  EXPECT_EQ(res.stats.per_stage_evals.at(PipelineStage::kStage4GregReload), 3u);
  EXPECT_EQ(res.stats.stage_evals, 9u);
  EXPECT_EQ(res.chosen_assignments.at(PipelineStage::kStage3Sched2PostReload).at(10), 2u);
}

TEST(PipelineSearchTest, FactoredTenBlockThreeAltsSolvesInLinearBacktracks) {
  auto run_factored_case = [](bool check_b7_first) {
    auto stage0 = MakeStage0Adapter(
        [](const Stage0FunctionInput& /*in*/, const StageAssignments& assignments) {
          std::vector<size_t> tags(10, 0);
          StageStepOutput out;
          out.ok = true;
          for (size_t b = 0; b < 10; ++b) {
            tags[b] = LookupChoiceAssignment(assignments, b);
            ChoicePoint cp;
            cp.stage = PipelineStage::kStage0FinalAndGas;
            cp.choice_id = b;
            cp.scope.block_indices = {b};
            cp.num_alternatives = 3;
            cp.debug_label = absl::StrCat("b", b, "_choice");
            out.choice_points.push_back(std::move(cp));
          }
          out.cfg = MakeTaggedCfg(10, tags, RtlPassKind::kDbr);
          return out;
        });

    std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
    stages.push_back(MakePassthroughStage(PipelineStage::kStage1DbrSchedule, RtlPassKind::kJump2));
    stages.push_back(
        MakePassthroughStage(PipelineStage::kStage2Jump2CrossJump, RtlPassKind::kSched2));
    stages.push_back(
        MakePassthroughStage(PipelineStage::kStage3Sched2PostReload, RtlPassKind::kGreg));
    stages.push_back(MakePassthroughStage(PipelineStage::kStage4GregReload, RtlPassKind::kLreg));
    stages.push_back(
        MakePassthroughStage(PipelineStage::kStage5LregLocalAlloc, RtlPassKind::kSched));
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage6Sched1PreAlloc,
        [check_b7_first](const RtlControlFlowGraph& in, const StageAssignments& /*assignments*/) {
          StageStepOutput out;
          auto check_b2 = [&]() -> bool {
            if (ReadBlockTag(in, 2) != 2) {
              out.ok = false;
              out.conflict.blamed_blocks = {2};
              out.conflict.reason = "block 2 needs alt 2";
              return false;
            }
            return true;
          };
          auto check_b7 = [&]() -> bool {
            if (ReadBlockTag(in, 7) != 1) {
              out.ok = false;
              out.conflict.blamed_blocks = {7};
              out.conflict.reason = "block 7 needs alt 1";
              return false;
            }
            return true;
          };
          const bool ok = check_b7_first ? (check_b7() && check_b2()) : (check_b2() && check_b7());
          if (!ok) {
            return out;
          }
          out.ok = true;
          out.cfg = in;
          out.cfg.pass = RtlPassKind::kCombine;
          return out;
        }));

    PipelineSolver solver(std::move(stage0), std::move(stages));
    return solver.SolveFromStage0(Stage0FunctionInput{});
  };

  // Both orders solve 3^10 = 59,049 combinations in 3 backtracks (`<= 4`),
  // preserving disjoint-block solutions regardless of `choice_id` ordering.
  for (bool check_b7_first : {false, true}) {
    const PipelineSearchResult res = run_factored_case(check_b7_first);
    ASSERT_TRUE(res.ok) << "check_b7_first=" << check_b7_first;
    EXPECT_LE(res.stats.backtracks, 4u);
    EXPECT_EQ(res.stats.backtracks, 3u);
    const StageAssignments& s0_assign =
        res.chosen_assignments.at(PipelineStage::kStage0FinalAndGas);
    EXPECT_EQ(LookupChoiceAssignment(s0_assign, 2), 2u);
    EXPECT_EQ(LookupChoiceAssignment(s0_assign, 7), 1u);
    EXPECT_EQ(s0_assign.size(), 2u);
  }
}

TEST(PipelineSearchTest, CrossStageBackjumpSkipsUnrelatedIntermediateStage) {
  auto stage0 =
      MakeStage0Adapter([](const Stage0FunctionInput& /*in*/, const StageAssignments& assignments) {
        const size_t alt = LookupChoiceAssignment(assignments, /*choice_id=*/3);
        StageStepOutput out;
        out.ok = true;
        out.cfg = MakeTaggedCfg(4, {0, 0, 0, alt}, RtlPassKind::kDbr);
        ChoicePoint cp;
        cp.stage = PipelineStage::kStage0FinalAndGas;
        cp.choice_id = 3;
        cp.scope.block_indices = {3};
        cp.scope.hard_regs = {21};  // `$s5`
        cp.num_alternatives = 2;
        out.choice_points.push_back(std::move(cp));
        return out;
      });

  size_t stage4_nonzero_alt_calls = 0;
  std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
  stages.push_back(MakePassthroughStage(PipelineStage::kStage1DbrSchedule, RtlPassKind::kJump2));
  stages.push_back(
      MakePassthroughStage(PipelineStage::kStage2Jump2CrossJump, RtlPassKind::kSched2));
  stages.push_back(
      MakePassthroughStage(PipelineStage::kStage3Sched2PostReload, RtlPassKind::kGreg));
  stages.push_back(MakePipelineStageAdapter(
      PipelineStage::kStage4GregReload,
      [&stage4_nonzero_alt_calls](const RtlControlFlowGraph& in,
                                  const StageAssignments& assignments) {
        const size_t alt = LookupChoiceAssignment(assignments, /*choice_id=*/0);
        if (alt != 0) {
          ++stage4_nonzero_alt_calls;
        }
        StageStepOutput out;
        out.ok = true;
        out.cfg = in;
        out.cfg.pass = RtlPassKind::kLreg;
        ChoicePoint cp;
        cp.stage = PipelineStage::kStage4GregReload;
        cp.choice_id = 0;
        cp.scope.block_indices = {0};
        cp.num_alternatives = 4;
        out.choice_points.push_back(std::move(cp));
        return out;
      }));
  stages.push_back(MakePassthroughStage(PipelineStage::kStage5LregLocalAlloc, RtlPassKind::kSched));
  stages.push_back(MakePipelineStageAdapter(
      PipelineStage::kStage6Sched1PreAlloc,
      [](const RtlControlFlowGraph& in, const StageAssignments& /*assignments*/) {
        StageStepOutput out;
        if (ReadBlockTag(in, 3) != 1) {
          out.ok = false;
          out.conflict.blamed_blocks = {3};
          out.conflict.blamed_hard_regs = {21};
          out.conflict.reason = "sched1 conflict on B3/$s5";
          return out;
        }
        out.ok = true;
        out.cfg = in;
        out.cfg.pass = RtlPassKind::kCombine;
        return out;
      }));

  PipelineSolver solver(std::move(stage0), std::move(stages));
  const PipelineSearchResult res = solver.SolveFromStage0(Stage0FunctionInput{});
  ASSERT_TRUE(res.ok);
  EXPECT_EQ(res.stats.backtracks, 1u);
  EXPECT_EQ(stage4_nonzero_alt_calls, 0u);
  EXPECT_EQ(res.chosen_assignments.at(PipelineStage::kStage0FinalAndGas).at(3), 1u);
  EXPECT_TRUE(res.chosen_assignments.at(PipelineStage::kStage4GregReload).empty());
}

TEST(PipelineSearchTest, RegisterScopedAndPseudoScopedBackjump) {
  // Hard-reg-only conflict (`blamed_hard_regs={21}`, empty `blamed_blocks`).
  {
    std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage3Sched2PostReload,
        [](const RtlControlFlowGraph& /*in*/, const StageAssignments& assignments) {
          StageStepOutput out;
          out.ok = true;
          out.cfg = MakeTaggedCfg(
              2,
              {LookupChoiceAssignment(assignments, 100), LookupChoiceAssignment(assignments, 200)},
              RtlPassKind::kGreg);
          ChoicePoint c_s0;
          c_s0.stage = PipelineStage::kStage3Sched2PostReload;
          c_s0.choice_id = 100;
          c_s0.scope.hard_regs = {16};
          c_s0.num_alternatives = 3;
          ChoicePoint c_s5;
          c_s5.stage = PipelineStage::kStage3Sched2PostReload;
          c_s5.choice_id = 200;
          c_s5.scope.hard_regs = {21};
          c_s5.num_alternatives = 3;
          out.choice_points.push_back(std::move(c_s0));
          out.choice_points.push_back(std::move(c_s5));
          return out;
        }));
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage4GregReload,
        [](const RtlControlFlowGraph& in, const StageAssignments& /*assignments*/) {
          StageStepOutput out;
          if (ReadBlockTag(in, 1) != 2) {
            out.ok = false;
            out.conflict.blamed_hard_regs = {21};
            out.conflict.reason = "hard reg $s5 (21) interference";
            return out;
          }
          out.ok = true;
          out.cfg = in;
          out.cfg.pass = RtlPassKind::kLreg;
          return out;
        }));

    PipelineSolver solver(std::move(stages));
    const PipelineSearchResult res =
        solver.SolveFromCfg(MakeTaggedCfg(2, {0, 0}, RtlPassKind::kSched2));
    ASSERT_TRUE(res.ok);
    EXPECT_EQ(res.stats.backtracks, 2u);
    const auto& s3 = res.chosen_assignments.at(PipelineStage::kStage3Sched2PostReload);
    EXPECT_EQ(LookupChoiceAssignment(s3, 100), 0u);
    EXPECT_EQ(LookupChoiceAssignment(s3, 200), 2u);
  }

  // Pseudo-only conflict (`blamed_pseudos={84}`, empty `blamed_blocks`/`blamed_hard_regs`).
  {
    std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage4GregReload,
        [](const RtlControlFlowGraph& /*in*/, const StageAssignments& assignments) {
          StageStepOutput out;
          out.ok = true;
          out.cfg = MakeTaggedCfg(
              2, {LookupChoiceAssignment(assignments, 1), LookupChoiceAssignment(assignments, 2)},
              RtlPassKind::kLreg);
          ChoicePoint cp1;
          cp1.stage = PipelineStage::kStage4GregReload;
          cp1.choice_id = 1;
          cp1.scope.pseudo_regs = {84};
          cp1.num_alternatives = 2;
          ChoicePoint cp2;
          cp2.stage = PipelineStage::kStage4GregReload;
          cp2.choice_id = 2;
          cp2.scope.pseudo_regs = {91};
          cp2.num_alternatives = 4;
          out.choice_points.push_back(std::move(cp1));
          out.choice_points.push_back(std::move(cp2));
          return out;
        }));
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage5LregLocalAlloc,
        [](const RtlControlFlowGraph& in, const StageAssignments& /*assignments*/) {
          StageStepOutput out;
          if (ReadBlockTag(in, 0) != 1) {
            out.ok = false;
            out.conflict.blamed_pseudos = {84};
            out.conflict.reason = "pseudo 84 allocation conflict";
            return out;
          }
          out.ok = true;
          out.cfg = in;
          out.cfg.pass = RtlPassKind::kSched;
          return out;
        }));

    PipelineSolver solver(std::move(stages));
    const PipelineSearchResult res =
        solver.SolveFromCfg(MakeTaggedCfg(2, {0, 0}, RtlPassKind::kGreg));
    ASSERT_TRUE(res.ok);
    EXPECT_EQ(res.stats.backtracks, 1u);
    const auto& s4 = res.chosen_assignments.at(PipelineStage::kStage4GregReload);
    EXPECT_EQ(LookupChoiceAssignment(s4, 1), 1u);
    EXPECT_EQ(LookupChoiceAssignment(s4, 2), 0u);
  }
}

TEST(PipelineSearchTest, DependencyDirectedWideningResolvesTransitiveScopeChain) {
  // Stage 0: choice X on `{B1}` (2 alts).
  // Stage 2: choice Y on `{B1, B2}` (2 alts).
  // Stage 4: unrelated choice Z on `{B9}` (3 alts).
  // Stage 6: blames `{B2}` unless `X == 1 && Y == 0`.
  // Direct set for `{B2}` is `{Y}`. After `Y=0` and `Y=1` fail, transitive
  // widening across overlapping `{B1}` advances `X: 0 -> 1`, resets `Y -> 0`,
  // and solves without ever touching unrelated `Z`.
  size_t z_nonzero = 0;
  std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
  stages.push_back(MakePipelineStageAdapter(
      PipelineStage::kStage1DbrSchedule,
      [](const RtlControlFlowGraph& /*in*/, const StageAssignments& assignments) {
        const size_t x = LookupChoiceAssignment(assignments, 10);
        StageStepOutput out;
        out.ok = true;
        out.cfg = MakeTaggedCfg(3, {x, 0, 0}, RtlPassKind::kJump2);
        ChoicePoint cp;
        cp.stage = PipelineStage::kStage1DbrSchedule;
        cp.choice_id = 10;
        cp.scope.block_indices = {1};
        cp.num_alternatives = 2;
        out.choice_points.push_back(std::move(cp));
        return out;
      }));
  stages.push_back(MakePipelineStageAdapter(
      PipelineStage::kStage2Jump2CrossJump,
      [](const RtlControlFlowGraph& in, const StageAssignments& assignments) {
        const size_t x = ReadBlockTag(in, 0);
        const size_t y = LookupChoiceAssignment(assignments, 20);
        StageStepOutput out;
        out.ok = true;
        out.cfg = MakeTaggedCfg(3, {x, y, 0}, RtlPassKind::kSched2);
        ChoicePoint cp;
        cp.stage = PipelineStage::kStage2Jump2CrossJump;
        cp.choice_id = 20;
        cp.scope.block_indices = {1, 2};
        cp.num_alternatives = 2;
        out.choice_points.push_back(std::move(cp));
        return out;
      }));
  stages.push_back(MakePipelineStageAdapter(
      PipelineStage::kStage4GregReload,
      [&z_nonzero](const RtlControlFlowGraph& in, const StageAssignments& assignments) {
        const size_t z = LookupChoiceAssignment(assignments, 99);
        if (z != 0) {
          ++z_nonzero;
        }
        StageStepOutput out;
        out.ok = true;
        out.cfg = in;
        out.cfg.pass = RtlPassKind::kLreg;
        ChoicePoint cp;
        cp.stage = PipelineStage::kStage4GregReload;
        cp.choice_id = 99;
        cp.scope.block_indices = {9};
        cp.num_alternatives = 3;
        out.choice_points.push_back(std::move(cp));
        return out;
      }));
  stages.push_back(MakePipelineStageAdapter(
      PipelineStage::kStage6Sched1PreAlloc,
      [](const RtlControlFlowGraph& in, const StageAssignments& /*assignments*/) {
        const size_t x = ReadBlockTag(in, 0);
        const size_t y = ReadBlockTag(in, 1);
        StageStepOutput out;
        if (!(x == 1 && y == 0)) {
          out.ok = false;
          out.conflict.blamed_blocks = {2};
          out.conflict.reason = "B2 requires X=1 and Y=0";
          return out;
        }
        out.ok = true;
        out.cfg = in;
        out.cfg.pass = RtlPassKind::kCombine;
        return out;
      }));

  PipelineSolver solver(std::move(stages));
  const PipelineSearchResult res =
      solver.SolveFromCfg(MakeTaggedCfg(3, {0, 0, 0}, RtlPassKind::kDbr));
  ASSERT_TRUE(res.ok);
  EXPECT_EQ(z_nonzero, 0u);
  EXPECT_EQ(res.stats.backtracks, 2u);
  EXPECT_EQ(res.chosen_assignments.at(PipelineStage::kStage1DbrSchedule).at(10), 1u);
  EXPECT_TRUE(res.chosen_assignments.at(PipelineStage::kStage2Jump2CrossJump).empty());
}

TEST(PipelineSearchTest, NogoodPruningSkipsKnownFailingCombinations) {
  // Stage 0 has choices A (`cid=0`, `{B0}`, 2 alts) and B (`cid=1`, `{B1}`, 3 alts).
  // Stage 2 first rejects `B == 0` and `B == 1` blaming `{B1}` (learning unary
  // nogoods `B=0` and `B=1`), then rejects `(A == 0, B == 2)` blaming `{B0, B1}`.
  // Advancing `A: 0 -> 1` resets `B`, and nogoods immediately prune `B=0` and
  // `B=1`, jumping straight to `(A=1, B=2)` without re-evaluating them.
  absl::btree_set<std::pair<size_t, size_t>> evaluated_pairs;
  auto stage0 =
      MakeStage0Adapter([](const Stage0FunctionInput& /*in*/, const StageAssignments& assignments) {
        const size_t a = LookupChoiceAssignment(assignments, 0);
        const size_t b = LookupChoiceAssignment(assignments, 1);
        StageStepOutput out;
        out.ok = true;
        out.cfg = MakeTaggedCfg(2, {a, b}, RtlPassKind::kDbr);
        ChoicePoint cp_a;
        cp_a.stage = PipelineStage::kStage0FinalAndGas;
        cp_a.choice_id = 0;
        cp_a.scope.block_indices = {0};
        cp_a.num_alternatives = 2;
        ChoicePoint cp_b;
        cp_b.stage = PipelineStage::kStage0FinalAndGas;
        cp_b.choice_id = 1;
        cp_b.scope.block_indices = {1};
        cp_b.num_alternatives = 3;
        out.choice_points.push_back(std::move(cp_a));
        out.choice_points.push_back(std::move(cp_b));
        return out;
      });
  std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
  stages.push_back(MakePipelineStageAdapter(
      PipelineStage::kStage2Jump2CrossJump,
      [&evaluated_pairs](const RtlControlFlowGraph& in, const StageAssignments& /*assignments*/) {
        const size_t a = ReadBlockTag(in, 0);
        const size_t b = ReadBlockTag(in, 1);
        evaluated_pairs.insert({a, b});
        StageStepOutput out;
        if (b < 2) {
          out.ok = false;
          out.conflict.blamed_blocks = {1};
          out.conflict.reason = "B1 requires alt 2";
          return out;
        }
        if (a == 0) {
          out.ok = false;
          out.conflict.blamed_blocks = {0, 1};
          out.conflict.reason = "joint B0/B1 conflict when A==0";
          return out;
        }
        out.ok = true;
        out.cfg = in;
        out.cfg.pass = RtlPassKind::kSched2;
        return out;
      }));

  PipelineSolver solver(std::move(stage0), std::move(stages));
  const PipelineSearchResult res = solver.SolveFromStage0(Stage0FunctionInput{});
  ASSERT_TRUE(res.ok);
  EXPECT_GE(res.stats.nogood_prunes, 2u);
  EXPECT_FALSE(evaluated_pairs.contains({1, 0}));
  EXPECT_FALSE(evaluated_pairs.contains({1, 1}));
  EXPECT_TRUE(evaluated_pairs.contains({1, 2}));
  EXPECT_EQ(res.stats.backtracks, 3u);
}

TEST(PipelineSearchTest, CrossStageNogoodPruningAndHistoricalScopeWidening) {
  // Part 1: Cross-stage nogood pruning after upstream backjump.
  // Stage 0 has A (`{B0}`, 2 alts), Stage 2 has B (`{B1}`, 3 alts).
  // Stage 4 rejects `B < 2` blaming `{B1}`, then rejects `A == 0` blaming `{B0}`.
  // After backjumping to Stage 0 (`A: 0 -> 1`) and clearing Stage 2, Stage 2's
  // previously learned nogoods `{B=0}` and `{B=1}` prune `B=0` and `B=1` before
  // Stage 4 is ever called on `(A=1, B=0)` or `(A=1, B=1)`.
  {
    absl::btree_set<std::pair<size_t, size_t>> stage4_seen;
    auto stage0 = MakeStage0Adapter([](const Stage0FunctionInput& /*in*/,
                                       const StageAssignments& assignments) {
      StageStepOutput out;
      out.ok = true;
      out.cfg = MakeTaggedCfg(2, {LookupChoiceAssignment(assignments, 0), 0}, RtlPassKind::kDbr);
      ChoicePoint cp;
      cp.stage = PipelineStage::kStage0FinalAndGas;
      cp.choice_id = 0;
      cp.scope.block_indices = {0};
      cp.num_alternatives = 2;
      out.choice_points.push_back(std::move(cp));
      return out;
    });
    std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage2Jump2CrossJump,
        [](const RtlControlFlowGraph& in, const StageAssignments& assignments) {
          StageStepOutput out;
          out.ok = true;
          out.cfg = MakeTaggedCfg(2, {ReadBlockTag(in, 0), LookupChoiceAssignment(assignments, 0)},
                                  RtlPassKind::kSched2);
          ChoicePoint cp;
          cp.stage = PipelineStage::kStage2Jump2CrossJump;
          cp.choice_id = 0;
          cp.scope.block_indices = {1};
          cp.num_alternatives = 3;
          out.choice_points.push_back(std::move(cp));
          return out;
        }));
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage4GregReload,
        [&stage4_seen](const RtlControlFlowGraph& in, const StageAssignments& /*assignments*/) {
          const size_t a = ReadBlockTag(in, 0);
          const size_t b = ReadBlockTag(in, 1);
          stage4_seen.insert({a, b});
          StageStepOutput out;
          if (b < 2) {
            out.ok = false;
            out.conflict.blamed_blocks = {1};
            out.conflict.reason = "B1 needs alt 2";
            return out;
          }
          if (a == 0) {
            out.ok = false;
            out.conflict.blamed_blocks = {0};
            out.conflict.reason = "B0 needs alt 1";
            return out;
          }
          out.ok = true;
          out.cfg = in;
          out.cfg.pass = RtlPassKind::kLreg;
          return out;
        }));

    PipelineSolver solver(std::move(stage0), std::move(stages));
    const PipelineSearchResult res = solver.SolveFromStage0(Stage0FunctionInput{});
    ASSERT_TRUE(res.ok);
    EXPECT_GE(res.stats.nogood_prunes, 2u);
    EXPECT_FALSE(stage4_seen.contains({1, 0}));
    EXPECT_FALSE(stage4_seen.contains({1, 1}));
    EXPECT_TRUE(stage4_seen.contains({1, 2}));
  }

  // Part 2: Historical conflict-scope resolution widens across disjoint choices
  // coupled by an earlier multi-block conflict witness (`{B4, B5}` then `{B5}`).
  {
    std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage1DbrSchedule,
        [](const RtlControlFlowGraph& /*in*/, const StageAssignments& assignments) {
          StageStepOutput out;
          out.ok = true;
          out.cfg =
              MakeTaggedCfg(2, {LookupChoiceAssignment(assignments, 4), 0}, RtlPassKind::kJump2);
          ChoicePoint cp;
          cp.stage = PipelineStage::kStage1DbrSchedule;
          cp.choice_id = 4;
          cp.scope.block_indices = {4};
          cp.num_alternatives = 2;
          out.choice_points.push_back(std::move(cp));
          return out;
        }));
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage3Sched2PostReload,
        [](const RtlControlFlowGraph& in, const StageAssignments& assignments) {
          StageStepOutput out;
          out.ok = true;
          out.cfg = MakeTaggedCfg(2, {ReadBlockTag(in, 0), LookupChoiceAssignment(assignments, 5)},
                                  RtlPassKind::kGreg);
          ChoicePoint cp;
          cp.stage = PipelineStage::kStage3Sched2PostReload;
          cp.choice_id = 5;
          cp.scope.block_indices = {5};
          cp.num_alternatives = 2;
          out.choice_points.push_back(std::move(cp));
          return out;
        }));
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage6Sched1PreAlloc,
        [](const RtlControlFlowGraph& in, const StageAssignments& /*assignments*/) {
          const size_t c4 = ReadBlockTag(in, 0);
          const size_t c5 = ReadBlockTag(in, 1);
          StageStepOutput out;
          if (c4 == 0 && c5 == 0) {
            out.ok = false;
            out.conflict.blamed_blocks = {4, 5};
            out.conflict.reason = "coupled B4/B5 conflict";
            return out;
          }
          if (c4 == 0 && c5 == 1) {
            out.ok = false;
            out.conflict.blamed_blocks = {5};
            out.conflict.reason = "B5 exhausted under c4==0";
            return out;
          }
          out.ok = true;
          out.cfg = in;
          out.cfg.pass = RtlPassKind::kCombine;
          return out;
        }));

    PipelineSolver solver(std::move(stages));
    const PipelineSearchResult res =
        solver.SolveFromCfg(MakeTaggedCfg(2, {0, 0}, RtlPassKind::kDbr));
    ASSERT_TRUE(res.ok);
    EXPECT_EQ(res.chosen_assignments.at(PipelineStage::kStage1DbrSchedule).at(4), 1u);
    EXPECT_EQ(res.stats.backtracks, 2u);
  }
}

TEST(PipelineSearchTest, BudgetExhaustionAndGlobalConflictFallbackAndDeterminism) {
  // 1. `max_backtracks` cap stops search deterministically.
  {
    std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage1DbrSchedule,
        [](const RtlControlFlowGraph& in, const StageAssignments& assignments) {
          StageStepOutput out;
          out.ok = true;
          out.cfg = MakeTaggedCfg(1, {LookupChoiceAssignment(assignments, 0)}, RtlPassKind::kJump2);
          ChoicePoint cp;
          cp.stage = PipelineStage::kStage1DbrSchedule;
          cp.choice_id = 0;
          cp.scope.block_indices = {0};
          cp.num_alternatives = 10;
          out.choice_points.push_back(std::move(cp));
          return out;
        }));
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage2Jump2CrossJump,
        [](const RtlControlFlowGraph& /*in*/, const StageAssignments& /*assignments*/) {
          StageStepOutput out;
          out.ok = false;
          out.conflict.blamed_blocks = {0};
          out.conflict.reason = "always fails";
          return out;
        }));

    PipelineSolver solver(std::move(stages));
    PipelineSearchOptions opts;
    opts.max_backtracks = 2;
    const PipelineSearchResult res =
        solver.SolveFromCfg(MakeTaggedCfg(1, {0}, RtlPassKind::kDbr), opts);
    EXPECT_FALSE(res.ok);
    EXPECT_EQ(res.stats.backtracks, 2u);
    EXPECT_EQ(res.last_conflict.failing_stage, PipelineStage::kStage2Jump2CrossJump);
    EXPECT_EQ(res.last_conflict.reason, "always fails");

    // `max_stage_evaluations` cap stops search before exceeding limit.
    PipelineSearchOptions eval_opts;
    eval_opts.max_backtracks = 100;
    eval_opts.max_stage_evaluations = 5;
    const PipelineSearchResult eval_res =
        solver.SolveFromCfg(MakeTaggedCfg(1, {0}, RtlPassKind::kDbr), eval_opts);
    EXPECT_FALSE(eval_res.ok);
    EXPECT_EQ(eval_res.stats.stage_evals, 5u);
  }

  // 2. Global conflict fallback and unmapped-block fallback both find the solution
  //    deterministically across repeated runs.
  auto run_fallback_case = [](bool global_flag, bool enable_cdbj) {
    std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage1DbrSchedule,
        [](const RtlControlFlowGraph& /*in*/, const StageAssignments& assignments) {
          const size_t a = LookupChoiceAssignment(assignments, 0);
          const size_t b = LookupChoiceAssignment(assignments, 1);
          StageStepOutput out;
          out.ok = true;
          out.cfg = MakeTaggedCfg(2, {a, b}, RtlPassKind::kJump2);
          ChoicePoint cp0;
          cp0.stage = PipelineStage::kStage1DbrSchedule;
          cp0.choice_id = 0;
          cp0.scope.block_indices = {0};
          cp0.num_alternatives = 2;
          ChoicePoint cp1;
          cp1.stage = PipelineStage::kStage1DbrSchedule;
          cp1.choice_id = 1;
          cp1.scope.block_indices = {1};
          cp1.num_alternatives = 2;
          out.choice_points.push_back(std::move(cp0));
          out.choice_points.push_back(std::move(cp1));
          return out;
        }));
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage2Jump2CrossJump,
        [global_flag](const RtlControlFlowGraph& in, const StageAssignments& /*assignments*/) {
          StageStepOutput out;
          if (ReadBlockTag(in, 0) != 1 || ReadBlockTag(in, 1) != 0) {
            out.ok = false;
            out.conflict.is_global_conflict = global_flag;
            if (!global_flag) {
              // Blame a block not covered by any scoped choice -> fallback to all choices.
              out.conflict.blamed_blocks = {99};
            }
            out.conflict.reason = "fallback test";
            return out;
          }
          out.ok = true;
          out.cfg = in;
          out.cfg.pass = RtlPassKind::kSched2;
          return out;
        }));

    PipelineSolver solver(std::move(stages));
    PipelineSearchOptions opts;
    opts.enable_conflict_directed_backjumping = enable_cdbj;
    return solver.SolveFromCfg(MakeTaggedCfg(2, {0, 0}, RtlPassKind::kDbr), opts);
  };

  const PipelineSearchResult ref = run_fallback_case(/*global_flag=*/true, /*enable_cdbj=*/true);
  ASSERT_TRUE(ref.ok);
  EXPECT_EQ(ref.chosen_assignments.at(PipelineStage::kStage1DbrSchedule).at(0), 1u);
  EXPECT_EQ(LookupChoiceAssignment(ref.chosen_assignments.at(PipelineStage::kStage1DbrSchedule), 1),
            0u);

  const PipelineSearchResult unmapped =
      run_fallback_case(/*global_flag=*/false, /*enable_cdbj=*/true);
  ASSERT_TRUE(unmapped.ok);
  EXPECT_EQ(unmapped.chosen_assignments, ref.chosen_assignments);
  EXPECT_EQ(unmapped.stats.backtracks, ref.stats.backtracks);

  const PipelineSearchResult no_cdbj =
      run_fallback_case(/*global_flag=*/false, /*enable_cdbj=*/false);
  ASSERT_TRUE(no_cdbj.ok);
  EXPECT_EQ(no_cdbj.chosen_assignments, ref.chosen_assignments);

  // Strict determinism across repeated invocations.
  for (int iter = 0; iter < 5; ++iter) {
    const PipelineSearchResult again =
        run_fallback_case(/*global_flag=*/true, /*enable_cdbj=*/true);
    ASSERT_TRUE(again.ok);
    EXPECT_EQ(again.chosen_assignments, ref.chosen_assignments);
    EXPECT_EQ(again.stats.backtracks, ref.stats.backtracks);
    EXPECT_EQ(again.stats.stage_evals, ref.stats.stage_evals);
    EXPECT_EQ(again.stats.nogood_prunes, ref.stats.nogood_prunes);
    EXPECT_EQ(again.stats.per_stage_evals, ref.stats.per_stage_evals);
    EXPECT_TRUE(again.final_cfg.CompareAgainst(ref.final_cfg).MatchesExactly());
  }
}

TEST(PipelineSearchTest, MultiBlockDownstreamResetAfterUpstreamBackjump) {
  // Stage 0: `A({B1}, 2)`
  // Stage 1: `X({B0}, 2)`, `Y({B2}, 2)`
  // Stage 2: checks `X == 1 ({B0})`, `Y == 1 ({B2})`, `A == 1 ({B1})`.
  // Unique solution: `(A=1, X=1, Y=1)`. After `A` advances `0 -> 1` and resets
  // Stage 1 to `(X=0, Y=0)`, prefix-scoped unit propagation repairs BOTH `X`
  // and `Y` in one pass without cross-talk between disjoint nogoods `{X=0}`
  // and `{Y=0}`.
  auto stage0 = MakeStage0Adapter([](const Stage0FunctionInput& /*in*/,
                                     const StageAssignments& assignments) {
    StageStepOutput out;
    out.ok = true;
    out.cfg = MakeTaggedCfg(3, {0, LookupChoiceAssignment(assignments, 0), 0}, RtlPassKind::kDbr);
    ChoicePoint cp;
    cp.stage = PipelineStage::kStage0FinalAndGas;
    cp.choice_id = 0;
    cp.scope.block_indices = {1};
    cp.num_alternatives = 2;
    out.choice_points.push_back(std::move(cp));
    return out;
  });
  std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
  stages.push_back(MakePipelineStageAdapter(
      PipelineStage::kStage1DbrSchedule,
      [](const RtlControlFlowGraph& in, const StageAssignments& assignments) {
        StageStepOutput out;
        out.ok = true;
        out.cfg = MakeTaggedCfg(3,
                                {LookupChoiceAssignment(assignments, 0), ReadBlockTag(in, 1),
                                 LookupChoiceAssignment(assignments, 1)},
                                RtlPassKind::kJump2);
        ChoicePoint cp_x;
        cp_x.stage = PipelineStage::kStage1DbrSchedule;
        cp_x.choice_id = 0;
        cp_x.scope.block_indices = {0};
        cp_x.num_alternatives = 2;
        ChoicePoint cp_y;
        cp_y.stage = PipelineStage::kStage1DbrSchedule;
        cp_y.choice_id = 1;
        cp_y.scope.block_indices = {2};
        cp_y.num_alternatives = 2;
        out.choice_points.push_back(std::move(cp_x));
        out.choice_points.push_back(std::move(cp_y));
        return out;
      }));
  stages.push_back(MakePipelineStageAdapter(
      PipelineStage::kStage2Jump2CrossJump,
      [](const RtlControlFlowGraph& in, const StageAssignments& /*assignments*/) {
        StageStepOutput out;
        if (ReadBlockTag(in, 0) != 1) {
          out.ok = false;
          out.conflict.blamed_blocks = {0};
          out.conflict.reason = "X must be 1";
          return out;
        }
        if (ReadBlockTag(in, 2) != 1) {
          out.ok = false;
          out.conflict.blamed_blocks = {2};
          out.conflict.reason = "Y must be 1";
          return out;
        }
        if (ReadBlockTag(in, 1) != 1) {
          out.ok = false;
          out.conflict.blamed_blocks = {1};
          out.conflict.reason = "A must be 1";
          return out;
        }
        out.ok = true;
        out.cfg = in;
        out.cfg.pass = RtlPassKind::kSched2;
        return out;
      }));

  PipelineSolver solver(std::move(stage0), std::move(stages));
  const PipelineSearchResult res = solver.SolveFromStage0(Stage0FunctionInput{});
  ASSERT_TRUE(res.ok) << res.last_conflict.reason;
  EXPECT_EQ(LookupChoiceAssignment(res.chosen_assignments.at(PipelineStage::kStage0FinalAndGas), 0),
            1u);
  EXPECT_EQ(LookupChoiceAssignment(res.chosen_assignments.at(PipelineStage::kStage1DbrSchedule), 0),
            1u);
  EXPECT_EQ(LookupChoiceAssignment(res.chosen_assignments.at(PipelineStage::kStage1DbrSchedule), 1),
            1u);
  EXPECT_GE(res.stats.nogood_prunes, 2u);
}

TEST(PipelineSearchTest, StrictReverseDecisionOrderCompleteness) {
  // Case A (2-stage): Stage 0 `{B0}`, `{B1}`; Stage 1 `{B0, B1}`; unique `(0, 1, 0)`.
  // Stage 2 blames `{B0}` (direct = `{(0,0), (1,0)}`, transitive cone adds `(0,1)`).
  // Strict reverse `(stage_idx, choice_id)` order MUST advance `(0,1)` before `(0,0)`.
  {
    auto stage0 = MakeStage0Adapter([](const Stage0FunctionInput& /*in*/,
                                       const StageAssignments& assignments) {
      StageStepOutput out;
      out.ok = true;
      out.cfg = MakeTaggedCfg(
          3, {LookupChoiceAssignment(assignments, 0), LookupChoiceAssignment(assignments, 1), 0},
          RtlPassKind::kDbr);
      ChoicePoint c0;
      c0.stage = PipelineStage::kStage0FinalAndGas;
      c0.choice_id = 0;
      c0.scope.block_indices = {0};
      c0.num_alternatives = 2;
      ChoicePoint c1;
      c1.stage = PipelineStage::kStage0FinalAndGas;
      c1.choice_id = 1;
      c1.scope.block_indices = {1};
      c1.num_alternatives = 2;
      out.choice_points.push_back(std::move(c0));
      out.choice_points.push_back(std::move(c1));
      return out;
    });
    std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage1DbrSchedule,
        [](const RtlControlFlowGraph& in, const StageAssignments& assignments) {
          StageStepOutput out;
          out.ok = true;
          out.cfg = MakeTaggedCfg(
              3, {ReadBlockTag(in, 0), ReadBlockTag(in, 1), LookupChoiceAssignment(assignments, 0)},
              RtlPassKind::kJump2);
          ChoicePoint c2;
          c2.stage = PipelineStage::kStage1DbrSchedule;
          c2.choice_id = 0;
          c2.scope.block_indices = {0, 1};
          c2.num_alternatives = 2;
          out.choice_points.push_back(std::move(c2));
          return out;
        }));
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage2Jump2CrossJump,
        [](const RtlControlFlowGraph& in, const StageAssignments& /*assignments*/) {
          StageStepOutput out;
          if (!(ReadBlockTag(in, 0) == 0 && ReadBlockTag(in, 1) == 1 && ReadBlockTag(in, 2) == 0)) {
            out.ok = false;
            out.conflict.blamed_blocks = {0};
            out.conflict.reason = "only (0,1,0) valid";
            return out;
          }
          out.ok = true;
          out.cfg = in;
          out.cfg.pass = RtlPassKind::kSched2;
          return out;
        }));

    PipelineSolver solver(std::move(stage0), std::move(stages));
    const PipelineSearchResult res = solver.SolveFromStage0(Stage0FunctionInput{});
    ASSERT_TRUE(res.ok) << res.last_conflict.reason;
    const auto& s0 = res.chosen_assignments.at(PipelineStage::kStage0FinalAndGas);
    const auto& s1 = res.chosen_assignments.at(PipelineStage::kStage1DbrSchedule);
    EXPECT_EQ(LookupChoiceAssignment(s0, 0), 0u);
    EXPECT_EQ(LookupChoiceAssignment(s0, 1), 1u);
    EXPECT_EQ(LookupChoiceAssignment(s1, 0), 0u);
  }

  // Case B (3-stage): Stage 0 `X{B0}`; Stage 1 `Y{B1}`; Stage 2 `Z{B1, B2}`; unique `(0, 1, 0)`.
  // Stage 3 blames `{B0, B2}` (direct = `{X, Z}`, transitive cone adds `Y`).
  // Strict reverse order MUST pop `Z`, then `Y` BEFORE `X`.
  {
    auto stage0 = MakeStage0Adapter([](const Stage0FunctionInput& /*in*/,
                                       const StageAssignments& assignments) {
      StageStepOutput out;
      out.ok = true;
      out.cfg = MakeTaggedCfg(3, {LookupChoiceAssignment(assignments, 0), 0, 0}, RtlPassKind::kDbr);
      ChoicePoint cp;
      cp.stage = PipelineStage::kStage0FinalAndGas;
      cp.choice_id = 0;
      cp.scope.block_indices = {0};
      cp.num_alternatives = 2;
      out.choice_points.push_back(std::move(cp));
      return out;
    });
    std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage1DbrSchedule,
        [](const RtlControlFlowGraph& in, const StageAssignments& assignments) {
          StageStepOutput out;
          out.ok = true;
          out.cfg =
              MakeTaggedCfg(3, {ReadBlockTag(in, 0), LookupChoiceAssignment(assignments, 0), 0},
                            RtlPassKind::kJump2);
          ChoicePoint cp;
          cp.stage = PipelineStage::kStage1DbrSchedule;
          cp.choice_id = 0;
          cp.scope.block_indices = {1};
          cp.num_alternatives = 2;
          out.choice_points.push_back(std::move(cp));
          return out;
        }));
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage2Jump2CrossJump,
        [](const RtlControlFlowGraph& in, const StageAssignments& assignments) {
          StageStepOutput out;
          out.ok = true;
          out.cfg = MakeTaggedCfg(
              3, {ReadBlockTag(in, 0), ReadBlockTag(in, 1), LookupChoiceAssignment(assignments, 0)},
              RtlPassKind::kSched2);
          ChoicePoint cp;
          cp.stage = PipelineStage::kStage2Jump2CrossJump;
          cp.choice_id = 0;
          cp.scope.block_indices = {1, 2};
          cp.num_alternatives = 2;
          out.choice_points.push_back(std::move(cp));
          return out;
        }));
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage3Sched2PostReload,
        [](const RtlControlFlowGraph& in, const StageAssignments& /*assignments*/) {
          StageStepOutput out;
          if (!(ReadBlockTag(in, 0) == 0 && ReadBlockTag(in, 1) == 1 && ReadBlockTag(in, 2) == 0)) {
            out.ok = false;
            out.conflict.blamed_blocks = {0, 2};
            out.conflict.reason = "only (0,1,0) valid";
            return out;
          }
          out.ok = true;
          out.cfg = in;
          out.cfg.pass = RtlPassKind::kGreg;
          return out;
        }));

    PipelineSolver solver(std::move(stage0), std::move(stages));
    const PipelineSearchResult res = solver.SolveFromStage0(Stage0FunctionInput{});
    ASSERT_TRUE(res.ok) << res.last_conflict.reason;
    EXPECT_EQ(
        LookupChoiceAssignment(res.chosen_assignments.at(PipelineStage::kStage0FinalAndGas), 0),
        0u);
    EXPECT_EQ(
        LookupChoiceAssignment(res.chosen_assignments.at(PipelineStage::kStage1DbrSchedule), 0),
        1u);
    EXPECT_EQ(
        LookupChoiceAssignment(res.chosen_assignments.at(PipelineStage::kStage2Jump2CrossJump), 0),
        0u);
  }
}

TEST(PipelineSearchTest, GlobalConflictNogoodResolutionPreservesUpstreamDependencies) {
  // Stage 0: `Z({B0}, 2)`, `X({B1}, 2)`; Stage 1: `Y({B1}, 2)`.
  // Stage 2: global conflict `!(Z == 0 && Y == 0)`, local `{B1}` forbidding
  // `Y == 1` and `X == 1`. Unique solution: `(Z=1, X=0, Y=0)`.
  auto stage0 =
      MakeStage0Adapter([](const Stage0FunctionInput& /*in*/, const StageAssignments& assignments) {
        StageStepOutput out;
        out.ok = true;
        out.cfg = MakeTaggedCfg(
            3, {LookupChoiceAssignment(assignments, 0), LookupChoiceAssignment(assignments, 1), 0},
            RtlPassKind::kDbr);
        ChoicePoint cp_z;
        cp_z.stage = PipelineStage::kStage0FinalAndGas;
        cp_z.choice_id = 0;
        cp_z.scope.block_indices = {0};
        cp_z.num_alternatives = 2;
        ChoicePoint cp_x;
        cp_x.stage = PipelineStage::kStage0FinalAndGas;
        cp_x.choice_id = 1;
        cp_x.scope.block_indices = {1};
        cp_x.num_alternatives = 2;
        out.choice_points.push_back(std::move(cp_z));
        out.choice_points.push_back(std::move(cp_x));
        return out;
      });
  std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
  stages.push_back(MakePipelineStageAdapter(
      PipelineStage::kStage1DbrSchedule,
      [](const RtlControlFlowGraph& in, const StageAssignments& assignments) {
        StageStepOutput out;
        out.ok = true;
        out.cfg = MakeTaggedCfg(
            3, {ReadBlockTag(in, 0), ReadBlockTag(in, 1), LookupChoiceAssignment(assignments, 0)},
            RtlPassKind::kJump2);
        ChoicePoint cp_y;
        cp_y.stage = PipelineStage::kStage1DbrSchedule;
        cp_y.choice_id = 0;
        cp_y.scope.block_indices = {1};
        cp_y.num_alternatives = 2;
        out.choice_points.push_back(std::move(cp_y));
        return out;
      }));
  stages.push_back(MakePipelineStageAdapter(
      PipelineStage::kStage2Jump2CrossJump,
      [](const RtlControlFlowGraph& in, const StageAssignments& /*assignments*/) {
        const size_t z = ReadBlockTag(in, 0);
        const size_t x = ReadBlockTag(in, 1);
        const size_t y = ReadBlockTag(in, 2);
        StageStepOutput out;
        if (z == 0 && y == 0) {
          out.ok = false;
          out.conflict.is_global_conflict = true;
          out.conflict.reason = "global conflict when Z==0 && Y==0";
          return out;
        }
        if (y == 1) {
          out.ok = false;
          out.conflict.blamed_blocks = {1};
          out.conflict.reason = "local B1 conflict when Y==1";
          return out;
        }
        if (x == 1) {
          out.ok = false;
          out.conflict.blamed_blocks = {1};
          out.conflict.reason = "local B1 conflict when X==1";
          return out;
        }
        out.ok = true;
        out.cfg = in;
        out.cfg.pass = RtlPassKind::kSched2;
        return out;
      }));

  PipelineSolver solver(std::move(stage0), std::move(stages));
  const PipelineSearchResult res = solver.SolveFromStage0(Stage0FunctionInput{});
  ASSERT_TRUE(res.ok) << res.last_conflict.reason;
  const auto& s0 = res.chosen_assignments.at(PipelineStage::kStage0FinalAndGas);
  const auto& s1 = res.chosen_assignments.at(PipelineStage::kStage1DbrSchedule);
  EXPECT_EQ(LookupChoiceAssignment(s0, 0), 1u);
  EXPECT_EQ(LookupChoiceAssignment(s0, 1), 0u);
  EXPECT_EQ(LookupChoiceAssignment(s1, 0), 0u);
}

TEST(PipelineSearchTest, MultiHopLocalCbjAndNogoodReplayDependencyRetention) {
  // Subtest A: Multi-hop CBJ propagation `(Z{B0}; X{B1}; Y{B2})`, unique `(1, 0, 0)`.
  {
    auto stage0 = MakeStage0Adapter([](const Stage0FunctionInput& /*in*/,
                                       const StageAssignments& assignments) {
      StageStepOutput out;
      out.ok = true;
      out.cfg = MakeTaggedCfg(3, {LookupChoiceAssignment(assignments, 0), 0, 0}, RtlPassKind::kDbr);
      ChoicePoint cp;
      cp.stage = PipelineStage::kStage0FinalAndGas;
      cp.choice_id = 0;
      cp.scope.block_indices = {0};
      cp.num_alternatives = 2;
      out.choice_points.push_back(std::move(cp));
      return out;
    });
    std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage1DbrSchedule,
        [](const RtlControlFlowGraph& in, const StageAssignments& assignments) {
          StageStepOutput out;
          out.ok = true;
          out.cfg =
              MakeTaggedCfg(3, {ReadBlockTag(in, 0), LookupChoiceAssignment(assignments, 0), 0},
                            RtlPassKind::kJump2);
          ChoicePoint cp;
          cp.stage = PipelineStage::kStage1DbrSchedule;
          cp.choice_id = 0;
          cp.scope.block_indices = {1};
          cp.num_alternatives = 2;
          out.choice_points.push_back(std::move(cp));
          return out;
        }));
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage2Jump2CrossJump,
        [](const RtlControlFlowGraph& in, const StageAssignments& assignments) {
          StageStepOutput out;
          out.ok = true;
          out.cfg = MakeTaggedCfg(
              3, {ReadBlockTag(in, 0), ReadBlockTag(in, 1), LookupChoiceAssignment(assignments, 0)},
              RtlPassKind::kSched2);
          ChoicePoint cp;
          cp.stage = PipelineStage::kStage2Jump2CrossJump;
          cp.choice_id = 0;
          cp.scope.block_indices = {2};
          cp.num_alternatives = 2;
          out.choice_points.push_back(std::move(cp));
          return out;
        }));
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage3Sched2PostReload,
        [](const RtlControlFlowGraph& in, const StageAssignments& /*assignments*/) {
          const size_t z = ReadBlockTag(in, 0);
          const size_t x = ReadBlockTag(in, 1);
          const size_t y = ReadBlockTag(in, 2);
          StageStepOutput out;
          if (z == 0 && y == 0) {
            out.ok = false;
            out.conflict.blamed_blocks = {0, 2};
            return out;
          }
          if (x == 0 && y == 1) {
            out.ok = false;
            out.conflict.blamed_blocks = {1, 2};
            return out;
          }
          if (x == 1) {
            out.ok = false;
            out.conflict.blamed_blocks = {1};
            return out;
          }
          out.ok = true;
          out.cfg = in;
          out.cfg.pass = RtlPassKind::kGreg;
          return out;
        }));

    PipelineSolver solver(std::move(stage0), std::move(stages));
    const PipelineSearchResult res = solver.SolveFromStage0(Stage0FunctionInput{});
    ASSERT_TRUE(res.ok) << res.last_conflict.reason;
    EXPECT_EQ(
        LookupChoiceAssignment(res.chosen_assignments.at(PipelineStage::kStage0FinalAndGas), 0),
        1u);
    EXPECT_EQ(
        LookupChoiceAssignment(res.chosen_assignments.at(PipelineStage::kStage1DbrSchedule), 0),
        0u);
    EXPECT_EQ(
        LookupChoiceAssignment(res.chosen_assignments.at(PipelineStage::kStage2Jump2CrossJump), 0),
        0u);
  }

  // Subtest B: Nogood-replay dependency retention `(W{B3}, A{B0}, Z{B2}; B{B0})`,
  // unique solution `(W=1, A=0, Z=1, B=0)`.
  {
    auto stage0 = MakeStage0Adapter(
        [](const Stage0FunctionInput& /*in*/, const StageAssignments& assignments) {
          StageStepOutput out;
          out.ok = true;
          out.cfg = MakeTaggedCfg(
              4,
              {LookupChoiceAssignment(assignments, 0), LookupChoiceAssignment(assignments, 1),
               LookupChoiceAssignment(assignments, 2), 0},
              RtlPassKind::kDbr);
          ChoicePoint cw;
          cw.stage = PipelineStage::kStage0FinalAndGas;
          cw.choice_id = 0;
          cw.scope.block_indices = {3};
          cw.num_alternatives = 2;
          ChoicePoint ca;
          ca.stage = PipelineStage::kStage0FinalAndGas;
          ca.choice_id = 1;
          ca.scope.block_indices = {0};
          ca.num_alternatives = 2;
          ChoicePoint cz;
          cz.stage = PipelineStage::kStage0FinalAndGas;
          cz.choice_id = 2;
          cz.scope.block_indices = {2};
          cz.num_alternatives = 2;
          out.choice_points.push_back(std::move(cw));
          out.choice_points.push_back(std::move(ca));
          out.choice_points.push_back(std::move(cz));
          return out;
        });
    std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage1DbrSchedule,
        [](const RtlControlFlowGraph& in, const StageAssignments& assignments) {
          StageStepOutput out;
          out.ok = true;
          out.cfg = MakeTaggedCfg(4,
                                  {ReadBlockTag(in, 0), ReadBlockTag(in, 1), ReadBlockTag(in, 2),
                                   LookupChoiceAssignment(assignments, 0)},
                                  RtlPassKind::kJump2);
          ChoicePoint cb;
          cb.stage = PipelineStage::kStage1DbrSchedule;
          cb.choice_id = 0;
          cb.scope.block_indices = {0};
          cb.num_alternatives = 2;
          out.choice_points.push_back(std::move(cb));
          return out;
        }));
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage2Jump2CrossJump,
        [](const RtlControlFlowGraph& in, const StageAssignments& /*assignments*/) {
          const size_t w = ReadBlockTag(in, 0);
          const size_t a = ReadBlockTag(in, 1);
          const size_t z = ReadBlockTag(in, 2);
          const size_t b = ReadBlockTag(in, 3);
          StageStepOutput out;
          if (z == 0 && b == 0) {
            out.ok = false;
            out.conflict.blamed_blocks = {2, 0};
            return out;
          }
          if (a == 0 && b == 1) {
            out.ok = false;
            out.conflict.blamed_blocks = {0};
            return out;
          }
          if (w == 0 && z == 1 && b == 0) {
            out.ok = false;
            out.conflict.blamed_blocks = {3, 2, 0};
            return out;
          }
          if (a == 1) {
            out.ok = false;
            out.conflict.blamed_blocks = {0};
            return out;
          }
          out.ok = true;
          out.cfg = in;
          out.cfg.pass = RtlPassKind::kSched2;
          return out;
        }));

    PipelineSolver solver(std::move(stage0), std::move(stages));
    const PipelineSearchResult res = solver.SolveFromStage0(Stage0FunctionInput{});
    ASSERT_TRUE(res.ok) << res.last_conflict.reason;
    const auto& s0 = res.chosen_assignments.at(PipelineStage::kStage0FinalAndGas);
    const auto& s1 = res.chosen_assignments.at(PipelineStage::kStage1DbrSchedule);
    EXPECT_EQ(LookupChoiceAssignment(s0, 0), 1u);  // W
    EXPECT_EQ(LookupChoiceAssignment(s0, 1), 0u);  // A
    EXPECT_EQ(LookupChoiceAssignment(s0, 2), 1u);  // Z
    EXPECT_EQ(LookupChoiceAssignment(s1, 0), 0u);  // B
    EXPECT_GE(res.stats.nogood_prunes, 1u);
  }
}

TEST(PipelineSearchTest, CoupledSameStageNogoodsAndDynamicChoiceSanitization) {
  // Subtest A: Coupled same-stage nogoods `{{B=0,C=0}, {B=0,E=0}, {C=1,E=1}}`
  // replayed after an upstream backjump on `D({B9})` must resolve cleanly to
  // `(D=1, B=1, C=0, E=0)`.
  {
    bool saw_b0_under_d1 = false;
    auto stage0 = MakeStage0Adapter([](const Stage0FunctionInput& /*in*/,
                                       const StageAssignments& assignments) {
      StageStepOutput out;
      out.ok = true;
      out.cfg =
          MakeTaggedCfg(4, {LookupChoiceAssignment(assignments, 0), 0, 0, 0}, RtlPassKind::kDbr);
      ChoicePoint cd;
      cd.stage = PipelineStage::kStage0FinalAndGas;
      cd.choice_id = 0;
      cd.scope.block_indices = {9};
      cd.num_alternatives = 2;
      out.choice_points.push_back(std::move(cd));
      return out;
    });
    std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage1DbrSchedule,
        [](const RtlControlFlowGraph& in, const StageAssignments& assignments) {
          StageStepOutput out;
          out.ok = true;
          out.cfg = MakeTaggedCfg(
              4,
              {ReadBlockTag(in, 0), LookupChoiceAssignment(assignments, 0),
               LookupChoiceAssignment(assignments, 1), LookupChoiceAssignment(assignments, 2)},
              RtlPassKind::kJump2);
          for (uint64_t id = 0; id < 3; ++id) {
            ChoicePoint cp;
            cp.stage = PipelineStage::kStage1DbrSchedule;
            cp.choice_id = id;
            cp.scope.block_indices = {static_cast<size_t>(id)};
            cp.num_alternatives = 2;
            out.choice_points.push_back(std::move(cp));
          }
          return out;
        }));
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage2Jump2CrossJump,
        [&saw_b0_under_d1](const RtlControlFlowGraph& in, const StageAssignments& /*assignments*/) {
          const size_t d = ReadBlockTag(in, 0);
          const size_t b = ReadBlockTag(in, 1);
          const size_t c = ReadBlockTag(in, 2);
          const size_t e = ReadBlockTag(in, 3);
          if (d == 1 && b == 0) {
            saw_b0_under_d1 = true;
          }
          StageStepOutput out;
          if (b == 0 && c == 0) {
            out.ok = false;
            out.conflict.blamed_blocks = {0, 1};
            return out;
          }
          if (b == 0 && e == 0) {
            out.ok = false;
            out.conflict.blamed_blocks = {0, 2};
            return out;
          }
          if (c == 1 && e == 1) {
            out.ok = false;
            out.conflict.blamed_blocks = {1, 2};
            return out;
          }
          if (d == 0) {
            out.ok = false;
            out.conflict.blamed_blocks = {9};
            return out;
          }
          out.ok = true;
          out.cfg = in;
          out.cfg.pass = RtlPassKind::kSched2;
          return out;
        }));

    PipelineSolver solver(std::move(stage0), std::move(stages));
    const PipelineSearchResult res = solver.SolveFromStage0(Stage0FunctionInput{});
    ASSERT_TRUE(res.ok) << res.last_conflict.reason;
    const auto& s0 = res.chosen_assignments.at(PipelineStage::kStage0FinalAndGas);
    const auto& s1 = res.chosen_assignments.at(PipelineStage::kStage1DbrSchedule);
    EXPECT_EQ(LookupChoiceAssignment(s0, 0), 1u);
    EXPECT_EQ(LookupChoiceAssignment(s1, 0), 1u);
    EXPECT_EQ(LookupChoiceAssignment(s1, 1), 0u);
    EXPECT_EQ(LookupChoiceAssignment(s1, 2), 0u);
    EXPECT_FALSE(saw_b0_under_d1);
    EXPECT_GE(res.stats.nogood_prunes, 1u);
  }

  // Subtest A2: Fresh-stage unit propagation of `{{B=0,C=0}, {B=0,E=0}}` MUST
  // retain `conf_keys[C]={B}` and `conf_keys[E]={B}` so that a subsequent
  // `{C=1,E=1}` failure under `D=1` resolves `{B=0}` and advances `B: 0 -> 1`.
  {
    auto stage0 = MakeStage0Adapter([](const Stage0FunctionInput& /*in*/,
                                       const StageAssignments& assignments) {
      StageStepOutput out;
      out.ok = true;
      out.cfg =
          MakeTaggedCfg(4, {LookupChoiceAssignment(assignments, 0), 0, 0, 0}, RtlPassKind::kDbr);
      ChoicePoint cd;
      cd.stage = PipelineStage::kStage0FinalAndGas;
      cd.choice_id = 0;
      cd.scope.block_indices = {9};
      cd.num_alternatives = 2;
      out.choice_points.push_back(std::move(cd));
      return out;
    });
    std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage1DbrSchedule,
        [](const RtlControlFlowGraph& in, const StageAssignments& assignments) {
          StageStepOutput out;
          out.ok = true;
          out.cfg = MakeTaggedCfg(
              4,
              {ReadBlockTag(in, 0), LookupChoiceAssignment(assignments, 0),
               LookupChoiceAssignment(assignments, 1), LookupChoiceAssignment(assignments, 2)},
              RtlPassKind::kJump2);
          for (uint64_t id = 0; id < 3; ++id) {
            ChoicePoint cp;
            cp.stage = PipelineStage::kStage1DbrSchedule;
            cp.choice_id = id;
            cp.scope.block_indices = {static_cast<size_t>(id)};
            cp.num_alternatives = 2;
            out.choice_points.push_back(std::move(cp));
          }
          return out;
        }));
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage2Jump2CrossJump,
        [](const RtlControlFlowGraph& in, const StageAssignments& /*assignments*/) {
          const size_t d = ReadBlockTag(in, 0);
          const size_t b = ReadBlockTag(in, 1);
          const size_t c = ReadBlockTag(in, 2);
          const size_t e = ReadBlockTag(in, 3);
          StageStepOutput out;
          if (b == 0 && c == 0) {
            out.ok = false;
            out.conflict.blamed_blocks = {0, 1};
            return out;
          }
          if (b == 0 && e == 0) {
            out.ok = false;
            out.conflict.blamed_blocks = {0, 2};
            return out;
          }
          if (d == 0) {
            out.ok = false;
            out.conflict.blamed_blocks = {9};
            return out;
          }
          if (c == 1 && e == 1) {
            out.ok = false;
            out.conflict.blamed_blocks = {1, 2};
            return out;
          }
          out.ok = true;
          out.cfg = in;
          out.cfg.pass = RtlPassKind::kSched2;
          return out;
        }));

    PipelineSolver solver(std::move(stage0), std::move(stages));
    const PipelineSearchResult res = solver.SolveFromStage0(Stage0FunctionInput{});
    ASSERT_TRUE(res.ok) << res.last_conflict.reason;
    const auto& s0 = res.chosen_assignments.at(PipelineStage::kStage0FinalAndGas);
    const auto& s1 = res.chosen_assignments.at(PipelineStage::kStage1DbrSchedule);
    EXPECT_EQ(LookupChoiceAssignment(s0, 0), 1u);
    EXPECT_EQ(LookupChoiceAssignment(s1, 0), 1u);
    EXPECT_EQ(LookupChoiceAssignment(s1, 1), 0u);
    EXPECT_EQ(LookupChoiceAssignment(s1, 2), 0u);
    EXPECT_GE(res.stats.nogood_prunes, 2u);
  }

  // Subtest B: Dynamic choice shrinking/disappearing sanitizes `chosen_assignments`,
  // and duplicate `choice_id` uses `std::min` on `num_alternatives`.
  {
    size_t max_seen_dup_alt = 0;
    auto stage0 = MakeStage0Adapter([&max_seen_dup_alt](const Stage0FunctionInput& /*in*/,
                                                        const StageAssignments& assignments) {
      const size_t a = LookupChoiceAssignment(assignments, 0);
      const size_t b = LookupChoiceAssignment(assignments, 1);
      const size_t dup = LookupChoiceAssignment(assignments, 7);
      max_seen_dup_alt = std::max(max_seen_dup_alt, dup);
      StageStepOutput out;
      out.ok = true;
      out.cfg = MakeTaggedCfg(3, {a, b, dup}, RtlPassKind::kDbr);

      ChoicePoint cp_a;
      cp_a.stage = PipelineStage::kStage0FinalAndGas;
      cp_a.choice_id = 0;
      cp_a.scope.block_indices = {0};
      cp_a.num_alternatives = 2;
      out.choice_points.push_back(std::move(cp_a));

      // Shrinks to 1 alternative when `a == 1`.
      ChoicePoint cp_b;
      cp_b.stage = PipelineStage::kStage0FinalAndGas;
      cp_b.choice_id = 1;
      cp_b.scope.block_indices = {1};
      cp_b.num_alternatives = (a == 0) ? 3 : 1;
      out.choice_points.push_back(std::move(cp_b));

      // Disappears completely when `a == 1`.
      if (a == 0) {
        ChoicePoint cp_ephemeral;
        cp_ephemeral.stage = PipelineStage::kStage0FinalAndGas;
        cp_ephemeral.choice_id = 5;
        cp_ephemeral.scope.block_indices = {5};
        cp_ephemeral.num_alternatives = 2;
        out.choice_points.push_back(std::move(cp_ephemeral));
      }

      // Duplicate `choice_id = 7` with 4 and 2 alts -> capped at `min(4, 2) == 2`.
      ChoicePoint cp_dup_hi;
      cp_dup_hi.stage = PipelineStage::kStage0FinalAndGas;
      cp_dup_hi.choice_id = 7;
      cp_dup_hi.scope.block_indices = {2};
      cp_dup_hi.num_alternatives = 4;
      ChoicePoint cp_dup_lo;
      cp_dup_lo.stage = PipelineStage::kStage0FinalAndGas;
      cp_dup_lo.choice_id = 7;
      cp_dup_lo.scope.block_indices = {2};
      cp_dup_lo.num_alternatives = 2;
      out.choice_points.push_back(std::move(cp_dup_hi));
      out.choice_points.push_back(std::move(cp_dup_lo));
      return out;
    });
    std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage1DbrSchedule,
        [](const RtlControlFlowGraph& in, const StageAssignments& /*assignments*/) {
          const size_t a = ReadBlockTag(in, 0);
          const size_t b = ReadBlockTag(in, 1);
          const size_t dup = ReadBlockTag(in, 2);
          StageStepOutput out;
          if (a == 0 && b != 2) {
            out.ok = false;
            out.conflict.blamed_blocks = {1};
            return out;
          }
          if (a == 0) {
            out.ok = false;
            out.conflict.blamed_blocks = {0};
            return out;
          }
          if (dup != 1) {
            out.ok = false;
            out.conflict.blamed_blocks = {2};
            return out;
          }
          out.ok = true;
          out.cfg = in;
          out.cfg.pass = RtlPassKind::kJump2;
          return out;
        }));

    PipelineSolver solver(std::move(stage0), std::move(stages));
    const PipelineSearchResult res = solver.SolveFromStage0(Stage0FunctionInput{});
    ASSERT_TRUE(res.ok) << res.last_conflict.reason;
    const auto& s0 = res.chosen_assignments.at(PipelineStage::kStage0FinalAndGas);
    EXPECT_EQ(LookupChoiceAssignment(s0, 0), 1u);
    EXPECT_FALSE(s0.contains(1));  // Shrunk choice sanitized out.
    EXPECT_FALSE(s0.contains(5));  // Disappeared choice sanitized out.
    EXPECT_EQ(LookupChoiceAssignment(s0, 7), 1u);
    EXPECT_LE(max_seen_dup_alt, 1u);
  }
}

TEST(PipelineSearchTest, RejectsNullDuplicateAndOutOfOrderStages) {
  const RtlControlFlowGraph dummy_cfg = MakeTaggedCfg(1, {0}, RtlPassKind::kDbr);

  // 1. Null stage adapter in `SolveFromCfg` and `SolveFromStage0`.
  {
    std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
    stages.push_back(nullptr);
    PipelineSolver solver(std::move(stages));
    const PipelineSearchResult res = solver.SolveFromCfg(dummy_cfg);
    EXPECT_FALSE(res.ok);
    EXPECT_TRUE(res.last_conflict.is_global_conflict);
    EXPECT_EQ(res.stats.stage_evals, 0u);
  }
  {
    auto stage0 = MakeSingleCandidateStage0Adapter(
        [](const Stage0FunctionInput& /*in*/) { return MakeTaggedCfg(1, {0}); });
    std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
    stages.push_back(nullptr);
    PipelineSolver solver(std::move(stage0), std::move(stages));
    const PipelineSearchResult res = solver.SolveFromStage0(Stage0FunctionInput{});
    EXPECT_FALSE(res.ok);
    EXPECT_TRUE(res.last_conflict.is_global_conflict);
    EXPECT_EQ(res.stats.stage_evals, 0u);
  }

  // 2. Duplicate stage kind.
  {
    std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
    stages.push_back(
        MakePassthroughStage(PipelineStage::kStage2Jump2CrossJump, RtlPassKind::kSched2));
    stages.push_back(
        MakePassthroughStage(PipelineStage::kStage2Jump2CrossJump, RtlPassKind::kSched2));
    PipelineSolver solver(std::move(stages));
    const PipelineSearchResult res = solver.SolveFromCfg(dummy_cfg);
    EXPECT_FALSE(res.ok);
    EXPECT_TRUE(res.last_conflict.is_global_conflict);
    EXPECT_EQ(res.stats.stage_evals, 0u);
  }

  // 3. Out-of-order stages.
  {
    std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
    stages.push_back(MakePassthroughStage(PipelineStage::kStage4GregReload, RtlPassKind::kLreg));
    stages.push_back(
        MakePassthroughStage(PipelineStage::kStage2Jump2CrossJump, RtlPassKind::kSched2));
    PipelineSolver solver(std::move(stages));
    const PipelineSearchResult res = solver.SolveFromCfg(dummy_cfg);
    EXPECT_FALSE(res.ok);
    EXPECT_TRUE(res.last_conflict.is_global_conflict);
    EXPECT_EQ(res.stats.stage_evals, 0u);
  }

  // 4. `stages[0]` not strictly greater than `stage0`.
  {
    auto stage0 = MakeSingleCandidateStage0Adapter(
        [](const Stage0FunctionInput& /*in*/) { return MakeTaggedCfg(1, {0}); });
    std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
    stages.push_back(MakePassthroughStage(PipelineStage::kStage0FinalAndGas, RtlPassKind::kDbr));
    PipelineSolver solver(std::move(stage0), std::move(stages));
    const PipelineSearchResult res = solver.SolveFromStage0(Stage0FunctionInput{});
    EXPECT_FALSE(res.ok);
    EXPECT_TRUE(res.last_conflict.is_global_conflict);
    EXPECT_EQ(res.stats.stage_evals, 0u);
  }
}

TEST(PipelineSearchTest, SoundnessAndCompletenessAgainstBruteForceOracle) {
  struct VarSpec {
    size_t stage_idx = 0;
    uint64_t choice_id = 0;
    size_t num_alts = 2;
    ChoiceScope scope;
  };
  struct ClauseSpec {
    std::vector<std::pair<size_t, size_t>> literals;  // `(var_index, forbidden_value)`
    ConflictWitness witness;
  };

  static constexpr std::array<PipelineStage, 4> kStages = {
      PipelineStage::kStage1DbrSchedule,
      PipelineStage::kStage2Jump2CrossJump,
      PipelineStage::kStage3Sched2PostReload,
      PipelineStage::kStage4GregReload,
  };
  static constexpr std::array<RtlPassKind, 4> kPasses = {
      RtlPassKind::kJump2,
      RtlPassKind::kSched2,
      RtlPassKind::kGreg,
      RtlPassKind::kLreg,
  };

  std::mt19937 rng(0x37C02026u);

  for (int instance = 0; instance < 200; ++instance) {
    const size_t num_choice_stages = static_cast<size_t>(1 + (rng() % 3));  // 1..3 choice stages
    std::vector<VarSpec> vars;
    size_t total_space = 1;
    for (size_t s = 0; s < num_choice_stages; ++s) {
      const size_t vars_in_stage = static_cast<size_t>(2 + (rng() % 2));  // 2..3 choices/stage
      for (size_t v = 0; v < vars_in_stage; ++v) {
        size_t alts = (total_space * 3 <= 256 && (rng() % 3) == 0) ? 3u : 2u;
        if (total_space * alts > 256) {
          break;
        }
        total_space *= alts;
        VarSpec spec;
        spec.stage_idx = s;
        spec.choice_id = static_cast<uint64_t>(v);
        spec.num_alts = alts;
        spec.scope.block_indices.insert(static_cast<size_t>(rng() % 6));
        if ((rng() % 3) == 0) {
          spec.scope.block_indices.insert(static_cast<size_t>(rng() % 6));
        }
        if ((rng() % 3) == 0) {
          spec.scope.hard_regs.insert(static_cast<int>(16 + (rng() % 5)));
        }
        if ((rng() % 4) == 0) {
          spec.scope.pseudo_regs.insert(static_cast<int>(72 + (rng() % 4)));
        }
        vars.push_back(std::move(spec));
      }
    }
    ASSERT_FALSE(vars.empty());

    const size_t num_clauses = static_cast<size_t>(3 + (rng() % 10));
    std::vector<ClauseSpec> clauses;
    clauses.reserve(num_clauses);
    for (size_t c = 0; c < num_clauses; ++c) {
      const size_t arity = std::min(vars.size(), static_cast<size_t>(1 + (rng() % 3)));
      absl::btree_set<size_t> picked;
      while (picked.size() < arity) {
        picked.insert(static_cast<size_t>(rng() % vars.size()));
      }
      ClauseSpec cl;
      const uint32_t witness_kind = rng() % 20;
      if (witness_kind < 3) {
        cl.witness.is_global_conflict = true;
      } else if (witness_kind < 5) {
        cl.witness.blamed_blocks.insert(99);
      }
      for (size_t vi : picked) {
        const size_t bad_val = static_cast<size_t>(rng() % vars[vi].num_alts);
        cl.literals.emplace_back(vi, bad_val);
        if (witness_kind >= 5) {
          cl.witness.blamed_blocks.insert(vars[vi].scope.block_indices.begin(),
                                          vars[vi].scope.block_indices.end());
          cl.witness.blamed_hard_regs.insert(vars[vi].scope.hard_regs.begin(),
                                             vars[vi].scope.hard_regs.end());
          cl.witness.blamed_pseudos.insert(vars[vi].scope.pseudo_regs.begin(),
                                           vars[vi].scope.pseudo_regs.end());
        }
      }
      clauses.push_back(std::move(cl));
    }

    auto satisfies_all = [&](const std::vector<size_t>& vals) -> bool {
      for (const ClauseSpec& cl : clauses) {
        bool hit = true;
        for (const auto& [vi, bad] : cl.literals) {
          if (vals[vi] != bad) {
            hit = false;
            break;
          }
        }
        if (hit) {
          return false;
        }
      }
      return true;
    };

    // Ground-truth brute-force oracle across the entire Cartesian product.
    bool brute_sat = false;
    std::vector<size_t> probe(vars.size(), 0);
    for (size_t idx = 0; idx < total_space; ++idx) {
      size_t rem = idx;
      for (size_t vi = 0; vi < vars.size(); ++vi) {
        probe[vi] = rem % vars[vi].num_alts;
        rem /= vars[vi].num_alts;
      }
      if (satisfies_all(probe)) {
        brute_sat = true;
        break;
      }
    }

    // Build `PipelineSolver` from the generated factored CSP.
    std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
    for (size_t s = 0; s < num_choice_stages; ++s) {
      stages.push_back(MakePipelineStageAdapter(
          kStages[s], [s, &vars](const RtlControlFlowGraph& in, const StageAssignments& assign) {
            std::vector<size_t> tags(vars.size(), 0);
            for (size_t vi = 0; vi < vars.size(); ++vi) {
              tags[vi] = (vars[vi].stage_idx == s)
                             ? LookupChoiceAssignment(assign, vars[vi].choice_id)
                             : ReadBlockTag(in, vi);
            }
            StageStepOutput out;
            out.ok = true;
            out.cfg = MakeTaggedCfg(vars.size(), tags, kPasses[s]);
            for (const VarSpec& v : vars) {
              if (v.stage_idx == s) {
                ChoicePoint cp;
                cp.stage = kStages[s];
                cp.choice_id = v.choice_id;
                cp.scope = v.scope;
                cp.num_alternatives = v.num_alts;
                out.choice_points.push_back(std::move(cp));
              }
            }
            return out;
          }));
    }
    stages.push_back(MakePipelineStageAdapter(
        kStages[num_choice_stages],
        [num_choice_stages, &vars, &clauses](const RtlControlFlowGraph& in,
                                             const StageAssignments& /*assign*/) {
          std::vector<size_t> vals(vars.size(), 0);
          for (size_t vi = 0; vi < vars.size(); ++vi) {
            vals[vi] = ReadBlockTag(in, vi);
          }
          StageStepOutput out;
          for (const ClauseSpec& cl : clauses) {
            bool hit = true;
            for (const auto& [vi, bad] : cl.literals) {
              if (vals[vi] != bad) {
                hit = false;
                break;
              }
            }
            if (hit) {
              out.ok = false;
              out.conflict = cl.witness;
              out.conflict.reason = "clause violated";
              return out;
            }
          }
          out.ok = true;
          out.cfg = in;
          out.cfg.pass = kPasses[num_choice_stages];
          return out;
        }));

    PipelineSolver solver(std::move(stages));
    PipelineSearchOptions opts;
    opts.max_backtracks = 2000;
    opts.max_stage_evaluations = 8000;
    opts.enable_conflict_directed_backjumping = true;

    const RtlControlFlowGraph init_cfg =
        MakeTaggedCfg(vars.size(), std::vector<size_t>(vars.size(), 0), RtlPassKind::kDbr);
    const PipelineSearchResult res = solver.SolveFromCfg(init_cfg, opts);
    ASSERT_EQ(res.ok, brute_sat) << "instance=" << instance << " (CDBJ)";
    if (res.ok) {
      std::vector<size_t> got(vars.size(), 0);
      for (size_t vi = 0; vi < vars.size(); ++vi) {
        got[vi] = LookupChoiceAssignment(res.chosen_assignments.at(kStages[vars[vi].stage_idx]),
                                         vars[vi].choice_id);
      }
      EXPECT_TRUE(satisfies_all(got)) << "instance=" << instance << " returned invalid solution";
    }

    // Also cross-check chronological mode on the first 40 instances.
    if (instance < 40) {
      opts.enable_conflict_directed_backjumping = false;
      const PipelineSearchResult chrono = solver.SolveFromCfg(init_cfg, opts);
      ASSERT_EQ(chrono.ok, brute_sat) << "instance=" << instance << " (chronological)";
    }
  }
}

TEST(PipelineSearchTest, BlockIndexRemappingBackjumpsAccuratelyThroughSplitAndShiftedBlocks) {
  // Stage 0 emits 3 blocks `{B0, B1, B2}` with independent 3-alt choices on
  // each block. Stage 1 splits `B1` into `{B1, B2}` and shifts old `B2 -> B3`
  // (`output_block_to_input_blocks = {{0}, {1}, {1}, {2}}`). Stage 2 carries an
  // unrelated choice on `{0}`.
  auto run_split_case = [](size_t blamed_out_block, size_t req_s0_b1, size_t req_s0_b2,
                           size_t* stage2_nonzero) {
    auto stage0 =
        MakeStage0Adapter([](const Stage0FunctionInput& /*in*/, const StageAssignments& assign) {
          const size_t t0 = LookupChoiceAssignment(assign, 0);
          const size_t t1 = LookupChoiceAssignment(assign, 1);
          const size_t t2 = LookupChoiceAssignment(assign, 2);
          StageStepOutput out;
          out.ok = true;
          out.cfg = MakeTaggedCfg(3, {t0, t1, t2}, RtlPassKind::kDbr);
          for (size_t b = 0; b < 3; ++b) {
            ChoicePoint cp;
            cp.stage = PipelineStage::kStage0FinalAndGas;
            cp.choice_id = b;
            cp.scope.block_indices = {b};
            cp.num_alternatives = 3;
            out.choice_points.push_back(std::move(cp));
          }
          return out;
        });

    std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage1DbrSchedule,
        [](const RtlControlFlowGraph& in, const StageAssignments& /*assign*/) {
          const size_t t0 = ReadBlockTag(in, 0);
          const size_t t1 = ReadBlockTag(in, 1);
          const size_t t2 = ReadBlockTag(in, 2);
          StageStepOutput out;
          out.ok = true;
          out.cfg = MakeTaggedCfg(4, {t0, t1, t1, t2}, RtlPassKind::kJump2);
          out.output_block_to_input_blocks = {{0}, {1}, {1}, {2}};
          return out;
        }));
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage2Jump2CrossJump,
        [stage2_nonzero](const RtlControlFlowGraph& in, const StageAssignments& assign) {
          if (LookupChoiceAssignment(assign, 99) != 0) {
            ++(*stage2_nonzero);
          }
          StageStepOutput out;
          out.ok = true;
          out.cfg = in;
          out.cfg.pass = RtlPassKind::kSched2;
          ChoicePoint cp;
          cp.stage = PipelineStage::kStage2Jump2CrossJump;
          cp.choice_id = 99;
          cp.scope.block_indices = {0};
          cp.num_alternatives = 4;
          out.choice_points.push_back(std::move(cp));
          return out;
        }));
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage3Sched2PostReload,
        [blamed_out_block, req_s0_b1, req_s0_b2](const RtlControlFlowGraph& in,
                                                 const StageAssignments& /*assign*/) {
          StageStepOutput out;
          if (ReadBlockTag(in, 2) != req_s0_b1 || ReadBlockTag(in, 3) != req_s0_b2) {
            out.ok = false;
            out.conflict.blamed_blocks = {blamed_out_block};
            out.conflict.reason = "shifted/split block conflict";
            return out;
          }
          out.ok = true;
          out.cfg = in;
          out.cfg.pass = RtlPassKind::kGreg;
          return out;
        }));

    PipelineSolver solver(std::move(stage0), std::move(stages));
    return solver.SolveFromStage0(Stage0FunctionInput{});
  };

  // Conflict on shifted `B3` at Stage 3 backjumps directly to Stage 0's `B2`.
  {
    size_t s2_nonzero = 0;
    const PipelineSearchResult res = run_split_case(/*blamed_out_block=*/3, /*req_s0_b1=*/0,
                                                    /*req_s0_b2=*/2, &s2_nonzero);
    ASSERT_TRUE(res.ok) << res.last_conflict.reason;
    EXPECT_EQ(s2_nonzero, 0u);
    EXPECT_EQ(res.stats.backtracks, 2u);
    const auto& s0 = res.chosen_assignments.at(PipelineStage::kStage0FinalAndGas);
    EXPECT_EQ(LookupChoiceAssignment(s0, 0), 0u);
    EXPECT_EQ(LookupChoiceAssignment(s0, 1), 0u);
    EXPECT_EQ(LookupChoiceAssignment(s0, 2), 2u);
  }

  // Conflict on split `B2` at Stage 3 backjumps directly to Stage 0's `B1`.
  {
    size_t s2_nonzero = 0;
    const PipelineSearchResult res = run_split_case(/*blamed_out_block=*/2, /*req_s0_b1=*/1,
                                                    /*req_s0_b2=*/0, &s2_nonzero);
    ASSERT_TRUE(res.ok) << res.last_conflict.reason;
    EXPECT_EQ(s2_nonzero, 0u);
    EXPECT_EQ(res.stats.backtracks, 1u);
    const auto& s0 = res.chosen_assignments.at(PipelineStage::kStage0FinalAndGas);
    EXPECT_EQ(LookupChoiceAssignment(s0, 0), 0u);
    EXPECT_EQ(LookupChoiceAssignment(s0, 1), 1u);
    EXPECT_EQ(LookupChoiceAssignment(s0, 2), 0u);
  }

  // Transitive scope widening across a block-splitting stage:
  // Stage 0 `X` on `{B1}` -> Stage 1 splits `B1` into `{B1, B2}`, `B2 -> B3` ->
  // Stage 2 `Y` on `{B2, hr=20}` and unrelated `Z` on `{B0}` -> Stage 3 blames
  // `{hr=20}` unless `(X == 1 && Y == 0)`.
  {
    size_t z_nonzero = 0;
    auto stage0 =
        MakeStage0Adapter([](const Stage0FunctionInput& /*in*/, const StageAssignments& assign) {
          StageStepOutput out;
          out.ok = true;
          out.cfg = MakeTaggedCfg(3, {0, LookupChoiceAssignment(assign, 1), 0}, RtlPassKind::kDbr);
          ChoicePoint cp;
          cp.stage = PipelineStage::kStage0FinalAndGas;
          cp.choice_id = 1;
          cp.scope.block_indices = {1};
          cp.num_alternatives = 2;
          out.choice_points.push_back(std::move(cp));
          return out;
        });
    std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage1DbrSchedule,
        [](const RtlControlFlowGraph& in, const StageAssignments& /*assign*/) {
          StageStepOutput out;
          out.ok = true;
          out.cfg = MakeTaggedCfg(4, {0, ReadBlockTag(in, 1), ReadBlockTag(in, 1), 0},
                                  RtlPassKind::kJump2);
          out.output_block_to_input_blocks = {{0}, {1}, {1}, {2}};
          return out;
        }));
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage2Jump2CrossJump,
        [&z_nonzero](const RtlControlFlowGraph& in, const StageAssignments& assign) {
          const size_t y = LookupChoiceAssignment(assign, 20);
          const size_t z = LookupChoiceAssignment(assign, 99);
          if (z != 0) {
            ++z_nonzero;
          }
          StageStepOutput out;
          out.ok = true;
          out.cfg = MakeTaggedCfg(4, {z, ReadBlockTag(in, 1), y, 0}, RtlPassKind::kSched2);
          ChoicePoint cy;
          cy.stage = PipelineStage::kStage2Jump2CrossJump;
          cy.choice_id = 20;
          cy.scope.block_indices = {2};
          cy.scope.hard_regs = {20};
          cy.num_alternatives = 2;
          ChoicePoint cz;
          cz.stage = PipelineStage::kStage2Jump2CrossJump;
          cz.choice_id = 99;
          cz.scope.block_indices = {0};
          cz.num_alternatives = 3;
          out.choice_points.push_back(std::move(cy));
          out.choice_points.push_back(std::move(cz));
          return out;
        }));
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage3Sched2PostReload,
        [](const RtlControlFlowGraph& in, const StageAssignments& /*assign*/) {
          StageStepOutput out;
          if (!(ReadBlockTag(in, 1) == 1 && ReadBlockTag(in, 2) == 0)) {
            out.ok = false;
            out.conflict.blamed_hard_regs = {20};
            out.conflict.reason = "transitive conflict across split B1->B2";
            return out;
          }
          out.ok = true;
          out.cfg = in;
          out.cfg.pass = RtlPassKind::kGreg;
          return out;
        }));

    PipelineSolver solver(std::move(stage0), std::move(stages));
    const PipelineSearchResult res = solver.SolveFromStage0(Stage0FunctionInput{});
    ASSERT_TRUE(res.ok) << res.last_conflict.reason;
    EXPECT_EQ(z_nonzero, 0u);
    EXPECT_EQ(res.stats.backtracks, 2u);
    EXPECT_EQ(res.chosen_assignments.at(PipelineStage::kStage0FinalAndGas).at(1), 1u);
    EXPECT_TRUE(res.chosen_assignments.at(PipelineStage::kStage2Jump2CrossJump).empty());
  }
}

TEST(PipelineSearchTest, BlockRemappingSoundnessAndCompletenessAgainstBruteForceOracle) {
  struct VarSpec {
    size_t stage_idx = 0;
    uint64_t choice_id = 0;
    size_t num_alts = 2;
    ChoiceScope scope;
  };
  struct ClauseSpec {
    std::vector<std::pair<size_t, size_t>> literals;
    ConflictWitness witness;
  };

  static constexpr std::array<PipelineStage, 4> kStages = {
      PipelineStage::kStage1DbrSchedule,
      PipelineStage::kStage2Jump2CrossJump,
      PipelineStage::kStage3Sched2PostReload,
      PipelineStage::kStage4GregReload,
  };
  static constexpr std::array<RtlPassKind, 4> kPasses = {
      RtlPassKind::kJump2,
      RtlPassKind::kSched2,
      RtlPassKind::kGreg,
      RtlPassKind::kLreg,
  };

  std::mt19937 rng(0x37C2026Bu);

  for (int instance = 0; instance < 120; ++instance) {
    const size_t num_choice_stages = static_cast<size_t>(2 + (rng() % 2));  // 2..3 choice stages

    // Generate per-stage block counts and random block-splitting/shifting/merging
    // `output_block_to_input_blocks` maps for stages `1 .. num_choice_stages - 1`.
    std::vector<size_t> stage_block_counts(num_choice_stages, 0);
    std::vector<std::vector<absl::btree_set<size_t>>> stage_out_to_in(num_choice_stages);
    stage_block_counts[0] = static_cast<size_t>(3 + (rng() % 3));  // 3..5 blocks at stage 0
    for (size_t s = 1; s < num_choice_stages; ++s) {
      const size_t prev_n = stage_block_counts[s - 1];
      std::vector<absl::btree_set<size_t>> map;
      // Split/shift each input block into 1 or 2 output blocks (occasionally
      // also merging a second input block into the same output block).
      for (size_t in_b = 0; in_b < prev_n; ++in_b) {
        const size_t copies = ((rng() % 3) == 0 && map.size() < 9) ? 2u : 1u;
        for (size_t c = 0; c < copies; ++c) {
          absl::btree_set<size_t> srcs = {in_b};
          if ((rng() % 5) == 0 && prev_n > 1) {
            srcs.insert((in_b + 1) % prev_n);
          }
          map.push_back(std::move(srcs));
        }
      }
      stage_block_counts[s] = map.size();
      stage_out_to_in[s] = std::move(map);
    }

    // Forward image helper: given a block in stage `src_s`'s output space,
    // collect all blocks in the final choice stage's output space whose backward
    // provenance hits that block.
    auto map_block_forward_to_final = [&](size_t src_s, size_t blk) -> absl::btree_set<size_t> {
      absl::btree_set<size_t> cur = {blk};
      for (size_t s = src_s + 1; s < num_choice_stages; ++s) {
        absl::btree_set<size_t> next;
        for (size_t out_b = 0; out_b < stage_out_to_in[s].size(); ++out_b) {
          for (size_t in_b : stage_out_to_in[s][out_b]) {
            if (cur.contains(in_b)) {
              next.insert(out_b);
              break;
            }
          }
        }
        cur = std::move(next);
      }
      return cur;
    };

    std::vector<VarSpec> vars;
    size_t total_space = 1;
    for (size_t s = 0; s < num_choice_stages; ++s) {
      const size_t vars_in_stage = static_cast<size_t>(2 + (rng() % 2));
      for (size_t v = 0; v < vars_in_stage; ++v) {
        size_t alts = (total_space * 3 <= 256 && (rng() % 3) == 0) ? 3u : 2u;
        if (total_space * alts > 256) {
          break;
        }
        total_space *= alts;
        VarSpec spec;
        spec.stage_idx = s;
        spec.choice_id = static_cast<uint64_t>(v);
        spec.num_alts = alts;
        spec.scope.block_indices.insert(static_cast<size_t>(rng() % stage_block_counts[s]));
        if ((rng() % 3) == 0) {
          spec.scope.block_indices.insert(static_cast<size_t>(rng() % stage_block_counts[s]));
        }
        vars.push_back(std::move(spec));
      }
    }
    ASSERT_FALSE(vars.empty());

    const size_t num_clauses = static_cast<size_t>(3 + (rng() % 9));
    std::vector<ClauseSpec> clauses;
    clauses.reserve(num_clauses);
    for (size_t c = 0; c < num_clauses; ++c) {
      const size_t arity = std::min(vars.size(), static_cast<size_t>(1 + (rng() % 3)));
      absl::btree_set<size_t> picked;
      while (picked.size() < arity) {
        picked.insert(static_cast<size_t>(rng() % vars.size()));
      }
      ClauseSpec cl;
      const uint32_t witness_kind = rng() % 15;
      if (witness_kind < 2) {
        cl.witness.is_global_conflict = true;
      }
      for (size_t vi : picked) {
        const size_t bad_val = static_cast<size_t>(rng() % vars[vi].num_alts);
        cl.literals.emplace_back(vi, bad_val);
        if (witness_kind >= 2) {
          // Blame one forward-mapped block in the final stage's output space
          // for each literal's variable, testing backward remapping soundness!
          for (size_t b : vars[vi].scope.block_indices) {
            const absl::btree_set<size_t> fwd = map_block_forward_to_final(vars[vi].stage_idx, b);
            if (!fwd.empty()) {
              cl.witness.blamed_blocks.insert(*fwd.begin());
            }
          }
        }
      }
      clauses.push_back(std::move(cl));
    }

    auto satisfies_all = [&](const std::vector<size_t>& vals) -> bool {
      for (const ClauseSpec& cl : clauses) {
        bool hit = true;
        for (const auto& [vi, bad] : cl.literals) {
          if (vals[vi] != bad) {
            hit = false;
            break;
          }
        }
        if (hit) {
          return false;
        }
      }
      return true;
    };

    bool brute_sat = false;
    std::vector<size_t> probe(vars.size(), 0);
    for (size_t idx = 0; idx < total_space; ++idx) {
      size_t rem = idx;
      for (size_t vi = 0; vi < vars.size(); ++vi) {
        probe[vi] = rem % vars[vi].num_alts;
        rem /= vars[vi].num_alts;
      }
      if (satisfies_all(probe)) {
        brute_sat = true;
        break;
      }
    }

    std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
    for (size_t s = 0; s < num_choice_stages; ++s) {
      stages.push_back(MakePipelineStageAdapter(kStages[s], [s, &vars, &stage_out_to_in](
                                                                const RtlControlFlowGraph& in,
                                                                const StageAssignments& assign) {
        std::vector<size_t> tags(vars.size(), 0);
        for (size_t vi = 0; vi < vars.size(); ++vi) {
          tags[vi] = (vars[vi].stage_idx == s) ? LookupChoiceAssignment(assign, vars[vi].choice_id)
                                               : ReadBlockTag(in, vi);
        }
        StageStepOutput out;
        out.ok = true;
        out.cfg = MakeTaggedCfg(vars.size(), tags, kPasses[s]);
        out.output_block_to_input_blocks = stage_out_to_in[s];
        for (const VarSpec& v : vars) {
          if (v.stage_idx == s) {
            ChoicePoint cp;
            cp.stage = kStages[s];
            cp.choice_id = v.choice_id;
            cp.scope = v.scope;
            cp.num_alternatives = v.num_alts;
            out.choice_points.push_back(std::move(cp));
          }
        }
        return out;
      }));
    }
    stages.push_back(MakePipelineStageAdapter(
        kStages[num_choice_stages],
        [num_choice_stages, &vars, &clauses](const RtlControlFlowGraph& in,
                                             const StageAssignments& /*assign*/) {
          std::vector<size_t> vals(vars.size(), 0);
          for (size_t vi = 0; vi < vars.size(); ++vi) {
            vals[vi] = ReadBlockTag(in, vi);
          }
          StageStepOutput out;
          for (const ClauseSpec& cl : clauses) {
            bool hit = true;
            for (const auto& [vi, bad] : cl.literals) {
              if (vals[vi] != bad) {
                hit = false;
                break;
              }
            }
            if (hit) {
              out.ok = false;
              out.conflict = cl.witness;
              out.conflict.reason = "clause violated under remapped blocks";
              return out;
            }
          }
          out.ok = true;
          out.cfg = in;
          out.cfg.pass = kPasses[num_choice_stages];
          return out;
        }));

    PipelineSolver solver(std::move(stages));
    PipelineSearchOptions opts;
    opts.max_backtracks = 2000;
    opts.max_stage_evaluations = 8000;
    opts.enable_conflict_directed_backjumping = true;

    const RtlControlFlowGraph init_cfg =
        MakeTaggedCfg(vars.size(), std::vector<size_t>(vars.size(), 0), RtlPassKind::kDbr);
    const PipelineSearchResult res = solver.SolveFromCfg(init_cfg, opts);
    ASSERT_EQ(res.ok, brute_sat) << "instance=" << instance << " (CDBJ remapped)";
    if (res.ok) {
      std::vector<size_t> got(vars.size(), 0);
      for (size_t vi = 0; vi < vars.size(); ++vi) {
        got[vi] = LookupChoiceAssignment(res.chosen_assignments.at(kStages[vars[vi].stage_idx]),
                                         vars[vi].choice_id);
      }
      EXPECT_TRUE(satisfies_all(got)) << "instance=" << instance << " returned invalid solution";
    }
  }
}

TEST(PipelineSearchTest, SetsBudgetExhaustedOnBacktrackAndStageEvalLimits) {
  auto make_solver = [](size_t target_alt, size_t num_alts) {
    std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage1DbrSchedule,
        [num_alts](const RtlControlFlowGraph& /*in*/, const StageAssignments& assign) {
          const size_t val = LookupChoiceAssignment(assign, 100);
          StageStepOutput out;
          out.ok = true;
          out.cfg = MakeTaggedCfg(1, {val}, RtlPassKind::kJump2);
          ChoicePoint cp;
          cp.stage = PipelineStage::kStage1DbrSchedule;
          cp.choice_id = 100;
          cp.scope.block_indices = {0};
          cp.num_alternatives = num_alts;
          out.choice_points.push_back(std::move(cp));
          return out;
        }));
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage3Sched2PostReload,
        [target_alt](const RtlControlFlowGraph& in, const StageAssignments& /*assign*/) {
          StageStepOutput out;
          if (ReadBlockTag(in, 0) != target_alt) {
            out.ok = false;
            out.conflict.failing_stage = PipelineStage::kStage3Sched2PostReload;
            out.conflict.blamed_blocks = {0};
            out.conflict.reason = "mismatch";
            return out;
          }
          out.ok = true;
          out.cfg = in;
          out.cfg.pass = RtlPassKind::kGreg;
          return out;
        }));
    return PipelineSolver(std::move(stages));
  };

  const RtlControlFlowGraph init_cfg = MakeTaggedCfg(1, {0}, RtlPassKind::kDbr);

  // 1. Backtrack limit triggers `budget_exhausted == true`.
  {
    const PipelineSolver solver = make_solver(/*target_alt=*/5, /*num_alts=*/6);
    PipelineSearchOptions opts;
    opts.max_backtracks = 2;
    opts.max_stage_evaluations = 100;
    const PipelineSearchResult res = solver.SolveFromCfg(init_cfg, opts);
    EXPECT_FALSE(res.ok);
    EXPECT_TRUE(res.stats.budget_exhausted);
    EXPECT_EQ(res.stats.backtracks, 2u);
  }

  // 2. Stage-evaluation limit triggers `budget_exhausted == true`.
  {
    const PipelineSolver solver = make_solver(/*target_alt=*/5, /*num_alts=*/6);
    PipelineSearchOptions opts;
    opts.max_backtracks = 100;
    opts.max_stage_evaluations = 3;
    const PipelineSearchResult res = solver.SolveFromCfg(init_cfg, opts);
    EXPECT_FALSE(res.ok);
    EXPECT_TRUE(res.stats.budget_exhausted);
    EXPECT_EQ(res.stats.stage_evals, 3u);
  }

  // 3. Clean UNSAT (search space exhausted without hitting budget) leaves `budget_exhausted ==
  // false`.
  {
    const PipelineSolver solver = make_solver(/*target_alt=*/99, /*num_alts=*/3);
    PipelineSearchOptions opts;
    opts.max_backtracks = 100;
    opts.max_stage_evaluations = 100;
    const PipelineSearchResult res = solver.SolveFromCfg(init_cfg, opts);
    EXPECT_FALSE(res.ok);
    EXPECT_FALSE(res.stats.budget_exhausted);
    EXPECT_EQ(res.stats.backtracks, 2u);
  }

  // 4. SAT leaves `budget_exhausted == false`.
  {
    const PipelineSolver solver = make_solver(/*target_alt=*/2, /*num_alts=*/4);
    const PipelineSearchResult res = solver.SolveFromCfg(init_cfg);
    EXPECT_TRUE(res.ok);
    EXPECT_FALSE(res.stats.budget_exhausted);
    EXPECT_EQ(res.stats.backtracks, 2u);
  }
}

TEST(PipelineSearchTest, SingleBlockWitnessConvergesLinearlyAcrossDisjointBlocks) {
  // `K = 5` independent failing blocks, each with `M = 4` alternatives where
  // only `alt == 3` succeeds. Emitting a minimal single-block `ConflictWitness`
  // keeps `conf_keys` disjoint across blocks so CDBJ solves all `K` blocks in
  // exactly `K * (M - 1) = 15` backtracks (`O(K)`), whereas emitting all
  // mismatched blocks simultaneously couples disjoint blocks and blows up.
  constexpr size_t kNumBlocks = 5;
  constexpr size_t kNumAlts = 4;
  constexpr size_t kWinningAlt = 3;

  auto run_with_witness_mode = [&](bool single_block_witness) {
    std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage2Jump2CrossJump,
        [](const RtlControlFlowGraph& /*in*/, const StageAssignments& assign) {
          std::vector<size_t> tags(kNumBlocks, 0);
          StageStepOutput out;
          for (size_t b = 0; b < kNumBlocks; ++b) {
            const uint64_t cid = 1000u + b;
            tags[b] = LookupChoiceAssignment(assign, cid);
            ChoicePoint cp;
            cp.stage = PipelineStage::kStage2Jump2CrossJump;
            cp.choice_id = cid;
            cp.scope.block_indices = {b};
            cp.num_alternatives = kNumAlts;
            out.choice_points.push_back(std::move(cp));
          }
          out.ok = true;
          out.cfg = MakeTaggedCfg(kNumBlocks, tags, RtlPassKind::kSched2);
          return out;
        }));
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage6Sched1PreAlloc,
        [single_block_witness](const RtlControlFlowGraph& in, const StageAssignments& /*assign*/) {
          StageStepOutput out;
          absl::btree_set<size_t> mismatched;
          for (size_t b = 0; b < kNumBlocks; ++b) {
            if (ReadBlockTag(in, b) != kWinningAlt) {
              mismatched.insert(b);
            }
          }
          if (!mismatched.empty()) {
            out.ok = false;
            out.conflict.failing_stage = PipelineStage::kStage6Sched1PreAlloc;
            if (single_block_witness) {
              out.conflict.blamed_blocks = {*mismatched.begin()};
            } else {
              out.conflict.blamed_blocks = std::move(mismatched);
            }
            out.conflict.reason = "replay mismatch";
            return out;
          }
          out.ok = true;
          out.cfg = in;
          out.cfg.pass = RtlPassKind::kCombine;
          return out;
        }));

    PipelineSolver solver(std::move(stages));
    PipelineSearchOptions opts;
    opts.max_backtracks = 64;
    opts.max_stage_evaluations = 256;
    opts.enable_conflict_directed_backjumping = true;
    return solver.SolveFromCfg(
        MakeTaggedCfg(kNumBlocks, std::vector<size_t>(kNumBlocks, 0), RtlPassKind::kDbr), opts);
  };

  const PipelineSearchResult single_res = run_with_witness_mode(/*single_block_witness=*/true);
  ASSERT_TRUE(single_res.ok) << single_res.last_conflict.reason;
  EXPECT_FALSE(single_res.stats.budget_exhausted);
  EXPECT_LE(single_res.stats.backtracks, kNumBlocks * (kNumAlts - 1));
  EXPECT_EQ(single_res.stats.backtracks, kNumBlocks * (kNumAlts - 1));
  for (size_t b = 0; b < kNumBlocks; ++b) {
    EXPECT_EQ(ReadBlockTag(single_res.final_cfg, b), kWinningAlt);
  }

  // Contrast: blaming all failing blocks together couples disjoint blocks and
  // exhausts the 64-backtrack budget (`4^5 - 1 = 1023` states).
  const PipelineSearchResult coupled_res = run_with_witness_mode(/*single_block_witness=*/false);
  EXPECT_FALSE(coupled_res.ok);
  EXPECT_TRUE(coupled_res.stats.budget_exhausted);
}

TEST(PipelineSearchTest, BidirectionalStageGuidanceConvergesAcrossDisjointBlocks) {
  // Stage A (`accepts_order_refinement=true`) emits `output_insn_must_precede`
  // `(0 -> 2)` on each block and reorders each block's 3 insns using
  // `guidance.preferred_input_insn_order`. Stage B inserts a synthetic prefix
  // insn at index 0 (shifting insns `0,1,2 -> 1,2,3`) and records
  // `output_insn_to_input_insn`. Stage C (`accepts_order_refinement=false`)
  // checks that forward `input_insn_must_precede` projects `(0 -> 2)` to
  // `(1 -> 3)` across Stage B, and uses backward `preferred_block_insn_orders`
  // to guide each block from `{A,B,C}` to `{A,C,B}`.
  RtlControlFlowGraph init_cfg;
  init_cfg.pass = RtlPassKind::kSched2;
  for (size_t b = 0; b < 2; ++b) {
    RtlBasicBlock blk;
    blk.id = static_cast<uint32_t>(b);
    blk.instructions = {"i0", "i1", "i2"};
    init_cfg.rpo_blocks.push_back(std::move(blk));
  }

  bool saw_projected_must_precede = false;
  std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
  stages.push_back(MakeGuidedPipelineStageAdapter(
      PipelineStage::kStage3Sched2PostReload,
      [](const RtlControlFlowGraph& in, const StageAssignments& /*assign*/,
         const StageGuidance& guidance) {
        StageStepOutput out;
        out.ok = true;
        out.cfg = in;
        out.cfg.pass = RtlPassKind::kGreg;
        out.output_insn_to_input_insn.resize(in.rpo_blocks.size());
        out.output_insn_must_precede.resize(in.rpo_blocks.size());
        for (size_t b = 0; b < in.rpo_blocks.size(); ++b) {
          std::vector<size_t> perm = {0, 1, 2};
          if (const auto it = guidance.preferred_input_insn_order.find(b);
              it != guidance.preferred_input_insn_order.end() && it->second.size() == 3) {
            perm = it->second;
          }
          std::vector<std::string> reordered;
          std::vector<std::optional<size_t>> prov;
          for (size_t orig : perm) {
            reordered.push_back(in.rpo_blocks[b].instructions[orig]);
            prov.push_back(orig);
          }
          out.cfg.rpo_blocks[b].instructions = std::move(reordered);
          out.output_insn_to_input_insn[b] = std::move(prov);
          out.output_insn_must_precede[b] = {{0, 2}};
        }
        return out;
      },
      /*accepts_order_refinement=*/true));

  stages.push_back(MakePipelineStageAdapter(
      PipelineStage::kStage4GregReload,
      [](const RtlControlFlowGraph& in, const StageAssignments& /*assign*/) {
        StageStepOutput out;
        out.ok = true;
        out.cfg = in;
        out.cfg.pass = RtlPassKind::kLreg;
        out.output_insn_to_input_insn.resize(in.rpo_blocks.size());
        out.output_insn_must_precede.resize(in.rpo_blocks.size());
        for (size_t b = 0; b < in.rpo_blocks.size(); ++b) {
          std::vector<std::string> insns = {"synthetic_prefix"};
          std::vector<std::optional<size_t>> prov = {std::nullopt};
          for (size_t i = 0; i < in.rpo_blocks[b].instructions.size(); ++i) {
            insns.push_back(in.rpo_blocks[b].instructions[i]);
            prov.push_back(i);
          }
          out.cfg.rpo_blocks[b].instructions = std::move(insns);
          out.output_insn_to_input_insn[b] = std::move(prov);
        }
        return out;
      }));

  stages.push_back(MakeGuidedPipelineStageAdapter(
      PipelineStage::kStage6Sched1PreAlloc,
      [&saw_projected_must_precede](const RtlControlFlowGraph& in,
                                    const StageAssignments& /*assign*/,
                                    const StageGuidance& guidance) {
        StageStepOutput out;
        const auto mit = guidance.input_insn_must_precede.find(0);
        if (mit != guidance.input_insn_must_precede.end() && mit->second.size() == 1 &&
            mit->second[0] == std::pair<size_t, size_t>{1, 3}) {
          saw_projected_must_precede = true;
        }
        for (size_t b = 0; b < in.rpo_blocks.size(); ++b) {
          const auto& insns = in.rpo_blocks[b].instructions;
          if (insns.size() != 4 || insns[1] != "i0" || insns[2] != "i2" || insns[3] != "i1") {
            out.ok = false;
            out.conflict.failing_stage = PipelineStage::kStage6Sched1PreAlloc;
            out.conflict.blamed_blocks = {b};
            // Request swapping positions 2 and 3 (indices 1, 3, 2 in Stage C input).
            out.conflict.preferred_block_insn_orders[b] = {{1, 3, 2}};
            out.conflict.reason = absl::StrCat("block ", b, " wants i0,i2,i1");
            return out;
          }
        }
        out.ok = true;
        out.cfg = in;
        out.cfg.pass = RtlPassKind::kCombine;
        return out;
      },
      /*accepts_order_refinement=*/false));

  PipelineSolver solver(std::move(stages));
  const PipelineSearchResult res = solver.SolveFromCfg(init_cfg);
  ASSERT_TRUE(res.ok) << res.last_conflict.reason;
  EXPECT_TRUE(saw_projected_must_precede);
  // One guidance refinement round per disjoint block (`B0`, `B1`).
  EXPECT_EQ(res.stats.backtracks, 2u);
  for (size_t b = 0; b < 2; ++b) {
    EXPECT_EQ(res.final_cfg.rpo_blocks[b].instructions,
              (std::vector<std::string>{"synthetic_prefix", "i0", "i2", "i1"}));
  }
}

TEST(PipelineSearchTest, GuidanceFallbackAndFreshResetOnNonOverridingChoiceFlip) {
  // Stage A emits a non-overriding structural choice (`alt in {0, 1}`).
  // Under `alt == 0`, Stage B rejects every guided order; guidance exhausts,
  // CBJ flips `alt` to `1`, and the solver resets stale guidance history so
  // fresh guidance immediately solves `alt == 1`.
  RtlControlFlowGraph init_cfg;
  init_cfg.pass = RtlPassKind::kSched2;
  RtlBasicBlock blk;
  blk.id = 0;
  blk.instructions = {"a", "b"};
  init_cfg.rpo_blocks.push_back(std::move(blk));

  std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
  stages.push_back(MakeGuidedPipelineStageAdapter(
      PipelineStage::kStage3Sched2PostReload,
      [](const RtlControlFlowGraph& in, const StageAssignments& assign,
         const StageGuidance& guidance) {
        StageStepOutput out;
        out.ok = true;
        out.cfg = in;
        out.cfg.pass = RtlPassKind::kGreg;
        const size_t alt = LookupChoiceAssignment(assign, /*choice_id=*/42);
        ChoicePoint cp;
        cp.stage = PipelineStage::kStage3Sched2PostReload;
        cp.choice_id = 42;
        cp.scope.block_indices = {0};
        cp.num_alternatives = 2;
        cp.overrides_input_order_guidance = false;
        out.choice_points.push_back(std::move(cp));

        std::vector<size_t> perm = {0, 1};
        if (const auto it = guidance.preferred_input_insn_order.find(0);
            it != guidance.preferred_input_insn_order.end() && it->second.size() == 2) {
          perm = it->second;
        }
        std::vector<std::string> insns;
        std::vector<std::optional<size_t>> prov;
        for (size_t idx : perm) {
          insns.push_back(absl::StrCat(in.rpo_blocks[0].instructions[idx], "_alt", alt));
          prov.push_back(idx);
        }
        out.cfg.rpo_blocks[0].instructions = std::move(insns);
        out.output_insn_to_input_insn.resize(1);
        out.output_insn_to_input_insn[0] = std::move(prov);
        return out;
      },
      /*accepts_order_refinement=*/true));

  stages.push_back(MakeGuidedPipelineStageAdapter(
      PipelineStage::kStage6Sched1PreAlloc,
      [](const RtlControlFlowGraph& in, const StageAssignments& /*assign*/,
         const StageGuidance& /*guidance*/) {
        StageStepOutput out;
        const auto& insns = in.rpo_blocks[0].instructions;
        if (insns == std::vector<std::string>{"b_alt1", "a_alt1"}) {
          out.ok = true;
          out.cfg = in;
          out.cfg.pass = RtlPassKind::kCombine;
          return out;
        }
        out.ok = false;
        out.conflict.failing_stage = PipelineStage::kStage6Sched1PreAlloc;
        out.conflict.blamed_blocks = {0};
        out.conflict.preferred_block_insn_orders[0] = {{1, 0}};
        out.conflict.reason = "requires b_alt1 then a_alt1";
        return out;
      },
      /*accepts_order_refinement=*/false));

  PipelineSolver solver(std::move(stages));
  const PipelineSearchResult res = solver.SolveFromCfg(init_cfg);
  ASSERT_TRUE(res.ok) << res.last_conflict.reason;
  EXPECT_GE(res.stats.backtracks, 2u);
  EXPECT_EQ(
      LookupChoiceAssignment(res.chosen_assignments.at(PipelineStage::kStage3Sched2PostReload), 42),
      1u);
  EXPECT_EQ(res.final_cfg.rpo_blocks[0].instructions,
            (std::vector<std::string>{"b_alt1", "a_alt1"}));
}

TEST(PipelineSearchTest, DiscrepancyTwoLdsProbePairsDistinctStagesAndLimitsPerStage) {
  // 4-stage guided pipeline (`S0 -> S1 -> S2 -> S3`):
  // - `S0` emits two 2-alt choices (`id=0` on block 0, `id=1` on block 1).
  // - `S1` is a guided pass-through stage (`accepts_order_refinement = true`).
  // - `S2` emits a wide 40-alt choice (`id=0` on block 0, `> kLdsAltCap = 8`),
  //   which triggers Pass 2 (`lds2`) after Pass 1 (`d=1`) exhausts.
  // - `S3` validates the target combination.
  //
  // Positive: requiring cross-stage pair `(S0.id0 == 1, S2.id0 == 2)` is solved
  // directly by Pass 2 (`lds2`) without ever exploring same-stage pair
  // `(S0.id0 == 1, S0.id1 == 1)` (`max_overlapping_nonzero_choices_per_stage = 1`).
  auto run_scenario = [](bool require_same_stage_s0_pair, size_t max_bt, bool* saw_s0_double_out) {
    *saw_s0_double_out = false;
    auto stage0 = MakeStage0Adapter(
        [saw_s0_double_out](const Stage0FunctionInput& /*in*/, const StageAssignments& assign) {
          const size_t a0 = LookupChoiceAssignment(assign, 0);
          const size_t a1 = LookupChoiceAssignment(assign, 1);
          if (a0 != 0 && a1 != 0) *saw_s0_double_out = true;
          StageStepOutput out;
          out.ok = true;
          out.cfg = MakeTaggedCfg(3, {a0, a1, 0}, RtlPassKind::kDbr);
          for (uint64_t id = 0; id < 2; ++id) {
            ChoicePoint cp;
            cp.stage = PipelineStage::kStage0FinalAndGas;
            cp.choice_id = id;
            cp.scope.block_indices = {0};
            cp.num_alternatives = 2;
            out.choice_points.push_back(std::move(cp));
          }
          return out;
        });

    std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
    stages.push_back(MakeGuidedPipelineStageAdapter(
        PipelineStage::kStage3Sched2PostReload,
        [](const RtlControlFlowGraph& in, const StageAssignments& /*assign*/,
           const StageGuidance& /*guidance*/) {
          StageStepOutput out;
          out.ok = true;
          out.cfg = in;
          out.cfg.pass = RtlPassKind::kGreg;
          return out;
        },
        /*accepts_order_refinement=*/true));
    stages.push_back(
        MakePipelineStageAdapter(PipelineStage::kStage4GregReload,
                                 [](const RtlControlFlowGraph& in, const StageAssignments& assign) {
                                   const size_t a0 = ReadBlockTag(in, 0);
                                   const size_t a1 = ReadBlockTag(in, 1);
                                   const size_t s2 = LookupChoiceAssignment(assign, 0);
                                   StageStepOutput out;
                                   out.ok = true;
                                   out.cfg = MakeTaggedCfg(3, {a0, a1, s2}, RtlPassKind::kLreg);
                                   ChoicePoint cp;
                                   cp.stage = PipelineStage::kStage4GregReload;
                                   cp.choice_id = 0;
                                   cp.scope.block_indices = {0, 1};
                                   cp.num_alternatives = 40;
                                   out.choice_points.push_back(std::move(cp));
                                   return out;
                                 }));
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage5LregLocalAlloc,
        [require_same_stage_s0_pair](const RtlControlFlowGraph& in,
                                     const StageAssignments& /*assign*/) {
          const size_t a0 = ReadBlockTag(in, 0);
          const size_t a1 = ReadBlockTag(in, 1);
          const size_t s2 = ReadBlockTag(in, 2);
          StageStepOutput out;
          const bool ok = require_same_stage_s0_pair ? (a0 == 1 && a1 == 1 && s2 == 0)
                                                     : (a0 == 1 && a1 == 0 && s2 == 2);
          if (ok) {
            out.ok = true;
            out.cfg = in;
            out.cfg.pass = RtlPassKind::kSched;
            return out;
          }
          out.ok = false;
          out.conflict.failing_stage = PipelineStage::kStage5LregLocalAlloc;
          out.conflict.blamed_blocks = {0, 1};
          out.conflict.reason = "pair mismatch";
          return out;
        }));

    PipelineSearchOptions opts;
    opts.max_backtracks = max_bt;
    opts.max_stage_evaluations = 4096;
    opts.enable_conflict_directed_backjumping = true;
    opts.enable_discrepancy_first_probe = true;
    PipelineSolver solver(std::move(stage0), std::move(stages));
    return solver.SolveFromStage0(Stage0FunctionInput{}, opts);
  };

  {
    bool saw_s0_double = false;
    const PipelineSearchResult res =
        run_scenario(/*require_same_stage_s0_pair=*/false, /*max_bt=*/50, &saw_s0_double);
    ASSERT_TRUE(res.ok) << res.last_conflict.reason;
    EXPECT_EQ(
        LookupChoiceAssignment(res.chosen_assignments.at(PipelineStage::kStage0FinalAndGas), 0),
        1u);
    EXPECT_EQ(
        LookupChoiceAssignment(res.chosen_assignments.at(PipelineStage::kStage4GregReload), 0), 2u);
    EXPECT_FALSE(saw_s0_double);
  }

  // Negative: when the only solution needs two simultaneous choices in `S0`
  // (`a0 == 1 && a1 == 1`) under a small budget (`max_bt = 50`, so Pass 3 DFS
  // exhausts inside `S2`'s 40-alt tail before combining `S0`), Pass 2 (`lds2`)
  // refuses same-stage pairs and does not solve it prematurely; increasing
  // `max_bt` allows Pass 3 full DFS to solve it.
  {
    bool saw_s0_double = false;
    const PipelineSearchResult tight =
        run_scenario(/*require_same_stage_s0_pair=*/true, /*max_bt=*/50, &saw_s0_double);
    EXPECT_FALSE(tight.ok);
    EXPECT_FALSE(saw_s0_double);

    bool saw_s0_double_wide = false;
    const PipelineSearchResult wide =
        run_scenario(/*require_same_stage_s0_pair=*/true, /*max_bt=*/256, &saw_s0_double_wide);
    ASSERT_TRUE(wide.ok) << wide.last_conflict.reason;
    EXPECT_TRUE(saw_s0_double_wide);
  }
}

TEST(PipelineSearchTest, NoopSkipProbeLoopEnforcesMaxStageEvaluationsBudget) {
  size_t stage1_calls = 0;
  size_t stage2_calls = 0;
  std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
  stages.push_back(MakeGuidedPipelineStageAdapter(
      PipelineStage::kStage3Sched2PostReload,
      [&stage1_calls](const RtlControlFlowGraph& in, const StageAssignments& /*assign*/,
                      const StageGuidance& /*guidance*/) {
        ++stage1_calls;
        StageStepOutput out;
        out.ok = true;
        out.cfg = in;
        out.cfg.pass = RtlPassKind::kGreg;
        return out;
      },
      /*accepts_order_refinement=*/true));
  stages.push_back(MakePipelineStageAdapter(
      PipelineStage::kStage4GregReload,
      [&stage2_calls](const RtlControlFlowGraph& /*in*/, const StageAssignments& /*assign*/) {
        ++stage2_calls;
        StageStepOutput out;
        out.ok = false;
        out.conflict.failing_stage = PipelineStage::kStage4GregReload;
        out.conflict.blamed_blocks = {0};
        out.conflict.reason = "always-noop-guidance";
        for (size_t k = 1; k <= 10; ++k) {
          out.conflict.preferred_block_insn_orders[0].push_back({k, 0});
        }
        return out;
      }));

  PipelineSolver solver(std::move(stages));
  PipelineSearchOptions opts;
  opts.max_stage_evaluations = 5;
  opts.max_backtracks = 64;
  opts.enable_discrepancy_first_probe = false;
  const PipelineSearchResult res = solver.SolveFromCfg(MakeTaggedCfg(1, {0}), opts);
  EXPECT_FALSE(res.ok);
  EXPECT_TRUE(res.stats.budget_exhausted);
  EXPECT_EQ(res.stats.stage_evals, 5u);
  EXPECT_EQ(stage1_calls + stage2_calls, res.stats.stage_evals);
  EXPECT_EQ(res.stats.per_stage_evals.at(PipelineStage::kStage3Sched2PostReload), stage1_calls);
  EXPECT_EQ(res.stats.per_stage_evals.at(PipelineStage::kStage4GregReload), stage2_calls);
}

TEST(PipelineSearchTest,
     MultiBlockEmptyOrderConflictWithActiveCoBlamedGuidanceDoesNotRecordSpuriousNogood) {
  // Stage 0 exposes `c_global` on block 2 (2 alts; alt=1 is the unique valid
  // solution with `c_b1=0` and default block orders).
  // Stage 1 (guided) exposes `c_b1` on block 1 (2 alts) and applies
  // `preferred_input_insn_order` on blocks 0 and 1.
  // Under `c_global=0`:
  //   1. `(b0=0, b1=0)` -> Stage 2 fails on `{0}` preferring `b0=1`.
  //   2. `(b0=1, b1=0)` -> Stage 2 fails on `{1}` preferring `b1=1`.
  //   3. `(b0=1, b1=1)` -> Stage 2 fails on `{0, 1}` with empty preferred
  //      orders: `TryApplyInputOrderGuidance` reverts `b1` (last guided) while
  //      `b0=1` remains active. Recording an assignment-only nogood `{c_b1=0}`
  //      here would falsely prune the unique solution `(c_global=1, c_b1=0)`
  //      after `c_global` flips and clears Stage 1 guidance.
  auto stage0 =
      MakeStage0Adapter([](const Stage0FunctionInput& /*in*/, const StageAssignments& assign) {
        const size_t c_global = LookupChoiceAssignment(assign, 100);
        StageStepOutput out;
        out.ok = true;
        out.cfg = MakeTaggedCfg(3, {0, 0, c_global}, RtlPassKind::kDbr);
        ChoicePoint cp;
        cp.stage = PipelineStage::kStage0FinalAndGas;
        cp.choice_id = 100;
        cp.scope.block_indices = {2};
        cp.num_alternatives = 2;
        out.choice_points.push_back(std::move(cp));
        return out;
      });
  std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
  stages.push_back(MakeGuidedPipelineStageAdapter(
      PipelineStage::kStage3Sched2PostReload,
      [](const RtlControlFlowGraph& in, const StageAssignments& assign,
         const StageGuidance& guidance) {
        const size_t g0 = guidance.preferred_input_insn_order.contains(0) ? 1u : 0u;
        const size_t g1 = guidance.preferred_input_insn_order.contains(1) ? 1u : 0u;
        const size_t c_b1 = LookupChoiceAssignment(assign, 200);
        const size_t c_global = ReadBlockTag(in, 2);
        StageStepOutput out;
        out.ok = true;
        out.cfg = MakeTaggedCfg(3, {g0, g1 * 10u + c_b1, c_global}, RtlPassKind::kGreg);
        ChoicePoint cp;
        cp.stage = PipelineStage::kStage3Sched2PostReload;
        cp.choice_id = 200;
        cp.scope.block_indices = {1};
        cp.num_alternatives = 2;
        out.choice_points.push_back(std::move(cp));
        return out;
      },
      /*accepts_order_refinement=*/true));
  stages.push_back(MakePipelineStageAdapter(
      PipelineStage::kStage4GregReload,
      [](const RtlControlFlowGraph& in, const StageAssignments& /*assign*/) {
        const size_t g0 = ReadBlockTag(in, 0);
        const size_t b1_tag = ReadBlockTag(in, 1);
        const size_t g1 = b1_tag / 10u;
        const size_t c_b1 = b1_tag % 10u;
        const size_t c_global = ReadBlockTag(in, 2);
        StageStepOutput out;
        if (c_global == 1u && c_b1 == 0u && g0 == 1u && g1 == 0u) {
          out.ok = true;
          out.cfg = in;
          out.cfg.pass = RtlPassKind::kLreg;
          return out;
        }
        out.ok = false;
        out.conflict.failing_stage = PipelineStage::kStage4GregReload;
        if (c_global == 0u && c_b1 == 0u && g0 == 0u && g1 == 0u) {
          out.conflict.blamed_blocks = {0};
          out.conflict.preferred_block_insn_orders[0] = {{1, 0}};
          out.conflict.reason = "guide b0";
        } else if (c_global == 0u && c_b1 == 0u && g0 == 1u && g1 == 0u) {
          out.conflict.blamed_blocks = {1};
          out.conflict.preferred_block_insn_orders[1] = {{1, 0}};
          out.conflict.reason = "guide b1";
        } else if (c_global == 0u && c_b1 == 0u && g0 == 1u && g1 == 1u) {
          out.conflict.blamed_blocks = {0, 1};
          out.conflict.reason = "multi-block empty-order conflict while b0 guided";
        } else {
          out.conflict.blamed_blocks = {2};
          out.conflict.reason = "need c_global=1";
        }
        return out;
      }));

  PipelineSolver solver(std::move(stage0), std::move(stages));
  PipelineSearchOptions opts;
  opts.enable_conflict_directed_backjumping = true;
  opts.enable_discrepancy_first_probe = false;
  const PipelineSearchResult res = solver.SolveFromStage0(Stage0FunctionInput{}, opts);
  ASSERT_TRUE(res.ok) << res.last_conflict.reason;
  EXPECT_EQ(
      LookupChoiceAssignment(res.chosen_assignments.at(PipelineStage::kStage0FinalAndGas), 100),
      1u);
  EXPECT_EQ(LookupChoiceAssignment(
                res.chosen_assignments.at(PipelineStage::kStage3Sched2PostReload), 200),
            0u);
}

TEST(PipelineSearchTest, DiscrepancyThreeLdsProbeTriplesDistinctStagesBeforeWideTail) {
  // 3 distinct choice stages (`Stage 0`: 2 alts, `Stage 2`: 40-alt wide tail,
  // `Stage 3`: 4 alts) where the unique solution is the discrepancy-3 triple
  // `(s0=1, s2=1, s3=1)` across distinct stages. Pass 2b (`lds3`) must solve
  // it under a small backtrack cap (`max_backtracks = 60`) without starving
  // behind Stage 2's 40-alt wide tail; negative contrast verifies unrestricted
  // DFS (`enable_discrepancy_first_probe = false`) exhausts the same budget.
  auto run_scenario = [](bool enable_lds) {
    auto stage0 =
        MakeStage0Adapter([](const Stage0FunctionInput& /*in*/, const StageAssignments& assign) {
          const size_t s0 = LookupChoiceAssignment(assign, 0);
          StageStepOutput out;
          out.ok = true;
          out.cfg = MakeTaggedCfg(3, {s0, 0, 0}, RtlPassKind::kDbr);
          ChoicePoint cp;
          cp.stage = PipelineStage::kStage0FinalAndGas;
          cp.choice_id = 0;
          cp.scope.block_indices = {0};
          cp.num_alternatives = 2;
          out.choice_points.push_back(std::move(cp));
          return out;
        });
    std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
    stages.push_back(
        MakePipelineStageAdapter(PipelineStage::kStage2Jump2CrossJump,
                                 [](const RtlControlFlowGraph& in, const StageAssignments& assign) {
                                   const size_t s0 = ReadBlockTag(in, 0);
                                   const size_t s2 = LookupChoiceAssignment(assign, 0);
                                   StageStepOutput out;
                                   out.ok = true;
                                   out.cfg = MakeTaggedCfg(3, {s0, s2, 0}, RtlPassKind::kSched2);
                                   ChoicePoint cp;
                                   cp.stage = PipelineStage::kStage2Jump2CrossJump;
                                   cp.choice_id = 0;
                                   cp.scope.block_indices = {0};
                                   cp.num_alternatives = 40;
                                   out.choice_points.push_back(std::move(cp));
                                   return out;
                                 }));
    stages.push_back(MakeGuidedPipelineStageAdapter(
        PipelineStage::kStage3Sched2PostReload,
        [](const RtlControlFlowGraph& in, const StageAssignments& assign,
           const StageGuidance& /*guidance*/) {
          const size_t s0 = ReadBlockTag(in, 0);
          const size_t s2 = ReadBlockTag(in, 1);
          const size_t s3 = LookupChoiceAssignment(assign, 0);
          StageStepOutput out;
          out.ok = true;
          out.cfg = MakeTaggedCfg(3, {s0, s2, s3}, RtlPassKind::kGreg);
          ChoicePoint cp;
          cp.stage = PipelineStage::kStage3Sched2PostReload;
          cp.choice_id = 0;
          cp.scope.block_indices = {0};
          cp.num_alternatives = 4;
          out.choice_points.push_back(std::move(cp));
          return out;
        },
        /*accepts_order_refinement=*/true));
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage4GregReload,
        [](const RtlControlFlowGraph& in, const StageAssignments& /*assign*/) {
          const size_t s0 = ReadBlockTag(in, 0);
          const size_t s2 = ReadBlockTag(in, 1);
          const size_t s3 = ReadBlockTag(in, 2);
          StageStepOutput out;
          if (s0 == 1u && s2 == 1u && s3 == 1u) {
            out.ok = true;
            out.cfg = in;
            out.cfg.pass = RtlPassKind::kLreg;
            return out;
          }
          out.ok = false;
          out.conflict.failing_stage = PipelineStage::kStage4GregReload;
          out.conflict.blamed_blocks = {0};
          out.conflict.reason = "triple mismatch";
          return out;
        }));

    PipelineSearchOptions opts;
    opts.max_backtracks = 60;
    opts.max_stage_evaluations = 4096;
    opts.enable_conflict_directed_backjumping = true;
    opts.enable_discrepancy_first_probe = enable_lds;
    PipelineSolver solver(std::move(stage0), std::move(stages));
    return solver.SolveFromStage0(Stage0FunctionInput{}, opts);
  };

  const PipelineSearchResult with_lds = run_scenario(/*enable_lds=*/true);
  ASSERT_TRUE(with_lds.ok) << with_lds.last_conflict.reason;
  EXPECT_EQ(
      LookupChoiceAssignment(with_lds.chosen_assignments.at(PipelineStage::kStage0FinalAndGas), 0),
      1u);
  EXPECT_EQ(LookupChoiceAssignment(
                with_lds.chosen_assignments.at(PipelineStage::kStage2Jump2CrossJump), 0),
            1u);
  EXPECT_EQ(LookupChoiceAssignment(
                with_lds.chosen_assignments.at(PipelineStage::kStage3Sched2PostReload), 0),
            1u);

  const PipelineSearchResult no_lds = run_scenario(/*enable_lds=*/false);
  EXPECT_FALSE(no_lds.ok);
  EXPECT_TRUE(no_lds.stats.budget_exhausted);
}

TEST(PipelineSearchTest, MultiGuidedStagesFallbackAndSkipOrderBudget) {
  // Positive: two upstream guidance-capable stages (Stage 3 and Stage 6) ahead
  // of Stage 7. Stage 6 cannot satisfy Stage 7's preferred permutation (it
  // produces a noop), so the solver must keep emitting preferred orders (NOT
  // suppress them via `skip_order_guidance_blocks`), fall back to Stage 3,
  // apply Stage 3's guided permutation, and clear Stage 6's stale guidance.
  {
    auto stage0 =
        MakeStage0Adapter([](const Stage0FunctionInput& /*in*/, const StageAssignments& /*a*/) {
          StageStepOutput out;
          out.ok = true;
          out.cfg = MakeTaggedCfg(1, {0}, RtlPassKind::kDbr);
          out.cfg.rpo_blocks[0].instructions = {
              "(set (reg:SI 10) (const_int 1))",
              "(set (reg:SI 11) (const_int 2))",
          };
          out.cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
          return out;
        });
    bool saw_stage3_guided = false;
    bool stage7_ever_skipped_before_stage3 = false;
    std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
    stages.push_back(MakeGuidedPipelineStageAdapter(
        PipelineStage::kStage3Sched2PostReload,
        [&](const RtlControlFlowGraph& in, const StageAssignments& /*a*/,
            const StageGuidance& guidance) {
          StageStepOutput out;
          out.ok = true;
          out.cfg = in;
          out.cfg.pass = RtlPassKind::kGreg;
          const auto git = guidance.preferred_input_insn_order.find(0);
          if (git != guidance.preferred_input_insn_order.end() &&
              git->second == std::vector<size_t>({1, 0})) {
            saw_stage3_guided = true;
            std::swap(out.cfg.rpo_blocks[0].instructions[0], out.cfg.rpo_blocks[0].instructions[1]);
            out.cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
          }
          return out;
        },
        /*accepts_order_refinement=*/true));
    stages.push_back(MakeGuidedPipelineStageAdapter(
        PipelineStage::kStage6Sched1PreAlloc,
        [](const RtlControlFlowGraph& in, const StageAssignments& /*a*/,
           const StageGuidance& /*guidance*/) {
          // Intentionally ignores guidance (noop) to force fallback to Stage 3.
          StageStepOutput out;
          out.ok = true;
          out.cfg = in;
          out.cfg.pass = RtlPassKind::kCombine;
          return out;
        },
        /*accepts_order_refinement=*/true));
    stages.push_back(MakeGuidedPipelineStageAdapter(
        PipelineStage::kStage7Combine,
        [&](const RtlControlFlowGraph& in, const StageAssignments& /*a*/,
            const StageGuidance& guidance) {
          StageStepOutput out;
          if (in.rpo_blocks[0].instructions[0] == "(set (reg:SI 11) (const_int 2))") {
            out.ok = true;
            out.cfg = in;
            out.cfg.pass = RtlPassKind::kFlow;
            return out;
          }
          if (guidance.skip_order_guidance_blocks.contains(0)) {
            stage7_ever_skipped_before_stage3 = true;
          }
          out.ok = false;
          out.conflict.failing_stage = PipelineStage::kStage7Combine;
          out.conflict.blamed_blocks = {0};
          if (!guidance.skip_order_guidance_blocks.contains(0)) {
            out.conflict.preferred_block_insn_orders[0] = {{1, 0}};
          }
          out.conflict.reason = "needs swapped order";
          return out;
        },
        /*accepts_order_refinement=*/false));

    PipelineSolver solver(std::move(stage0), std::move(stages));
    const PipelineSearchResult res = solver.SolveFromStage0(Stage0FunctionInput{});
    ASSERT_TRUE(res.ok) << res.last_conflict.reason;
    EXPECT_TRUE(saw_stage3_guided);
    EXPECT_FALSE(stage7_ever_skipped_before_stage3);
  }

  // Negative: when BOTH upstream guided stages exhaust their order budgets on
  // block 0 and an unrelated choice on block 1 advances, `ClearDownstreamStageGuidance`
  // preserves block 0's exhausted state and Stage 7 receives
  // `skip_order_guidance_blocks.contains(0)` (and NOT block 1).
  {
    auto stage0 =
        MakeStage0Adapter([](const Stage0FunctionInput& /*in*/, const StageAssignments& assign) {
          StageStepOutput out;
          out.ok = true;
          out.cfg = MakeTaggedCfg(2, {0, LookupChoiceAssignment(assign, 0)}, RtlPassKind::kDbr);
          out.cfg.rpo_blocks[0].instructions = {
              "(set (reg:SI 10) (const_int 1))",
              "(set (reg:SI 11) (const_int 2))",
          };
          out.cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
          ChoicePoint cp;
          cp.stage = PipelineStage::kStage0FinalAndGas;
          cp.choice_id = 0;
          cp.scope.block_indices = {1};
          cp.num_alternatives = 2;
          out.choice_points.push_back(std::move(cp));
          return out;
        });
    bool saw_stage6_skip_b0_when_stage3_exhausted = false;
    bool saw_skip_b0_after_both_exhausted = false;
    bool saw_skip_b1 = false;
    std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
    stages.push_back(MakeGuidedPipelineStageAdapter(
        PipelineStage::kStage3Sched2PostReload,
        [](const RtlControlFlowGraph& in, const StageAssignments& /*a*/,
           const StageGuidance& /*guidance*/) {
          StageStepOutput out;
          out.ok = true;
          out.cfg = in;
          out.cfg.pass = RtlPassKind::kGreg;
          return out;
        },
        /*accepts_order_refinement=*/true));
    stages.push_back(MakeGuidedPipelineStageAdapter(
        PipelineStage::kStage6Sched1PreAlloc,
        [&](const RtlControlFlowGraph& in, const StageAssignments& /*a*/,
            const StageGuidance& guidance) {
          if (guidance.skip_order_guidance_blocks.contains(0)) {
            saw_stage6_skip_b0_when_stage3_exhausted = true;
          }
          StageStepOutput out;
          out.ok = true;
          out.cfg = in;
          out.cfg.pass = RtlPassKind::kCombine;
          return out;
        },
        /*accepts_order_refinement=*/true));
    stages.push_back(MakeGuidedPipelineStageAdapter(
        PipelineStage::kStage7Combine,
        [&](const RtlControlFlowGraph& in, const StageAssignments& /*a*/,
            const StageGuidance& guidance) {
          StageStepOutput out;
          if (guidance.skip_order_guidance_blocks.contains(0)) {
            saw_skip_b0_after_both_exhausted = true;
          }
          if (guidance.skip_order_guidance_blocks.contains(1)) {
            saw_skip_b1 = true;
          }
          out.ok = false;
          out.conflict.failing_stage = PipelineStage::kStage7Combine;
          out.conflict.blamed_blocks = {0, 1};
          if (!guidance.skip_order_guidance_blocks.contains(0)) {
            out.conflict.preferred_block_insn_orders[0] = {{1, 0}};
          }
          out.conflict.reason = "always fails";
          return out;
        },
        /*accepts_order_refinement=*/false));

    PipelineSearchOptions opts;
    opts.enable_discrepancy_first_probe = false;
    PipelineSolver solver(std::move(stage0), std::move(stages));
    const PipelineSearchResult res = solver.SolveFromStage0(Stage0FunctionInput{}, opts);
    EXPECT_FALSE(res.ok);
    EXPECT_TRUE(saw_stage6_skip_b0_when_stage3_exhausted);
    EXPECT_TRUE(saw_skip_b0_after_both_exhausted);
    EXPECT_FALSE(saw_skip_b1);
  }
}

TEST(PipelineSearchTest, DeadNoteOrderGuidanceAppliesAndSkipsDuplicatePermutations) {
  // Positive: downstream `ConflictWitness::preferred_block_dead_note_orders` is
  // delivered as `StageGuidance::preferred_output_dead_note_orders` to the
  // immediate predecessor stage without touching unrelated blocks, converging
  // in 1 backtrack.
  {
    auto stage0 =
        MakeStage0Adapter([](const Stage0FunctionInput& /*in*/, const StageAssignments& /*a*/) {
          StageStepOutput out;
          out.ok = true;
          out.cfg = MakeTaggedCfg(2, {0, 0}, RtlPassKind::kDbr);
          return out;
        });
    bool saw_b1_dead_guidance = false;
    std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
    stages.push_back(MakeGuidedPipelineStageAdapter(
        PipelineStage::kStage6Sched1PreAlloc,
        [&](const RtlControlFlowGraph& in, const StageAssignments& /*a*/,
            const StageGuidance& guidance) {
          StageStepOutput out;
          out.ok = true;
          out.cfg = in;
          out.cfg.pass = RtlPassKind::kCombine;
          if (guidance.preferred_output_dead_note_orders.contains(1)) {
            saw_b1_dead_guidance = true;
          }
          const auto bit = guidance.preferred_output_dead_note_orders.find(0);
          if (bit != guidance.preferred_output_dead_note_orders.end()) {
            const auto iit = bit->second.find(0);
            if (iit != bit->second.end() && iit->second == std::vector<int>{76, 72}) {
              out.cfg.rpo_blocks[0].instructions[0] =
                  "(set (reg:SI 10) (const_int 1)) (expr_list:REG_DEAD (reg:SI 76) "
                  "(expr_list:REG_DEAD (reg:SI 72) (nil)))";
              out.cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
            }
          }
          return out;
        },
        /*accepts_order_refinement=*/false));
    stages.push_back(MakeGuidedPipelineStageAdapter(
        PipelineStage::kStage7Combine,
        [](const RtlControlFlowGraph& in, const StageAssignments& /*a*/,
           const StageGuidance& /*g*/) {
          StageStepOutput out;
          if (in.rpo_blocks[0].instructions[0].find(
                  "REG_DEAD (reg:SI 76) (expr_list:REG_DEAD (reg:SI 72)") != std::string::npos) {
            out.ok = true;
            out.cfg = in;
            out.cfg.pass = RtlPassKind::kFlow;
            return out;
          }
          out.ok = false;
          out.conflict.failing_stage = PipelineStage::kStage7Combine;
          out.conflict.blamed_blocks = {0};
          out.conflict.preferred_block_dead_note_orders[0][0] = {76, 72};
          out.conflict.reason = "dead note order diff";
          return out;
        },
        /*accepts_order_refinement=*/false));

    PipelineSolver solver(std::move(stage0), std::move(stages));
    const PipelineSearchResult res = solver.SolveFromStage0(Stage0FunctionInput{});
    ASSERT_TRUE(res.ok) << res.last_conflict.reason;
    EXPECT_EQ(res.stats.backtracks, 1u);
    EXPECT_FALSE(saw_b1_dead_guidance);
  }

  // Negative: when the immediate predecessor ignores a repeated dead-note order
  // request, `seen_dead_note_guidance` deduplicates it so the solver falls
  // through cleanly to UNSAT instead of looping.
  {
    auto stage0 =
        MakeStage0Adapter([](const Stage0FunctionInput& /*in*/, const StageAssignments& /*a*/) {
          StageStepOutput out;
          out.ok = true;
          out.cfg = MakeTaggedCfg(1, {0}, RtlPassKind::kDbr);
          return out;
        });
    size_t stage6_evals = 0;
    std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
    stages.push_back(MakeGuidedPipelineStageAdapter(
        PipelineStage::kStage6Sched1PreAlloc,
        [&](const RtlControlFlowGraph& in, const StageAssignments& /*a*/,
            const StageGuidance& /*g*/) {
          ++stage6_evals;
          StageStepOutput out;
          out.ok = true;
          out.cfg = in;
          out.cfg.pass = RtlPassKind::kCombine;
          return out;
        },
        /*accepts_order_refinement=*/false));
    stages.push_back(MakeGuidedPipelineStageAdapter(
        PipelineStage::kStage7Combine,
        [](const RtlControlFlowGraph& /*in*/, const StageAssignments& /*a*/,
           const StageGuidance& /*g*/) {
          StageStepOutput out;
          out.ok = false;
          out.conflict.failing_stage = PipelineStage::kStage7Combine;
          out.conflict.blamed_blocks = {0};
          out.conflict.preferred_block_dead_note_orders[0][0] = {76, 72};
          out.conflict.reason = "always disagrees";
          return out;
        },
        /*accepts_order_refinement=*/false));

    PipelineSolver solver(std::move(stage0), std::move(stages));
    const PipelineSearchResult res = solver.SolveFromStage0(Stage0FunctionInput{});
    EXPECT_FALSE(res.ok);
    EXPECT_FALSE(res.stats.budget_exhausted);
    EXPECT_EQ(stage6_evals, 2u);
  }
}

TEST(PipelineSearchTest, UntriedDeeperChoicePreservesUpstreamActiveGuidanceAndMultiChoiceLds3) {
  // 1. Positive A + B (`HasUpstreamActiveOrderGuidanceFromEarlierStage`):
  //    - Stage 3 is guided (`accepts_order_refinement = true`).
  //    - Stage 5 is unguided with a 2-alt choice (`id = 500`, `alt 0 -> 1`).
  //    - Stage 6 requires TWO guidance rounds on Stage 3 (`[0,1,2] -> [1,0,2] ->
  //      [2,1,0]`) to pass: Stage 5's untried choice MUST NOT interrupt Stage 6's
  //      same-stage multi-round convergence (Positive A).
  //    - Once Stage 6 passes (`guidance_source_stage[3][0] == Stage 6 < Stage 7`),
  //      Stage 7 fails needing Stage 5 `alt = 1` while proposing a conflicting
  //      order `{0, 1, 2}`: Stage 5 MUST advance to `alt = 1` BEFORE clobbering
  //      Stage 3's Stage-6-converged order `[2,1,0]` (Positive B).
  {
    auto stage0 =
        MakeStage0Adapter([](const Stage0FunctionInput& /*in*/, const StageAssignments& /*a*/) {
          StageStepOutput out;
          out.ok = true;
          out.cfg = MakeTaggedCfg(1, {0}, RtlPassKind::kDbr);
          out.cfg.rpo_blocks[0].instructions = {
              "(set (reg:SI 10) (const_int 1))",
              "(set (reg:SI 11) (const_int 2))",
              "(set (reg:SI 12) (const_int 3))",
          };
          out.cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
          return out;
        });
    bool stage5_interrupted_stage6_convergence = false;
    bool stage3_reverted_before_stage5_alt1 = false;
    bool saw_stage6_pass = false;
    bool saw_stage5_alt1 = false;
    std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
    stages.push_back(MakeGuidedPipelineStageAdapter(
        PipelineStage::kStage3Sched2PostReload,
        [&](const RtlControlFlowGraph& in, const StageAssignments& /*a*/,
            const StageGuidance& guidance) {
          StageStepOutput out;
          out.ok = true;
          out.cfg = in;
          out.cfg.pass = RtlPassKind::kGreg;
          out.output_insn_to_input_insn = {{0, 1, 2}};
          const auto it = guidance.preferred_input_insn_order.find(0);
          if (it != guidance.preferred_input_insn_order.end() && it->second.size() == 3) {
            if (saw_stage6_pass && !saw_stage5_alt1 && it->second != std::vector<size_t>{2, 1, 0}) {
              stage3_reverted_before_stage5_alt1 = true;
            }
            out.cfg.rpo_blocks[0].instructions = {
                in.rpo_blocks[0].instructions[it->second[0]],
                in.rpo_blocks[0].instructions[it->second[1]],
                in.rpo_blocks[0].instructions[it->second[2]],
            };
            out.cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
            out.output_insn_to_input_insn = {{it->second[0], it->second[1], it->second[2]}};
          }
          return out;
        },
        /*accepts_order_refinement=*/true));
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage5LregLocalAlloc,
        [&](const RtlControlFlowGraph& in, const StageAssignments& assign) {
          const size_t alt = LookupChoiceAssignment(assign, 500);
          if (alt == 1) {
            if (!saw_stage6_pass) {
              stage5_interrupted_stage6_convergence = true;
            }
            saw_stage5_alt1 = true;
          }
          StageStepOutput out;
          out.ok = true;
          out.cfg = in;
          out.cfg.pass = RtlPassKind::kSched;
          out.output_insn_to_input_insn = {{0, 1, 2}};
          if (alt == 1) {
            out.cfg.sideband.reg_n_sets[99] = 1;
          }
          ChoicePoint cp;
          cp.stage = PipelineStage::kStage5LregLocalAlloc;
          cp.choice_id = 500;
          cp.scope.block_indices = {0};
          cp.num_alternatives = 2;
          out.choice_points.push_back(std::move(cp));
          return out;
        }));
    stages.push_back(MakeGuidedPipelineStageAdapter(
        PipelineStage::kStage6Sched1PreAlloc,
        [&](const RtlControlFlowGraph& in, const StageAssignments& /*a*/,
            const StageGuidance& /*g*/) {
          StageStepOutput out;
          const auto& insns = in.rpo_blocks[0].instructions;
          if (insns[0] == "(set (reg:SI 12) (const_int 3))" &&
              insns[1] == "(set (reg:SI 11) (const_int 2))") {
            saw_stage6_pass = true;
            out.ok = true;
            out.cfg = in;
            out.cfg.pass = RtlPassKind::kCombine;
            out.output_insn_to_input_insn = {{0, 1, 2}};
            return out;
          }
          out.ok = false;
          out.conflict.failing_stage = PipelineStage::kStage6Sched1PreAlloc;
          out.conflict.blamed_blocks = {0};
          if (insns[0] == "(set (reg:SI 10) (const_int 1))") {
            out.conflict.preferred_block_insn_orders[0] = {{1, 0, 2}};
          } else {
            out.conflict.preferred_block_insn_orders[0] = {{2, 0, 1}};
          }
          out.conflict.reason = "stage6 convergence step";
          return out;
        },
        /*accepts_order_refinement=*/false));
    stages.push_back(MakeGuidedPipelineStageAdapter(
        PipelineStage::kStage7Combine,
        [](const RtlControlFlowGraph& in, const StageAssignments& /*a*/,
           const StageGuidance& /*g*/) {
          StageStepOutput out;
          const bool converged =
              in.rpo_blocks[0].instructions[0] == "(set (reg:SI 12) (const_int 3))";
          const bool has_alt1 = in.sideband.reg_n_sets.contains(99);
          if (converged && has_alt1) {
            out.ok = true;
            out.cfg = in;
            out.cfg.pass = RtlPassKind::kFlow;
            return out;
          }
          out.ok = false;
          out.conflict.failing_stage = PipelineStage::kStage7Combine;
          out.conflict.blamed_blocks = {0};
          out.conflict.preferred_block_insn_orders[0] = {{2, 1, 0}};
          out.conflict.reason = "needs stage5 alt 1";
          return out;
        },
        /*accepts_order_refinement=*/false));

    PipelineSearchOptions opts;
    opts.enable_discrepancy_first_probe = false;
    PipelineSolver solver(std::move(stage0), std::move(stages));
    const PipelineSearchResult res = solver.SolveFromStage0(Stage0FunctionInput{}, opts);
    ASSERT_TRUE(res.ok) << res.last_conflict.reason;
    EXPECT_TRUE(saw_stage6_pass);
    EXPECT_TRUE(saw_stage5_alt1);
    EXPECT_FALSE(stage5_interrupted_stage6_convergence);
    EXPECT_FALSE(stage3_reverted_before_stage5_alt1);
    EXPECT_EQ(LookupChoiceAssignment(
                  res.chosen_assignments.at(PipelineStage::kStage5LregLocalAlloc), 500),
              1u);
  }

  // 2. Positive: bounded discrepancy-3 LDS (`max_alts_by_stage.size() >= 3`,
  //    `max_alts_per_choice = kLdsAltCap = 8`) solves a 3-stage discrepancy
  //    triple `(Stage 1 alt = 7, Stage 2 alt = 1, Stage 3 alt = 1)` where Stage 3
  //    has a wide (>8 alts) 24-alt tail, without burning budget in Stage 3's tail.
  {
    auto stage0 =
        MakeStage0Adapter([](const Stage0FunctionInput& /*in*/, const StageAssignments& /*a*/) {
          StageStepOutput out;
          out.ok = true;
          out.cfg = MakeTaggedCfg(1, {0}, RtlPassKind::kDbr);
          return out;
        });
    std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
    stages.push_back(
        MakePipelineStageAdapter(PipelineStage::kStage1DbrSchedule,
                                 [](const RtlControlFlowGraph& in, const StageAssignments& assign) {
                                   const size_t a = LookupChoiceAssignment(assign, 100);
                                   StageStepOutput out;
                                   out.ok = true;
                                   out.cfg = in;
                                   out.cfg.pass = RtlPassKind::kJump2;
                                   out.cfg.sideband.reg_n_sets[100] = static_cast<int>(a);
                                   ChoicePoint cp_a;
                                   cp_a.stage = PipelineStage::kStage1DbrSchedule;
                                   cp_a.choice_id = 100;
                                   cp_a.scope.block_indices = {0};
                                   cp_a.num_alternatives = 8;
                                   out.choice_points.push_back(std::move(cp_a));
                                   return out;
                                 }));
    stages.push_back(
        MakePipelineStageAdapter(PipelineStage::kStage2Jump2CrossJump,
                                 [](const RtlControlFlowGraph& in, const StageAssignments& assign) {
                                   const size_t b = LookupChoiceAssignment(assign, 200);
                                   StageStepOutput out;
                                   out.ok = true;
                                   out.cfg = in;
                                   out.cfg.pass = RtlPassKind::kSched2;
                                   out.cfg.sideband.reg_n_sets[200] = static_cast<int>(b);
                                   ChoicePoint cp_b;
                                   cp_b.stage = PipelineStage::kStage2Jump2CrossJump;
                                   cp_b.choice_id = 200;
                                   cp_b.scope.block_indices = {0};
                                   cp_b.num_alternatives = 2;
                                   out.choice_points.push_back(std::move(cp_b));
                                   return out;
                                 }));
    stages.push_back(MakeGuidedPipelineStageAdapter(
        PipelineStage::kStage3Sched2PostReload,
        [](const RtlControlFlowGraph& in, const StageAssignments& assign,
           const StageGuidance& /*g*/) {
          const size_t c = LookupChoiceAssignment(assign, 300);
          StageStepOutput out;
          out.ok = true;
          out.cfg = in;
          out.cfg.pass = RtlPassKind::kGreg;
          out.cfg.sideband.reg_n_sets[300] = static_cast<int>(c);
          ChoicePoint cp_c;
          cp_c.stage = PipelineStage::kStage3Sched2PostReload;
          cp_c.choice_id = 300;
          cp_c.scope.block_indices = {0};
          cp_c.num_alternatives = 24;
          out.choice_points.push_back(std::move(cp_c));
          return out;
        },
        /*accepts_order_refinement=*/true));
    stages.push_back(MakeGuidedPipelineStageAdapter(
        PipelineStage::kStage7Combine,
        [](const RtlControlFlowGraph& in, const StageAssignments& /*a*/,
           const StageGuidance& /*g*/) {
          StageStepOutput out;
          const int a = in.sideband.reg_n_sets.at(100);
          const int b = in.sideband.reg_n_sets.at(200);
          const int c = in.sideband.reg_n_sets.at(300);
          if (a == 7 && b == 1 && c == 1) {
            out.ok = true;
            out.cfg = in;
            out.cfg.pass = RtlPassKind::kFlow;
            return out;
          }
          out.ok = false;
          out.conflict.failing_stage = PipelineStage::kStage7Combine;
          out.conflict.blamed_blocks = {0};
          out.conflict.reason = "needs (7, 1, 1)";
          return out;
        },
        /*accepts_order_refinement=*/false));

    PipelineSearchOptions opts;
    opts.max_backtracks = 256;
    opts.max_stage_evaluations = 2048;
    PipelineSolver solver(std::move(stage0), std::move(stages));
    const PipelineSearchResult res = solver.SolveFromStage0(Stage0FunctionInput{}, opts);
    ASSERT_TRUE(res.ok) << res.last_conflict.reason;
    EXPECT_EQ(
        LookupChoiceAssignment(res.chosen_assignments.at(PipelineStage::kStage1DbrSchedule), 100),
        7u);
    EXPECT_EQ(LookupChoiceAssignment(
                  res.chosen_assignments.at(PipelineStage::kStage2Jump2CrossJump), 200),
              1u);
    EXPECT_EQ(LookupChoiceAssignment(
                  res.chosen_assignments.at(PipelineStage::kStage3Sched2PostReload), 300),
              1u);
  }
}

TEST(PipelineSearchTest,
     Pass2LdsTriggersWhenEarlierStageIsWideAndDeepMultiChoiceGetsTwoGuidanceRounds) {
  // 1. Positive + Negative: when an EARLIER stage has a wide tail (`> 8` alts)
  //    and a deeper stage has only small choices (`<= 8` alts) plus guidance
  //    refinement, Pass 2 LDS (`has_wide_stage`) solves a cross-stage pair
  //    `(Stage 2 alt = 7, Stage 3 cid=302 alt = 1)` within a tight backtrack
  //    budget, whereas disabling the discrepancy probe starves inside Stage 3's
  //    multi-choice + guidance subtree under `Stage 2 alt = 0..6`.
  {
    auto build_solver = []() {
      auto stage0 =
          MakeStage0Adapter([](const Stage0FunctionInput& /*in*/, const StageAssignments& /*a*/) {
            StageStepOutput out;
            out.ok = true;
            out.cfg = MakeTaggedCfg(1, {0}, RtlPassKind::kDbr);
            return out;
          });
      std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
      stages.push_back(MakePipelineStageAdapter(
          PipelineStage::kStage2Jump2CrossJump,
          [](const RtlControlFlowGraph& in, const StageAssignments& assign) {
            const size_t s2 = LookupChoiceAssignment(assign, 200);
            StageStepOutput out;
            out.ok = true;
            out.cfg = in;
            out.cfg.pass = RtlPassKind::kSched2;
            out.cfg.sideband.reg_n_sets[200] = static_cast<int>(s2);
            ChoicePoint cp;
            cp.stage = PipelineStage::kStage2Jump2CrossJump;
            cp.choice_id = 200;
            cp.scope.block_indices = {0};
            cp.num_alternatives = 20;  // Wide earlier stage (`> kLdsAltCap = 8`).
            out.choice_points.push_back(std::move(cp));
            return out;
          }));
      stages.push_back(MakeGuidedPipelineStageAdapter(
          PipelineStage::kStage3Sched2PostReload,
          [](const RtlControlFlowGraph& in, const StageAssignments& assign,
             const StageGuidance& g) {
            const size_t c1 = LookupChoiceAssignment(assign, 301);
            const size_t c2 = LookupChoiceAssignment(assign, 302);
            StageStepOutput out;
            out.ok = true;
            out.cfg = in;
            out.cfg.pass = RtlPassKind::kGreg;
            out.cfg.rpo_blocks[0].instructions = {"i0", "i1", "i2", "i3"};
            if (const auto git = g.preferred_input_insn_order.find(0);
                git != g.preferred_input_insn_order.end() && git->second.size() == 4) {
              std::vector<std::string> reordered;
              reordered.reserve(4);
              for (size_t idx : git->second) {
                reordered.push_back(out.cfg.rpo_blocks[0].instructions[idx]);
              }
              out.cfg.rpo_blocks[0].instructions = std::move(reordered);
            }
            out.cfg.sideband.reg_n_sets[301] = static_cast<int>(c1);
            out.cfg.sideband.reg_n_sets[302] = static_cast<int>(c2);
            // Two small choices (`<= kLdsAltCap = 8`) in the deeper stage.
            ChoicePoint cp1;
            cp1.stage = PipelineStage::kStage3Sched2PostReload;
            cp1.choice_id = 301;
            cp1.scope.block_indices = {0};
            cp1.num_alternatives = 8;
            ChoicePoint cp2;
            cp2.stage = PipelineStage::kStage3Sched2PostReload;
            cp2.choice_id = 302;
            cp2.scope.block_indices = {0};
            cp2.num_alternatives = 2;
            out.choice_points.push_back(std::move(cp1));
            out.choice_points.push_back(std::move(cp2));
            return out;
          },
          /*accepts_order_refinement=*/true));
      stages.push_back(MakeGuidedPipelineStageAdapter(
          PipelineStage::kStage6Sched1PreAlloc,
          [](const RtlControlFlowGraph& in, const StageAssignments& /*a*/,
             const StageGuidance& /*g*/) {
            StageStepOutput out;
            const int s2 = in.sideband.reg_n_sets.at(200);
            const int c1 = in.sideband.reg_n_sets.at(301);
            const int c2 = in.sideband.reg_n_sets.at(302);
            if (s2 == 7 && c1 == 0 && c2 == 1) {
              out.ok = true;
              out.cfg = in;
              out.cfg.pass = RtlPassKind::kCombine;
              return out;
            }
            out.ok = false;
            out.conflict.failing_stage = PipelineStage::kStage6Sched1PreAlloc;
            out.conflict.blamed_blocks = {0};
            out.conflict.reason = "needs (s2=7, c1=0, c2=1)";
            // Emit decoy order-guidance permutations so unrestricted DFS burns
            // guidance + multi-choice rounds on every `s2 < 7`.
            out.conflict.preferred_block_insn_orders[0] = {
                {1, 0, 2, 3}, {2, 1, 0, 3}, {3, 2, 1, 0}, {0, 2, 1, 3}};
            return out;
          },
          /*accepts_order_refinement=*/false));
      return PipelineSolver(std::move(stage0), std::move(stages));
    };

    PipelineSearchOptions tight_opts;
    tight_opts.max_backtracks = 96;
    tight_opts.max_stage_evaluations = 800;

    // Positive: Pass 2 LDS (`enable_discrepancy_first_probe = true`) solves cleanly.
    tight_opts.enable_discrepancy_first_probe = true;
    const PipelineSearchResult pos =
        build_solver().SolveFromStage0(Stage0FunctionInput{}, tight_opts);
    ASSERT_TRUE(pos.ok) << pos.last_conflict.reason;
    EXPECT_EQ(LookupChoiceAssignment(
                  pos.chosen_assignments.at(PipelineStage::kStage2Jump2CrossJump), 200),
              7u);
    EXPECT_EQ(LookupChoiceAssignment(
                  pos.chosen_assignments.at(PipelineStage::kStage3Sched2PostReload), 302),
              1u);

    // Negative: without discrepancy-first LDS, the same tight budget exhausts.
    tight_opts.enable_discrepancy_first_probe = false;
    const PipelineSearchResult neg =
        build_solver().SolveFromStage0(Stage0FunctionInput{}, tight_opts);
    EXPECT_FALSE(neg.ok);
    EXPECT_TRUE(neg.stats.budget_exhausted);
  }

  // 2. Positive + Negative: deep multi-choice (`total_nonzero_choices == 3`:
  //    1 upstream choice + 2 local Stage 3 choices) receives 2 order-guidance
  //    refinement rounds (`kMaxGuidedRefinementsWithDeepMultiChoices == 2`),
  //    converging when 2 rounds suffice and stopping cleanly when 3 are needed.
  {
    auto run_deep_guidance = [](size_t required_rounds) {
      auto stage0 =
          MakeStage0Adapter([](const Stage0FunctionInput& /*in*/, const StageAssignments& /*a*/) {
            StageStepOutput out;
            out.ok = true;
            out.cfg = MakeTaggedCfg(1, {0}, RtlPassKind::kDbr);
            return out;
          });
      std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
      stages.push_back(MakePipelineStageAdapter(
          PipelineStage::kStage2Jump2CrossJump,
          [](const RtlControlFlowGraph& in, const StageAssignments& assign) {
            const size_t s2 = LookupChoiceAssignment(assign, 200);
            StageStepOutput out;
            out.ok = true;
            out.cfg = in;
            out.cfg.pass = RtlPassKind::kSched2;
            out.cfg.sideband.reg_n_sets[200] = static_cast<int>(s2);
            ChoicePoint cp;
            cp.stage = PipelineStage::kStage2Jump2CrossJump;
            cp.choice_id = 200;
            cp.scope.block_indices = {0};
            cp.num_alternatives = 2;
            out.choice_points.push_back(std::move(cp));
            return out;
          }));
      stages.push_back(MakeGuidedPipelineStageAdapter(
          PipelineStage::kStage3Sched2PostReload,
          [](const RtlControlFlowGraph& in, const StageAssignments& assign,
             const StageGuidance& g) {
            const size_t c1 = LookupChoiceAssignment(assign, 301);
            const size_t c2 = LookupChoiceAssignment(assign, 302);
            StageStepOutput out;
            out.ok = true;
            out.cfg = in;
            out.cfg.pass = RtlPassKind::kGreg;
            std::vector<std::string> base = {"a", "b", "c", "d"};
            if (const auto git = g.preferred_input_insn_order.find(0);
                git != g.preferred_input_insn_order.end() && git->second.size() == 4) {
              std::vector<std::string> reordered;
              reordered.reserve(4);
              for (size_t idx : git->second) {
                reordered.push_back(base[idx]);
              }
              out.cfg.rpo_blocks[0].instructions = std::move(reordered);
            } else {
              out.cfg.rpo_blocks[0].instructions = std::move(base);
            }
            out.cfg.sideband.reg_n_sets[301] = static_cast<int>(c1);
            out.cfg.sideband.reg_n_sets[302] = static_cast<int>(c2);
            ChoicePoint cp1;
            cp1.stage = PipelineStage::kStage3Sched2PostReload;
            cp1.choice_id = 301;
            cp1.scope.block_indices = {0};
            cp1.num_alternatives = 2;
            ChoicePoint cp2;
            cp2.stage = PipelineStage::kStage3Sched2PostReload;
            cp2.choice_id = 302;
            cp2.scope.block_indices = {0};
            cp2.num_alternatives = 2;
            out.choice_points.push_back(std::move(cp1));
            out.choice_points.push_back(std::move(cp2));
            return out;
          },
          /*accepts_order_refinement=*/true));
      stages.push_back(MakeGuidedPipelineStageAdapter(
          PipelineStage::kStage6Sched1PreAlloc,
          [required_rounds](const RtlControlFlowGraph& in, const StageAssignments& /*a*/,
                            const StageGuidance& /*g*/) {
            StageStepOutput out;
            const int s2 = in.sideband.reg_n_sets.at(200);
            const int c1 = in.sideband.reg_n_sets.at(301);
            const int c2 = in.sideband.reg_n_sets.at(302);
            const auto& insns = in.rpo_blocks[0].instructions;
            const std::vector<std::string> r1 = {"b", "a", "c", "d"};
            const std::vector<std::string> r2 = {"c", "b", "a", "d"};
            const std::vector<std::string> r3 = {"d", "c", "b", "a"};
            const std::vector<std::string>& goal = (required_rounds == 2) ? r2 : r3;
            if (s2 == 1 && c1 == 1 && c2 == 1 && insns == goal) {
              out.ok = true;
              out.cfg = in;
              out.cfg.pass = RtlPassKind::kCombine;
              return out;
            }
            out.ok = false;
            out.conflict.failing_stage = PipelineStage::kStage6Sched1PreAlloc;
            out.conflict.blamed_blocks = {0};
            out.conflict.reason = "needs deep multi-choice guidance convergence";
            if (s2 == 1 && c1 == 1 && c2 == 1) {
              if (insns == std::vector<std::string>{"a", "b", "c", "d"}) {
                out.conflict.preferred_block_insn_orders[0] = {{1, 0, 2, 3}};
              } else if (insns == r1) {
                out.conflict.preferred_block_insn_orders[0] = {{2, 1, 0, 3}};
              } else if (insns == r2) {
                out.conflict.preferred_block_insn_orders[0] = {{3, 2, 1, 0}};
              }
            }
            return out;
          },
          /*accepts_order_refinement=*/false));
      PipelineSolver solver(std::move(stage0), std::move(stages));
      return solver.SolveFromStage0(Stage0FunctionInput{});
    };

    const PipelineSearchResult pos = run_deep_guidance(/*required_rounds=*/2);
    ASSERT_TRUE(pos.ok) << pos.last_conflict.reason;
    EXPECT_EQ(LookupChoiceAssignment(
                  pos.chosen_assignments.at(PipelineStage::kStage2Jump2CrossJump), 200),
              1u);
    EXPECT_EQ(LookupChoiceAssignment(
                  pos.chosen_assignments.at(PipelineStage::kStage3Sched2PostReload), 301),
              1u);
    EXPECT_EQ(LookupChoiceAssignment(
                  pos.chosen_assignments.at(PipelineStage::kStage3Sched2PostReload), 302),
              1u);

    const PipelineSearchResult neg = run_deep_guidance(/*required_rounds=*/3);
    EXPECT_FALSE(neg.ok);
    EXPECT_FALSE(neg.stats.budget_exhausted);
  }
}

TEST(PipelineSearchTest, SoftRefinementConflictStrictlyScopedCbjAndFallback) {
  auto make_base_cfg = [](int tag) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kLreg;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly("(nop)");
    cfg.sideband.reg_n_refs[74] = tag;
    return cfg;
  };

  // Case 1 (Positive): Stage 8 attaches `refinement_conflict` blaming pseudo
  // `74` on an `ok == true` output. Stage 7 exposes a 10-alt `is_global` choice
  // and Stage 4 exposes a 2-alt `pseudo_regs = {74}` choice. Solver jumps
  // directly to Stage 4 in 1 backtrack without exploring Stage 7's global
  // choice and converges to the refined (`alt == 1`) output.
  {
    size_t stage7_nonzero_evals = 0;
    std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage4GregReload,
        [&](const RtlControlFlowGraph& /*in*/, const StageAssignments& assign) {
          const size_t alt = LookupChoiceAssignment(assign, 401);
          StageStepOutput out;
          out.ok = true;
          out.cfg = make_base_cfg(alt == 0 ? 5 : 2);
          ChoicePoint cp;
          cp.stage = PipelineStage::kStage4GregReload;
          cp.choice_id = 401;
          cp.scope.pseudo_regs = {74};
          cp.num_alternatives = 2;
          out.choice_points.push_back(std::move(cp));
          return out;
        }));
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage7Combine,
        [&](const RtlControlFlowGraph& in, const StageAssignments& assign) {
          if (LookupChoiceAssignment(assign, 701) != 0) {
            ++stage7_nonzero_evals;
          }
          StageStepOutput out;
          out.ok = true;
          out.cfg = in;
          out.cfg.pass = RtlPassKind::kFlow;
          ChoicePoint cp;
          cp.stage = PipelineStage::kStage7Combine;
          cp.choice_id = 701;
          cp.scope.is_global = true;
          cp.num_alternatives = 10;
          out.choice_points.push_back(std::move(cp));
          return out;
        }));
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage8Flow,
        [](const RtlControlFlowGraph& in, const StageAssignments& /*assign*/) {
          StageStepOutput out;
          out.ok = true;
          out.cfg = in;
          out.cfg.pass = RtlPassKind::kCse2;
          if (in.sideband.reg_n_refs.at(74) > 2) {
            ConflictWitness rw;
            rw.failing_stage = PipelineStage::kStage8Flow;
            rw.blamed_pseudos = {74};
            rw.reason = "inflated local ref";
            out.refinement_conflict = std::move(rw);
          }
          return out;
        }));

    PipelineSolver solver(std::move(stages));
    const PipelineSearchResult res = solver.SolveFromCfg(make_base_cfg(0));
    ASSERT_TRUE(res.ok);
    EXPECT_EQ(res.final_cfg.sideband.reg_n_refs.at(74), 2);
    EXPECT_EQ(res.stats.backtracks, size_t{1});
    EXPECT_EQ(stage7_nonzero_evals, size_t{0});
    EXPECT_EQ(
        LookupChoiceAssignment(res.chosen_assignments.at(PipelineStage::kStage4GregReload), 401),
        size_t{1});
  }

  // Case 2 (Negative 1 - no matching scoped choice): when Stage 4 emits no
  // `pseudo_regs = {74}` choice, Stage 8's `refinement_conflict` never widens
  // into Stage 7's `is_global` or block-scoped choices; the solver immediately
  // accepts Stage 8's valid output with 0 backtracks.
  {
    std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage4GregReload,
        [&](const RtlControlFlowGraph& /*in*/, const StageAssignments& /*assign*/) {
          StageStepOutput out;
          out.ok = true;
          out.cfg = make_base_cfg(5);
          ChoicePoint cp;
          cp.stage = PipelineStage::kStage4GregReload;
          cp.choice_id = 402;
          cp.scope.block_indices = {0};
          cp.num_alternatives = 5;
          out.choice_points.push_back(std::move(cp));
          return out;
        }));
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage7Combine,
        [](const RtlControlFlowGraph& in, const StageAssignments& /*assign*/) {
          StageStepOutput out;
          out.ok = true;
          out.cfg = in;
          out.cfg.pass = RtlPassKind::kFlow;
          ChoicePoint cp;
          cp.stage = PipelineStage::kStage7Combine;
          cp.choice_id = 702;
          cp.scope.is_global = true;
          cp.num_alternatives = 8;
          out.choice_points.push_back(std::move(cp));
          return out;
        }));
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage8Flow,
        [](const RtlControlFlowGraph& in, const StageAssignments& /*assign*/) {
          StageStepOutput out;
          out.ok = true;
          out.cfg = in;
          out.cfg.pass = RtlPassKind::kCse2;
          ConflictWitness rw;
          rw.failing_stage = PipelineStage::kStage8Flow;
          rw.blamed_pseudos = {74};
          rw.reason = "inflated local ref";
          out.refinement_conflict = std::move(rw);
          return out;
        }));

    PipelineSolver solver(std::move(stages));
    const PipelineSearchResult res = solver.SolveFromCfg(make_base_cfg(0));
    ASSERT_TRUE(res.ok);
    EXPECT_EQ(res.stats.backtracks, size_t{0});
    EXPECT_EQ(res.final_cfg.sideband.reg_n_refs.at(74), 5);
    EXPECT_EQ(res.last_conflict.failing_stage, PipelineStage::kStage8Flow);
    EXPECT_EQ(res.last_conflict.blamed_pseudos, (absl::btree_set<int>{74}));
  }

  // Case 3 (Negative 2 - refinement fails downstream -> returns valid fallback):
  // Stage 4's `alt == 1` triggers an unresolvable hard failure at Stage 5; the
  // solver attempts the refinement (`backtracks >= 1`) and cleanly returns the
  // saved valid `alt == 0` fallback solution (`ok == true`).
  {
    std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage4GregReload,
        [&](const RtlControlFlowGraph& /*in*/, const StageAssignments& assign) {
          const size_t alt = LookupChoiceAssignment(assign, 403);
          StageStepOutput out;
          out.ok = true;
          out.cfg = make_base_cfg(alt == 0 ? 5 : 2);
          ChoicePoint cp;
          cp.stage = PipelineStage::kStage4GregReload;
          cp.choice_id = 403;
          cp.scope.pseudo_regs = {74};
          cp.num_alternatives = 2;
          out.choice_points.push_back(std::move(cp));
          return out;
        }));
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage5LregLocalAlloc,
        [](const RtlControlFlowGraph& in, const StageAssignments& /*assign*/) {
          StageStepOutput out;
          if (in.sideband.reg_n_refs.at(74) == 2) {
            out.ok = false;
            out.conflict.failing_stage = PipelineStage::kStage5LregLocalAlloc;
            out.conflict.blamed_blocks = {0};
            out.conflict.reason = "unresolvable block_alloc mismatch";
            return out;
          }
          out.ok = true;
          out.cfg = in;
          out.cfg.pass = RtlPassKind::kSched;
          return out;
        }));
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage8Flow,
        [](const RtlControlFlowGraph& in, const StageAssignments& /*assign*/) {
          StageStepOutput out;
          out.ok = true;
          out.cfg = in;
          out.cfg.pass = RtlPassKind::kCse2;
          if (in.sideband.reg_n_refs.at(74) > 2) {
            ConflictWitness rw;
            rw.failing_stage = PipelineStage::kStage8Flow;
            rw.blamed_pseudos = {74};
            rw.reason = "inflated local ref";
            out.refinement_conflict = std::move(rw);
          }
          return out;
        }));

    PipelineSolver solver(std::move(stages));
    const PipelineSearchResult res = solver.SolveFromCfg(make_base_cfg(0));
    ASSERT_TRUE(res.ok);
    EXPECT_GE(res.stats.backtracks, size_t{1});
    EXPECT_EQ(res.final_cfg.sideband.reg_n_refs.at(74), 5);
    EXPECT_EQ(res.last_conflict.failing_stage, PipelineStage::kStage5LregLocalAlloc);
  }
}

}  // namespace
}  // namespace rom_nom_nom::lifter
