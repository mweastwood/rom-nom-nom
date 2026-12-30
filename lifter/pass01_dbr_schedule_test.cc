#include "lifter/pass01_dbr_schedule.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "core/round_trip_test_cases.h"
#include "core/rtl_cfg.h"
#include "gcc_harness/function_hooks.h"
#include "gcc_harness/gcc_context.h"
#include "gcc_harness/right_inverse_verifier.h"
#include "gcc_harness/shared_corpus_trace_loader.h"
#include "gcc_harness/subfunction_inverse_provider.h"
#include "gtest/gtest.h"
#include "lifter/cumulative_lift_chain.h"
#include "lifter/invert_fill_eager_delay_slots.h"
#include "lifter/invert_fill_simple_delay_slots.h"
#include "lifter/invert_final_scan_insn.h"
#include "lifter/invert_function_prologue_epilogue.h"
#include "lifter/invert_gas_append_insn.h"
#include "lifter/invert_gas_macro.h"
#include "lifter/invert_gas_mips_ip.h"
#include "lifter/invert_make_return_insns.h"
#include "lifter/invert_relax_delay_slots.h"
#include "lifter/pass00_final_and_gas.h"

namespace rom_nom_nom::lifter {
namespace {

using ::rom_nom_nom::gcc_harness::FunctionHooks;
using ::rom_nom_nom::gcc_harness::GccContext;
using ::rom_nom_nom::gcc_harness::PrologueEpilogueFrameSpec;
using ::rom_nom_nom::gcc_harness::RightInverseResult;
using ::rom_nom_nom::gcc_harness::RightInverseVerifier;
using ::rom_nom_nom::gcc_harness::SubfunctionId;
using ::rom_nom_nom::gcc_harness::SubfunctionInverseProvider;

class ProductionPass01InverseProvider final : public SubfunctionInverseProvider {
 public:
  std::string InvertGasMipsIp(uint32_t word_x) const override {
    return rom_nom_nom::InvertGasMipsIp(word_x);
  }

  std::string InvertGasMacro(absl::Span<const uint32_t> macro_words_x) const override {
    return rom_nom_nom::InvertGasMacro(macro_words_x);
  }

  std::vector<std::string> InvertGasAppendInsn(absl::Span<const uint32_t> words_x) const override {
    return rom_nom_nom::InvertGasAppendInsn(words_x);
  }

  std::string InvertFinalScanInsn(std::string_view asm_line_x) const override {
    return lifter::InvertFinalScanInsn(asm_line_x);
  }

  PrologueEpilogueFrameSpec InvertFunctionPrologueEpilogue(
      std::string_view asm_text_x) const override {
    const auto spec = lifter::InvertFunctionPrologueEpilogue(asm_text_x);
    return {
        .var_size = spec.var_size,
        .saved_gpr_mask = spec.saved_gpr_mask,
        .saved_fpr_mask = spec.saved_fpr_mask,
    };
  }

  RtlControlFlowGraph InvertFinalAndGasFunction(
      absl::Span<const uint32_t> machine_words_x) const override {
    return lifter::InvertFinalAndGasFunction(machine_words_x);
  }

  RtlControlFlowGraph InvertFinalAndGasFunction(const Stage0FunctionInput& input_x) const override {
    return lifter::InvertFinalAndGasFunction(input_x);
  }

  RtlControlFlowGraph InvertMakeReturnInsns(
      const RtlControlFlowGraph& dbr_return_cfg_x) const override {
    return lifter::InvertMakeReturnInsns(dbr_return_cfg_x);
  }

  RtlControlFlowGraph InvertRelaxDelaySlots(
      const RtlControlFlowGraph& dbr_relaxed_cfg_x) const override {
    return lifter::InvertRelaxDelaySlots(dbr_relaxed_cfg_x);
  }

  RtlControlFlowGraph InvertFillEagerDelaySlots(
      const RtlControlFlowGraph& dbr_eager_cfg_x) const override {
    return lifter::InvertFillEagerDelaySlots(dbr_eager_cfg_x);
  }

  RtlControlFlowGraph InvertFillEagerDelaySlots(const RtlControlFlowGraph& dbr_eager_cfg_x,
                                                const CompilationProfile& profile) const override {
    return lifter::InvertFillEagerDelaySlots(dbr_eager_cfg_x, profile);
  }

  RtlControlFlowGraph InvertFillSimpleDelaySlots(
      const RtlControlFlowGraph& dbr_simple_cfg_x) const override {
    return lifter::InvertFillSimpleDelaySlots(dbr_simple_cfg_x);
  }

  RtlControlFlowGraph InvertFillSimpleDelaySlots(const RtlControlFlowGraph& dbr_simple_cfg_x,
                                                 const CompilationProfile& profile) const override {
    return lifter::InvertFillSimpleDelaySlots(dbr_simple_cfg_x, profile);
  }

  RtlControlFlowGraph InvertDbrSchedule(const RtlControlFlowGraph& dbr_cfg_x) const override {
    return lifter::InvertPass01DbrSchedule(dbr_cfg_x);
  }

  RtlControlFlowGraph InvertDbrSchedule(const RtlControlFlowGraph& dbr_cfg_x,
                                        const CompilationProfile& profile) const override {
    return lifter::InvertPass01DbrSchedule(dbr_cfg_x, profile);
  }
};

RtlBasicBlock MakeBlock(uint32_t id, bool has_label, std::vector<std::string> instructions,
                        std::vector<size_t> successors) {
  RtlBasicBlock blk;
  blk.id = id;
  blk.has_label = has_label;
  blk.instructions = std::move(instructions);
  blk.successors = std::move(successors);
  return blk;
}

// `PrepareReorgState` (used by `ExecuteSubfunctionBoundary`) populates GCC's
// global `unfilled_slots_obstack` without freeing it afterwards, whereas
// `dbr_schedule` (`reorg.c:4218-4238`) appends to it when
// `unfilled_firstobj != 0`. Running `RunMakeReturnInsns` on a trivial
// 0-delay-slot CFG re-initializes `unfilled_slots_obstack` cleanly empty
// before invoking `RunDbrSchedule` / `VerifyDbrStageRightInverse`.
void ResetUnfilledSlotsObstack(GccContext* ctx, FunctionHooks* hooks) {
  RtlControlFlowGraph noop_cfg;
  noop_cfg.pass = RtlPassKind::kDbr;
  noop_cfg.rpo_blocks.resize(1);
  noop_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 2 v0) (const_int 0))");
  ctx->MaterializeFromCfg(noop_cfg);
  hooks->RunMakeReturnInsns();
}

class Pass01DbrScheduleTest : public ::testing::Test {
 protected:
  void SetUp() override {
    RtlControlFlowGraph dummy;
    hooks_.ExecuteSubfunctionBoundary(SubfunctionId::kFillSimpleDelaySlots, dummy, {}, 2,
                                      {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"});
    ResetUnfilledSlotsObstack(&ctx_, &hooks_);
  }

  GccContext ctx_;
  FunctionHooks hooks_{&ctx_};
  ProductionPass01InverseProvider provider_;
  RightInverseVerifier verifier_{&ctx_, &hooks_, &provider_};
};

// Exercises all four Stage 1 subfunctions in composition:
//   - `make_return_insns`: delay-slot-filled `return_internal` `SEQUENCE`
//   - `relax_delay_slots`: branch inverted around unconditional jump (`insn/s`)
//   - `fill_eager_delay_slots`: target-thread delay-slot stealing (`insn/s`)
//   - `fill_simple_delay_slots`: same-block delay slot and `optimize_skip` (`jump_insn/u` +
//   `insn/s`)
TEST_F(Pass01DbrScheduleTest, SyntheticPositiveMultiSubfunctionComposition) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kDbr;
  cfg.rpo_blocks = {
      // Block 0: Eager target-thread delay slot (`insn/s` sets `$v1 = 7` from L0)
      MakeBlock(0, false,
                {"(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int "
                 "0)) (label_ref L0) (pc)))) (insn/s (set (reg:SI 3 v1) (const_int 7)))])"},
                {2, 1}),
      // Block 1: `return_internal` with same-block simple delay slot
      MakeBlock(1, false,
                {"(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
                 "(insn (set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 5 a1))))])"},
                {}),
      // Block 2 (`L0`): `optimize_skip` (`jump_insn/u` + `insn/s` with both edges to L1)
      MakeBlock(2, true,
                {"(set (reg:SI 5 a1) (plus:SI (reg:SI 5 a1) (reg:SI 3 v1)))",
                 "(sequence [(jump_insn/u (set (pc) (if_then_else (ne:SI (reg:SI 5 a1) (const_int "
                 "0)) (label_ref L1) (pc)))) (insn/s (set (reg/i:SI 2 v0) (const_int 99)))])"},
                {3, 3}),
      // Block 3 (`L1`): shared return block
      MakeBlock(3, true, {"(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                {}),
  };

  const RtlControlFlowGraph lifted = InvertPass01DbrSchedule(cfg);
  EXPECT_EQ(lifted.pass, RtlPassKind::kJump2);
  ASSERT_FALSE(lifted.rpo_blocks.empty());

  const RightInverseResult res = verifier_.VerifyDbrStageRightInverse(cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail << "\nlifted:\n"
                           << lifted.FormatSummary() << "\nexpected:\n"
                           << res.expected_summary << "\nactual:\n"
                           << res.actual_summary;
}

TEST_F(Pass01DbrScheduleTest, SyntheticPositiveRelaxAndReturnComposition) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kDbr;
  cfg.rpo_blocks = {
      MakeBlock(0, false,
                {"(sequence [(jump_insn (set (pc) (if_then_else (gt:SI (reg:SI 4 a0) (const_int "
                 "0)) (label_ref L0) (pc)))) (insn/s (set (reg/i:SI 2 v0) (const_int 1)))])"},
                {2, 1}),
      MakeBlock(1, false, {"(set (reg/i:SI 2 v0) (ashiftrt:SI (reg:SI 4 a0) (const_int 31)))"},
                {2}),
      MakeBlock(2, true,
                {"(use (reg/i:SI 2 v0))",
                 "(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
                 "(insn (set (reg:SI 3 v1) (const_int 0)))])"},
                {}),
  };

  const RtlControlFlowGraph lifted = InvertPass01DbrSchedule(cfg);
  EXPECT_EQ(lifted.pass, RtlPassKind::kJump2);
  ASSERT_FALSE(lifted.rpo_blocks.empty());

  const RightInverseResult res = verifier_.VerifyDbrStageRightInverse(cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail << "\nlifted:\n"
                           << lifted.FormatSummary() << "\nexpected:\n"
                           << res.expected_summary << "\nactual:\n"
                           << res.actual_summary;
}

TEST_F(Pass01DbrScheduleTest, SyntheticPositiveChainedStage0AndStage1Composition) {
  // Compile a multi-block function with delay slots through Stage 1 + Stage 0,
  // then chain `InvertFinalAndGasFunction` (Stage 0) -> `InvertPass01DbrSchedule`
  // (Stage 1) and replay `RunDbrSchedule` + `RunFinal` + `RunGasMdAssemble`.
  RtlControlFlowGraph dbr_cfg;
  dbr_cfg.pass = RtlPassKind::kDbr;
  dbr_cfg.rpo_blocks = {
      MakeBlock(0, false,
                {"(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int "
                 "0)) (label_ref L0) (pc)))) (insn (set (reg:SI 2 v0) (plus:SI (reg:SI 5 a1) "
                 "(const_int 7))))])"},
                {2, 1}),
      MakeBlock(1, false,
                {"(set (reg:SI 3 v1) (plus:SI (reg:SI 4 a0) (reg:SI 5 a1)))",
                 "(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
                 "(insn (set (reg:SI 2 v0) (ashift:SI (reg:SI 3 v1) (const_int 2))))])"},
                {}),
      MakeBlock(2, true,
                {"(set (reg:SI 3 v1) (minus:SI (reg:SI 4 a0) (reg:SI 5 a1)))",
                 "(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
                 "(insn (set (reg:SI 2 v0) (ashift:SI (reg:SI 3 v1) (const_int 1))))])"},
                {}),
  };

  ctx_.MaterializeFromCfg(dbr_cfg);
  const std::string orig_asm = hooks_.RunFinal();
  const std::vector<uint32_t> orig_words = hooks_.RunGasMdAssemble(orig_asm);
  ASSERT_FALSE(orig_words.empty());

  const RtlControlFlowGraph lifted_dbr = InvertFinalAndGasFunction(orig_words);
  ASSERT_FALSE(lifted_dbr.rpo_blocks.empty());
  EXPECT_EQ(lifted_dbr.pass, RtlPassKind::kDbr);

  const RtlControlFlowGraph lifted_jump2 = InvertPass01DbrSchedule(lifted_dbr);
  ASSERT_FALSE(lifted_jump2.rpo_blocks.empty());
  EXPECT_EQ(lifted_jump2.pass, RtlPassKind::kJump2);

  const RightInverseResult dbr_res = verifier_.VerifyDbrStageRightInverse(dbr_cfg);
  EXPECT_TRUE(dbr_res.matches) << dbr_res.diff_detail;

  const RightInverseResult stage0_res = verifier_.VerifyFinalAndGasStageRightInverse(orig_words);
  EXPECT_TRUE(stage0_res.matches) << stage0_res.diff_detail;

  ctx_.MaterializeFromCfg(lifted_jump2);
  hooks_.RunDbrSchedule();
  const std::string replayed_asm = hooks_.RunFinal();
  const std::vector<uint32_t> replayed_words = hooks_.RunGasMdAssemble(replayed_asm);
  EXPECT_EQ(replayed_words, orig_words);
}

TEST_F(Pass01DbrScheduleTest, SyntheticNegativeMalformedCfgAndCorruptedInverse) {
  // 1. Empty CFG.
  RtlControlFlowGraph empty_cfg;
  EXPECT_TRUE(InvertPass01DbrSchedule(empty_cfg).rpo_blocks.empty());
  EXPECT_FALSE(verifier_.VerifyDbrStageRightInverse(empty_cfg).matches);

  // 2. Single block with empty instructions.
  RtlControlFlowGraph empty_blk_cfg;
  empty_blk_cfg.rpo_blocks.push_back(MakeBlock(0, false, {}, {}));
  EXPECT_TRUE(InvertPass01DbrSchedule(empty_blk_cfg).rpo_blocks.empty());
  EXPECT_FALSE(verifier_.VerifyDbrStageRightInverse(empty_blk_cfg).matches);

  // 3. Out-of-bounds successor edge.
  RtlControlFlowGraph bad_succ_cfg;
  bad_succ_cfg.rpo_blocks.push_back(
      MakeBlock(0, false, {"(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {4}));
  EXPECT_TRUE(InvertPass01DbrSchedule(bad_succ_cfg).rpo_blocks.empty());
  EXPECT_FALSE(verifier_.VerifyDbrStageRightInverse(bad_succ_cfg).matches);

  // 4. Malformed S-expression (and synthetic bare `(return)`).
  RtlControlFlowGraph bad_sexpr_cfg;
  bad_sexpr_cfg.rpo_blocks.push_back(MakeBlock(0, false, {"(set (reg:SI 2 v0)"}, {}));
  EXPECT_TRUE(InvertPass01DbrSchedule(bad_sexpr_cfg).rpo_blocks.empty());
  EXPECT_FALSE(verifier_.VerifyDbrStageRightInverse(bad_sexpr_cfg).matches);

  RtlControlFlowGraph bare_ret_cfg;
  bare_ret_cfg.rpo_blocks.push_back(MakeBlock(0, false, {"(return)"}, {}));
  EXPECT_TRUE(InvertPass01DbrSchedule(bare_ret_cfg).rpo_blocks.empty());
  EXPECT_FALSE(verifier_.VerifyDbrStageRightInverse(bare_ret_cfg).matches);

  // 5. Corrupted inverse provider rejected by `VerifyDbrStageRightInverse`.
  class BrokenDbrProvider final : public SubfunctionInverseProvider {
   public:
    RtlControlFlowGraph InvertDbrSchedule(const RtlControlFlowGraph& dbr_cfg_x) const override {
      return Corrupt(dbr_cfg_x);
    }
    RtlControlFlowGraph InvertDbrSchedule(const RtlControlFlowGraph& dbr_cfg_x,
                                          const CompilationProfile& /*profile*/) const override {
      return Corrupt(dbr_cfg_x);
    }

   private:
    static RtlControlFlowGraph Corrupt(const RtlControlFlowGraph& dbr_cfg_x) {
      RtlControlFlowGraph bad = dbr_cfg_x;
      if (!bad.rpo_blocks.empty()) {
        bad.rpo_blocks[0].instructions = {
            "(set (reg/i:SI 2 v0) (const_int 999))",
            "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
        };
        bad.rpo_blocks[0].successors.clear();
      }
      return bad;
    }
  };

  RtlControlFlowGraph valid_cfg;
  valid_cfg.pass = RtlPassKind::kDbr;
  valid_cfg.rpo_blocks = {
      MakeBlock(0, false,
                {"(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
                 "(insn (set (reg/i:SI 2 v0) (const_int 42)))])"},
                {}),
  };
  BrokenDbrProvider broken_provider;
  RightInverseVerifier broken_verifier(&ctx_, &hooks_, &broken_provider);
  EXPECT_FALSE(broken_verifier.VerifyDbrStageRightInverse(valid_cfg).matches);
}

TEST_F(Pass01DbrScheduleTest,
       OptimizeSkipForm2WithLeadingUseAtSharedTargetAndShortenBranchesReset) {
  // Regression test for:
  // 1. `reorg.c:optimize_skip` Form 2 (`jump_insn/u` + `insn/s` followed by a
  //    bare unconditional jump to a shared target block beginning with `(use ...)`),
  //    ensuring `InvertFillEagerDelaySlots` preserves it for `InvertFillSimpleDelaySlots`.
  // 2. Resetting `final.c:insn_lengths` (`init_insn_lengths()`) before replaying
  //    `reorg.c` after `shorten_branches` / `RunFinal` has populated `insn_lengths`.
  constexpr std::string_view kSource = R"(
extern float g_min_val;
extern float g_clamp_val;
extern float g_inner_val;
extern float g_fallback_table[16];
float clamp_or_lookup(int bypass, int idx, float x) {
  float out = 0.0f;
  if (!bypass) {
    if (x >= g_min_val) {
      if (x < g_clamp_val) {
        if (x < g_inner_val) {
          out = g_clamp_val;
        }
      } else {
        out = g_clamp_val;
      }
    } else {
      out = g_fallback_table[idx];
    }
  }
  return out;
}
)";
  const auto trace = hooks_.TraceForwardCompilation(kSource, "clamp_or_lookup",
                                                    {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"},
                                                    "optimize_skip_form2_regression");
  for (const auto& snap : trace.subfunction_snapshots) {
    if (snap.subfunction_id != SubfunctionId::kFillSimpleDelaySlots &&
        snap.subfunction_id != SubfunctionId::kFillEagerDelaySlots &&
        snap.subfunction_id != SubfunctionId::kRelaxDelaySlots &&
        snap.subfunction_id != SubfunctionId::kMakeReturnInsns) {
      continue;
    }
    const RightInverseResult sub_res = verifier_.VerifySubfunctionBoundaryRightInverse(snap);
    EXPECT_TRUE(sub_res.matches) << SubfunctionIdName(snap.subfunction_id) << ": "
                                 << sub_res.diff_detail;
  }
  const RightInverseResult stage0_res =
      verifier_.VerifyFinalAndGasStageRightInverse(trace.stage0_input);
  EXPECT_TRUE(stage0_res.matches) << stage0_res.diff_detail;
}

// Genuine 2-pass `MAX_REORG_PASSES = 2` (`reorg.c:1090, 4326-4334`) positive
// test: constructs clean-room `.11.jump2` CFGs where real GCC pass 1 exposes a
// new pass 2 transformation, asserts non-vacuously that 1-pass != 2-pass
// against real GCC, and verifies `VerifyDbrStageRightInverse` matches
// bit-for-bit.
TEST_F(Pass01DbrScheduleTest, GenuineTwoPassMaxReorgPassesPositiveRightInverse) {
  auto run_one_pass_dbr = [&](const RtlControlFlowGraph& jump2_cfg, int opt_level,
                              const std::vector<std::string>& flags) {
    RtlControlFlowGraph cur = jump2_cfg;
    for (SubfunctionId sub_id : {
             SubfunctionId::kFillSimpleDelaySlots,
             SubfunctionId::kFillEagerDelaySlots,
             SubfunctionId::kRelaxDelaySlots,
             SubfunctionId::kMakeReturnInsns,
         }) {
      cur = hooks_.ExecuteSubfunctionBoundary(sub_id, cur, {}, opt_level, flags).post_state;
    }
    return cur;
  };

  auto run_real_two_pass_dbr = [&](const RtlControlFlowGraph& jump2_cfg,
                                   const CompilationProfile& profile) {
    ResetUnfilledSlotsObstack(&ctx_, &hooks_);
    hooks_.ApplyCompilationProfile(profile);
    ctx_.MaterializeFromCfg(jump2_cfg);
    hooks_.RunDbrSchedule();
    return ctx_.DematerializeToCfg(nullptr, RtlPassKind::kDbr);
  };

  // Case 1 (`reorg.c:3822-3852` -> Pass 2 `fill_eager_delay_slots`
  // `reorg.c:3674-3697` / `fill_slots_from_thread` `reorg.c:3258-3620`):
  // Under `-O2 -mips1`, `B0`'s load is ineligible for a `-mips1` delay slot,
  // pass 1 `relax_delay_slots` swaps bare backward `bne` in `B1` with bare
  // `j L2` in `B2`, redirecting `B2` to `B1` (`L0`); pass 2
  // `fill_eager_delay_slots` / `fill_slots_from_thread` then steals
  // `v0 = v0 - 1` from `B1` into `B2`'s delay slot (matching the comment at
  // `reorg.c:3824-3825`: "The next pass might be able to fill the slots").
  // On inverse, pass 1 (`pass == 0`) unpacks `B2`'s `SEQUENCE` leaving `(eq:SI`
  // in `B1`, and pass 2 (`pass == 1`) of `InvertPass01DbrSchedule` is required
  // to invert `B1`/`B2` back to `(ne:SI`!
  {
    const CompilationProfile mips1_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-Wa,-g"}};
    RtlControlFlowGraph jump2_cfg;
    jump2_cfg.pass = RtlPassKind::kJump2;
    jump2_cfg.sideband.saved_gpr_regnos = {31};
    jump2_cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(set (reg:SI 2 v0) (mem:SI (reg:SI 5 a1)))",
                   "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
                   "(label_ref L1) (pc)))"},
                  {3, 1}),
        MakeBlock(1, true,
                  {"(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int -1)))",
                   "(set (pc) (if_then_else (ne:SI (reg:SI 2 v0) (const_int 0)) "
                   "(label_ref L0) (pc)))"},
                  {1, 2}),
        MakeBlock(2, false, {"(set (pc) (label_ref L2))"}, {4}),
        MakeBlock(3, true, {"(set (reg/i:SI 2 v0) (const_int -1))"}, {4}),
        MakeBlock(4, true,
                  {"(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
    };
    for (auto& blk : jump2_cfg.rpo_blocks) {
      blk.SyncRtlInsnsFromInstructions();
    }

    const RtlControlFlowGraph one_pass = run_one_pass_dbr(jump2_cfg, 2, mips1_o2.c_flags);
    const RtlControlFlowGraph two_pass = run_real_two_pass_dbr(jump2_cfg, mips1_o2);
    ASSERT_FALSE(one_pass.CompareAgainst(two_pass).MatchesExactly())
        << "Expected real GCC pass 2 to transform the CFG beyond pass 1!\n1-pass:\n"
        << one_pass.FormatSummary() << "\n2-pass:\n"
        << two_pass.FormatSummary();

    // Non-vacuously verify that pass 1 alone leaves `(eq:SI` in `B1` while
    // full 2-pass `InvertPass01DbrSchedule` fires on `pass == 1` to recover
    // `(ne:SI` in `B1`.
    RtlControlFlowGraph one_pass_inv = InvertMakeReturnInsns(two_pass, mips1_o2);
    one_pass_inv = InvertRelaxDelaySlots(one_pass_inv, mips1_o2);
    one_pass_inv = InvertFillEagerDelaySlots(one_pass_inv, mips1_o2);
    one_pass_inv = InvertFillSimpleDelaySlots(one_pass_inv, mips1_o2);
    const RtlControlFlowGraph two_pass_inv = InvertPass01DbrSchedule(two_pass, mips1_o2);
    ASSERT_GT(one_pass_inv.rpo_blocks.size(), 1u);
    ASSERT_GT(two_pass_inv.rpo_blocks.size(), 1u);
    ASSERT_FALSE(one_pass_inv.rpo_blocks[1].instructions.empty());
    ASSERT_FALSE(two_pass_inv.rpo_blocks[1].instructions.empty());
    EXPECT_NE(one_pass_inv.rpo_blocks[1].instructions.back().find("(eq:SI"), std::string::npos)
        << "Expected 1-pass inverse to still have swapped `(eq:SI` in B1:\n"
        << one_pass_inv.FormatSummary();
    EXPECT_NE(two_pass_inv.rpo_blocks[1].instructions.back().find("(ne:SI"), std::string::npos)
        << "Expected 2-pass InvertPass01DbrSchedule to recover `(ne:SI` in B1 on pass == 1:\n"
        << two_pass_inv.FormatSummary();
    EXPECT_FALSE(one_pass_inv.CompareAgainst(two_pass_inv).MatchesExactly());

    hooks_.ApplyCompilationProfile(mips1_o2);
    const RightInverseResult res = verifier_.VerifyDbrStageRightInverse(two_pass);
    EXPECT_TRUE(res.matches) << res.diff_detail << "\nexpected:\n"
                             << res.expected_summary << "\nactual:\n"
                             << res.actual_summary;
  }

  // Case 2 (`reorg.c:3940-3974` -> Pass 2 `fill_simple_delay_slots` on `(return)`):
  // Under `-O2 -mips2 -mcpu=r4000`, pass 1 leaves `(return)` bare because `L1:`
  // blocks backward search during pass 1 `fill_simple_delay_slots`, while pass 1
  // `relax_delay_slots` (`reorg.c:3940-3974`) eliminates `L0:`/`L1:` and unwraps
  // `v0 = 7` immediately before `(use v0); (return)` (`one_pass` has 0
  // `SEQUENCE`s). Pass 2 `fill_simple_delay_slots` (`reorg.c:4326-4334`) then
  // fills `(return)`'s delay slot with `v0 = 7` (`two_pass` has 1 `SEQUENCE`).
  {
    const CompilationProfile mips2_o2{.optimize_level = 2,
                                      .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
    RtlControlFlowGraph jump2_cfg;
    jump2_cfg.pass = RtlPassKind::kJump2;
    jump2_cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int -1)))",
                   "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
                   "(label_ref L0) (pc)))"},
                  {2, 1}),
        MakeBlock(1, false, {"(set (reg/i:SI 2 v0) (const_int 7))", "(set (pc) (label_ref L1))"},
                  {3}),
        MakeBlock(2, true, {"(set (pc) (label_ref L1))"}, {3}),
        MakeBlock(3, true,
                  {"(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
    };
    for (auto& blk : jump2_cfg.rpo_blocks) {
      blk.SyncRtlInsnsFromInstructions();
    }

    const RtlControlFlowGraph one_pass = run_one_pass_dbr(jump2_cfg, 2, mips2_o2.c_flags);
    const RtlControlFlowGraph two_pass = run_real_two_pass_dbr(jump2_cfg, mips2_o2);
    ASSERT_FALSE(one_pass.CompareAgainst(two_pass).MatchesExactly())
        << "Expected real GCC pass 2 to fill the newly exposed return delay slot!\n1-pass:\n"
        << one_pass.FormatSummary() << "\n2-pass:\n"
        << two_pass.FormatSummary();
    auto count_sequences = [](const RtlControlFlowGraph& cfg) {
      size_t count = 0;
      for (const auto& blk : cfg.rpo_blocks) {
        for (const auto& insn : blk.rtl_insns) {
          const auto parsed = insn.ParseExpr();
          if (parsed.ok() && parsed->op == RtlOp::kSequence) {
            ++count;
          }
        }
      }
      return count;
    };
    EXPECT_EQ(count_sequences(one_pass), 0u) << "1-pass:\n" << one_pass.FormatSummary();
    EXPECT_EQ(count_sequences(two_pass), 1u) << "2-pass:\n" << two_pass.FormatSummary();

    hooks_.ApplyCompilationProfile(mips2_o2);
    const RightInverseResult res = verifier_.VerifyDbrStageRightInverse(two_pass);
    EXPECT_TRUE(res.matches) << res.diff_detail << "\nexpected:\n"
                             << res.expected_summary << "\nactual:\n"
                             << res.actual_summary;
  }
}

// Negative / idempotency test for `MAX_REORG_PASSES = 2`: verifies that a
// 1-pass fixed-point CFG and an already-unpacked `.11.jump2` CFG terminate
// cleanly on pass 2 without double-inverting, and pass `VerifyDbrStageRightInverse`.
TEST_F(Pass01DbrScheduleTest, AlreadyUnpackedOnePassFixedPointTerminatesCleanlyRightInverse) {
  const CompilationProfile mips2_o2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  hooks_.ApplyCompilationProfile(mips2_o2);

  // 1. Clean 1-pass `.12.dbr` CFG: lifting once unpacks all `SEQUENCE`s into a
  //    clean 3-block `.11.jump2` fixed point without spurious pass-2
  //    relaxation; lifting a second time must be a no-op (zero
  //    double-inversion), and `VerifyDbrStageRightInverse` must pass.
  RtlControlFlowGraph dbr_cfg;
  dbr_cfg.pass = RtlPassKind::kDbr;
  dbr_cfg.rpo_blocks = {
      MakeBlock(0, false,
                {"(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int "
                 "0)) (label_ref L0) (pc)))) (insn (set (reg:SI 3 v1) (const_int 1)))])"},
                {2, 1}),
      MakeBlock(1, false,
                {"(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
                 "(insn (set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 3 v1))))])"},
                {}),
      MakeBlock(2, true,
                {"(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
                 "(insn (set (reg/i:SI 2 v0) (const_int 0)))])"},
                {}),
  };
  for (auto& blk : dbr_cfg.rpo_blocks) {
    blk.SyncRtlInsnsFromInstructions();
  }

  const RtlControlFlowGraph lifted_once = InvertPass01DbrSchedule(dbr_cfg, mips2_o2);
  ASSERT_EQ(lifted_once.pass, RtlPassKind::kJump2);
  ASSERT_EQ(lifted_once.rpo_blocks.size(), 3u) << lifted_once.FormatSummary();
  for (const auto& blk : lifted_once.rpo_blocks) {
    for (const auto& insn : blk.rtl_insns) {
      const auto parsed = insn.ParseExpr();
      ASSERT_TRUE(parsed.ok()) << parsed.status();
      EXPECT_NE(parsed->op, RtlOp::kSequence) << lifted_once.FormatSummary();
    }
  }
  const RtlControlFlowGraph lifted_twice = InvertPass01DbrSchedule(lifted_once, mips2_o2);
  EXPECT_TRUE(lifted_twice.CompareAgainst(lifted_once).MatchesExactly())
      << "once:\n"
      << lifted_once.FormatSummary() << "\ntwice:\n"
      << lifted_twice.FormatSummary();

  const RightInverseResult res = verifier_.VerifyDbrStageRightInverse(dbr_cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail;

  // 2. Already-unpacked CFG under `-O0` (`!RunsDbrSchedule`): terminates on
  //    pass 1 unchanged.
  const CompilationProfile o0_profile{.optimize_level = 0, .c_flags = {"-O0"}};
  const RtlControlFlowGraph lifted_o0 = InvertPass01DbrSchedule(lifted_once, o0_profile);
  EXPECT_TRUE(lifted_o0.CompareAgainst(lifted_once).MatchesExactly());
}

class Pass01DbrScheduleRoundTripTest : public ::testing::TestWithParam<RoundTripTestCase> {
 protected:
  static void SetUpTestSuite() {
    ctx = new GccContext();
    hooks = new FunctionHooks(ctx);
    provider = new ProductionPass01InverseProvider();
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
  static ProductionPass01InverseProvider* provider;
  static RightInverseVerifier* verifier;
};

GccContext* Pass01DbrScheduleRoundTripTest::ctx = nullptr;
FunctionHooks* Pass01DbrScheduleRoundTripTest::hooks = nullptr;
ProductionPass01InverseProvider* Pass01DbrScheduleRoundTripTest::provider = nullptr;
RightInverseVerifier* Pass01DbrScheduleRoundTripTest::verifier = nullptr;

TEST_P(Pass01DbrScheduleRoundTripTest, RoundTrip2480Cases) {
  const RoundTripTestCase& tc = GetParam();
  const auto cached_trace = gcc_harness::GetCachedSharedCorpusTrace(tc.test_name);
  ASSERT_TRUE(cached_trace.ok()) << tc.test_name << ": " << cached_trace.status();
  const gcc_harness::FunctionCompilationTrace& trace = **cached_trace;

  ctx->BeginFunction("harness_func");
  hooks->ApplyCompilationProfile(trace.stage0_input.profile);
  regclass_init();

  auto dbr_it = trace.pass_snapshots.find(RtlPassKind::kDbr);
  ASSERT_NE(dbr_it, trace.pass_snapshots.end()) << "Missing .12.dbr for " << tc.test_name;
  const RtlControlFlowGraph& post_dbr = dbr_it->second;

  // 1. Verify each of the 4 Stage 1 subfunction boundary snapshots via
  // `ProductionPass01InverseProvider`.
  for (const auto& snap : trace.subfunction_snapshots) {
    if (snap.subfunction_id != SubfunctionId::kFillSimpleDelaySlots &&
        snap.subfunction_id != SubfunctionId::kFillEagerDelaySlots &&
        snap.subfunction_id != SubfunctionId::kRelaxDelaySlots &&
        snap.subfunction_id != SubfunctionId::kMakeReturnInsns) {
      continue;
    }
    const RightInverseResult sub_res = verifier->VerifySubfunctionBoundaryRightInverse(snap);
    EXPECT_TRUE(sub_res.matches) << "Stage 1 subfunction boundary mismatch ("
                                 << gcc_harness::SubfunctionIdName(snap.subfunction_id) << ") for "
                                 << tc.test_name << ": " << sub_res.diff_detail
                                 << "\nsnap.pre_state:\n"
                                 << snap.pre_state.FormatSummary() << "\nexpected:\n"
                                 << sub_res.expected_summary << "\nactual:\n"
                                 << sub_res.actual_summary;
  }

  // 2. Whole-stage `InvertPass01DbrSchedule` (`provider->InvertDbrSchedule`)
  // composition right-inverse on `.12.dbr` (verifying 2-pass `MAX_REORG_PASSES`
  // idempotency on 1-pass `TraceForwardCompilation` `.12.dbr` snapshots).
  const RtlControlFlowGraph pre_dbr =
      provider->InvertDbrSchedule(post_dbr, trace.stage0_input.profile);
  ASSERT_FALSE(pre_dbr.rpo_blocks.empty()) << "Empty InvertPass01DbrSchedule for " << tc.test_name;
  EXPECT_EQ(pre_dbr.pass, RtlPassKind::kJump2);

  RtlControlFlowGraph replayed_dbr = pre_dbr;
  for (SubfunctionId sub_id : {
           SubfunctionId::kFillSimpleDelaySlots,
           SubfunctionId::kFillEagerDelaySlots,
           SubfunctionId::kRelaxDelaySlots,
           SubfunctionId::kMakeReturnInsns,
       }) {
    replayed_dbr = hooks
                       ->ExecuteSubfunctionBoundary(sub_id, replayed_dbr, {}, trace.optimize_level,
                                                    trace.c_flags)
                       .post_state;
  }
  const auto cmp = replayed_dbr.CompareAgainst(post_dbr);
  const auto jump2_it = trace.pass_snapshots.find(RtlPassKind::kJump2);
  EXPECT_TRUE(cmp.MatchesExactly())
      << "Stage 1 (.12.dbr) right-inverse mismatch for " << tc.test_name << ":\n"
      << cmp.mismatch_detail << "\nexpected (.12.dbr):\n"
      << post_dbr.FormatSummary() << "\nactual (.12.dbr):\n"
      << replayed_dbr.FormatSummary() << "\nexpected (.11.jump2):\n"
      << (jump2_it != trace.pass_snapshots.end() ? jump2_it->second.FormatSummary() : "<missing>")
      << "\nlifted pre_dbr (.11.jump2):\n"
      << pre_dbr.FormatSummary();

  // 3. Full fresh-context `VerifySuffixRightInverse` ($F_{0..1}(G_{1..0}(x_0)) = x_0$)
  //    lifting `p0 -> p1` once and replaying live through `dbr_schedule` -> `final` -> `gas`.
  ASSERT_FALSE(trace.stage0_input.machine_words.empty()) << "Test case: " << tc.test_name;

  const CumulativeLiftChain chain = LiftCumulativeChain(trace.stage0_input, RtlPassKind::kJump2);
  ASSERT_TRUE(chain.Ok()) << "LiftCumulativeChain(kJump2) failed at " << chain.failure_stage
                          << " for " << tc.test_name;
  const RtlControlFlowGraph& p1 = chain.stages.at(RtlPassKind::kJump2);

  const RightInverseResult suffix_res =
      verifier->VerifySuffixRightInverse(RtlPassKind::kJump2, trace.stage0_input, p1);
  EXPECT_TRUE(suffix_res.matches) << "Stage 0..1 suffix right-inverse mismatch for " << tc.test_name
                                  << ":\n"
                                  << suffix_res.diff_detail << "\nexpected:\n"
                                  << suffix_res.expected_summary << "\nactual:\n"
                                  << suffix_res.actual_summary;
}

TEST_F(Pass01DbrScheduleTest, MultiEpilogueFrameNormalizesToLegalJumpAndReplaysThroughDbr) {
  constexpr std::string_view kMultiEpilogueAsm = R"(
	.text
	.align	2
	.ent	multi_epi
multi_epi:
	.frame	$sp,24,$31
	.mask	0x80000000,-8
	.fmask	0x00000000,0
	subu	$sp,$sp,24
	.set	noreorder
	beq	$4,$0,$L2
	sw	$31,16($sp)
	.set	reorder
	jal	callee_a
	.set	noreorder
	lw	$31,16($sp)
	addiu	$2,$2,1
	j	$31
	addu	$sp,$sp,24
	.set	reorder
$L2:
	jal	callee_b
	lw	$31,16($sp)
	addu	$sp,$sp,24
	j	$31
	.end	multi_epi
)";
  Stage0FunctionInput multi_epi = hooks_.RunGasMdAssembleWithMetadata(kMultiEpilogueAsm);
  multi_epi.profile.optimize_level = 2;
  multi_epi.profile.c_flags = {"-O2", "-Wa,-g"};
  hooks_.ApplyCompilationProfile(multi_epi.profile);
  const RtlControlFlowGraph dbr_cfg = InvertFinalAndGasFunction(multi_epi);
  ASSERT_FALSE(dbr_cfg.rpo_blocks.empty());
  const RightInverseResult dbr_res = verifier_.VerifyDbrStageRightInverse(dbr_cfg);
  EXPECT_TRUE(dbr_res.matches) << dbr_res.diff_detail << "\nexpected:\n"
                               << dbr_res.expected_summary << "\nactual:\n"
                               << dbr_res.actual_summary;
  const RtlControlFlowGraph jump2_cfg = InvertPass01DbrSchedule(dbr_cfg);
  ASSERT_FALSE(jump2_cfg.rpo_blocks.empty());

  // Forward replay through `dbr_schedule` + `final` on a fresh `GccContext` must
  // never hit an illegal interior `(return)` with `tsize > 0`.
  GccContext fresh_ctx;
  FunctionHooks fresh_hooks(&fresh_ctx);
  fresh_hooks.ApplyCompilationProfile(multi_epi.profile);
  RtlControlFlowGraph replayed_dbr =
      fresh_hooks
          .ExecuteSubfunctionBoundary(
              SubfunctionId::kMakeReturnInsns,
              fresh_hooks
                  .ExecuteSubfunctionBoundary(
                      SubfunctionId::kRelaxDelaySlots,
                      fresh_hooks
                          .ExecuteSubfunctionBoundary(
                              SubfunctionId::kFillEagerDelaySlots,
                              fresh_hooks
                                  .ExecuteSubfunctionBoundary(SubfunctionId::kFillSimpleDelaySlots,
                                                              jump2_cfg, {}, 2, {"-O2", "-Wa,-g"})
                                  .post_state,
                              {}, 2, {"-O2", "-Wa,-g"})
                          .post_state,
                      {}, 2, {"-O2", "-Wa,-g"})
                  .post_state,
              {}, 2, {"-O2", "-Wa,-g"})
          .post_state;
  fresh_hooks.ApplyCompilationProfile(multi_epi.profile);
  auto first = fresh_ctx.MaterializeFromCfg(replayed_dbr);
  ASSERT_NE(first, nullptr);
  const std::string emitted_asm = fresh_hooks.RunFinal();
  Stage0FunctionInput reassembled = fresh_hooks.RunGasMdAssembleWithMetadata(emitted_asm);
  ASSERT_FALSE(reassembled.machine_words.empty());
  reassembled.profile = multi_epi.profile;
  const RightInverseResult suffix_res =
      verifier_.VerifySuffixRightInverse(RtlPassKind::kJump2, reassembled);
  EXPECT_TRUE(suffix_res.matches) << suffix_res.diff_detail << "\nexpected:\n"
                                  << suffix_res.expected_summary << "\nactual:\n"
                                  << suffix_res.actual_summary;
}

TEST_F(Pass01DbrScheduleTest,
       TwoPassFallthroughStealFromTargetStolenUncondJumpAndUseReturnRightInverse) {
  const CompilationProfile mips2_o2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_real_two_pass_dbr = [&](const RtlControlFlowGraph& jump2_cfg) {
    ResetUnfilledSlotsObstack(&ctx_, &hooks_);
    hooks_.ApplyCompilationProfile(mips2_o2);
    ctx_.MaterializeFromCfg(jump2_cfg);
    hooks_.RunDbrSchedule();
    return ctx_.DematerializeToCfg(nullptr, RtlPassKind::kDbr);
  };

  // 1. Two-pass fallthrough steal from pass-1 target-stolen uncond jump
  //    (`reorg.c:1090, 1710-1765, 3633-3742, 4332`): pass 1 steals `t0 = 11` from
  //    `B3` into `B1`'s unconditional jump; pass 2 steals it from `B1` into `B0`'s
  //    conditional branch (annulled because `B2` reads `t0`). `InvertPass01DbrSchedule`
  //    unwinds both passes via `HasSimpleUncondTargetStealSequence` and passes
  //    full 2-pass replay.
  {
    RtlControlFlowGraph jump2_cfg;
    jump2_cfg.pass = RtlPassKind::kJump2;
    jump2_cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(set (reg:SI 8 t0) (mem:SI (reg:SI 4 a0)))",
                   "(set (pc) (if_then_else (eq:SI (reg:SI 8 t0) (const_int 0)) "
                   "(label_ref L0) (pc)))"},
                  {2, 1}),
        MakeBlock(1, false, {"(set (pc) (label_ref L1))"}, {3}),
        MakeBlock(2, true,
                  {"(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (const_int 3)))",
                   "(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                  {}),
        MakeBlock(3, true,
                  {"(set (reg:SI 8 t0) (const_int 11))",
                   "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (const_int 2)))",
                   "(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                  {}),
    };
    jump2_cfg.rpo_blocks[1].has_trailing_barrier = true;
    jump2_cfg.sideband.basic_block_live_at_start = {
        {0, {4, 29, 31}},
        {1, {29, 31}},
        {2, {8, 29, 31}},
        {3, {29, 31}},
    };
    for (auto& blk : jump2_cfg.rpo_blocks) {
      blk.SyncRtlInsnsFromInstructions();
    }
    const RtlControlFlowGraph two_pass = run_real_two_pass_dbr(jump2_cfg);
    hooks_.ApplyCompilationProfile(mips2_o2);
    const RightInverseResult res = verifier_.VerifyDbrStageRightInverse(two_pass);
    EXPECT_TRUE(res.matches) << res.diff_detail << "\nexpected:\n"
                             << res.expected_summary << "\nactual:\n"
                             << res.actual_summary;
  }

  // 2. Shared `(use v0); (return)` epilogue with target-stolen `insn/s` branch
  //    (`reorg.c:1678, 3423-3427, 3884-3899`): `InvertPass01DbrSchedule` emits
  //    the two-block `tramp_blk + hop_blk` pre-image so 2-pass `dbr_schedule`
  //    threads back to `L_ret` before `(use v0)` without splitting the exit block.
  {
    RtlControlFlowGraph dbr_cfg;
    dbr_cfg.pass = RtlPassKind::kDbr;
    dbr_cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) "
                   "(const_int 0)) (label_ref L0) (pc)))) "
                   "(insn (set (reg/i:SI 2 v0) (reg:SI 5 a1)))])"},
                  {3, 1}),
        MakeBlock(1, false,
                  {"(set (reg:SI 10 t2) (mem:SI (reg:SI 4 a0)))",
                   "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 10 t2) "
                   "(const_int 0)) (label_ref L1) (pc)))) "
                   "(insn/s (set (reg:SI 10 t2) (plus:SI (reg:SI 10 t2) (const_int 7))) "
                   "(expr_list:REG_UNUSED (reg:SI 10 t2) (nil)))])"},
                  {4, 2}),
        MakeBlock(2, false,
                  {"(sequence [(jump_insn (set (pc) (label_ref L1))) "
                   "(insn (set (reg:SI 10 t2) (const_int 9)) "
                   "(expr_list:REG_UNUSED (reg:SI 10 t2) (nil)))])"},
                  {4}),
        MakeBlock(3, true, {"(set (reg/i:SI 2 v0) (plus:SI (reg:SI 5 a1) (const_int 1)))"}, {4}),
        MakeBlock(4, true,
                  {"(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
    };
    for (auto& blk : dbr_cfg.rpo_blocks) {
      blk.SyncRtlInsnsFromInstructions();
    }
    hooks_.ApplyCompilationProfile(mips2_o2);
    const RightInverseResult res = verifier_.VerifyDbrStageRightInverse(dbr_cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail << "\nexpected:\n"
                             << res.expected_summary << "\nactual:\n"
                             << res.actual_summary;
  }
}

TEST_F(Pass01DbrScheduleTest, StolenReturnUseDeadNoteSplitSubregPositiveAndZeroNoteNegative) {
  const CompilationProfile mips2_o2{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"},
  };

  // 1. Positive (`reorg.c:2283-2306`, `Int64BitwiseOps` pattern): a split
  //    `SUBREG` return delay slot carrying a single stolen `(REG_DEAD (const_int 0))`
  //    restores `(REG_DEAD (reg/i:DI 2 v0))` onto the intervening bare `USE`
  //    without duplicating notes onto the unpacked delay slot, and passes live
  //    GCC `VerifyDbrStageRightInverse`.
  {
    RtlControlFlowGraph dbr_cfg;
    dbr_cfg.pass = RtlPassKind::kDbr;
    dbr_cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {
                      "(set (subreg:SI (reg/i:DI 2 v0) 0) "
                      "(xor:SI (subreg:SI (reg/v:DI 4 a0) 0) (subreg:SI (reg:DI 2 v0) 0)))",
                      "(use (reg/i:DI 2 v0))",
                      "(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
                      "(insn (set (subreg:SI (reg/i:DI 2 v0) 1) "
                      "(xor:SI (subreg:SI (reg/v:DI 4 a0) 1) (subreg:SI (reg:DI 2 v0) 1))) "
                      "(expr_list:REG_DEAD (const_int 0) (nil)))])",
                  },
                  {}),
    };
    dbr_cfg.sideband.basic_block_live_at_start = {{0, {2, 3, 4, 5, 29, 31}}};
    dbr_cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();

    const RtlControlFlowGraph pre = InvertPass01DbrSchedule(dbr_cfg, mips2_o2);
    ASSERT_EQ(pre.rpo_blocks.size(), 1u);
    ASSERT_EQ(pre.rpo_blocks[0].instructions.size(), 4u);
    EXPECT_EQ(pre.rpo_blocks[0].instructions[1].find("REG_DEAD"), std::string::npos)
        << pre.rpo_blocks[0].instructions[1];
    EXPECT_EQ(pre.rpo_blocks[0].instructions[2],
              "(use (reg/i:DI 2 v0)) (expr_list:REG_DEAD (reg/i:DI 2 v0) (nil))");

    hooks_.ApplyCompilationProfile(mips2_o2);
    const RightInverseResult res = verifier_.VerifyDbrStageRightInverse(dbr_cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail << "\nexpected:\n"
                             << res.expected_summary << "\nactual:\n"
                             << res.actual_summary;
  }

  // 2. Negative: a bare `(use (reg/i:SI 2 v0))` before a `(return)` `SEQUENCE`
  //    whose delay slot carries zero `(const_int 0)` notes and only defines `$v0`
  //    must NOT receive a spurious `(REG_DEAD (reg/i:SI 2 v0))` note.
  {
    RtlControlFlowGraph dbr_cfg;
    dbr_cfg.pass = RtlPassKind::kDbr;
    dbr_cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {
                      "(use (reg/i:SI 2 v0))",
                      "(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
                      "(insn (set (reg/i:SI 2 v0) (const_int 7)))])",
                  },
                  {}),
    };
    dbr_cfg.sideband.basic_block_live_at_start = {{0, {29, 31}}};
    dbr_cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();

    const RtlControlFlowGraph pre = InvertPass01DbrSchedule(dbr_cfg, mips2_o2);
    ASSERT_EQ(pre.rpo_blocks.size(), 1u);
    ASSERT_EQ(pre.rpo_blocks[0].instructions.size(), 3u);
    EXPECT_EQ(pre.rpo_blocks[0].instructions[1], "(use (reg/i:SI 2 v0))");
  }
}

INSTANTIATE_TEST_SUITE_P(SharedRoundTripSuite, Pass01DbrScheduleRoundTripTest,
                         ::testing::ValuesIn(GetSharedRoundTripTestCases()),
                         [](const ::testing::TestParamInfo<RoundTripTestCase>& info) {
                           return info.param.test_name;
                         });

}  // namespace
}  // namespace rom_nom_nom::lifter
