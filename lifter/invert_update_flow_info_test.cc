#include "lifter/invert_update_flow_info.h"

#include <string>
#include <vector>

#include "core/compiler_flags.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "gtest/gtest.h"
#include "lifter/sched_model.h"

namespace rom_nom_nom::lifter {
namespace {

// Positive + Negative unit test for `InvertUpdateFlowInfoForSched1Replay`'s
// `sideband.reg_n_sets` restoration (`sched.c:4825-4854`,
// `local-alloc.c:1021-1064`):
// - Positive: when a split `large_int` (`lui` + `ori`, `0x7fffffff`) merges and
//   replays `kSched1` cleanly, `reg_n_sets[r]` is decremented by 1 (`2 -> 1`).
// - Negative: when a block's merge fails `kSched1` replay at both `ori` and
//   `lui` placements and reverts to `unsched_cfg` (keeping both `lui` and
//   `ori`), `reg_n_sets[r]` MUST be restored to `2` (NOT left at `1`, which
//   would cause `update_equiv_regs` at `local-alloc.c:1021-1064` to spuriously
//   promote `REG_EQUAL` -> `REG_EQUIV` and double `reg_live_length`), while
//   blocks whose merge is retained still keep `reg_n_sets == 1`.
TEST(InvertUpdateFlowInfoTest, ForSched1ReplayRestoresRegNSetsOnRevertedBlocksOnly) {
  const CompilationProfile o2_mips1{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  RtlControlFlowGraph unsched_cfg;
  unsched_cfg.pass = RtlPassKind::kSched;
  unsched_cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
  unsched_cfg.sideband.basic_block_live_at_start[1] = {4, 5, 29, 31};
  unsched_cfg.sideband.reg_n_sets = {{72, 2}, {73, 2}, {74, 2}, {75, 1}, {76, 1}};
  unsched_cfg.sideband.reg_n_refs = {{72, 3}, {73, 3}, {74, 3}, {75, 2}, {76, 2}};
  unsched_cfg.sideband.reg_live_length = {{72, 2}, {73, 4}, {74, 2}, {75, 1}, {76, 2}};
  unsched_cfg.sideband.max_regno = 77;

  // B0 (Positive): adjacent `lui`+`ori` (`0x7fffffff`) into `r72` merges cleanly
  // and replays identically under `kSched1`, so `reg_n_sets[72]` decrements
  // `2 -> 1`. Also defines `r74` once so `reg_n_sets[74] == 2` (matching
  // `reg_n_sets[73] == 2` -> equal `BirthingInsnP == false`, weight `0`, in B1).
  RtlBasicBlock b0;
  b0.id = 0;
  b0.successors = {1};
  b0.AddPatternOnly("(set (reg:SI 72) (const_int 2147418112))");
  b0.AddPatternOnly(
      "(set (reg:SI 72) (ior:SI (reg:SI 72) (const_int 65535))) "
      "(expr_list:REG_EQUAL (const_int 2147483647) (nil))");
  b0.AddPatternOnly(
      "(set (mem:SI (reg:SI 4 a0)) (reg:SI 72)) (expr_list:REG_DEAD (reg:SI 72) (nil))");
  b0.AddPatternOnly("(set (reg:SI 74) (const_int 7)) (expr_list:REG_UNUSED (reg:SI 74) (nil))");
  b0.SyncRtlInsnsFromInstructions();

  // B1 (Negative — guaranteed revert via two equal-depth, equal-weight chains):
  // Chain A: `lui r73` (LUID 0, prio 4, wt +1) -> `ori r73` (LUID 3, prio 3, wt 0) -> `add r75` ->
  // `v0`. Chain B: `add1 r74` (LUID 1, prio 4, wt +1) -> `add2 r76` (LUID 2, prio 3, wt 0) -> `add
  // r75` -> `v0`. `a1` stays live until `v0` so `add1` has weight `+1` (matching `lui`) and `add2`
  // has weight `0` (matching `ori`).
  // - Unmerged `[lui(0), add1(1), add2(2), ori(3), add(4), v0(5)]` replays
  //   identically (cycle 0: `lui` beats `add1` by LUID 0 < 1; cycle 1: `add1`
  //   prio 4 > `ori` prio 3; cycle 2: `add2` beats `ori` by LUID 2 < 3).
  // - Merged at `ori` slot (`[add1(0), add2(1), lui(2), ori(3)]`): cycle 0 picks
  //   `add1` (LUID 0 < 2) -> mismatch!
  // - Merged at `lui` slot (`[lui(0), ori(1), add1(2), add2(3)]`): cycle 2 picks
  //   `ori` (LUID 1 < 3) -> mismatch!
  // Thus B1 MUST revert to `unsched_cfg.rpo_blocks[1]` and restore
  // `reg_n_sets[73] == 2` while B0 keeps `reg_n_sets[72] == 1`.
  RtlBasicBlock b1;
  b1.id = 1;
  b1.has_label = true;
  b1.predecessors = {0};
  b1.AddPatternOnly("(set (reg:SI 73) (const_int 2147418112))");
  b1.AddPatternOnly("(set (reg:SI 74) (plus:SI (reg:SI 5 a1) (const_int 1)))");
  b1.AddPatternOnly(
      "(set (reg:SI 76) (plus:SI (reg:SI 74) (const_int 2))) "
      "(expr_list:REG_DEAD (reg:SI 74) (nil))");
  b1.AddPatternOnly(
      "(set (reg:SI 73) (ior:SI (reg:SI 73) (const_int 65535))) "
      "(expr_list:REG_EQUAL (const_int 2147483647) (nil))");
  b1.AddPatternOnly(
      "(set (reg:SI 75) (plus:SI (reg:SI 73) (reg:SI 76))) "
      "(expr_list:REG_DEAD (reg:SI 73) (expr_list:REG_DEAD (reg:SI 76) (nil)))");
  b1.AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 75) (reg:SI 5 a1))) "
      "(expr_list:REG_DEAD (reg:SI 75) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))");
  b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
  b1.SyncRtlInsnsFromInstructions();

  unsched_cfg.rpo_blocks = {b0, b1};
  const RtlControlFlowGraph sched1_cfg_x =
      sched_model::RunScheduleInsns(unsched_cfg, o2_mips1, sched_model::Phase::kSched1);
  ASSERT_EQ(sched1_cfg_x.rpo_blocks.size(), 2u);
  ASSERT_EQ(sched1_cfg_x.rpo_blocks[1].instructions.size(), b1.instructions.size());

  const RtlControlFlowGraph out =
      InvertUpdateFlowInfoForSched1Replay(unsched_cfg, sched1_cfg_x, o2_mips1);
  ASSERT_EQ(out.rpo_blocks.size(), 2u);

  // Positive: B0 retained its `large_int` merge (4 -> 3 insns) -> `reg_n_sets[72] == 1`.
  EXPECT_EQ(out.rpo_blocks[0].instructions.size(), 3u);
  ASSERT_TRUE(out.sideband.reg_n_sets.contains(72));
  EXPECT_EQ(out.sideband.reg_n_sets.at(72), 1);

  // Negative: B1 reverted to unmerged `lui` + `ori` (7 insns) -> `reg_n_sets[73]`
  // MUST be restored to `2` (not left at `1`!).
  ASSERT_EQ(out.rpo_blocks[1].instructions.size(), b1.instructions.size());
  ASSERT_TRUE(out.sideband.reg_n_sets.contains(73));
  EXPECT_EQ(out.sideband.reg_n_sets.at(73), 2);
}

// Positive + Negative unit test for `RestorePreSched1FlowLiveness` preserving
// block-0 `sched.c:3191-3214` unscheduled hard-reg-source prefix `REG_DEAD`
// note order while canonicalizing scheduled-region insns to `flow.c` order.
TEST(InvertUpdateFlowInfoTest, PreservesBlock0Sched1PrefixRegDeadOrderOnly) {
  const CompilationProfile o2_mips1{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  auto dead_reg_order = [](const std::string& insn_text) -> std::vector<int> {
    std::vector<int> regs;
    const auto pn = ParsePatternAndNotes(insn_text);
    if (!pn.ok()) {
      return regs;
    }
    for (const RtlRegNote& note : pn->reg_notes) {
      if (note.kind == RtlMachineMode::kRegDead && note.datum.IsReg()) {
        regs.push_back(note.datum.RegNo());
      }
    }
    return regs;
  };

  // Positive: multi-insn block 0 whose leading insn is a hard-reg-source store
  // (`SET_SRC == (reg:HI 5 a1)` skipped by `sched.c:3197-3214`) with `combine`
  // note order `[4, 5]` (`REG_DEAD a0`, `REG_DEAD a1`). `sched1` preserves that
  // exact order verbatim, so `RestorePreSched1FlowLiveness` must NOT flip it to
  // `flow.c`'s `[5, 4]`. Meanwhile, a non-prefix store after a non-absorbable
  // insn (inside the scheduled region) IS canonicalized to `flow.c` `[7, 6]`.
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kSched;
  cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 7, 29, 31};
  cfg.sideband.max_regno = 76;
  RtlBasicBlock b0;
  b0.id = 0;
  b0.AddPatternOnly(
      "(set (mem/s:HI (plus:SI (reg:SI 4 a0) (const_int 6))) (reg:HI 5 a1)) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:HI 5 a1) (nil)))");
  b0.AddPatternOnly("(set (reg:SI 72) (const_int 11))");
  b0.AddPatternOnly(
      "(set (mem:SI (symbol_ref:SI (\"__uinfo_sink\"))) (reg:SI 72)) "
      "(expr_list:REG_DEAD (reg:SI 72) (nil))");
  b0.AddPatternOnly(
      "(set (mem/s:HI (plus:SI (reg:SI 6 a2) (const_int 8))) (reg:HI 7 a3)) "
      "(expr_list:REG_DEAD (reg:SI 6 a2) (expr_list:REG_DEAD (reg:HI 7 a3) (nil)))");
  b0.SyncRtlInsnsFromInstructions();
  cfg.rpo_blocks = {b0};

  const RtlControlFlowGraph out = InvertUpdateFlowInfoForSched1Replay(cfg, cfg, o2_mips1);
  ASSERT_EQ(out.rpo_blocks.size(), 1u);
  ASSERT_EQ(out.rpo_blocks[0].instructions.size(), 4u);
  EXPECT_EQ(dead_reg_order(out.rpo_blocks[0].instructions[0]), (std::vector<int>{4, 5}));
  EXPECT_EQ(dead_reg_order(out.rpo_blocks[0].instructions[3]), (std::vector<int>{7, 6}));

  // Negative: single-insn block 0 (`head == tail` at `sched.c:3197`, NOT skipped
  // by `schedule_block`) MUST still be canonicalized to `flow.c` order `[5, 4]`.
  RtlControlFlowGraph single_cfg;
  single_cfg.pass = RtlPassKind::kSched;
  single_cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
  single_cfg.sideband.max_regno = 72;
  RtlBasicBlock single_b0;
  single_b0.id = 0;
  single_b0.AddPatternOnly(
      "(set (mem/s:HI (plus:SI (reg:SI 4 a0) (const_int 6))) (reg:HI 5 a1)) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:HI 5 a1) (nil)))");
  single_b0.SyncRtlInsnsFromInstructions();
  single_cfg.rpo_blocks = {single_b0};

  const RtlControlFlowGraph single_out =
      InvertUpdateFlowInfoForSched1Replay(single_cfg, single_cfg, o2_mips1);
  ASSERT_EQ(single_out.rpo_blocks.size(), 1u);
  ASSERT_EQ(single_out.rpo_blocks[0].instructions.size(), 1u);
  EXPECT_EQ(dead_reg_order(single_out.rpo_blocks[0].instructions[0]), (std::vector<int>{5, 4}));
}

// Positive + Negative unit test for `SummarizeInsnForSched1Deaths` recording
// `RtlOp::kUse` operands in `read_words` (`flow.c:2360`) so Stage 6 preserves
// `(REG_DEAD (reg:SI p))` on combine spill `USE` anchors when `p` dies there,
// while still stripping `REG_DEAD` if `p` is read later in the block.
TEST(InvertUpdateFlowInfoTest, PreservesRegDeadOnCombineUseAnchorPositiveAndNegative) {
  const CompilationProfile o2_mips2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  auto run_case = [&](bool read_later_in_block) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched;
    cfg.sideband.basic_block_live_at_start[0] = {4, 29, 31, 100};
    cfg.sideband.max_regno = 101;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(use (reg:SI 100)) (expr_list:REG_DEAD (reg:SI 100) (nil))");
    if (read_later_in_block) {
      b0.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 100))) "
          "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 100) (nil)))");
    } else {
      b0.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    }
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {b0};
    return InvertUpdateFlowInfoForSched1Replay(cfg, cfg, o2_mips2);
  };

  // Positive: `r100` dies at `(use (reg:SI 100))`, so `REG_DEAD` is preserved.
  const RtlControlFlowGraph pos = run_case(/*read_later_in_block=*/false);
  ASSERT_EQ(pos.rpo_blocks.size(), 1u);
  ASSERT_EQ(pos.rpo_blocks[0].instructions.size(), 3u);
  EXPECT_NE(pos.rpo_blocks[0].instructions[0].find("REG_DEAD (reg:SI 100)"), std::string::npos)
      << pos.FormatSummary();

  // Negative: `r100` is read later in `b0`, so `REG_DEAD` is stripped from `USE`
  // and retained on the later real last-use instruction.
  const RtlControlFlowGraph neg = run_case(/*read_later_in_block=*/true);
  ASSERT_EQ(neg.rpo_blocks.size(), 1u);
  ASSERT_EQ(neg.rpo_blocks[0].instructions.size(), 3u);
  EXPECT_EQ(neg.rpo_blocks[0].instructions[0].find("REG_DEAD"), std::string::npos)
      << neg.FormatSummary();
  EXPECT_NE(neg.rpo_blocks[0].instructions[1].find("REG_DEAD (reg:SI 100)"), std::string::npos)
      << neg.FormatSummary();
}

}  // namespace
}  // namespace rom_nom_nom::lifter
