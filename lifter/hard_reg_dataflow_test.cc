#include "lifter/hard_reg_dataflow.h"

#include <string>
#include <vector>

#include "core/compiler_flags.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace rom_nom_nom::lifter {
namespace {

using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::UnorderedElementsAre;

RtlControlFlowGraph MakeCfg(RtlPassKind pass, std::vector<RtlBasicBlock> blocks) {
  RtlControlFlowGraph cfg;
  cfg.pass = pass;
  cfg.rpo_blocks = std::move(blocks);
  for (auto& blk : cfg.rpo_blocks) {
    blk.SyncRtlInsnsFromInstructions();
  }
  return cfg;
}

TEST(HardRegDataflowTest, MipsModeByteSizeAndHardRegNregsMatchMipsH) {
  EXPECT_EQ(MipsModeByteSize(RtlMachineMode::kQi), 1);
  EXPECT_EQ(MipsModeByteSize(RtlMachineMode::kHi), 2);
  EXPECT_EQ(MipsModeByteSize(RtlMachineMode::kSi), 4);
  EXPECT_EQ(MipsModeByteSize(RtlMachineMode::kDi), 8);
  EXPECT_EQ(MipsModeByteSize(RtlMachineMode::kSf), 4);
  EXPECT_EQ(MipsModeByteSize(RtlMachineMode::kDf), 8);

  // `config/mips/mips.h:1255-1258`: 32-bit GPRs/FPRs pair for DI/DF, 64-bit
  // GPRs/FPRs hold DI/DF in a single hard register, and HILO=66 (`!FP_REG_P`)
  // uses `UNITS_PER_WORD` (2 regs for DI when `gp64=false`, 1 when `gp64=true`).
  EXPECT_EQ(MipsHardRegNregs(4, RtlMachineMode::kDi, /*gp64=*/false, /*fp64=*/false), 2);
  EXPECT_EQ(MipsHardRegNregs(4, RtlMachineMode::kDi, /*gp64=*/true, /*fp64=*/false), 1);
  EXPECT_EQ(MipsHardRegNregs(32, RtlMachineMode::kDf, /*gp64=*/false, /*fp64=*/false), 2);
  EXPECT_EQ(MipsHardRegNregs(32, RtlMachineMode::kDf, /*gp64=*/false, /*fp64=*/true), 1);
  EXPECT_EQ(MipsHardRegNregs(66, RtlMachineMode::kDi, /*gp64=*/false, /*fp64=*/false), 2);
  EXPECT_EQ(MipsHardRegNregs(66, RtlMachineMode::kDi, /*gp64=*/true, /*fp64=*/false), 1);

  EXPECT_EQ(HardRegSpanMask64(4, RtlMachineMode::kDi, /*gp64=*/false, /*fp64=*/false),
            (uint64_t{1} << 4) | (uint64_t{1} << 5));
  EXPECT_EQ(HardRegSpanMask64(4, RtlMachineMode::kDi, /*gp64=*/true, /*fp64=*/false),
            uint64_t{1} << 4);
  EXPECT_EQ(HardRegSpanMask64(32, RtlMachineMode::kDf, /*gp64=*/false, /*fp64=*/false),
            (uint64_t{1} << 32) | (uint64_t{1} << 33));
  EXPECT_EQ(HardRegSpanMask64(64, RtlMachineMode::kSi, /*gp64=*/false, /*fp64=*/false), 0u);
  EXPECT_EQ(HardRegSpanMask64(-1, RtlMachineMode::kSi, /*gp64=*/false, /*fp64=*/false), 0u);
  EXPECT_EQ(HardRegSpanMask64FromCount(62, 4), (uint64_t{1} << 62) | (uint64_t{1} << 63));
  EXPECT_EQ(HardRegSpanMask64FromCount(16, 0), 0u);
}

TEST(HardRegDataflowTest, DetectMipsRegisterWidthFlagsFromProfileAndCfg) {
  RtlBasicBlock b0;
  b0.instructions = {
      "(set (reg:DI 2) (plus:DI (reg:DI 4) (const_int 1)))",
      "(return)",
  };
  RtlControlFlowGraph cfg = MakeCfg(RtlPassKind::kDbr, {b0});

  bool gp64 = false;
  bool fp64 = false;
  const CompilationProfile mips3{.optimize_level = 2, .c_flags = {"-mips3"}};
  DetectMipsRegisterWidthFlags(cfg, &mips3, &gp64, &fp64);
  EXPECT_TRUE(gp64);
  EXPECT_TRUE(fp64);

  const CompilationProfile mips2{.optimize_level = 2, .c_flags = {"-mips2"}};
  DetectMipsRegisterWidthFlags(cfg, &mips2, &gp64, &fp64);
  EXPECT_FALSE(gp64);
  EXPECT_FALSE(fp64);

  // Without a profile, `-mgp64` is inferred from DI arithmetic (`plus:DI`).
  DetectMipsRegisterWidthFlags(cfg, /*profile=*/nullptr, &gp64, &fp64);
  EXPECT_TRUE(gp64);
  EXPECT_FALSE(fp64);
}

TEST(HardRegDataflowTest, LookupKnownGccLibcallArgMaskMatchesMipsAbi) {
  const CompilationProfile o2_mips2{.optimize_level = 2, .c_flags = {"-mips2"}};
  const auto divdi3 =
      LookupKnownGccLibcallArgMask("__divdi3", /*gp64=*/false, /*fp64=*/false, &o2_mips2);
  ASSERT_TRUE(divdi3.has_value());
  EXPECT_EQ(*divdi3, (HardRegMask{0xF} << 4));

  const auto fixdfsi =
      LookupKnownGccLibcallArgMask("__fixdfsi", /*gp64=*/false, /*fp64=*/false, &o2_mips2);
  ASSERT_TRUE(fixdfsi.has_value());
  EXPECT_EQ(*fixdfsi, (HardRegMask{1} << 44) | (HardRegMask{1} << 45));

  const auto sin_o32 =
      LookupKnownGccLibcallArgMask("sin", /*gp64=*/false, /*fp64=*/false, &o2_mips2);
  ASSERT_TRUE(sin_o32.has_value());
  EXPECT_EQ(*sin_o32, (HardRegMask{1} << 44) | (HardRegMask{1} << 45));

  EXPECT_EQ(LookupKnownGccLibcallArgMask("user_helper", /*gp64=*/false, /*fp64=*/false, &o2_mips2),
            std::nullopt);
}

TEST(HardRegDataflowTest, ReconstructMissingCallFusageRecoversArgsAndDeletedEntryNoopMove) {
  // Entry saves `$ra` after `$s0`, copies `$a0 -> $s0`, prepares `$a1`, and calls
  // `callee` (`jump.c:434-465` deleted `(set (reg:SI 4) (reg:SI 16))` before call).
  RtlBasicBlock b0;
  b0.instructions = {
      "(set (reg/i:SI 29) (plus:SI (reg:SI 29) (const_int -32)))",
      "(set (mem:SI (plus:SI (reg:SI 29) (const_int 20))) (reg:SI 16))",
      "(set (mem:SI (plus:SI (reg:SI 29) (const_int 24))) (reg:SI 31))",
      "(set (reg:SI 16) (reg:SI 4))",
      "(set (reg:SI 5) (const_int 7))",
      "(call (mem:QI (symbol_ref:SI \"callee\")) (const_int 16))",
      "(set (reg/i:SI 2) (reg:SI 16))",
      "(return)",
  };
  RtlControlFlowGraph cfg = MakeCfg(RtlPassKind::kDbr, {b0});
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-mips2"}};

  ReconstructMissingCallFusage(&cfg, o2);
  ASSERT_EQ(cfg.rpo_blocks[0].rtl_insns.size(), b0.instructions.size());
  const RtlInsn& call_insn = cfg.rpo_blocks[0].rtl_insns[5];
  EXPECT_TRUE(call_insn.has_explicit_call_fusage);
  std::vector<int> fusage_regs;
  for (const RtlExpr& u : call_insn.call_fusage) {
    if (u.op == RtlOp::kUse && !u.children.empty() && u.children[0].IsReg()) {
      fusage_regs.push_back(u.children[0].RegNo());
    }
  }
  EXPECT_THAT(fusage_regs, UnorderedElementsAre(4, 5));
}

TEST(HardRegDataflowTest, RecomputePostReloadLiveAtStartAndQueriesTrackCrossBlockLiveness) {
  RtlBasicBlock b0;
  b0.instructions = {
      "(set (reg:SI 16) (reg:SI 4))",
      "(set (pc) (if_then_else (eq (reg:SI 5) (const_int 0)) "
      "(label_ref 20) (pc)))",
  };
  b0.successors = {1, 2};

  RtlBasicBlock b1;
  b1.instructions = {
      "(set (reg:SI 2) (plus:SI (reg:SI 16) (const_int 1)))",
      "(return)",
  };

  RtlBasicBlock b2;
  b2.instructions = {
      "(set (reg:SI 2) (const_int 0))",
      "(return)",
  };

  RtlControlFlowGraph cfg = MakeCfg(RtlPassKind::kDbr, {b0, b1, b2});
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-mips2"}};
  RecomputePostReloadLiveAtStart(&cfg, o2);

  ASSERT_TRUE(cfg.sideband.basic_block_live_at_start.contains(0));
  ASSERT_TRUE(cfg.sideband.basic_block_live_at_start.contains(1));
  EXPECT_THAT(cfg.sideband.basic_block_live_at_start.at(0), Contains(4));
  EXPECT_THAT(cfg.sideband.basic_block_live_at_start.at(0), Contains(5));
  EXPECT_THAT(cfg.sideband.basic_block_live_at_start.at(1), Contains(16));
  EXPECT_THAT(cfg.sideband.basic_block_live_at_start.at(2), Not(Contains(16)));

  const auto live_in = ComputePostReloadHardRegLiveIn(cfg);
  ASSERT_EQ(live_in.size(), 3U);
  EXPECT_THAT(live_in[1], Contains(16));
  EXPECT_THAT(live_in[2], Not(Contains(16)));

  const auto def_s0 = ParsePatternAndNotes("(set (reg:SI 16) (const_int 0))");
  ASSERT_TRUE(def_s0.ok());
  EXPECT_TRUE(IsAnyDefinedHardRegLiveAtBlockEntry(cfg, def_s0->pattern, 1));
  EXPECT_FALSE(IsAnyDefinedHardRegLiveAtBlockEntry(cfg, def_s0->pattern, 2));

  // `-O0` clears `basic_block_live_at_start`.
  const CompilationProfile o0{.optimize_level = 0, .c_flags = {"-mips2"}};
  RecomputePostReloadLiveAtStart(&cfg, o0);
  EXPECT_THAT(cfg.sideband.basic_block_live_at_start, IsEmpty());
}

TEST(HardRegDataflowTest, AttachHardRegNotesToElemHandlesDelaySlotConstZeroMarker) {
  auto pn = ParsePatternAndNotes("(set (reg:SI 2) (plus:SI (reg:SI 4) (const_int 1)))");
  ASSERT_TRUE(pn.ok());
  HardRegElemSummary esum;
  AnalyzeHardRegPatternAst(pn->pattern, /*gp64=*/false, /*fp64=*/false, &esum);

  // When `$4` dies in a delay slot, `reorg.c:915-920` replaces the `REG_DEAD`
  // operand with `(const_int 0)`.
  EXPECT_TRUE(AttachHardRegNotesToElem(&*pn, esum, /*live_after=*/(HardRegMask{1} << 2),
                                       /*fixed_mask=*/0, /*gp64=*/false, /*fp64=*/false,
                                       /*in_delay_slot=*/true));
  EXPECT_EQ(CountConstZeroRegDeadNotes(pn->reg_notes), 1U);
  EXPECT_FALSE(HasRegNote(pn->reg_notes, RtlMachineMode::kRegDead, 4));
}

TEST(HardRegDataflowTest, DbrPostSimpleMarkersSurvivePrefixDefAndUseAndStopAtCondBranches) {
  // Mirrors `reorg.c:2681-2780` (`mark_target_live_regs`):
  // `B2`'s conditional jump `SEQUENCE` sets `$t1` (`9`) in its non-`in_struct`
  // delay slot. When `B2`'s prefix defines AND reads `$t1` (`li $t1, 29; addu $t2, $t1, 30`),
  // `$t1` enters `needed.regs` and survives `reorg.c:2745-2747` after the
  // `update_block` marker sets `$t1` in `res->regs`; it propagates backward
  // through single-successor fallthrough `B1 -> B2` and stops at conditional
  // branch `B0 -> {B2, B1}`. When `B2`'s prefix defines `$t1` WITHOUT reading it,
  // `prefix_defs & ~prefix_uses` clears `$t1` so neither `B2` nor `B1` gets `$t1`.
  auto make_cfg = [](bool prefix_reads_t1) {
    RtlBasicBlock b0;
    b0.instructions = {
        "(set (pc) (if_then_else (ge:SI (reg:SI 4 a0) (const_int 0)) (label_ref L1) (pc)))",
    };
    b0.successors = {2, 1};

    RtlBasicBlock b1;
    b1.instructions = {
        "(set (reg:SI 3 v1) (const_int 1))",
    };
    b1.successors = {2};

    RtlBasicBlock b2;
    b2.has_label = true;
    b2.instructions = {
        "(set (reg:SI 9 t1) (const_int 29))",
        prefix_reads_t1 ? "(set (reg:SI 10 t2) (plus:SI (reg:SI 9 t1) (const_int 30)))"
                        : "(set (reg:SI 10 t2) (const_int 30))",
        "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 4 a0) (const_int 0)) "
        "(label_ref L2) (pc)))) "
        "(insn (set (reg:SI 9 t1) (ashift:SI (reg:SI 10 t2) (const_int 3))) "
        "(expr_list:REG_DEAD (const_int 0) (expr_list:REG_UNUSED (reg:SI 9 t1) (nil))))])",
    };
    b2.successors = {3, 4};

    RtlBasicBlock b3;
    b3.has_label = true;
    b3.instructions = {"(set (reg/i:SI 2 v0) (const_int 1))", "(use (reg/i:SI 2 v0))",
                       "(parallel[ (return) (use (reg:SI 31 ra)) ] )"};

    RtlBasicBlock b4;
    b4.instructions = {"(set (reg/i:SI 2 v0) (const_int 0))", "(use (reg/i:SI 2 v0))",
                       "(parallel[ (return) (use (reg:SI 31 ra)) ] )"};

    return MakeCfg(RtlPassKind::kDbr, {b0, b1, b2, b3, b4});
  };

  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  // Positive: prefix defines and reads `$t1` (`9`) -> `$t1` is live at `B2` and
  // single-successor fallthrough `B1`, and NOT propagated past conditional `B0`.
  RtlControlFlowGraph pos_cfg = make_cfg(/*prefix_reads_t1=*/true);
  RecomputePostReloadLiveAtStart(&pos_cfg, o2);
  ASSERT_TRUE(pos_cfg.sideband.basic_block_live_at_start.contains(2));
  ASSERT_TRUE(pos_cfg.sideband.basic_block_live_at_start.contains(1));
  ASSERT_TRUE(pos_cfg.sideband.basic_block_live_at_start.contains(0));
  EXPECT_THAT(pos_cfg.sideband.basic_block_live_at_start.at(2), Contains(9));
  EXPECT_THAT(pos_cfg.sideband.basic_block_live_at_start.at(1), Contains(9));
  EXPECT_THAT(pos_cfg.sideband.basic_block_live_at_start.at(0), Not(Contains(9)));

  // Negative: prefix defines `$t1` without reading it -> `$t1` is cleared and
  // absent from `B2`, `B1`, and `B0`.
  RtlControlFlowGraph neg_cfg = make_cfg(/*prefix_reads_t1=*/false);
  RecomputePostReloadLiveAtStart(&neg_cfg, o2);
  EXPECT_THAT(neg_cfg.sideband.basic_block_live_at_start.at(2), Not(Contains(9)));
  EXPECT_THAT(neg_cfg.sideband.basic_block_live_at_start.at(1), Not(Contains(9)));
  EXPECT_THAT(neg_cfg.sideband.basic_block_live_at_start.at(0), Not(Contains(9)));
}

TEST(HardRegDataflowTest, LoopIvArgDefConsumedByLoopExitCompareDoesNotLeakIntoCallFusage) {
  // Mirrors `loop.c:4819-4880` + `calls.c:1886-1904, 2483`: when an outgoing
  // arg GPR `$a1` (`5`) serves as a basic loop induction variable (`a1 = a1 + 1`)
  // consumed by a loop-exit comparison (`lt:SI a1, $fp`) in a back-edge block,
  // post-loop `call NextWord` must NOT synthesize a spurious `(use (reg:SI 5 a1))`
  // (positive). When `$a1` is set in a non-loop block (no back-edge) before the
  // call, `(use (reg:SI 5 a1))` IS reconstructed (negative).
  auto make_cfg = [](bool has_backedge) {
    RtlBasicBlock b0;
    b0.instructions = {
        "(set (reg:SI 30 $fp) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
        "(set (reg:SI 5 a1) (const_int 0))",
        "(set (pc) (if_then_else (le:SI (reg:SI 30 $fp) (const_int 0)) (label_ref L2) (pc)))",
    };
    b0.successors = {2, 1};

    RtlBasicBlock b1;
    b1.has_label = true;
    b1.instructions = {
        "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 5 a1)))",
        "(set (reg:SI 5 a1) (plus:SI (reg:SI 5 a1) (const_int 1)))",
        "(set (reg:SI 2 v0) (lt:SI (reg:SI 5 a1) (reg:SI 30 $fp)))",
        "(set (pc) (if_then_else (ne:SI (reg:SI 2 v0) (const_int 0)) (label_ref L1) (pc)))",
    };
    b1.successors = has_backedge ? std::vector<size_t>{1, 2} : std::vector<size_t>{2};

    RtlBasicBlock b2;
    b2.has_label = true;
    b2.instructions = {
        "(set (reg:SI 4 a0) (reg:SI 6 a2)) (expr_list:REG_DEAD (reg:SI 6 a2) (nil))",
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"NextWord\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )",
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 16 s0)))",
        "(use (reg/i:SI 2 v0))",
        "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
    };
    return MakeCfg(RtlPassKind::kDbr, {b0, b1, b2});
  };
  const CompilationProfile o2_mips1{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"},
  };

  auto fusage_regs = [](const RtlControlFlowGraph& cfg) {
    std::vector<int> regs;
    for (const RtlExpr& item : cfg.rpo_blocks[2].rtl_insns[1].call_fusage) {
      if (item.op == RtlOp::kUse && !item.children.empty() && item.children[0].IsReg()) {
        regs.push_back(item.children[0].RegNo());
      }
    }
    return regs;
  };

  // Positive: loop back-edge block consumes `$a1` IV in `lt:SI` -> only `$a0` (`4`).
  RtlControlFlowGraph pos = make_cfg(/*has_backedge=*/true);
  ReconstructMissingCallFusage(&pos, o2_mips1);
  EXPECT_THAT(fusage_regs(pos), Contains(4));
  EXPECT_THAT(fusage_regs(pos), Not(Contains(5)));

  // Negative: without a loop back-edge, `$a1` is not treated as a dead loop IV.
  RtlControlFlowGraph neg = make_cfg(/*has_backedge=*/false);
  ReconstructMissingCallFusage(&neg, o2_mips1);
  EXPECT_THAT(fusage_regs(neg), Contains(4));
  EXPECT_THAT(fusage_regs(neg), Contains(5));
}

TEST(HardRegDataflowTest,
     ReconstructMissingCallFusageInvalidatesPendingCallerSaveOnPreCallOverwrite) {
  // Mirrors `caller-save.c:455-463, 536-543` and `config/mips/mips.c:2790-2945`:
  // when `$a3` (`7`) stores to stack slot `[sp+20]` and is then overwritten
  // before `call 1` (`Step1`), `[sp+20]` is a reload spill slot rather than a
  // caller-save of `$a3` across `call 1`, so reloading `$a3` from `[sp+20]`
  // after `call 1` and consuming it before `call 2` (`Step2`) must NOT
  // synthesize `(use (reg:SI 7 a3))` or close an addr-scratch `$a2` (`6`, read
  // only inside `MEM`) into `call 2`'s `call_fusage` (positive). Conversely,
  // when `$a3` is NOT overwritten between storing `[sp+20]` and `call 1`,
  // restoring `$a3` from `[sp+20]` after `call 1` keeps `$a3` valid so
  // `CloseO32ArgPrefix` closes addr-scratch `$a2` and preserves both `$a2` and
  // `$a3` on `call 2` (negative); when `$a2` is absent altogether, O32 drops
  // the already-consumed `$a3`.
  auto make_cfg = [](bool overwrite_a3_before_call1, bool include_addr_scratch_a2) {
    RtlBasicBlock b0;
    b0.instructions = {
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -48)))",
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 31 ra))",
        "(set (reg:SI 16 s0) (reg:SI 4 a0))",
        "(set (reg:SI 7 a3) (mem:SI (plus:SI (reg:SI 16 s0) (const_int 8))))",
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 7 a3))",
    };
    if (overwrite_a3_before_call1) {
      b0.instructions.push_back(
          "(set (reg:SI 7 a3) (mem:SI (plus:SI (reg:SI 16 s0) (const_int 12))))");
      b0.instructions.push_back(
          "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 7 a3))");
    }
    b0.instructions.insert(
        b0.instructions.end(),
        {
            "(set (reg:SI 4 a0) (mem:SI (reg:SI 16 s0)))",
            "(set (reg:SI 5 a1) (mem:SI (plus:SI (reg:SI 16 s0) (const_int 4))))",
            "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Step1\"))) "
            "(const_int 16))) (clobber (reg:SI 31 ra)) ] )",
            "(set (reg:SI 7 a3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))",
            "(set (reg:SI 3 v1) (mem:SI (plus:SI (reg:SI 7 a3) (const_int 36))))",
        });
    if (include_addr_scratch_a2) {
      b0.instructions.push_back("(set (reg:SI 6 a2) (plus:SI (reg:SI 16 s0) (const_int 16)))");
      b0.instructions.push_back("(set (reg:SI 8 t0) (mem:SI (reg:SI 6 a2)))");
    }
    b0.successors = {1};

    RtlBasicBlock b1;
    b1.has_label = true;
    b1.instructions = {
        include_addr_scratch_a2 ? "(set (reg:SI 5 a1) (plus:SI (reg:SI 16 s0) (reg:SI 8 t0)))"
                                : "(set (reg:SI 5 a1) (reg:SI 16 s0))",
        "(set (reg:SI 4 a0) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1)))",
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Step2\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )",
        "(set (reg/i:SI 2 v0) (reg:SI 2 v0))",
        "(use (reg/i:SI 2 v0))",
        "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
    };
    RtlControlFlowGraph cfg = MakeCfg(RtlPassKind::kDbr, {b0, b1});
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 48;
    cfg.sideband.outgoing_args_size = 16;
    return cfg;
  };
  const CompilationProfile o2_mips1{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"},
  };
  auto call2_fusage_regs = [](const RtlControlFlowGraph& cfg) {
    std::vector<int> regs;
    for (const RtlInsn& insn : cfg.rpo_blocks[1].rtl_insns) {
      if (insn.has_explicit_call_fusage) {
        for (const RtlExpr& item : insn.call_fusage) {
          if (item.op == RtlOp::kUse && !item.children.empty() && item.children[0].IsReg()) {
            regs.push_back(item.children[0].RegNo());
          }
        }
      }
    }
    return regs;
  };

  // Positive: overwriting `$a3` before call 1 invalidates `(sp+20, $a3)` as a
  // caller-save, so call 2 gets only `{$a0, $a1}` (neither `$a3` nor
  // addr-scratch `$a2` is closed into `call_fusage`).
  RtlControlFlowGraph pos =
      make_cfg(/*overwrite_a3_before_call1=*/true, /*include_addr_scratch_a2=*/true);
  ReconstructMissingCallFusage(&pos, o2_mips1);
  EXPECT_THAT(call2_fusage_regs(pos), Contains(4));
  EXPECT_THAT(call2_fusage_regs(pos), Contains(5));
  EXPECT_THAT(call2_fusage_regs(pos), Not(Contains(6)));
  EXPECT_THAT(call2_fusage_regs(pos), Not(Contains(7)));

  // Negative: without overwriting `$a3` before call 1, `(sp+20, $a3)` remains a
  // caller-save restore after call 1, so `$a3` is NOT treated as reload scratch
  // and `CloseO32ArgPrefix` closes addr-scratch `$a2` into call 2's `call_fusage`.
  RtlControlFlowGraph neg =
      make_cfg(/*overwrite_a3_before_call1=*/false, /*include_addr_scratch_a2=*/true);
  ReconstructMissingCallFusage(&neg, o2_mips1);
  EXPECT_THAT(call2_fusage_regs(neg), Contains(4));
  EXPECT_THAT(call2_fusage_regs(neg), Contains(5));
  EXPECT_THAT(call2_fusage_regs(neg), Contains(6));
  EXPECT_THAT(call2_fusage_regs(neg), Contains(7));

  // O32 word-2 guard (`config/mips/mips.c:2790-2945`): without `$a2`, an
  // already-consumed `$a3` cannot occupy word 3 alone and is dropped.
  RtlControlFlowGraph no_a2 =
      make_cfg(/*overwrite_a3_before_call1=*/false, /*include_addr_scratch_a2=*/false);
  ReconstructMissingCallFusage(&no_a2, o2_mips1);
  EXPECT_THAT(call2_fusage_regs(no_a2), Not(Contains(6)));
  EXPECT_THAT(call2_fusage_regs(no_a2), Not(Contains(7)));
}

TEST(HardRegDataflowTest, ReconstructMissingCallFusageClobbersOddHalfOfOverwrittenDiArgPair) {
  // Mirrors `config/mips/mips.h:1255-1258` (`HARD_REGNO_NREGS`) +
  // `config/mips/mips.c:2925-2929` (`function_arg` `case DImode`): in 32-bit
  // O32 (`!gp64`), overwriting the even half `$a2` of a live `DImode` GPR pair
  // `($a2, $a3)` with an `SImode` value destroys that 64-bit value, so stale
  // `$a3` must NOT survive into `call_fusage`.
  CompilationProfile o2_mips2;
  o2_mips2.optimize_level = 2;
  o2_mips2.c_flags = {"-O2", "-mips2", "-mcpu=r4000"};

  auto run_case = [&](bool write_as_di_pair, bool overwrite_a2_si) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -64)))");
    b0.AddPatternOnly("(set (reg:SI 4 a0) (const_int 1))");
    b0.AddPatternOnly("(set (reg:SI 5 a1) (const_int 2))");
    if (write_as_di_pair) {
      b0.AddPatternOnly(
          "(parallel[ (set (reg:DI 6 a2) (ashiftrt:DI (reg:DI 10 t2) (const_int 32))) "
          "(clobber (reg:SI 2 v0)) ] )");
      b0.AddPatternOnly("(set (reg:SI 24 t8) (plus:SI (subreg:SI (reg:DI 6 a2) 1) (const_int 3)))");
    } else {
      b0.AddPatternOnly("(set (reg:SI 6 a2) (const_int 3))");
      b0.AddPatternOnly("(set (reg:SI 7 a3) (const_int 4))");
    }
    if (overwrite_a2_si) {
      b0.AddPatternOnly("(set (reg:SI 6 a2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80))))");
    }
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Helper\"))) (const_int "
        "16))) (clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    ReconstructMissingCallFusage(&cfg, o2_mips2);
    std::vector<int> regs;
    for (size_t i = 0; i < b0.instructions.size(); ++i) {
      if (b0.instructions[i].find("(call ") != std::string::npos) {
        for (const RtlExpr& u : b0.rtl_insns[i].call_fusage) {
          if (u.op == RtlOp::kUse && !u.children.empty() && u.children[0].IsHardReg()) {
            regs.push_back(u.children[0].RegNo());
          }
        }
      }
    }
    return regs;
  };

  // Positive: `DImode` pair `($a2, $a3)` destroyed by `SImode` overwrite of `$a2`
  // clobbers stale `$a3`, yielding `{$a0, $a1, $a2}` only.
  const std::vector<int> pos = run_case(/*write_as_di_pair=*/true, /*overwrite_a2_si=*/true);
  EXPECT_THAT(pos, Contains(4));
  EXPECT_THAT(pos, Contains(5));
  EXPECT_THAT(pos, Contains(6));
  EXPECT_THAT(pos, Not(Contains(7)));

  // Negative 1: genuine `DImode` pair `($a2, $a3)` without overwriting `$a2`
  // keeps both `$a2` and `$a3` in `call_fusage`.
  const std::vector<int> neg_di = run_case(/*write_as_di_pair=*/true, /*overwrite_a2_si=*/false);
  EXPECT_THAT(neg_di, Contains(6));
  EXPECT_THAT(neg_di, Contains(7));

  // Negative 2: separate `SImode` writes to `$a2` and `$a3` followed by
  // overwriting `$a2` preserve independent `$a3` in `call_fusage`.
  const std::vector<int> neg_si = run_case(/*write_as_di_pair=*/false, /*overwrite_a2_si=*/true);
  EXPECT_THAT(neg_si, Contains(6));
  EXPECT_THAT(neg_si, Contains(7));
}

TEST(HardRegDataflowTest, AttachHardRegNotesEmitsRegDeadWhenParallelArmIsRegUnused) {
  // Mirrors `flow.c:2506-2515` + `reload1.c:2309-2326`: on a multi-SET
  // `divmodsi4` `PARALLEL` reading `$v0` and setting both `$v0` (dead/unused)
  // and `$v1` (live), the `REG_UNUSED` arm must NOT suppress `REG_DEAD $v0`
  // (positive); when `$v0` IS live after the `PARALLEL`, neither `REG_DEAD $v0`
  // nor `REG_UNUSED $v0` is emitted (negative).
  auto run_case = [&](bool has_unused_v0_arm, HardRegMask live_after) {
    const std::string pat =
        "(parallel[ (set (reg:SI 2 v0) (div:SI (reg:SI 5 a1) (reg:SI 2 v0))) "
        "(set (reg:SI 3 v1) (mod:SI (reg:SI 5 a1) (reg:SI 2 v0))) "
        "(clobber (reg:SI 65 lo)) (clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )" +
        std::string(has_unused_v0_arm ? " (expr_list:REG_UNUSED (reg:SI 2 v0) (nil))" : "");
    auto parsed = ParsePatternAndNotes(pat);
    EXPECT_TRUE(parsed.ok());
    HardRegElemSummary esum;
    AnalyzeHardRegPatternAst(parsed->pattern, /*gp64=*/false, /*fp64=*/false, &esum);
    AttachHardRegNotesToElem(&*parsed, esum, live_after, /*fixed_mask=*/0, /*gp64=*/false,
                             /*fp64=*/false);
    return parsed->ToGccPrintRtlString();
  };

  const std::string pos = run_case(
      /*has_unused_v0_arm=*/true, HardRegBitMask(3, RtlMachineMode::kSi, false, false));
  EXPECT_NE(pos.find("REG_DEAD (reg:SI 2 v0)"), std::string::npos) << pos;
  EXPECT_NE(pos.find("REG_UNUSED (reg:SI 2 v0)"), std::string::npos) << pos;

  const std::string neg = run_case(/*has_unused_v0_arm=*/false,
                                   HardRegBitMask(2, RtlMachineMode::kSi, false, false) |
                                       HardRegBitMask(3, RtlMachineMode::kSi, false, false));
  EXPECT_EQ(neg.find("REG_DEAD (reg:SI 2 v0)"), std::string::npos) << neg;
  EXPECT_EQ(neg.find("REG_UNUSED (reg:SI 2 v0)"), std::string::npos) << neg;
}

TEST(HardRegDataflowTest,
     AttachHardRegNotesPreSched2PreservesWideRegDeadOnDistinctLoWordOverwrite) {
  // Mirrors `flow.c:2510-2553` + `reload1.c:2309-2326` vs `sched.c:2872-2907`:
  // when `sched2` does not run (`runs_sched2 = false`), a dying 2-word input
  // `(subreg:SI (reg:DI 2 v0) 1)` whose low word `$3 v1` is overwritten by a
  // distinct single-word destination `(reg:SI 3 v1)` retains `(REG_DEAD (reg:DI 2 v0))`
  // (positive), whereas under `runs_sched2 = true` it splits to `(REG_DEAD (reg:SI 2 v0))`
  // (negative 1) and a `(subreg:SI (reg:DI 2 v0) 1)` destination never triggers
  // the distinct-destination rule (negative 2).
  auto run_case = [&](const std::string& pat, bool runs_sched2) {
    auto parsed = ParsePatternAndNotes(pat);
    EXPECT_TRUE(parsed.ok());
    HardRegElemSummary esum;
    AnalyzeHardRegPatternAst(parsed->pattern, /*gp64=*/false, /*fp64=*/false, &esum);
    const HardRegMask live_after = HardRegBitMask(3, RtlMachineMode::kSi, false, false);
    AttachHardRegNotesToElem(&*parsed, esum, live_after, /*fixed_mask=*/0, /*gp64=*/false,
                             /*fp64=*/false, /*in_delay_slot=*/false, /*call_arg_need_after=*/0,
                             /*force_reverse_clobbers=*/false, runs_sched2);
    return parsed->ToGccPrintRtlString();
  };

  const std::string distinct_dst =
      "(set (reg:SI 3 v1) (plus:SI (subreg:SI (reg:DI 2 v0) 1) (subreg:SI (reg:DI 4 a0) 1)))";
  const std::string pos = run_case(distinct_dst, /*runs_sched2=*/false);
  EXPECT_NE(pos.find("REG_DEAD (reg:DI 2 v0)"), std::string::npos) << pos;
  EXPECT_EQ(pos.find("REG_DEAD (reg:SI 2 v0)"), std::string::npos) << pos;
  EXPECT_NE(pos.find("REG_DEAD (reg:DI 4 a0)"), std::string::npos) << pos;

  const std::string neg_sched2 = run_case(distinct_dst, /*runs_sched2=*/true);
  EXPECT_NE(neg_sched2.find("REG_DEAD (reg:SI 2 v0)"), std::string::npos) << neg_sched2;
  EXPECT_EQ(neg_sched2.find("REG_DEAD (reg:DI 2 v0)"), std::string::npos) << neg_sched2;

  const std::string subreg_dst =
      "(set (subreg:SI (reg:DI 2 v0) 1) "
      "(plus:SI (subreg:SI (reg:DI 2 v0) 1) (subreg:SI (reg:DI 4 a0) 1)))";
  const std::string neg_subreg = run_case(subreg_dst, /*runs_sched2=*/false);
  EXPECT_EQ(neg_subreg.find("REG_DEAD (reg:DI 2 v0)"), std::string::npos) << neg_subreg;
}

TEST(HardRegDataflowTest, DbrPostSimpleMarkersHandlesParallelReturnAndImmediateRmwPrefix) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  // 1. Mirrors `reorg.c:2704-2705, 2725-2740`: a `(parallel [(return) (use ra)])`
  //    `SEQUENCE` breaks `mark_target_live_regs`'s forward scan just like a
  //    conditional branch, so its `update_block` marker keeps `$v0` (`2`) live
  //    across single-successor predecessors (`B2`, `B1`, `B4`), whereas a
  //    memory-store delay slot (`explicit_sets == 0`) does not (negative).
  auto run_ret_case = [&](bool slot_sets_v0) {
    RtlBasicBlock b0;
    b0.instructions = {
        "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L2) (pc)))",
    };
    b0.successors = {4, 1};

    RtlBasicBlock b1;
    b1.instructions = {
        "(sequence [(jump_insn (set (pc) (label_ref L1))) "
        "(insn (set (reg:SI 2 v0) (const_int 1000)))])",
    };
    b1.successors = {3};

    RtlBasicBlock b2;
    b2.has_label = true;
    b2.instructions = {
        "(set (reg:SI 2 v0) (mem:SI (symbol_ref:SI (\"g_val\"))))",
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 5 a1) (reg:SI 2 v0)))",
    };
    b2.successors = {3};

    RtlBasicBlock b3;
    b3.has_label = true;
    b3.instructions = {
        "(set (mem:SI (symbol_ref:SI (\"g_val\"))) (reg:SI 2 v0))",
        "(set (reg:SI 3 v1) (const_int 7))",
        "(use (reg/i:SI 2 v0))",
        slot_sets_v0 ? "(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
                       "(insn (set (reg/i:SI 2 v0) (plus:SI (reg:SI 3 v1) (reg:SI 2 v0))))])"
                     : "(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
                       "(insn (set (mem:SI (reg:SI 29 sp)) (reg:SI 3 v1)))])",
    };

    RtlBasicBlock b4;
    b4.has_label = true;
    b4.instructions = {"(set (pc) (label_ref L0))"};
    b4.successors = {2};

    RtlControlFlowGraph cfg = MakeCfg(RtlPassKind::kDbr, {b0, b1, b2, b3, b4});
    RecomputePostReloadLiveAtStart(&cfg, o2);
    return cfg;
  };

  const RtlControlFlowGraph ret_pos = run_ret_case(/*slot_sets_v0=*/true);
  EXPECT_THAT(ret_pos.sideband.basic_block_live_at_start.at(4), Contains(2));
  EXPECT_THAT(ret_pos.sideband.basic_block_live_at_start.at(2), Contains(2));
  EXPECT_THAT(ret_pos.sideband.basic_block_live_at_start.at(0), Not(Contains(2)));

  const RtlControlFlowGraph ret_neg = run_ret_case(/*slot_sets_v0=*/false);
  EXPECT_THAT(ret_neg.sideband.basic_block_live_at_start.at(4), Not(Contains(2)));
  EXPECT_THAT(ret_neg.sideband.basic_block_live_at_start.at(2), Not(Contains(2)));

  // 2. Mirrors `reorg.c:2681-2748, 2922-2944`: when the final prefix insn
  //    defines `$t0` (`8`) and the conditional `SEQUENCE` slot reads and writes
  //    `$t0`, the `update_block` marker sits immediately before the breaking
  //    jump so `$t0` survives into `B2` and single-successor `B1` (positive).
  //    When an intervening branch-condition insn follows `(set t0 23)` so
  //    `last_prefix` does not define `$t0`, `reorg.c:2745-2747` clears `$t0`
  //    (negative).
  auto run_rmw_case = [&](bool intervening_cond_insn) {
    RtlBasicBlock b0;
    b0.instructions = {
        "(set (pc) (if_then_else (eq:SI (reg:SI 16 s0) (const_int 0)) (pc) (label_ref L0)))",
    };
    b0.successors = {2, 1};

    RtlBasicBlock b1;
    b1.instructions = {
        "(set (reg:SI 8 t0) (const_int 23))",
        "(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (const_int 3))) "
        "(expr_list:REG_UNUSED (reg:SI 8 t0) (nil))",
    };
    b1.successors = {2};

    RtlBasicBlock b2;
    b2.has_label = true;
    b2.instructions = {"(set (reg:SI 8 t0) (const_int 23))"};
    if (intervening_cond_insn) {
      b2.instructions.push_back("(set (reg:SI 9 t1) (lt:SI (reg:SI 18 s2) (const_int 0)))");
      b2.instructions.push_back(
          "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 9 t1) (const_int 0)) "
          "(label_ref L1) (pc)))) "
          "(insn (set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (const_int 3))) "
          "(expr_list:REG_UNUSED (reg:SI 8 t0) (nil)))])");
    } else {
      b2.instructions.push_back(
          "(sequence [(jump_insn (set (pc) (if_then_else (ge:SI (reg:SI 18 s2) (const_int 0)) "
          "(label_ref L1) (pc)))) "
          "(insn (set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (const_int 3))) "
          "(expr_list:REG_UNUSED (reg:SI 8 t0) (nil)))])");
    }
    b2.successors = {4, 3};

    RtlBasicBlock b3;
    b3.instructions = {"(set (reg:SI 17 s1) (plus:SI (reg:SI 17 s1) (const_int -1)))"};
    b3.successors = {4};

    RtlBasicBlock b4;
    b4.has_label = true;
    b4.instructions = {
        "(set (reg/i:SI 2 v0) (reg:SI 17 s1))",
        "(use (reg/i:SI 2 v0))",
    };

    RtlControlFlowGraph cfg = MakeCfg(RtlPassKind::kDbr, {b0, b1, b2, b3, b4});
    RecomputePostReloadLiveAtStart(&cfg, o2);
    return cfg;
  };

  const RtlControlFlowGraph rmw_pos = run_rmw_case(/*intervening_cond_insn=*/false);
  EXPECT_THAT(rmw_pos.sideband.basic_block_live_at_start.at(2), Contains(8));
  EXPECT_THAT(rmw_pos.sideband.basic_block_live_at_start.at(1), Contains(8));
  EXPECT_THAT(rmw_pos.sideband.basic_block_live_at_start.at(0), Not(Contains(8)));

  const RtlControlFlowGraph rmw_neg = run_rmw_case(/*intervening_cond_insn=*/true);
  EXPECT_THAT(rmw_neg.sideband.basic_block_live_at_start.at(2), Not(Contains(8)));
  EXPECT_THAT(rmw_neg.sideband.basic_block_live_at_start.at(1), Not(Contains(8)));
}

TEST(HardRegDataflowTest, B0PrologueCalleeSavedSavesSuppressedFromLiveInWithNegativeGuards) {
  // Mirrors `toplev.c:2983, 3103` + `config/mips/mips.c:4587-4820, 5022-5053`:
  // MIPS prologue callee-saved register stores emitted after `flow_analysis`
  // must not mark the saved registers live at entry to `B0` (positive), while
  // frameless stores, post-def uses, uninitialized body uses, and `$fp` (`30`)
  // under `frame_pointer_needed` remain live (negatives).
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto run_prologue_case = [&](bool has_frame_sub, bool uninit_body_use_s1,
                               bool fp_needed) -> RtlControlFlowGraph {
    RtlBasicBlock b0;
    if (has_frame_sub) {
      b0.instructions.push_back("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))");
    }
    b0.instructions.push_back(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 31 ra))");
    b0.instructions.push_back(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 30 $fp))");
    b0.instructions.push_back(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 16 s0))");
    b0.instructions.push_back(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 17 s1))");
    b0.instructions.push_back("(set (reg:SI 16 s0) (reg:SI 4 a0))");
    if (has_frame_sub) {
      b0.instructions.push_back(
          "(parallel[ (call (mem:SI (symbol_ref:SI (\"helper\"))) (const_int 16)) "
          "(clobber (reg:SI 31 ra)) ] )");
    }
    if (uninit_body_use_s1) {
      b0.instructions.push_back("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 17 s1)))");
    } else {
      b0.instructions.push_back("(set (reg:SI 17 s1) (const_int 5))");
      b0.instructions.push_back("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 17 s1)))");
    }
    b0.instructions.push_back("(use (reg/i:SI 2 v0))");
    RtlControlFlowGraph cfg = MakeCfg(RtlPassKind::kJump2, {b0});
    cfg.sideband.is_leaf_function = !has_frame_sub;
    cfg.sideband.frame_size_bytes = has_frame_sub ? 32 : 0;
    cfg.sideband.frame_pointer_needed = fp_needed;
    if (has_frame_sub) {
      cfg.sideband.saved_gpr_regnos = {16, 17, 30, 31};
    }
    RecomputePostReloadLiveAtStart(&cfg, o2);
    return cfg;
  };

  // Positive: prologue saves of `$s0`, `$s1`, `$fp`, `$ra` are suppressed from
  // `live_in[0]`, while `$a0` (`4`) and `$sp` (`29`) stay live.
  const RtlControlFlowGraph pos =
      run_prologue_case(/*has_frame_sub=*/true, /*uninit_body_use_s1=*/false, /*fp_needed=*/false);
  EXPECT_THAT(pos.sideband.basic_block_live_at_start.at(0), Contains(4));
  EXPECT_THAT(pos.sideband.basic_block_live_at_start.at(0), Contains(29));
  EXPECT_THAT(pos.sideband.basic_block_live_at_start.at(0), Not(Contains(16)));
  EXPECT_THAT(pos.sideband.basic_block_live_at_start.at(0), Not(Contains(17)));
  EXPECT_THAT(pos.sideband.basic_block_live_at_start.at(0), Not(Contains(30)));
  EXPECT_THAT(pos.sideband.basic_block_live_at_start.at(0), Not(Contains(31)));

  // Negative 1: uninitialized body read of `$s1` (`17`) keeps `17` live in `B0`.
  const RtlControlFlowGraph neg_body_use =
      run_prologue_case(/*has_frame_sub=*/true, /*uninit_body_use_s1=*/true, /*fp_needed=*/false);
  EXPECT_THAT(neg_body_use.sideband.basic_block_live_at_start.at(0), Contains(17));
  EXPECT_THAT(neg_body_use.sideband.basic_block_live_at_start.at(0), Not(Contains(16)));

  // Negative 2: `frame_pointer_needed == true` preserves `$fp` (`30`) in `B0`.
  const RtlControlFlowGraph neg_fp =
      run_prologue_case(/*has_frame_sub=*/true, /*uninit_body_use_s1=*/false, /*fp_needed=*/true);
  EXPECT_THAT(neg_fp.sideband.basic_block_live_at_start.at(0), Contains(30));
  EXPECT_THAT(neg_fp.sideband.basic_block_live_at_start.at(0), Not(Contains(16)));

  // Negative 3: frameless function (no stack allocation) does not suppress saves.
  const RtlControlFlowGraph neg_frameless =
      run_prologue_case(/*has_frame_sub=*/false, /*uninit_body_use_s1=*/false, /*fp_needed=*/false);
  EXPECT_THAT(neg_frameless.sideband.basic_block_live_at_start.at(0), Contains(16));
  EXPECT_THAT(neg_frameless.sideband.basic_block_live_at_start.at(0), Contains(31));

  // Negative 4: a target-stolen (`insn/s`) store of `$s0` in `B0`'s branch
  // delay slot is NOT a `B0` prologue save and must not suppress `$s0` (`16`).
  {
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1, 2};
    b0.instructions = {
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))",
        "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
        "(label_ref L0) (pc)))) (insn/s (set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) "
        "(reg:SI 16 s0)))])",
    };
    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.instructions = {"(set (reg/i:SI 2 v0) (const_int 0))", "(use (reg/i:SI 2 v0))"};
    RtlBasicBlock b2;
    b2.id = 2;
    b2.predecessors = {0};
    b2.instructions = {"(set (reg/i:SI 2 v0) (const_int 1))", "(use (reg/i:SI 2 v0))"};
    RtlControlFlowGraph cfg = MakeCfg(RtlPassKind::kDbr, {b0, b1, b2});
    cfg.sideband.is_leaf_function = false;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.saved_gpr_regnos = {16};
    RecomputePostReloadLiveAtStart(&cfg, o2);
    EXPECT_THAT(cfg.sideband.basic_block_live_at_start.at(0), Contains(16));
  }
}

TEST(HardRegDataflowTest, EntryFirstCallInfersUnmodifiedIncomingArgSkippedByMatchScratchParallel) {
  // Mirrors `jump.c:434-465` (`noop_moves`) + `local-alloc.c:2104-2181`
  // (`find_free_reg`): an unmodified incoming `$a2` (`6`) skipped by a later
  // `match_scratch` `PARALLEL` clobbering `(v0, v1, a0, a3)` (with lower
  // clobbered scratches already used before the `PARALLEL`) must be live into
  // `B0`'s first call (positive). Missing a lower ABI arg, lacking a used
  // anchor, or having an independent `sched2`-reorderable read under `-O2`
  // must NOT infer `$a2` (negatives).
  const CompilationProfile o1{.optimize_level = 1, .c_flags = {"-O1", "-mips2", "-mcpu=r4000"}};
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto run_case = [&](const CompilationProfile& prof, bool supply_a1, bool use_lower_anchor,
                      bool independent_read, bool use_adddi3_parallel = false) {
    RtlBasicBlock b0;
    b0.id = 0;
    b0.instructions = {
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))",
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 31 ra))",
        independent_read ? "(set (reg:SI 13 t5) (const_int 1))"
                         : "(set (reg:SI 3 v1) (const_int 1))",
        independent_read ? "(set (reg:SI 13 t5) (and:SI (reg:SI 6 a2) (const_int 63)))"
                         : "(set (reg:SI 3 v1) (and:SI (reg:SI 6 a2) (const_int 63)))",
        "(set (reg:SI 4 a0) (plus:SI (reg:SI 29 sp) (const_int 16)))",
    };
    if (use_adddi3_parallel) {
      b0.instructions.push_back(
          "(parallel[ (set (reg:DI 8 t0) (plus:DI (reg:DI 2 v0) (reg:DI 4 a0))) "
          "(clobber (reg:SI 7 a3)) ] )");
    } else if (use_lower_anchor) {
      b0.instructions.push_back(
          "(parallel[ (set (mem:BLK (reg:SI 4 a0)) (mem:BLK (reg:SI 5 a1))) "
          "(clobber (reg:SI 2 v0)) (clobber (reg:SI 3 v1)) "
          "(clobber (reg:SI 4 a0)) (clobber (reg:SI 7 a3)) "
          "(use (const_int 16)) (use (const_int 4)) (use (const_int 0)) ] )");
    } else {
      b0.instructions.push_back(
          "(parallel[ (set (mem:BLK (reg:SI 4 a0)) (mem:BLK (reg:SI 5 a1))) "
          "(clobber (reg:SI 8 t0)) (use (const_int 16)) (use (const_int 4)) (use (const_int 0)) ] "
          ")");
    }
    b0.instructions.push_back("(set (reg:SI 4 a0) (plus:SI (reg:SI 29 sp) (const_int 16)))");
    if (supply_a1) {
      b0.instructions.push_back("(set (reg:SI 5 a1) (const_int 4))");
    }
    b0.instructions.push_back(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"AuditHelper\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    b0.instructions.push_back("(use (reg/i:SI 2 v0))");
    RtlControlFlowGraph cfg = MakeCfg(RtlPassKind::kDbr, {b0});
    cfg.sideband.is_leaf_function = false;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.saved_gpr_regnos = {31};
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &prof);
    const size_t call_idx = b0.instructions.size() - 2;
    return (df.block_summaries[0][call_idx].single.arg_fusage_uses & (HardRegMask{1} << 6)) != 0;
  };

  EXPECT_TRUE(run_case(o1, /*supply_a1=*/true, /*use_lower_anchor=*/true,
                       /*independent_read=*/false));
  EXPECT_FALSE(run_case(o1, /*supply_a1=*/false, /*use_lower_anchor=*/true,
                        /*independent_read=*/false));
  EXPECT_FALSE(run_case(o1, /*supply_a1=*/true, /*use_lower_anchor=*/false,
                        /*independent_read=*/false));
  EXPECT_FALSE(run_case(o2, /*supply_a1=*/true, /*use_lower_anchor=*/true,
                        /*independent_read=*/true));
  EXPECT_FALSE(run_case(o1, /*supply_a1=*/true, /*use_lower_anchor=*/true,
                        /*independent_read=*/false, /*use_adddi3_parallel=*/true));
}

TEST(HardRegDataflowTest, NonKillPartialMultiWordWriteMaskAndCollectDiGprPairsPositiveAndNegative) {
  RtlBasicBlock b0;
  b0.instructions = {
      "(set (reg:DI 8 t0) (mem:DI (reg:SI 4 a0)))",
      "(sequence[ (jump_insn (set (pc) (label_ref L1))) "
      "(insn (set (reg:SF 8 t0) (reg:SF 32 $f0))) ] )",
  };
  RtlControlFlowGraph cfg = MakeCfg(RtlPassKind::kDbr, {b0});
  cfg.sideband.epilogue_delay_pattern = "(set (reg:DI 16 s0) (reg:DI 8 t0))";

  const uint32_t pairs = CollectDiGprPairsInCfg(cfg, /*gp64=*/false);
  EXPECT_EQ(pairs, (uint32_t{1} << 4) | (uint32_t{1} << 8));
  EXPECT_EQ(CollectDiGprPairsInCfg(cfg, /*gp64=*/true), 0u);

  const HardRegMask both_8_9 = (HardRegMask{1} << 8) | (HardRegMask{1} << 9);
  const HardRegMask only_9 = HardRegMask{1} << 9;

  // Narrowing SUBREG without REG_NO_CONFLICT preserves word 0 when both live.
  auto subreg_pn = ParsePatternAndNotes("(set (subreg:SI (reg:DI 8 t0) 0) (reg:SI 10 t2))");
  ASSERT_TRUE(subreg_pn.ok());
  EXPECT_EQ(
      NonKillPartialMultiWordWriteMask(*subreg_pn, /*gp64=*/false, /*fp64=*/false, pairs, both_8_9),
      HardRegMask{1} << 8);
  EXPECT_EQ(
      NonKillPartialMultiWordWriteMask(*subreg_pn, /*gp64=*/false, /*fp64=*/false, pairs, only_9),
      HardRegMask{0});

  // Narrowing SUBREG WITH REG_NO_CONFLICT kills word 0 normally (negative).
  auto nc_pn = ParsePatternAndNotes(
      "(set (subreg:SI (reg:DI 8 t0) 0) (reg:SI 10 t2)) "
      "(expr_list:REG_NO_CONFLICT (reg:SI 10 t2) (nil))");
  ASSERT_TRUE(nc_pn.ok());
  EXPECT_EQ(
      NonKillPartialMultiWordWriteMask(*nc_pn, /*gp64=*/false, /*fp64=*/false, pairs, both_8_9),
      HardRegMask{0});

  // Cross-bank SFmode GPR<-FPR reload preserves word 0 only when pair is in
  // `func_di_pairs` and both words are live (positive vs negative).
  auto sf_pn = ParsePatternAndNotes("(set (reg:SF 8 t0) (reg:SF 32 $f0))");
  ASSERT_TRUE(sf_pn.ok());
  EXPECT_EQ(
      NonKillPartialMultiWordWriteMask(*sf_pn, /*gp64=*/false, /*fp64=*/false, pairs, both_8_9),
      HardRegMask{1} << 8);
  EXPECT_EQ(NonKillPartialMultiWordWriteMask(*sf_pn, /*gp64=*/false, /*fp64=*/false,
                                             /*func_di_pairs=*/0, both_8_9),
            HardRegMask{0});
  EXPECT_EQ(NonKillPartialMultiWordWriteMask(*sf_pn, /*gp64=*/false, /*fp64=*/false, pairs, only_9),
            HardRegMask{0});
}

TEST(HardRegDataflowTest,
     FprGprCallArgExclusivityCmpScratchAndRegisterOnlyCallFusagePositiveAndNegative) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};

  // 1. `config/mips/mips.c:2790-2945` (`function_arg`): local unread `$f12`/`$f14`
  //    argument setup in `B1` dominates a speculative inter-block `$a0` write from
  //    `B0` (positive: `$a0` excluded, `$f12`/`$f14` + `$a2` retained), and
  //    `ApplyMissingCallFusageFromDataflow` (`calls.c:1847-1907` `use_reg`) emits
  //    only `(use (reg ...))` entries—never `(use (mem ...))` for outgoing stack
  //    stores `[sp+16]`.
  {
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.instructions = {
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))",
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 31 ra))",
        "(set (reg:SI 4 a0) (plus:SI (reg:SI 16 s0) (const_int 1)))",
    };
    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.instructions = {
        "(set (reg:SF 44 $f12) (reg:SF 52 $f20))",
        "(set (reg:SF 46 $f14) (reg:SF 54 $f22))",
        "(set (reg:SI 6 a2) (reg:SI 17 s1))",
        // Consumed `slt` comparison scratch in `$a3` (`ClassifyCmpScratchArgDef`)
        // must NOT leak `$a3` into `arg_fusage_uses`.
        "(set (reg:SI 7 a3) (lt:SI (reg:SI 16 s0) (const_int 3)))",
        "(set (reg:SI 18 s2) (plus:SI (reg:SI 18 s2) (reg:SI 7 a3)))",
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 18 s2))",
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"fp_lead_fn\"))) "
        "(const_int 20))) (clobber (reg:SI 31 ra)) ] )",
        "(set (reg/i:SI 2 v0) (reg:SI 2 v0))",
        "(use (reg/i:SI 2 v0))",
    };
    RtlControlFlowGraph cfg = MakeCfg(RtlPassKind::kDbr, {b0, b1});
    cfg.sideband.is_leaf_function = false;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.outgoing_args_size = 20;
    cfg.sideband.saved_gpr_regnos = {31};
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2);
    const HardRegMask call_uses = df.block_summaries[1][6].single.arg_fusage_uses;
    EXPECT_NE(call_uses & (HardRegMask{1} << 44), 0u);
    EXPECT_NE(call_uses & (HardRegMask{1} << 46), 0u);
    EXPECT_NE(call_uses & (HardRegMask{1} << 6), 0u);
    EXPECT_EQ(call_uses & (HardRegMask{1} << 4), 0u);
    EXPECT_EQ(call_uses & (HardRegMask{1} << 7), 0u);

    ApplyMissingCallFusageFromDataflow(df, &cfg);
    ASSERT_EQ(cfg.rpo_blocks[1].rtl_insns.size(), cfg.rpo_blocks[1].instructions.size());
    EXPECT_TRUE(cfg.rpo_blocks[1].rtl_insns[6].has_explicit_call_fusage);
    for (const RtlExpr& fu : cfg.rpo_blocks[1].rtl_insns[6].call_fusage) {
      ASSERT_EQ(fu.op, RtlOp::kUse);
      ASSERT_EQ(fu.children.size(), 1u);
      EXPECT_EQ(fu.children[0].op, RtlOp::kReg) << fu.ToSexprString();
    }
  }

  // 2. Reverse direction + unread `$a3` negative guard: local unread `$a0` setup
  //    in `B1` dominates an inter-block `$f12`/`$f14` write from `B0`, and an
  //    unread explicit write to `$a3` is preserved (not pruned as consumed).
  {
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.instructions = {
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))",
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 31 ra))",
        "(set (reg:SF 44 $f12) (reg:SF 52 $f20))",
        "(set (reg:SF 46 $f14) (reg:SF 54 $f22))",
    };
    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.instructions = {
        "(set (reg:SI 4 a0) (plus:SI (reg:SI 16 s0) (const_int 1)))",
        "(set (reg:SI 5 a1) (reg:SI 17 s1))",
        "(set (reg:SI 6 a2) (reg:SI 18 s2))",
        "(set (reg:SI 7 a3) (lt:SI (reg:SI 16 s0) (const_int 3)))",
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"gp_lead_fn\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )",
        "(set (reg/i:SI 2 v0) (reg:SI 2 v0))",
        "(use (reg/i:SI 2 v0))",
    };
    RtlControlFlowGraph cfg = MakeCfg(RtlPassKind::kDbr, {b0, b1});
    cfg.sideband.is_leaf_function = false;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.saved_gpr_regnos = {31};
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2);
    const HardRegMask call_uses = df.block_summaries[1][4].single.arg_fusage_uses;
    EXPECT_NE(call_uses & (HardRegMask{1} << 4), 0u);
    EXPECT_NE(call_uses & (HardRegMask{1} << 5), 0u);
    EXPECT_NE(call_uses & (HardRegMask{1} << 6), 0u);
    EXPECT_NE(call_uses & (HardRegMask{1} << 7), 0u);
    EXPECT_EQ(call_uses & (HardRegMask{1} << 44), 0u);
    EXPECT_EQ(call_uses & (HardRegMask{1} << 46), 0u);
  }

  // 3. `StepArgElem` (`consumed_cmp_scratch`) + `CloseO32ArgPrefix`: when a
  //    boolean relational result in `$a0` is consumed by a non-copy ALU
  //    `$a1 = s2 + $a0` and `$a1` is passed to `call`, `$a0` remains in
  //    `*must_valid` so `CloseO32ArgPrefix` retains `{$a0, $a1}` (positive);
  //    when consumed into `$s2` with no trailing `$a1..$a3` argument, `$a0` is
  //    cleared from `*may_explicit` and omitted from `call_uses` (negative).
  {
    auto run_cmp_in_a0 = [&](bool pass_a1) {
      RtlBasicBlock b0;
      b0.id = 0;
      b0.instructions = {
          "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))",
          "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 31 ra))",
          "(set (reg:SI 4 a0) (lt:SI (reg:SI 16 s0) (const_int 3)))",
          pass_a1 ? "(set (reg:SI 5 a1) (plus:SI (reg:SI 18 s2) (reg:SI 4 a0)))"
                  : "(set (reg:SI 18 s2) (plus:SI (reg:SI 18 s2) (reg:SI 4 a0)))",
          "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"cmp_prefix_fn\"))) "
          "(const_int 16))) (clobber (reg:SI 31 ra)) ] )",
          "(use (reg/i:SI 2 v0))",
      };
      RtlControlFlowGraph cfg = MakeCfg(RtlPassKind::kDbr, {b0});
      cfg.sideband.is_leaf_function = false;
      cfg.sideband.frame_size_bytes = 32;
      cfg.sideband.saved_gpr_regnos = {31};
      return RunHardRegDataflow(cfg, &o2).block_summaries[0][4].single.arg_fusage_uses;
    };
    const HardRegMask pos_uses = run_cmp_in_a0(/*pass_a1=*/true);
    EXPECT_NE(pos_uses & (HardRegMask{1} << 4), 0u);
    EXPECT_NE(pos_uses & (HardRegMask{1} << 5), 0u);
    const HardRegMask neg_uses = run_cmp_in_a0(/*pass_a1=*/false);
    EXPECT_EQ(neg_uses & (HardRegMask{1} << 4), 0u);
  }

  // 4. `ResolveMipsFprGprCallArgExclusivity` (`mips.h:1633`, `mips.c:2889-2902`):
  //    inter-block `DFmode` `$f12:$f13` (`B0`, tier 1) conflicts with word 1
  //    (`$a1`) even when `$a0` is unset, so local `$a1` (`B1`, tier 2) excludes
  //    `$f12:$f13` (positive); by contrast, 1-word `SFmode` `$f12` (`B0`) does
  //    not conflict with word 1 `$a1`, preserving legal `{$f12, $a1}` (negative).
  {
    auto run_f12_vs_a1 = [&](bool f12_is_df) {
      RtlBasicBlock b0;
      b0.id = 0;
      b0.successors = {1};
      b0.instructions = {
          "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))",
          "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 31 ra))",
          f12_is_df ? "(set (reg:DF 44 $f12) (reg:DF 52 $f20))"
                    : "(set (reg:SF 44 $f12) (reg:SF 52 $f20))",
      };
      RtlBasicBlock b1;
      b1.id = 1;
      b1.has_label = true;
      b1.instructions = {
          "(set (reg:SI 5 a1) (reg:SI 17 s1))",
          "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"f12_a1_fn\"))) "
          "(const_int 16))) (clobber (reg:SI 31 ra)) ] )",
          "(use (reg/i:SI 2 v0))",
      };
      RtlControlFlowGraph cfg = MakeCfg(RtlPassKind::kDbr, {b0, b1});
      cfg.sideband.is_leaf_function = false;
      cfg.sideband.frame_size_bytes = 32;
      cfg.sideband.saved_gpr_regnos = {31};
      return RunHardRegDataflow(cfg, &o2).block_summaries[1][1].single.arg_fusage_uses;
    };
    const HardRegMask df_uses = run_f12_vs_a1(/*f12_is_df=*/true);
    EXPECT_NE(df_uses & (HardRegMask{1} << 5), 0u);
    EXPECT_EQ(df_uses & ((HardRegMask{1} << 44) | (HardRegMask{1} << 45)), 0u);
    const HardRegMask sf_uses = run_f12_vs_a1(/*f12_is_df=*/false);
    EXPECT_NE(sf_uses & (HardRegMask{1} << 44), 0u);
    EXPECT_NE(sf_uses & (HardRegMask{1} << 5), 0u);
  }
}

TEST(HardRegDataflowTest, HardRegReferencedInBodyMatchesRtlanalSemantics) {
  auto parse = [](std::string_view text) -> RtlExpr {
    auto p = ParsePatternAndNotes(text);
    EXPECT_TRUE(p.ok()) << text;
    return p.ok() ? p->pattern : RtlExpr{};
  };

  const RtlExpr v0_di = RtlExpr::MakeReg(RtlMachineMode::kDi, 2);
  const RtlExpr v0_si = RtlExpr::MakeReg(RtlMachineMode::kSi, 2);
  const RtlExpr f0_df = RtlExpr::MakeReg(RtlMachineMode::kDf, 32);

  // 1. Multi-word overlap (`gp32`/`fp32`): reading `$v1` (`3`) overlaps `(reg:DI 2 v0)`
  //    on `-mgp32` (`gp64=false`) and does NOT overlap on `-mgp64` (`gp64=true`).
  const RtlExpr read_v1 = parse("(set (reg:SI 8 t0) (plus:SI (reg:SI 3 v1) (const_int 1)))");
  EXPECT_TRUE(HardRegReferencedInBody(v0_di, read_v1, /*gp64=*/false, /*fp64=*/false));
  EXPECT_FALSE(HardRegReferencedInBody(v0_di, read_v1, /*gp64=*/true, /*fp64=*/false));

  const RtlExpr read_f1 = parse("(set (reg:SF 34 $f2) (reg:SF 33 $f1))");
  EXPECT_TRUE(HardRegReferencedInBody(f0_df, read_f1, /*gp64=*/false, /*fp64=*/false));
  EXPECT_FALSE(HardRegReferencedInBody(f0_df, read_f1, /*gp64=*/false, /*fp64=*/true));

  // 2. `rtlanal.c:344-357`: plain `REG` dest and full-width `(subreg:QI (reg:SI 2 v0) 0)`
  //    dest do NOT count as reads, whereas narrowing `(subreg:SI (reg:DI 2 v0) 1)` on
  //    `-mgp32` and `MEM` dest address DO count as reads.
  const RtlExpr plain_set = parse("(set (reg:SI 2 v0) (const_int 7))");
  EXPECT_FALSE(HardRegReferencedInBody(v0_si, plain_set, /*gp64=*/false, /*fp64=*/false));

  const RtlExpr fullword_subreg_dst = parse("(set (subreg:QI (reg:SI 2 v0) 0) (const_int 1))");
  EXPECT_FALSE(HardRegReferencedInBody(v0_si, fullword_subreg_dst, /*gp64=*/false, /*fp64=*/false));

  const RtlExpr narrowing_di_subreg_dst = parse("(set (subreg:SI (reg:DI 2 v0) 1) (const_int 1))");
  EXPECT_TRUE(
      HardRegReferencedInBody(v0_di, narrowing_di_subreg_dst, /*gp64=*/false, /*fp64=*/false));
  EXPECT_FALSE(
      HardRegReferencedInBody(v0_di, narrowing_di_subreg_dst, /*gp64=*/true, /*fp64=*/false));

  const RtlExpr mem_addr_dst = parse("(set (mem:SI (reg:SI 2 v0)) (const_int 0))");
  EXPECT_TRUE(HardRegReferencedInBody(v0_si, mem_addr_dst, /*gp64=*/false, /*fp64=*/false));

  // 3. `PARALLEL`, `USE`, `CALL`, and `CLOBBER` (non-read).
  const RtlExpr clobber_v0 = parse("(clobber (reg:SI 2 v0))");
  EXPECT_FALSE(HardRegReferencedInBody(v0_si, clobber_v0, /*gp64=*/false, /*fp64=*/false));

  const RtlExpr parallel_use_v0 =
      parse("(parallel[ (clobber (reg:SI 2 v0)) (use (reg:SI 2 v0)) ] )");
  EXPECT_TRUE(HardRegReferencedInBody(v0_si, parallel_use_v0, /*gp64=*/false, /*fp64=*/false));
}

TEST(HardRegDataflowTest, AttachHardRegNotesEmitsScratchUnusedInForwardOrderPositiveAndNegative) {
  // Mirrors `flow.c:2131-2136`: unallocated `(clobber (scratch:M))` arms in a
  // `PARALLEL` receive `(REG_UNUSED (scratch:M))` in forward arm order
  // (positive) without duplicating already-present `REG_UNUSED (scratch:M)`
  // notes on re-attachment (negative).
  auto parsed = ParsePatternAndNotes(
      "(parallel[ (set (reg:SI 2 v0) (fix:SI (reg:DF 44 $f12))) "
      "(clobber (scratch:DF)) (clobber (scratch:SI)) ] )");
  ASSERT_TRUE(parsed.ok());
  HardRegElemSummary esum;
  AnalyzeHardRegPatternAst(parsed->pattern, /*gp64=*/false, /*fp64=*/false, &esum);

  const HardRegMask live_after = (HardRegMask{1} << 2);
  const bool changed_first =
      AttachHardRegNotesToElem(&*parsed, esum, live_after, /*fixed_mask=*/0, /*gp64=*/false,
                               /*fp64=*/false, /*in_delay_slot=*/false);
  EXPECT_TRUE(changed_first);
  const std::string formatted =
      FormatGccPrintRtlPatternAndNotes(parsed->pattern, parsed->reg_notes, parsed->bracketed_notes);
  EXPECT_NE(formatted.find("(expr_list:REG_DEAD (reg:DF 44 $f12) (expr_list:REG_UNUSED "
                           "(scratch:DF) (expr_list:REG_UNUSED (scratch:SI) (nil))))"),
            std::string::npos)
      << formatted;

  // Negative: re-running does not duplicate `(REG_UNUSED (scratch:M))` notes.
  const bool changed_second =
      AttachHardRegNotesToElem(&*parsed, esum, live_after, /*fixed_mask=*/0, /*gp64=*/false,
                               /*fp64=*/false, /*in_delay_slot=*/false);
  EXPECT_FALSE(changed_second);
  EXPECT_EQ(parsed->reg_notes.size(), 3u);
}

TEST(HardRegDataflowTest, CallFusagePrunesJumpTableIndexAndBitTestBranchArgsPositiveAndNegative) {
  const CompilationProfile o1{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};

  // 1. Switch jump-table index shift (`stmt.c:4700-4900`, `mips.md` `tablejump`):
  //    `$a2` shifted by 2 into a jump-table load clears `$a2` from `may_explicit`
  //    so a 2-arg call in a switch arm gets `{$a0, $a1}` (positive), while a
  //    4-arg call explicitly writing `$a3` still closes `$a2` via `must_valid`
  //    (negative).
  {
    auto run_jt_case = [&](bool write_a3_in_arm) {
      RtlBasicBlock b0;
      b0.id = 0;
      b0.successors = {1};
      b0.instructions = {
          "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))",
          "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 31 ra))",
          "(set (reg:SI 16 s0) (reg:SI 4 a0))",
          "(set (reg:SI 17 s1) (reg:SI 5 a1))",
          "(set (reg:SI 6 a2) (plus:SI (reg:SI 6 a2) (const_int -10)))",
      };
      RtlBasicBlock b1;
      b1.id = 1;
      b1.successors = {2};
      b1.addr_vec_targets = {2};
      b1.instructions = {
          "(set (reg:SI 2 v0) (ashift:SI (reg:SI 6 a2) (const_int 2)))",
          "(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 2 v0) (label_ref L0))))",
          "(parallel[ (set (pc) (reg:SI 2 v0)) (use (label_ref L0)) ] )",
      };
      RtlBasicBlock b2;
      b2.id = 2;
      b2.has_label = true;
      b2.instructions = {
          "(set (reg:SI 4 a0) (reg:SI 16 s0))",
          "(set (reg:SI 5 a1) (reg:SI 17 s1))",
      };
      if (write_a3_in_arm) {
        b2.instructions.push_back("(set (reg:SI 7 a3) (const_int 9))");
      }
      const size_t call_idx = b2.instructions.size();
      b2.instructions.push_back(
          "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"arm_callee\"))) "
          "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
      b2.instructions.push_back("(use (reg/i:SI 2 v0))");
      RtlControlFlowGraph cfg = MakeCfg(RtlPassKind::kDbr, {b0, b1, b2});
      cfg.sideband.is_leaf_function = false;
      cfg.sideband.frame_size_bytes = 32;
      cfg.sideband.saved_gpr_regnos = {31};
      return RunHardRegDataflow(cfg, &o1).block_summaries[2][call_idx].single.arg_fusage_uses;
    };
    const HardRegMask pos_uses = run_jt_case(/*write_a3_in_arm=*/false);
    EXPECT_NE(pos_uses & (HardRegMask{1} << 4), 0u);
    EXPECT_NE(pos_uses & (HardRegMask{1} << 5), 0u);
    EXPECT_EQ(pos_uses & (HardRegMask{1} << 6), 0u);

    const HardRegMask neg_uses = run_jt_case(/*write_a3_in_arm=*/true);
    EXPECT_NE(neg_uses & (HardRegMask{1} << 6), 0u);
    EXPECT_NE(neg_uses & (HardRegMask{1} << 7), 0u);
  }

  // 2. Single-bit masked branch test (`dojump.c:520-580`): `(and $a0 1)` tested
  //    against `0` by `(if_then_else (ne $a0 0) ...)` clears `$a0` from
  //    `may_explicit` so a 0-arg call gets `{}` (positive), whereas a multi-bit
  //    mask `(and $a0 3)` keeps `$a0` in `may_explicit` (negative).
  {
    auto run_bit_test_case = [&](int mask) {
      RtlBasicBlock b0;
      b0.id = 0;
      b0.successors = {2, 1};
      b0.instructions = {
          "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -24)))",
          "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 31 ra))",
          "(set (reg:SI 4 a0) (and:SI (reg:SI 4 a0) (const_int " + std::to_string(mask) + ")))",
          "(set (pc) (if_then_else (ne:SI (reg:SI 4 a0) (const_int 0)) (label_ref L1) (pc)))",
      };
      RtlBasicBlock b1;
      b1.id = 1;
      b1.successors = {2};
      b1.instructions = {
          "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"zero_arg_fn\"))) "
          "(const_int 16))) (clobber (reg:SI 31 ra)) ] )",
      };
      RtlBasicBlock b2;
      b2.id = 2;
      b2.has_label = true;
      b2.instructions = {"(use (reg/i:SI 2 v0))"};
      RtlControlFlowGraph cfg = MakeCfg(RtlPassKind::kDbr, {b0, b1, b2});
      cfg.sideband.is_leaf_function = false;
      cfg.sideband.frame_size_bytes = 24;
      cfg.sideband.saved_gpr_regnos = {31};
      return RunHardRegDataflow(cfg, &o1).block_summaries[1][0].single.arg_fusage_uses;
    };
    EXPECT_EQ(run_bit_test_case(/*mask=*/1) & (HardRegMask{1} << 4), 0u);
    EXPECT_NE(run_bit_test_case(/*mask=*/3) & (HardRegMask{1} << 4), 0u);
  }
}

}  // namespace
}  // namespace rom_nom_nom::lifter
