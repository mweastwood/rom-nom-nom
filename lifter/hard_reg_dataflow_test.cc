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

}  // namespace
}  // namespace rom_nom_nom::lifter
