#include "lifter/mips_reg_alloc_common.h"

#include <string>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/statusor.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "gtest/gtest.h"

namespace rom_nom_nom::lifter {
namespace {

RtlExpr MustParsePattern(const std::string& pattern) {
  absl::StatusOr<RtlPatternAndNotes> pn = ParsePatternAndNotes(pattern);
  EXPECT_TRUE(pn.ok()) << "Failed to parse RTL pattern: " << pattern << " (" << pn.status() << ")";
  return pn.ok() ? std::move(pn->pattern) : RtlExpr{};
}

RtlPatternAndNotes MustParsePatternAndNotes(const std::string& text) {
  absl::StatusOr<RtlPatternAndNotes> pn = ParsePatternAndNotes(text);
  EXPECT_TRUE(pn.ok()) << "Failed to parse RTL insn: " << text << " (" << pn.status() << ")";
  return pn.ok() ? std::move(*pn) : RtlPatternAndNotes{};
}

// =============================================================================
// Unit Tests: `MipsTargetConfig`, `HardRegSet`, Reg Classes, Mode Geometry
// =============================================================================

TEST(MipsRegAllocCommonTest, ExtractMipsTargetConfigAndModeGeometry) {
  // Mirrors `config/mips/mips.c:3146-3270` (`override_options`),
  // `config/mips/mips.h:2928-2929` (`MEMORY_MOVE_COST`), and
  // `toplev.c:3028-3034` / `sched.c:4911-4966` (`flag_schedule_insns`).
  const MipsTargetConfig o2_32 =
      ExtractMipsTargetConfig(ParseProfileFlags({.optimize_level = 2, .c_flags = {"-O2"}}));
  EXPECT_FALSE(o2_32.gp_64bit);
  EXPECT_FALSE(o2_32.float_64bit);
  EXPECT_FALSE(o2_32.soft_float);
  EXPECT_FALSE(o2_32.single_float);
  EXPECT_TRUE(o2_32.runs_sched1);
  EXPECT_FALSE(o2_32.mem_move_cost_6);

  const MipsTargetConfig o1_mips1 = ExtractMipsTargetConfig(
      ParseProfileFlags({.optimize_level = 1, .c_flags = {"-O1", "-mips1"}}));
  EXPECT_FALSE(o1_mips1.runs_sched1);
  EXPECT_FALSE(o1_mips1.mem_move_cost_6);

  const MipsTargetConfig mips2_cfg = ExtractMipsTargetConfig(
      ParseProfileFlags({.optimize_level = 2, .c_flags = {"-O2", "-mips2"}}));
  EXPECT_TRUE(mips2_cfg.mem_move_cost_6);

  const MipsTargetConfig mips3_cfg = ExtractMipsTargetConfig(
      ParseProfileFlags({.optimize_level = 2, .c_flags = {"-O2", "-mips3"}}));
  EXPECT_TRUE(mips3_cfg.mem_move_cost_6);

  const MipsTargetConfig mips4_cfg = ExtractMipsTargetConfig(
      ParseProfileFlags({.optimize_level = 2, .c_flags = {"-O2", "-mips4"}}));
  EXPECT_FALSE(mips4_cfg.mem_move_cost_6);

  const MipsTargetConfig r4000_cfg = ExtractMipsTargetConfig(
      ParseProfileFlags({.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-mcpu=r4000"}}));
  EXPECT_TRUE(r4000_cfg.mem_move_cost_6);

  const MipsTargetConfig r6000_cfg = ExtractMipsTargetConfig(
      ParseProfileFlags({.optimize_level = 2, .c_flags = {"-O2", "-mcpu=r6000"}}));
  EXPECT_TRUE(r6000_cfg.mem_move_cost_6);

  const MipsTargetConfig r3000_cfg = ExtractMipsTargetConfig(
      ParseProfileFlags({.optimize_level = 2, .c_flags = {"-O2", "-mips3", "-mcpu=r3000"}}));
  EXPECT_FALSE(r3000_cfg.mem_move_cost_6);

  const MipsTargetConfig r4650_cfg = ExtractMipsTargetConfig(
      ParseProfileFlags({.optimize_level = 2, .c_flags = {"-O2", "-mips3", "-m4650"}}));
  EXPECT_FALSE(r4650_cfg.mem_move_cost_6);

  // Soft-float marks all FPRs (`32..63`) fixed and disallows FPR mode binding.
  const MipsTargetConfig soft_fp = ExtractMipsTargetConfig(
      ParseProfileFlags({.optimize_level = 2, .c_flags = {"-O2", "-msoft-float"}}));
  EXPECT_TRUE(soft_fp.soft_float);
  EXPECT_FALSE(HardRegnoModeOk(32, {RtlMachineMode::kSf, ""}, soft_fp));
  EXPECT_FALSE(HardRegnoModeOk(32, {RtlMachineMode::kDf, ""}, soft_fp));
  const HardRegSet soft_fixed = FixedRegSet(soft_fp);
  EXPECT_TRUE(soft_fixed.TestBit(kFirstFprRegnum));
  EXPECT_TRUE(soft_fixed.TestBit(kLastFprRegnum));

  // Single-float allows `SF` on even FPRs but rejects `DF`.
  const MipsTargetConfig single_fp = ExtractMipsTargetConfig(
      ParseProfileFlags({.optimize_level = 2, .c_flags = {"-O2", "-msingle-float"}}));
  EXPECT_TRUE(single_fp.single_float);
  EXPECT_TRUE(HardRegnoModeOk(32, {RtlMachineMode::kSf, ""}, single_fp));
  EXPECT_FALSE(HardRegnoModeOk(32, {RtlMachineMode::kDf, ""}, single_fp));

  // 32-bit vs 64-bit `HARD_REGNO_NREGS` and `HARD_REGNO_MODE_OK`
  // (`config/mips/mips.h:1255-1258, 1273-1274`, `config/mips/mips.c:3400-3465`).
  EXPECT_EQ(HardRegnoNregs(4, {RtlMachineMode::kDi, ""}, o2_32), 2);
  EXPECT_EQ(HardRegnoNregs(32, {RtlMachineMode::kDf, ""}, o2_32), 2);
  EXPECT_EQ(PseudoRegnoSize({RtlMachineMode::kDi, ""}, o2_32), 2);
  EXPECT_TRUE(HardRegnoModeOk(4, {RtlMachineMode::kDi, ""}, o2_32));
  EXPECT_FALSE(HardRegnoModeOk(5, {RtlMachineMode::kDi, ""}, o2_32));
  EXPECT_TRUE(HardRegnoModeOk(32, {RtlMachineMode::kDf, ""}, o2_32));
  EXPECT_FALSE(HardRegnoModeOk(33, {RtlMachineMode::kDf, ""}, o2_32));
  EXPECT_TRUE(HardRegnoModeOk(32, {RtlMachineMode::kSf, ""}, o2_32));
  EXPECT_FALSE(HardRegnoModeOk(33, {RtlMachineMode::kSf, ""}, o2_32));
  EXPECT_TRUE(HardRegnoModeOk(kFpswRegnum, {RtlMachineMode::kUnknown, "CC_FP"}, o2_32));
  EXPECT_FALSE(HardRegnoModeOk(4, {RtlMachineMode::kUnknown, "CC_FP"}, o2_32));
  EXPECT_TRUE(HardRegnoModeOk(kHiRegnum, {RtlMachineMode::kDi, ""}, o2_32));
  EXPECT_FALSE(HardRegnoModeOk(kLoRegnum, {RtlMachineMode::kDi, ""}, o2_32));
  EXPECT_FALSE(HardRegnoModeOk(kHiRegnum, {RtlMachineMode::kSf, ""}, o2_32));

  const MipsTargetConfig mips3_64 = ExtractMipsTargetConfig(
      ParseProfileFlags({.optimize_level = 2, .c_flags = {"-O2", "-mips3", "-mgp64", "-mfp64"}}));
  EXPECT_TRUE(mips3_64.gp_64bit);
  EXPECT_TRUE(mips3_64.float_64bit);
  EXPECT_EQ(HardRegnoNregs(4, {RtlMachineMode::kDi, ""}, mips3_64), 1);
  EXPECT_EQ(HardRegnoNregs(32, {RtlMachineMode::kDf, ""}, mips3_64), 1);
  EXPECT_EQ(PseudoRegnoSize({RtlMachineMode::kDi, ""}, mips3_64), 1);
  EXPECT_TRUE(HardRegnoModeOk(5, {RtlMachineMode::kDi, ""}, mips3_64));
  EXPECT_TRUE(HardRegnoModeOk(33, {RtlMachineMode::kDf, ""}, mips3_64));
}

TEST(MipsRegAllocCommonTest, HardRegSetAndRegClassRelations) {
  HardRegSet s;
  EXPECT_TRUE(s.IsEmpty());
  s.SetBit(2);
  s.SetBit(63);
  s.SetBit(64);
  s.SetBit(67);
  s.SetBit(-1);  // Out of range: ignored.
  s.SetBit(68);  // Out of range: ignored.
  EXPECT_FALSE(s.IsEmpty());
  EXPECT_TRUE(s.TestBit(2));
  EXPECT_TRUE(s.TestBit(63));
  EXPECT_TRUE(s.TestBit(64));
  EXPECT_TRUE(s.TestBit(67));
  EXPECT_FALSE(s.TestBit(-1));
  EXPECT_FALSE(s.TestBit(68));
  s.ClearBit(64);
  EXPECT_FALSE(s.TestBit(64));

  HardRegSet other;
  other.SetBit(2);
  other.SetBit(65);
  s.Ior(other);
  EXPECT_TRUE(s.TestBit(65));
  s.AndCompl(other);
  EXPECT_FALSE(s.TestBit(2));
  EXPECT_FALSE(s.TestBit(65));
  EXPECT_TRUE(s.TestBit(63));
  EXPECT_TRUE(s.TestBit(67));

  HardRegSet comp;
  comp.IorCompl(RegClassContents(MipsRegClass::kGrRegs));
  EXPECT_FALSE(comp.TestBit(0));
  EXPECT_FALSE(comp.TestBit(31));
  EXPECT_TRUE(comp.TestBit(32));
  EXPECT_TRUE(comp.TestBit(67));
  EXPECT_FALSE(comp.TestBit(68));

  EXPECT_TRUE(RegClassContents(MipsRegClass::kNoRegs).IsEmpty());
  EXPECT_EQ(RegClassContents(MipsRegClass::kMdRegs),
            (HardRegSet{0, 0x3ULL}));  // `hi` (64) + `lo` (65).
  EXPECT_EQ(RegClassContents(MipsRegClass::kAllRegs), (HardRegSet{0xffffffffffffffffULL, 0xfULL}));

  EXPECT_EQ(RegNoRegClass(4), MipsRegClass::kGrRegs);
  EXPECT_EQ(RegNoRegClass(32), MipsRegClass::kFpRegs);
  EXPECT_EQ(RegNoRegClass(64), MipsRegClass::kHiReg);
  EXPECT_EQ(RegNoRegClass(65), MipsRegClass::kLoReg);
  EXPECT_EQ(RegNoRegClass(66), MipsRegClass::kHiloReg);
  EXPECT_EQ(RegNoRegClass(67), MipsRegClass::kStRegs);
  EXPECT_EQ(RegNoRegClass(-1), MipsRegClass::kNoRegs);
  EXPECT_EQ(RegNoRegClass(68), MipsRegClass::kNoRegs);

  EXPECT_TRUE(RegClassSubsetP(MipsRegClass::kHiReg, MipsRegClass::kMdRegs));
  EXPECT_TRUE(RegClassSubsetP(MipsRegClass::kLoReg, MipsRegClass::kMdRegs));
  EXPECT_TRUE(RegClassSubsetP(MipsRegClass::kGrRegs, MipsRegClass::kAllRegs));
  EXPECT_FALSE(RegClassSubsetP(MipsRegClass::kGrRegs, MipsRegClass::kFpRegs));
  EXPECT_TRUE(RegClassRelatedP(MipsRegClass::kGrRegs, MipsRegClass::kAllRegs));
  EXPECT_FALSE(RegClassRelatedP(MipsRegClass::kGrRegs, MipsRegClass::kFpRegs));

  const MipsTargetConfig o2_32 =
      ExtractMipsTargetConfig(ParseProfileFlags({.optimize_level = 2, .c_flags = {"-O2"}}));
  const HardRegSet fixed = FixedRegSet(o2_32);
  EXPECT_TRUE(fixed.TestBit(0));
  EXPECT_TRUE(fixed.TestBit(1));
  EXPECT_TRUE(fixed.TestBit(29));
  EXPECT_FALSE(fixed.TestBit(2));
  EXPECT_FALSE(fixed.TestBit(32));
  const HardRegSet call_used = CallUsedRegSet(o2_32);
  EXPECT_TRUE(call_used.TestBit(2));
  EXPECT_FALSE(call_used.TestBit(16));
  EXPECT_TRUE(call_used.TestBit(32));
  EXPECT_FALSE(call_used.TestBit(52));
  EXPECT_TRUE(call_used.TestBit(kHiRegnum));
  EXPECT_TRUE(call_used.TestBit(kLoRegnum));
  const HardRegSet elim = EliminableRegSet();
  EXPECT_TRUE(elim.TestBit(kArgPointerRegnum));
  EXPECT_TRUE(elim.TestBit(kFramePointerRegnum));
  EXPECT_FALSE(elim.TestBit(2));
}

// =============================================================================
// Unit Tests: `FloorLog2` and `ComputeAllocnoPriority` (`global.c:542-543, 589-608`)
// =============================================================================

TEST(MipsRegAllocCommonTest, FloorLog2AndComputeAllocnoPriority) {
  EXPECT_EQ(FloorLog2(-5), -1);
  EXPECT_EQ(FloorLog2(0), -1);
  EXPECT_EQ(FloorLog2(1), 0);
  EXPECT_EQ(FloorLog2(2), 1);
  EXPECT_EQ(FloorLog2(7), 2);
  EXPECT_EQ(FloorLog2(8), 3);

  // Mirrors `global.c:542-543, 589-608`: `live_length == 0` is clamped to `-1`,
  // producing negative priority in `allocno_compare` so unmeasured/dead allocnos sort last.
  EXPECT_LT(ComputeAllocnoPriority(10, 0, 1), 0);
  EXPECT_EQ(ComputeAllocnoPriority(10, 0, 1), ComputeAllocnoPriority(10, -1, 1));
  EXPECT_EQ(ComputeAllocnoPriority(10, 4, 0), ComputeAllocnoPriority(10, 4, 1));
  EXPECT_GT(ComputeAllocnoPriority(16, 4, 1), ComputeAllocnoPriority(4, 4, 1));
  EXPECT_GT(ComputeAllocnoPriority(8, 2, 1), ComputeAllocnoPriority(8, 10, 1));
  EXPECT_GT(ComputeAllocnoPriority(8, 4, 2), ComputeAllocnoPriority(8, 4, 1));
}

// =============================================================================
// Unit Tests: `IsMipsMatchScratchParallel` (`config/mips/mips.md`)
// =============================================================================

TEST(MipsRegAllocCommonTest, MatchScratchParallelPositiveCases) {
  // `mulsi3_internal` (`config/mips/mips.md:848-853`).
  EXPECT_TRUE(IsMipsMatchScratchParallel(
      MustParsePattern("(parallel [(set (reg:SI 72) (mult:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
                       "(clobber (scratch:SI)) (clobber (scratch:SI))])")));

  // `mulsidi3_internal` (`config/mips/mips.md:963-967`).
  EXPECT_TRUE(IsMipsMatchScratchParallel(
      MustParsePattern("(parallel [(set (reg:DI 72) "
                       "(mult:DI (sign_extend:DI (reg:SI 4 a0)) (sign_extend:DI (reg:SI 5 a1)))) "
                       "(clobber (scratch:SI))])")));

  // `smulsi3_highpart` (`config/mips/mips.md:986-993`).
  EXPECT_TRUE(IsMipsMatchScratchParallel(
      MustParsePattern("(parallel [(set (reg:SI 72) "
                       "(truncate:SI (lshiftrt:DI "
                       "(mult:DI (sign_extend:DI (reg:SI 4 a0)) (sign_extend:DI (reg:SI 5 a1))) "
                       "(const_int 32)))) "
                       "(clobber (scratch:SI)) (clobber (scratch:SI)) (clobber (scratch:SI))])")));

  // `madsi` (`config/mips/mips.md:1082-1088`) and `maddi` (`1095-1102`).
  EXPECT_TRUE(IsMipsMatchScratchParallel(
      MustParsePattern("(parallel [(set (reg:SI 72) "
                       "(plus:SI (mult:SI (reg:SI 4 a0) (reg:SI 5 a1)) (reg:SI 6 a2))) "
                       "(clobber (scratch:SI)) (clobber (scratch:SI))])")));

  // `divmodsi4` / `divsi3` / `modsi3` / `udivsi3` / `umodsi3`
  // (`config/mips/mips.md:1285-1482`).
  EXPECT_TRUE(IsMipsMatchScratchParallel(
      MustParsePattern("(parallel [(set (reg:SI 72) (div:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
                       "(set (reg:SI 73) (mod:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
                       "(clobber (scratch:SI))])")));
  EXPECT_TRUE(IsMipsMatchScratchParallel(
      MustParsePattern("(parallel [(set (reg:SI 72) (mod:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
                       "(clobber (scratch:SI)) (clobber (scratch:SI))])")));
  EXPECT_TRUE(IsMipsMatchScratchParallel(
      MustParsePattern("(parallel [(set (reg:SI 72) (udiv:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
                       "(clobber (scratch:SI)) (clobber (scratch:SI))])")));
  EXPECT_TRUE(IsMipsMatchScratchParallel(
      MustParsePattern("(parallel [(set (reg:SI 72) (umod:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
                       "(clobber (scratch:SI)) (clobber (scratch:SI))])")));

  // `ffssi2` / `ffsdi2` (`config/mips/mips.md:1596-1636`).
  EXPECT_TRUE(IsMipsMatchScratchParallel(
      MustParsePattern("(parallel [(set (reg:SI 72) (ffs:SI (reg:SI 4 a0))) "
                       "(clobber (scratch:SI)) (clobber (scratch:SI))])")));

  // `fix_truncdfsi2` / `fix_truncsfsi2` (`config/mips/mips.md:2485-2574`).
  EXPECT_TRUE(IsMipsMatchScratchParallel(
      MustParsePattern("(parallel [(set (reg:SI 72) (fix:SI (reg:DF 44 $f12))) "
                       "(clobber (scratch:DF))])")));
  EXPECT_TRUE(IsMipsMatchScratchParallel(
      MustParsePattern("(parallel [(set (reg:SI 72) (fix:SI (reg:SF 44 $f12))) "
                       "(clobber (scratch:SF))])")));

  // `movstrsi_internal` (`config/mips/mips.md:3587-3668`).
  EXPECT_TRUE(IsMipsMatchScratchParallel(
      MustParsePattern("(parallel [(set (mem:BLK (reg:SI 4 a0)) (mem:BLK (reg:SI 5 a1))) "
                       "(use (const_int 16)) (use (const_int 4)) "
                       "(clobber (scratch:SI)) (clobber (scratch:SI))])")));
}

TEST(MipsRegAllocCommonTest, MatchScratchParallelNegativeCases) {
  // `casesi_internal` (`config/mips/mips.md:6001-6018`): uses `match_operand`,
  // NOT `match_scratch` (expanded from `define_expand "casesi"` at `5946-5986`).
  EXPECT_FALSE(IsMipsMatchScratchParallel(MustParsePattern(
      "(parallel [(set (pc) (mem:SI (plus:SI (mult:SI (reg:SI 4 a0) (const_int 4)) "
      "(label_ref 10)))) (clobber (reg:SI 72)) (clobber (reg:SI 31 ra))])")));
  EXPECT_FALSE(IsMipsMatchScratchParallel(
      MustParsePattern("(parallel [(set (pc) "
                       "(if_then_else (leu:SI (reg:SI 4 a0) (const_int 4)) "
                       "(plus:SI (mem:SI (reg:SI 4 a0)) (label_ref 10)) (pc))) "
                       "(clobber (reg:SI 72))])")));

  // `adddi3` / `subdi3` / `negdi2` / `ashldi3` (`match_operand` clobber).
  EXPECT_FALSE(IsMipsMatchScratchParallel(
      MustParsePattern("(parallel [(set (reg:DI 72) (plus:DI (reg:DI 4 a0) (reg:DI 6 a2))) "
                       "(clobber (reg:SI 73))])")));
  EXPECT_FALSE(IsMipsMatchScratchParallel(
      MustParsePattern("(parallel [(set (reg:DI 72) (minus:DI (reg:DI 4 a0) (reg:DI 6 a2))) "
                       "(clobber (reg:SI 73))])")));
  EXPECT_FALSE(IsMipsMatchScratchParallel(
      MustParsePattern("(parallel [(set (reg:DI 72) (neg:DI (reg:DI 4 a0))) "
                       "(clobber (reg:SI 73))])")));
  EXPECT_FALSE(IsMipsMatchScratchParallel(
      MustParsePattern("(parallel [(set (reg:DI 72) (ashift:DI (reg:DI 4 a0) (const_int 3))) "
                       "(clobber (reg:SI 73))])")));

  // `call`, `asm_operands`, `unspec_volatile`.
  EXPECT_FALSE(IsMipsMatchScratchParallel(
      MustParsePattern("(parallel [(call (mem:QI (symbol_ref:SI \"foo\")) (const_int 0)) "
                       "(clobber (reg:SI 31 ra))])")));
  EXPECT_FALSE(IsMipsMatchScratchParallel(MustParsePattern(
      "(parallel [(set (reg:SI 72) (asm_operands:SI \"nop\" \"=r\" 0 [] [] (\"f.c\") 1)) "
      "(clobber (reg:SI 2 v0))])")));
  EXPECT_FALSE(IsMipsMatchScratchParallel(
      MustParsePattern("(parallel [(set (reg:SI 72) (unspec_volatile:SI [(reg:SI 4 a0)] 1)) "
                       "(clobber (reg:SI 73))])")));

  // Non-`parallel` plain `set`, `parallel` without `clobber`, `truncate`
  // without `mult`, and non-`BLK` `mem` copy.
  EXPECT_FALSE(IsMipsMatchScratchParallel(
      MustParsePattern("(set (reg:SI 72) (mult:SI (reg:SI 4 a0) (reg:SI 5 a1)))")));
  EXPECT_FALSE(IsMipsMatchScratchParallel(
      MustParsePattern("(parallel [(set (reg:SI 72) (mult:SI (reg:SI 4 a0) (reg:SI 5 a1)))])")));
  EXPECT_FALSE(IsMipsMatchScratchParallel(
      MustParsePattern("(parallel [(set (reg:SI 72) (truncate:SI (reg:DI 4 a0))) "
                       "(clobber (reg:SI 73))])")));
  EXPECT_FALSE(IsMipsMatchScratchParallel(
      MustParsePattern("(parallel [(set (mem:SI (reg:SI 4 a0)) (mem:SI (reg:SI 5 a1))) "
                       "(clobber (reg:SI 73))])")));
}

// =============================================================================
// Unit Tests: `CollectHardAndScratchMdNeeds` & `InsnHardClobbersHiLoForLocalAlloc`
// =============================================================================

TEST(MipsRegAllocCommonTest, CollectHardAndScratchMdNeedsAndHiLoClobber) {
  const MipsTargetConfig cfg32 =
      ExtractMipsTargetConfig(ParseProfileFlags({.optimize_level = 2, .c_flags = {"-O2"}}));
  const MipsTargetConfig cfg64 = ExtractMipsTargetConfig(
      ParseProfileFlags({.optimize_level = 2, .c_flags = {"-O2", "-mips3", "-mgp64"}}));

  // `smulsi3_highpart` (`config/mips/mips.md:986-1072`): hard non-HI dest +
  // scratch clobbers require `hi`, `lo`, `hilo`.
  {
    HardRegSet needs;
    CollectHardAndScratchMdNeeds(
        MustParsePattern("(parallel [(set (reg:SI 2 v0) "
                         "(truncate:SI (lshiftrt:DI "
                         "(mult:DI (sign_extend:DI (reg:SI 4 a0)) (sign_extend:DI (reg:SI 5 a1))) "
                         "(const_int 32)))) "
                         "(clobber (scratch:SI)) (clobber (scratch:SI))])"),
        cfg32, &needs);
    EXPECT_TRUE(needs.TestBit(kHiRegnum));
    EXPECT_TRUE(needs.TestBit(kLoRegnum));
    EXPECT_TRUE(needs.TestBit(kHiloRegnum));
  }
  // Contrast: HI dest + non-scratch reg clobbers require no reload MD regs.
  {
    HardRegSet needs;
    CollectHardAndScratchMdNeeds(
        MustParsePattern("(parallel [(set (reg:SI 64 hi) "
                         "(truncate:SI (lshiftrt:DI "
                         "(mult:DI (sign_extend:DI (reg:SI 4 a0)) (sign_extend:DI (reg:SI 5 a1))) "
                         "(const_int 32)))) "
                         "(clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum))])"),
        cfg32, &needs);
    EXPECT_TRUE(needs.IsEmpty());
  }

  // `mulsidi3` (`config/mips/mips.md:963-979, 1014-1030`): 32-bit vs 64-bit.
  {
    HardRegSet needs32;
    CollectHardAndScratchMdNeeds(
        MustParsePattern("(parallel [(set (reg:DI 2 v0) "
                         "(mult:DI (sign_extend:DI (reg:SI 4 a0)) (sign_extend:DI (reg:SI 5 a1)))) "
                         "(clobber (scratch:SI))])"),
        cfg32, &needs32);
    EXPECT_TRUE(needs32.TestBit(kHiRegnum));
    EXPECT_TRUE(needs32.TestBit(kLoRegnum));
    EXPECT_TRUE(needs32.TestBit(kHiloRegnum));

    HardRegSet needs64;
    CollectHardAndScratchMdNeeds(
        MustParsePattern("(parallel [(set (reg:DI 2 v0) "
                         "(mult:DI (sign_extend:DI (reg:SI 4 a0)) (sign_extend:DI (reg:SI 5 a1)))) "
                         "(clobber (scratch:DI)) (clobber (scratch:DI))])"),
        cfg64, &needs64);
    EXPECT_TRUE(needs64.TestBit(kHiloRegnum));
    EXPECT_TRUE(needs64.TestBit(kLoRegnum));
    EXPECT_TRUE(needs64.TestBit(kHiRegnum));
  }

  // `mulsi3_internal` (3-element, `config/mips/mips.md:848-853`) vs
  // `mulsi3_r4000` (4-element, `config/mips/mips.md:860-866`).
  {
    HardRegSet needs_internal;
    CollectHardAndScratchMdNeeds(
        MustParsePattern("(parallel [(set (reg:SI 2 v0) (mult:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
                         "(clobber (scratch:SI)) (clobber (scratch:SI))])"),
        cfg32, &needs_internal);
    EXPECT_TRUE(needs_internal.TestBit(kLoRegnum));
    EXPECT_TRUE(needs_internal.TestBit(kHiRegnum));
    EXPECT_TRUE(needs_internal.TestBit(kHiloRegnum));

    HardRegSet needs_r4000;
    CollectHardAndScratchMdNeeds(
        MustParsePattern("(parallel [(set (reg:SI 2 v0) (mult:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
                         "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) "
                         "(clobber (scratch:SI))])"),
        cfg32, &needs_r4000);
    EXPECT_FALSE(needs_r4000.TestBit(kHiRegnum));
    EXPECT_FALSE(needs_r4000.TestBit(kLoRegnum));
    EXPECT_TRUE(needs_r4000.TestBit(kHiloRegnum));
  }

  // `divmodsi4` (5-element, `config/mips/mips.md:1285-1369`).
  {
    HardRegSet needs_div;
    CollectHardAndScratchMdNeeds(
        MustParsePattern("(parallel [(set (reg:SI 72) (div:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
                         "(set (reg:SI 73) (mod:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
                         "(clobber (scratch:SI)) (clobber (scratch:SI)) (clobber (scratch:SI))])"),
        cfg32, &needs_div);
    EXPECT_TRUE(needs_div.TestBit(kLoRegnum));
    EXPECT_TRUE(needs_div.TestBit(kHiRegnum));
    EXPECT_TRUE(needs_div.TestBit(kHiloRegnum));
  }

  // Negatives: non-parallel `set`, `asm_operands`, and non-MD `adddi3`.
  {
    HardRegSet needs;
    CollectHardAndScratchMdNeeds(
        MustParsePattern("(set (reg:SI 2 v0) (mult:SI (reg:SI 4 a0) (reg:SI 5 a1)))"), cfg32,
        &needs);
    CollectHardAndScratchMdNeeds(
        MustParsePattern("(parallel [(set (reg:DI 2 v0) (plus:DI (reg:DI 4 a0) (reg:DI 6 a2))) "
                         "(clobber (scratch:SI))])"),
        cfg32, &needs);
    CollectHardAndScratchMdNeeds(
        MustParsePattern("(parallel [(set (reg:SI 2 v0) (asm_operands:SI \"m\" \"=r\" 0 [] [] "
                         "(\"f.c\") 1)) (clobber (scratch:SI))])"),
        cfg32, &needs);
    EXPECT_TRUE(needs.IsEmpty());
  }

  // `InsnHardClobbersHiLoForLocalAlloc` (`local-alloc.c:1381, 2103-2106`,
  // `config/mips/mips.h:1203-1210`, `config/mips/mips.md:963-1024`):
  // positive on `call`, explicit `hi` (64), explicit `lo` (65); negative on
  // `mult:DI` clobbering only `accum` (66) and on plain GPR ops.
  EXPECT_TRUE(InsnHardClobbersHiLoForLocalAlloc(
      MustParsePattern("(parallel [(call (mem:QI (symbol_ref:SI \"foo\")) (const_int 0)) "
                       "(clobber (reg:SI 31 ra))])")));
  EXPECT_TRUE(
      InsnHardClobbersHiLoForLocalAlloc(MustParsePattern("(set (reg:SI 2 v0) (reg:SI 64 hi))")));
  EXPECT_TRUE(InsnHardClobbersHiLoForLocalAlloc(
      MustParsePattern("(parallel [(set (reg:SI 72) (mult:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
                       "(clobber (reg:SI 65 lo))])")));
  EXPECT_FALSE(InsnHardClobbersHiLoForLocalAlloc(
      MustParsePattern("(parallel [(set (reg:DI 72) "
                       "(mult:DI (sign_extend:DI (reg:SI 4 a0)) (sign_extend:DI (reg:SI 5 a1)))) "
                       "(clobber (reg:SI 66 accum))])")));
  EXPECT_FALSE(InsnHardClobbersHiLoForLocalAlloc(
      MustParsePattern("(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1)))")));
}

// =============================================================================
// Unit Tests: `SingleSet`, `UnwrapNoteStoresDest`, `HasSideEffects`, `HasRegUnusedNote`
// =============================================================================

TEST(MipsRegAllocCommonTest, SingleSetUnwrapNoteStoresSideEffectsAndRegUnused) {
  // `SingleSet` (`rtlanal.c:single_set`): plain `set`, `parallel` with 1 live
  // `set` + `clobber`, and `parallel` with 1 live `set` + 1 `REG_UNUSED` `set`.
  {
    const RtlPatternAndNotes plain =
        MustParsePatternAndNotes("(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    ASSERT_NE(SingleSet(plain), nullptr);
    EXPECT_EQ(*SingleSet(plain), plain.pattern);

    const RtlPatternAndNotes with_clobber = MustParsePatternAndNotes(
        "(parallel [(set (reg:SI 72) (mult:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(clobber (reg:SI 64 hi))])");
    ASSERT_NE(SingleSet(with_clobber), nullptr);
    EXPECT_EQ(*SingleSet(with_clobber), with_clobber.pattern.children[0]);

    const RtlPatternAndNotes one_unused = MustParsePatternAndNotes(
        "(parallel [(set (reg:SI 72) (div:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(set (reg:SI 73) (mod:SI (reg:SI 4 a0) (reg:SI 5 a1)))]) "
        "(expr_list:REG_UNUSED (reg:SI 73) (nil))");
    ASSERT_NE(SingleSet(one_unused), nullptr);
    EXPECT_EQ(*SingleSet(one_unused), one_unused.pattern.children[0]);

    // Negative: two live `set`s, `REG_UNUSED` volatile `set` (side effects),
    // and non-`set` `(use ...)`.
    const RtlPatternAndNotes two_live = MustParsePatternAndNotes(
        "(parallel [(set (reg:SI 72) (div:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(set (reg:SI 73) (mod:SI (reg:SI 4 a0) (reg:SI 5 a1)))])");
    EXPECT_EQ(SingleSet(two_live), nullptr);

    const RtlPatternAndNotes unused_volatile = MustParsePatternAndNotes(
        "(parallel [(set (reg:SI 72) (reg:SI 4 a0)) "
        "(set (reg:SI 73) (mem/v:SI (reg:SI 5 a1)))]) "
        "(expr_list:REG_UNUSED (reg:SI 73) (nil))");
    EXPECT_EQ(SingleSet(unused_volatile), nullptr);

    const RtlPatternAndNotes use_only = MustParsePatternAndNotes("(use (reg:SI 2 v0))");
    EXPECT_EQ(SingleSet(use_only), nullptr);
  }

  // `UnwrapNoteStoresDest` & `NoteStores` (`rtlanal.c:note_stores`):
  // unwraps `subreg` of pseudo reg + `strict_low_part`/`zero_extract`/`sign_extract`,
  // preserves `subreg` of hard reg, and visits `parallel` elements in reverse order.
  {
    const RtlExpr pseudo_subreg = MustParsePattern("(subreg:SI (reg:DI 72) 0)");
    const RtlExpr* unwrapped_pseudo = UnwrapNoteStoresDest(pseudo_subreg);
    ASSERT_NE(unwrapped_pseudo, nullptr);
    EXPECT_EQ(unwrapped_pseudo->op, RtlOp::kReg);
    EXPECT_EQ(unwrapped_pseudo->RegNo(), 72);

    const RtlExpr hard_subreg = MustParsePattern("(subreg:SI (reg:DI 4 a0) 0)");
    const RtlExpr* unwrapped_hard = UnwrapNoteStoresDest(hard_subreg);
    ASSERT_NE(unwrapped_hard, nullptr);
    EXPECT_EQ(unwrapped_hard->op, RtlOp::kSubreg);

    const RtlExpr nested_extract = MustParsePattern(
        "(strict_low_part (zero_extract:SI (reg:SI 74) (const_int 8) "
        "(const_int 0)))");
    const RtlExpr* unwrapped_nested = UnwrapNoteStoresDest(nested_extract);
    ASSERT_NE(unwrapped_nested, nullptr);
    EXPECT_EQ(unwrapped_nested->op, RtlOp::kReg);
    EXPECT_EQ(unwrapped_nested->RegNo(), 74);

    const RtlExpr par = MustParsePattern(
        "(parallel [(set (reg:SI 72) (reg:SI 4 a0)) (clobber (reg:SI 64 hi)) "
        "(set (subreg:SI (reg:DI 73) 0) (reg:SI 5 a1))])");
    std::vector<int> visited_dest_regnos;
    NoteStores(par, [&](const RtlExpr& dest, const RtlExpr& /*setter*/) {
      if (dest.op == RtlOp::kReg) {
        visited_dest_regnos.push_back(dest.RegNo());
      }
    });
    EXPECT_EQ(visited_dest_regnos, (std::vector<int>{73, 64, 72}));
  }

  // `HasSideEffects`: positive on volatile `mem/v`, `call`, `unspec_volatile`,
  // `asm_operands`; negative on plain `mem` and arithmetic.
  EXPECT_TRUE(HasSideEffects(MustParsePattern("(set (reg:SI 72) (mem/v:SI (reg:SI 4 a0)))")));
  EXPECT_TRUE(
      HasSideEffects(MustParsePattern("(call (mem:QI (symbol_ref:SI \"foo\")) (const_int 0))")));
  EXPECT_TRUE(
      HasSideEffects(MustParsePattern("(set (reg:SI 72) (unspec_volatile:SI [(reg:SI 4 a0)] 1))")));
  EXPECT_TRUE(HasSideEffects(
      MustParsePattern("(set (reg:SI 72) (asm_operands:SI \"nop\" \"=r\" 0 [] [] (\"f.c\") 1))")));
  EXPECT_FALSE(HasSideEffects(MustParsePattern("(set (reg:SI 72) (mem:SI (reg:SI 4 a0)))")));
  EXPECT_FALSE(
      HasSideEffects(MustParsePattern("(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (reg:SI 5 a1)))")));

  // `HasRegUnusedNote` & `HasRegUnusedNoteForRegno`.
  {
    const RtlPatternAndNotes pn = MustParsePatternAndNotes(
        "(set (reg:SI 72) (reg:SI 4 a0)) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_UNUSED (reg:SI 72) (nil)))");
    EXPECT_TRUE(HasRegUnusedNote(pn.reg_notes, MustParsePattern("(reg:SI 72)")));
    EXPECT_FALSE(HasRegUnusedNote(pn.reg_notes, MustParsePattern("(reg:SI 4 a0)")));
    EXPECT_FALSE(HasRegUnusedNote(pn.reg_notes, MustParsePattern("(reg:SI 73)")));
    EXPECT_TRUE(HasRegUnusedNoteForRegno(pn.reg_notes, 72));
    EXPECT_FALSE(HasRegUnusedNoteForRegno(pn.reg_notes, 4));
    EXPECT_FALSE(HasRegUnusedNoteForRegno(pn.reg_notes, 73));
  }
}

// =============================================================================
// Unit Tests: `ComputeMipsFloatPseudoRegClasses` (`regclass.c` + `mips.md`)
// =============================================================================

TEST(MipsRegAllocCommonTest, ComputeMipsFloatPseudoRegClassesMemMovesAndR3000VsR4000) {
  // Mirrors `config/mips/mips.md:3449-3508` (`movsf_internal1` / `movdf_internal1`)
  // and `regclass.c:1140-1143`: `*d` alternatives are ignored by `regclass`, so
  // `SF`/`DF` memory-to-memory and GPR-sourced moves still prefer `FP_REGS`.
  // `alt_class` is `NO_REGS` on R3000 (`MEMORY_MOVE_COST == 4`) and `GR_REGS`
  // on R4000 (`MEMORY_MOVE_COST == 6`, `regclass.c:958-971`).
  RtlControlFlowGraph cfg;
  cfg.rpo_blocks.resize(1);
  cfg.rpo_blocks[0].id = 0;
  cfg.rpo_blocks[0].instructions = {
      "(set (reg:SF 80) (mem:SF (reg:SI 4 a0)))",
      "(set (mem:SF (reg:SI 5 a1)) (reg:SF 80))",
      "(set (reg:DF 81) (mem:DF (reg:SI 4 a0)))",
      "(set (mem:DF (reg:SI 5 a1)) (reg:DF 81))",
      "(set (reg:SI 90) (plus:SI (reg:SI 4 a0) (const_int 1)))",
  };
  const absl::btree_map<int, RegModeInfo> pseudo_modes = {
      {80, {RtlMachineMode::kSf, ""}},
      {81, {RtlMachineMode::kDf, ""}},
      {90, {RtlMachineMode::kSi, ""}},
  };

  const MipsTargetConfig r3000_cfg =
      ExtractMipsTargetConfig(ParseProfileFlags({.optimize_level = 2, .c_flags = {"-O2"}}));
  const absl::btree_map<int, PseudoRegClassChoice> r3000 =
      ComputeMipsFloatPseudoRegClasses(cfg, r3000_cfg, pseudo_modes);
  ASSERT_TRUE(r3000.contains(80));
  ASSERT_TRUE(r3000.contains(81));
  EXPECT_FALSE(r3000.contains(90));  // Negative: integer pseudos are omitted.
  EXPECT_EQ(r3000.at(80).pref_class, MipsRegClass::kFpRegs);
  EXPECT_EQ(r3000.at(80).alt_class, MipsRegClass::kNoRegs);
  EXPECT_EQ(r3000.at(81).pref_class, MipsRegClass::kFpRegs);
  EXPECT_EQ(r3000.at(81).alt_class, MipsRegClass::kNoRegs);

  const MipsTargetConfig r4000_cfg = ExtractMipsTargetConfig(
      ParseProfileFlags({.optimize_level = 2, .c_flags = {"-O2", "-mcpu=r4000"}}));
  const absl::btree_map<int, PseudoRegClassChoice> r4000 =
      ComputeMipsFloatPseudoRegClasses(cfg, r4000_cfg, pseudo_modes);
  ASSERT_TRUE(r4000.contains(80));
  ASSERT_TRUE(r4000.contains(81));
  EXPECT_EQ(r4000.at(80).pref_class, MipsRegClass::kFpRegs);
  EXPECT_EQ(r4000.at(80).alt_class, MipsRegClass::kGrRegs);
  EXPECT_EQ(r4000.at(81).pref_class, MipsRegClass::kFpRegs);
  EXPECT_EQ(r4000.at(81).alt_class, MipsRegClass::kGrRegs);
}

TEST(MipsRegAllocCommonTest, ComputeMipsFloatPseudoRegClassesRegEquivMemSavings) {
  // Mirrors `regclass.c:768-780`: a stack-parameter `REG_EQUIV (MEM)` load
  // subtracts `MEMORY_MOVE_COST * loop_cost` from `mem_cost`, eliminating
  // `GR_REGS` from `alt_class` even on R4000 (`mem_move_cost_6 == true`).
  const MipsTargetConfig r4000_cfg = ExtractMipsTargetConfig(
      ParseProfileFlags({.optimize_level = 2, .c_flags = {"-O2", "-mcpu=r4000"}}));
  const absl::btree_map<int, RegModeInfo> pseudo_modes = {
      {80, {RtlMachineMode::kSf, ""}},
  };

  RtlControlFlowGraph with_equiv;
  with_equiv.rpo_blocks.resize(1);
  with_equiv.rpo_blocks[0].id = 0;
  with_equiv.rpo_blocks[0].instructions = {
      "(set (reg:SF 80) (mem:SF (reg:SI 68 argp))) "
      "(expr_list:REG_EQUIV (mem:SF (reg:SI 68 argp)) (nil))",
      "(set (mem:SF (reg:SI 4 a0)) (reg:SF 80))",
  };
  const absl::btree_map<int, PseudoRegClassChoice> equiv_res =
      ComputeMipsFloatPseudoRegClasses(with_equiv, r4000_cfg, pseudo_modes);
  ASSERT_TRUE(equiv_res.contains(80));
  EXPECT_EQ(equiv_res.at(80).pref_class, MipsRegClass::kFpRegs);
  EXPECT_EQ(equiv_res.at(80).alt_class, MipsRegClass::kNoRegs);

  // Non-vacuous contrast: dropping `REG_EQUIV (MEM)` restores `alt_class == GR_REGS`.
  RtlControlFlowGraph without_equiv = with_equiv;
  without_equiv.rpo_blocks[0].instructions[0] = "(set (reg:SF 80) (mem:SF (reg:SI 68 argp)))";
  const absl::btree_map<int, PseudoRegClassChoice> plain_res =
      ComputeMipsFloatPseudoRegClasses(without_equiv, r4000_cfg, pseudo_modes);
  ASSERT_TRUE(plain_res.contains(80));
  EXPECT_EQ(plain_res.at(80).pref_class, MipsRegClass::kFpRegs);
  EXPECT_EQ(plain_res.at(80).alt_class, MipsRegClass::kGrRegs);
}

TEST(MipsRegAllocCommonTest, ComputeMipsFloatPseudoRegClassesSubregBitPunLoopAndTargetFlags) {
  const MipsTargetConfig r4000_cfg = ExtractMipsTargetConfig(
      ParseProfileFlags({.optimize_level = 2, .c_flags = {"-O2", "-mcpu=r4000"}}));
  const absl::btree_map<int, RegModeInfo> sf_df_modes = {
      {80, {RtlMachineMode::kSf, ""}},
      {81, {RtlMachineMode::kDf, ""}},
  };

  // Case 1: Pure integer `(subreg:SI (reg:SF 80) 0)` bit-pun (`regclass.c:857-858`)
  // prefers `GR_REGS` (`alt_class == NO_REGS` because `subunion[GR][FP]` has size 32).
  {
    RtlControlFlowGraph cfg;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].instructions = {
        "(set (subreg:SI (reg:SF 80) 0) (reg:SI 4 a0))",
        "(set (reg:SI 2 v0) (ior:SI (subreg:SI (reg:SF 80) 0) (const_int 1)))",
    };
    const absl::btree_map<int, PseudoRegClassChoice> res =
        ComputeMipsFloatPseudoRegClasses(cfg, r4000_cfg, {{80, {RtlMachineMode::kSf, ""}}});
    ASSERT_TRUE(res.contains(80));
    EXPECT_EQ(res.at(80).pref_class, MipsRegClass::kGrRegs);
    EXPECT_EQ(res.at(80).alt_class, MipsRegClass::kNoRegs);
  }

  // Case 2: Tie vs loop-weighted `SUBREG:SI` (`regclass.c:729-735, 947-948`).
  // At equal depth (`loop_cost = 1`), 1 FP op + 1 integer `subreg:SI` tie at
  // cost 4 -> `subunion[FP_REGS][GR_REGS] == FP_REGS`. Wrapping the integer
  // `subreg:SI` inside `NOTE_INSN_LOOP_BEG`/`END` (`loop_cost = 4`) tips `pref_class`
  // to `GR_REGS`.
  {
    RtlControlFlowGraph tied_cfg;
    tied_cfg.rpo_blocks.resize(1);
    tied_cfg.rpo_blocks[0].id = 0;
    tied_cfg.rpo_blocks[0].instructions = {
        "(set (reg:SF 80) (plus:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))",
        "(set (reg:SI 2 v0) (ior:SI (subreg:SI (reg:SF 80) 0) (const_int 1)))",
    };
    const absl::btree_map<int, PseudoRegClassChoice> tied =
        ComputeMipsFloatPseudoRegClasses(tied_cfg, r4000_cfg, {{80, {RtlMachineMode::kSf, ""}}});
    ASSERT_TRUE(tied.contains(80));
    EXPECT_EQ(tied.at(80).pref_class, MipsRegClass::kFpRegs);
    EXPECT_EQ(tied.at(80).alt_class, MipsRegClass::kGrRegs);

    RtlControlFlowGraph looped_cfg;
    looped_cfg.rpo_blocks.resize(1);
    looped_cfg.rpo_blocks[0].id = 0;
    looped_cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SF 80) (plus:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))");
    looped_cfg.rpo_blocks[0].AddLoopNote(RtlLoopNoteKind::kLoopBeg);
    looped_cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 2 v0) (ior:SI (subreg:SI (reg:SF 80) 0) (const_int 1)))");
    looped_cfg.rpo_blocks[0].AddLoopNote(RtlLoopNoteKind::kLoopEnd);
    const absl::btree_map<int, PseudoRegClassChoice> looped =
        ComputeMipsFloatPseudoRegClasses(looped_cfg, r4000_cfg, {{80, {RtlMachineMode::kSf, ""}}});
    ASSERT_TRUE(looped.contains(80));
    EXPECT_EQ(looped.at(80).pref_class, MipsRegClass::kGrRegs);
    EXPECT_EQ(looped.at(80).alt_class, MipsRegClass::kNoRegs);
  }

  // Case 3: `-msoft-float` forces both `SF` and `DF` to `GR_REGS`; `-msingle-float`
  // keeps `SF` in `FP_REGS` while forcing `DF` (`movdf_internal2`, `config/mips/mips.md:3527-3538`)
  // to `GR_REGS`.
  {
    RtlControlFlowGraph cfg;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].instructions = {
        "(set (reg:SF 80) (mem:SF (reg:SI 4 a0)))",
        "(set (mem:SF (reg:SI 5 a1)) (reg:SF 80))",
        "(set (reg:DF 81) (mem:DF (reg:SI 4 a0)))",
        "(set (mem:DF (reg:SI 5 a1)) (reg:DF 81))",
    };

    const MipsTargetConfig soft_cfg = ExtractMipsTargetConfig(
        ParseProfileFlags({.optimize_level = 2, .c_flags = {"-O2", "-msoft-float"}}));
    const absl::btree_map<int, PseudoRegClassChoice> soft_res =
        ComputeMipsFloatPseudoRegClasses(cfg, soft_cfg, sf_df_modes);
    ASSERT_TRUE(soft_res.contains(80));
    ASSERT_TRUE(soft_res.contains(81));
    EXPECT_EQ(soft_res.at(80).pref_class, MipsRegClass::kGrRegs);
    EXPECT_EQ(soft_res.at(80).alt_class, MipsRegClass::kNoRegs);
    EXPECT_EQ(soft_res.at(81).pref_class, MipsRegClass::kGrRegs);
    EXPECT_EQ(soft_res.at(81).alt_class, MipsRegClass::kNoRegs);

    const MipsTargetConfig single_cfg = ExtractMipsTargetConfig(
        ParseProfileFlags({.optimize_level = 2, .c_flags = {"-O2", "-msingle-float"}}));
    const absl::btree_map<int, PseudoRegClassChoice> single_res =
        ComputeMipsFloatPseudoRegClasses(cfg, single_cfg, sf_df_modes);
    ASSERT_TRUE(single_res.contains(80));
    ASSERT_TRUE(single_res.contains(81));
    EXPECT_EQ(single_res.at(80).pref_class, MipsRegClass::kFpRegs);
    EXPECT_EQ(single_res.at(80).alt_class, MipsRegClass::kNoRegs);
    EXPECT_EQ(single_res.at(81).pref_class, MipsRegClass::kGrRegs);
    EXPECT_EQ(single_res.at(81).alt_class, MipsRegClass::kNoRegs);
  }
}

TEST(MipsRegAllocCommonTest, CollectMipsMatchScratchSpecsPreAndPostBlockAlloc) {
  const MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(
      ParseProfileFlags({.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}}));

  // Pre-`block_alloc` `(clobber (scratch:SI))` on `movstrsi_internal`
  // (`config/mips/mips.md:3587-3593`): 4x `kGrRegs`, `allocated_hard_reg == -1`.
  {
    auto pn = ParsePatternAndNotes(
        "(parallel[ (set (mem:BLK (reg:SI 77)) (mem:BLK (reg:SI 78))) "
        "(clobber (scratch:SI)) (clobber (scratch:SI)) (clobber (scratch:SI)) "
        "(clobber (scratch:SI)) (use (const_int 16)) (use (const_int 4)) (use (const_int 0)) ] )");
    ASSERT_TRUE(pn.ok());
    const std::vector<MipsMatchScratchSpec> specs =
        CollectMipsMatchScratchSpecs(pn->pattern, mips_cfg);
    ASSERT_EQ(specs.size(), 4u);
    for (const MipsMatchScratchSpec& s : specs) {
      EXPECT_EQ(s.reg_class, MipsRegClass::kGrRegs);
      EXPECT_EQ(s.allocated_hard_reg, -1);
    }
  }

  // Pre-`block_alloc` `mulsi3_internal` (`848-853`: `=h, =a`) vs `mulsi3_r4000`
  // (`860-866`: `=h, =l, =a`) vs `smulsi3_highpart` (`986-993`: `=l, =a`).
  {
    auto mul_int = ParsePatternAndNotes(
        "(parallel[ (set (reg:SI 72) (mult:SI (reg:SI 73) (reg:SI 74))) "
        "(clobber (scratch:SI)) (clobber (scratch:SI)) ] )");
    ASSERT_TRUE(mul_int.ok());
    const auto specs = CollectMipsMatchScratchSpecs(mul_int->pattern, mips_cfg);
    ASSERT_EQ(specs.size(), 2u);
    EXPECT_EQ(specs[0].reg_class, MipsRegClass::kHiReg);
    EXPECT_EQ(specs[1].reg_class, MipsRegClass::kHiloReg);
  }
  {
    auto mul_r4k = ParsePatternAndNotes(
        "(parallel[ (set (reg:SI 72) (mult:SI (reg:SI 73) (reg:SI 74))) "
        "(clobber (scratch:SI)) (clobber (scratch:SI)) (clobber (scratch:SI)) ] )");
    ASSERT_TRUE(mul_r4k.ok());
    const auto specs = CollectMipsMatchScratchSpecs(mul_r4k->pattern, mips_cfg);
    ASSERT_EQ(specs.size(), 3u);
    EXPECT_EQ(specs[0].reg_class, MipsRegClass::kHiReg);
    EXPECT_EQ(specs[1].reg_class, MipsRegClass::kLoReg);
    EXPECT_EQ(specs[2].reg_class, MipsRegClass::kHiloReg);
  }
  {
    auto hi_part = ParsePatternAndNotes(
        "(parallel[ (set (reg:SI 77) (truncate:SI (lshiftrt:DI (mult:DI "
        "(sign_extend:DI (reg:SI 75)) (sign_extend:DI (reg:SI 76))) (const_int 32)))) "
        "(clobber (scratch:SI)) (clobber (scratch:SI)) ] )");
    ASSERT_TRUE(hi_part.ok());
    const auto specs = CollectMipsMatchScratchSpecs(hi_part->pattern, mips_cfg);
    ASSERT_EQ(specs.size(), 2u);
    EXPECT_EQ(specs[0].reg_class, MipsRegClass::kLoReg);
    EXPECT_EQ(specs[1].reg_class, MipsRegClass::kHiloReg);
  }

  // `fix_truncdfsi2` (`2485-2489`): pseudo dst gets `[kGrRegs, kFpRegs]`, while
  // FP hard-reg dst takes alt 1 (`*X`, `local-alloc.c:353-355`) -> `[kGrRegs]` only.
  {
    auto fix_pseudo = ParsePatternAndNotes(
        "(parallel[ (set (reg:SI 72) (fix:SI (reg:DF 44 $f12))) "
        "(clobber (scratch:SI)) (clobber (scratch:DF)) ] )");
    ASSERT_TRUE(fix_pseudo.ok());
    const auto specs = CollectMipsMatchScratchSpecs(fix_pseudo->pattern, mips_cfg);
    ASSERT_EQ(specs.size(), 2u);
    EXPECT_EQ(specs[0].reg_class, MipsRegClass::kGrRegs);
    EXPECT_EQ(specs[1].reg_class, MipsRegClass::kFpRegs);

    auto fix_fp = ParsePatternAndNotes(
        "(parallel[ (set (reg:SI 32 $f0) (fix:SI (reg:DF 44 $f12))) "
        "(clobber (scratch:SI)) (clobber (scratch:DF)) ] )");
    ASSERT_TRUE(fix_fp.ok());
    const auto fp_specs = CollectMipsMatchScratchSpecs(fix_fp->pattern, mips_cfg);
    ASSERT_EQ(fp_specs.size(), 1u);
    EXPECT_EQ(fp_specs[0].reg_class, MipsRegClass::kGrRegs);
  }

  // Post-`block_alloc` `(clobber (reg:SI hr))` on `ffssi2` (`1596-1600`) records
  // `allocated_hard_reg`, while non-scratch `adddi3_internal_1` returns empty.
  {
    auto ffs_post = ParsePatternAndNotes(
        "(parallel[ (set (reg:SI 78) (ffs:SI (reg:SI 77))) "
        "(clobber (reg:SI 2 v0)) (clobber (reg:SI 3 v1)) ] )");
    ASSERT_TRUE(ffs_post.ok());
    const auto specs = CollectMipsMatchScratchSpecs(ffs_post->pattern, mips_cfg);
    ASSERT_EQ(specs.size(), 2u);
    EXPECT_EQ(specs[0].allocated_hard_reg, 2);
    EXPECT_EQ(specs[1].allocated_hard_reg, 3);

    auto adddi = ParsePatternAndNotes(
        "(parallel[ (set (reg:DI 75) (plus:DI (reg:DI 72) (reg:DI 74))) "
        "(clobber (reg:SI 76)) ] )");
    ASSERT_TRUE(adddi.ok());
    EXPECT_TRUE(CollectMipsMatchScratchSpecs(adddi->pattern, mips_cfg).empty());
  }
}

TEST(MipsRegAllocCommonTest, ComputeMipsFloatPseudoRegClassesIntFloatSubregAndLoopMdClass) {
  const MipsTargetConfig r4000_cfg = ExtractMipsTargetConfig(
      ParseProfileFlags({.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}}));

  // Case 1 (float-subreg on `SImode` pseudo, `regclass.c:857-858, 931-976`):
  // `(set (subreg:SF (reg/v:SI 74) 0) (reg/v:SF 75))` + `andsi3` ties `FP_REGS`
  // and `GR_REGS` at cost 4 -> `subunion[FP][GR] == FP_REGS`, `alt == GR_REGS`.
  // Meanwhile plain `SImode` pseudo `77` is omitted.
  {
    RtlControlFlowGraph cfg;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].instructions = {
        "(set (reg:SI 77) (const_int 2147418112))",
        "(set (subreg:SF (reg/v:SI 74) 0) (reg/v:SF 75))",
        "(set (reg/i:SI 2 v0) (and:SI (reg/v:SI 74) (reg:SI 77)))",
    };
    const absl::btree_map<int, RegModeInfo> modes = {
        {74, {RtlMachineMode::kSi, ""}},
        {75, {RtlMachineMode::kSf, ""}},
        {77, {RtlMachineMode::kSi, ""}},
    };
    const auto res = ComputeMipsFloatPseudoRegClasses(cfg, r4000_cfg, modes);
    ASSERT_TRUE(res.contains(74));
    EXPECT_EQ(res.at(74).pref_class, MipsRegClass::kFpRegs);
    EXPECT_EQ(res.at(74).alt_class, MipsRegClass::kGrRegs);
    EXPECT_FALSE(res.contains(77));
  }

  // Case 2 (loop-weighted `smulsi3_highpart`, `regclass.c:729-735`,
  // `config/mips/mips.md:986-998`): outside loop (`loop_cost = 1` for both),
  // `cost[HI] == cost[GR] == 6` -> `pref = HI_REG` (likely spilled!), `alt = GR_REGS`.
  // Wrapping the store inside `NOTE_INSN_LOOP_BEG`/`END` (`loop_cost = 4`)
  // gives `cost[HI] = 24` vs `cost[GR] = 6` -> `pref = GR_REGS`, `alt = NO_REGS`.
  {
    const std::string k_smul =
        "(parallel[ (set (reg:SI 77) (truncate:SI (lshiftrt:DI (mult:DI "
        "(sign_extend:DI (reg:SI 82)) (sign_extend:DI (reg:SI 96))) (const_int 32)))) "
        "(clobber (scratch:SI)) (clobber (scratch:SI)) ] )";
    const std::string k_store = "(set (mem:SI (symbol_ref:SI (\"__o\"))) (reg:SI 77))";
    const absl::btree_map<int, RegModeInfo> modes = {
        {77, {RtlMachineMode::kSi, ""}},
        {82, {RtlMachineMode::kSi, ""}},
        {96, {RtlMachineMode::kSi, ""}},
    };

    RtlControlFlowGraph flat_cfg;
    flat_cfg.rpo_blocks.resize(1);
    flat_cfg.rpo_blocks[0].id = 0;
    flat_cfg.rpo_blocks[0].AddPatternOnly(k_smul);
    flat_cfg.rpo_blocks[0].AddPatternOnly(k_store);
    const auto flat_res = ComputeMipsFloatPseudoRegClasses(flat_cfg, r4000_cfg, modes);
    ASSERT_TRUE(flat_res.contains(77));
    EXPECT_EQ(flat_res.at(77).pref_class, MipsRegClass::kHiReg);
    EXPECT_EQ(flat_res.at(77).alt_class, MipsRegClass::kGrRegs);
    EXPECT_TRUE(IsMipsRegClassLikelySpilled(flat_res.at(77).pref_class));

    RtlControlFlowGraph looped_cfg;
    looped_cfg.rpo_blocks.resize(1);
    looped_cfg.rpo_blocks[0].id = 0;
    looped_cfg.rpo_blocks[0].AddPatternOnly(k_smul);
    looped_cfg.rpo_blocks[0].AddLoopNote(RtlLoopNoteKind::kLoopBeg);
    looped_cfg.rpo_blocks[0].AddPatternOnly(k_store);
    looped_cfg.rpo_blocks[0].AddLoopNote(RtlLoopNoteKind::kLoopEnd);
    const auto looped_res = ComputeMipsFloatPseudoRegClasses(looped_cfg, r4000_cfg, modes);
    ASSERT_TRUE(looped_res.contains(77));
    EXPECT_EQ(looped_res.at(77).pref_class, MipsRegClass::kGrRegs);
    EXPECT_EQ(looped_res.at(77).alt_class, MipsRegClass::kNoRegs);
    EXPECT_FALSE(IsMipsRegClassLikelySpilled(looped_res.at(77).pref_class));
  }
}

TEST(MipsRegAllocCommonTest, CollectMipsMatchScratchSpecsEarlyclobberAndChildIndex) {
  const MipsTargetConfig cfg32 =
      ExtractMipsTargetConfig(ParseProfileFlags({.optimize_level = 2, .c_flags = {"-O2"}}));

  // `movstrsi_internal` (`config/mips/mips.md:3587-3668`): 4 `"=&d"` scratches
  // at parallel child indices 1..4.
  {
    const auto specs = CollectMipsMatchScratchSpecs(
        MustParsePattern("(parallel[ (set (mem:BLK (reg:SI 4 a0)) (mem:BLK (reg:SI 5 a1))) "
                         "(clobber (scratch:SI)) (clobber (scratch:SI)) (clobber (scratch:SI)) "
                         "(clobber (scratch:SI)) (use (const_int 16)) (use (const_int 4)) (use "
                         "(const_int 0)) ] )"),
        cfg32);
    ASSERT_EQ(specs.size(), 4u);
    for (size_t i = 0; i < 4; ++i) {
      EXPECT_EQ(specs[i].reg_class, MipsRegClass::kGrRegs);
      EXPECT_TRUE(specs[i].earlyclobber);
      EXPECT_EQ(specs[i].parallel_child_idx, i + 1);
    }
  }

  // `ffssi2` (`config/mips/mips.md:1596-1600`): 2 `"=&d"` scratches at indices 1, 2.
  {
    const auto specs = CollectMipsMatchScratchSpecs(
        MustParsePattern("(parallel[ (set (reg:SI 2 v0) (ffs:SI (reg:SI 4 a0))) "
                         "(clobber (scratch:SI)) (clobber (scratch:SI)) ] )"),
        cfg32);
    ASSERT_EQ(specs.size(), 2u);
    EXPECT_TRUE(specs[0].earlyclobber);
    EXPECT_EQ(specs[0].parallel_child_idx, 1u);
    EXPECT_TRUE(specs[1].earlyclobber);
    EXPECT_EQ(specs[1].parallel_child_idx, 2u);
  }

  // `fix_truncdfsi2` (`config/mips/mips.md:2485-2507`): op2 `match_scratch:SI` is
  // `"=d,*d,&d,&d"` (`L2488`: earlyclobber `&d` on `MEM` dest alts 2-3, non-earlyclobber
  // `=d`/`*d` on `REG` dest alts 0-1), while op3 `match_scratch:DF` is `"=f,*X,f,f"` (`L2489`).
  {
    const auto mem_specs = CollectMipsMatchScratchSpecs(
        MustParsePattern("(parallel[ (set (mem:SI (reg:SI 4 a0)) (fix:SI (reg:DF 44 $f12))) "
                         "(clobber (scratch:SI)) (clobber (scratch:DF)) ] )"),
        cfg32);
    ASSERT_EQ(mem_specs.size(), 2u);
    EXPECT_EQ(mem_specs[0].reg_class, MipsRegClass::kGrRegs);
    EXPECT_TRUE(mem_specs[0].earlyclobber);
    EXPECT_EQ(mem_specs[0].parallel_child_idx, 1u);
    EXPECT_EQ(mem_specs[1].reg_class, MipsRegClass::kFpRegs);
    EXPECT_FALSE(mem_specs[1].earlyclobber);
    EXPECT_EQ(mem_specs[1].parallel_child_idx, 2u);

    const auto reg_specs = CollectMipsMatchScratchSpecs(
        MustParsePattern("(parallel[ (set (reg:SI 2 v0) (fix:SI (reg:DF 44 $f12))) "
                         "(clobber (scratch:SI)) (clobber (scratch:DF)) ] )"),
        cfg32);
    ASSERT_EQ(reg_specs.size(), 2u);
    EXPECT_EQ(reg_specs[0].reg_class, MipsRegClass::kGrRegs);
    EXPECT_FALSE(reg_specs[0].earlyclobber);
    EXPECT_EQ(reg_specs[0].parallel_child_idx, 1u);
    EXPECT_EQ(reg_specs[1].reg_class, MipsRegClass::kFpRegs);
    EXPECT_FALSE(reg_specs[1].earlyclobber);
    EXPECT_EQ(reg_specs[1].parallel_child_idx, 2u);
  }

  // Negative: `mulsi3_r4000` (`config/mips/mips.md:860-866`) has 3 non-earlyclobber
  // clobbers (`=h`, `=l`, `=a`).
  {
    const auto mul_specs = CollectMipsMatchScratchSpecs(
        MustParsePattern(
            "(parallel[ (set (reg:SI 2 v0) (mult:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
            "(clobber (scratch:SI)) (clobber (scratch:SI)) (clobber (scratch:SI)) ] )"),
        cfg32);
    ASSERT_EQ(mul_specs.size(), 3u);
    for (const auto& sp : mul_specs) {
      EXPECT_FALSE(sp.earlyclobber);
    }
  }
}

TEST(MipsRegAllocCommonTest, CallFixedRegSetMatchesInitCallerSaveAcrossModes) {
  // Positive (`-mfp32`, `caller_saves = true`): mirrors `caller-save.c:110-204`
  // — odd caller-saved FPRs (`33, 35, ..., 51`) and `HI`/`LO`/`HILO`/`FPSW`
  // (`64..67`) are call-fixed, while even caller-saved FPRs (`32, 34, ..., 50`)
  // and caller-saved GPRs (`2..15, 24, 25`) remain savable.
  MipsTargetConfig fp32_csave;
  fp32_csave.float_64bit = false;
  fp32_csave.caller_saves = true;
  const HardRegSet cf32 = CallFixedRegSet(fp32_csave);
  for (int r = 33; r <= 51; r += 2) {
    EXPECT_TRUE(cf32.TestBit(r)) << "odd -mfp32 FPR " << r;
  }
  for (int r = 32; r <= 50; r += 2) {
    EXPECT_FALSE(cf32.TestBit(r)) << "even -mfp32 FPR " << r;
  }
  for (int r = 64; r <= 67; ++r) {
    EXPECT_TRUE(cf32.TestBit(r)) << "MD/FPSW reg " << r;
  }
  EXPECT_FALSE(cf32.TestBit(2));
  EXPECT_FALSE(cf32.TestBit(8));

  // Negative (`caller_saves = false`): `init_caller_save()` does not run
  // (`toplev.c:2030-2031`), so `call_fixed_reg_set == fixed_reg_set`.
  MipsTargetConfig fp32_no_csave = fp32_csave;
  fp32_no_csave.caller_saves = false;
  EXPECT_EQ(CallFixedRegSet(fp32_no_csave), FixedRegSet(fp32_no_csave));

  // Negative (`-mfp64`, `caller_saves = true`): odd FPRs are directly savable
  // under `-mfp64`, while `HI`/`LO`/`HILO`/`FPSW` remain call-fixed.
  MipsTargetConfig fp64_csave = fp32_csave;
  fp64_csave.float_64bit = true;
  const HardRegSet cf64 = CallFixedRegSet(fp64_csave);
  for (int r = 33; r <= 51; r += 2) {
    EXPECT_FALSE(cf64.TestBit(r)) << "odd -mfp64 FPR " << r;
  }
  for (int r = 64; r <= 67; ++r) {
    EXPECT_TRUE(cf64.TestBit(r)) << "MD/FPSW reg " << r;
  }
}

TEST(MipsRegAllocCommonTest, MatchDupOperandsNotDoubleCountedInReadCounts) {
  const MipsTargetConfig cfg32 =
      ExtractMipsTargetConfig(ParseProfileFlags({.optimize_level = 2, .c_flags = {"-O2"}}));

  // Positive 1 (`regclass.c:839-908`, `config/mips/mips.md:1285-1369`):
  // `divmodsi4` / `udivmodsi4` repeat `(match_dup 1)` and `(match_dup 2)` in
  // the second `SET`, so `r72` and `r73` are each read ONCE (`total_read_count
  // == 1`), preserving `CLASS_LIKELY_SPILLED_P` single-MD detection when `r72`
  // came from a single-MD output (`mulsi3_internal`).
  {
    RtlControlFlowGraph cfg;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (reg:SI 72) (mult:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (reg:SI 6 a2))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (reg:SI 74) (div:SI (reg:SI 72) (reg:SI 73))) "
        "(set (reg:SI 75) (mod:SI (reg:SI 72) (reg:SI 73))) "
        "(clobber (reg:SI 65 lo)) (clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )");
    const MipsCfgRegAllocSummary sum = AnalyzeCfgForMipsRegAlloc(cfg, cfg, cfg32);
    ASSERT_TRUE(sum.pseudo_summaries.contains(72));
    ASSERT_TRUE(sum.pseudo_summaries.contains(73));
    EXPECT_EQ(sum.pseudo_summaries.at(72).total_read_count, 1);
    EXPECT_EQ(sum.pseudo_summaries.at(73).total_read_count, 1);
  }

  // Positive 2 (`config/mips/mips.md:1082-1151`): `madsi` uses `(match_dup 0)`
  // for the accumulator `r76`, so `r76` is not counted as an extra read.
  {
    absl::btree_set<int> used, defs, mem_addr;
    absl::btree_map<int, int> read_counts;
    CollectInsnElementUsesAndDefs(
        MustParsePattern(
            "(parallel[ (set (reg:SI 76) (plus:SI (mult:SI (reg:SI 72) (reg:SI 73)) (reg:SI 76))) "
            "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )"),
        &used, &defs, &read_counts, &mem_addr);
    EXPECT_EQ(read_counts[72], 1);
    EXPECT_EQ(read_counts[73], 1);
    EXPECT_EQ(read_counts[76], 0);
    EXPECT_TRUE(defs.contains(76));
  }

  // Negative: a multi-`SET` `PARALLEL` that is NOT `divmod`/`udivmod` (distinct
  // operators reading `r72` in both arms) counts both reads (`read_counts[72] == 2`).
  {
    absl::btree_set<int> used, defs, mem_addr;
    absl::btree_map<int, int> read_counts;
    CollectInsnElementUsesAndDefs(
        MustParsePattern("(parallel[ (set (reg:SI 74) (plus:SI (reg:SI 72) (reg:SI 73))) "
                         "(set (reg:SI 75) (minus:SI (reg:SI 72) (reg:SI 73))) ] )"),
        &used, &defs, &read_counts, &mem_addr);
    EXPECT_EQ(read_counts[72], 2);
    EXPECT_EQ(read_counts[73], 2);
  }
}

TEST(MipsRegAllocCommonTest, AnalyzeCfgForMipsRegAllocPreParsedMatchesStringParsed) {
  const MipsTargetConfig cfg32 = ExtractMipsTargetConfig(
      ParseProfileFlags({.optimize_level = 2, .c_flags = {"-O2", "-mips2"}}));

  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kLreg;
  cfg.sideband.basic_block_live_at_start[0] = {4, 5, 44, 45};
  cfg.rpo_blocks.resize(1);
  cfg.rpo_blocks[0].id = 0;
  cfg.rpo_blocks[0].AddPatternOnly(
      "(parallel[ (set (reg:SI 72) (mult:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
      "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )");
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg:DF 73) (plus:DF (reg:DF 44 $f12) (reg:DF 44 $f12)))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (reg:SI 72)) (expr_list:REG_DEAD (reg:SI 72) (nil))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:DF 32 $f0) (reg:DF 73)) (expr_list:REG_DEAD (reg:DF 73) (nil))");
  cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();

  const MipsCfgRegAllocSummary from_str = AnalyzeCfgForMipsRegAlloc(cfg, cfg, cfg32);

  std::vector<std::vector<RtlPatternAndNotes>> pre_blocks(1);
  std::vector<std::vector<uint8_t>> pre_valid(1);
  for (const std::string& text : cfg.rpo_blocks[0].instructions) {
    pre_blocks[0].push_back(MustParsePatternAndNotes(text));
    pre_valid[0].push_back(1);
  }
  // Overwrite instruction text in a copy to prove the pre-parsed overload reads
  // `pre_blocks` instead of re-parsing `liveness_cfg.rpo_blocks[b].instructions`.
  RtlControlFlowGraph empty_text_cfg = cfg;
  for (std::string& s : empty_text_cfg.rpo_blocks[0].instructions) {
    s = "(unparseable";
  }
  const MipsCfgRegAllocSummary from_pre =
      AnalyzeCfgForMipsRegAlloc(cfg, empty_text_cfg, cfg32, &pre_blocks, &pre_valid);

  EXPECT_EQ(from_pre.live_at_any_block_start, from_str.live_at_any_block_start);
  EXPECT_EQ(from_pre.pseudo_modes.size(), from_str.pseudo_modes.size());
  for (const auto& [p, info] : from_str.pseudo_modes) {
    ASSERT_TRUE(from_pre.pseudo_modes.contains(p));
    EXPECT_EQ(from_pre.pseudo_modes.at(p).mode, info.mode);
  }
  EXPECT_EQ(from_pre.pseudo_summaries.size(), from_str.pseudo_summaries.size());
  for (const auto& [p, ps] : from_str.pseudo_summaries) {
    ASSERT_TRUE(from_pre.pseudo_summaries.contains(p));
    EXPECT_EQ(from_pre.pseudo_summaries.at(p).total_read_count, ps.total_read_count);
    EXPECT_EQ(from_pre.pseudo_summaries.at(p).total_def_count, ps.total_def_count);
    EXPECT_EQ(from_pre.pseudo_summaries.at(p).blocks_referenced, ps.blocks_referenced);
  }
  EXPECT_EQ(from_pre.float_pseudo_reg_classes, from_str.float_pseudo_reg_classes);
  EXPECT_EQ(from_pre.scratch_hard_regs, from_str.scratch_hard_regs);
  EXPECT_EQ(from_pre.block_insn_clobbers_md, from_str.block_insn_clobbers_md);
}

TEST(MipsRegAllocCommonTest, TryReconstructAlteredGprSubregInBlockPositiveAndNegative) {
  // Mirrors `reload.c:1013-1025`, `final.c:2095-2107`, and `toplev.c:2954-2984`:
  // shared `TryReconstructAlteredGprSubregInBlock` must unify `-O2` `SImode`/
  // `DImode` reconstruction while refusing `-O0` dead-pseudo guessing,
  // standalone `CLOBBER` defs, `frame_pointer_needed`, and ambiguous/clobbered
  // GPR spans.

  // Positive 1 (`-O2`, `SImode` -> `SFmode`): pseudo `72` (`$2 v0`) read
  // without `REG_DEAD` before `site_idx` is reconstructed as
  // `(subreg:SF (reg:SI 72) 0)`.
  {
    const std::vector<RtlPatternAndNotes> insns = {
        MustParsePatternAndNotes("(set (reg:SI 72) (xor:SI (reg:SI 4 a0) (reg:SI 5 a1)))"),
        MustParsePatternAndNotes("(set (mem:SI (symbol_ref:SI (\"g\"))) (reg:SI 72))"),
        MustParsePatternAndNotes("(set (reg:SF 32 $f0) (reg:SF 2 v0))"),
    };
    const absl::flat_hash_map<int, int> reg_renumber = {{72, 2}};
    const std::optional<RtlExpr> got = TryReconstructAlteredGprSubregInBlock(
        insns, /*site_idx=*/2, /*is_write=*/false, reg_renumber, insns[2].pattern.SetSrc(),
        /*opt_level=*/2, /*gp64=*/false, /*fp64=*/false,
        /*frame_pointer_needed=*/false);
    ASSERT_TRUE(got.has_value());
    EXPECT_EQ(got->ToSexprString(), "(subreg:SF (reg:SI 72) 0)");
  }

  // Positive 2 (`!gp64`, `DImode` word 1 -> `SFmode`): `(reg/v:DI 72)` mapped
  // to `$16/$17` reconstructs bare `(reg:SF 17 s1)` as
  // `(subreg:SF (reg/v:DI 72) 1)`.
  {
    const std::vector<RtlPatternAndNotes> insns = {
        MustParsePatternAndNotes("(set (reg/v:DI 72) (mem:DI (reg:SI 4 a0)))"),
        MustParsePatternAndNotes("(set (reg:SF 32 $f0) (reg:SF 17 s1))"),
        MustParsePatternAndNotes("(set (mem:DI (reg:SI 5 a1)) (reg/v:DI 72)) "
                                 "(expr_list:REG_DEAD (reg/v:DI 72) (nil))"),
    };
    const absl::flat_hash_map<int, int> reg_renumber = {{72, 16}};
    const std::optional<RtlExpr> got = TryReconstructAlteredGprSubregInBlock(
        insns, /*site_idx=*/1, /*is_write=*/false, reg_renumber, insns[1].pattern.SetSrc(),
        /*opt_level=*/0, /*gp64=*/false, /*fp64=*/false,
        /*frame_pointer_needed=*/false);
    ASSERT_TRUE(got.has_value());
    EXPECT_EQ(got->ToSexprString(), "(subreg:SF (reg/v:DI 72) 1)");
  }

  // Negative 1 (`-O0` soundness, `toplev.c:2954-2984`): at `opt_level == 0`,
  // `flow_analysis` never runs so `REG_DEAD` notes do not exist. A previously
  // read `SImode` pseudo `72` (`$2 v0`) with NO later use after `site_idx` MUST
  // NOT be inferred live from the absence of `REG_DEAD`.
  {
    const std::vector<RtlPatternAndNotes> insns = {
        MustParsePatternAndNotes("(set (reg:SI 72) (xor:SI (reg:SI 4 a0) (reg:SI 5 a1)))"),
        MustParsePatternAndNotes("(set (mem:SI (symbol_ref:SI (\"g\"))) (reg:SI 72))"),
        MustParsePatternAndNotes("(set (reg:SF 32 $f0) (reg:SF 2 v0))"),
    };
    const absl::flat_hash_map<int, int> reg_renumber = {{72, 2}};
    const std::optional<RtlExpr> got = TryReconstructAlteredGprSubregInBlock(
        insns, /*site_idx=*/2, /*is_write=*/false, reg_renumber, insns[2].pattern.SetSrc(),
        /*opt_level=*/0, /*gp64=*/false, /*fp64=*/false,
        /*frame_pointer_needed=*/false);
    EXPECT_FALSE(got.has_value());
  }

  // Negative 2 (`any_set_write`): a standalone `(clobber (reg:SI 72))` before
  // `site_idx` with no `SET` and no subsequent use MUST NOT treat `72` as live.
  {
    const std::vector<RtlPatternAndNotes> insns = {
        MustParsePatternAndNotes("(clobber (reg:SI 72))"),
        MustParsePatternAndNotes("(set (reg:SF 32 $f0) (reg:SF 16 s0))"),
    };
    const absl::flat_hash_map<int, int> reg_renumber = {{72, 16}};
    const std::optional<RtlExpr> got = TryReconstructAlteredGprSubregInBlock(
        insns, /*site_idx=*/1, /*is_write=*/false, reg_renumber, insns[1].pattern.SetSrc(),
        /*opt_level=*/2, /*gp64=*/false, /*fp64=*/false,
        /*frame_pointer_needed=*/false);
    EXPECT_FALSE(got.has_value());
  }

  // Negative 3 (`frame_pointer_needed = true`): `$30 $fp` is forbidden even if
  // `reg_renumber` maps a pseudo to `30`.
  {
    const std::vector<RtlPatternAndNotes> insns = {
        MustParsePatternAndNotes("(set (reg:SI 72) (const_int 1))"),
        MustParsePatternAndNotes("(set (reg:SF 32 $f0) (reg:SF 30 $fp))"),
        MustParsePatternAndNotes("(set (mem:SI (symbol_ref:SI (\"g\"))) (reg:SI 72)) "
                                 "(expr_list:REG_DEAD (reg:SI 72) (nil))"),
    };
    const absl::flat_hash_map<int, int> reg_renumber = {{72, 30}};
    const std::optional<RtlExpr> got = TryReconstructAlteredGprSubregInBlock(
        insns, /*site_idx=*/1, /*is_write=*/false, reg_renumber, insns[1].pattern.SetSrc(),
        /*opt_level=*/2, /*gp64=*/false, /*fp64=*/false,
        /*frame_pointer_needed=*/true);
    EXPECT_FALSE(got.has_value());
  }

  // Negative 4 (intervening call clobbers call-used GPR `$2 v0`): a call
  // between `(set (reg:SI 72) ...)` and `site_idx` breaks liveness of `$2 v0`.
  {
    const std::vector<RtlPatternAndNotes> insns = {
        MustParsePatternAndNotes("(set (reg:SI 72) (const_int 7))"),
        MustParsePatternAndNotes(
            "(parallel[ (call (mem:SI (symbol_ref:SI (\"fn\"))) (const_int 16)) "
            "(clobber (reg:SI 31 ra)) ] )"),
        MustParsePatternAndNotes("(set (reg:SF 32 $f0) (reg:SF 2 v0))"),
    };
    const absl::flat_hash_map<int, int> reg_renumber = {{72, 2}};
    const std::optional<RtlExpr> got = TryReconstructAlteredGprSubregInBlock(
        insns, /*site_idx=*/2, /*is_write=*/false, reg_renumber, insns[2].pattern.SetSrc(),
        /*opt_level=*/2, /*gp64=*/false, /*fp64=*/false,
        /*frame_pointer_needed=*/false);
    EXPECT_FALSE(got.has_value());
  }
}

TEST(MipsRegAllocCommonTest, TryReconstructAlteredGprSubregAcrossCfgBlocksPositiveAndNegative) {
  // Mirrors `reload.c:1013-1025`, `final.c:2095-2107`, and `toplev.c:2954-2984`:
  // when `all_parsed_blocks` and `rpo_blocks` are supplied,
  // `TryReconstructAlteredGprSubregInBlock` traces def/use liveness across CFG
  // edges (including `-O0` where `REG_DEAD` notes are absent), while rejecting
  // paths killed by an intervening overwrite or call.
  auto make_two_block_cfg = []() {
    std::vector<RtlBasicBlock> rpo(2);
    rpo[0].id = 0;
    rpo[0].successors = {1};
    rpo[1].id = 1;
    rpo[1].predecessors = {0};
    return rpo;
  };

  // Positive 1 (`-O0` cross-block read): `DImode` pseudo `72` (`$16/$17`) is
  // defined in B0, bare `(reg:SF 17 s1)` is read in B1, and `72` is read again
  // after `site_idx` in B1 (or only defined in B0 with no intervening clobber).
  // Without CFG context it cannot be reconstructed; with CFG context it yields
  // `(subreg:SF (reg/v:DI 72) 1)`.
  {
    const std::vector<RtlBasicBlock> rpo = make_two_block_cfg();
    const std::vector<std::vector<RtlPatternAndNotes>> blocks = {
        {
            MustParsePatternAndNotes("(set (reg/v:DI 72) (mem:DI (reg:SI 4 a0)))"),
        },
        {
            MustParsePatternAndNotes("(set (reg:SF 32 $f0) (reg:SF 17 s1))"),
            MustParsePatternAndNotes("(set (mem:SF (symbol_ref:SI (\"sink\"))) (reg:SF 32 $f0))"),
        },
    };
    const absl::flat_hash_map<int, int> reg_renumber = {{72, 16}};
    EXPECT_FALSE(TryReconstructAlteredGprSubregInBlock(
                     blocks[1], /*site_idx=*/0, /*is_write=*/false, reg_renumber,
                     blocks[1][0].pattern.SetSrc(), /*opt_level=*/0, /*gp64=*/false,
                     /*fp64=*/false, /*frame_pointer_needed=*/false)
                     .has_value());
    const std::optional<RtlExpr> got = TryReconstructAlteredGprSubregInBlock(
        blocks[1], /*site_idx=*/0, /*is_write=*/false, reg_renumber, blocks[1][0].pattern.SetSrc(),
        /*opt_level=*/0, /*gp64=*/false, /*fp64=*/false, /*frame_pointer_needed=*/false, &blocks,
        &rpo, /*block_idx=*/1);
    ASSERT_TRUE(got.has_value());
    EXPECT_EQ(got->ToSexprString(), "(subreg:SF (reg/v:DI 72) 1)");
  }

  // Positive 2 (`-O2` cross-block write + forward CFG use): bare write to
  // `(reg:SF 17 s1)` in B0 followed by a read of `(reg/v:DI 72)` in B1
  // reconstructs `(subreg:SF (reg/v:DI 72) 1)`.
  {
    const std::vector<RtlBasicBlock> rpo = make_two_block_cfg();
    const std::vector<std::vector<RtlPatternAndNotes>> blocks = {
        {
            MustParsePatternAndNotes("(set (reg:SF 17 s1) (reg:SF 44 $f12))"),
        },
        {
            MustParsePatternAndNotes("(set (mem:DI (reg:SI 4 a0)) (reg/v:DI 72)) "
                                     "(expr_list:REG_DEAD (reg/v:DI 72) (nil))"),
        },
    };
    const absl::flat_hash_map<int, int> reg_renumber = {{72, 16}};
    const std::optional<RtlExpr> got = TryReconstructAlteredGprSubregInBlock(
        blocks[0], /*site_idx=*/0, /*is_write=*/true, reg_renumber, blocks[0][0].pattern.SetDest(),
        /*opt_level=*/2, /*gp64=*/false, /*fp64=*/false, /*frame_pointer_needed=*/false, &blocks,
        &rpo, /*block_idx=*/0);
    ASSERT_TRUE(got.has_value());
    EXPECT_EQ(got->ToSexprString(), "(subreg:SF (reg/v:DI 72) 1)");
  }

  // Negative 1 (intervening overwrite in predecessor kills GPR slice): B0
  // overwrites `$17` after defining `r72`, so B1's bare `(reg:SF 17 s1)` MUST
  // NOT be attributed to `r72`.
  {
    const std::vector<RtlBasicBlock> rpo = make_two_block_cfg();
    const std::vector<std::vector<RtlPatternAndNotes>> blocks = {
        {
            MustParsePatternAndNotes("(set (reg/v:DI 72) (mem:DI (reg:SI 4 a0)))"),
            MustParsePatternAndNotes("(set (reg:SI 17 s1) (const_int 0))"),
        },
        {
            MustParsePatternAndNotes("(set (reg:SF 32 $f0) (reg:SF 17 s1))"),
        },
    };
    const absl::flat_hash_map<int, int> reg_renumber = {{72, 16}};
    EXPECT_FALSE(TryReconstructAlteredGprSubregInBlock(
                     blocks[1], /*site_idx=*/0, /*is_write=*/false, reg_renumber,
                     blocks[1][0].pattern.SetSrc(), /*opt_level=*/0, /*gp64=*/false,
                     /*fp64=*/false, /*frame_pointer_needed=*/false, &blocks, &rpo,
                     /*block_idx=*/1)
                     .has_value());
  }

  // Negative 2 (intervening call in predecessor clobbers call-used GPR `$2`):
  // `r72` mapped to `$2` defined before a call in B0 is dead across the call
  // and MUST NOT match `(reg:SF 2 v0)` in B1.
  {
    const std::vector<RtlBasicBlock> rpo = make_two_block_cfg();
    const std::vector<std::vector<RtlPatternAndNotes>> blocks = {
        {
            MustParsePatternAndNotes("(set (reg:SI 72) (const_int 5))"),
            MustParsePatternAndNotes(
                "(parallel[ (call (mem:SI (symbol_ref:SI (\"fn\"))) (const_int 16)) "
                "(clobber (reg:SI 31 ra)) ] )"),
        },
        {
            MustParsePatternAndNotes("(set (reg:SF 32 $f0) (reg:SF 2 v0))"),
        },
    };
    const absl::flat_hash_map<int, int> reg_renumber = {{72, 2}};
    EXPECT_FALSE(TryReconstructAlteredGprSubregInBlock(
                     blocks[1], /*site_idx=*/0, /*is_write=*/false, reg_renumber,
                     blocks[1][0].pattern.SetSrc(), /*opt_level=*/2, /*gp64=*/false,
                     /*fp64=*/false, /*frame_pointer_needed=*/false, &blocks, &rpo,
                     /*block_idx=*/1)
                     .has_value());
  }

  // Negative 3 (`outer_nw == gpr_nw` full-width write guard): `SImode` pseudo
  // `r72` (`$16 s0`, `outer_nw == 1`) defined in B0 is live entering B1 at
  // `-O0`, but a full-width `(set (reg:SF 16 s0) ...)` (`gpr_nw == 1 ==
  // outer_nw`) in B1 with no subsequent use of `r72` and no `REG_UNUSED` note
  // MUST NOT be attributed to `r72` solely from `live_from_before`.
  {
    const std::vector<RtlBasicBlock> rpo = make_two_block_cfg();
    const std::vector<std::vector<RtlPatternAndNotes>> blocks = {
        {
            MustParsePatternAndNotes("(set (reg:SI 72) (const_int 11))"),
        },
        {
            MustParsePatternAndNotes("(set (reg:SF 16 s0) (reg:SF 44 $f12))"),
            MustParsePatternAndNotes("(set (mem:SF (symbol_ref:SI (\"sink\"))) (reg:SF 16 s0))"),
        },
    };
    const absl::flat_hash_map<int, int> reg_renumber = {{72, 16}};
    EXPECT_FALSE(TryReconstructAlteredGprSubregInBlock(
                     blocks[1], /*site_idx=*/0, /*is_write=*/true, reg_renumber,
                     blocks[1][0].pattern.SetDest(), /*opt_level=*/0, /*gp64=*/false,
                     /*fp64=*/false, /*frame_pointer_needed=*/false, &blocks, &rpo,
                     /*block_idx=*/1)
                     .has_value());
  }
}

TEST(MipsRegAllocCommonTest, VisitSetPreferenceEdgesPositiveAndNegative) {
  // Mirrors `rtlanal.c:1035-1072` (`note_stores`), `global.c:1317-1349,
  // 1535-1570` (`mark_reg_store` / `set_preference`), and `rtl.def:530, 553`:
  // visits distinct pseudo-to-pseudo pairs across `SET` and `PARALLEL`,
  // stepping into `XEXP(src, 0)` whenever `FirstFormatCharIsExpr(src->op)`
  // (including `MEM`), while rejecting nested `MEM(PLUS)`, hard regs,
  // self-sets, `CLOBBER`, `MEM` dests, and `UNSPEC` (`FirstFormatCharIsExpr ==
  // false`).
  auto collect = [](const std::string& rtl) {
    std::vector<std::pair<int, int>> edges;
    const RtlPatternAndNotes pn = MustParsePatternAndNotes(rtl);
    VisitSetPreferenceEdges(pn.pattern,
                            [&](int dst_p, int src_p) { edges.emplace_back(dst_p, src_p); });
    return edges;
  };

  // Positives: direct copy, binary `XEXP(src, 0)`, direct `MEM(REG)` (`rtl.def:553`),
  // `SUBREG` on `src` and inside `XEXP(src, 0)`, `STRICT_LOW_PART` dest, and `PARALLEL`.
  EXPECT_EQ(collect("(set (reg:SI 75) (reg:SI 72))"), (std::vector<std::pair<int, int>>{{75, 72}}));
  EXPECT_EQ(collect("(set (reg:SI 75) (plus:SI (reg:SI 72) (const_int 1)))"),
            (std::vector<std::pair<int, int>>{{75, 72}}));
  EXPECT_EQ(collect("(set (reg:SI 75) (mem:SI (reg:SI 72)))"),
            (std::vector<std::pair<int, int>>{{75, 72}}));
  EXPECT_EQ(collect("(set (reg:SI 75) (subreg:SI (reg:DI 72) 1))"),
            (std::vector<std::pair<int, int>>{{75, 72}}));
  EXPECT_EQ(collect("(set (reg:SI 75) (plus:SI (subreg:SI (reg:DI 72) 1) (const_int 1)))"),
            (std::vector<std::pair<int, int>>{{75, 72}}));
  EXPECT_EQ(collect("(set (strict_low_part (subreg:HI (reg:SI 75) 0)) (reg:HI 72))"),
            (std::vector<std::pair<int, int>>{{75, 72}}));
  EXPECT_EQ(collect("(parallel[ (set (reg:SI 75) (mem:SI (reg:SI 72))) (clobber (reg:SI 76)) ] )"),
            (std::vector<std::pair<int, int>>{{75, 72}}));

  // Negatives: `MEM(PLUS)` (two levels deep), self-set, hard reg, `UNSPEC`,
  // `MEM` dest, and `CLOBBER`-only.
  EXPECT_TRUE(collect("(set (reg:SI 75) (mem:SI (plus:SI (reg:SI 72) (const_int 4))))").empty());
  EXPECT_TRUE(collect("(set (reg:SI 75) (reg:SI 75))").empty());
  EXPECT_TRUE(collect("(set (reg:SI 75) (reg:SI 4 a0))").empty());
  EXPECT_TRUE(collect("(set (reg:SI 75) (unspec:SI [(reg:SI 72)] 0))").empty());
  EXPECT_TRUE(collect("(set (mem:SI (reg:SI 75)) (reg:SI 72))").empty());
  EXPECT_TRUE(collect("(clobber (reg:SI 75))").empty());
}

}  // namespace
}  // namespace rom_nom_nom::lifter
