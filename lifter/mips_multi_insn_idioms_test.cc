#include "lifter/mips_multi_insn_idioms.h"

#include <string>
#include <vector>

#include "absl/strings/match.h"
#include "core/rtl_cfg.h"
#include "gtest/gtest.h"

namespace rom_nom_nom::lifter {
namespace {

TEST(MipsMultiInsnIdiomsTest, RestoreStage0DbrNoConflictExtendAndMuldi3AndGp64Negative) {
  // 1. Positive Stage-0 `.12.dbr` tail delay-slot folding: `extendsidi2` into `$v0/$v1`
  //    whose `DImode` store consumer has its second half sitting inside a trailing
  //    `(sequence [(jump_insn ...) (insn ...)])` delay slot.
  auto make_dbr_cfg = []() {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].instructions = {
        "(set (reg:SI 3 v1) (reg:SI 4 a0))",
        "(set (reg:SI 2 v0) (ashiftrt:SI (reg:SI 4 a0) (const_int 31)))",
        "(set (mem:SI (reg:SI 6 a2)) (reg:SI 2 v0))",
        "(sequence[ (jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
        "(insn (set (mem:SI (plus:SI (reg:SI 6 a2) (const_int 4))) (reg:SI 3 v1))) ] )",
    };
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    return cfg;
  };
  {
    RtlControlFlowGraph cfg = make_dbr_cfg();
    RestoreStage0DbrNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false,
                                             /*runs_sched2=*/false);
    EXPECT_TRUE(absl::StrContains(cfg.FormatSummary(), "(clobber (reg:DI 2 v0))"))
        << cfg.FormatSummary();
  }
  // Negative (`-mgp64`): `RestoreStage0DbrNoConflictExtendClobbers` is a no-op under `gp64 = true`.
  {
    RtlControlFlowGraph cfg = make_dbr_cfg();
    const std::vector<std::string> orig = cfg.rpo_blocks[0].instructions;
    RestoreStage0DbrNoConflictExtendClobbers(&cfg, /*gp64=*/true, /*fp64=*/false,
                                             /*runs_sched2=*/false);
    EXPECT_EQ(cfg.rpo_blocks[0].instructions, orig);
  }

  // 2. Positive + negative `muldi3` 3-multiply `SUBREG` operand restoration via
  //    `RestoreStage0DbrNoConflictExtendClobbers`.
  RtlControlFlowGraph mul_cfg;
  mul_cfg.pass = RtlPassKind::kDbr;
  mul_cfg.rpo_blocks.resize(1);
  mul_cfg.rpo_blocks[0].id = 0;
  mul_cfg.rpo_blocks[0].instructions = {
      "(parallel[ (set (reg:DI 64 hi) (mult:DI (zero_extend:DI (reg:SI 23 s7)) "
      "(zero_extend:DI (reg:SI 3 v1)))) (clobber (reg:SI 66 accum)) ] )",
      "(parallel[ (set (reg:SI 4 a0) (mult:SI (reg:SI 23 s7) (reg:SI 2 v0))) "
      "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] )",
      "(parallel[ (set (reg:SI 2 v0) (mult:SI (reg:SI 3 v1) (reg:SI 22 s6))) "
      "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] ) "
      "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
      "(use (reg/i:SI 2 v0))",
  };
  mul_cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
  RestoreStage0DbrNoConflictExtendClobbers(&mul_cfg, /*gp64=*/false, /*fp64=*/false,
                                           /*runs_sched2=*/false);
  EXPECT_TRUE(
      absl::StrContains(mul_cfg.rpo_blocks[0].instructions[1], "(subreg:SI (reg:DI 2 v0) 0)"))
      << mul_cfg.FormatSummary();
  EXPECT_TRUE(absl::StrContains(mul_cfg.rpo_blocks[0].instructions[2], "REG_DEAD (reg:DI 2 v0)"))
      << mul_cfg.FormatSummary();
}

}  // namespace
}  // namespace rom_nom_nom::lifter
