#include "lifter/sched_model.h"

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "core/compiler_flags.h"
#include "core/round_trip_test_cases.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "gcc_harness/function_hooks.h"
#include "gcc_harness/gcc_context.h"
#include "gcc_harness/shared_corpus_trace_loader.h"
#include "gtest/gtest.h"
#include "lifter/rtl_liveness.h"

extern "C" {
extern int rtx_equal_function_value_matters;  // NOLINT(readability-identifier-naming)
}

namespace rom_nom_nom::lifter::sched_model {
namespace {

using ::rom_nom_nom::gcc_harness::FunctionCompilationTrace;
using ::rom_nom_nom::gcc_harness::FunctionHooks;
using ::rom_nom_nom::gcc_harness::GccContext;
using ::rom_nom_nom::gcc_harness::SubfunctionBoundarySnapshot;
using ::rom_nom_nom::gcc_harness::SubfunctionId;

Insn MakeInsn(std::string_view sexpr, int luid, Insn::Kind kind = Insn::Kind::kInsn,
              std::vector<std::string_view> call_fusage_strs = {}, bool setjmp_follows = false,
              std::vector<RtlLoopNoteKind> leading_loop_notes = {}) {
  Insn insn;
  auto parsed = ParsePatternAndNotes(sexpr);
  EXPECT_TRUE(parsed.ok()) << sexpr;
  if (parsed.ok()) {
    insn.pn = std::move(*parsed);
  }
  for (std::string_view fu : call_fusage_strs) {
    auto fe = RtlExpr::Parse(fu);
    EXPECT_TRUE(fe.ok()) << fu;
    if (fe.ok()) {
      insn.pn.has_explicit_call_fusage = true;
      insn.pn.call_fusage.push_back(std::move(*fe));
    }
  }
  insn.luid = luid;
  insn.kind = kind;
  insn.setjmp_follows = setjmp_follows;
  insn.leading_loop_notes = std::move(leading_loop_notes);
  return insn;
}

RtlExpr MustParse(std::string_view sexpr) {
  auto res = RtlExpr::Parse(sexpr);
  EXPECT_TRUE(res.ok()) << sexpr;
  return res.ok() ? std::move(*res) : RtlExpr{};
}

RtlPatternAndNotes MustParsePn(std::string_view sexpr) {
  auto res = ParsePatternAndNotes(sexpr);
  EXPECT_TRUE(res.ok()) << sexpr;
  return res.ok() ? std::move(*res) : RtlPatternAndNotes{};
}

const Link* FindDepLink(const DepGraph& g, int insn_idx, int target_idx) {
  for (const Link& l : g.log_links[static_cast<size_t>(insn_idx)]) {
    if (l.target == target_idx) {
      return &l;
    }
  }
  return nullptr;
}

TEST(SchedModelTest, MachineModelProfileUnitsAndBlockageRange) {
  // 1. Default CPU resolution (`tm.h:7` -> `config/mips/gnu.h` leaves
  //    `MIPS_ISA_DEFAULT` undefined, so `config/mips/mips.c:3160-3204` defaults
  //    to `mips_isa = 1`, `PROCESSOR_R3000`).
  const MachineModel default_o2 =
      MachineModel::FromProfile({.optimize_level = 2, .c_flags = {"-O2"}});
  EXPECT_EQ(default_o2.Cpu(), MipsCpu::kR3000);
  EXPECT_EQ(default_o2.MipsIsa(), 1);
  EXPECT_FALSE(default_o2.Target64Bit());
  EXPECT_FALSE(default_o2.TargetFloat64());

  const MachineModel r4000 =
      MachineModel::FromProfile({.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}});
  EXPECT_EQ(r4000.Cpu(), MipsCpu::kR4000);
  EXPECT_EQ(r4000.MipsIsa(), 2);
  EXPECT_FALSE(r4000.Target64Bit());
  EXPECT_FALSE(r4000.TargetFloat64());

  const MachineModel mips3_default =
      MachineModel::FromProfile({.optimize_level = 2, .c_flags = {"-O2", "-mips3"}});
  EXPECT_EQ(mips3_default.Cpu(), MipsCpu::kR4000);
  EXPECT_EQ(mips3_default.MipsIsa(), 3);
  EXPECT_TRUE(mips3_default.Target64Bit());
  EXPECT_TRUE(mips3_default.TargetFloat64());

  const MachineModel r3000 =
      MachineModel::FromProfile({.optimize_level = 2, .c_flags = {"-O2", "-mips1"}});
  EXPECT_EQ(r3000.Cpu(), MipsCpu::kR3000);
  EXPECT_EQ(r3000.MipsIsa(), 1);

  const MachineModel r6000 =
      MachineModel::FromProfile({.optimize_level = 2, .c_flags = {"-O2", "-mips2"}});
  EXPECT_EQ(r6000.Cpu(), MipsCpu::kR6000);

  const MachineModel r4650 =
      MachineModel::FromProfile({.optimize_level = 2, .c_flags = {"-O2", "-m4650"}});
  EXPECT_EQ(r4650.Cpu(), MipsCpu::kR4650);

  // 2. Exact `mips.md` `"type"` and `IsRecognized` classification.
  EXPECT_FALSE(r4000.IsRecognized(MustParsePn("(use (reg/i:SI 2 v0))")));
  EXPECT_FALSE(r4000.IsRecognized(MustParsePn("(clobber (reg:SI 72))")));
  EXPECT_FALSE(r4000.IsRecognized(MustParsePn("(asm_input (\"nop\"))")));
  EXPECT_FALSE(r4000.IsRecognized(
      MustParsePn("(set (reg:SI 72) (asm_operands:SI (\"nop\") (\"=r\") 0[ ] [ ] (\"t.c\") 1))")));

  EXPECT_EQ(r4000.TypeOf(MustParsePn("(set (reg:SF 72) (const_double:SF (const_int 0) 0 0))"),
                         Phase::kSched1),
            InsnType::kXfer);
  EXPECT_EQ(r4000.TypeOf(MustParsePn("(set (reg:DF 72) (const_double:DF (const_int 0) 0 0))"),
                         Phase::kSched1),
            InsnType::kLoad);
  EXPECT_EQ(r4000.TypeOf(MustParsePn("(set (reg:SF 4 a0) (reg:SF 72))"), Phase::kSched1),
            InsnType::kXfer);
  EXPECT_EQ(r4000.TypeOf(MustParsePn("(set (reg:SF 72) (reg:SF 73))"), Phase::kSched1),
            InsnType::kMove);
  EXPECT_EQ(r4000.TypeOf(MustParsePn("(set (reg:SI 72) (reg:SI 65 lo))"), Phase::kSched1),
            InsnType::kHilo);
  EXPECT_EQ(r4000.TypeOf(MustParsePn("(set (reg:SI 72) (reg:SI 67 $fcr31))"), Phase::kSched1),
            InsnType::kXfer);
  EXPECT_EQ(r4000.TypeOf(MustParsePn("(set (reg:SI 72) (zero_extend:SI (mem:QI (reg:SI 4 a0))))"),
                         Phase::kSched1),
            InsnType::kLoad);
  EXPECT_EQ(r4000.TypeOf(MustParsePn("(set (reg:SF 72) (float:SF (reg:SI 73)))"), Phase::kSched1),
            InsnType::kFcvt);
  EXPECT_EQ(r4000.ResultReadyCost(MustParsePn("(set (reg:SF 72) (float:SF (reg:SI 73)))"),
                                  Phase::kSched1),
            1);
  EXPECT_EQ(
      r4000.TypeOf(MustParsePn("(parallel[ (set (mem:BLK (reg:SI 4 a0)) (mem:BLK (reg:SI 5 a1))) "
                               "(use (const_int 2)) ] )"),
                   Phase::kSched1),
      InsnType::kStore);

  // 3. Exact `blockage_range` (`insn-attrtab.c:1249-2055`) & `Blockage(E, C)`
  // (`genattrtab.c:1986`).
  const UnitUse load_r4k = r4000.UnitOf(InsnType::kLoad, RtlMachineMode::kSi);
  const UnitUse load_r3k = r3000.UnitOf(InsnType::kLoad, RtlMachineMode::kSi);
  const UnitUse store_u = r4000.UnitOf(InsnType::kStore, RtlMachineMode::kSi);
  const UnitUse xfer_u = r4000.UnitOf(InsnType::kXfer, RtlMachineMode::kSf);
  EXPECT_EQ(load_r4k.ready, 3);
  EXPECT_EQ(load_r4k.min_blockage, 1);
  EXPECT_EQ(load_r4k.max_blockage, 1);  // `memory_unit_blockage_range`: ready==3 -> `[1,1]`!
  EXPECT_EQ(load_r3k.ready, 2);
  EXPECT_EQ(load_r3k.max_blockage, 2);
  EXPECT_EQ(store_u.min_blockage, 1);
  EXPECT_EQ(store_u.max_blockage, 3);
  EXPECT_EQ(xfer_u.max_blockage, 2);
  EXPECT_EQ(r4000.Blockage(load_r4k, store_u), 3);
  EXPECT_EQ(r4000.Blockage(load_r4k, xfer_u), 2);
  EXPECT_EQ(r4000.Blockage(load_r4k, load_r4k), 1);

  const UnitUse hilo_u = r4000.UnitOf(InsnType::kHilo, RtlMachineMode::kSi);
  EXPECT_EQ(hilo_u.min_blockage, 3);
  EXPECT_EQ(hilo_u.max_blockage, 69);
  EXPECT_EQ(r4000.UnitOf(InsnType::kFadd, RtlMachineMode::kSf).max_blockage, 4);
  EXPECT_EQ(r4000.UnitOf(InsnType::kFmul, RtlMachineMode::kSf).min_blockage, 4);
  EXPECT_EQ(r4000.UnitOf(InsnType::kFmul, RtlMachineMode::kSf).max_blockage, 8);
  EXPECT_EQ(r4000.UnitOf(InsnType::kFdiv, RtlMachineMode::kDf).min_blockage, 12);
  EXPECT_EQ(r4000.UnitOf(InsnType::kFdiv, RtlMachineMode::kDf).max_blockage, 112);

  // 4. Complete MIPS `CALL_USED_REGISTERS` (`mips.h:1203-1210`).
  for (int r : {0, 1, 2, 15, 24, 25, 26, 27, 28, 29, 31, 32, 51, 64, 65, 66, 67}) {
    EXPECT_TRUE(r4000.CallUsed(r)) << "reg " << r;
  }
  for (int r : {16, 23, 30, 52, 63, 68}) {
    EXPECT_FALSE(r4000.CallUsed(r)) << "reg " << r;
  }
}
TEST(SchedModelTest, AliasAnalysisMirrorsSchedCAndRtlanalC) {
  RegFacts facts;
  // 1. `rtx_varies_p` (`rtlanal.c:76-116`): `$sp` IS varying; `$fp` & `argp` are NOT;
  //    `$zero` IS varying; `LO_SUM` inspects operand 1 only.
  EXPECT_TRUE(RtxVariesP(MustParse("(reg:SI 29 sp)"), facts, Phase::kSched1));
  EXPECT_FALSE(RtxVariesP(MustParse("(reg:SI 30 fp)"), facts, Phase::kSched1));
  EXPECT_FALSE(RtxVariesP(MustParse("(reg:SI 0 argp)"), facts, Phase::kSched1));
  EXPECT_TRUE(RtxVariesP(MustParse("(reg:SI 0 $0)"), facts, Phase::kSched1));
  EXPECT_FALSE(RtxVariesP(MustParse("(lo_sum:SI (reg:SI 72) (symbol_ref:SI (\"g\")))"), facts,
                          Phase::kSched1));
  EXPECT_TRUE(RtxAddrVariesP(MustParse("(mem:BLK (reg:SI 30 fp))"), facts, Phase::kSched1));

  // 2. `memrefs_conflict_p` exact sign on swap (`sched.c:636-643`):
  //    Comparing `x = (plus (reg 29 sp) 4)` (size 4) vs `y = (reg 29 sp)` (size 4) with `c = 0`:
  //    Step 1 strips `+4` from `x` -> `c = -4`, `x = sp`, `y = sp` -> `ysize + c = 0` -> no
  //    conflict. Comparing `x = (plus (reg 29 sp) 8)` vs `y = (plus (reg 29 sp) 4)` with `c = 0` ->
  //    no conflict.
  EXPECT_FALSE(MemrefsConflictP(4, MustParse("(plus:SI (reg:SI 29 sp) (const_int 4))"), 4,
                                MustParse("(reg:SI 29 sp)"), 0, facts, Phase::kSched2));
  //    Crucial swap-without-negating-`c` test: `x = (plus sp 4)` (not bare `sp`) vs `y = sp`
  //    with `c = 4` -> swaps `(x, y)` leaving `c = 4` unchanged -> `y = (plus sp 4)` adds `+4` ->
  //    `c = 8` -> false! Whereas negating `c` would give `-4 + 4 = 0` -> true!
  EXPECT_FALSE(MemrefsConflictP(4, MustParse("(plus:SI (reg:SI 29 sp) (const_int 4))"), 4,
                                MustParse("(reg:SI 29 sp)"), 4, facts, Phase::kSched2));

  // 3. No "distinct stack bases => no conflict" rule (`sched.c:645-669`): `$sp` vs `$fp` returns
  // true!
  EXPECT_TRUE(MemrefsConflictP(4, MustParse("(reg:SI 29 sp)"), 4, MustParse("(reg:SI 30 fp)"), 0,
                               facts, Phase::kSched2));
  //    Stack base vs static `SYMBOL_REF` returns false (`sched.c:650-651`).
  EXPECT_FALSE(MemrefsConflictP(4, MustParse("(reg:SI 29 sp)"), 4,
                                MustParse("(symbol_ref:SI (\"g_val\"))"), 0, facts,
                                Phase::kSched2));

  // 4. `MULT` scaling (`sched.c:727-750`): `(mult r72 4)` vs `(mult (plus r72 1) 4)` size 4 -> no
  // conflict!
  EXPECT_FALSE(
      MemrefsConflictP(4, MustParse("(mult:SI (reg:SI 72) (const_int 4))"), 4,
                       MustParse("(mult:SI (plus:SI (reg:SI 72) (const_int 1)) (const_int 4))"), 0,
                       facts, Phase::kSched1));

  // 5. Commutative `rtx_equal_for_memref_p` (`sched.c:487-491`).
  EXPECT_TRUE(RtxEqualForMemrefP(MustParse("(plus:SI (reg:SI 72) (reg:SI 73))"),
                                 MustParse("(plus:SI (reg:SI 73) (reg:SI 72))"), facts));

  // 6. `CONST` unwrapping (`sched.c:753-774`): two non-overlapping offsets of the same symbol.
  EXPECT_FALSE(
      MemrefsConflictP(4, MustParse("(const:SI (plus:SI (symbol_ref:SI (\"arr\")) (const_int 4)))"),
                       4, MustParse("(symbol_ref:SI (\"arr\"))"), 0, facts, Phase::kSched1));

  // 7. `ReadDependence` / `TrueDependence` / `AntiDependence`: volatile & unchanging flags.
  EXPECT_TRUE(
      ReadDependence(MustParse("(mem/v:SI (reg:SI 4 a0))"), MustParse("(mem/v:SI (reg:SI 5 a1))")));
  EXPECT_FALSE(
      ReadDependence(MustParse("(mem/v:SI (reg:SI 4 a0))"), MustParse("(mem:SI (reg:SI 5 a1))")));
  EXPECT_FALSE(TrueDependence(MustParse("(mem:SI (reg:SI 4 a0))"),
                              MustParse("(mem/u:SI (reg:SI 5 a1))"), facts, Phase::kSched1));
  EXPECT_FALSE(AntiDependence(MustParse("(mem/u:SI (reg:SI 4 a0))"),
                              MustParse("(mem:SI (reg:SI 5 a1))"), facts, Phase::kSched1));
}
TEST(SchedModelTest, AnalyzeDependenceGraphEdgeCases) {
  const MachineModel mm = MachineModel::FromProfile({.optimize_level = 2, .c_flags = {"-O2"}});
  RegFacts facts;
  facts.max_reg_num = 80;
  facts.reg_n_calls_crossed[72] = 0;  // Must not cross call (`sched_before_next_call`).
  facts.reg_n_calls_crossed[73] = 1;  // Already crosses call.

  // 1. `sched.c:1704` bug + `$sp` call anti-dep + `CALL_INSN_FUNCTION_USAGE` TRUE upgrade +
  //    `sched_before_next_call` + `SCHED_GROUP_P` (`USE` before `CALL`).
  std::vector<Insn> blk;
  blk.push_back(
      MakeInsn("(set (reg:SI 4 a0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))", 0));
  blk.push_back(MakeInsn("(set (reg:SI 74) (plus:SI (reg:SI 72) (const_int 1)))", 1));
  blk.push_back(MakeInsn("(use (reg:SI 4 a0))", 2));
  blk.push_back(MakeInsn("(call (mem:SI (symbol_ref:SI (\"foo\"))) (const_int 16))", 3,
                         Insn::Kind::kCall, {"(use (reg:SI 4 a0))"}));
  blk.push_back(MakeInsn("(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (const_int 1)))", 4));
  blk.push_back(MakeInsn("(set (reg:SF 52 $f20) (plus:SF (reg:SF 52 $f20) (reg:SF 54 $f22)))", 5));

  const DepGraph g = Analyze(blk, facts, mm, Phase::kSched2);
  // `CALL_INSN_FUNCTION_USAGE` `(use (reg:SI 4 a0))` upgrades call -> insn 0 from ANTI to TRUE!
  const Link* call_to_arg = FindDepLink(g, 3, 0);
  ASSERT_NE(call_to_arg, nullptr);
  EXPECT_EQ(call_to_arg->kind, DepKind::kTrue);
  // `sched_before_next_call` links call -> insn 1 (reads pseudo 72 with 0 calls crossed).
  const Link* call_to_p72 = FindDepLink(g, 3, 1);
  ASSERT_NE(call_to_p72, nullptr);
  EXPECT_EQ(call_to_p72->kind, DepKind::kAnti);
  // `SCHED_GROUP_P` set on call (preceded by `(use (reg:SI 4 a0))`).
  EXPECT_TRUE(g.sched_group_p[3]);
  // Exact `sched.c:1704` bug: BOTH callee-saved GPR `$16` AND callee-saved FPR `$f20` depend on
  // call!
  const Link* s0_to_call = FindDepLink(g, 4, 3);
  ASSERT_NE(s0_to_call, nullptr);
  EXPECT_EQ(s0_to_call->kind, DepKind::kAnti);
  const Link* f20_to_call = FindDepLink(g, 5, 3);
  ASSERT_NE(f20_to_call, nullptr);
  EXPECT_EQ(f20_to_call->kind, DepKind::kAnti);

  // 2. `SETJMP` call adds TRUE dep (`0`) on `reg_last_sets` for pseudos (`sched.c:2211`).
  std::vector<Insn> setjmp_blk;
  setjmp_blk.push_back(MakeInsn("(set (reg:SI 73) (const_int 7))", 0));
  setjmp_blk.push_back(MakeInsn("(call (mem:SI (symbol_ref:SI (\"setjmp\"))) (const_int 16))", 1,
                                Insn::Kind::kCall, {}, /*setjmp_follows=*/true));
  const DepGraph sj = Analyze(setjmp_blk, facts, mm, Phase::kSched1);
  const Link* sj_dep = FindDepLink(sj, 1, 0);
  ASSERT_NE(sj_dep, nullptr);
  EXPECT_EQ(sj_dep->kind, DepKind::kTrue);

  // 3. `pending_lists_length > 32` flush (`sched.c:1740`): 33 non-overlapping stack reads followed
  //    by a non-overlapping stack write flushes all 33 reads via `REG_DEP_ANTI`.
  std::vector<Insn> flush_blk;
  for (int k = 0; k < 33; ++k) {
    flush_blk.push_back(MakeInsn("(set (reg:SI 75) (mem:SI (plus:SI (reg:SI 29 sp) (const_int " +
                                     std::to_string(k * 4) + "))))",
                                 k));
  }
  flush_blk.push_back(
      MakeInsn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 200))) (reg:SI 4 a0))", 33));
  const DepGraph fg = Analyze(flush_blk, facts, mm, Phase::kSched2);
  // Without flush, offset 200 does not alias offsets 0..128; WITH `> 32` flush, all 33 link to 33!
  EXPECT_NE(FindDepLink(fg, 33, 0), nullptr);
  EXPECT_NE(FindDepLink(fg, 33, 32), nullptr);
}
TEST(SchedModelTest, ScheduleTracesTwoLoadsBirthingAndImuldivHazard) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2"}};
  // 1. Two-loads + ALU trace matches real GCC `FunctionHooks::RunScheduleInsns` bit-for-bit
  //    (including `birthing_insn_p`, `attach_deaths`, `reg_live_length`, and negative `-1`).
  RtlControlFlowGraph combine_cfg;
  combine_cfg.pass = RtlPassKind::kCombine;
  combine_cfg.rpo_blocks.resize(1);
  combine_cfg.rpo_blocks[0].id = 0;
  combine_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 74) (plus:SI (reg:SI 29 sp) (const_int 16)))");
  combine_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (mem:SI (reg:SI 4 a0)))");
  combine_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 73) (plus:SI (reg:SI 72) (const_int 1))) "
      "(expr_list:REG_DEAD (reg:SI 72) (nil))");
  combine_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 73) (reg:SI 74))) "
      "(expr_list:REG_DEAD (reg:SI 73) (expr_list:REG_DEAD (reg:SI 74) (nil)))");
  combine_cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
  combine_cfg.sideband.basic_block_live_at_start[0] = {4, 29};
  combine_cfg.sideband.reg_live_length[72] = 2;
  combine_cfg.sideband.reg_live_length[73] = -1;
  combine_cfg.sideband.reg_live_length[74] = 4;

  const RtlControlFlowGraph model_sched = RunScheduleInsns(combine_cfg, o2, Phase::kSched1);

  GccContext ctx;
  FunctionHooks hooks(&ctx);
  ctx.BeginFunction("sched_model_trace");
  hooks.ApplyCompilationProfile(o2);
  ctx.MaterializeFromCfg(combine_cfg);
  hooks.RunScheduleInsns();
  const RtlControlFlowGraph gcc_sched = ctx.DematerializeToCfg(ctx.GetInsns(), RtlPassKind::kSched);

  EXPECT_TRUE(model_sched.CompareAgainst(gcc_sched).MatchesExactly())
      << model_sched.CompareAgainst(gcc_sched).mismatch_detail << "\nmodel:\n"
      << model_sched.FormatSummary() << "\ngcc:\n"
      << gcc_sched.FormatSummary();
  EXPECT_EQ(model_sched.sideband.reg_live_length.at(72), 3);
  EXPECT_EQ(model_sched.sideband.reg_live_length.at(73), -1);  // Preserved (`sched.c:4946`).
  EXPECT_EQ(model_sched.sideband.reg_live_length.at(74), 3);
}
TEST(SchedModelTest, DeletesNonFinalNoopMovesPostReloadAndPreservesBlockEndNoop) {
  RtlControlFlowGraph pre;
  pre.pass = RtlPassKind::kGreg;
  pre.sideband.max_regno = 72;
  RtlBasicBlock blk;
  blk.instructions = {
      "(set (reg/v:SI 4 a0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
      "(set (reg/i:SI 2 v0) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
      "(set (reg:SI 3 v1) (plus:SI (reg/v:SI 4 a0) (const_int 1)))",
      "(set (reg/v:SI 5 a1) (reg:SI 5 a1))",  // Final real insn: preserved (`sched.c:4806`).
  };
  blk.SyncRtlInsnsFromInstructions();
  pre.rpo_blocks.push_back(std::move(blk));

  const CompilationProfile profile = {2, {}, {}};
  const RtlControlFlowGraph post = RunScheduleInsns(pre, profile, Phase::kSched2);
  ASSERT_EQ(post.rpo_blocks.size(), 1U);
  ASSERT_EQ(post.rpo_blocks[0].instructions.size(), 2U);
  EXPECT_EQ(post.rpo_blocks[0].instructions[0],
            "(set (reg:SI 3 v1) (plus:SI (reg/v:SI 4 a0) (const_int 1)))");
  EXPECT_EQ(post.rpo_blocks[0].instructions[1], "(set (reg/v:SI 5 a1) (reg:SI 5 a1))");
}
TEST(SchedModelTest, ClassifiesMulHighpartAsImulWithImuldivBlockage) {
  const CompilationProfile r4000_profile = {2, {"-O2", "-mips2", "-mcpu=r4000"}, {}};
  const MachineModel mm = MachineModel::FromProfile(r4000_profile);
  auto parsed = ParsePatternAndNotes(
      "(parallel[ (set (reg:SI 64 hi) (truncate:SI (lshiftrt:DI (mult:DI (zero_extend:DI (reg:SI 2 "
      "v0)) (zero_extend:DI (reg:SI 3 v1))) (const_int 32)))) (clobber (reg:SI 65 lo)) (clobber "
      "(reg:SI 66 accum)) ] )");
  ASSERT_TRUE(parsed.ok());
  EXPECT_EQ(mm.TypeOf(*parsed, Phase::kSched2), InsnType::kImul);
  EXPECT_EQ(mm.ResultReadyCost(*parsed, Phase::kSched2), 10);
  const UnitUse u = mm.UnitOf(mm.TypeOf(*parsed, Phase::kSched2), mm.AttrModeOf(*parsed));
  EXPECT_EQ(u.unit, 1);  // `imuldiv` unit
  EXPECT_EQ(u.min_blockage, 3);
  EXPECT_EQ(u.max_blockage, 69);

  const MachineModel r3000 = MachineModel::FromProfile({2, {"-O2"}, {}});
  EXPECT_EQ(r3000.ResultReadyCost(*parsed, Phase::kSched2), 12);
  const UnitUse u_r3k =
      r3000.UnitOf(r3000.TypeOf(*parsed, Phase::kSched2), r3000.AttrModeOf(*parsed));
  EXPECT_EQ(u_r3k.unit, 1);
  EXPECT_EQ(u_r3k.ready, 12);
  EXPECT_EQ(u_r3k.issue, 12);
  EXPECT_EQ(u_r3k.max_blockage, 69);
}
TEST(SchedModelTest, StopsBlock0ParamPinningAtCombineNarrowArgCopyAndOmitsCallRegNotes) {
  RtlControlFlowGraph pre;
  pre.pass = RtlPassKind::kCombine;
  pre.sideband.max_regno = 77;
  RtlBasicBlock b0;
  b0.successors = {1};
  b0.instructions = {
      "(set (reg/v:SI 72) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
      "(set (reg/v:HI 74) (reg:HI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
      "(set (reg:SI 75) (const_int 0))",
      "(set (reg:SI 4 a0) (reg/v:SI 72))",
      "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 16)) "
      "(clobber (reg:SI 31 ra)) ] )",
  };
  b0.SyncRtlInsnsFromInstructions();
  b0.rtl_insns[4].has_explicit_call_fusage = true;
  b0.rtl_insns[4].call_fusage = {MustParse("(use (reg:SI 4 a0))")};

  RtlBasicBlock b1;
  b1.instructions = {
      "(set (reg:SI 75) (plus:SI (reg:SI 75) (zero_extend:SI (reg/v:HI 74))))",
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 75) (reg/v:SI 72)))",
      "(use (reg/i:SI 2 v0))",
  };
  b1.SyncRtlInsnsFromInstructions();
  pre.rpo_blocks = {std::move(b0), std::move(b1)};

  const CompilationProfile profile = {2, {}, {}};
  const RtlControlFlowGraph post = RunScheduleInsns(pre, profile, Phase::kSched1);
  ASSERT_EQ(post.rpo_blocks.size(), 2U);
  // Narrow `HI` arg copy `[1]` was NOT pinned: it passed through `UpdateLife` (refreshing
  // `REG_DEAD` mode from `SI` to `HI`), and `CALL_INSN` omits `REG_NOTES` in serialized text.
  bool saw_hi_dead = false;
  bool saw_call_without_notes = false;
  for (const std::string& insn : post.rpo_blocks[0].instructions) {
    if (insn.find("(set (reg/v:HI 74) (reg:HI 5 a1))") != std::string::npos) {
      saw_hi_dead = (insn.find("(expr_list:REG_DEAD (reg:HI 5 a1) (nil))") != std::string::npos);
    }
    if (insn.find("(call (mem:SI") != std::string::npos) {
      saw_call_without_notes = (insn.find("expr_list:") == std::string::npos);
    }
  }
  EXPECT_TRUE(saw_hi_dead) << post.FormatSummary();
  EXPECT_TRUE(saw_call_without_notes) << post.FormatSummary();
}
TEST(SchedModelTest, SwapSortStalenessPreservesStaleRelativeOrderAndInvertsCleanly) {
  // Construct a block where initial `qsort` sorts `{4, 3, 1, 0}`, then scheduling `4`
  // releases a single newly ready insn `2` (`new_ready - old_ready == 1`, `sched.c:2374`),
  // triggering `swap_sort` instead of `qsort` on `{3, 1, 0, 2}` -> `{3, 2, 1, 0}`:
  // - `0`: arith `$v0 = a0 + 1` (tail, priority 1)
  // - `1`: arith `$v1 = a1 + 2` (tail, priority 1)
  // - `2`: arith `$t0 = a2 + 3` (consumed by `4`, cost 1)
  // - `3`: arith `$t1 = a3 + 4` (tail, priority 1)
  // - `4`: arith `$t2 = t0 + 5` (tail, priority 2)
  const CompilationProfile profile = {2, {}, {}};
  const MachineModel mm = MachineModel::FromProfile(profile);
  std::vector<Insn> pre = {
      MakeInsn("(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1)))", 0),
      MakeInsn("(set (reg:SI 3 v1) (plus:SI (reg:SI 5 a1) (const_int 2)))", 1),
      MakeInsn("(set (reg:SI 8 t0) (plus:SI (reg:SI 6 a2) (const_int 3)))", 2),
      MakeInsn("(set (reg:SI 9 t1) (plus:SI (reg:SI 7 a3) (const_int 4)))", 3),
      MakeInsn("(set (reg:SI 10 t2) (plus:SI (reg:SI 8 t0) (const_int 5)))", 4),
  };
  RegFacts facts;
  facts.max_reg_num = 72;
  const absl::btree_set<int> live_end = {2, 3, 9, 10};
  const DepGraph g = Analyze(pre, facts, mm, Phase::kSched2);
  const ScheduleResult sched = Schedule(pre, g, facts, mm, Phase::kSched2, live_end);
  // Reverse trace:
  // - step 0 (`qsort` on 4 initial tails): `ready = {4, 3, 1, 0}` -> picks `4`, releases `2`.
  // - step 1 (`swap_sort` with `old_ready = 3, new_ready = 4`): inserts `2` -> `{3, 2, 1, 0}` ->
  //   picks `3`.
  // - step 2..4: pops `2`, `1`, `0` -> forward order `{0, 1, 2, 3, 4}`.
  EXPECT_EQ(sched.order, (std::vector<int>{0, 1, 2, 3, 4}));
  ASSERT_EQ(sched.trace.size(), 5U);
  EXPECT_EQ(sched.trace[0].ready_before_select, (std::vector<int>{4, 3, 1, 0}));
  EXPECT_EQ(sched.trace[1].ready_before_select, (std::vector<int>{3, 2, 1, 0}));
  EXPECT_EQ(sched.trace[2].ready_before_select, (std::vector<int>{2, 1, 0}));

  // Build target block in scheduled order and verify `InvertBlockOrder` reproduces it.
  std::vector<Insn> target;
  target.reserve(pre.size());
  for (size_t i = 0; i < sched.order.size(); ++i) {
    Insn insn = pre[static_cast<size_t>(sched.order[i])];
    insn.luid = static_cast<int>(i);
    target.push_back(std::move(insn));
  }
  const std::optional<std::vector<int>> inv =
      InvertBlockOrder(target, facts, mm, Phase::kSched2, live_end);
  ASSERT_TRUE(inv.has_value());
  EXPECT_TRUE(IsAchievable(target, facts, mm, Phase::kSched2, live_end));
}
TEST(SchedModelTest, InvertBlockOrderHonorsPreferredOrderWithoutShortCircuitingToIdentity) {
  // Both `Q_id = {0, 1, 2}` and `Q_pref = {1, 0, 2}` schedule to `P = {0, 1, 2}` because
  // `0 -> 2` has load latency 2, so `1` always fills the load delay slot between `0` and `2`.
  const CompilationProfile profile = {2, {}, {}};
  const MachineModel mm = MachineModel::FromProfile(profile);
  std::vector<Insn> target = {
      MakeInsn("(set (reg:SI 72) (mem:SI (reg:SI 70)))", 0),
      MakeInsn("(set (reg:SI 74) (const_int 1))", 1),
      MakeInsn("(set (reg:SI 73) (plus:SI (reg:SI 72) (const_int 2)))", 2),
  };
  RegFacts facts;
  facts.max_reg_num = 75;
  facts.reg_n_sets[72] = 1;
  facts.reg_n_sets[73] = 1;
  facts.reg_n_sets[74] = 1;
  const absl::btree_set<int> live_end = {73, 74};

  const std::vector<int> preferred = {1, 0, 2};
  const std::optional<std::vector<int>> inv_pref =
      InvertBlockOrder(target, facts, mm, Phase::kSched1, live_end, preferred);
  ASSERT_TRUE(inv_pref.has_value());
  EXPECT_EQ(*inv_pref, preferred);

  const std::optional<std::vector<int>> inv_default =
      InvertBlockOrder(target, facts, mm, Phase::kSched1, live_end);
  ASSERT_TRUE(inv_default.has_value());
  EXPECT_EQ(*inv_default, (std::vector<int>{0, 1, 2}));
}
TEST(SchedModelTest, InvertBlockOrderContractsPreferredAdjacentSplitLargeIntPair) {
  // Split `large_int` pair `(0: lui r73, HI; 2: ori r73, LO)` interleaved around an
  // independent load `(1: lw r72, (r70))` feeding `(3: add r74, r72, r73)`.
  // Contracting `AdjacentPair{0, 2}` must reunite `0` and `2` adjacently in `Q` while
  // still scheduling to exact `P = {0, 1, 2, 3}` (or `{1, 0, 2, 3}` -> `P`).
  const CompilationProfile profile = {2, {}, {}};
  const MachineModel mm = MachineModel::FromProfile(profile);
  std::vector<Insn> pre = {
      MakeInsn("(set (reg:SI 72) (mem:SI (reg:SI 70)))", 0),
      MakeInsn("(set (reg:SI 73) (const_int 65536))", 1),
      MakeInsn("(set (reg:SI 73) (ior:SI (reg:SI 73) (const_int 5)))", 2),
      MakeInsn("(set (reg:SI 74) (plus:SI (reg:SI 72) (reg:SI 73)))", 3),
  };
  RegFacts facts;
  facts.max_reg_num = 75;
  facts.reg_n_sets[72] = 1;
  facts.reg_n_sets[73] = 2;
  facts.reg_n_sets[74] = 1;
  const absl::btree_set<int> live_end = {74};

  const DepGraph g = Analyze(pre, facts, mm, Phase::kSched1);
  const ScheduleResult sched = Schedule(pre, g, facts, mm, Phase::kSched1, live_end);
  ASSERT_EQ(sched.order.size(), 4U);

  std::vector<Insn> scheduled;
  int lui_idx = -1;
  int ori_idx = -1;
  for (size_t i = 0; i < sched.order.size(); ++i) {
    Insn insn = pre[static_cast<size_t>(sched.order[i])];
    insn.luid = static_cast<int>(i);
    if (sched.order[i] == 1) lui_idx = static_cast<int>(i);
    if (sched.order[i] == 2) ori_idx = static_cast<int>(i);
    scheduled.push_back(std::move(insn));
  }
  ASSERT_GE(lui_idx, 0);
  ASSERT_GE(ori_idx, 0);

  const std::vector<AdjacentPair> adj = {{.first = lui_idx, .second = ori_idx}};
  const std::optional<std::vector<int>> inv =
      InvertBlockOrder(scheduled, facts, mm, Phase::kSched1, live_end, /*preferred_order=*/{}, adj);
  ASSERT_TRUE(inv.has_value());
  int lui_pos = -1;
  int ori_pos = -1;
  for (size_t i = 0; i < inv->size(); ++i) {
    if ((*inv)[i] == lui_idx) lui_pos = static_cast<int>(i);
    if ((*inv)[i] == ori_idx) ori_pos = static_cast<int>(i);
  }
  EXPECT_EQ(ori_pos, lui_pos + 1);
}
TEST(SchedModelTest, InvertBlockOrderHandlesPendingListsOverflow33MemoryOps) {
  // 34 independent non-aliasing stack loads + 1 store triggers `pending_lists_length > 32`
  // flush (`sched.c:1800, 1844`). Verify forward scheduling and inversion succeed cleanly.
  const CompilationProfile profile = {2, {}, {}};
  const MachineModel mm = MachineModel::FromProfile(profile);
  std::vector<Insn> pre;
  RegFacts facts;
  facts.max_reg_num = 120;
  absl::btree_set<int> live_end;
  for (int i = 0; i < 34; ++i) {
    const int regno = 72 + i;
    pre.push_back(
        MakeInsn(absl::StrCat("(set (reg:SI ", regno,
                              ") (mem:SI (plus:SI (reg:SI 29 sp) (const_int ", i * 4, "))))"),
                 i));
    facts.reg_n_sets[regno] = 1;
    live_end.insert(regno);
  }
  pre.push_back(
      MakeInsn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 136))) (reg:SI 72))", 34));

  const DepGraph g = Analyze(pre, facts, mm, Phase::kSched1);
  const ScheduleResult sched = Schedule(pre, g, facts, mm, Phase::kSched1, live_end);
  ASSERT_EQ(sched.order.size(), pre.size());

  std::vector<Insn> target;
  target.reserve(pre.size());
  for (size_t i = 0; i < sched.order.size(); ++i) {
    Insn insn = pre[static_cast<size_t>(sched.order[i])];
    insn.luid = static_cast<int>(i);
    target.push_back(std::move(insn));
  }
  const std::optional<std::vector<int>> inv =
      InvertBlockOrder(target, facts, mm, Phase::kSched1, live_end);
  ASSERT_TRUE(inv.has_value());
}
TEST(SchedModelTest, IsAchievableReturnsFalseForUnachievableTargetOrder) {
  // `[0: const, 1: load, 2: add(load)]` is mathematically unachievable under R4000 `sched2`
  // because `1 -> 2` has load latency 2, forcing independent `0` into the delay slot `[1, 0, 2]`.
  const CompilationProfile profile = {2, {}, {}};
  const MachineModel mm = MachineModel::FromProfile(profile);
  RegFacts facts;
  facts.max_reg_num = 72;
  const absl::btree_set<int> live_end = {2, 3};

  std::vector<Insn> unachievable = {
      MakeInsn("(set (reg:SI 3 v1) (const_int 1))", 0),
      MakeInsn("(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0)))", 1),
      MakeInsn("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 5)))", 2),
  };
  EXPECT_FALSE(IsAchievable(unachievable, facts, mm, Phase::kSched2, live_end));

  std::vector<Insn> achievable = {
      MakeInsn("(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0)))", 0),
      MakeInsn("(set (reg:SI 3 v1) (const_int 1))", 1),
      MakeInsn("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 5)))", 2),
  };
  EXPECT_TRUE(IsAchievable(achievable, facts, mm, Phase::kSched2, live_end));
}
TEST(SchedModelTest, InvertBlockOrderPrefWorklistHonorsPreferenceOverIdentityFallback) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2"}};
  const MachineModel mm = MachineModel::FromProfile(o2_prof);
  RegFacts facts;
  facts.max_reg_num = kMipsFirstPseudoRegister;

  // Build two independent 2-insn load->use chains plus two independent 1-cycle
  // ALU insns feeding a final return add. In `kSched2`, `preferred_order` asks
  // to invert a pair of independent ties that conflict at depth 0, exercising
  // `pref_worklist` refinement ahead of `identity_rank` fallback.
  std::vector<Insn> sched2_blk = {
      MakeInsn("(set (reg:SI 8 t0) (mem:SI (reg:SI 4 a0)))", 0),
      MakeInsn("(set (reg:SI 9 t1) (mem:SI (reg:SI 5 a1)))", 1),
      MakeInsn("(set (reg:SI 10 t2) (plus:SI (reg:SI 6 a2) (const_int 1)))", 2),
      MakeInsn("(set (reg:SI 11 t3) (plus:SI (reg:SI 7 a3) (const_int 2)))", 3),
      MakeInsn("(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (reg:SI 10 t2)))", 4),
      MakeInsn("(set (reg:SI 9 t1) (plus:SI (reg:SI 9 t1) (reg:SI 11 t3)))", 5),
      MakeInsn("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 9 t1)))", 6),
      MakeInsn("(use (reg/i:SI 2 v0))", 7),
  };
  const DepGraph g_id = Analyze(sched2_blk, facts, mm, Phase::kSched2);
  const ScheduleResult sr_id = Schedule(sched2_blk, g_id, facts, mm, Phase::kSched2, {});
  ASSERT_EQ(sr_id.order.size(), sched2_blk.size());
  std::vector<Insn> target;
  target.reserve(sched2_blk.size());
  for (size_t i = 0; i < sr_id.order.size(); ++i) {
    Insn insn = sched2_blk[static_cast<size_t>(sr_id.order[i])];
    insn.luid = static_cast<int>(i);
    target.push_back(std::move(insn));
  }

  // Request a preference that puts the two independent ALU insns after the two
  // loads (reordered relative to `target`) while keeping all chains legal.
  std::vector<int> pref = {0, 1, 3, 2, 4, 5, 6, 7};
  const std::optional<std::vector<int>> inv =
      InvertBlockOrder(target, facts, mm, Phase::kSched2, {}, pref);
  ASSERT_TRUE(inv.has_value());
  ASSERT_EQ(inv->size(), target.size());

  // Verify the returned preimage replays to `target` under `Schedule(kSched2)`.
  std::vector<Insn> cand;
  cand.reserve(target.size());
  for (size_t i = 0; i < inv->size(); ++i) {
    Insn insn = target[static_cast<size_t>((*inv)[i])];
    insn.luid = static_cast<int>(i);
    cand.push_back(std::move(insn));
  }
  const DepGraph g_cand = Analyze(cand, facts, mm, Phase::kSched2);
  const ScheduleResult replay = Schedule(cand, g_cand, facts, mm, Phase::kSched2, {});
  ASSERT_EQ(replay.order.size(), target.size());
  for (size_t i = 0; i < target.size(); ++i) {
    EXPECT_EQ((*inv)[static_cast<size_t>(replay.order[i])], static_cast<int>(i));
  }
}
class SchedModelDifferentialTest : public ::testing::TestWithParam<RoundTripTestCase> {
 protected:
  static void SetUpTestSuite() {
    verify_ctx = new GccContext();
    verify_hooks = new FunctionHooks(verify_ctx);
  }

  static void TearDownTestSuite() {
    delete verify_hooks;
    verify_hooks = nullptr;
    delete verify_ctx;
    verify_ctx = nullptr;
  }

  static GccContext* verify_ctx;
  static FunctionHooks* verify_hooks;
};

GccContext* SchedModelDifferentialTest::verify_ctx = nullptr;
FunctionHooks* SchedModelDifferentialTest::verify_hooks = nullptr;

void VerifyCorpusCfgInvertibility(const RtlControlFlowGraph& scheduled_cfg,
                                  const CompilationProfile& profile, Phase phase,
                                  const std::string& test_name) {
  const MachineModel mm = MachineModel::FromProfile(profile);
  const RegFacts facts = RegFacts::FromCfg(scheduled_cfg, profile, phase);
  RtlControlFlowGraph live_cfg = scheduled_cfg;
  ReconstructRtlLiveness(&live_cfg, profile,
                         {.reload_completed = (phase == Phase::kSched2),
                          .update_reg_notes = false,
                          .preserve_phantom_pseudos = true});
  for (size_t b = 0; b < scheduled_cfg.rpo_blocks.size(); ++b) {
    const ParsedSchedRegion parsed_region =
        ParseBlockForSchedModel(scheduled_cfg.rpo_blocks[b], b, phase);
    if (!parsed_region.valid || parsed_region.sched_block.size() <= 1) {
      continue;
    }
    const std::vector<Insn>& block = parsed_region.sched_block;
    absl::btree_set<int> live_at_end;
    if (phase == Phase::kSched1) {
      for (int succ : scheduled_cfg.rpo_blocks[b].successors) {
        if (const auto it = live_cfg.sideband.basic_block_live_at_start.find(succ);
            it != live_cfg.sideband.basic_block_live_at_start.end()) {
          live_at_end.insert(it->second.begin(), it->second.end());
        }
      }
    }
    const std::optional<std::vector<int>> inv =
        InvertBlockOrder(block, facts, mm, phase, live_at_end);
    if (!inv.has_value()) {
      const DepGraph g = Analyze(block, facts, mm, phase);
      const ScheduleResult sr = Schedule(block, g, facts, mm, phase, live_at_end);
      std::string order_str;
      for (int idx : sr.order) absl::StrAppend(&order_str, idx, ",");
      EXPECT_TRUE(inv.has_value())
          << (phase == Phase::kSched1 ? "kSched1" : "kSched2") << " InvertBlockOrder failed on "
          << test_name << " block " << b << " (n=" << block.size() << ", Schedule(P)=" << order_str
          << ")\n"
          << scheduled_cfg.FormatSummary();
    }
  }
}
TEST_P(SchedModelDifferentialTest, MatchesRealGccRunScheduleInsnsOnSched1AndSched2) {
  const RoundTripTestCase& tc = GetParam();
  const absl::StatusOr<const FunctionCompilationTrace*> cached_trace =
      gcc_harness::GetCachedSharedCorpusTrace(tc.test_name);
  ASSERT_TRUE(cached_trace.ok()) << tc.test_name << ": " << cached_trace.status();
  const FunctionCompilationTrace& trace = **cached_trace;
  const CompilationProfile& profile = trace.stage0_input.profile;

  verify_ctx->BeginFunction("harness_func");
  verify_hooks->ApplyCompilationProfile(profile);
  regclass_init();

  std::vector<std::string> eff_flags;
  eff_flags.push_back("-O" + std::to_string(profile.optimize_level));
  eff_flags.insert(eff_flags.end(), profile.c_flags.begin(), profile.c_flags.end());
  const ParsedCompilerFlags flags = ParsedCompilerFlags::Parse(eff_flags);

  for (const SubfunctionBoundarySnapshot& snap : trace.subfunction_snapshots) {
    if (snap.subfunction_id == SubfunctionId::kScheduleBlockSched1 && flags.RunsSched1()) {
      verify_ctx->BeginFunction("diff_sched1");
      verify_hooks->ApplyCompilationProfile(profile);
      regclass_init();
      verify_ctx->MaterializeFromCfg(snap.pre_state);
      // Mirrors `toplev.c:2779` & `right_inverse_verifier.cc:341`: after RTL generation,
      // `rtx_equal_function_value_matters` is 0.
      rtx_equal_function_value_matters = 0;
      verify_hooks->RunScheduleInsns();
      const RtlControlFlowGraph gcc_out =
          verify_ctx->DematerializeToCfg(verify_ctx->GetInsns(), RtlPassKind::kSched);

      const RtlControlFlowGraph model_out =
          RunScheduleInsns(snap.pre_state, profile, Phase::kSched1);
      const RtlCfgPassComparison cmp = model_out.CompareAgainst(gcc_out);
      EXPECT_TRUE(cmp.MatchesExactly())
          << "kSched1 differential mismatch on " << tc.test_name << ":\n"
          << cmp.mismatch_detail << "\npre:\n"
          << snap.pre_state.FormatSummary() << "\nmodel:\n"
          << model_out.FormatSummary() << "\ngcc:\n"
          << gcc_out.FormatSummary();

      // Verify `kSched1` sideband write-back agreement (`sched.c:4911-4966`,
      // `gcc_context.cc:3933-3958` only emits positive `reg_live_length` / `reg_n_calls_crossed`).
      auto filter_positive_pseudos = [](const auto& m) {
        absl::btree_map<int, int> out;
        for (const auto& [r, v] : m) {
          if (r >= kMipsFirstPseudoRegister && v > 0) {
            out[r] = v;
          }
        }
        return out;
      };
      EXPECT_EQ(filter_positive_pseudos(model_out.sideband.reg_n_sets),
                filter_positive_pseudos(gcc_out.sideband.reg_n_sets))
          << "kSched1 reg_n_sets sideband mismatch on " << tc.test_name << "\ngcc_out:\n"
          << gcc_out.FormatSummary();
      EXPECT_EQ(filter_positive_pseudos(model_out.sideband.reg_live_length),
                filter_positive_pseudos(gcc_out.sideband.reg_live_length))
          << "kSched1 reg_live_length sideband mismatch on " << tc.test_name << "\ngcc_out:\n"
          << gcc_out.FormatSummary();
      EXPECT_EQ(filter_positive_pseudos(model_out.sideband.reg_n_calls_crossed),
                filter_positive_pseudos(gcc_out.sideband.reg_n_calls_crossed))
          << "kSched1 reg_n_calls_crossed sideband mismatch on " << tc.test_name;

      VerifyCorpusCfgInvertibility(gcc_out, profile, Phase::kSched1, tc.test_name);
    } else if (snap.subfunction_id == SubfunctionId::kScheduleBlockSched2 && flags.RunsSched2()) {
      verify_ctx->BeginFunction("diff_sched2");
      verify_hooks->ApplyCompilationProfile(profile);
      regclass_init();
      verify_ctx->MaterializeFromCfg(snap.pre_state);
      rtx_equal_function_value_matters = 0;
      verify_hooks->RunScheduleInsns();
      const RtlControlFlowGraph gcc_out =
          verify_ctx->DematerializeToCfg(verify_ctx->GetInsns(), RtlPassKind::kSched2);

      const RtlControlFlowGraph model_out =
          RunScheduleInsns(snap.pre_state, profile, Phase::kSched2);
      const RtlCfgPassComparison cmp = model_out.CompareAgainst(gcc_out);
      EXPECT_TRUE(cmp.MatchesExactly())
          << "kSched2 differential mismatch on " << tc.test_name << ":\n"
          << cmp.mismatch_detail << "\npre:\n"
          << snap.pre_state.FormatSummary() << "\nmodel:\n"
          << model_out.FormatSummary() << "\ngcc:\n"
          << gcc_out.FormatSummary();

      VerifyCorpusCfgInvertibility(gcc_out, profile, Phase::kSched2, tc.test_name);
    }
  }
}
TEST(SchedModelTest, InvertBlockOrderPreferredAdjacentAndPendingFlushDissolution) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const MachineModel mm = MachineModel::FromProfile(o2_prof);
  RegFacts facts;
  facts.max_reg_num = 72;
  auto run_sched2 = [&](absl::Span<const Insn> blk,
                        const absl::btree_set<int>& live_at_end) -> std::vector<int> {
    std::vector<Insn> numbered(blk.begin(), blk.end());
    for (size_t i = 0; i < numbered.size(); ++i) {
      numbered[i].luid = static_cast<int>(i);
    }
    const DepGraph g = Analyze(numbered, facts, mm, Phase::kSched2);
    return Schedule(numbered, g, facts, mm, Phase::kSched2, live_at_end).order;
  };

  // Part 1: `InvertBlockOrder` prioritizes a verified candidate satisfying
  // `preferred_adjacent` (`use_soft_adj = true`) over an uncontracted fallback.
  {
    const std::vector<Insn> pre_block = {
        MakeInsn("(set (reg:SI 8 t0) (mem/u:SI (reg:SI 4 a0)))", 0),
        MakeInsn("(set (reg:SI 9 t1) (plus:SI (reg:SI 5 a1) (const_int 1)))", 1),
        MakeInsn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 9 t1))", 2),
        MakeInsn("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 9 t1)))", 3),
        MakeInsn("(use (reg/i:SI 2 v0))", 4),
    };
    const std::vector<int> sched_perm = run_sched2(pre_block, /*live_at_end=*/{2});
    std::vector<Insn> sched_block;
    sched_block.reserve(pre_block.size());
    std::vector<int> orig_to_sched(pre_block.size(), -1);
    for (size_t pos = 0; pos < sched_perm.size(); ++pos) {
      orig_to_sched[static_cast<size_t>(sched_perm[pos])] = static_cast<int>(pos);
      Insn insn = pre_block[static_cast<size_t>(sched_perm[pos])];
      insn.luid = static_cast<int>(pos);
      sched_block.push_back(std::move(insn));
    }
    // Positive: request `(1, 2)` adjacent (in `sched_block` indices) with a
    // preferred order that places 1 and 2 apart; `InvertBlockOrder` must still
    // return a verified preimage with `1` immediately before `2`.
    const int s1 = orig_to_sched[1];
    const int s2 = orig_to_sched[2];
    std::vector<int> pref(sched_block.size());
    for (size_t i = 0; i < pref.size(); ++i) {
      pref[i] = static_cast<int>(i);
    }
    const std::optional<std::vector<int>> inv = InvertBlockOrder(
        sched_block, facts, mm, Phase::kSched2, /*live_at_end=*/{2}, pref, {{s1, s2}});
    ASSERT_TRUE(inv.has_value());
    int pos_s1 = -1;
    int pos_s2 = -1;
    for (size_t p = 0; p < inv->size(); ++p) {
      if ((*inv)[p] == s1) pos_s1 = static_cast<int>(p);
      if ((*inv)[p] == s2) pos_s2 = static_cast<int>(p);
    }
    EXPECT_EQ(pos_s2, pos_s1 + 1);
    // Negative contrast: an impossible adjacency (`(4, 0)` where 4 depends on 0)
    // falls back cleanly and still returns a verified preimage.
    const std::optional<std::vector<int>> fallback =
        InvertBlockOrder(sched_block, facts, mm, Phase::kSched2, /*live_at_end=*/{2}, pref,
                         {{orig_to_sched[4], orig_to_sched[0]}});
    ASSERT_TRUE(fallback.has_value());
    std::vector<Insn> cand_seq;
    cand_seq.reserve(sched_block.size());
    for (int idx : *fallback) {
      cand_seq.push_back(sched_block[static_cast<size_t>(idx)]);
    }
    const std::vector<int> replay = run_sched2(cand_seq, /*live_at_end=*/{2});
    for (size_t p = 0; p < replay.size(); ++p) {
      EXPECT_EQ((*fallback)[static_cast<size_t>(replay[p])], static_cast<int>(p));
    }
  }

  // Part 2 (`sched.c:1740, 1748` `flush_pending_lists` dissolution):
  // Build a block with 34 `mem/u` loads before a stack spill store (tripping
  // `pending_lists_length > 32` at the store hub in `sched_block`). Request a
  // `preferred_order` that moves independent pre-hub loads past the hub (dissolving
  // the flush cap). `InvertBlockOrder` must succeed and verify under `Schedule`.
  {
    std::vector<Insn> pre_block;
    int id = 0;
    // 31 independent `mem/u` loads before the store, 1 store at hub, 2 loads after.
    for (int k = 0; k < 31; ++k) {
      const int reg = 8 + (k % 8);
      pre_block.push_back(
          MakeInsn(absl::StrCat("(set (reg:SI ", reg, " t", (k % 8),
                                ") (mem/u:SI (plus:SI (reg:SI 4 a0) (const_int ", k * 4, "))))"),
                   id++));
    }
    // Hub store (when <= 32 pending MEM ops precede it, no flush occurs in `pre_block`).
    pre_block.push_back(
        MakeInsn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 5 a1))", id++));
    // Two independent `mem/u` loads after the hub store.
    pre_block.push_back(
        MakeInsn("(set (reg:SI 16 s0) (mem/u:SI (plus:SI (reg:SI 4 a0) (const_int 200))))", id++));
    pre_block.push_back(
        MakeInsn("(set (reg:SI 17 s1) (mem/u:SI (plus:SI (reg:SI 4 a0) (const_int 204))))", id++));
    pre_block.push_back(
        MakeInsn("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 17 s1)))", id++));
    pre_block.push_back(MakeInsn("(use (reg/i:SI 2 v0))", id++));

    // Construct a post-`sched2` order where the 2 loads were hoisted ahead of the
    // store (so 33 MEM loads precede the store, tripping `pending_lists_length > 32`).
    std::vector<Insn> sched_block;
    const std::vector<int> sched_perm = run_sched2(pre_block, /*live_at_end=*/{2});
    sched_block.reserve(pre_block.size());
    std::vector<int> orig_to_sched(pre_block.size(), -1);
    for (size_t pos = 0; pos < sched_perm.size(); ++pos) {
      orig_to_sched[static_cast<size_t>(sched_perm[pos])] = static_cast<int>(pos);
      Insn insn = pre_block[static_cast<size_t>(sched_perm[pos])];
      insn.luid = static_cast<int>(pos);
      sched_block.push_back(std::move(insn));
    }
    // Preferred order is the original `pre_block` order (mapped into `sched_block` indices).
    std::vector<int> pref_in_sched;
    pref_in_sched.reserve(pre_block.size());
    for (size_t orig = 0; orig < pre_block.size(); ++orig) {
      pref_in_sched.push_back(orig_to_sched[orig]);
    }
    const std::optional<std::vector<int>> inv = InvertBlockOrder(
        sched_block, facts, mm, Phase::kSched2, /*live_at_end=*/{2}, pref_in_sched);
    ASSERT_TRUE(inv.has_value());
    std::vector<Insn> cand_seq;
    cand_seq.reserve(sched_block.size());
    for (int idx : *inv) {
      cand_seq.push_back(sched_block[static_cast<size_t>(idx)]);
    }
    const std::vector<int> replay = run_sched2(cand_seq, /*live_at_end=*/{2});
    ASSERT_EQ(replay.size(), sched_block.size());
    for (size_t p = 0; p < replay.size(); ++p) {
      EXPECT_EQ((*inv)[static_cast<size_t>(replay[p])], static_cast<int>(p));
    }
  }
}
TEST(SchedModelTest, Sched1StandaloneClobberPreservesRegNsetsUnlikeDeadPlainSet) {
  // Mirrors `flow.c:1792-1795` (`insn_dead_p`): a standalone `(clobber (reg:M p))`
  // is never dead, so `RunScheduleInsns(..., Phase::kSched1)` preserves its
  // `reg_n_sets` / `reg_live_length` entry even when `p` is never read; by
  // contrast, a dead plain `(set (reg:SI q) (const_int 7))` whose destination
  // is never read is omitted from `reg_n_sets`.
  RtlControlFlowGraph pre;
  pre.pass = RtlPassKind::kCombine;
  pre.sideband.reg_n_sets = {{80, 1}, {81, 1}, {82, 1}};
  RtlBasicBlock b0;
  b0.id = 0;
  b0.instructions = {
      "(clobber (reg:DI 80))",
      "(set (reg:SI 81) (const_int 7))",
      "(set (reg:SI 82) (plus:SI (reg:SI 4 a0) (const_int 1))) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
      "(set (reg/i:SI 2 v0) (reg:SI 82)) (expr_list:REG_DEAD (reg:SI 82) (nil))",
      "(use (reg/i:SI 2 v0))",
  };
  b0.SyncRtlInsnsFromInstructions();
  pre.rpo_blocks = {std::move(b0)};

  const CompilationProfile profile = {2, {"-O2", "-mips2", "-mcpu=r4000"}, {}};
  const RtlControlFlowGraph post = RunScheduleInsns(pre, profile, Phase::kSched1);
  ASSERT_EQ(post.rpo_blocks.size(), 1U);
  // Positive: standalone `(clobber (reg:DI 80))` is retained in `reg_n_sets`.
  ASSERT_TRUE(post.sideband.reg_n_sets.contains(80));
  EXPECT_GT(post.sideband.reg_n_sets.at(80), 0);
  // Negative: dead plain `(set (reg:SI 81) (const_int 7))` is omitted.
  EXPECT_FALSE(post.sideband.reg_n_sets.contains(81));
}
TEST(SchedModelTest, IsAchievableRepositionsSyntheticNoConflictRetvalPositiveAndNegative) {
  // Mirrors `sched.c:schedule_block` + `reload1.c`: when an unpaired
  // `REG_LIBCALL`/`REG_NO_CONFLICT` `zero_extend:DI` sequence has an independent
  // load scheduled between its last `REG_NO_CONFLICT` subword set and its
  // `reload`-deleted `REG_RETVAL` no-op, `IsAchievable` accepts the block by
  // verifying the `Schedule(expanded, kSched1)` placement of the synthetic
  // `REG_RETVAL` (positive), while still rejecting unachievable real-insn orders
  // (negative).
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const MachineModel mm = MachineModel::FromProfile(o2_prof);
  RegFacts facts;
  facts.max_reg_num = 82;
  facts.reg_n_sets[72] = 1;
  facts.reg_n_sets[73] = 2;
  facts.reg_n_sets[74] = 1;
  facts.reg_n_sets[75] = 1;
  facts.reg_n_sets[76] = 1;
  facts.reg_n_sets[78] = 1;

  // Build the genuine pre-sched1 block (including `REG_RETVAL`) and run
  // GCC's backward `Schedule(kSched1)`: `r74 = mem(r76)` has 3-cycle load
  // latency to `r75`, matching the 3-cycle chain `nc -> REG_RETVAL -> r78 -> r75`.
  // Backward scheduling places `r78`, then `REG_RETVAL`, then `r74` (higher
  // backward priority from `r76 = mem(a1)`) strictly before `REG_RETVAL` and
  // strictly after both `REG_NO_CONFLICT` subword sets. Strip `REG_RETVAL`.
  {
    RegFacts exp_facts = facts;
    exp_facts.reg_n_sets[73] = 3;
    const std::vector<Insn> pre_sched_expanded = {
        MakeInsn(
            "(set (reg:SI 76) (mem/s:SI (reg:SI 5 a1))) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
            0),
        MakeInsn("(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1))) "
                 "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                 1),
        MakeInsn("(clobber (reg:DI 73)) (insn_list:REG_LIBCALL (nil))", 2),
        MakeInsn("(set (subreg:SI (reg:DI 73) 0) (const_int 0)) "
                 "(expr_list:REG_NO_CONFLICT (reg:SI 72) (nil))",
                 3),
        MakeInsn("(set (subreg:SI (reg:DI 73) 1) (reg:SI 72)) "
                 "(expr_list:REG_DEAD (reg:SI 72) (expr_list:REG_NO_CONFLICT (reg:SI 72) (nil)))",
                 4),
        MakeInsn("(set (reg:DI 73) (reg:DI 73)) (insn_list:REG_RETVAL (nil))", 5),
        MakeInsn("(set (reg:SI 78) (plus:SI (subreg:SI (reg:DI 73) 1) (const_int 7))) "
                 "(expr_list:REG_DEAD (reg:DI 73) (nil))",
                 6),
        MakeInsn("(set (reg:SI 74) (mem:SI (reg:SI 76))) (expr_list:REG_DEAD (reg:SI 76) (nil))",
                 7),
        MakeInsn("(set (reg:SI 75) (plus:SI (reg:SI 78) (reg:SI 74))) "
                 "(expr_list:REG_DEAD (reg:SI 78) (expr_list:REG_DEAD (reg:SI 74) (nil)))",
                 8),
        MakeInsn("(set (reg/i:SI 2 v0) (reg:SI 75)) (expr_list:REG_DEAD (reg:SI 75) (nil))", 9),
        MakeInsn("(use (reg/i:SI 2 v0))", 10),
    };
    const DepGraph g = Analyze(pre_sched_expanded, exp_facts, mm, Phase::kSched1);
    const ScheduleResult sr =
        Schedule(pre_sched_expanded, g, exp_facts, mm, Phase::kSched1, /*live_at_end=*/{2});
    ASSERT_EQ(sr.order.size(), pre_sched_expanded.size());
    int pos_nc0 = -1;
    int pos_nc1 = -1;
    int pos_rv = -1;
    int pos_r74 = -1;
    std::vector<Insn> post_reload_blk;
    for (int p = 0; p < static_cast<int>(sr.order.size()); ++p) {
      const int orig = sr.order[static_cast<size_t>(p)];
      if (orig == 3) pos_nc0 = p;
      if (orig == 4) pos_nc1 = p;
      if (orig == 5) {
        pos_rv = p;
        continue;
      }
      if (orig == 7) pos_r74 = p;
      Insn copy = pre_sched_expanded[static_cast<size_t>(orig)];
      copy.luid = static_cast<int>(post_reload_blk.size());
      post_reload_blk.push_back(std::move(copy));
    }
    ASSERT_GT(pos_r74, std::max(pos_nc0, pos_nc1));
    ASSERT_LT(pos_r74, pos_rv);
    EXPECT_TRUE(IsAchievable(post_reload_blk, facts, mm, Phase::kSched1, /*live_at_end=*/{2}));
  }

  // Negative: moving `r74 = mem(r76)` immediately after `r76 = mem/s(a1)`
  // violates load-use hazard / backward priority and stays unachievable even
  // with synthetic `REG_RETVAL` repositioning.
  {
    const std::vector<Insn> bad_order = {
        MakeInsn(
            "(set (reg:SI 76) (mem/s:SI (reg:SI 5 a1))) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
            0),
        MakeInsn("(set (reg:SI 74) (mem:SI (reg:SI 76))) (expr_list:REG_DEAD (reg:SI 76) (nil))",
                 1),
        MakeInsn("(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1))) "
                 "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                 2),
        MakeInsn("(clobber (reg:DI 73)) (insn_list:REG_LIBCALL (nil))", 3),
        MakeInsn("(set (subreg:SI (reg:DI 73) 0) (const_int 0)) "
                 "(expr_list:REG_NO_CONFLICT (reg:SI 72) (nil))",
                 4),
        MakeInsn("(set (subreg:SI (reg:DI 73) 1) (reg:SI 72)) "
                 "(expr_list:REG_DEAD (reg:SI 72) (expr_list:REG_NO_CONFLICT (reg:SI 72) (nil)))",
                 5),
        MakeInsn("(set (reg:SI 78) (plus:SI (subreg:SI (reg:DI 73) 1) (const_int 7))) "
                 "(expr_list:REG_DEAD (reg:DI 73) (nil))",
                 6),
        MakeInsn("(set (reg:SI 75) (plus:SI (reg:SI 78) (reg:SI 74))) "
                 "(expr_list:REG_DEAD (reg:SI 78) (expr_list:REG_DEAD (reg:SI 74) (nil)))",
                 7),
        MakeInsn("(set (reg/i:SI 2 v0) (reg:SI 75)) (expr_list:REG_DEAD (reg:SI 75) (nil))", 8),
        MakeInsn("(use (reg/i:SI 2 v0))", 9),
    };
    EXPECT_FALSE(IsAchievable(bad_order, facts, mm, Phase::kSched1, /*live_at_end=*/{2}));
  }
}
TEST(SchedModelTest, InvertBlockOrderUnpinsAccidentalSchedGroupBeforeCall) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const MachineModel mm = MachineModel::FromProfile(o2_prof);

  // `sched.c:2125-2157`: in the pre-`sched2` block, an independent load sits
  // between `(use (reg:SI 4 a0))` and `CALL_INSN`, so `SCHED_GROUP_P` is NOT
  // set on the call. `schedule_block` hoists the independent load ahead of
  // `(use (reg:SI 4 a0))`, accidentally making `(use ...)` adjacent to
  // `CALL_INSN` in the post-schedule block. `InvertBlockOrder` must unpin that
  // artificial `SCHED_GROUP_P` and find a valid preimage whose forward schedule
  // reproduces `scheduled` bit-for-bit.
  const std::vector<Insn> pre = {
      MakeInsn("(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 1)))", 0),
      MakeInsn("(use (reg:SI 4 a0))", 1),
      MakeInsn("(set (reg:SI 16 s0) (mem/u:SI (symbol_ref:SI (\"g_const\"))))", 2),
      MakeInsn("(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
               "(const_int 16))) (clobber (reg:SI 31 ra)) ] )",
               3, Insn::Kind::kCall),
      MakeInsn("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 16 s0))) "
               "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))",
               4),
      MakeInsn("(use (reg/i:SI 2 v0))", 5),
  };
  const RegFacts facts;
  const DepGraph pre_graph = Analyze(pre, facts, mm, Phase::kSched2);
  const std::vector<int> fwd_order =
      Schedule(pre, pre_graph, facts, mm, Phase::kSched2, /*live_at_end=*/{2}).order;
  ASSERT_EQ(fwd_order.size(), pre.size());
  std::vector<Insn> scheduled;
  scheduled.reserve(pre.size());
  for (size_t i = 0; i < fwd_order.size(); ++i) {
    Insn insn = pre[static_cast<size_t>(fwd_order[i])];
    insn.luid = static_cast<int>(i);
    scheduled.push_back(std::move(insn));
  }
  // Confirm `schedule_block` actually made `(use (reg:SI 4 a0))` immediately
  // precede `CALL_INSN` (triggering artificial `SCHED_GROUP_P` on `scheduled`).
  const DepGraph post_graph = Analyze(scheduled, facts, mm, Phase::kSched2);
  bool has_post_sched_group = false;
  for (bool sg : post_graph.sched_group_p) {
    has_post_sched_group |= sg;
  }
  ASSERT_TRUE(has_post_sched_group);

  const std::optional<std::vector<int>> inv =
      InvertBlockOrder(scheduled, facts, mm, Phase::kSched2, /*live_at_end=*/{2});
  ASSERT_TRUE(inv.has_value());
  std::vector<Insn> preimage;
  preimage.reserve(scheduled.size());
  for (size_t i = 0; i < inv->size(); ++i) {
    Insn insn = scheduled[static_cast<size_t>((*inv)[i])];
    insn.luid = static_cast<int>(i);
    preimage.push_back(std::move(insn));
  }
  const DepGraph preimage_graph = Analyze(preimage, facts, mm, Phase::kSched2);
  const std::vector<int> replayed =
      Schedule(preimage, preimage_graph, facts, mm, Phase::kSched2, /*live_at_end=*/{2}).order;
  ASSERT_EQ(replayed.size(), scheduled.size());
  for (size_t i = 0; i < replayed.size(); ++i) {
    EXPECT_EQ(preimage[static_cast<size_t>(replayed[i])].pn.pattern.ToGccPrintRtlString(),
              scheduled[i].pn.pattern.ToGccPrintRtlString())
        << "Mismatch at index " << i;
  }
}
TEST(SchedModelTest, InvertBlockOrderDissolvesPendingListFlushCapAcrossMultiStoreAndRegDeadMem) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const MachineModel mm = MachineModel::FromProfile(o2_prof);

  // 1. `kSched1` multi-store cascade (`sched.c:1740, 1748`): 3 independent
  //    stores (including volatile `mem/v`, which does NOT flush pending lists)
  //    precede a 35-load `mem/u` chain + sink store, followed by a post-sink
  //    store. Forward `kSched1` hoists `mem/u` loads ahead of the 3 stores,
  //    creating an artificial `pending_lists_length > 32` flush hub.
  //    `InvertBlockOrder` must dissolve the cascade via prefix batch-hoist
  //    (leaving the post-sink store after the sink) and replay bit-exactly.
  {
    RtlControlFlowGraph pre_cfg;
    pre_cfg.pass = RtlPassKind::kCombine;
    pre_cfg.rpo_blocks.resize(1);
    pre_cfg.rpo_blocks[0].id = 0;
    pre_cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg/v:SI 72) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    pre_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (plus:SI (reg/v:SI 72) (const_int 1)))");
    pre_cfg.rpo_blocks[0].AddPatternOnly(
        "(set (mem/v:SI (symbol_ref:SI (\"g_vol1\"))) (reg:SI 73)) "
        "(expr_list:REG_DEAD (reg:SI 73) (nil))");
    pre_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 74) (plus:SI (reg/v:SI 72) (const_int 2)))");
    pre_cfg.rpo_blocks[0].AddPatternOnly(
        "(set (mem/v:SI (symbol_ref:SI (\"g_vol2\"))) (reg:SI 74)) "
        "(expr_list:REG_DEAD (reg:SI 74) (nil))");
    pre_cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 75) (plus:SI (reg/v:SI 72) (const_int 3))) "
        "(expr_list:REG_DEAD (reg/v:SI 72) (nil))");
    pre_cfg.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_dst3\"))) (reg:SI 75)) "
        "(expr_list:REG_DEAD (reg:SI 75) (nil))");
    pre_cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 80) (mem/u:SI (symbol_ref:SI (\"g_arr\"))))");
    for (int k = 1; k < 35; ++k) {
      pre_cfg.rpo_blocks[0].AddPatternOnly(
          absl::StrCat("(set (reg:SI 81) (mem/u:SI (const:SI (plus:SI (symbol_ref:SI (\"g_arr\")) "
                       "(const_int ",
                       k * 4, ")))))"));
      pre_cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg:SI 80) (plus:SI (reg:SI 80) (reg:SI 81))) "
          "(expr_list:REG_DEAD (reg:SI 81) (nil))");
    }
    pre_cfg.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_sink\"))) (reg:SI 80)) "
        "(expr_list:REG_DEAD (reg:SI 80) (nil))");
    pre_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 82) (const_int 7))");
    pre_cfg.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_post_sink\"))) (reg:SI 82)) "
        "(expr_list:REG_DEAD (reg:SI 82) (nil))");

    const ParsedSchedRegion pre_reg =
        ParseBlockForSchedModel(pre_cfg.rpo_blocks[0], /*block_index=*/0, Phase::kSched1);
    ASSERT_TRUE(pre_reg.valid);
    const RegFacts facts = RegFacts::FromCfg(pre_cfg, o2_prof, Phase::kSched1);
    const DepGraph pre_graph = Analyze(pre_reg.sched_block, facts, mm, Phase::kSched1);
    const std::vector<int> fwd_order =
        Schedule(pre_reg.sched_block, pre_graph, facts, mm, Phase::kSched1, {}).order;
    ASSERT_EQ(fwd_order.size(), pre_reg.sched_block.size());
    std::vector<Insn> scheduled;
    scheduled.reserve(pre_reg.sched_block.size());
    for (size_t i = 0; i < fwd_order.size(); ++i) {
      Insn insn = pre_reg.sched_block[static_cast<size_t>(fwd_order[i])];
      insn.luid = static_cast<int>(i);
      scheduled.push_back(std::move(insn));
    }
    const std::optional<std::vector<int>> inv =
        InvertBlockOrder(scheduled, facts, mm, Phase::kSched1, {});
    ASSERT_TRUE(inv.has_value());
    std::vector<Insn> preimage;
    preimage.reserve(scheduled.size());
    for (size_t i = 0; i < inv->size(); ++i) {
      Insn insn = scheduled[static_cast<size_t>((*inv)[i])];
      insn.luid = static_cast<int>(i);
      preimage.push_back(std::move(insn));
    }
    const DepGraph preimage_graph = Analyze(preimage, facts, mm, Phase::kSched1);
    const std::vector<int> replayed =
        Schedule(preimage, preimage_graph, facts, mm, Phase::kSched1, {}).order;
    ASSERT_EQ(replayed.size(), scheduled.size());
    for (size_t i = 0; i < replayed.size(); ++i) {
      EXPECT_EQ(preimage[static_cast<size_t>(replayed[i])].pn.pattern.ToGccPrintRtlString(),
                scheduled[i].pn.pattern.ToGccPrintRtlString())
          << "kSched1 mismatch at index " << i;
    }
  }

  // 2. `kSched2` with `REG_DEAD (mem ...)` (`sched.c:2095-2102`): post-reload
  //    `REG_DEAD (mem ...)` notes increment `pending_lists_length`, pushing
  //    a block with `<= 32` memory instructions (24 total: 3 independent
  //    stores + 19 loads each carrying `REG_DEAD (mem ...)` + sink + post-sink
  //    store) over the `> 32` pending-op threshold (43 ops). Assert that the
  //    scheduled block is NOT an identity fixed point and has pure flush-cap
  //    artifact edges (`Analyze` vs `AnalyzeWithoutPendingListFlushCap`), so
  //    `InvertBlockOrder` must gate on `total_pending_mem_ops > 32` (not
  //    `mem_insns.size() > 32`) and dissolve the flush cap to replay exactly.
  {
    std::vector<Insn> pre;
    int idx = 0;
    pre.push_back(MakeInsn("(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1)))", idx++));
    pre.push_back(
        MakeInsn("(set (mem/v:SI (symbol_ref:SI (\"g_s2_vol1\"))) (reg:SI 8 t0)) "
                 "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))",
                 idx++));
    pre.push_back(MakeInsn("(set (reg:SI 11 t3) (plus:SI (reg:SI 4 a0) (const_int 2)))", idx++));
    pre.push_back(
        MakeInsn("(set (mem/v:SI (symbol_ref:SI (\"g_s2_vol2\"))) (reg:SI 11 t3)) "
                 "(expr_list:REG_DEAD (reg:SI 11 t3) (nil))",
                 idx++));
    pre.push_back(
        MakeInsn("(set (reg:SI 12 t4) (plus:SI (reg:SI 4 a0) (const_int 3))) "
                 "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                 idx++));
    pre.push_back(
        MakeInsn("(set (mem:SI (symbol_ref:SI (\"g_s2_dst3\"))) (reg:SI 12 t4)) "
                 "(expr_list:REG_DEAD (reg:SI 12 t4) (nil))",
                 idx++));
    pre.push_back(
        MakeInsn("(set (reg:SI 9 t1) (mem/u:SI (symbol_ref:SI (\"g_arr\")))) "
                 "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) "
                 "(nil))",
                 idx++));
    for (int k = 1; k < 19; ++k) {
      pre.push_back(MakeInsn(
          absl::StrCat("(set (reg:SI 10 t2) (mem/u:SI (const:SI (plus:SI (symbol_ref:SI "
                       "(\"g_arr\")) (const_int ",
                       k * 4,
                       "))))) (expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int ",
                       16 + k * 4, "))) (nil))"),
          idx++));
      pre.push_back(
          MakeInsn("(set (reg:SI 9 t1) (plus:SI (reg:SI 9 t1) (reg:SI 10 t2))) "
                   "(expr_list:REG_DEAD (reg:SI 10 t2) (nil))",
                   idx++));
    }
    pre.push_back(
        MakeInsn("(set (mem:SI (symbol_ref:SI (\"g_s2_sink\"))) (reg:SI 9 t1)) "
                 "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))",
                 idx++));
    pre.push_back(MakeInsn("(set (reg:SI 13 t5) (const_int 7))", idx++));
    pre.push_back(
        MakeInsn("(set (mem:SI (symbol_ref:SI (\"g_s2_post_sink\"))) (reg:SI 13 t5)) "
                 "(expr_list:REG_DEAD (reg:SI 13 t5) (nil))",
                 idx++));

    int mem_insn_count = 0;
    for (const Insn& insn : pre) {
      const std::string pat_str = insn.pn.pattern.ToGccPrintRtlString();
      if (pat_str.find("(mem") != std::string::npos) {
        ++mem_insn_count;
      }
    }
    ASSERT_LE(mem_insn_count, 32);

    const RegFacts facts;
    const DepGraph pre_graph = Analyze(pre, facts, mm, Phase::kSched2);
    const std::vector<int> fwd_order =
        Schedule(pre, pre_graph, facts, mm, Phase::kSched2, {}).order;
    ASSERT_EQ(fwd_order.size(), pre.size());
    std::vector<Insn> scheduled;
    scheduled.reserve(pre.size());
    for (size_t i = 0; i < fwd_order.size(); ++i) {
      Insn insn = pre[static_cast<size_t>(fwd_order[i])];
      insn.luid = static_cast<int>(i);
      scheduled.push_back(std::move(insn));
    }

    // Verify `scheduled` genuinely hits the `pending_lists_length > 32` flush
    // cap (via `REG_DEAD (mem ...)`) and is NOT an identity fixed point.
    const DepGraph sched_graph = Analyze(scheduled, facts, mm, Phase::kSched2);
    size_t max_store_in_degree = 0;
    for (size_t i = 0; i < scheduled.size(); ++i) {
      const std::string pat_str = scheduled[i].pn.pattern.ToGccPrintRtlString();
      if (pat_str.find("g_s2_vol") != std::string::npos ||
          pat_str.find("g_s2_dst3") != std::string::npos) {
        max_store_in_degree = std::max(max_store_in_degree, sched_graph.log_links[i].size());
      }
    }
    // Semantically each independent store depends only on its single register
    // producer (and prior volatile store); > 16 incoming edges proves the
    // `pending_lists_length > 32` flush fired across <= 32 memory instructions.
    ASSERT_GT(max_store_in_degree, 16u);
    std::vector<int> identity(scheduled.size());
    std::iota(identity.begin(), identity.end(), 0);
    const std::vector<int> id_replay =
        Schedule(scheduled, sched_graph, facts, mm, Phase::kSched2, {}).order;
    ASSERT_NE(id_replay, identity);

    const std::optional<std::vector<int>> inv =
        InvertBlockOrder(scheduled, facts, mm, Phase::kSched2, {});
    ASSERT_TRUE(inv.has_value());
    std::vector<Insn> preimage;
    preimage.reserve(scheduled.size());
    for (size_t i = 0; i < inv->size(); ++i) {
      Insn insn = scheduled[static_cast<size_t>((*inv)[i])];
      insn.luid = static_cast<int>(i);
      preimage.push_back(std::move(insn));
    }
    const DepGraph preimage_graph = Analyze(preimage, facts, mm, Phase::kSched2);
    const std::vector<int> replayed =
        Schedule(preimage, preimage_graph, facts, mm, Phase::kSched2, {}).order;
    ASSERT_EQ(replayed.size(), scheduled.size());
    for (size_t i = 0; i < replayed.size(); ++i) {
      EXPECT_EQ(preimage[static_cast<size_t>(replayed[i])].pn.pattern.ToGccPrintRtlString(),
                scheduled[i].pn.pattern.ToGccPrintRtlString())
          << "kSched2 mismatch at index " << i;
    }
  }
}

TEST(SchedModelTest, InvertBlockOrderHandlesMultiChainIncrementalForcedReplayClosure) {
  // Exercises `BuildForcedReplayEdgeSet`'s incremental transitive-reachability
  // cycle check and flat-vector `SolveSupernodeKahn` across 6 independent
  // load->ALU chains interleaved by `Schedule(..., kSched1)` (positive) plus an
  // unachievable reverse-dependency order (negative).
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const MachineModel mm = MachineModel::FromProfile(o2_prof);
  RegFacts facts;
  facts.max_reg_num = 90;
  for (int r = 72; r <= 89; ++r) {
    facts.reg_n_sets[r] = 1;
  }

  std::vector<Insn> pre;
  int id = 0;
  for (int k = 0; k < 6; ++k) {
    const int ld_r = 72 + 2 * k;
    const int add_r = ld_r + 1;
    pre.push_back(
        MakeInsn(absl::StrCat("(set (reg:SI ", ld_r,
                              ") (mem/u:SI (plus:SI (reg:SI 4 a0) (const_int ", k * 4, "))))"),
                 id++));
    pre.push_back(
        MakeInsn(absl::StrCat("(set (reg:SI ", add_r, ") (plus:SI (reg:SI ", ld_r, ") (const_int ",
                              k + 1, "))) (expr_list:REG_DEAD (reg:SI ", ld_r, ") (nil))"),
                 id++));
    pre.push_back(MakeInsn(
        absl::StrCat("(set (mem:SI (plus:SI (reg:SI 5 a1) (const_int ", k * 4, "))) (reg:SI ",
                     add_r, ")) (expr_list:REG_DEAD (reg:SI ", add_r, ") (nil))"),
        id++));
  }
  pre.push_back(MakeInsn("(set (reg/i:SI 2 v0) (const_int 0))", id++));
  pre.push_back(MakeInsn("(use (reg/i:SI 2 v0))", id++));

  const DepGraph g_pre = Analyze(pre, facts, mm, Phase::kSched1);
  const ScheduleResult sr = Schedule(pre, g_pre, facts, mm, Phase::kSched1, /*live_at_end=*/{2});
  ASSERT_EQ(sr.order.size(), pre.size());

  std::vector<Insn> target;
  target.reserve(pre.size());
  for (size_t i = 0; i < sr.order.size(); ++i) {
    Insn insn = pre[static_cast<size_t>(sr.order[i])];
    insn.luid = static_cast<int>(i);
    target.push_back(std::move(insn));
  }

  // Request a reverse-biased preference order across independent chains to
  // force `BuildForcedReplayEdgeSet` to evaluate conflicting forced edges.
  std::vector<int> pref(target.size());
  for (size_t i = 0; i < pref.size(); ++i) {
    pref[i] = static_cast<int>(pref.size() - 1 - i);
  }
  const std::optional<std::vector<int>> inv =
      InvertBlockOrder(target, facts, mm, Phase::kSched1, /*live_at_end=*/{2}, pref);
  ASSERT_TRUE(inv.has_value());
  ASSERT_EQ(inv->size(), target.size());

  std::vector<Insn> cand;
  cand.reserve(target.size());
  for (size_t i = 0; i < inv->size(); ++i) {
    Insn insn = target[static_cast<size_t>((*inv)[i])];
    insn.luid = static_cast<int>(i);
    cand.push_back(std::move(insn));
  }
  const DepGraph g_cand = Analyze(cand, facts, mm, Phase::kSched1);
  const ScheduleResult replay =
      Schedule(cand, g_cand, facts, mm, Phase::kSched1, /*live_at_end=*/{2});
  ASSERT_EQ(replay.order.size(), target.size());
  for (size_t i = 0; i < target.size(); ++i) {
    EXPECT_EQ((*inv)[static_cast<size_t>(replay.order[i])], static_cast<int>(i));
  }

  // Negative check: placing a consumer immediately after its 3-cycle load while
  // 5 other independent loads are ready violates MIPS `kSched1` priority and
  // must be rejected as unachievable.
  std::vector<Insn> bad_order = pre;
  for (size_t i = 0; i < bad_order.size(); ++i) {
    bad_order[i].luid = static_cast<int>(i);
  }
  EXPECT_FALSE(IsAchievable(bad_order, facts, mm, Phase::kSched1, /*live_at_end=*/{2}));
}

TEST(SchedModelTest, PrecomputedLivenessAndParsedBlockMatchFromCfgParity) {
  const CompilationProfile profile{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  RtlControlFlowGraph cfg;
  cfg.sideband.max_regno = 76;
  cfg.rpo_blocks.resize(2);
  cfg.rpo_blocks[0].id = 0;
  cfg.rpo_blocks[0].successors = {1};
  cfg.rpo_blocks[0].instructions = {
      "(set (reg:SI 72) (reg:SI 4 a0))",
      "(set (reg:SI 73) (mem:SI (reg:SI 72))) (expr_list:REG_EQUIV (mem:SI (reg:SI 72)) (nil))",
      "(set (reg:SI 74) (plus:SI (reg:SI 73) (const_int 4)))",
      "(set (pc) (if_then_else (ne (reg:SI 74) (const_int 0)) (label_ref 1) (pc)))",
  };
  cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
  cfg.rpo_blocks[1].id = 1;
  cfg.rpo_blocks[1].instructions = {
      "(note NOTE_INSN_LOOP_BEG)",         "(set (reg:SI 75) (plus:SI (reg:SI 74) (reg:SI 72)))",
      "(set (reg/i:SI 2 v0) (reg:SI 75))", "(use (reg/i:SI 2 v0))",
      "(note NOTE_INSN_LOOP_END)",
  };
  cfg.rpo_blocks[1].SyncRtlInsnsFromInstructions();

  const RegFacts baseline = RegFacts::FromCfg(cfg, profile, Phase::kSched1);

  RtlControlFlowGraph live_cfg = cfg;
  ReconstructRtlLiveness(&live_cfg, profile,
                         RtlLivenessOptions{
                             .reload_completed = false,
                             .update_reg_notes = false,
                             .preserve_phantom_pseudos = true,
                         });
  std::vector<std::vector<RtlPatternAndNotes>> parsed_blocks(live_cfg.rpo_blocks.size());
  for (size_t b = 0; b < live_cfg.rpo_blocks.size(); ++b) {
    for (const std::string& insn : live_cfg.rpo_blocks[b].instructions) {
      auto parsed = ParsePatternAndNotes(insn);
      ASSERT_TRUE(parsed.ok()) << insn;
      parsed_blocks[b].push_back(std::move(*parsed));
    }
  }

  const RegFacts fast = RegFacts::FromPrecomputedLiveness(live_cfg, &parsed_blocks);
  EXPECT_EQ(fast.frame_pointer_needed, baseline.frame_pointer_needed);
  EXPECT_EQ(fast.max_reg_num, baseline.max_reg_num);
  EXPECT_EQ(fast.reg_n_sets, baseline.reg_n_sets);
  EXPECT_EQ(fast.reg_n_calls_crossed, baseline.reg_n_calls_crossed);
  EXPECT_EQ(fast.reg_live_length, baseline.reg_live_length);
  EXPECT_EQ(fast.reg_known_value, baseline.reg_known_value);
  EXPECT_EQ(fast.reg_known_equiv_p, baseline.reg_known_equiv_p);
  EXPECT_EQ(fast.reg_block_global, baseline.reg_block_global);

  for (size_t b = 0; b < live_cfg.rpo_blocks.size(); ++b) {
    const ParsedSchedRegion r_base =
        ParseBlockForSchedModel(live_cfg.rpo_blocks[b], b, Phase::kSched1);
    const ParsedSchedRegion r_fast = ParseBlockForSchedModelFromParsed(
        live_cfg.rpo_blocks[b], parsed_blocks[b], b, Phase::kSched1);
    EXPECT_EQ(r_fast.valid, r_base.valid);
    EXPECT_EQ(r_fast.has_mid_block_loop_barrier, r_base.has_mid_block_loop_barrier);
    EXPECT_EQ(r_fast.prefix_orig_indices, r_base.prefix_orig_indices);
    EXPECT_EQ(r_fast.sched_orig_indices, r_base.sched_orig_indices);
    EXPECT_EQ(r_fast.suffix_orig_indices, r_base.suffix_orig_indices);
    ASSERT_EQ(r_fast.sched_block.size(), r_base.sched_block.size());
    for (size_t i = 0; i < r_base.sched_block.size(); ++i) {
      EXPECT_EQ(r_fast.sched_block[i].luid, r_base.sched_block[i].luid);
      EXPECT_EQ(r_fast.sched_block[i].kind, r_base.sched_block[i].kind);
      EXPECT_EQ(r_fast.sched_block[i].pn.pattern, r_base.sched_block[i].pn.pattern);
    }
  }
}

TEST(SchedModelTest, ClassifyReturnParallelAsJumpAndPinToTail) {
  const CompilationProfile prof{.optimize_level = 2,
                                .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"}};
  const MachineModel mm = MachineModel::FromProfile(prof);

  // Positive 1 (`config/mips/mips.md:5928-5941`, `emit-rtl.c:2709`,
  // `flow.c:447-452`): both `(parallel [(return) (use (reg:SI 31 ra))])` and
  // bare `(return)` are classified as `Insn::Kind::kJump` and pinned to the
  // block tail even when `preferred_order` asks to place another insn after them.
  {
    RtlBasicBlock blk;
    blk.id = 0;
    blk.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    blk.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 5 a1)))");
    blk.AddPatternOnly("(use (reg/i:SI 2 v0))");
    blk.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    const ParsedSchedRegion reg = ParseBlockForSchedModel(blk, 0, Phase::kSched2);
    ASSERT_TRUE(reg.valid);
    ASSERT_EQ(reg.sched_block.size(), 4u);
    EXPECT_EQ(reg.sched_block[0].kind, Insn::Kind::kInsn);
    EXPECT_EQ(reg.sched_block[3].kind, Insn::Kind::kJump);

    // Preferred order deliberately puts `t0` AFTER the terminating `(return)`.
    const std::vector<int> bad_pref = {1, 2, 3, 0};
    const std::optional<std::vector<int>> inv = InvertBlockOrder(
        reg.sched_block, RegFacts{}, mm, Phase::kSched2, /*live_at_end=*/{2, 31}, bad_pref);
    ASSERT_TRUE(inv.has_value());
    ASSERT_EQ(inv->size(), 4u);
    EXPECT_EQ(inv->back(), 3);
  }

  // Positive 2: bare `(return)` is also classified as `Insn::Kind::kJump`.
  {
    RtlBasicBlock blk;
    blk.id = 0;
    blk.AddPatternOnly("(return)");
    const ParsedSchedRegion reg = ParseBlockForSchedModel(blk, 0, Phase::kSched2);
    ASSERT_TRUE(reg.valid);
    ASSERT_EQ(reg.sched_block.size(), 1u);
    EXPECT_EQ(reg.sched_block[0].kind, Insn::Kind::kJump);
  }

  // Negative: a non-return `(parallel [(set (reg:SI 65 lo) ...) (clobber ...)])`
  // is classified as `Insn::Kind::kInsn`, NOT `kJump`, and can be reordered.
  {
    RtlBasicBlock blk;
    blk.id = 0;
    blk.AddPatternOnly(
        "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )");
    blk.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 6 a2) (const_int 1)))");
    const ParsedSchedRegion reg = ParseBlockForSchedModel(blk, 0, Phase::kSched2);
    ASSERT_TRUE(reg.valid);
    ASSERT_EQ(reg.sched_block.size(), 2u);
    EXPECT_EQ(reg.sched_block[0].kind, Insn::Kind::kInsn);
    EXPECT_EQ(reg.sched_block[1].kind, Insn::Kind::kInsn);
  }
}

TEST(SchedModelTest, Block0XferPrefixFlowLinksPropagatePriority) {
  const CompilationProfile mips1_prof{.optimize_level = 2,
                                      .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"}};
  const MachineModel mm = MachineModel::FromProfile(mips1_prof);

  // Positive (`flow.c:2076-2092`, `sched.c:1451-1497, 3191-3215`):
  // On block 0 before reload, leading GPR->FPR parameter copies
  // `(set (reg:SF 44 $f12) (reg:SF 6 a2))` (`type = xfer`, `ready = 2`) are
  // skipped into `prefix_orig_indices`, but `flow.c` still attached `LOG_LINKS`
  // from `call 1` (`CALL_INSN_FUNCTION_USAGE: (use $f12)`) back to them.
  // Therefore `call 1` inherits `priority == 2` (matching `$f14 = 76`'s `load`
  // priority 2), so tie-breaking between `$f12 = 77` and `$f14 = 76` uses LUID.
  {
    RtlControlFlowGraph cfg;
    cfg.sideband.max_regno = 78;
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& blk = cfg.rpo_blocks[0];
    blk.id = 0;
    blk.AddPatternOnly("(set (reg:SF 44 $f12) (reg:SF 6 a2))");
    blk.AddPatternOnly("(set (reg:SF 46 $f14) (reg:SF 7 a3))");
    blk.AddPatternOnly(
        "(set (reg/v:SF 76) (mem:SF (plus:SI (reg:SI 0 argp) (const_int 16)))) "
        "(expr_list:REG_EQUIV (mem:SF (plus:SI (reg:SI 0 argp) (const_int 16))) (nil))");
    blk.AddPatternOnly(
        "(parallel[ (set (reg:SF 32 $f0) (call (mem:SI (reg:SI 4 a0)) (const_int 16))) "
        "(clobber (reg:SI 31 ra)) ] )");
    blk.AddPatternOnly("(set (reg/v:SF 77) (reg:SF 32 $f0))");
    blk.AddPatternOnly("(set (reg:SF 46 $f14) (reg/v:SF 76))");
    blk.AddPatternOnly("(set (reg:SF 44 $f12) (reg/v:SF 77))");
    blk.AddPatternOnly(
        "(parallel[ (set (reg:SF 32 $f0) (call (mem:SI (reg:SI 5 a1)) (const_int 16))) "
        "(clobber (reg:SI 31 ra)) ] )");
    blk.AddPatternOnly("(use (reg/i:SF 32 $f0))");
    auto fu1 = RtlExpr::Parse("(use (reg:SF 44 $f12))");
    auto fu2 = RtlExpr::Parse("(use (reg:SF 46 $f14))");
    ASSERT_TRUE(fu1.ok() && fu2.ok());
    blk.rtl_insns[3].has_explicit_call_fusage = true;
    blk.rtl_insns[3].call_fusage = {*fu1, *fu2};
    blk.rtl_insns[7].has_explicit_call_fusage = true;
    blk.rtl_insns[7].call_fusage = {*fu1, *fu2};

    const ParsedSchedRegion reg = ParseBlockForSchedModel(blk, 0, Phase::kSched1);
    ASSERT_TRUE(reg.valid);
    ASSERT_EQ(reg.prefix_orig_indices.size(), 2u);
    ASSERT_EQ(reg.sched_block.size(), 7u);
    // `call 1` (`sched_block[1]`) must carry both prefix `xfer` flow links.
    EXPECT_EQ(reg.sched_block[1].prefix_flow_links.size(), 2u);

    const RegFacts facts = RegFacts::FromCfg(cfg, mips1_prof, Phase::kSched1);
    const DepGraph g = Analyze(reg.sched_block, facts, mm, Phase::kSched1);
    const ScheduleResult res = Schedule(reg.sched_block, g, facts, mm, Phase::kSched1, {});
    // Backward from `call 2` (5): `$f12=77` (4, pri=2, luid=4) beats `$f14=76` (3, pri=2, luid=3),
    // then `77=$f0` (2, birthing) runs before `$f14=76` (3) -> forward order `[3, 2, 4]`.
    ASSERT_EQ(res.order.size(), 7u);
    EXPECT_EQ(res.order, (std::vector<int>{0, 1, 3, 2, 4, 5, 6}));
  }

  // Positive 2 (`flow.c:2076-2092`): when two independent non-birthing stores
  // read the same skipped `xfer` prefix pseudo (`73`) before a `CALL_INSN`,
  // `ListScheduler` dynamically binds the `LOG_LINK` to whichever store appears
  // first in candidate order (giving it `pri == 2`, so backward scheduling emits
  // it closer to the call and places the other store first in forward order).
  {
    RtlControlFlowGraph cfg;
    cfg.sideband.max_regno = 74;
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& blk = cfg.rpo_blocks[0];
    blk.id = 0;
    blk.AddPatternOnly("(set (reg/v:SF 73) (reg:SF 5 a1))");
    blk.AddPatternOnly("(set (mem:SF (reg:SI 4 a0)) (reg/v:SF 73))");
    blk.AddPatternOnly("(set (mem:SF (plus:SI (reg:SI 4 a0) (const_int 4))) (reg/v:SF 73))");
    blk.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"sink\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");

    const ParsedSchedRegion reg = ParseBlockForSchedModel(blk, 0, Phase::kSched1);
    ASSERT_TRUE(reg.valid);
    ASSERT_EQ(reg.prefix_orig_indices.size(), 1u);
    ASSERT_EQ(reg.sched_block.size(), 3u);

    const RegFacts facts = RegFacts::FromCfg(cfg, mips1_prof, Phase::kSched1);
    const DepGraph g_fwd = Analyze(reg.sched_block, facts, mm, Phase::kSched1);
    const ScheduleResult s_fwd = Schedule(reg.sched_block, g_fwd, facts, mm, Phase::kSched1, {});
    // In `[0, 1, 2]`, store `0` is the first reader -> `pri(0) == 2 > pri(1) == 1`,
    // emitted closest to `2` going backward -> forward order `[1, 0, 2]`.
    EXPECT_EQ(s_fwd.order, (std::vector<int>{1, 0, 2}));

    // Inverting `[0, 1, 2]` must swap `1` ahead of `0` (`[1, 0, 2]`), where `1`
    // dynamically becomes the first reader (`pri(1) == 2`) so forward replay
    // reproduces `[0, 1, 2]`.
    const std::optional<std::vector<int>> inv =
        InvertBlockOrder(reg.sched_block, facts, mm, Phase::kSched1, {});
    ASSERT_TRUE(inv.has_value());
    EXPECT_EQ(*inv, (std::vector<int>{1, 0, 2}));
  }

  // Negative: on non-entry block (`block_idx = 1`), `sched.c:3191` (`b == 0`) does
  // NOT skip leading parameter copies into `prefix_orig_indices`, so
  // `prefix_flow_links` remains empty.
  {
    RtlBasicBlock blk;
    blk.id = 1;
    blk.AddPatternOnly("(set (reg:SF 44 $f12) (reg:SF 6 a2))");
    blk.AddPatternOnly(
        "(parallel[ (set (reg:SF 32 $f0) (call (mem:SI (reg:SI 4 a0)) (const_int 16))) "
        "(clobber (reg:SI 31 ra)) ] )");
    auto fu1 = RtlExpr::Parse("(use (reg:SF 44 $f12))");
    ASSERT_TRUE(fu1.ok());
    blk.rtl_insns[1].has_explicit_call_fusage = true;
    blk.rtl_insns[1].call_fusage = {*fu1};
    const ParsedSchedRegion reg = ParseBlockForSchedModel(blk, 1, Phase::kSched1);
    ASSERT_TRUE(reg.valid);
    EXPECT_TRUE(reg.prefix_orig_indices.empty());
    ASSERT_EQ(reg.sched_block.size(), 2u);
    EXPECT_TRUE(reg.sched_block[1].prefix_flow_links.empty());
  }
}

// Regression for Checkpoint F4 fuzz-exposed bug: KMC GCC 2.7.2 (`tm.h:7` ->
// `config/mips/gnu.h`) leaves `MIPS_ISA_DEFAULT` undefined, so `mips.c:3160-3204`
// defaults to `mips_isa = 1` (`PROCESSOR_R3000`, `memory` load latency `2` at
// `mips.md:157-159`) when `-mips*`/`-mcpu=*` are omitted, whereas `-mips2
// -mcpu=r4000` uses load latency `3` (`mips.md:153-155`). Verify both profiles
// match real GCC `RunScheduleInsns` bit-for-bit on a distinguishing block.
TEST(SchedModelTest, DefaultO2ProfileUsesR3000LoadLatencyMatchingRealGcc) {
  RtlControlFlowGraph pre;
  pre.pass = RtlPassKind::kGreg;
  pre.sideband.max_regno = 72;
  pre.sideband.basic_block_live_at_start[0] = {2, 4};
  RtlBasicBlock blk;
  blk.id = 0;
  // 3-insn ALU chain (priority 3) followed by an independent load+consumer
  // (priority 2+1=3 on R3000 -> stays after ALU by LUID tie; priority 3+1=4 on
  // R4000 -> hoisted ahead of ALU!).
  blk.AddPatternOnly("(set (reg:SI 13 t5) (const_int 37))");
  blk.AddPatternOnly("(set (reg:SI 13 t5) (plus:SI (reg:SI 13 t5) (const_int 33)))");
  blk.AddPatternOnly("(set (reg:SI 13 t5) (plus:SI (reg:SI 13 t5) (const_int 11)))");
  blk.AddPatternOnly("(set (reg:SI 10 t2) (mem:SI (reg:SI 4 a0)))");
  blk.AddPatternOnly("(set (reg:SI 11 t3) (plus:SI (reg:SI 10 t2) (const_int 1)))");
  blk.AddPatternOnly("(use (reg/i:SI 2 v0))");
  pre.rpo_blocks.push_back(std::move(blk));

  const CompilationProfile default_o2{.optimize_level = 2, .c_flags = {"-O2"}};
  const CompilationProfile r4000_o2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};

  GccContext ctx;
  FunctionHooks hooks(&ctx);

  auto run_gcc = [&](const CompilationProfile& prof) {
    ctx.BeginFunction("sched_model_default_isa_check");
    hooks.ApplyCompilationProfile(prof);
    ctx.MaterializeFromCfg(pre);
    rtx_equal_function_value_matters = 0;
    hooks.RunScheduleInsns();
    return ctx.DematerializeToCfg(ctx.GetInsns(), RtlPassKind::kSched2);
  };

  const RtlControlFlowGraph gcc_default = run_gcc(default_o2);
  const RtlControlFlowGraph model_default = RunScheduleInsns(pre, default_o2, Phase::kSched2);
  EXPECT_TRUE(model_default.CompareAgainst(gcc_default).MatchesExactly())
      << model_default.CompareAgainst(gcc_default).mismatch_detail << "\nmodel:\n"
      << model_default.FormatSummary() << "\ngcc:\n"
      << gcc_default.FormatSummary();

  const RtlControlFlowGraph gcc_r4000 = run_gcc(r4000_o2);
  const RtlControlFlowGraph model_r4000 = RunScheduleInsns(pre, r4000_o2, Phase::kSched2);
  EXPECT_TRUE(model_r4000.CompareAgainst(gcc_r4000).MatchesExactly())
      << model_r4000.CompareAgainst(gcc_r4000).mismatch_detail << "\nmodel:\n"
      << model_r4000.FormatSummary() << "\ngcc:\n"
      << gcc_r4000.FormatSummary();

  // Prove the test is genuinely discriminating: default `-O2` (R3000) and
  // `-O2 -mips2 -mcpu=r4000` produce distinct schedules on this exact block.
  EXPECT_FALSE(gcc_default.CompareAgainst(gcc_r4000).MatchesExactly());
}

TEST(SchedModelTest, InvertBlockOrderConflictingSoftPreferenceFallsBackToValidPreimage) {
  const CompilationProfile prof{.optimize_level = 2, .c_flags = {"-O2"}};
  const MachineModel mm = MachineModel::FromProfile(prof);

  // Positive: build a `sched.c:1740-1748` flush-stealing post-reload block:
  //   - `Store1` (`mem/s` at `a0 + 8`) precedes 34 `mem/u` loads (`t3 += t4`),
  //     `Store2` (`mem` at `g_sink`), and `Store3` (`mem/s:HI` at `a1 + 4`,
  //     disjoint from non-struct `g_sink` under `output_dependence`).
  //   - In `pre`, `Store1` sees `pending_lists_length <= 32` (no flush), so
  //     `Store2` hits `> 32` and flushes, creating `Store2 -> Store3`.
  //   - Real GCC `schedule_insns` hoists the high-priority `mem/u` chain ahead
  //     of `Store1`, placing `Store1` past `> 32` pending reads. On re-schedule,
  //     `Store1` steals the flush and resets `pending_lists_length = 0`, so
  //     `Store2` no longer flushes and `Store3` floats ahead of `Store2`
  //     (`id_matches == false`, strictly non-idempotent).
  //   - Even under a conflicting soft `preferred_order` that keeps all `mem/u`
  //     loads early while reversing the tail across the flush boundary,
  //     `InvertBlockOrder` must dissolve the flush hub and recover a preimage
  //     that replays bit-for-bit in real GCC.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kGreg;
    pre.sideband.max_regno = 72;
    pre.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    RtlBasicBlock blk;
    blk.id = 0;
    blk.AddPatternOnly("(set (reg:SI 2 v0) (mem:SI (reg/v:SI 4 a0)))");
    blk.AddPatternOnly("(set (reg:SI 3 v1) (mem/s:SI (plus:SI (reg/v:SI 4 a0) (const_int 4))))");
    blk.AddPatternOnly(
        "(set (reg/v:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    blk.AddPatternOnly(
        "(set (mem/s:SI (plus:SI (reg/v:SI 4 a0) (const_int 8))) (reg/v:SI 2 v0)) "
        "(expr_list:REG_DEAD (reg/v:SI 4 a0) (expr_list:REG_DEAD (reg/v:SI 2 v0) (nil)))");
    blk.AddPatternOnly("(set (reg:SI 11 t3) (mem/u:SI (symbol_ref:SI (\"g_arr\"))))");
    for (int i = 1; i <= 34; ++i) {
      blk.AddPatternOnly(
          absl::StrCat("(set (reg:SI 12 t4) (mem/u:SI (const:SI (plus:SI "
                       "(symbol_ref:SI (\"g_arr\")) (const_int ",
                       i * 4, ")))))"));
      blk.AddPatternOnly(
          "(set (reg:SI 11 t3) (plus:SI (reg:SI 11 t3) (reg:SI 12 t4))) "
          "(expr_list:REG_DEAD (reg:SI 12 t4) (nil))");
    }
    blk.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_sink\"))) (reg:SI 11 t3)) "
        "(expr_list:REG_DEAD (reg:SI 11 t3) (nil))");
    blk.AddPatternOnly(
        "(set (mem/s:HI (plus:SI (reg/v:SI 5 a1) (const_int 4))) (subreg:HI (reg:SI 3 v1) 0)) "
        "(expr_list:REG_DEAD (reg/v:SI 5 a1) (expr_list:REG_DEAD (reg:SI 3 v1) (nil)))");
    pre.rpo_blocks.push_back(std::move(blk));

    GccContext ctx;
    FunctionHooks hooks(&ctx);
    ctx.BeginFunction("sched_model_flush_pref_fallback");
    hooks.ApplyCompilationProfile(prof);
    ctx.MaterializeFromCfg(pre);
    rtx_equal_function_value_matters = 0;
    hooks.RunScheduleInsns();
    const RtlControlFlowGraph gcc_out =
        ctx.DematerializeToCfg(ctx.GetInsns(), RtlPassKind::kSched2);

    const ParsedSchedRegion region =
        ParseBlockForSchedModel(gcc_out.rpo_blocks[0], 0, Phase::kSched2);
    ASSERT_TRUE(region.valid);
    const int n = static_cast<int>(region.sched_block.size());
    ASSERT_GT(n, 70);

    const RegFacts facts = RegFacts::FromCfg(gcc_out, prof, Phase::kSched2);

    // Non-vacuity check: re-scheduling `gcc_out` directly (identity order)
    // produces a different order because `Store1` steals the `> 32` flush.
    const DepGraph g_id = Analyze(region.sched_block, facts, mm, Phase::kSched2);
    const ScheduleResult sr_id =
        Schedule(region.sched_block, g_id, facts, mm, Phase::kSched2, /*live_at_end=*/{});
    bool id_matches = (static_cast<int>(sr_id.order.size()) == n);
    for (int pos = 0; id_matches && pos < n; ++pos) {
      if (sr_id.order[static_cast<size_t>(pos)] != pos) {
        id_matches = false;
      }
    }
    EXPECT_FALSE(id_matches) << "Fixture must be non-idempotent under >32 flush hub shift";

    // Conflicting soft preference: keeps all `mem/u` loads ahead of the tail
    // while reversing the tail (`n - 4 .. n - 1`) across the shifted flush hub.
    std::vector<int> conflicting_pref(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
      conflicting_pref[static_cast<size_t>(i)] = i;
    }
    std::reverse(conflicting_pref.end() - 4, conflicting_pref.end());
    const std::optional<std::vector<int>> inv = InvertBlockOrder(
        region.sched_block, facts, mm, Phase::kSched2, /*live_at_end=*/{}, conflicting_pref);
    ASSERT_TRUE(inv.has_value());
    ASSERT_EQ(static_cast<int>(inv->size()), n);

    std::vector<Insn> cand(static_cast<size_t>(n));
    for (int pos = 0; pos < n; ++pos) {
      cand[static_cast<size_t>(pos)] = region.sched_block[static_cast<size_t>((*inv)[pos])];
      cand[static_cast<size_t>(pos)].luid = pos;
    }
    const DepGraph g = Analyze(cand, facts, mm, Phase::kSched2);
    const ScheduleResult sr = Schedule(cand, g, facts, mm, Phase::kSched2, /*live_at_end=*/{});
    ASSERT_EQ(static_cast<int>(sr.order.size()), n);
    for (int pos = 0; pos < n; ++pos) {
      EXPECT_EQ((*inv)[static_cast<size_t>(sr.order[static_cast<size_t>(pos)])], pos);
    }

    // Real GCC replay check on the inverted preimage.
    RtlControlFlowGraph inv_cfg = gcc_out;
    inv_cfg.pass = RtlPassKind::kGreg;
    std::vector<std::string> reordered;
    reordered.reserve(static_cast<size_t>(n));
    for (int pos = 0; pos < n; ++pos) {
      reordered.push_back(
          gcc_out.rpo_blocks[0].instructions[region.sched_orig_indices[static_cast<size_t>(
              (*inv)[static_cast<size_t>(pos)])]]);
    }
    inv_cfg.rpo_blocks[0].instructions = std::move(reordered);
    inv_cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    ctx.BeginFunction("sched_model_flush_pref_fallback_replay");
    hooks.ApplyCompilationProfile(prof);
    ctx.MaterializeFromCfg(inv_cfg);
    rtx_equal_function_value_matters = 0;
    hooks.RunScheduleInsns();
    const RtlControlFlowGraph gcc_replay =
        ctx.DematerializeToCfg(ctx.GetInsns(), RtlPassKind::kSched2);
    EXPECT_TRUE(gcc_replay.CompareAgainst(gcc_out).MatchesExactly())
        << gcc_replay.CompareAgainst(gcc_out).mismatch_detail;
  }

  // Negative: an unachievable post-reload block (a 1-cycle ALU placed before an
  // independent higher-priority load+use chain) must still return `std::nullopt`
  // even when soft `preferred_order` and `preferred_adjacent` trigger fallback.
  {
    RtlBasicBlock blk;
    blk.id = 0;
    blk.AddPatternOnly("(set (reg:SI 2 v0) (const_int 1))");
    blk.AddPatternOnly("(set (reg:SI 10 t2) (mem:SI (reg:SI 4 a0)))");
    blk.AddPatternOnly("(set (reg:SI 11 t3) (plus:SI (reg:SI 10 t2) (const_int 1)))");
    const ParsedSchedRegion region = ParseBlockForSchedModel(blk, 0, Phase::kSched2);
    ASSERT_TRUE(region.valid);
    RegFacts facts;
    const std::vector<int> pref = {1, 2, 0};
    const std::vector<AdjacentPair> adj = {{.first = 1, .second = 2}};
    EXPECT_FALSE(InvertBlockOrder(region.sched_block, facts, mm, Phase::kSched2,
                                  /*live_at_end=*/{2, 11}, pref, adj)
                     .has_value());
  }
}

TEST(SchedModelTest, RunScheduleInsnsBlock0PrefixFlowLinks) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2"}};
  // Positive (`kSched1`, block 0): leading parameter copy `(set r72 a0)` is
  // skipped into the block-0 `xfer` prefix (`sched.c:3191-3215`) and still
  // attaches `flow.c:2076-2092` `LOG_LINKS` to its block-0 consumer.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kCombine;
    pre.sideband.max_regno = 75;
    pre.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    RtlBasicBlock blk;
    blk.id = 0;
    blk.AddPatternOnly(
        "(set (reg/v:SI 72) (reg:SI 4 a0)) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    blk.AddPatternOnly(
        "(set (reg:SI 73) (mem:SI (reg/v:SI 72))) "
        "(expr_list:REG_DEAD (reg/v:SI 72) (nil))");
    blk.AddPatternOnly(
        "(set (reg:SI 74) (plus:SI (reg:SI 73) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 73) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))");
    blk.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (reg:SI 74)) "
        "(expr_list:REG_DEAD (reg:SI 74) (nil))");
    blk.AddPatternOnly("(use (reg/i:SI 2 v0))");
    pre.rpo_blocks.push_back(std::move(blk));

    const RtlControlFlowGraph modeled = RunScheduleInsns(pre, o2_prof, Phase::kSched1);
    GccContext ctx;
    FunctionHooks hooks(&ctx);
    ctx.BeginFunction("sched_model_b0_prefix_flow_links_sched1");
    hooks.ApplyCompilationProfile(o2_prof);
    ctx.MaterializeFromCfg(pre);
    rtx_equal_function_value_matters = 0;
    hooks.RunScheduleInsns();
    const RtlControlFlowGraph gcc_out = ctx.DematerializeToCfg(ctx.GetInsns(), RtlPassKind::kSched);
    EXPECT_TRUE(modeled.CompareAgainst(gcc_out).MatchesExactly())
        << modeled.CompareAgainst(gcc_out).mismatch_detail;
  }

  // Negative (`kSched2`, post-reload): `AttachBlock0PrefixFlowLinks` does not
  // fire in `kSched2`; leading hard-reg moves remain in the scheduled region
  // and match GCC `sched2`.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kGreg;
    pre.sideband.max_regno = 72;
    pre.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    RtlBasicBlock blk;
    blk.id = 0;
    blk.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 4 a0))");
    blk.AddPatternOnly(
        "(set (reg:SI 2 v0) (mem:SI (reg:SI 16 s0))) "
        "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))");
    blk.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    blk.AddPatternOnly("(use (reg/i:SI 2 v0))");
    pre.rpo_blocks.push_back(std::move(blk));

    const RtlControlFlowGraph modeled = RunScheduleInsns(pre, o2_prof, Phase::kSched2);
    GccContext ctx;
    FunctionHooks hooks(&ctx);
    ctx.BeginFunction("sched_model_b0_prefix_flow_links_sched2");
    hooks.ApplyCompilationProfile(o2_prof);
    ctx.MaterializeFromCfg(pre);
    rtx_equal_function_value_matters = 0;
    hooks.RunScheduleInsns();
    const RtlControlFlowGraph gcc_out =
        ctx.DematerializeToCfg(ctx.GetInsns(), RtlPassKind::kSched2);
    EXPECT_TRUE(modeled.CompareAgainst(gcc_out).MatchesExactly())
        << modeled.CompareAgainst(gcc_out).mismatch_detail;
  }
}

TEST(SchedModelTest, SchedGroupFollowerUsesReady0PriorityOnly) {
  const CompilationProfile prof{.optimize_level = 2, .c_flags = {"-O2"}};
  const MachineModel mm = MachineModel::FromProfile(prof);
  // Positive (`with_low_ready0 = true`): mirrors `sched.c:2573-2576, 3933` at
  // `Phase::kSched1`. When `CALL_INSN` (grouped with preceding `(use r72)`)
  // schedules, `L` (low priority 1) sits at `ready[0]`, and `ScheduleInsn(call)`
  // appends high-priority `H` (chain priority 5) and `M` (chain priority 3) to
  // the back of the unsorted `ready` list (`ready = [L, ..., H]`). The follower
  // `(use r72)` then launches birthing insn `B` (`(set r72 7)`): inspecting ONLY
  // `ready[0]` (`L`) leaves `prio(B) < prio(H)` (not boosted to `prio(H)`).
  // Negative (`with_low_ready0 = false`): omitting `L` leaves `ready` empty when
  // `call` pops, so `H` lands directly at `ready[0]` and `B` IS boosted to
  // `prio(H)`.
  for (bool with_low_ready0 : {true, false}) {
    RtlBasicBlock blk;
    blk.id = 0;
    // Birthing insn `B` (idx 0): sets `r72` (`reg_n_sets[72] == 1`) which dies
    // at grouped follower `(use (reg:SI 72))` (idx 5).
    blk.AddPatternOnly("(set (reg:SI 72) (const_int 7))");
    // Medium chain `M` (idx 1..2): load (`ready = 2`) -> `plus` (`prio(M) == 2`).
    blk.AddPatternOnly("(set (reg:SI 73) (mem:SI (reg:SI 4 a0)))");
    blk.AddPatternOnly("(set (reg:SI 75) (plus:SI (reg:SI 73) (const_int 1)))");
    // High chain `H` (idx 3..4): `mult` (`ready = 12`) -> `plus` (`prio(H) == 12`).
    blk.AddPatternOnly(
        "(parallel[ (set (reg:SI 74) (mult:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] )");
    blk.AddPatternOnly("(set (reg:SI 76) (plus:SI (reg:SI 74) (const_int 1)))");
    // Grouped follower `(use (reg:SI 72))` (idx 5) + head `add` (idx 6) reading
    // `M` (`r75`) then `H` (`r76`), so `H` is prepended ahead of `M` in
    // `LOG_LINKS(6)` and lands at `ready[0]` when `L` is absent.
    blk.AddPatternOnly("(use (reg:SI 72))");
    blk.AddPatternOnly("(set (reg:SI 77) (plus:SI (reg:SI 75) (reg:SI 76)))");
    if (with_low_ready0) {
      // Independent non-birthing low-priority insn `L` (idx 7, prio 1,
      // `reg_n_sets[78] = 2`) stays at `ready[0]` after idx 6 is popped.
      blk.AddPatternOnly("(set (reg:SI 78) (const_int 9))");
    }

    RegFacts facts;
    facts.max_reg_num = 80;
    facts.reg_n_sets[72] = 1;
    facts.reg_n_sets[73] = 1;
    facts.reg_n_sets[74] = 1;
    facts.reg_n_sets[75] = 1;
    facts.reg_n_sets[76] = 1;
    facts.reg_n_sets[77] = 1;
    facts.reg_n_sets[78] = 2;
    ParsedSchedRegion region = ParseBlockForSchedModel(blk, 0, Phase::kSched1);
    ASSERT_TRUE(region.valid);
    DepGraph g = Analyze(region.sched_block, facts, mm, Phase::kSched1);
    // Group idx 6 with preceding `(use (reg:SI 72))` (idx 5) mirroring
    // `sched.c:2125-2157`: `sched_group_p[6] = true` and copy `LOG_LINKS(5)`.
    g.sched_group_p[6] = true;
    for (const Link& l : g.log_links[5]) {
      g.log_links[6].insert(g.log_links[6].begin(), l);
    }
    const absl::btree_set<int> live_at_end =
        with_low_ready0 ? absl::btree_set<int>{77, 78} : absl::btree_set<int>{77};
    const ScheduleResult sr =
        Schedule(region.sched_block, g, facts, mm, Phase::kSched1, live_at_end);
    ASSERT_GE(sr.trace.size(), 2u);
    std::string step0_dbg;
    for (size_t k = 0; k < sr.trace[0].ready_before_select.size(); ++k) {
      step0_dbg += " (" + std::to_string(sr.trace[0].ready_before_select[k]) + ":" +
                   std::to_string(sr.trace[0].priorities[k]) + ")";
    }
    ASSERT_EQ(sr.trace[0].chosen, 6) << "step0 ready=" << step0_dbg;
    // Inspect `sr.trace[1]` (immediately after `call` + `(use r72)` scheduled):
    // `B` (0), `M` (2), and `H` (4) are all in `ready_before_select`.
    const auto& step1 = sr.trace[1];
    int prio_b = -1;
    int prio_h = -1;
    std::string ready_dbg;
    for (size_t k = 0; k < step1.ready_before_select.size(); ++k) {
      ready_dbg += " (" + std::to_string(step1.ready_before_select[k]) + ":" +
                   std::to_string(step1.priorities[k]) + ")";
      if (step1.ready_before_select[k] == 0) {
        prio_b = step1.priorities[k];
      } else if (step1.ready_before_select[k] == 4) {
        prio_h = step1.priorities[k];
      }
    }
    ASSERT_GE(prio_b, 0) << "ready=" << ready_dbg;
    ASSERT_GE(prio_h, 0) << "ready=" << ready_dbg;
    ASSERT_GT(prio_h, 1) << "ready=" << ready_dbg;
    if (with_low_ready0) {
      // `ready[0]` held `L` (prio 1) while `H` (boosted to `kLaunchPriority`)
      // sat behind it: `B` must NOT inherit `H`'s priority.
      EXPECT_EQ(prio_b, 1) << "ready=" << ready_dbg;
      EXPECT_LT(prio_b, prio_h) << "ready=" << ready_dbg;
    } else {
      // Without `L`, `H` landed directly at `ready[0]`: `B` inherits `prio_h`.
      EXPECT_EQ(prio_b, prio_h) << "ready=" << ready_dbg;
    }
  }
}

TEST(SchedModelTest, PendingFlushMinimalExcessTransferStrategy0) {
  const CompilationProfile prof{.optimize_level = 2, .c_flags = {"-O2"}};
  const MachineModel mm = MachineModel::FromProfile(prof);
  auto build_block = [](int num_memu_loads) {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kGreg;
    pre.sideband.max_regno = 72;
    pre.sideband.basic_block_live_at_start[0] = {4, 5, 6, 29, 31};
    RtlBasicBlock blk;
    blk.id = 0;
    // Earlier store `Store1` precedes a burst of `num_memu_loads` `mem/u` loads
    // and a later store `Store2`. When `num_memu_loads > 32`, `sched2` moves
    // `Store1` down near the loads, causing `Store1` to steal the `> 32` flush
    // on identity re-scheduling unless Strategy 0 transfers minimal excess
    // (`pending_lists_length - 32`) to `Store2`.
    blk.AddPatternOnly("(set (reg:SI 2 v0) (mem:SI (reg/v:SI 4 a0)))");
    blk.AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 2 v0) (const_int 1)))");
    blk.AddPatternOnly(
        "(set (mem:SI (reg/v:SI 5 a1)) (reg:SI 3 v1)) "
        "(expr_list:REG_DEAD (reg/v:SI 5 a1) (expr_list:REG_DEAD (reg:SI 3 v1) (nil)))");
    blk.AddPatternOnly("(set (reg:SI 11 t3) (mem/u:SI (symbol_ref:SI (\"g_tbl\"))))");
    for (int i = 1; i <= num_memu_loads; ++i) {
      blk.AddPatternOnly(
          absl::StrCat("(set (reg:SI 12 t4) (mem/u:SI (const:SI (plus:SI "
                       "(symbol_ref:SI (\"g_tbl\")) (const_int ",
                       i * 4, ")))))"));
      blk.AddPatternOnly(
          "(set (reg:SI 11 t3) (plus:SI (reg:SI 11 t3) (reg:SI 12 t4))) "
          "(expr_list:REG_DEAD (reg:SI 12 t4) (nil))");
    }
    blk.AddPatternOnly(
        "(set (mem:SI (reg/v:SI 6 a2)) (reg:SI 11 t3)) "
        "(expr_list:REG_DEAD (reg/v:SI 6 a2) (expr_list:REG_DEAD (reg:SI 11 t3) (nil)))");
    blk.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 2 v0))");
    blk.AddPatternOnly("(use (reg/i:SI 2 v0))");
    pre.rpo_blocks.push_back(std::move(blk));
    return pre;
  };

  // Positive (`> 32` `mem/u` loads) & Negative (`<= 32` `mem/u` loads):
  // `InvertBlockOrder` recovers a preimage that replays bit-for-bit in GCC 2.7.2.
  for (int num_loads : {36, 8}) {
    const RtlControlFlowGraph pre = build_block(num_loads);
    GccContext ctx;
    FunctionHooks hooks(&ctx);
    ctx.BeginFunction(num_loads > 32 ? "sched_model_flush_s0_pos" : "sched_model_flush_s0_neg");
    hooks.ApplyCompilationProfile(prof);
    ctx.MaterializeFromCfg(pre);
    rtx_equal_function_value_matters = 0;
    hooks.RunScheduleInsns();
    const RtlControlFlowGraph gcc_out =
        ctx.DematerializeToCfg(ctx.GetInsns(), RtlPassKind::kSched2);

    const ParsedSchedRegion region =
        ParseBlockForSchedModel(gcc_out.rpo_blocks[0], 0, Phase::kSched2);
    ASSERT_TRUE(region.valid);
    const RegFacts facts = RegFacts::FromCfg(gcc_out, prof, Phase::kSched2);
    const std::optional<std::vector<int>> inv =
        InvertBlockOrder(region.sched_block, facts, mm, Phase::kSched2, /*live_at_end=*/{2});
    ASSERT_TRUE(inv.has_value()) << "num_loads=" << num_loads;

    RtlControlFlowGraph inv_cfg = gcc_out;
    inv_cfg.pass = RtlPassKind::kGreg;
    std::vector<std::string> reordered;
    reordered.reserve(gcc_out.rpo_blocks[0].instructions.size());
    for (int orig_idx : *inv) {
      reordered.push_back(
          gcc_out.rpo_blocks[0]
              .instructions[region.sched_orig_indices[static_cast<size_t>(orig_idx)]]);
    }
    for (size_t k = region.sched_orig_indices.back() + 1;
         k < gcc_out.rpo_blocks[0].instructions.size(); ++k) {
      reordered.push_back(gcc_out.rpo_blocks[0].instructions[k]);
    }
    inv_cfg.rpo_blocks[0].instructions = std::move(reordered);
    inv_cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    ctx.BeginFunction(num_loads > 32 ? "sched_model_flush_s0_pos_replay"
                                     : "sched_model_flush_s0_neg_replay");
    hooks.ApplyCompilationProfile(prof);
    ctx.MaterializeFromCfg(inv_cfg);
    rtx_equal_function_value_matters = 0;
    hooks.RunScheduleInsns();
    const RtlControlFlowGraph replay = ctx.DematerializeToCfg(ctx.GetInsns(), RtlPassKind::kSched2);
    EXPECT_TRUE(replay.CompareAgainst(gcc_out).MatchesExactly())
        << "num_loads=" << num_loads << ": " << replay.CompareAgainst(gcc_out).mismatch_detail;
  }
}

TEST(SchedModelTest, AlignInvisibleNoConflictClobbersForSched2PositiveAndNegative) {
  // Mirrors `optabs.c:2487-2523` + `sched.c:2616-2704, 3415-3637`: when an
  // invisible `(clobber (reg:DI 10 t2)) (REG_LIBCALL)` is initially placed after
  // `sw $s0` instead of filling the `sp -= 32` / memory-unit stall slot,
  // `IsAchievable(..., kSched2)` is false and
  // `detail::AlignInvisibleNoConflictClobbersForSched2` relocates ONLY the
  // invisible clobber to restore `IsAchievable(..., kSched2) == true` while
  // keeping every visible instruction in exact relative order.
  const CompilationProfile prof{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const MachineModel mm = MachineModel::FromProfile(prof);
  RegFacts facts;
  facts.max_reg_num = 72;

  // Generate an authentic `kSched2`-scheduled block containing a standalone
  // `(clobber (reg:DI 10 t2)) (REG_LIBCALL)` so we know an achievable placement
  // exists, then displace ONLY that clobber into an unachievable slot.
  RtlControlFlowGraph pre;
  pre.pass = RtlPassKind::kGreg;
  RtlBasicBlock b0;
  b0.id = 0;
  b0.AddPatternOnly("(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (const_int 32)))");
  b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 17 s1))");
  b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 16 s0))");
  b0.AddPatternOnly("(clobber (reg:DI 10 t2)) (insn_list:REG_LIBCALL (nil))");
  b0.AddPatternOnly("(set (reg:SI 2 v0) (mem/u:SI (reg:SI 6 a2)))");
  b0.AddPatternOnly(
      "(set (subreg:SI (reg:DI 10 t2) 1) (reg:SI 2 v0)) "
      "(expr_list:REG_NO_CONFLICT (reg:SI 2 v0) (nil))");
  b0.AddPatternOnly(
      "(set (subreg:SI (reg:DI 10 t2) 0) (const_int 0)) "
      "(expr_list:REG_NO_CONFLICT (reg:SI 2 v0) (nil))");
  b0.AddPatternOnly(
      "(set (reg/i:DI 2 v0) (reg:DI 10 t2)) "
      "(expr_list:REG_DEAD (reg:DI 10 t2) (nil))");
  b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
  pre.rpo_blocks.push_back(std::move(b0));

  const ParsedSchedRegion pre_reg = ParseBlockForSchedModel(pre.rpo_blocks[0], 0, Phase::kSched2);
  ASSERT_TRUE(pre_reg.valid);
  const DepGraph g_pre = Analyze(pre_reg.sched_block, facts, mm, Phase::kSched2);
  const ScheduleResult s_pre =
      Schedule(pre_reg.sched_block, g_pre, facts, mm, Phase::kSched2, /*live_at_end=*/{2, 3});
  ASSERT_EQ(s_pre.order.size(), pre_reg.sched_block.size());

  std::vector<Insn> achievable_blk;
  achievable_blk.reserve(s_pre.order.size());
  int clob_ach_pos = -1;
  for (size_t i = 0; i < s_pre.order.size(); ++i) {
    Insn copy = pre_reg.sched_block[static_cast<size_t>(s_pre.order[i])];
    copy.luid = static_cast<int>(i);
    if (copy.pn.pattern.op == RtlOp::kClobber) {
      clob_ach_pos = static_cast<int>(i);
    }
    achievable_blk.push_back(std::move(copy));
  }
  ASSERT_GE(clob_ach_pos, 0);
  ASSERT_TRUE(IsAchievable(achievable_blk, facts, mm, Phase::kSched2, {2, 3}));

  // Negative 1: an already-achievable block returns `std::nullopt`.
  {
    std::vector<uint8_t> mask(achievable_blk.size(), 0);
    mask[static_cast<size_t>(clob_ach_pos)] = 1;
    EXPECT_FALSE(
        detail::AlignInvisibleNoConflictClobbersForSched2(achievable_blk, mask, facts, mm, {2, 3})
            .has_value());
  }

  // Negative 2: all-zero invisible-clobber mask returns `std::nullopt`.
  {
    std::vector<uint8_t> empty_mask(achievable_blk.size(), 0);
    EXPECT_FALSE(detail::AlignInvisibleNoConflictClobbersForSched2(achievable_blk, empty_mask,
                                                                   facts, mm, {2, 3})
                     .has_value());
  }

  // Positive: displace ONLY the invisible clobber right before `(subreg:SI (reg:DI 10 t2) 1)`
  // (where `IsAchievable(..., kSched2)` becomes false), and verify realignment
  // restores `IsAchievable(..., kSched2) == true` while preserving every visible
  // instruction in exact relative order.
  std::vector<Insn> displaced;
  displaced.reserve(achievable_blk.size());
  const Insn clob_insn = achievable_blk[static_cast<size_t>(clob_ach_pos)];
  int displaced_clob_pos = -1;
  for (int i = 0; i < static_cast<int>(achievable_blk.size()); ++i) {
    if (i == clob_ach_pos) {
      continue;
    }
    if (displaced_clob_pos < 0 && achievable_blk[static_cast<size_t>(i)].pn.pattern.IsSet() &&
        achievable_blk[static_cast<size_t>(i)].pn.pattern.SetDest().op == RtlOp::kSubreg) {
      displaced_clob_pos = static_cast<int>(displaced.size());
      displaced.push_back(clob_insn);
    }
    displaced.push_back(achievable_blk[static_cast<size_t>(i)]);
  }
  ASSERT_GE(displaced_clob_pos, 0);
  for (size_t i = 0; i < displaced.size(); ++i) {
    displaced[i].luid = static_cast<int>(i);
  }
  ASSERT_FALSE(IsAchievable(displaced, facts, mm, Phase::kSched2, {2, 3}));

  std::vector<uint8_t> mask(displaced.size(), 0);
  mask[static_cast<size_t>(displaced_clob_pos)] = 1;
  const std::optional<std::vector<int>> perm =
      detail::AlignInvisibleNoConflictClobbersForSched2(displaced, mask, facts, mm, {2, 3});
  ASSERT_TRUE(perm.has_value());
  ASSERT_EQ(perm->size(), displaced.size());
  std::vector<Insn> aligned;
  std::vector<int> vis_before;
  std::vector<int> vis_after;
  for (int i = 0; i < static_cast<int>(displaced.size()); ++i) {
    if (mask[static_cast<size_t>(i)] == 0) {
      vis_before.push_back(i);
    }
  }
  for (size_t pos = 0; pos < perm->size(); ++pos) {
    const int src = (*perm)[pos];
    if (mask[static_cast<size_t>(src)] == 0) {
      vis_after.push_back(src);
    }
    Insn copy = displaced[static_cast<size_t>(src)];
    copy.luid = static_cast<int>(pos);
    aligned.push_back(std::move(copy));
  }
  EXPECT_EQ(vis_after, vis_before);
  EXPECT_TRUE(IsAchievable(aligned, facts, mm, Phase::kSched2, {2, 3}));
}

TEST(SchedModelTest, ExpandUnpairedDisjointExtendRetvalForSched1PositiveAndNegative) {
  // Mirrors `optabs.c:2507-2523` + `sched.c:4803-4818`: disjoint
  // `(clobber (reg:DI dh)) (REG_LIBCALL)` + `(subreg:SI (reg:DI dh) 1/0)`
  // zero-extend writes without `REG_NO_CONFLICT` notes synthesize a synthetic
  // `REG_RETVAL` self-move iff `include_disjoint_extends` is true and no
  // `REG_RETVAL` already pairs the clobber.
  RegFacts facts;
  facts.max_reg_num = 72;
  auto build_block = [&](bool already_has_retval) {
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 3 v1) (mem/u:SI (reg:SI 6 a2)))");
    b0.AddPatternOnly("(clobber (reg:DI 10 t2)) (insn_list:REG_LIBCALL (nil))");
    b0.AddPatternOnly("(set (subreg:SI (reg:DI 10 t2) 1) (reg:SI 3 v1))");
    b0.AddPatternOnly("(set (subreg:SI (reg:DI 10 t2) 0) (const_int 0))");
    if (already_has_retval) {
      b0.AddPatternOnly("(set (reg:DI 10 t2) (reg:DI 10 t2)) (insn_list:REG_RETVAL (nil))");
    }
    b0.AddPatternOnly("(set (reg/i:DI 2 v0) (reg:DI 10 t2))");
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    return ParseBlockForSchedModel(b0, 0, Phase::kSched1);
  };

  const ParsedSchedRegion unpaired = build_block(/*already_has_retval=*/false);
  ASSERT_TRUE(unpaired.valid);
  std::vector<Insn> exp_insns;
  RegFacts exp_facts;
  std::vector<int> exp_to_orig;
  // Negative 1: default `include_disjoint_extends = false` returns false.
  EXPECT_FALSE(detail::TryExpandUnpairedNoConflictRetvalForSched1(
      unpaired.sched_block, facts, &exp_insns, &exp_facts, &exp_to_orig,
      /*include_disjoint_extends=*/false));
  // Positive: `include_disjoint_extends = true` synthesizes one `REG_RETVAL` self-move.
  ASSERT_TRUE(detail::TryExpandUnpairedNoConflictRetvalForSched1(
      unpaired.sched_block, facts, &exp_insns, &exp_facts, &exp_to_orig,
      /*include_disjoint_extends=*/true));
  EXPECT_EQ(exp_insns.size(), unpaired.sched_block.size() + 1);
  EXPECT_EQ(exp_to_orig.size(), exp_insns.size());
  bool saw_synth_retval = false;
  for (const Insn& in : exp_insns) {
    if (in.pn.pattern.IsSet() && in.pn.pattern.SetDest() == in.pn.pattern.SetSrc() &&
        in.pn.pattern.SetDest().mode == RtlMachineMode::kDi) {
      for (const RtlRegNote& n : in.pn.reg_notes) {
        if (n.kind == RtlMachineMode::kRegRetval) saw_synth_retval = true;
      }
    }
  }
  EXPECT_TRUE(saw_synth_retval);

  // Negative 2: already-paired `REG_RETVAL` returns false.
  const ParsedSchedRegion paired = build_block(/*already_has_retval=*/true);
  ASSERT_TRUE(paired.valid);
  EXPECT_FALSE(detail::TryExpandUnpairedNoConflictRetvalForSched1(
      paired.sched_block, facts, &exp_insns, &exp_facts, &exp_to_orig,
      /*include_disjoint_extends=*/true));

  // Negative 3: when `REG_NO_CONFLICT` allocates `src == target_r` (e.g.,
  // `reg:DI 4 a0` reading `reg:SI 4 a0`), `word0` reading `target_r` must NOT
  // terminate the scan before inspecting the already-present `REG_RETVAL` at
  // `word0 + 1`.
  {
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(clobber (reg:DI 4 a0)) (insn_list:REG_LIBCALL (nil))");
    b0.AddPatternOnly(
        "(set (subreg:SI (reg:DI 4 a0) 1) (reg:SI 4 a0)) "
        "(expr_list:REG_NO_CONFLICT (reg:SI 4 a0) (nil))");
    b0.AddPatternOnly(
        "(set (subreg:SI (reg:DI 4 a0) 0) (ashiftrt:SI (reg:SI 4 a0) (const_int 31))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_NO_CONFLICT (reg:SI 4 a0) (nil)))");
    b0.AddPatternOnly(
        "(set (reg:DI 4 a0) (reg:DI 4 a0)) "
        "(insn_list:REG_RETVAL (expr_list:REG_EQUAL (sign_extend:DI (reg:SI 4 a0)) (nil)))");
    b0.AddPatternOnly("(set (reg/i:DI 2 v0) (reg:DI 4 a0))");
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    const ParsedSchedRegion overlap_paired = ParseBlockForSchedModel(b0, 0, Phase::kSched2);
    ASSERT_TRUE(overlap_paired.valid);
    EXPECT_FALSE(detail::TryExpandUnpairedNoConflictRetvalForSched1(
        overlap_paired.sched_block, facts, &exp_insns, &exp_facts, &exp_to_orig,
        /*include_disjoint_extends=*/true));
  }
}

TEST(SchedModelTest, ExpandUnpairedDisjointExtendRetvalWidenedLowWordForms) {
  // Mirrors `optabs.c:2429-2526`, `expr.c:940-985`, and `config/mips/mips.md:2160-2460`:
  // after `combine`, disjoint `emit_no_conflict_block` low-word `subreg 1`
  // writes include `ashiftrt:SI (reg:SI) 16|24` (`extendhidi2`/`extendqidi2`)
  // as well as zero-extend-only forms (`zero_extend`, non-volatile `mem:SI`,
  // `and:SI ... 255|65535`) gated on `word0 == (const_int 0)`.
  RegFacts facts;
  facts.max_reg_num = 72;
  auto run_case = [&](const std::string& word1_rhs, const std::string& word0_rhs) {
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(clobber (reg:DI 10 t2)) (insn_list:REG_LIBCALL (nil))");
    b0.AddPatternOnly("(set (subreg:SI (reg:DI 10 t2) 1) " + word1_rhs + ")");
    b0.AddPatternOnly("(set (subreg:SI (reg:DI 10 t2) 0) " + word0_rhs + ")");
    b0.AddPatternOnly("(set (reg/i:DI 2 v0) (reg:DI 10 t2))");
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    const ParsedSchedRegion reg = ParseBlockForSchedModel(b0, 0, Phase::kSched1);
    EXPECT_TRUE(reg.valid);
    std::vector<Insn> exp_insns;
    RegFacts exp_facts;
    std::vector<int> exp_to_orig;
    return detail::TryExpandUnpairedNoConflictRetvalForSched1(reg.sched_block, facts, &exp_insns,
                                                              &exp_facts, &exp_to_orig,
                                                              /*include_disjoint_extends=*/true);
  };

  // Positives: `extendqidi2` (`ashiftrt 24` + sign fill), `extendhidi2` (`ashiftrt 16`),
  // `zero_extend:SI (mem:QI ...)` with zero high word, `and:SI ... 255` with zero high word,
  // `loop.c`-hoisted `SImode` sign-bit register for `word0`, CSE-split `(reg:SI 17 s1)` +
  // `(ashiftrt:SI (reg:SI 19 s3) 31)`, and stack-spill `(mem:SI ...)` + `(ashiftrt:SI ... 31)`.
  EXPECT_TRUE(run_case("(ashiftrt:SI (reg:SI 3 v1) (const_int 24))",
                       "(ashiftrt:SI (reg:SI 3 v1) (const_int 31))"));
  EXPECT_TRUE(run_case("(ashiftrt:SI (reg:SI 3 v1) (const_int 16))", "(const_int 0)"));
  EXPECT_TRUE(run_case("(zero_extend:SI (mem:QI (reg:SI 6 a2)))", "(const_int 0)"));
  EXPECT_TRUE(run_case("(and:SI (reg:SI 3 v1) (const_int 255))", "(const_int 0)"));
  EXPECT_TRUE(run_case("(reg:SI 3 v1)", "(reg:SI 4 a0)"));
  EXPECT_TRUE(run_case("(ashiftrt:SI (reg:SI 3 v1) (const_int 16))", "(reg:SI 4 a0)"));
  EXPECT_TRUE(run_case("(reg:SI 17 s1)", "(ashiftrt:SI (reg:SI 19 s3) (const_int 31))"));
  EXPECT_TRUE(run_case("(mem:SI (plus:SI (reg:SI 29 sp) (const_int 108)))",
                       "(ashiftrt:SI (reg:SI 24 t8) (const_int 31))"));

  // Negatives: zero-extend-only low word paired with sign-extension or hoisted `SImode`
  // high word, volatile `mem/v:QI` or `mem/v:SI` load, and non-extend shift amount (`8`).
  EXPECT_FALSE(run_case("(zero_extend:SI (mem:QI (reg:SI 6 a2)))",
                        "(ashiftrt:SI (reg:SI 3 v1) (const_int 31))"));
  EXPECT_FALSE(run_case("(zero_extend:SI (mem:QI (reg:SI 6 a2)))", "(reg:SI 4 a0)"));
  EXPECT_FALSE(run_case("(zero_extend:SI (mem/v:QI (reg:SI 6 a2)))", "(const_int 0)"));
  EXPECT_FALSE(run_case("(mem/v:SI (plus:SI (reg:SI 29 sp) (const_int 108)))",
                        "(ashiftrt:SI (reg:SI 24 t8) (const_int 31))"));
  EXPECT_FALSE(run_case("(ashiftrt:SI (reg:SI 3 v1) (const_int 8))", "(const_int 0)"));
}

TEST(SchedModelTest, AlignNoConflictClobberAcrossPendingFlushShiftPositiveAndNegative) {
  // Mirrors `sched.c:1735-1774` (`flush_pending_lists`, `> 32` pending memory
  // ops) + `sched.c:2580-2704` (`insn_queue`) + `optabs.c:2485-2526`: when a
  // `kSched2` block has `> 32` `MEM` ops and an invisible `(clobber (reg:DI))`
  // marker is displaced out of its `sched2`-achievable slot,
  // `AlignInvisibleNoConflictClobbersForSched2` (using
  // `TryAdvanceQueueUntilInsnReady` and `may_have_pending_flush_shift`) must
  // restore `IsAchievable == true` while preserving visible relative order
  // (positive), and return `std::nullopt` when the visible schedule itself
  // violates a data dependence (negative).
  CompilationProfile prof;
  prof.optimize_level = 2;
  prof.c_flags = {"-O2", "-mips2", "-mcpu=r4000"};
  const MachineModel mm = MachineModel::FromProfile(prof);
  RegFacts facts;
  facts.max_reg_num = 72;

  RtlBasicBlock b0;
  b0.id = 0;
  b0.AddPatternOnly("(clobber (reg:DI 10 t2)) (insn_list:REG_LIBCALL (nil))");
  b0.AddPatternOnly("(set (reg:SI 2 v0) (mem/u:SI (reg:SI 6 a2)))");
  b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -192)))");
  for (int i = 0; i < 34; ++i) {
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int " +
                      std::to_string(16 + i * 4) + "))) (reg:SI 4 a0))");
  }
  b0.AddPatternOnly(
      "(set (subreg:SI (reg:DI 10 t2) 1) (reg:SI 2 v0)) "
      "(expr_list:REG_NO_CONFLICT (reg:SI 2 v0) (nil))");
  b0.AddPatternOnly(
      "(set (subreg:SI (reg:DI 10 t2) 0) (const_int 0)) "
      "(expr_list:REG_NO_CONFLICT (reg:SI 2 v0) (nil))");
  b0.AddPatternOnly(
      "(set (reg:DI 12 t4) (reg:DI 10 t2)) (expr_list:REG_DEAD (reg:DI 10 t2) (nil))");
  b0.AddPatternOnly(
      "(set (reg/i:DI 2 v0) (reg:DI 12 t4)) "
      "(expr_list:REG_DEAD (reg:DI 12 t4) (nil))");
  b0.AddPatternOnly("(use (reg/i:DI 2 v0))");

  const ParsedSchedRegion pre_reg = ParseBlockForSchedModel(b0, 0, Phase::kSched2);
  ASSERT_TRUE(pre_reg.valid);
  const DepGraph g_pre = Analyze(pre_reg.sched_block, facts, mm, Phase::kSched2);
  const ScheduleResult s_pre =
      Schedule(pre_reg.sched_block, g_pre, facts, mm, Phase::kSched2, /*live_at_end=*/{2, 3});
  ASSERT_EQ(s_pre.order.size(), pre_reg.sched_block.size());

  std::vector<Insn> ach;
  int clob_pos = -1;
  for (size_t i = 0; i < s_pre.order.size(); ++i) {
    Insn cp = pre_reg.sched_block[static_cast<size_t>(s_pre.order[i])];
    cp.luid = static_cast<int>(i);
    if (cp.pn.pattern.op == RtlOp::kClobber) clob_pos = static_cast<int>(i);
    ach.push_back(std::move(cp));
  }
  ASSERT_GE(clob_pos, 0);
  ASSERT_TRUE(IsAchievable(ach, facts, mm, Phase::kSched2, {2, 3}));

  // Displace the invisible clobber right before `(subreg:SI (reg:DI 10 t2) 1)`.
  std::vector<Insn> displaced;
  const Insn clob_insn = ach[static_cast<size_t>(clob_pos)];
  int displaced_clob = -1;
  for (int i = 0; i < static_cast<int>(ach.size()); ++i) {
    if (i == clob_pos) continue;
    if (displaced_clob < 0 && ach[static_cast<size_t>(i)].pn.pattern.IsSet() &&
        ach[static_cast<size_t>(i)].pn.pattern.SetDest().op == RtlOp::kSubreg) {
      displaced_clob = static_cast<int>(displaced.size());
      displaced.push_back(clob_insn);
    }
    displaced.push_back(ach[static_cast<size_t>(i)]);
  }
  ASSERT_GE(displaced_clob, 0);
  for (size_t i = 0; i < displaced.size(); ++i) displaced[i].luid = static_cast<int>(i);
  ASSERT_FALSE(IsAchievable(displaced, facts, mm, Phase::kSched2, {2, 3}));

  // Positive: realignment restores `kSched2` achievability and visible order.
  std::vector<uint8_t> mask(displaced.size(), 0);
  mask[static_cast<size_t>(displaced_clob)] = 1;
  const std::optional<std::vector<int>> perm =
      detail::AlignInvisibleNoConflictClobbersForSched2(displaced, mask, facts, mm, {2, 3});
  ASSERT_TRUE(perm.has_value());
  std::vector<Insn> aligned;
  std::vector<int> vis_before;
  std::vector<int> vis_after;
  for (int i = 0; i < static_cast<int>(displaced.size()); ++i) {
    if (mask[static_cast<size_t>(i)] == 0) vis_before.push_back(i);
  }
  for (size_t i = 0; i < perm->size(); ++i) {
    const int src = (*perm)[i];
    if (mask[static_cast<size_t>(src)] == 0) vis_after.push_back(src);
    Insn cp = displaced[static_cast<size_t>(src)];
    cp.luid = static_cast<int>(i);
    aligned.push_back(std::move(cp));
  }
  EXPECT_EQ(vis_after, vis_before);
  EXPECT_TRUE(IsAchievable(aligned, facts, mm, Phase::kSched2, {2, 3}));

  // Negative: placing an independent backward-prio-1 insn `(set t0 1)` right
  // before `(use v0)` (ahead of backward-prio-6 `(set v0 t4)` in GCC 2.7.2's
  // backward `schedule_block` order) creates an unachievable visible schedule,
  // so `AlignInvisibleNoConflictClobbersForSched2` returns `nullopt`.
  std::vector<Insn> broken = displaced;
  broken.insert(broken.end() - 1, MakeInsn("(set (reg:SI 8 t0) (const_int 1))", 0));
  for (size_t i = 0; i < broken.size(); ++i) broken[i].luid = static_cast<int>(i);
  std::vector<uint8_t> broken_mask(broken.size(), 0);
  broken_mask[static_cast<size_t>(displaced_clob)] = 1;
  EXPECT_FALSE(
      detail::AlignInvisibleNoConflictClobbersForSched2(broken, broken_mask, facts, mm, {2, 3})
          .has_value());
}

TEST(SchedModelTest, AlignInvisibleNoConflictClobbersPrefersLateMemUsePositiveAndNegative) {
  // Mirrors `reload1.c:2928-2970` + `sched.c:3415-3611`: an invisible
  // `(use (mem:DI [sp+32]))` emitted right before a subword store to `[sp+36]`
  // shares max backward `PotentialHazard` with earlier independent ALU insns;
  // `AlignInvisibleNoConflictClobbersForSched2` must try `prefer_late_uses = true`
  // first so `(use (mem:DI [sp+32]))` stays late at its subword store rather
  // than hoisting above unrelated ALU ops (positive), and return `nullopt` when
  // visible order violates a RAW dependence (negative).
  CompilationProfile prof;
  prof.optimize_level = 2;
  prof.c_flags = {"-O2", "-mips2", "-mcpu=r4000"};
  const MachineModel mm = MachineModel::FromProfile(prof);
  RegFacts facts;
  facts.max_reg_num = 72;

  RtlBasicBlock b0;
  b0.id = 0;
  b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -64)))");
  b0.AddPatternOnly(
      "(clobber (mem:DI (plus:SI (reg:SI 29 sp) (const_int 32)))) (insn_list:REG_LIBCALL (nil))");
  b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 8))))");
  b0.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 8 t0) (const_int 2)))");
  b0.AddPatternOnly("(set (reg:SI 10 t2) (const_int 7))");
  b0.AddPatternOnly("(set (reg:SI 13 t5) (mult:SI (reg:SI 5 a1) (reg:SI 6 a2)))");
  b0.AddPatternOnly("(use (mem:DI (plus:SI (reg:SI 29 sp) (const_int 32))))");
  b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 13 t5))");
  b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:SI 13 t5))");
  b0.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 13 t5))");
  b0.AddPatternOnly("(use (reg/i:SI 2 v0))");

  const ParsedSchedRegion pre_reg = ParseBlockForSchedModel(b0, 0, Phase::kSched2);
  ASSERT_TRUE(pre_reg.valid);
  const DepGraph g_pre = Analyze(pre_reg.sched_block, facts, mm, Phase::kSched2);
  const ScheduleResult s_pre =
      Schedule(pre_reg.sched_block, g_pre, facts, mm, Phase::kSched2, /*live_at_end=*/{2});
  ASSERT_EQ(s_pre.order.size(), pre_reg.sched_block.size());

  std::vector<Insn> ach;
  int use_pos = -1;
  int clob_pos = -1;
  for (size_t i = 0; i < s_pre.order.size(); ++i) {
    Insn cp = pre_reg.sched_block[static_cast<size_t>(s_pre.order[i])];
    cp.luid = static_cast<int>(i);
    if (cp.pn.pattern.op == RtlOp::kClobber) clob_pos = static_cast<int>(i);
    if (cp.pn.pattern.op == RtlOp::kUse && cp.pn.pattern.children[0].op == RtlOp::kMem) {
      use_pos = static_cast<int>(i);
    }
    ach.push_back(std::move(cp));
  }
  ASSERT_GE(clob_pos, 0);
  ASSERT_GT(use_pos, clob_pos);
  ASSERT_TRUE(IsAchievable(ach, facts, mm, Phase::kSched2, {2}));

  // Displace `(clobber (mem:DI [sp+32]))` and `(use (mem:DI [sp+32]))` (both
  // backward prio 1) immediately before `sw [sp+36]` (after prio-2 `t1 = t0 + 2`),
  // making `kSched2` unachievable (`prio(t1) = 2 > prio(use) = 1`). Once `t1`
  // is scheduled, `(use (mem:DI [sp+32]))` ties with `t5`/`t2`/`t0` at prio 1,
  // so `AlignInvisibleNoConflictClobbersForSched2` with `prefer_late_uses = true`
  // keeps `(use (mem:DI [sp+32]))` late (immediately before `t1`, after `t5`/`t2`)
  // instead of hoisting it ahead of earlier prio-1 ALU/load insns.
  std::vector<Insn> displaced;
  const Insn clob_insn = ach[static_cast<size_t>(clob_pos)];
  const Insn use_insn = ach[static_cast<size_t>(use_pos)];
  int displaced_clob = -1;
  int displaced_use = -1;
  for (int i = 0; i < static_cast<int>(ach.size()); ++i) {
    if (i == clob_pos || i == use_pos) continue;
    if (displaced_clob < 0 && ach[static_cast<size_t>(i)].pn.pattern.ToGccPrintRtlString().find(
                                  "(const_int 36)") != std::string::npos) {
      displaced_clob = static_cast<int>(displaced.size());
      displaced.push_back(clob_insn);
      displaced_use = static_cast<int>(displaced.size());
      displaced.push_back(use_insn);
    }
    displaced.push_back(ach[static_cast<size_t>(i)]);
  }
  ASSERT_GE(displaced_clob, 0);
  ASSERT_GE(displaced_use, 0);
  for (size_t i = 0; i < displaced.size(); ++i) displaced[i].luid = static_cast<int>(i);
  ASSERT_FALSE(IsAchievable(displaced, facts, mm, Phase::kSched2, {2}));

  std::vector<uint8_t> mask(displaced.size(), 0);
  mask[static_cast<size_t>(displaced_clob)] = 1;
  mask[static_cast<size_t>(displaced_use)] = 1;
  const std::optional<std::vector<int>> perm =
      detail::AlignInvisibleNoConflictClobbersForSched2(displaced, mask, facts, mm, {2});
  ASSERT_TRUE(perm.has_value());
  std::vector<Insn> aligned;
  std::vector<int> vis_before;
  std::vector<int> vis_after;
  int aligned_clob = -1;
  int aligned_use = -1;
  int aligned_t1 = -1;
  int aligned_t2 = -1;
  int aligned_store36 = -1;
  for (int i = 0; i < static_cast<int>(displaced.size()); ++i) {
    if (mask[static_cast<size_t>(i)] == 0) vis_before.push_back(i);
  }
  for (size_t i = 0; i < perm->size(); ++i) {
    const int src = (*perm)[i];
    if (mask[static_cast<size_t>(src)] == 0) vis_after.push_back(src);
    if (src == displaced_clob) aligned_clob = static_cast<int>(i);
    if (src == displaced_use) aligned_use = static_cast<int>(i);
    Insn cp = displaced[static_cast<size_t>(src)];
    const std::string s = cp.pn.pattern.ToGccPrintRtlString();
    if (s.find("(reg:SI 9 t1)") != std::string::npos) aligned_t1 = static_cast<int>(i);
    if (s.find("(reg:SI 10 t2)") != std::string::npos) aligned_t2 = static_cast<int>(i);
    if (s.find("(const_int 36)") != std::string::npos) aligned_store36 = static_cast<int>(i);
    cp.luid = static_cast<int>(i);
    aligned.push_back(std::move(cp));
  }
  ASSERT_GE(aligned_clob, 0);
  ASSERT_GE(aligned_use, 0);
  ASSERT_GE(aligned_t1, 0);
  ASSERT_GE(aligned_t2, 0);
  ASSERT_GE(aligned_store36, 0);
  EXPECT_EQ(vis_after, vis_before);
  EXPECT_LT(aligned_clob, aligned_use);
  EXPECT_GT(aligned_use, aligned_t2);
  EXPECT_EQ(aligned_use + 1, aligned_t1);
  EXPECT_LT(aligned_use, aligned_store36);
  EXPECT_TRUE(IsAchievable(aligned, facts, mm, Phase::kSched2, {2}));

  // Negative: breaking RAW order on `(set v0 t5)` vs `(set t5 (mult ...))`
  // causes `AlignInvisibleNoConflictClobbersForSched2` to return `nullopt`.
  std::vector<Insn> broken = displaced;
  int mul_idx = -1;
  int mv_idx = -1;
  for (int i = 0; i < static_cast<int>(broken.size()); ++i) {
    const std::string s = broken[static_cast<size_t>(i)].pn.pattern.ToGccPrintRtlString();
    if (s.find("(mult:SI") != std::string::npos) mul_idx = i;
    if (s.find("(reg/i:SI 2 v0) (reg:SI 13 t5)") != std::string::npos) mv_idx = i;
  }
  ASSERT_GE(mul_idx, 0);
  ASSERT_GT(mv_idx, mul_idx);
  std::swap(broken[static_cast<size_t>(mul_idx)], broken[static_cast<size_t>(mv_idx)]);
  for (size_t i = 0; i < broken.size(); ++i) broken[i].luid = static_cast<int>(i);
  EXPECT_FALSE(
      detail::AlignInvisibleNoConflictClobbersForSched2(broken, mask, facts, mm, {2}).has_value());
}

TEST(SchedModelTest, PendingFlushDissolutionAndPrologueTopFallbackPositiveAndNegative) {
  // Mirrors `sched.c:1735-1774` (`flush_pending_lists`, `> 32` pending memory
  // ops) + `function.c:5516-5611` + `config/mips/mips.c:4614-4821, 4891-5063`:
  // when a `kSched2` block has `> 32` `MEM` ops with prologue saves and a
  // post-flush `MEM` read hoisted above the flush barrier hub by `sched2`,
  // `InvertBlockOrder` (via pending-flush Strategies 0a/1d and the canonical
  // descending prologue-top retry) recovers an exact replayable preimage
  // (positive), whereas a RAW-violating target schedule returns `std::nullopt`
  // (negative).
  CompilationProfile prof;
  prof.optimize_level = 2;
  prof.c_flags = {"-O2", "-mips2", "-mcpu=r4000"};
  const MachineModel mm = MachineModel::FromProfile(prof);
  RegFacts facts;
  facts.max_reg_num = 72;

  RtlBasicBlock b0;
  b0.id = 0;
  b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -256)))");
  // Canonical descending GP + FP prologue saves (`mips.c:4891-5063`).
  b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 244))) (reg:SI 31 ra))");
  b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 240))) (reg:SI 23 s7))");
  b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 236))) (reg:SI 22 s6))");
  b0.AddPatternOnly("(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 224))) (reg:DF 52 $f20))");
  // 31 independent stores into `[a1 + 4*i]` push `pending_lists_length` past 32.
  for (int i = 0; i < 31; ++i) {
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 5 a1) (const_int " + std::to_string(i * 4) +
                      "))) (reg:SI 4 a0))");
  }
  // Post-flush independent read from unchanging `[a2 + 0]` that `sched2` can
  // hoist ahead of the flush hub while sinking prologue saves.
  b0.AddPatternOnly("(set (reg:SI 8 t0) (mem/u:SI (reg:SI 6 a2)))");
  b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (const_int 7)))");
  b0.AddPatternOnly("(use (reg/i:SI 2 v0))");

  const ParsedSchedRegion pre = ParseBlockForSchedModel(b0, 0, Phase::kSched2);
  ASSERT_TRUE(pre.valid);
  const DepGraph g_pre = Analyze(pre.sched_block, facts, mm, Phase::kSched2);
  const ScheduleResult s_pre =
      Schedule(pre.sched_block, g_pre, facts, mm, Phase::kSched2, /*live_at_end=*/{2});
  ASSERT_EQ(s_pre.order.size(), pre.sched_block.size());

  std::vector<Insn> target;
  for (size_t i = 0; i < s_pre.order.size(); ++i) {
    Insn cp = pre.sched_block[static_cast<size_t>(s_pre.order[i])];
    cp.luid = static_cast<int>(i);
    target.push_back(std::move(cp));
  }

  // Positive: `InvertBlockOrder` recovers a preimage whose forward `kSched2`
  // schedule replays `target` identically.
  const std::optional<std::vector<int>> inv =
      InvertBlockOrder(target, facts, mm, Phase::kSched2, /*live_at_end=*/{2});
  ASSERT_TRUE(inv.has_value());
  ASSERT_EQ(inv->size(), target.size());
  std::vector<Insn> cand;
  for (size_t i = 0; i < inv->size(); ++i) {
    Insn cp = target[static_cast<size_t>((*inv)[i])];
    cp.luid = static_cast<int>(i);
    cand.push_back(std::move(cp));
  }
  const DepGraph g_cand = Analyze(cand, facts, mm, Phase::kSched2);
  const ScheduleResult replay =
      Schedule(cand, g_cand, facts, mm, Phase::kSched2, /*live_at_end=*/{2});
  ASSERT_EQ(replay.order.size(), target.size());
  for (size_t i = 0; i < target.size(); ++i) {
    EXPECT_EQ((*inv)[static_cast<size_t>(replay.order[i])], static_cast<int>(i));
  }

  // Negative: moving `(set v0 (+ t0 7))` ahead of `(set t0 (mem/u [a2]))`
  // creates a RAW-violating schedule that cannot be inverted.
  std::vector<Insn> uninvertible = target;
  int load_pos = -1;
  int add_pos = -1;
  for (int i = 0; i < static_cast<int>(uninvertible.size()); ++i) {
    const std::string s = uninvertible[static_cast<size_t>(i)].pn.pattern.ToGccPrintRtlString();
    if (s.find("(reg:SI 8 t0) (mem/u:SI") != std::string::npos) load_pos = i;
    if (s.find("(plus:SI (reg:SI 8 t0)") != std::string::npos) add_pos = i;
  }
  ASSERT_GE(load_pos, 0);
  ASSERT_GT(add_pos, load_pos);
  std::swap(uninvertible[static_cast<size_t>(load_pos)],
            uninvertible[static_cast<size_t>(add_pos)]);
  for (size_t i = 0; i < uninvertible.size(); ++i) uninvertible[i].luid = static_cast<int>(i);
  EXPECT_FALSE(InvertBlockOrder(uninvertible, facts, mm, Phase::kSched2, {2}).has_value());
}

TEST(SchedModelTest,
     AlignInvisibleNoConflictClobbersHoistsEarlyBeforeLateFallbackPositiveAndNegative) {
  // Mirrors `reload1.c:2928-2934`, `optabs.c:2487-2493, 2520-2523`, and
  // `sched.c:2428, 3566`: displacing an unconstrained `optabs.c`
  // `(clobber (reg:DI 6 a2))` (`REG_LIBCALL`, empty `LOG_LINKS`) late
  // immediately before `(subreg:SI (reg:DI 6 a2) 1)` makes `kSched2`
  // unachievable. Trying `kBoundedOnly`/`kNone` ahead of `kAllInvisible`
  // hoists the unconstrained `REG_LIBCALL` clobber back early (matching
  // `sched1` placement) while preserving visible order and restoring `kSched2`
  // achievability (positive), whereas breaking RAW visible order returns
  // `std::nullopt` (negative).
  CompilationProfile prof;
  prof.optimize_level = 2;
  prof.c_flags = {"-O2", "-mips2", "-mcpu=r4000"};
  const MachineModel mm = MachineModel::FromProfile(prof);
  RegFacts facts;
  facts.max_reg_num = 72;

  RtlBasicBlock b0;
  b0.id = 0;
  b0.AddPatternOnly("(set (reg:SI 13 t5) (mult:SI (reg:SI 4 a0) (reg:SI 5 a1)))");
  b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (reg:SI 16 s0)))");
  b0.AddPatternOnly("(set (reg:SI 10 t2) (plus:SI (reg:SI 5 a1) (const_int 1)))");
  b0.AddPatternOnly("(clobber (reg:DI 6 a2)) (expr_list:REG_LIBCALL (const_int 0) (nil))");
  b0.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 8 t0) (const_int 2)))");
  b0.AddPatternOnly("(set (subreg:SI (reg:DI 6 a2) 1) (reg:SI 9 t1))");
  b0.AddPatternOnly("(set (subreg:SI (reg:DI 6 a2) 0) (ashiftrt:SI (reg:SI 9 t1) (const_int 31)))");
  b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:DI 6 a2))");
  b0.AddPatternOnly("(set (reg:SI 10 t2) (plus:SI (reg:SI 10 t2) (reg:SI 13 t5)))");
  b0.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 10 t2))");
  b0.AddPatternOnly("(use (reg/i:SI 2 v0))");

  const ParsedSchedRegion pre = ParseBlockForSchedModel(b0, 0, Phase::kSched2);
  ASSERT_TRUE(pre.valid);
  const DepGraph g_pre = Analyze(pre.sched_block, facts, mm, Phase::kSched2);
  const ScheduleResult s_pre =
      Schedule(pre.sched_block, g_pre, facts, mm, Phase::kSched2, /*live_at_end=*/{2});
  ASSERT_EQ(s_pre.order.size(), pre.sched_block.size());
  std::vector<Insn> ach;
  int clob_pos = -1;
  int subreg_pos = -1;
  for (size_t i = 0; i < s_pre.order.size(); ++i) {
    Insn cp = pre.sched_block[static_cast<size_t>(s_pre.order[i])];
    cp.luid = static_cast<int>(i);
    if (cp.pn.pattern.op == RtlOp::kClobber) clob_pos = static_cast<int>(i);
    if (cp.pn.pattern.ToGccPrintRtlString().find("(subreg:SI (reg:DI 6 a2) 1)") !=
        std::string::npos) {
      subreg_pos = static_cast<int>(i);
    }
    ach.push_back(std::move(cp));
  }
  ASSERT_GE(clob_pos, 0);
  ASSERT_GT(subreg_pos, clob_pos + 1);
  ASSERT_TRUE(IsAchievable(ach, facts, mm, Phase::kSched2, /*live_at_end=*/{2}));

  // Displace `(clobber (reg:DI 6 a2))` immediately before `(subreg:SI (reg:DI 6 a2) 1)`
  // (after higher-priority `t1 = t0 + 2`) so `kSched2` is unachievable.
  std::vector<Insn> displaced;
  int displaced_clob = -1;
  for (int i = 0; i < static_cast<int>(ach.size()); ++i) {
    if (i == clob_pos) continue;
    if (i == subreg_pos) {
      displaced_clob = static_cast<int>(displaced.size());
      displaced.push_back(ach[static_cast<size_t>(clob_pos)]);
    }
    displaced.push_back(ach[static_cast<size_t>(i)]);
  }
  ASSERT_GE(displaced_clob, 0);
  for (size_t i = 0; i < displaced.size(); ++i) displaced[i].luid = static_cast<int>(i);
  std::vector<uint8_t> mask(displaced.size(), 0);
  mask[static_cast<size_t>(displaced_clob)] = 1;
  EXPECT_FALSE(IsAchievable(displaced, facts, mm, Phase::kSched2, /*live_at_end=*/{2}));

  // Positive: alignment repositions `(clobber (reg:DI 6 a2))` while preserving
  // visible order and restoring `kSched2` achievability.
  const std::optional<std::vector<int>> perm = detail::AlignInvisibleNoConflictClobbersForSched2(
      displaced, mask, facts, mm, /*live_at_end=*/{2});
  ASSERT_TRUE(perm.has_value());
  ASSERT_EQ(perm->size(), displaced.size());
  std::vector<Insn> aligned;
  std::vector<int> vis_before;
  std::vector<int> vis_after;
  int aligned_clob = -1;
  int aligned_subreg = -1;
  for (int i = 0; i < static_cast<int>(displaced.size()); ++i) {
    if (mask[static_cast<size_t>(i)] == 0) vis_before.push_back(i);
  }
  for (size_t i = 0; i < perm->size(); ++i) {
    const int src = (*perm)[i];
    if (mask[static_cast<size_t>(src)] == 0) vis_after.push_back(src);
    if (src == displaced_clob) aligned_clob = static_cast<int>(i);
    Insn cp = displaced[static_cast<size_t>(src)];
    if (cp.pn.pattern.ToGccPrintRtlString().find("(subreg:SI (reg:DI 6 a2) 1)") !=
        std::string::npos) {
      aligned_subreg = static_cast<int>(i);
    }
    cp.luid = static_cast<int>(i);
    aligned.push_back(std::move(cp));
  }
  EXPECT_EQ(vis_after, vis_before);
  ASSERT_GE(aligned_clob, 0);
  EXPECT_LT(aligned_clob, aligned_subreg - 1);
  EXPECT_TRUE(IsAchievable(aligned, facts, mm, Phase::kSched2, /*live_at_end=*/{2}));

  // Negative: breaking RAW order on `(set t5 (mult ...))` vs `(set t2 (+ t2 t5))`
  // causes alignment to return `std::nullopt`.
  std::vector<Insn> broken = displaced;
  int mul_idx = -1;
  int add_idx = -1;
  for (int i = 0; i < static_cast<int>(broken.size()); ++i) {
    const std::string s = broken[static_cast<size_t>(i)].pn.pattern.ToGccPrintRtlString();
    if (s.find("(mult:SI") != std::string::npos) mul_idx = i;
    if (s.find("(reg:SI 13 t5))") != std::string::npos && s.find("(plus:SI") != std::string::npos) {
      add_idx = i;
    }
  }
  ASSERT_GE(mul_idx, 0);
  ASSERT_GT(add_idx, mul_idx);
  std::swap(broken[static_cast<size_t>(mul_idx)], broken[static_cast<size_t>(add_idx)]);
  for (size_t i = 0; i < broken.size(); ++i) broken[i].luid = static_cast<int>(i);
  EXPECT_FALSE(detail::AlignInvisibleNoConflictClobbersForSched2(broken, mask, facts, mm,
                                                                 /*live_at_end=*/{2})
                   .has_value());
}

TEST(SchedModelTest,
     AlignInvisibleNoConflictClobbersPostCallCallOnlyDepsAndUseOrderPositiveAndNegative) {
  // Mirrors `sched.c:2223-2257`, `reload1.c:2928-2934`, and
  // `optabs.c:2487-2493`: post-call invisible `(clobber (reg:DI ...))` and
  // `(use (mem:DI ...))` markers whose `LOG_LINKS` depend only on a `CALL_INSN`
  // (or each other) hoist immediately after the `CALL_INSN` ahead of later
  // post-call visible ops, with `kClobber` ordered before `kUse` in forward
  // order (positive). When `(clobber (reg:DI ...))` instead depends on a real
  // post-call visible write to the same register, it cannot hoist ahead of that
  // visible producer (negative).
  CompilationProfile prof;
  prof.optimize_level = 2;
  prof.c_flags = {"-O2", "-mips2", "-mcpu=r4000"};
  const MachineModel mm = MachineModel::FromProfile(prof);
  RegFacts facts;
  facts.max_reg_num = 72;

  auto build_block = [&](bool with_visible_dep_on_t2) {
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 2 v0))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (reg:SI 17 s1)))");
    if (with_visible_dep_on_t2) {
      b0.AddPatternOnly("(set (reg:SI 10 t2) (plus:SI (reg:SI 8 t0) (const_int 1)))");
      b0.AddPatternOnly("(set (reg:SI 12 t4) (plus:SI (reg:SI 10 t2) (const_int 2)))");
    } else {
      b0.AddPatternOnly("(set (reg:SI 12 t4) (plus:SI (reg:SI 8 t0) (const_int 2)))");
    }
    b0.AddPatternOnly("(clobber (reg:DI 10 t2)) (expr_list:REG_LIBCALL (const_int 0) (nil))");
    b0.AddPatternOnly("(use (mem:DI (plus:SI (reg:SI 29 sp) (const_int 32))))");
    b0.AddPatternOnly("(set (subreg:SI (reg:DI 10 t2) 1) (reg:SI 12 t4))");
    b0.AddPatternOnly(
        "(set (subreg:SI (reg:DI 10 t2) 0) (ashiftrt:SI (reg:SI 12 t4) (const_int 31)))");
    b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:DI 10 t2))");
    b0.AddPatternOnly("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 9 t1) (reg:SI 16 s0)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    return b0;
  };

  // Positive: call-only-dep post-call `kClobber` + `kUse` hoist ahead of post-call
  // visible ops, keeping `kClobber` before `kUse` and restoring `kSched2` achievability.
  {
    RtlBasicBlock b0 = build_block(/*with_visible_dep_on_t2=*/false);
    const ParsedSchedRegion pre = ParseBlockForSchedModel(b0, 0, Phase::kSched2);
    ASSERT_TRUE(pre.valid);
    const DepGraph g_pre = Analyze(pre.sched_block, facts, mm, Phase::kSched2);
    const ScheduleResult s_pre =
        Schedule(pre.sched_block, g_pre, facts, mm, Phase::kSched2, /*live_at_end=*/{2});
    ASSERT_EQ(s_pre.order.size(), pre.sched_block.size());
    std::vector<Insn> ach;
    int clob_pos = -1, use_pos = -1, subreg_pos = -1, call_pos = -1;
    for (size_t i = 0; i < s_pre.order.size(); ++i) {
      Insn cp = pre.sched_block[static_cast<size_t>(s_pre.order[i])];
      cp.luid = static_cast<int>(i);
      if (cp.kind == Insn::Kind::kCall) call_pos = static_cast<int>(i);
      if (cp.pn.pattern.op == RtlOp::kClobber) clob_pos = static_cast<int>(i);
      if (cp.pn.pattern.op == RtlOp::kUse && cp.pn.pattern.children.size() == 1 &&
          cp.pn.pattern.children[0].IsMem()) {
        use_pos = static_cast<int>(i);
      }
      if (cp.pn.pattern.ToGccPrintRtlString().find("(subreg:SI (reg:DI 10 t2) 1)") !=
          std::string::npos) {
        subreg_pos = static_cast<int>(i);
      }
      ach.push_back(std::move(cp));
    }
    ASSERT_GE(call_pos, 0);
    ASSERT_GT(clob_pos, call_pos);
    ASSERT_GT(use_pos, call_pos);
    ASSERT_GT(subreg_pos, std::max(clob_pos, use_pos));
    ASSERT_TRUE(IsAchievable(ach, facts, mm, Phase::kSched2, /*live_at_end=*/{2}));

    // Displace both invisible markers immediately before `(subreg:SI (reg:DI 10 t2) 1)`.
    std::vector<Insn> displaced;
    std::vector<uint8_t> mask;
    for (int i = 0; i < static_cast<int>(ach.size()); ++i) {
      if (i == clob_pos || i == use_pos) continue;
      if (i == subreg_pos) {
        displaced.push_back(ach[static_cast<size_t>(clob_pos)]);
        mask.push_back(1);
        displaced.push_back(ach[static_cast<size_t>(use_pos)]);
        mask.push_back(1);
      }
      displaced.push_back(ach[static_cast<size_t>(i)]);
      mask.push_back(0);
    }
    for (size_t i = 0; i < displaced.size(); ++i) displaced[i].luid = static_cast<int>(i);
    ASSERT_FALSE(IsAchievable(displaced, facts, mm, Phase::kSched2, /*live_at_end=*/{2}));

    const std::optional<std::vector<int>> perm = detail::AlignInvisibleNoConflictClobbersForSched2(
        displaced, mask, facts, mm, /*live_at_end=*/{2});
    ASSERT_TRUE(perm.has_value());
    int new_call = -1, new_clob = -1, new_use = -1, new_subreg = -1;
    std::vector<Insn> aligned;
    for (size_t i = 0; i < perm->size(); ++i) {
      Insn cp = displaced[static_cast<size_t>((*perm)[i])];
      cp.luid = static_cast<int>(i);
      if (cp.kind == Insn::Kind::kCall) new_call = static_cast<int>(i);
      if (cp.pn.pattern.op == RtlOp::kClobber) new_clob = static_cast<int>(i);
      if (cp.pn.pattern.op == RtlOp::kUse && cp.pn.pattern.children.size() == 1 &&
          cp.pn.pattern.children[0].IsMem()) {
        new_use = static_cast<int>(i);
      }
      if (cp.pn.pattern.ToGccPrintRtlString().find("(subreg:SI (reg:DI 10 t2) 1)") !=
          std::string::npos) {
        new_subreg = static_cast<int>(i);
      }
      aligned.push_back(std::move(cp));
    }
    EXPECT_GT(new_clob, new_call);
    EXPECT_LT(new_clob, new_use);
    EXPECT_LT(new_use, new_subreg);
    EXPECT_TRUE(IsAchievable(aligned, facts, mm, Phase::kSched2, /*live_at_end=*/{2}));
  }

  // Negative: when `(clobber (reg:DI 10 t2))` depends on a post-call visible use
  // of `$t2` (`has_call_only_deps == false`), displacing it late after `t7`
  // makes `kSched2` unachievable, and alignment restores `clobber` strictly
  // AFTER `t4` (never hoisting ahead of its visible `LOG_LINKS` dependency).
  {
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 2 v0))");
    b0.AddPatternOnly("(set (reg:SI 10 t2) (plus:SI (reg:SI 17 s1) (const_int 1)))");
    b0.AddPatternOnly("(set (reg:SI 12 t4) (plus:SI (reg:SI 10 t2) (const_int 2)))");
    b0.AddPatternOnly("(set (reg:SI 14 t6) (mem:SI (reg:SI 18 s2)))");
    b0.AddPatternOnly("(set (reg:SI 15 t7) (plus:SI (reg:SI 14 t6) (const_int 9)))");
    b0.AddPatternOnly("(clobber (reg:DI 10 t2)) (expr_list:REG_LIBCALL (const_int 0) (nil))");
    b0.AddPatternOnly("(set (subreg:SI (reg:DI 10 t2) 1) (reg:SI 15 t7))");
    b0.AddPatternOnly(
        "(set (subreg:SI (reg:DI 10 t2) 0) (ashiftrt:SI (reg:SI 15 t7) (const_int 31)))");
    b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:DI 10 t2))");
    b0.AddPatternOnly("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 9 t1) (reg:SI 12 t4)))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 16 s0)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    const ParsedSchedRegion pre = ParseBlockForSchedModel(b0, 0, Phase::kSched2);
    ASSERT_TRUE(pre.valid);
    const DepGraph g_pre = Analyze(pre.sched_block, facts, mm, Phase::kSched2);
    const ScheduleResult s_pre =
        Schedule(pre.sched_block, g_pre, facts, mm, Phase::kSched2, /*live_at_end=*/{2});
    ASSERT_EQ(s_pre.order.size(), pre.sched_block.size());
    std::vector<Insn> ach;
    int clob_pos = -1, t4_pos = -1, subreg_pos = -1;
    for (size_t i = 0; i < s_pre.order.size(); ++i) {
      Insn cp = pre.sched_block[static_cast<size_t>(s_pre.order[i])];
      cp.luid = static_cast<int>(i);
      if (cp.pn.pattern.op == RtlOp::kClobber) clob_pos = static_cast<int>(i);
      if (cp.pn.pattern.ToGccPrintRtlString().find("(set (reg:SI 12 t4)") != std::string::npos) {
        t4_pos = static_cast<int>(i);
      }
      if (cp.pn.pattern.ToGccPrintRtlString().find("(subreg:SI (reg:DI 10 t2) 1)") !=
          std::string::npos) {
        subreg_pos = static_cast<int>(i);
      }
      ach.push_back(std::move(cp));
    }
    ASSERT_GT(clob_pos, t4_pos);
    ASSERT_GT(subreg_pos, clob_pos + 1);
    // Displace `clobber` late immediately before `subreg 1`.
    std::vector<Insn> displaced;
    std::vector<uint8_t> mask;
    for (int i = 0; i < static_cast<int>(ach.size()); ++i) {
      if (i == clob_pos) continue;
      if (i == subreg_pos) {
        displaced.push_back(ach[static_cast<size_t>(clob_pos)]);
        mask.push_back(1);
      }
      displaced.push_back(ach[static_cast<size_t>(i)]);
      mask.push_back(0);
    }
    for (size_t i = 0; i < displaced.size(); ++i) displaced[i].luid = static_cast<int>(i);
    ASSERT_FALSE(IsAchievable(displaced, facts, mm, Phase::kSched2, /*live_at_end=*/{2}));
    const std::optional<std::vector<int>> perm = detail::AlignInvisibleNoConflictClobbersForSched2(
        displaced, mask, facts, mm, /*live_at_end=*/{2});
    ASSERT_TRUE(perm.has_value());
    int new_clob = -1, new_t4 = -1, new_subreg = -1;
    std::vector<Insn> aligned;
    for (size_t i = 0; i < perm->size(); ++i) {
      Insn cp = displaced[static_cast<size_t>((*perm)[i])];
      cp.luid = static_cast<int>(i);
      if (cp.pn.pattern.op == RtlOp::kClobber) new_clob = static_cast<int>(i);
      if (cp.pn.pattern.ToGccPrintRtlString().find("(set (reg:SI 12 t4)") != std::string::npos) {
        new_t4 = static_cast<int>(i);
      }
      if (cp.pn.pattern.ToGccPrintRtlString().find("(subreg:SI (reg:DI 10 t2) 1)") !=
          std::string::npos) {
        new_subreg = static_cast<int>(i);
      }
      aligned.push_back(std::move(cp));
    }
    EXPECT_GT(new_clob, new_t4);
    EXPECT_LT(new_clob, new_subreg);
    EXPECT_TRUE(IsAchievable(aligned, facts, mm, Phase::kSched2, /*live_at_end=*/{2}));
  }
}

TEST(SchedModelTest, AlignInvisiblePostCallMemClobberAndUseBeforeSpLoadsPositiveAndNegative) {
  // Mirrors `sched.c:2223-2257`, `optabs.c:2485-2498`, and `reload1.c:2928-2934`:
  // post-call spilled `(clobber (mem:DI [sp+40])) (REG_LIBCALL)` and
  // `(use (mem:DI [sp+40]))` whose `LOG_LINKS` depend only on the `CALL_INSN`
  // stay late after non-`$sp`-load post-call visible ops (`$s0 = $v0`) and
  // before hoisted post-call `$sp` caller-save loads (`lw $t0, 24($sp)`), in
  // `clobber < use < sp_load` order (positive). Breaking RAW order on the
  // post-call visible chain returns `std::nullopt` (negative).
  CompilationProfile prof;
  prof.optimize_level = 2;
  prof.c_flags = {"-O2", "-mips2", "-mcpu=r4000"};
  const MachineModel mm = MachineModel::FromProfile(prof);
  RegFacts facts;
  facts.max_reg_num = 72;

  RtlBasicBlock b0;
  b0.id = 0;
  b0.AddPatternOnly(
      "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
      "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
  b0.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 2 v0))");
  b0.AddPatternOnly(
      "(clobber (mem:DI (plus:SI (reg:SI 29 sp) (const_int 40)))) "
      "(insn_list:REG_LIBCALL (nil))");
  b0.AddPatternOnly("(set (reg:SI 10 t2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))");
  b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
  b0.AddPatternOnly("(set (reg:SI 11 t3) (plus:SI (reg:SI 10 t2) (const_int 2)))");
  b0.AddPatternOnly("(set (reg:SI 13 t5) (mult:SI (reg:SI 16 s0) (reg:SI 17 s1)))");
  b0.AddPatternOnly("(use (mem:DI (plus:SI (reg:SI 29 sp) (const_int 40))))");
  b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 13 t5))");
  b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:SI 13 t5))");
  b0.AddPatternOnly("(set (reg:SI 11 t3) (plus:SI (reg:SI 11 t3) (const_int 7)))");
  b0.AddPatternOnly("(set (reg:SI 13 t5) (plus:SI (reg:SI 13 t5) (reg:SI 11 t3)))");
  b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 13 t5) (reg:SI 8 t0)))");
  b0.AddPatternOnly("(use (reg/i:SI 2 v0))");

  const ParsedSchedRegion pre = ParseBlockForSchedModel(b0, 0, Phase::kSched2);
  ASSERT_TRUE(pre.valid);
  const DepGraph g_pre = Analyze(pre.sched_block, facts, mm, Phase::kSched2);
  const ScheduleResult s_pre =
      Schedule(pre.sched_block, g_pre, facts, mm, Phase::kSched2, /*live_at_end=*/{2});
  ASSERT_EQ(s_pre.order.size(), pre.sched_block.size());

  std::vector<Insn> ach;
  int clob_pos = -1, use_pos = -1, store44_pos = -1;
  for (size_t i = 0; i < s_pre.order.size(); ++i) {
    Insn cp = pre.sched_block[static_cast<size_t>(s_pre.order[i])];
    cp.luid = static_cast<int>(i);
    if (cp.pn.pattern.op == RtlOp::kClobber) clob_pos = static_cast<int>(i);
    if (cp.pn.pattern.op == RtlOp::kUse && cp.pn.pattern.children.size() == 1 &&
        cp.pn.pattern.children[0].IsMem()) {
      use_pos = static_cast<int>(i);
    }
    if (cp.pn.pattern.ToGccPrintRtlString().find("(mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) "
                                                 "(reg:SI 13 t5)") != std::string::npos) {
      store44_pos = static_cast<int>(i);
    }
    ach.push_back(std::move(cp));
  }
  ASSERT_GE(clob_pos, 0);
  ASSERT_GT(use_pos, clob_pos);
  ASSERT_GT(store44_pos, use_pos);

  // Displace both invisible mem markers right before `sw t5, 44(sp)`.
  std::vector<Insn> displaced;
  std::vector<uint8_t> mask;
  for (int i = 0; i < static_cast<int>(ach.size()); ++i) {
    if (i == clob_pos || i == use_pos) continue;
    if (i == store44_pos) {
      displaced.push_back(ach[static_cast<size_t>(clob_pos)]);
      mask.push_back(1);
      displaced.push_back(ach[static_cast<size_t>(use_pos)]);
      mask.push_back(1);
    }
    displaced.push_back(ach[static_cast<size_t>(i)]);
    mask.push_back(0);
  }
  for (size_t i = 0; i < displaced.size(); ++i) displaced[i].luid = static_cast<int>(i);

  // Positive: alignment orders `s0 < clobber < use < sp_load_t0` and
  // achieves exact `kSched2` achievability.
  {
    std::string dbg;
    for (size_t i = 0; i < displaced.size(); ++i) {
      dbg += absl::StrCat("[", i, ":", static_cast<int>(mask[i]), "] ",
                          displaced[i].pn.pattern.ToGccPrintRtlString(), "\n");
    }
    ASSERT_FALSE(IsAchievable(displaced, facts, mm, Phase::kSched2, /*live_at_end=*/{2})) << dbg;
    const std::optional<std::vector<int>> perm = detail::AlignInvisibleNoConflictClobbersForSched2(
        displaced, mask, facts, mm, /*live_at_end=*/{2});
    ASSERT_TRUE(perm.has_value()) << dbg;
    int new_s0 = -1, new_clob = -1, new_use = -1, new_sp_load = -1;
    std::vector<Insn> aligned;
    for (size_t i = 0; i < perm->size(); ++i) {
      Insn cp = displaced[static_cast<size_t>((*perm)[i])];
      cp.luid = static_cast<int>(i);
      const std::string s = cp.pn.pattern.ToGccPrintRtlString();
      if (s.find("(reg:SI 16 s0) (reg:SI 2 v0)") != std::string::npos) {
        new_s0 = static_cast<int>(i);
      }
      if (cp.pn.pattern.op == RtlOp::kClobber) new_clob = static_cast<int>(i);
      if (cp.pn.pattern.op == RtlOp::kUse && cp.pn.pattern.children.size() == 1 &&
          cp.pn.pattern.children[0].IsMem()) {
        new_use = static_cast<int>(i);
      }
      if (new_sp_load < 0 && s.find("(const_int 28)") != std::string::npos) {
        new_sp_load = static_cast<int>(i);
      }
      aligned.push_back(std::move(cp));
    }
    std::string aligned_dbg;
    for (size_t i = 0; i < aligned.size(); ++i) {
      aligned_dbg += absl::StrCat("[", i, "] ", aligned[i].pn.pattern.ToGccPrintRtlString(), "\n");
    }
    ASSERT_GE(new_s0, 0) << aligned_dbg;
    ASSERT_GE(new_sp_load, 0) << aligned_dbg;
    EXPECT_GT(new_clob, new_s0) << aligned_dbg;
    EXPECT_LT(new_clob, new_use) << aligned_dbg;
    EXPECT_LT(new_use, new_sp_load) << aligned_dbg;
    EXPECT_TRUE(IsAchievable(aligned, facts, mm, Phase::kSched2, /*live_at_end=*/{2}));
  }

  // Negative: breaking RAW order on `lw t2, 24(sp)` vs `v0 = t5 + t0`
  // returns `std::nullopt`.
  {
    std::vector<Insn> broken = displaced;
    int s0_idx = -1, ret_idx = -1;
    for (int i = 0; i < static_cast<int>(broken.size()); ++i) {
      const std::string s = broken[static_cast<size_t>(i)].pn.pattern.ToGccPrintRtlString();
      if (s.find("(const_int 24)") != std::string::npos) s0_idx = i;
      if (s.find("(reg/i:SI 2 v0) (plus:SI") != std::string::npos) ret_idx = i;
    }
    ASSERT_GE(s0_idx, 0);
    ASSERT_GT(ret_idx, s0_idx);
    std::swap(broken[static_cast<size_t>(s0_idx)], broken[static_cast<size_t>(ret_idx)]);
    for (size_t i = 0; i < broken.size(); ++i) broken[i].luid = static_cast<int>(i);
    EXPECT_FALSE(detail::AlignInvisibleNoConflictClobbersForSched2(broken, mask, facts, mm,
                                                                   /*live_at_end=*/{2})
                     .has_value());
  }
}

TEST(SchedModelTest, Sched1IsAchievableCanonicalSinkAnchoredFallbackPositiveAndNegative) {
  // Mirrors `sched.c:2385-2429` (`rank_for_schedule`) + `sched.c:807-882`:
  // `IsAchievable(..., Phase::kSched1)` falls back to
  // `BuildCanonicalPreSched1PreferenceOrder` on `> 16`-insn `kSched1` blocks
  // while still strictly verifying every candidate order via `Schedule`.
  CompilationProfile prof;
  prof.optimize_level = 2;
  prof.c_flags = {"-O2", "-mips2", "-mcpu=r4000"};
  const MachineModel mm = MachineModel::FromProfile(prof);
  RegFacts facts;
  facts.max_reg_num = 120;

  RtlBasicBlock b1;
  b1.id = 1;
  // 8 volatile store pairs (16 insns) + independent high-latency `div` and
  // unit-latency `plus` + return (20 insns total, exceeding the `> 16` gate).
  for (int i = 0; i < 8; ++i) {
    const int p = 80 + i;
    facts.reg_n_sets[p] = 1;
    b1.AddPatternOnly(
        absl::StrCat("(set (reg:SI ", p, ") (plus:SI (reg:SI 5 a1) (const_int ", i + 1, ")))"));
    b1.AddPatternOnly(absl::StrCat("(set (mem/v:SI (plus:SI (reg:SI 4 a0) (const_int ", i * 4,
                                   "))) (reg:SI ", p, ")) (expr_list:REG_DEAD (reg:SI ", p,
                                   ") (nil))"));
  }
  facts.reg_n_sets[100] = 1;
  facts.reg_n_sets[101] = 1;
  b1.AddPatternOnly("(set (reg:SI 100) (div:SI (reg:SI 6 a2) (reg:SI 7 a3)))");
  b1.AddPatternOnly("(set (reg:SI 101) (plus:SI (reg:SI 5 a1) (const_int 99)))");
  b1.AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 100) (reg:SI 101))) "
      "(expr_list:REG_DEAD (reg:SI 100) (expr_list:REG_DEAD (reg:SI 101) (nil)))");
  b1.AddPatternOnly("(use (reg/i:SI 2 v0))");

  const ParsedSchedRegion pre = ParseBlockForSchedModel(b1, 1, Phase::kSched1);
  ASSERT_TRUE(pre.valid);
  ASSERT_GT(pre.sched_block.size(), 16u);
  const DepGraph g_pre = Analyze(pre.sched_block, facts, mm, Phase::kSched1);
  const ScheduleResult s_pre =
      Schedule(pre.sched_block, g_pre, facts, mm, Phase::kSched1, /*live_at_end=*/{2});
  ASSERT_EQ(s_pre.order.size(), pre.sched_block.size());

  std::vector<Insn> ach;
  ach.reserve(s_pre.order.size());
  for (size_t i = 0; i < s_pre.order.size(); ++i) {
    Insn cp = pre.sched_block[static_cast<size_t>(s_pre.order[i])];
    cp.luid = static_cast<int>(i);
    ach.push_back(std::move(cp));
  }
  const std::vector<int> pref = BuildCanonicalPreSched1PreferenceOrder(ach, 1, facts, mm);
  EXPECT_EQ(pref.size(), ach.size());

  // Positive: genuine `Schedule` output on a `> 16`-insn block is achievable.
  EXPECT_TRUE(IsAchievable(ach, facts, mm, Phase::kSched1, /*live_at_end=*/{2}));

  // Negative: moving low-priority `r101 = a1 + 99` ahead of ready high-latency
  // `r100 = a2 / a3` violates `rank_for_schedule` priority and must return false.
  std::vector<Insn> broken = ach;
  int div_pos = -1, add99_pos = -1;
  for (int i = 0; i < static_cast<int>(broken.size()); ++i) {
    const std::string s = broken[static_cast<size_t>(i)].pn.pattern.ToGccPrintRtlString();
    if (s.find("div:SI") != std::string::npos) div_pos = i;
    if (s.find("(const_int 99)") != std::string::npos) add99_pos = i;
  }
  ASSERT_GE(div_pos, 0);
  ASSERT_GT(add99_pos, div_pos);
  Insn moved = broken[static_cast<size_t>(add99_pos)];
  broken.erase(broken.begin() + add99_pos);
  broken.insert(broken.begin(), std::move(moved));
  for (size_t i = 0; i < broken.size(); ++i) broken[i].luid = static_cast<int>(i);
  EXPECT_FALSE(IsAchievable(broken, facts, mm, Phase::kSched1, /*live_at_end=*/{2}));
}

TEST(SchedModelTest, Sched1DeadChainEliminationAndLargeIntSplitRegNSetsSideband) {
  // Mirrors `sched.c:4239-4264, 4617-4645` and `flow.c:1705-1796`:
  // `RunScheduleInsns(..., Phase::kSched1)` runs transitive `insn_dead_p`
  // sideband initialization (excluding dead chains killed by a call before
  // `(use (reg/i:SI 2 v0))`) and increments `out.sideband.reg_n_sets` directly
  // when `TrySplitLargeIntInsn` splits a 32-bit `large_int` constant into
  // `lui` + `ori` (positive), while small 16-bit constants remain single-set
  // (negative).
  CompilationProfile prof;
  prof.optimize_level = 2;
  prof.c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"};

  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kCombine;
  cfg.sideband.max_regno = 95;
  cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
  RtlBasicBlock b0;
  b0.id = 0;
  // Dead transitive chain feeding `v0` right before a call clobbering `v0`.
  b0.AddPatternOnly("(set (reg:SI 80) (plus:SI (reg:SI 4 a0) (const_int 3)))");
  b0.AddPatternOnly("(set (reg:SI 81) (xor:SI (reg:SI 80) (reg:SI 5 a1)))");
  b0.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 81))");
  // Live large 32-bit constant (`0x123456`, split into 2 sets) vs small constant (`7`, 1 set).
  b0.AddPatternOnly("(set (reg:SI 90) (const_int 1193046))");
  b0.AddPatternOnly("(set (reg:SI 91) (const_int 7))");
  b0.AddPatternOnly(
      "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"ext_f\"))) (const_int 16))) "
      "(clobber (reg:SI 31 ra)) ] )");
  b0.AddPatternOnly("(set (reg:SI 92) (plus:SI (reg:SI 90) (reg:SI 91)))");
  b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 92)))");
  b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
  b0.SyncRtlInsnsFromInstructions();
  cfg.rpo_blocks = {std::move(b0)};

  const RtlControlFlowGraph out = RunScheduleInsns(cfg, prof, Phase::kSched1);
  // Positive 1: dead chain (`r80`, `r81`) omitted from `kSched1` `reg_n_sets`.
  EXPECT_FALSE(out.sideband.reg_n_sets.contains(80));
  EXPECT_FALSE(out.sideband.reg_n_sets.contains(81));
  // Positive 2: split `large_int` constant (`r90`) increments `reg_n_sets` to `2`.
  ASSERT_TRUE(out.sideband.reg_n_sets.contains(90));
  EXPECT_EQ(out.sideband.reg_n_sets.at(90), 2);
  // Negative: unsplit small constant (`r91`) remains at `reg_n_sets == 1`.
  ASSERT_TRUE(out.sideband.reg_n_sets.contains(91));
  EXPECT_EQ(out.sideband.reg_n_sets.at(91), 1);
}

TEST(SchedModelTest, SeedPreSched1FlowLogLinksSubregTrueDepAndContrast) {
  // Mirrors `flow.c:1575-1638, 1907-2092, 2337-2675`, `regs.h:29-30`,
  // `sched.c:937-945`, and `config/mips/mips.h:2944-2946`:
  // under `-mgp32` `Phase::kSched1`, a partial-word `SUBREG` write to a
  // multi-word `DImode` pseudo (`subreg:SI (reg:DI 90) 0`) reads the old
  // register in `flow.c:2599`, seeding a `DepKind::kTrue` `LOG_LINK` from the
  // preceding `subreg:SI (reg:DI 90) 1` load that `sched_analyze_insn` preserves
  // (`sched.c:937-945`). Contrast: single-word `SUBREG` writes (`QI` of `SI`),
  // `Phase::kSched2`, and `-mgp64` (`REG_SIZE == 1` for `DI`) do NOT seed a
  // `kTrue` link.
  auto find_link_kind = [](const DepGraph& g, int from, int to) -> std::optional<DepKind> {
    if (from < 0 || static_cast<size_t>(from) >= g.log_links.size()) {
      return std::nullopt;
    }
    for (const Link& l : g.log_links[static_cast<size_t>(from)]) {
      if (l.target == to) {
        return l.kind;
      }
    }
    return std::nullopt;
  };

  CompilationProfile prof32;
  prof32.optimize_level = 2;
  prof32.c_flags = {"-O2", "-mips2", "-mcpu=r4000"};
  const MachineModel mm32 = MachineModel::FromProfile(prof32);
  RegFacts facts;
  facts.max_reg_num = 100;

  // Positive: `-mgp32` `Phase::kSched1` multi-word `subreg:SI (reg:DI 90)`.
  RtlBasicBlock di_blk;
  di_blk.id = 0;
  di_blk.AddPatternOnly("(set (subreg:SI (reg:DI 90) 1) (mem:SI (reg:SI 4 a0)))");
  di_blk.AddPatternOnly("(set (subreg:SI (reg:DI 90) 0) (const_int 0))");
  di_blk.AddPatternOnly("(set (reg:SI 91) (plus:SI (reg:SI 5 a1) (const_int 1)))");
  di_blk.AddPatternOnly("(set (reg/i:DI 2 v0) (reg:DI 90))");
  di_blk.AddPatternOnly("(use (reg/i:DI 2 v0))");
  const ParsedSchedRegion di_s1 = ParseBlockForSchedModel(di_blk, 0, Phase::kSched1);
  ASSERT_TRUE(di_s1.valid);
  const DepGraph g_pos = Analyze(di_s1.sched_block, facts, mm32, Phase::kSched1);
  EXPECT_EQ(find_link_kind(g_pos, /*from=*/1, /*to=*/0), DepKind::kTrue);

  // Contrast / Negative 1: single-word `subreg:QI (reg:SI 90)` does not read
  // the old value in `flow.c:2599` -> only `DepKind::kOutput`, never `kTrue`.
  RtlBasicBlock si_blk;
  si_blk.id = 0;
  si_blk.AddPatternOnly("(set (subreg:QI (reg:SI 90) 0) (mem:QI (reg:SI 4 a0)))");
  si_blk.AddPatternOnly("(set (subreg:QI (reg:SI 90) 0) (const_int 0))");
  si_blk.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 90))");
  si_blk.AddPatternOnly("(use (reg/i:SI 2 v0))");
  const ParsedSchedRegion si_s1 = ParseBlockForSchedModel(si_blk, 0, Phase::kSched1);
  ASSERT_TRUE(si_s1.valid);
  const DepGraph g_single_word = Analyze(si_s1.sched_block, facts, mm32, Phase::kSched1);
  EXPECT_NE(find_link_kind(g_single_word, /*from=*/1, /*to=*/0), DepKind::kTrue);

  // Contrast / Negative 2: `Phase::kSched2` does not run pre-`sched1` flow seeding.
  const ParsedSchedRegion di_s2 = ParseBlockForSchedModel(di_blk, 0, Phase::kSched2);
  ASSERT_TRUE(di_s2.valid);
  const DepGraph g_s2 = Analyze(di_s2.sched_block, facts, mm32, Phase::kSched2);
  EXPECT_NE(find_link_kind(g_s2, /*from=*/1, /*to=*/0), DepKind::kTrue);

  // Contrast / Negative 3: under `-mips3 -mgp64` (`Target64Bit() == true`,
  // `units_per_word == 8`), `DImode` is 1 word (`REG_SIZE == 1`), so
  // `subreg:SI (reg:DI 90)` is single-word and does not seed `kTrue`.
  CompilationProfile prof64;
  prof64.optimize_level = 2;
  prof64.c_flags = {"-O2", "-mips3", "-mgp64"};
  const MachineModel mm64 = MachineModel::FromProfile(prof64);
  ASSERT_TRUE(mm64.Target64Bit());
  const DepGraph g_gp64 = Analyze(di_s1.sched_block, facts, mm64, Phase::kSched1);
  EXPECT_NE(find_link_kind(g_gp64, /*from=*/1, /*to=*/0), DepKind::kTrue);

  // Contrast / Negative 4 (`sched.c:4825-4845`): fresh insns emitted by
  // `try_split` (`created_by_sched1_split == true`) start with `LOG_LINKS == 0`
  // and must NOT receive pre-split `flow` `kTrue` links.
  std::vector<Insn> split_blk = di_s1.sched_block;
  split_blk[1].created_by_sched1_split = true;
  const DepGraph g_split = Analyze(split_blk, facts, mm32, Phase::kSched1);
  EXPECT_NE(find_link_kind(g_split, /*from=*/1, /*to=*/0), DepKind::kTrue);
}

TEST(SchedModelTest, PrefixFlowLinkAncestorTransferBfsPositiveAndNegative) {
  // Mirrors `flow.c:2076-2092` and `sched.c:1488, 3191-3215`:
  // when a block-0 skipped parameter-load prefix (`p_cost == 2`) is read by
  // both `w` and `u` (where `u` is a `LOG_LINKS` ancestor of `d`), and `sched1`
  // schedules `u` ahead of `w` in the output block, `InvertBlockOrder` must
  // walk `competitor` (`d`)'s `LOG_LINKS` ancestor cone via
  // `EnqueuePrefixFlowLinkTransfers` to transfer the active `prefix_flow_link`
  // from `u` to `w` and recover an identically replayable preimage (positive).
  // Conversely, inserting a low-priority independent ALU op after the
  // high-priority `r87`/`$f0` chain right before `(use $f0)` violates backward
  // `rank_for_schedule` priority (`sched.c:2428`), so `InvertBlockOrder` must
  // return `std::nullopt` (negative).
  CompilationProfile prof;
  prof.optimize_level = 2;
  prof.c_flags = {"-O2", "-mips1"};
  const MachineModel mm = MachineModel::FromProfile(prof);
  RegFacts facts;
  facts.max_reg_num = 100;

  RtlBasicBlock b0;
  b0.id = 0;
  // Skipped block-0 cross-bank parameter-copy prefix (`mtc1`, `p_cost == 2` on `-mips1`).
  b0.AddPatternOnly("(set (reg:SF 80) (reg:SF 4 a0))");
  // In pre-`sched1` order, `w` reads `r80` before `u`, so `w` owns the active
  // `prefix_flow_link` (`p_cost == 2`), leaving `u` and its descendant `d` unboosted.
  b0.AddPatternOnly("(set (reg:SF 83) (plus:SF (reg:SF 80) (reg:SF 52 $f20)))");
  b0.AddPatternOnly("(set (reg:SF 81) (plus:SF (reg:SF 80) (reg:SF 54 $f22)))");
  b0.AddPatternOnly("(set (reg:SF 82) (plus:SF (reg:SF 81) (reg:SF 52 $f20)))");
  b0.AddPatternOnly("(set (reg:SF 85) (plus:SF (reg:SF 44 $f12) (reg:SF 52 $f20)))");
  b0.AddPatternOnly("(set (reg:SF 86) (plus:SF (reg:SF 85) (reg:SF 54 $f22)))");
  b0.AddPatternOnly("(set (reg:SF 87) (plus:SF (reg:SF 82) (reg:SF 86)))");
  b0.AddPatternOnly("(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 87) (reg:SF 83)))");
  b0.AddPatternOnly("(use (reg/i:SF 32 $f0))");

  const ParsedSchedRegion pre = ParseBlockForSchedModel(b0, 0, Phase::kSched1);
  ASSERT_TRUE(pre.valid);
  ASSERT_GE(pre.sched_block.size(), 7u);
  // Confirm both `w` (`r83`) and `u` (`r81`) received `prefix_flow_links` from prefix `[0]`.
  int prefix_readers = 0;
  for (const Insn& insn : pre.sched_block) {
    if (!insn.prefix_flow_links.empty()) {
      ++prefix_readers;
    }
  }
  ASSERT_EQ(prefix_readers, 2);

  const DepGraph g_pre = Analyze(pre.sched_block, facts, mm, Phase::kSched1);
  const ScheduleResult s_pre =
      Schedule(pre.sched_block, g_pre, facts, mm, Phase::kSched1, /*live_at_end=*/{32});
  ASSERT_EQ(s_pre.order.size(), pre.sched_block.size());

  std::vector<Insn> target;
  target.reserve(s_pre.order.size());
  for (size_t i = 0; i < s_pre.order.size(); ++i) {
    Insn cp = pre.sched_block[static_cast<size_t>(s_pre.order[i])];
    cp.luid = static_cast<int>(i);
    target.push_back(std::move(cp));
  }

  // Positive: `InvertBlockOrder` recovers a preimage that replays `target` identically.
  const std::optional<std::vector<int>> inv =
      InvertBlockOrder(target, facts, mm, Phase::kSched1, /*live_at_end=*/{32});
  ASSERT_TRUE(inv.has_value());
  ASSERT_EQ(inv->size(), target.size());
  std::vector<Insn> cand;
  cand.reserve(inv->size());
  for (size_t i = 0; i < inv->size(); ++i) {
    Insn cp = target[static_cast<size_t>((*inv)[i])];
    cp.luid = static_cast<int>(i);
    cand.push_back(std::move(cp));
  }
  const DepGraph g_cand = Analyze(cand, facts, mm, Phase::kSched1);
  const ScheduleResult replay =
      Schedule(cand, g_cand, facts, mm, Phase::kSched1, /*live_at_end=*/{32});
  ASSERT_EQ(replay.order.size(), target.size());
  for (size_t i = 0; i < target.size(); ++i) {
    EXPECT_EQ((*inv)[static_cast<size_t>(replay.order[i])], static_cast<int>(i));
  }

  // Negative: inserting a low-priority independent ALU op (`prio == 1`) after
  // the high-priority `r87`/`$f0` chain right before `(use $f0)` violates
  // backward `rank_for_schedule` priority (`sched.c:2428`), so
  // `InvertBlockOrder` must return `std::nullopt`.
  std::vector<Insn> broken = target;
  broken.insert(broken.end() - 1, MakeInsn("(set (reg:SI 95) (const_int 1))", 0));
  for (size_t i = 0; i < broken.size(); ++i) broken[i].luid = static_cast<int>(i);
  EXPECT_FALSE(InvertBlockOrder(broken, facts, mm, Phase::kSched1, {32}).has_value());
}

TEST(SchedModelTest, IsAchievableExpandedRetvalConstrainedClosestReplayPositiveAndNegative) {
  // Mirrors `optabs.c:2507-2523` + `sched.c:4803-4818`: when an unpaired
  // disjoint `(clobber (reg:DI p)) (REG_LIBCALL)` + subword writes omits its
  // deleted `REG_RETVAL` self-move AND two equal-priority independent real
  // insns require a non-identity pre-`sched1` LUID order, plain
  // `Schedule(expanded)` reorders the real insns, whereas
  // `detail::ScheduleClosestSched1Order` preserves all real insns in order and
  // shifts only the synthetic `REG_RETVAL` move so `IsAchievable(..., kSched1)`
  // returns true (positive). Mutating a real insn to violate `kSched1` priority
  // still returns false (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  const MachineModel mm = MachineModel::FromProfile(o2_prof);

  RtlBasicBlock b0;
  b0.id = 0;
  b0.AddPatternOnly("(clobber (reg:DI 80)) (insn_list:REG_LIBCALL (nil))");
  b0.AddPatternOnly(
      "(set (reg:SI 81) (mem/s:SI (reg:SI 70))) (expr_list:REG_DEAD (reg:SI 70) (nil))");
  b0.AddPatternOnly("(set (subreg:SI (reg:DI 80) 0) (const_int 0))");
  b0.AddPatternOnly(
      "(set (subreg:SI (reg:DI 80) 1) (reg:SI 81)) (expr_list:REG_DEAD (reg:SI 81) (nil))");
  b0.AddPatternOnly("(set (reg:SI 82) (const_int 7))");
  b0.AddPatternOnly("(set (reg:SI 83) (const_int 9))");
  b0.AddPatternOnly(
      "(set (reg:SI 84) (plus:SI (subreg:SI (reg:DI 80) 1) (reg:SI 82))) "
      "(expr_list:REG_DEAD (reg:DI 80) (expr_list:REG_DEAD (reg:SI 82) (nil)))");
  b0.AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 84) (reg:SI 83))) "
      "(expr_list:REG_DEAD (reg:SI 84) (expr_list:REG_DEAD (reg:SI 83) (nil)))");
  b0.AddPatternOnly("(use (reg/i:SI 2 v0))");

  const ParsedSchedRegion parsed = ParseBlockForSchedModel(b0, /*block_id=*/1, Phase::kSched1);
  ASSERT_TRUE(parsed.valid);
  RegFacts facts;
  for (int r : {81, 82, 83, 84}) {
    facts.reg_n_sets[r] = 1;
    facts.reg_live_length[r] = 2;
  }
  facts.reg_n_sets[80] = 3;
  facts.reg_live_length[80] = 5;

  // Build an exact `kSched1` schedule WITH `REG_RETVAL` after `r82 = 7` and
  // with `[r83 = 9, r82 = 7]` in reverse LUID order, then delete `REG_RETVAL`.
  std::vector<Insn> with_rv = parsed.sched_block;
  with_rv.insert(with_rv.begin() + 4,
                 MakeInsn("(set (reg:DI 80) (reg:DI 80)) (insn_list:REG_RETVAL (nil))", 0));
  std::swap(with_rv[5], with_rv[6]);  // Place `r83 = 9` before `r82 = 7`.
  for (size_t i = 0; i < with_rv.size(); ++i) with_rv[i].luid = static_cast<int>(i);
  const DepGraph g_rv = Analyze(with_rv, facts, mm, Phase::kSched1);
  const ScheduleResult s_rv = Schedule(with_rv, g_rv, facts, mm, Phase::kSched1, {2});
  ASSERT_EQ(s_rv.order.size(), with_rv.size());

  std::vector<Insn> post_delete_rv;
  for (int idx : s_rv.order) {
    if (with_rv[static_cast<size_t>(idx)].pn.pattern.IsSet() &&
        with_rv[static_cast<size_t>(idx)].pn.pattern.SetDest() ==
            with_rv[static_cast<size_t>(idx)].pn.pattern.SetSrc()) {
      continue;
    }
    Insn cp = with_rv[static_cast<size_t>(idx)];
    cp.luid = static_cast<int>(post_delete_rv.size());
    post_delete_rv.push_back(std::move(cp));
  }

  // Positive: `detail::ScheduleClosestSched1Order` preserves all insns in
  // `post_delete_rv` and `IsAchievable(..., kSched1)` accepts the block.
  const std::vector<int> closest =
      detail::ScheduleClosestSched1Order(post_delete_rv, facts, mm, {2});
  ASSERT_EQ(closest.size(), post_delete_rv.size());
  EXPECT_TRUE(IsAchievable(post_delete_rv, facts, mm, Phase::kSched1, {2}));

  // Negative: moving an independent low-priority `r85 = 1` right before `(use $v0)`
  // violates `rank_for_schedule` priority and must be rejected.
  std::vector<Insn> broken = post_delete_rv;
  broken.insert(broken.end() - 1, MakeInsn("(set (reg:SI 85) (const_int 1))", 0));
  for (size_t i = 0; i < broken.size(); ++i) broken[i].luid = static_cast<int>(i);
  facts.reg_n_sets[85] = 1;
  facts.reg_live_length[85] = 1;
  EXPECT_FALSE(IsAchievable(broken, facts, mm, Phase::kSched1, {2}));
}

TEST(SchedModelTest,
     AlignInvisibleNoConflictClobbersForSched2HoistsRegOnlyBoundedClobberPositiveAndNegative) {
  // Mirrors `reload1.c:2928-2934` (`eliminate_regs` `case SUBREG`),
  // `optabs.c:2487-2493, 2520-2523` (`emit_no_conflict_block`), and
  // `sched.c:2385-2429`: when no `reload`-synthesized `(clobber/use (mem ...))`
  // marker is present, `LateInvisibleMode::kNone` runs first and hoists
  // pre-`sched1` non-call-bounded `(clobber (reg:DI ...)) (REG_LIBCALL)` markers
  // early past unrelated insns (positive), while still respecting post-reload
  // `LOG_LINKS` anti-dependences when an intervening insn reads `v0` (negative 1),
  // and keeping `kBoundedAll` first when a `reload`-synthesized `(clobber (mem ...))`
  // marker is present (negative 2).
  const CompilationProfile mips1_prof{.optimize_level = 2,
                                      .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"}};
  const MachineModel mm = MachineModel::FromProfile(mips1_prof);
  RegFacts facts;

  auto run_case = [&](bool s1_reads_v0, bool with_mem_clobber) {
    // Mirrors `sched.c:1424-1500` (`ComputePriority`: `prev_pri + cost - 1`,
    // where MIPS1 `lw` has `cost = 2` and ALU has `cost = 1`):
    //   - `v0 = t4 + 3` (`prio 3`, via 2-load chain `s1 -> lw a2 -> lw t4 -> v0`)
    //   - `t3 = t2 + 4` (`prio 2`, via `lw t2 -> t3`), strictly beating
    //     `reg_clob` (`prio 1`) so displacing `reg_clob` right before `v0`
    //     (after `t3`) violates `kSched2` priority without inverting DAG edges.
    //   - At `prio 1`, `s1` (`prio 1`, class 3) and non-call-bounded
    //     `(clobber (reg:DI 2 v0))` (`prio 1`, class 3) tie in `winning_group`.
    std::vector<Insn> seed;
    int luid = 0;
    seed.push_back(MakeInsn("(set (reg:SI 2 v0) (const_int 10))", luid++));
    seed.push_back(MakeInsn(s1_reads_v0
                                ? "(set (reg:SI 4 a0) (plus:SI (reg:SI 2 v0) (const_int 1)))"
                                : "(set (reg:SI 4 a0) (plus:SI (reg:SI 2 v0) (const_int 1))) "
                                  "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                            luid++));
    if (with_mem_clobber) {
      seed.push_back(
          MakeInsn("(clobber (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))))", luid++));
    }
    if (!s1_reads_v0) {
      seed.push_back(MakeInsn("(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))", luid++));
    }
    seed.push_back(MakeInsn(s1_reads_v0
                                ? "(set (reg:SI 17 s1) (plus:SI (reg:SI 2 v0) (reg:SI 5 a1))) "
                                  "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))"
                                : "(set (reg:SI 17 s1) (plus:SI (reg:SI 5 a1) (const_int 2)))",
                            luid++));
    if (s1_reads_v0) {
      seed.push_back(MakeInsn("(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))", luid++));
    }
    seed.push_back(MakeInsn("(set (reg:SI 10 t2) (mem:SI (reg:SI 7 a3)))", luid++));
    seed.push_back(
        MakeInsn("(set (reg:SI 11 t3) (plus:SI (reg:SI 10 t2) (const_int 4))) "
                 "(expr_list:REG_DEAD (reg:SI 10 t2) (nil))",
                 luid++));
    seed.push_back(
        MakeInsn("(set (reg:SI 6 a2) (mem:SI (reg:SI 17 s1))) "
                 "(expr_list:REG_DEAD (reg:SI 17 s1) (nil))",
                 luid++));
    seed.push_back(
        MakeInsn("(set (reg:SI 12 t4) (mem:SI (reg:SI 6 a2))) "
                 "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))",
                 luid++));
    seed.push_back(
        MakeInsn("(set (reg:SI 2 v0) (plus:SI (reg:SI 12 t4) (const_int 3))) "
                 "(expr_list:REG_DEAD (reg:SI 12 t4) (nil))",
                 luid++));

    const absl::btree_set<int> live_end = {2, 4, 11};
    const DepGraph g = Analyze(seed, facts, mm, Phase::kSched2);
    const ScheduleResult sched = Schedule(seed, g, facts, mm, Phase::kSched2, live_end);
    EXPECT_EQ(sched.order.size(), seed.size());

    std::vector<Insn> ach;
    int reg_clob_idx = -1;
    int mem_clob_idx = -1;
    int v0_def_idx = -1;
    for (int idx : sched.order) {
      Insn cp = seed[static_cast<size_t>(idx)];
      const std::string s = cp.pn.pattern.ToGccPrintRtlString();
      if (cp.pn.pattern.op == RtlOp::kClobber && cp.pn.pattern.children[0].IsHardReg()) {
        reg_clob_idx = static_cast<int>(ach.size());
      } else if (cp.pn.pattern.op == RtlOp::kClobber && cp.pn.pattern.children[0].IsMem()) {
        mem_clob_idx = static_cast<int>(ach.size());
      } else if (s.find("(set (reg:SI 2 v0) (plus:SI (reg:SI 12 t4)") != std::string::npos) {
        v0_def_idx = static_cast<int>(ach.size());
      }
      cp.luid = static_cast<int>(ach.size());
      ach.push_back(std::move(cp));
    }
    EXPECT_GE(reg_clob_idx, 0);
    EXPECT_GT(v0_def_idx, reg_clob_idx);

    std::vector<Insn> displaced;
    std::vector<uint8_t> mask;
    if (with_mem_clobber) {
      EXPECT_GE(mem_clob_idx, 0);
    }
    for (int i = 0; i < static_cast<int>(ach.size()); ++i) {
      if (i == reg_clob_idx) continue;
      if (i == v0_def_idx) {
        displaced.push_back(ach[static_cast<size_t>(reg_clob_idx)]);
        mask.push_back(1);
      }
      displaced.push_back(ach[static_cast<size_t>(i)]);
      mask.push_back((with_mem_clobber && i == mem_clob_idx) ? 1 : 0);
    }
    for (size_t i = 0; i < displaced.size(); ++i) displaced[i].luid = static_cast<int>(i);
    EXPECT_FALSE(IsAchievable(displaced, facts, mm, Phase::kSched2, live_end));

    const std::optional<std::vector<int>> perm =
        detail::AlignInvisibleNoConflictClobbersForSched2(displaced, mask, facts, mm, live_end);
    EXPECT_TRUE(perm.has_value());
    int pos_reg_clob = -1;
    int pos_mem_clob = -1;
    int pos_s1 = -1;
    if (perm.has_value()) {
      std::vector<Insn> aligned;
      for (size_t i = 0; i < perm->size(); ++i) {
        Insn cp = displaced[static_cast<size_t>((*perm)[i])];
        cp.luid = static_cast<int>(i);
        const std::string s = cp.pn.pattern.ToGccPrintRtlString();
        if (cp.pn.pattern.op == RtlOp::kClobber && cp.pn.pattern.children[0].IsHardReg()) {
          pos_reg_clob = static_cast<int>(i);
        } else if (cp.pn.pattern.op == RtlOp::kClobber && cp.pn.pattern.children[0].IsMem()) {
          pos_mem_clob = static_cast<int>(i);
        } else if (s.find("(set (reg:SI 17 s1)") != std::string::npos) {
          pos_s1 = static_cast<int>(i);
        }
        aligned.push_back(std::move(cp));
      }
      EXPECT_TRUE(IsAchievable(aligned, facts, mm, Phase::kSched2, live_end));
    }
    return std::tuple<int, int, int>(pos_reg_clob, pos_s1, pos_mem_clob);
  };

  // Positive: without `(clobber/use (mem ...))`, `kNone` runs first and hoists
  // non-call-bounded `(clobber (reg:DI 2 v0))` ahead of tied `s1`.
  {
    const auto [pos_reg_clob, pos_s1, pos_mem_clob] =
        run_case(/*s1_reads_v0=*/false, /*with_mem_clobber=*/false);
    ASSERT_GE(pos_reg_clob, 0);
    ASSERT_GE(pos_s1, 0);
    EXPECT_EQ(pos_mem_clob, -1);
    EXPECT_LT(pos_reg_clob, pos_s1);
  }

  // Negative 1: when `s1` reads `v0`, post-reload `LOG_LINKS` anti-dependence
  // prevents hoisting `(clobber (reg:DI 2 v0))` ahead of `s1`.
  {
    const auto [pos_reg_clob, pos_s1, pos_mem_clob] =
        run_case(/*s1_reads_v0=*/true, /*with_mem_clobber=*/false);
    ASSERT_GE(pos_reg_clob, 0);
    ASSERT_GE(pos_s1, 0);
    EXPECT_EQ(pos_mem_clob, -1);
    EXPECT_GT(pos_reg_clob, pos_s1);
  }

  // Negative 2: when a `reload`-synthesized `(clobber (mem:DI [sp+24]))` is
  // present, `kBoundedAll` runs first and keeps bounded `(clobber (reg:DI 2 v0))`
  // late after tied `s1`.
  {
    const auto [pos_reg_clob, pos_s1, pos_mem_clob] =
        run_case(/*s1_reads_v0=*/false, /*with_mem_clobber=*/true);
    ASSERT_GE(pos_reg_clob, 0);
    ASSERT_GE(pos_s1, 0);
    ASSERT_GE(pos_mem_clob, 0);
    EXPECT_GT(pos_reg_clob, pos_s1);
  }
}

TEST(SchedModelTest, ParseBlockForSchedModelFromParsedStripsLoopNotesWithEmptyInstructionStrings) {
  auto parse_all = [](const RtlBasicBlock& blk) {
    std::vector<RtlPatternAndNotes> out;
    out.reserve(blk.instructions.size());
    for (const std::string& s : blk.instructions) {
      auto parsed = ParsePatternAndNotes(s);
      EXPECT_TRUE(parsed.ok()) << s;
      out.push_back(std::move(*parsed));
    }
    return out;
  };

  // 1. Leading and trailing loop notes with empty `blk.instructions[i]`
  //    (mirroring `skip_instruction_string_formatting = true`).
  {
    RtlBasicBlock full_blk;
    full_blk.id = 1;
    full_blk.AddPatternOnly("(note NOTE_INSN_LOOP_BEG)");
    full_blk.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    full_blk.AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 5 a1) (const_int 2)))");
    full_blk.AddPatternOnly("(note NOTE_INSN_LOOP_END)");
    full_blk.SyncRtlInsnsFromInstructions();
    const std::vector<RtlPatternAndNotes> pre_parsed = parse_all(full_blk);
    const ParsedSchedRegion expected =
        ParseBlockForSchedModel(full_blk, /*block_idx=*/1, Phase::kSched1);
    ASSERT_TRUE(expected.valid);
    ASSERT_EQ(expected.sched_block.size(), 2u);
    ASSERT_FALSE(expected.has_mid_block_loop_barrier);

    // Path A: `rtl_insns[i].loop_note_kind` populated, instruction strings empty.
    RtlBasicBlock empty_with_rtl = full_blk;
    for (std::string& s : empty_with_rtl.instructions) s.clear();
    const ParsedSchedRegion got_rtl = ParseBlockForSchedModelFromParsed(
        empty_with_rtl, pre_parsed, /*block_idx=*/1, Phase::kSched1);
    EXPECT_TRUE(got_rtl.valid);
    EXPECT_EQ(got_rtl.sched_block.size(), expected.sched_block.size());
    EXPECT_EQ(got_rtl.sched_orig_indices, expected.sched_orig_indices);
    EXPECT_EQ(got_rtl.prefix_orig_indices, expected.prefix_orig_indices);
    EXPECT_EQ(got_rtl.suffix_orig_indices, expected.suffix_orig_indices);
    EXPECT_EQ(got_rtl.has_mid_block_loop_barrier, expected.has_mid_block_loop_barrier);

    // Path B: `rtl_insns` cleared, fallback via `pre_parsed[i].pattern` `kNote`.
    RtlBasicBlock empty_no_rtl = empty_with_rtl;
    empty_no_rtl.rtl_insns.clear();
    const ParsedSchedRegion got_pre = ParseBlockForSchedModelFromParsed(
        empty_no_rtl, pre_parsed, /*block_idx=*/1, Phase::kSched1);
    EXPECT_TRUE(got_pre.valid);
    EXPECT_EQ(got_pre.sched_block.size(), expected.sched_block.size());
    EXPECT_EQ(got_pre.sched_orig_indices, expected.sched_orig_indices);
    EXPECT_EQ(got_pre.prefix_orig_indices, expected.prefix_orig_indices);
    EXPECT_EQ(got_pre.suffix_orig_indices, expected.suffix_orig_indices);
    EXPECT_EQ(got_pre.has_mid_block_loop_barrier, expected.has_mid_block_loop_barrier);
  }

  // 2. Mid-block loop note barrier must still be detected when instruction
  //    strings are empty.
  {
    RtlBasicBlock mid_blk;
    mid_blk.id = 2;
    mid_blk.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    mid_blk.AddPatternOnly("(note NOTE_INSN_LOOP_BEG)");
    mid_blk.AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 5 a1) (const_int 2)))");
    mid_blk.SyncRtlInsnsFromInstructions();
    const std::vector<RtlPatternAndNotes> pre_parsed = parse_all(mid_blk);

    RtlBasicBlock empty_mid = mid_blk;
    for (std::string& s : empty_mid.instructions) s.clear();
    const ParsedSchedRegion got_rtl =
        ParseBlockForSchedModelFromParsed(empty_mid, pre_parsed, /*block_idx=*/2, Phase::kSched1);
    EXPECT_TRUE(got_rtl.valid);
    EXPECT_TRUE(got_rtl.has_mid_block_loop_barrier);

    empty_mid.rtl_insns.clear();
    const ParsedSchedRegion got_pre =
        ParseBlockForSchedModelFromParsed(empty_mid, pre_parsed, /*block_idx=*/2, Phase::kSched1);
    EXPECT_TRUE(got_pre.valid);
    EXPECT_TRUE(got_pre.has_mid_block_loop_barrier);
  }
}

TEST(SchedModelTest, MemoizedIsAchievableAndForcedReplayColdVsWarmAndInvalidation) {
  const CompilationProfile mips1_o2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips1", "-funsigned-char"}};
  const MachineModel mm = MachineModel::FromProfile(mips1_o2);

  auto make_insn = [](const std::string& raw, int luid,
                      Insn::Kind kind = Insn::Kind::kInsn) -> Insn {
    auto pn = ParsePatternAndNotes(raw);
    EXPECT_TRUE(pn.ok()) << raw;
    return Insn{.pn = std::move(*pn), .luid = luid, .kind = kind};
  };

  // Block where `reg_n_sets[72]` (`birthing_insn_p`, `sched.c:2469-2549`) and
  // `live_at_end` govern ready-list priority and forced-replay achievability.
  std::vector<Insn> block = {
      make_insn("(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1)))", 1),
      make_insn("(set (reg:SI 73) (plus:SI (reg:SI 5 a1) (const_int 2)))", 2),
      make_insn("(set (reg:SI 74) (plus:SI (reg:SI 72) (reg:SI 73))) "
                "(expr_list:REG_DEAD (reg:SI 72) (expr_list:REG_DEAD (reg:SI 73) (nil)))",
                3),
      make_insn("(set (reg/i:SI 2 v0) (reg:SI 74)) (expr_list:REG_DEAD (reg:SI 74) (nil))", 4),
      make_insn("(use (reg/i:SI 2 v0))", 5),
  };
  RegFacts facts;
  facts.max_reg_num = 76;
  facts.reg_n_sets[72] = 1;
  facts.reg_n_sets[73] = 1;
  facts.reg_n_sets[74] = 1;
  const absl::btree_set<int> live_end = {2};

  auto check_parity = [&](const std::vector<Insn>& blk, const RegFacts& f,
                          const absl::btree_set<int>& le, bool disable_cap) {
    const DepGraph g = disable_cap
                           ? detail::AnalyzeWithoutPendingListFlushCap(blk, f, mm, Phase::kSched1)
                           : Analyze(blk, f, mm, Phase::kSched1);
    const detail::ForcedReplayResult ref =
        detail::RunForcedReplay(blk, g, f, mm, Phase::kSched1, le, /*continue_on_conflict=*/false);
    // Call 3 times so both 1-hit `IsAchievable` and 2-hit
    // `AnalyzeAndRunForcedReplayCached` caches admit and serve hits.
    for (int rep = 0; rep < 3; ++rep) {
      const detail::ForcedReplayResult got =
          detail::AnalyzeAndRunForcedReplayCached(blk, f, mm, Phase::kSched1, le, disable_cap);
      EXPECT_EQ(got.had_conflict, ref.had_conflict) << "rep=" << rep;
      EXPECT_EQ(got.first_conflict_target, ref.first_conflict_target) << "rep=" << rep;
      EXPECT_EQ(got.first_conflict_competitor, ref.first_conflict_competitor) << "rep=" << rep;
      EXPECT_EQ(got.last_tail, ref.last_tail) << "rep=" << rep;
      EXPECT_EQ(got.constraints.size(), ref.constraints.size()) << "rep=" << rep;
      if (!disable_cap) {
        const bool ach = IsAchievable(blk, f, mm, Phase::kSched1, le);
        EXPECT_EQ(ach, !ref.had_conflict) << "rep=" << rep;
      }
    }
  };

  // Positive: cold vs warm parity across repeated lookups.
  ClearIsAchievableCache();
  check_parity(block, facts, live_end, /*disable_cap=*/false);

  // Negative 1: mutating `facts.reg_n_sets` (changing `birthing_insn_p`) must
  // miss the warm cache and match fresh uncached replay.
  RegFacts multi_set_facts = facts;
  multi_set_facts.reg_n_sets[72] = 2;
  check_parity(block, multi_set_facts, live_end, /*disable_cap=*/false);

  // Negative 2: mutating `live_at_end` must invalidate the cache key.
  const absl::btree_set<int> alt_live_end = {2, 72};
  check_parity(block, facts, alt_live_end, /*disable_cap=*/false);

  // Negative 3: toggling `disable_pending_flush_cap` on a >32-store block must
  // distinguish the cache key (`sched.c:1740-1748` flush cap vs uncapped).
  std::vector<Insn> big_mem_block;
  for (int i = 0; i < 36; ++i) {
    big_mem_block.push_back(
        make_insn(absl::StrFormat(
                      "(set (mem:SI (plus:SI (reg:SI 4 a0) (const_int %d))) (reg:SI 5 a1))", i * 4),
                  i + 1));
  }
  big_mem_block.push_back(
      make_insn("(set (reg:SI 72) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 0))))", 37));
  big_mem_block.push_back(make_insn("(set (reg/i:SI 2 v0) (reg:SI 72))", 38));
  big_mem_block.push_back(make_insn("(use (reg/i:SI 2 v0))", 39));
  check_parity(big_mem_block, facts, live_end, /*disable_cap=*/false);
  check_parity(big_mem_block, facts, live_end, /*disable_cap=*/true);

  // Negative 4: mutating an instruction operand in-place must miss the cache.
  std::vector<Insn> mutated_block = block;
  mutated_block[0] = make_insn("(set (reg:SI 72) (mem:SI (reg:SI 4 a0)))", 1);
  check_parity(mutated_block, facts, live_end, /*disable_cap=*/false);

  // Negative 5: mutating `facts.max_reg_num` (which shifts tail priority
  // `kTailPriority - max_reg_num` and sizes `DepAnalyzer`/`ListScheduler`
  // register bitsets) must miss the warm cache and match fresh uncached replay.
  RegFacts clipped_max_reg_facts = facts;
  clipped_max_reg_facts.max_reg_num = 73;  // Excludes pseudo 73..74 from bitsets.
  check_parity(block, clipped_max_reg_facts, live_end, /*disable_cap=*/false);
  RegFacts larger_max_reg_facts = facts;
  larger_max_reg_facts.max_reg_num = 200;
  check_parity(block, larger_max_reg_facts, live_end, /*disable_cap=*/false);
}

TEST(SchedModelTest, DepAnalyzerStampedLinksAndCallFlushMatchSemantics) {
  const CompilationProfile mips1_o2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips1", "-funsigned-char"}};
  const MachineModel mm = MachineModel::FromProfile(mips1_o2);

  auto make_insn = [](const std::string& raw, int luid,
                      Insn::Kind kind = Insn::Kind::kInsn) -> Insn {
    auto pn = ParsePatternAndNotes(raw);
    EXPECT_TRUE(pn.ok()) << raw;
    return Insn{.pn = std::move(*pn), .luid = luid, .kind = kind};
  };

  auto has_link = [](const DepGraph& g, int from, int to, DepKind kind) {
    for (const Link& l : g.log_links[static_cast<size_t>(from)]) {
      if (l.target == to && l.kind == kind) return true;
    }
    return false;
  };
  auto count_links_to = [](const DepGraph& g, int from, int to) {
    int n = 0;
    for (const Link& l : g.log_links[static_cast<size_t>(from)]) {
      if (l.target == to) ++n;
    }
    return n;
  };

  // Positive: block with a mid-block `kCall`, a pre-call non-call-crossing
  // pseudo (`72` -> `sched_before_next_call`), a call-crossing pseudo (`73`),
  // and a post-call partial-write (`subreg`) whose `REG_DEP_ANTI` link upgrades
  // in-place to `REG_DEP_TRUE` without duplicate entries.
  RegFacts facts;
  facts.max_reg_num = 76;
  facts.reg_n_sets[72] = 1;
  facts.reg_n_sets[73] = 2;
  facts.reg_n_calls_crossed[72] = 0;
  facts.reg_n_calls_crossed[73] = 1;

  std::vector<Insn> with_call = {
      make_insn("(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1)))", 1),
      make_insn("(set (reg:DI 73) (mem:DI (reg:SI 5 a1)))", 2),
      make_insn("(set (reg:SI 4 a0) (reg:SI 72)) (expr_list:REG_DEAD (reg:SI 72) (nil))", 3),
      make_insn("(parallel[ (call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 0)) "
                "(clobber (reg:SI 31 ra)) ])",
                4, Insn::Kind::kCall),
      make_insn("(set (subreg:SI (reg:DI 73) 0) (plus:SI (subreg:SI (reg:DI 73) 0) (const_int 3)))",
                5),
      make_insn("(set (mem:DI (reg:SI 6 a2)) (reg:DI 73)) (expr_list:REG_DEAD (reg:DI 73) (nil))",
                6),
  };
  const DepGraph g_call = Analyze(with_call, facts, mm, Phase::kSched1);
  // Pre-call insn 2 (`REG_DEAD r72`, `reg_n_calls_crossed[72] == 0`) must be
  // flushed onto `kCall` (insn 3) via `sched_before_next_call` with no duplicates.
  EXPECT_TRUE(has_link(g_call, /*from=*/3, /*to=*/2, DepKind::kAnti));
  EXPECT_EQ(count_links_to(g_call, /*from=*/3, /*to=*/2), 1);
  // Post-call RMW partial write (insn 4) depends on insn 1 with `kTrue` (upgraded
  // in-place, never duplicated as both `kAnti` and `kTrue`).
  EXPECT_TRUE(has_link(g_call, /*from=*/4, /*to=*/1, DepKind::kTrue));
  EXPECT_EQ(count_links_to(g_call, /*from=*/4, /*to=*/1), 1);
  // Insn 5 (store reading r73) depends on insn 4 with `kTrue`.
  EXPECT_TRUE(has_link(g_call, /*from=*/5, /*to=*/4, DepKind::kTrue));

  // Negative: removing the `kCall` (`last_call_idx_ == -1`) omits the call
  // barrier while preserving the exact non-call `r73` RMW true-dep chain.
  std::vector<Insn> no_call = {with_call[0], with_call[1], with_call[2], with_call[4],
                               with_call[5]};
  for (size_t i = 0; i < no_call.size(); ++i) no_call[i].luid = static_cast<int>(i + 1);
  const DepGraph g_nocall = Analyze(no_call, facts, mm, Phase::kSched1);
  EXPECT_TRUE(has_link(g_nocall, /*from=*/3, /*to=*/1, DepKind::kTrue));
  EXPECT_EQ(count_links_to(g_nocall, /*from=*/3, /*to=*/1), 1);
  EXPECT_TRUE(has_link(g_nocall, /*from=*/4, /*to=*/3, DepKind::kTrue));
  EXPECT_EQ(count_links_to(g_nocall, /*from=*/2, /*to=*/0), 1);
}

TEST(SchedModelTest, MovstrsiInternal3SplitKindTypeAndConstLibcallNonFlush) {
  // 1. `config/mips/mips.md:3587-3601, 3662-3676`: `movstrsi_internal` has
  //    `(use (const_int align))` at child 6 and split-kind `(use (const_int 0))`
  //    at child 7 (`type = multi`), whereas `movstrsi_internal3` has split-kind
  //    `(use (const_int 2))` as its final child (`type = store`).
  const CompilationProfile r4000_o2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  const MachineModel mm = MachineModel::FromProfile(r4000_o2);

  const RtlPatternAndNotes movstrsi_align2_kind0 = MustParsePn(
      "(parallel[ "
      "(set (mem:BLK (reg:SI 4 a0)) (mem:BLK (reg:SI 5 a1))) "
      "(clobber (reg:SI 8 t0)) (clobber (reg:SI 9 t1)) "
      "(clobber (reg:SI 10 t2)) (clobber (reg:SI 11 t3)) "
      "(use (const_int 16)) (use (const_int 2)) (use (const_int 0)) ] )");
  EXPECT_EQ(mm.TypeOf(movstrsi_align2_kind0, Phase::kSched2), InsnType::kMulti);

  const RtlPatternAndNotes movstrsi_kind2 = MustParsePn(
      "(parallel[ "
      "(set (mem:BLK (reg:SI 4 a0)) (mem:BLK (reg:SI 5 a1))) "
      "(clobber (reg:SI 8 t0)) (clobber (reg:SI 9 t1)) "
      "(clobber (reg:SI 10 t2)) (clobber (reg:SI 11 t3)) "
      "(use (const_int 16)) (use (const_int 4)) (use (const_int 2)) ] )");
  EXPECT_EQ(mm.TypeOf(movstrsi_kind2, Phase::kSched2), InsnType::kStore);

  // 2. `calls.c:436-437, 2225-2236, 2492-2497`, `optabs.c:2614-2617`, and
  //    `sched.c:2251-2257`: a `CALL_INSN` inside a `REG_LIBCALL`..`REG_RETVAL`
  //    libcall sequence is `CONST_CALL_P` even when the call insn itself does
  //    not carry `/u`, so `sched_analyze` must NOT flush pending memory reads
  //    onto the call (positive). Outside `REG_LIBCALL`..`REG_RETVAL`, the same
  //    call is non-const and flushes pending memory reads (negative).
  auto build_block = [](bool wrap_in_libcall) {
    RtlBasicBlock blk;
    blk.id = 0;
    blk.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (reg:SI 17 s1)))");
    blk.AddPatternOnly(wrap_in_libcall
                           ? "(set (reg:SI 4 a0) (reg:SI 18 s2)) (insn_list:REG_LIBCALL (nil))"
                           : "(set (reg:SI 4 a0) (reg:SI 18 s2))");
    blk.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"__moddi3\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    blk.AddPatternOnly(wrap_in_libcall
                           ? "(set (reg:SI 19 s3) (reg:SI 2 v0)) (insn_list:REG_RETVAL (nil))"
                           : "(set (reg:SI 19 s3) (reg:SI 2 v0))");
    blk.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 19 s3)))");
    blk.AddPatternOnly("(use (reg/i:SI 2 v0))");
    blk.SyncRtlInsnsFromInstructions();
    return blk;
  };

  RegFacts facts;
  facts.max_reg_num = 72;

  const ParsedSchedRegion const_libcall_reg = ParseBlockForSchedModel(
      build_block(/*wrap_in_libcall=*/true), /*block_idx=*/0, Phase::kSched2);
  ASSERT_TRUE(const_libcall_reg.valid);
  ASSERT_EQ(const_libcall_reg.sched_block.size(), 6u);
  EXPECT_TRUE(const_libcall_reg.sched_block[2].is_const_call);
  const DepGraph g_const = Analyze(const_libcall_reg.sched_block, facts, mm, Phase::kSched2);
  EXPECT_EQ(FindDepLink(g_const, /*insn_idx=*/2, /*target_idx=*/0), nullptr);

  const ParsedSchedRegion non_const_reg = ParseBlockForSchedModel(
      build_block(/*wrap_in_libcall=*/false), /*block_idx=*/0, Phase::kSched2);
  ASSERT_TRUE(non_const_reg.valid);
  ASSERT_EQ(non_const_reg.sched_block.size(), 6u);
  EXPECT_FALSE(non_const_reg.sched_block[2].is_const_call);
  const DepGraph g_non_const = Analyze(non_const_reg.sched_block, facts, mm, Phase::kSched2);
  EXPECT_NE(FindDepLink(g_non_const, /*insn_idx=*/2, /*target_idx=*/0), nullptr);
}

TEST(SchedModelTest, AlignInvisibleNoConflictClobbersRespectsEntryParamCopyPrefix) {
  // Mirrors `sched.c:3191-3215` + `optabs.c:2487-2523`: in entry block 0,
  // leading O32 parameter-copy instructions (`$s0 = $a0`, `$s1 = $a1`) are
  // pinned ahead of all body insns (`is_entry_block = true`), so
  // `AlignInvisibleNoConflictClobbersForSched2` must keep an invisible
  // `(clobber (reg:DI 10 t2)) (REG_LIBCALL)` AFTER the parameter-copy prefix
  // (positive), whereas with `is_entry_block = false` those moves are ordinary
  // body insns and the clobber can slide earlier if needed (negative/contrast).
  const CompilationProfile prof{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const MachineModel mm = MachineModel::FromProfile(prof);
  RegFacts facts;
  facts.max_reg_num = 72;

  RtlBasicBlock b0;
  b0.id = 0;
  b0.AddPatternOnly("(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (const_int 32)))");
  b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 17 s1))");
  b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 16 s0))");
  b0.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 4 a0))");
  b0.AddPatternOnly("(clobber (reg:DI 10 t2)) (insn_list:REG_LIBCALL (nil))");
  b0.AddPatternOnly("(set (reg:SI 2 v0) (mem/u:SI (reg:SI 6 a2)))");
  b0.AddPatternOnly(
      "(set (subreg:SI (reg:DI 10 t2) 1) (reg:SI 2 v0)) "
      "(expr_list:REG_NO_CONFLICT (reg:SI 2 v0) (nil))");
  b0.AddPatternOnly(
      "(set (subreg:SI (reg:DI 10 t2) 0) (const_int 0)) "
      "(expr_list:REG_NO_CONFLICT (reg:SI 2 v0) (nil))");
  b0.AddPatternOnly("(set (reg:DI 10 t2) (plus:DI (reg:DI 10 t2) (reg:DI 16 s0)))");
  b0.AddPatternOnly(
      "(set (reg/i:DI 2 v0) (reg:DI 10 t2)) "
      "(expr_list:REG_DEAD (reg:DI 10 t2) (nil))");
  b0.AddPatternOnly("(use (reg/i:DI 2 v0))");

  const ParsedSchedRegion pre_reg = ParseBlockForSchedModel(b0, 0, Phase::kSched2);
  ASSERT_TRUE(pre_reg.valid);
  const DepGraph g_pre = Analyze(pre_reg.sched_block, facts, mm, Phase::kSched2);
  const ScheduleResult s_pre =
      Schedule(pre_reg.sched_block, g_pre, facts, mm, Phase::kSched2, /*live_at_end=*/{2, 3});
  ASSERT_EQ(s_pre.order.size(), pre_reg.sched_block.size());

  std::vector<Insn> ach;
  int clob_ach_pos = -1;
  for (size_t i = 0; i < s_pre.order.size(); ++i) {
    Insn copy = pre_reg.sched_block[static_cast<size_t>(s_pre.order[i])];
    copy.luid = static_cast<int>(i);
    if (copy.pn.pattern.op == RtlOp::kClobber) clob_ach_pos = static_cast<int>(i);
    ach.push_back(std::move(copy));
  }
  ASSERT_GE(clob_ach_pos, 0);
  ASSERT_TRUE(IsAchievable(ach, facts, mm, Phase::kSched2, {2, 3}));

  // Displace the invisible clobber BEFORE `s0 = a0` (at slot 0, right after
  // `sp -= 32`) AND also test displacing it after `lw`: verify that
  // `AlignInvisibleNoConflictClobbersForSched2` with `is_entry_block = true`
  // never places the invisible clobber ahead of entry param copy `s0 = a0`,
  // whereas with `is_entry_block = false` it treats `s0 = a0` as a normal move.
  std::vector<Insn> displaced;
  const Insn clob_insn = ach[static_cast<size_t>(clob_ach_pos)];
  int displaced_clob = -1;
  for (int i = 0; i < static_cast<int>(ach.size()); ++i) {
    if (i == clob_ach_pos) continue;
    if (displaced_clob < 0 && ach[static_cast<size_t>(i)].pn.pattern.IsSet() &&
        ach[static_cast<size_t>(i)].pn.pattern.SetDest().op == RtlOp::kSubreg) {
      displaced_clob = static_cast<int>(displaced.size());
      displaced.push_back(clob_insn);
    }
    displaced.push_back(ach[static_cast<size_t>(i)]);
  }
  ASSERT_GE(displaced_clob, 0);
  for (size_t i = 0; i < displaced.size(); ++i) displaced[i].luid = static_cast<int>(i);

  std::vector<uint8_t> mask(displaced.size(), 0);
  mask[static_cast<size_t>(displaced_clob)] = 1;

  // When `displaced` is unachievable, verify `is_entry_block = true` places
  // the clobber AFTER `s0 = a0` and restores `kSched2` achievability; when
  // already achievable, verify `AlignInvisibleNoConflictClobbersForSched2`
  // returns `std::nullopt` for both modes without corrupting the schedule.
  if (!IsAchievable(displaced, facts, mm, Phase::kSched2, {2, 3})) {
    const std::optional<std::vector<int>> entry_perm =
        detail::AlignInvisibleNoConflictClobbersForSched2(displaced, mask, facts, mm, {2, 3},
                                                          /*is_entry_block=*/true);
    ASSERT_TRUE(entry_perm.has_value());
    std::vector<Insn> entry_aligned;
    int entry_clob_pos = -1;
    int param_copy_pos = -1;
    for (size_t pos = 0; pos < entry_perm->size(); ++pos) {
      Insn copy = displaced[static_cast<size_t>((*entry_perm)[pos])];
      copy.luid = static_cast<int>(pos);
      if (copy.pn.pattern.op == RtlOp::kClobber) {
        entry_clob_pos = static_cast<int>(pos);
      } else if (copy.pn.pattern.IsSet() && copy.pn.pattern.SetDest().IsHardReg() &&
                 copy.pn.pattern.SetSrc().IsHardReg() && copy.pn.pattern.SetSrc().RegNo() == 4) {
        param_copy_pos = static_cast<int>(pos);
      }
      entry_aligned.push_back(std::move(copy));
    }
    EXPECT_GT(entry_clob_pos, param_copy_pos);
    EXPECT_TRUE(IsAchievable(entry_aligned, facts, mm, Phase::kSched2, {2, 3}));
  } else {
    EXPECT_FALSE(detail::AlignInvisibleNoConflictClobbersForSched2(displaced, mask, facts, mm,
                                                                   {2, 3}, /*is_entry_block=*/true)
                     .has_value());
  }

  // Construct an authentic `kSched2`-scheduled entry block where `s0 = a0`
  // (`luid 0`), `s1 = a1` (`luid 1`), and `(clobber (reg:DI 10 t2))` (`luid 2`)
  // all tie at priority 3 (`sched.c:3191-3215` pins `s0 = a0; s1 = a1` ahead of
  // `clobber`). After displacing `clobber` later (making `IsAchievable == false`),
  // `is_entry_block = true` defers the entry param copies in reverse order so
  // `clobber` lands strictly AFTER `s0 = a0; s1 = a1` (`clob_pos > last_param`),
  // whereas `is_entry_block = false` slides `clobber` ahead of `s0 = a0; s1 = a1`
  // (`non_entry_clob_pos < non_entry_last_param`).
  {
    RtlBasicBlock pre_eb;
    pre_eb.id = 0;
    pre_eb.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 4 a0))");
    pre_eb.AddPatternOnly("(set (reg:SI 17 s1) (reg:SI 5 a1))");
    pre_eb.AddPatternOnly("(clobber (reg:DI 10 t2)) (insn_list:REG_LIBCALL (nil))");
    pre_eb.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 16 s0) (const_int 1)))");
    pre_eb.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 17 s1) (const_int 2)))");
    pre_eb.AddPatternOnly("(set (reg:SI 8 t0) (xor:SI (reg:SI 8 t0) (const_int 3)))");
    pre_eb.AddPatternOnly("(set (reg:SI 9 t1) (xor:SI (reg:SI 9 t1) (const_int 5)))");
    pre_eb.AddPatternOnly("(set (reg:SI 2 v0) (mem/u:SI (reg:SI 7 a3)))");
    pre_eb.AddPatternOnly(
        "(set (subreg:SI (reg:DI 10 t2) 1) (reg:SI 2 v0)) "
        "(expr_list:REG_NO_CONFLICT (reg:SI 2 v0) (nil))");
    pre_eb.AddPatternOnly("(set (mem:SI (reg:SI 6 a2)) (reg:SI 8 t0))");
    pre_eb.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 6 a2) (const_int 4))) (reg:SI 9 t1))");
    pre_eb.AddPatternOnly(
        "(set (subreg:SI (reg:DI 10 t2) 0) (const_int 0)) "
        "(expr_list:REG_NO_CONFLICT (reg:SI 2 v0) (nil))");
    pre_eb.AddPatternOnly("(set (reg:DI 10 t2) (xor:DI (reg:DI 10 t2) (reg:DI 12 t4)))");
    pre_eb.AddPatternOnly(
        "(set (reg/i:DI 2 v0) (reg:DI 10 t2)) (expr_list:REG_DEAD (reg:DI 10 t2) (nil))");
    pre_eb.AddPatternOnly("(use (reg/i:DI 2 v0))");

    const ParsedSchedRegion ereg = ParseBlockForSchedModel(pre_eb, 0, Phase::kSched2);
    ASSERT_TRUE(ereg.valid);
    const DepGraph eg = Analyze(ereg.sched_block, facts, mm, Phase::kSched2);
    const ScheduleResult es =
        Schedule(ereg.sched_block, eg, facts, mm, Phase::kSched2, /*live_at_end=*/{2, 3});
    ASSERT_EQ(es.order.size(), ereg.sched_block.size());

    std::vector<Insn> each;
    int eclob_pos = -1;
    for (size_t i = 0; i < es.order.size(); ++i) {
      Insn copy = ereg.sched_block[static_cast<size_t>(es.order[i])];
      copy.luid = static_cast<int>(i);
      if (copy.pn.pattern.op == RtlOp::kClobber) eclob_pos = static_cast<int>(i);
      each.push_back(std::move(copy));
    }
    ASSERT_GE(eclob_pos, 0);
    ASSERT_TRUE(IsAchievable(each, facts, mm, Phase::kSched2, {2, 3}));

    // Displace `clobber` immediately before `(subreg:SI (reg:DI 10 t2) 1)`.
    std::vector<Insn> edisp;
    const Insn eclob_insn = each[static_cast<size_t>(eclob_pos)];
    int edisp_clob = -1;
    for (int i = 0; i < static_cast<int>(each.size()); ++i) {
      if (i == eclob_pos) continue;
      if (edisp_clob < 0 && each[static_cast<size_t>(i)].pn.pattern.IsSet() &&
          each[static_cast<size_t>(i)].pn.pattern.SetDest().op == RtlOp::kSubreg) {
        edisp_clob = static_cast<int>(edisp.size());
        edisp.push_back(eclob_insn);
      }
      edisp.push_back(each[static_cast<size_t>(i)]);
    }
    ASSERT_GE(edisp_clob, 0);
    for (size_t i = 0; i < edisp.size(); ++i) edisp[i].luid = static_cast<int>(i);
    ASSERT_FALSE(IsAchievable(edisp, facts, mm, Phase::kSched2, {2, 3}));

    std::vector<uint8_t> emask(edisp.size(), 0);
    emask[static_cast<size_t>(edisp_clob)] = 1;
    auto find_positions = [&](const std::vector<int>& perm) {
      int cpos = -1;
      int lparam = -1;
      for (int pos = 0; pos < static_cast<int>(perm.size()); ++pos) {
        const Insn& in = edisp[static_cast<size_t>(perm[static_cast<size_t>(pos)])];
        if (in.pn.pattern.op == RtlOp::kClobber) {
          cpos = pos;
        } else if (in.pn.pattern.IsSet() && in.pn.pattern.SetDest().IsHardReg() &&
                   in.pn.pattern.SetSrc().IsHardReg() &&
                   (in.pn.pattern.SetSrc().RegNo() == 4 || in.pn.pattern.SetSrc().RegNo() == 5)) {
          lparam = pos;
        }
      }
      return std::make_pair(cpos, lparam);
    };

    const std::optional<std::vector<int>> non_entry_perm =
        detail::AlignInvisibleNoConflictClobbersForSched2(edisp, emask, facts, mm, {2, 3},
                                                          /*is_entry_block=*/false);
    ASSERT_TRUE(non_entry_perm.has_value());
    const auto [ne_clob_pos, ne_last_param] = find_positions(*non_entry_perm);
    EXPECT_LT(ne_clob_pos, ne_last_param);

    const std::optional<std::vector<int>> eperm =
        detail::AlignInvisibleNoConflictClobbersForSched2(edisp, emask, facts, mm, {2, 3},
                                                          /*is_entry_block=*/true);
    ASSERT_TRUE(eperm.has_value());
    const auto [e_clob_pos, e_last_param] = find_positions(*eperm);
    EXPECT_GT(e_clob_pos, e_last_param);
  }
}

TEST(SchedModelTest, UpdateConstCallAndLibcallStackDistinguishesNoConflictAndLibcall) {
  // Mirrors `optabs.c:2485-2526` (`emit_no_conflict_block`), `optabs.c:2554-2618`
  // (`emit_libcall_block`), `calls.c:436-437, 2225-2236`, and `sched.c:2251-2257, 4803-4821`:
  // an unpaired `(clobber ...)` or `REG_NO_CONFLICT` `REG_LIBCALL` (whose closing
  // self-move `REG_RETVAL` was deleted by `sched2`) must NEVER leak `is_const_call`
  // onto a later unrelated non-`/u` `CALL_INSN`, while a genuine `emit_libcall_block`
  // still marks its contained call `is_const_call = true` and closes cleanly on `REG_RETVAL`.
  auto make_insn = [](const std::string& rtl, Insn::Kind kind, int luid) {
    Insn insn;
    auto parsed = ParsePatternAndNotes(rtl);
    EXPECT_TRUE(parsed.ok()) << rtl;
    insn.pn = std::move(*parsed);
    insn.kind = kind;
    insn.luid = luid;
    return insn;
  };

  // Positive: unpaired `(clobber (reg:DI 4 a0)) (REG_LIBCALL)` leaves later
  // `__fixdfdi` call non-const (`is_const_call == false`), preserving the
  // `kSched2` memory dependence barrier against a preceding global store.
  {
    std::vector<LibcallScopeEntry> stack;
    Insn clob =
        make_insn("(clobber (reg:DI 4 a0)) (insn_list:REG_LIBCALL (nil))", Insn::Kind::kInsn, 0);
    Insn store = make_insn("(set (mem/s:DI (symbol_ref:SI (\"g_clock\"))) (reg:DI 16 s0))",
                           Insn::Kind::kInsn, 1);
    Insn call = make_insn(
        "(parallel[ (set (reg:DI 2 v0) (call (mem:SI (symbol_ref:SI (\"__fixdfdi\"))) "
        "(const_int 0))) (clobber (reg:SI 31 ra)) ] )",
        Insn::Kind::kCall, 2);
    UpdateConstCallAndLibcallStack(&clob, &stack);
    UpdateConstCallAndLibcallStack(&store, &stack);
    UpdateConstCallAndLibcallStack(&call, &stack);
    EXPECT_FALSE(call.is_const_call);

    const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}, {}};
    const MachineModel mm = MachineModel::FromProfile(o2_prof);
    const RegFacts facts;
    const std::vector<Insn> blk = {clob, store, call};
    const DepGraph g = Analyze(blk, facts, mm, Phase::kSched2);
    const bool has_store_to_call_dep = std::any_of(g.log_links[2].begin(), g.log_links[2].end(),
                                                   [](const Link& l) { return l.target == 1; });
    EXPECT_TRUE(has_store_to_call_dep);
  }

  // Positive 2: `REG_NO_CONFLICT`-tagged `REG_LIBCALL` (without leading
  // `clobber`) also does not mark a subsequent non-`/u` call as const.
  {
    std::vector<LibcallScopeEntry> stack;
    Insn nc = make_insn(
        "(set (subreg:SI (reg:DI 4 a0) 0) (const_int 0)) "
        "(expr_list:REG_NO_CONFLICT (reg:SI 16 s0) (insn_list:REG_LIBCALL (nil)))",
        Insn::Kind::kInsn, 0);
    Insn call = make_insn(
        "(parallel[ (set (reg:DI 2 v0) (call (mem:SI (symbol_ref:SI (\"__fixdfdi\"))) "
        "(const_int 0))) (clobber (reg:SI 31 ra)) ] )",
        Insn::Kind::kCall, 1);
    UpdateConstCallAndLibcallStack(&nc, &stack);
    UpdateConstCallAndLibcallStack(&call, &stack);
    EXPECT_FALSE(call.is_const_call);
  }

  // Negative/contrast: genuine `emit_libcall_block` nested after an unpaired
  // `no_conflict` `(clobber ...)` marks its inner call `is_const_call = true`,
  // pops cleanly on EITHER a normal `(set $s0 $v0)` OR a post-reload self-move
  // `(set $v0 $v0)` `REG_RETVAL` (since `saw_call == true` on the libcall scope
  // entry), and leaves a following non-`/u` call non-const (`is_const_call == false`).
  for (const bool self_move_retval : {false, true}) {
    std::vector<LibcallScopeEntry> stack;
    Insn nc_clob =
        make_insn("(clobber (reg:DI 4 a0)) (insn_list:REG_LIBCALL (nil))", Insn::Kind::kInsn, 0);
    Insn lc_arg = make_insn("(set (reg:DF 44 $f12) (reg:DF 52 $f20)) (insn_list:REG_LIBCALL (nil))",
                            Insn::Kind::kInsn, 1);
    Insn lc_call = make_insn(
        "(parallel[ (set (reg:DI 2 v0) (call (mem:SI (symbol_ref:SI (\"__fixdfdi\"))) "
        "(const_int 0))) (clobber (reg:SI 31 ra)) ] )",
        Insn::Kind::kCall, 2);
    Insn lc_ret = make_insn(self_move_retval
                                ? "(set (reg:DI 2 v0) (reg:DI 2 v0)) (insn_list:REG_RETVAL (nil))"
                                : "(set (reg:DI 16 s0) (reg:DI 2 v0)) (insn_list:REG_RETVAL (nil))",
                            Insn::Kind::kInsn, 3);
    Insn later_call = make_insn(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"ExtFunc\"))) "
        "(const_int 0))) (clobber (reg:SI 31 ra)) ] )",
        Insn::Kind::kCall, 4);
    UpdateConstCallAndLibcallStack(&nc_clob, &stack);
    UpdateConstCallAndLibcallStack(&lc_arg, &stack);
    UpdateConstCallAndLibcallStack(&lc_call, &stack);
    UpdateConstCallAndLibcallStack(&lc_ret, &stack);
    UpdateConstCallAndLibcallStack(&later_call, &stack);
    EXPECT_TRUE(lc_call.is_const_call) << "self_move_retval=" << self_move_retval;
    EXPECT_FALSE(later_call.is_const_call) << "self_move_retval=" << self_move_retval;
  }
}

TEST(SchedModelTest,
     AlignInvisibleNoConflictClobbersIgnoresEntryParamCopyAntiDepPositiveAndNegative) {
  // Mirrors `sched.c:2385-2429` (`rank_for_schedule`) + `optabs.c:2485-2526`:
  // in block 0 (`is_entry_block == true`), an entry parameter copy
  // `(set (reg:SI 20 s4) (reg:SI 6 a2))` is pinned at block start, so its
  // `REG_DEP_ANTI` onto `(clobber (reg:DI 6 a2)) (REG_LIBCALL)` must NOT cause
  // `blocks_vis` to invert sibling clobbers `(clobber $2)` and `(clobber $6)`.
  // When `is_entry_block == false`, `entry_param_mask` is zero so `blocks_vis`
  // remains active for the non-entry body insn reading `$6`.
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}, {}};
  const MachineModel mm = MachineModel::FromProfile(o2_prof);
  const RegFacts facts;

  // Build an authentic `kSched2`-scheduled entry block matching the priority-3
  // tie structure (`sched.c:3191-3215`): entry param copy `s4 = a2` (`$20=$6`)
  // and both sibling `REG_LIBCALL` clobbers `(clobber $t2)` and `(clobber $a2)`
  // (where `(clobber $a2)` has a `REG_DEP_ANTI` on `s4 = a2`) all tie at the
  // same `kSched2` priority. Displace both clobbers right before the first
  // `subreg` write.
  RtlBasicBlock pre_eb;
  pre_eb.id = 0;
  pre_eb.AddPatternOnly("(set (reg:SI 20 s4) (reg:SI 6 a2))");
  pre_eb.AddPatternOnly("(clobber (reg:DI 10 t2)) (insn_list:REG_LIBCALL (nil))");
  pre_eb.AddPatternOnly("(clobber (reg:DI 6 a2)) (insn_list:REG_LIBCALL (nil))");
  pre_eb.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 20 s4) (const_int 1)))");
  pre_eb.AddPatternOnly("(set (reg:SI 8 t0) (xor:SI (reg:SI 8 t0) (const_int 3)))");
  pre_eb.AddPatternOnly("(set (reg:SI 2 v0) (mem/u:SI (reg:SI 4 a0)))");
  pre_eb.AddPatternOnly("(set (reg:SI 3 v1) (mem/u:SI (reg:SI 5 a1)))");
  pre_eb.AddPatternOnly(
      "(set (subreg:SI (reg:DI 10 t2) 1) (reg:SI 2 v0)) "
      "(expr_list:REG_NO_CONFLICT (reg:SI 2 v0) (nil))");
  pre_eb.AddPatternOnly(
      "(set (subreg:SI (reg:DI 6 a2) 1) (reg:SI 3 v1)) "
      "(expr_list:REG_NO_CONFLICT (reg:SI 3 v1) (nil))");
  pre_eb.AddPatternOnly("(set (mem:SI (reg:SI 16 s0)) (reg:SI 8 t0))");
  pre_eb.AddPatternOnly(
      "(set (subreg:SI (reg:DI 10 t2) 0) (const_int 0)) "
      "(expr_list:REG_NO_CONFLICT (reg:SI 2 v0) (nil))");
  pre_eb.AddPatternOnly(
      "(set (subreg:SI (reg:DI 6 a2) 0) (const_int 0)) "
      "(expr_list:REG_NO_CONFLICT (reg:SI 3 v1) (nil))");
  pre_eb.AddPatternOnly("(set (reg:DI 10 t2) (xor:DI (reg:DI 10 t2) (reg:DI 6 a2)))");
  pre_eb.AddPatternOnly(
      "(set (reg/i:DI 2 v0) (reg:DI 10 t2)) (expr_list:REG_DEAD (reg:DI 10 t2) (nil))");
  pre_eb.AddPatternOnly("(use (reg/i:DI 2 v0))");

  const ParsedSchedRegion reg = ParseBlockForSchedModel(pre_eb, 0, Phase::kSched2);
  ASSERT_TRUE(reg.valid);
  const DepGraph g = Analyze(reg.sched_block, facts, mm, Phase::kSched2);
  const ScheduleResult s =
      Schedule(reg.sched_block, g, facts, mm, Phase::kSched2, /*live_at_end=*/{2, 3, 20});
  ASSERT_EQ(s.order.size(), reg.sched_block.size());

  std::vector<Insn> ach;
  int orig_t2 = -1;
  int orig_a2 = -1;
  for (size_t i = 0; i < s.order.size(); ++i) {
    Insn copy = reg.sched_block[static_cast<size_t>(s.order[i])];
    copy.luid = static_cast<int>(i);
    if (copy.pn.pattern.op == RtlOp::kClobber) {
      if (copy.pn.pattern.children[0].RegNo() == 10) orig_t2 = static_cast<int>(i);
      if (copy.pn.pattern.children[0].RegNo() == 6) orig_a2 = static_cast<int>(i);
    }
    ach.push_back(std::move(copy));
  }
  ASSERT_GE(orig_t2, 0);
  ASSERT_GE(orig_a2, 0);
  ASSERT_TRUE(IsAchievable(ach, facts, mm, Phase::kSched2, {2, 3, 20}));

  // Displace both clobbers right before the first `(subreg ...)` write.
  std::vector<Insn> disp;
  std::vector<uint8_t> invis_mask;
  const Insn clob_t2 = ach[static_cast<size_t>(orig_t2)];
  const Insn clob_a2 = ach[static_cast<size_t>(orig_a2)];
  bool inserted = false;
  for (int i = 0; i < static_cast<int>(ach.size()); ++i) {
    if (i == orig_t2 || i == orig_a2) continue;
    const RtlExpr& pat = ach[static_cast<size_t>(i)].pn.pattern;
    if (!inserted && pat.IsSet() && pat.SetDest().op == RtlOp::kSubreg) {
      disp.push_back(clob_t2);
      invis_mask.push_back(1);
      disp.push_back(clob_a2);
      invis_mask.push_back(1);
      inserted = true;
    }
    disp.push_back(ach[static_cast<size_t>(i)]);
    invis_mask.push_back(0);
  }
  ASSERT_TRUE(inserted);
  for (size_t i = 0; i < disp.size(); ++i) disp[i].luid = static_cast<int>(i);

  auto find_positions = [&](const std::vector<int>& perm) {
    int p_copy = -1;
    int p_t2 = -1;
    int p_a2 = -1;
    for (int i = 0; i < static_cast<int>(perm.size()); ++i) {
      const Insn& in = disp[static_cast<size_t>(perm[static_cast<size_t>(i)])];
      if (in.pn.pattern.op == RtlOp::kClobber) {
        if (in.pn.pattern.children[0].RegNo() == 10) p_t2 = i;
        if (in.pn.pattern.children[0].RegNo() == 6) p_a2 = i;
      } else if (in.pn.pattern.IsSet() && in.pn.pattern.SetDest().IsHardReg() &&
                 in.pn.pattern.SetDest().RegNo() == 20) {
        p_copy = i;
      }
    }
    return std::tuple<int, int, int>(p_copy, p_t2, p_a2);
  };

  // Positive (`is_entry_block = true`): entry param copy `(set $s4 $a2)` does
  // NOT trigger `blocks_vis`, so `(clobber $t2)` stays before `(clobber $a2)`
  // and both sit after `(set $s4 $a2)`.
  {
    const std::optional<std::vector<int>> perm =
        detail::AlignInvisibleNoConflictClobbersForSched2(disp, invis_mask, facts, mm, {2, 3, 20},
                                                          /*is_entry_block=*/true);
    ASSERT_TRUE(perm.has_value());
    const auto [p_copy, p_t2, p_a2] = find_positions(*perm);
    EXPECT_LT(p_copy, p_t2);
    EXPECT_LT(p_t2, p_a2);
  }

  // Negative/contrast (`is_entry_block = false`): `(set $s4 $a2)` is NOT an
  // entry param copy (`entry_param_mask == 0`), so `blocks_vis` keeps
  // `(clobber $a2)` after `(set $s4 $a2)` while sliding `(clobber $t2)` ahead
  // of `(set $s4 $a2)`.
  {
    const std::optional<std::vector<int>> perm =
        detail::AlignInvisibleNoConflictClobbersForSched2(disp, invis_mask, facts, mm, {2, 3, 20},
                                                          /*is_entry_block=*/false);
    ASSERT_TRUE(perm.has_value());
    const auto [p_copy, p_t2, p_a2] = find_positions(*perm);
    EXPECT_LT(p_t2, p_copy);
    EXPECT_GT(p_a2, p_copy);
  }

  // Negative/positive for `PARALLEL` `CLOBBER` tracking in
  // `ComputeEntryParamCopyMaskForSched2`: a leading `PARALLEL` that clobbers
  // `$6` (`$a2`) marks `$6` in `written`, disqualifying `(set $s4 $a2)` from
  // being an entry param copy (so `p_t2 < p_copy < p_a2` even with
  // `is_entry_block = true`), whereas clobbering unrelated `$7` (`$a3`) leaves
  // `(set $s4 $a2)` in `entry_param_mask` (`p_copy < p_t2 < p_a2`).
  for (bool clobber_a2 : {true, false}) {
    RtlBasicBlock pb;
    pb.id = 0;
    pb.AddPatternOnly(clobber_a2 ? "(parallel[ (set (reg:SI 19 s3) (reg:SI 5 a1)) "
                                   "(clobber (reg:SI 6 a2)) ] )"
                                 : "(parallel[ (set (reg:SI 19 s3) (reg:SI 5 a1)) "
                                   "(clobber (reg:SI 7 a3)) ] )");
    for (const std::string& insn_str : pre_eb.instructions) {
      pb.AddPatternOnly(insn_str);
    }
    const ParsedSchedRegion p_reg = ParseBlockForSchedModel(pb, 0, Phase::kSched2);
    ASSERT_TRUE(p_reg.valid);
    const DepGraph p_g = Analyze(p_reg.sched_block, facts, mm, Phase::kSched2);
    const ScheduleResult p_s =
        Schedule(p_reg.sched_block, p_g, facts, mm, Phase::kSched2, {2, 3, 19, 20});
    ASSERT_EQ(p_s.order.size(), p_reg.sched_block.size());
    std::vector<Insn> p_ach;
    int p_orig_t2 = -1;
    int p_orig_a2 = -1;
    for (size_t i = 0; i < p_s.order.size(); ++i) {
      Insn copy = p_reg.sched_block[static_cast<size_t>(p_s.order[i])];
      copy.luid = static_cast<int>(i);
      if (copy.pn.pattern.op == RtlOp::kClobber) {
        if (copy.pn.pattern.children[0].RegNo() == 10) p_orig_t2 = static_cast<int>(i);
        if (copy.pn.pattern.children[0].RegNo() == 6) p_orig_a2 = static_cast<int>(i);
      }
      p_ach.push_back(std::move(copy));
    }
    ASSERT_GE(p_orig_t2, 0);
    ASSERT_GE(p_orig_a2, 0);
    std::vector<Insn> p_disp;
    std::vector<uint8_t> p_mask;
    bool p_ins = false;
    for (int i = 0; i < static_cast<int>(p_ach.size()); ++i) {
      if (i == p_orig_t2 || i == p_orig_a2) continue;
      const RtlExpr& pat = p_ach[static_cast<size_t>(i)].pn.pattern;
      if (!p_ins && pat.IsSet() && pat.SetDest().op == RtlOp::kSubreg) {
        p_disp.push_back(p_ach[static_cast<size_t>(p_orig_t2)]);
        p_mask.push_back(1);
        p_disp.push_back(p_ach[static_cast<size_t>(p_orig_a2)]);
        p_mask.push_back(1);
        p_ins = true;
      }
      p_disp.push_back(p_ach[static_cast<size_t>(i)]);
      p_mask.push_back(0);
    }
    ASSERT_TRUE(p_ins);
    for (size_t i = 0; i < p_disp.size(); ++i) p_disp[i].luid = static_cast<int>(i);
    const std::optional<std::vector<int>> perm = detail::AlignInvisibleNoConflictClobbersForSched2(
        p_disp, p_mask, facts, mm, {2, 3, 19, 20}, /*is_entry_block=*/true);
    ASSERT_TRUE(perm.has_value());
    int pos_copy = -1;
    int pos_t2 = -1;
    int pos_a2 = -1;
    for (int i = 0; i < static_cast<int>(perm->size()); ++i) {
      const Insn& in = p_disp[static_cast<size_t>((*perm)[static_cast<size_t>(i)])];
      if (in.pn.pattern.op == RtlOp::kClobber) {
        if (in.pn.pattern.children[0].RegNo() == 10) pos_t2 = i;
        if (in.pn.pattern.children[0].RegNo() == 6) pos_a2 = i;
      } else if (in.pn.pattern.IsSet() && in.pn.pattern.SetDest().IsHardReg() &&
                 in.pn.pattern.SetDest().RegNo() == 20) {
        pos_copy = i;
      }
    }
    if (clobber_a2) {
      EXPECT_LT(pos_t2, pos_copy);
      EXPECT_GT(pos_a2, pos_copy);
    } else {
      EXPECT_LT(pos_copy, pos_t2);
      EXPECT_LT(pos_t2, pos_a2);
    }
  }
}

TEST(SchedModelTest, CollectSched1GuidanceOrdersHoistsSunkMultiCycleConsumer) {
  // Mirrors `sched.c:1425-1498, 2578-2608` (`insn_cost` / `schedule_block`):
  // when a multi-cycle `Phase::kSched1` producer `p = 0` (`lw` with 3-cycle
  // R4000 `ResultReadyCost`) is pulled downward (`sp > p`) by a higher-priority
  // load chain `g = 1` while `p`'s true consumer `c_p = 7` sits sunk at the end
  // of the block, `CollectSched1GuidanceOrders` uses `MachineModel` `prod_ready`
  // (`link_cost == 3 > 1`) to emit latency-offset hoisted guidance orders
  // placing `c_p` at `p + link_cost` (`pos == 3`). Replacing `p` with a 1-cycle
  // ALU producer (`link_cost == 1`) does not emit the `p + 3` latency-offset
  // hoist, and adding a true dependence from `6 -> 7` prevents hoisting `7`
  // alone ahead of `6`.
  const CompilationProfile r4000_prof{.optimize_level = 2,
                                      .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  const MachineModel mm = MachineModel::FromProfile(r4000_prof);

  auto run_guidance = [&](bool multi_cycle_prod, bool chain_cons_on_prev) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly(multi_cycle_prod
                          ? "(set (reg:SI 80) (mem:SI (reg:SI 4 a0)))"
                          : "(set (reg:SI 80) (plus:SI (reg:SI 4 a0) (const_int 11)))");
    b0.AddPatternOnly("(set (reg:SI 81) (mem:SI (reg:SI 5 a1)))");
    b0.AddPatternOnly(
        "(set (reg:SI 82) (plus:SI (reg:SI 81) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 81) (nil))");
    b0.AddPatternOnly(
        "(set (reg:SI 83) (plus:SI (reg:SI 82) (const_int 2))) "
        "(expr_list:REG_DEAD (reg:SI 82) (nil))");
    b0.AddPatternOnly(
        "(set (reg:SI 84) (plus:SI (reg:SI 83) (const_int 3))) "
        "(expr_list:REG_DEAD (reg:SI 83) (nil))");
    b0.AddPatternOnly("(set (reg:SI 85) (plus:SI (reg:SI 6 a2) (const_int 4)))");
    b0.AddPatternOnly("(set (reg:SI 86) (plus:SI (reg:SI 7 a3) (const_int 5)))");
    b0.AddPatternOnly(chain_cons_on_prev
                          ? "(set (reg:SI 87) (plus:SI (reg:SI 80) (reg:SI 86))) "
                            "(expr_list:REG_DEAD (reg:SI 80) (nil))"
                          : "(set (reg:SI 87) (ashiftrt:SI (reg:SI 80) (const_int 2))) "
                            "(expr_list:REG_DEAD (reg:SI 80) (nil))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {b0};
    ReconstructRtlLiveness(&cfg, r4000_prof);
    const RegFacts facts = RegFacts::FromCfg(cfg, r4000_prof, Phase::kSched1);
    const ParsedSchedRegion reg = ParseBlockForSchedModel(cfg.rpo_blocks[0], 0, Phase::kSched1);
    return detail::CollectSched1GuidanceOrders(reg.sched_block, facts, mm,
                                               /*live_at_end=*/{84, 85, 86, 87}, /*max_orders=*/16);
  };

  // Positive: 3-cycle load producer at `p = 0` emits the `lat_pos = 3` hoist
  // `[0, 1, 2, 7, 3, 4, 5, 6]`.
  const std::vector<int> expected_lat3_hoist = {0, 1, 2, 7, 3, 4, 5, 6};
  {
    const auto orders = run_guidance(/*multi_cycle_prod=*/true, /*chain_cons_on_prev=*/false);
    EXPECT_NE(std::find(orders.begin(), orders.end(), expected_lat3_hoist), orders.end());
  }

  // Negative 1: 1-cycle ALU producer (`link_cost == 1`) does not emit `lat_pos = 3`.
  {
    const auto orders = run_guidance(/*multi_cycle_prod=*/false, /*chain_cons_on_prev=*/false);
    EXPECT_EQ(std::find(orders.begin(), orders.end(), expected_lat3_hoist), orders.end());
  }

  // Negative 2: when `7` depends on `6`, `7` is never placed ahead of `6` in any
  // emitted guidance order.
  {
    const auto orders = run_guidance(/*multi_cycle_prod=*/true, /*chain_cons_on_prev=*/true);
    ASSERT_FALSE(orders.empty());
    for (const auto& ord : orders) {
      const auto pos6 = std::find(ord.begin(), ord.end(), 6);
      const auto pos7 = std::find(ord.begin(), ord.end(), 7);
      ASSERT_NE(pos6, ord.end());
      ASSERT_NE(pos7, ord.end());
      EXPECT_LT(pos6, pos7);
    }
  }
}

TEST(SchedModelTest,
     AlignInvisibleNoConflictClobbersKeepsPreClobberExtendSrcLoadAheadPositiveAndNegative) {
  // Mirrors `optabs.c:2445-2488`, `sched.c:1375-1388, 1438, 1732, 2428,
  // 2469-2548, 2581-2605`, and `config/mips/mips.md:153-159`:
  // - Positive 1 (post-call plain `MEM` load): `lw $6, 40($sp)` feeds
  //   `(subreg:SI (reg:DI 2 v0) 1)` and `(clobber (reg:DI 2 v0))` is bounded by
  //   `CALL_INSN` (`!log_links[c].empty()`), so `load_pos < clob_pos`.
  // - Positive 2 (non-call bounded clobber + `zero_extend:SI (mem:HI ...)` on
  //   non-stack base `$s0`): a prior read of `$v0` bounds `(clobber (reg:DI 2
  //   v0))` (`!log_links[c].empty()`), and `lhu $6, 40($s0)` unwraps
  //   `zero_extend` around `MEM`, keeping `load_pos < clob_pos`.
  // - Positive 3 (non-call bounded clobber + `sign_extend:SI (mem:QI ...)`):
  //   `lb $6, 40($s0)` unwraps `sign_extend` around `MEM`, keeping
  //   `load_pos < clob_pos`.
  // - Negative 1 (unconstrained clobber, `log_links[c].empty()`): without a
  //   prior call or `$v0/$v1` dependence, `(clobber (reg:DI 2 v0))` has minimum
  //   `priority == 1` (`birthing_insn_p == 0`) and hoists ahead of `lw $6,
  //   40($sp)` (`clob_pos < load_pos`).
  // - Negative 2 (unrelated load): `lw $10, 40($sp)` feeding a non-`NO_CONFLICT`
  //   consumer still hoists `(clobber (reg:DI 2 v0))` ahead of the load
  //   (`clob_pos < load_pos`).
  const CompilationProfile r4k_prof{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  const MachineModel mm = MachineModel::FromProfile(r4k_prof);
  RegFacts facts;
  enum class BoundKind { kCall, kNonCallV0Read, kUnconstrained };
  auto run_case = [&](BoundKind bound_kind, std::string_view load_rhs, bool load_feeds_subreg,
                      bool expect_load_before_clob_in_seed) {
    const std::string load_pat =
        absl::StrCat("(set (reg:SI ", load_feeds_subreg ? "6 a2" : "10 t2", ") ", load_rhs, ")");
    const int subreg_src = load_feeds_subreg ? 6 : 9;
    std::vector<Insn> seed;
    int luid = 0;
    if (bound_kind == BoundKind::kCall) {
      seed.push_back(
          MakeInsn("(parallel[ (set (reg:DF 32 $f0) (call (mem:SI (reg:SI 2 v0)) (const_int 40))) "
                   "(clobber (reg:SI 31 ra)) ] )",
                   luid++, Insn::Kind::kCall));
    } else if (bound_kind == BoundKind::kNonCallV0Read) {
      seed.push_back(
          MakeInsn("(set (reg:SI 17 s1) (plus:SI (reg:SI 2 v0) (const_int 1)))", luid++));
    }
    if (expect_load_before_clob_in_seed) {
      seed.push_back(MakeInsn(load_pat, luid++));
      seed.push_back(MakeInsn("(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))", luid++));
    } else {
      seed.push_back(MakeInsn("(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))", luid++));
      seed.push_back(MakeInsn(load_pat, luid++));
      if (!load_feeds_subreg) {
        // Non-load (`type == xfer`, latency 2) producer of `subreg_src = $9`:
        // ensures `displaced` is non-achievable while testing that neither the
        // unrelated `lw $10, 40($sp)` nor a non-load extend source holds
        // `(clobber (reg:DI 2 v0))` late.
        seed.push_back(MakeInsn("(set (reg:SI 9 t1) (reg:SI 32 $f0))", luid++));
      }
    }
    seed.push_back(
        MakeInsn("(parallel[ (set (reg:DI 4 a0) (plus:DI (reg:DI 18 s2) (const_int 17))) "
                 "(clobber (reg:SI 7 a3)) ] )",
                 luid++));
    seed.push_back(
        MakeInsn("(set (reg:DF 52 $f20) (plus:DF (reg:DF 52 $f20) (reg:DF 32 $f0)))", luid++));
    seed.push_back(MakeInsn(
        "(set (subreg:SI (reg:DI 2 v0) 1) (reg:SI " + std::to_string(subreg_src) + "))", luid++));
    seed.push_back(MakeInsn("(set (subreg:SI (reg:DI 2 v0) 0) (ashiftrt:SI (reg:SI " +
                                std::to_string(subreg_src) + ") (const_int 31)))",
                            luid++));
    seed.push_back(
        MakeInsn("(parallel[ (set (reg:DI 18 s2) (plus:DI (reg:DI 4 a0) (reg:DI 2 v0))) "
                 "(clobber (reg:SI 7 a3)) ] )",
                 luid++));
    if (!load_feeds_subreg) {
      seed.push_back(
          MakeInsn("(set (reg:SI 11 t3) (plus:SI (reg:SI 10 t2) (const_int 1)))", luid++));
    }
    const absl::btree_set<int> live_end = {11, 17, 18, 19, 52, 53};
    const DepGraph g = Analyze(seed, facts, mm, Phase::kSched2);
    const ScheduleResult sched = Schedule(seed, g, facts, mm, Phase::kSched2, live_end);
    EXPECT_EQ(sched.order.size(), seed.size());
    std::vector<Insn> ach;
    int clob_ach = -1;
    for (int idx : sched.order) {
      Insn cp = seed[static_cast<size_t>(idx)];
      if (cp.pn.pattern.op == RtlOp::kClobber) {
        clob_ach = static_cast<int>(ach.size());
      }
      cp.luid = static_cast<int>(ach.size());
      ach.push_back(std::move(cp));
    }
    std::vector<Insn> displaced;
    std::vector<uint8_t> invis_mask;
    bool inserted = false;
    for (int i = 0; i < static_cast<int>(ach.size()); ++i) {
      if (i == clob_ach) continue;
      if (!inserted && ach[static_cast<size_t>(i)].pn.pattern.IsSet() &&
          ach[static_cast<size_t>(i)].pn.pattern.SetDest().op == RtlOp::kSubreg) {
        displaced.push_back(ach[static_cast<size_t>(clob_ach)]);
        invis_mask.push_back(1);
        inserted = true;
      }
      displaced.push_back(ach[static_cast<size_t>(i)]);
      invis_mask.push_back(0);
    }
    for (size_t i = 0; i < displaced.size(); ++i) displaced[i].luid = static_cast<int>(i);
    const auto perm = detail::AlignInvisibleNoConflictClobbersForSched2(displaced, invis_mask,
                                                                        facts, mm, live_end);
    int clob_pos = -1;
    int load_pos = -1;
    if (perm.has_value()) {
      for (int i = 0; i < static_cast<int>(perm->size()); ++i) {
        const RtlExpr& pat =
            displaced[static_cast<size_t>((*perm)[static_cast<size_t>(i)])].pn.pattern;
        if (pat.op == RtlOp::kClobber) clob_pos = i;
        if (pat.IsSet() && pat.SetDest().IsHardReg() &&
            pat.SetDest().RegNo() == (load_feeds_subreg ? 6 : 10)) {
          load_pos = i;
        }
      }
    }
    return std::tuple<bool, int, int>(perm.has_value(), load_pos, clob_pos);
  };

  // Positive 1: post-call stack `MEM` load.
  {
    const auto [ok, load_pos, clob_pos] =
        run_case(BoundKind::kCall, "(mem:SI (plus:SI (reg:SI 29 sp) (const_int 40)))",
                 /*load_feeds_subreg=*/true, /*expect_load_before_clob_in_seed=*/true);
    ASSERT_TRUE(ok);
    EXPECT_LT(load_pos, clob_pos);
  }
  // Positive 2: non-call bounded clobber + `zero_extend:SI (mem:HI ...)` on
  // non-stack base `$s0`.
  {
    const auto [ok, load_pos, clob_pos] =
        run_case(BoundKind::kNonCallV0Read,
                 "(zero_extend:SI (mem:HI (plus:SI (reg:SI 16 s0) (const_int 40))))",
                 /*load_feeds_subreg=*/true, /*expect_load_before_clob_in_seed=*/true);
    ASSERT_TRUE(ok);
    EXPECT_LT(load_pos, clob_pos);
  }
  // Positive 3: non-call bounded clobber + `sign_extend:SI (mem:QI ...)`.
  {
    const auto [ok, load_pos, clob_pos] =
        run_case(BoundKind::kNonCallV0Read,
                 "(sign_extend:SI (mem:QI (plus:SI (reg:SI 16 s0) (const_int 40))))",
                 /*load_feeds_subreg=*/true, /*expect_load_before_clob_in_seed=*/true);
    ASSERT_TRUE(ok);
    EXPECT_LT(load_pos, clob_pos);
  }
  // Negative 1: unconstrained clobber (`log_links[c].empty()`) hoists ahead of
  // `lw $6, 40($sp)`.
  {
    const auto [ok, load_pos, clob_pos] =
        run_case(BoundKind::kUnconstrained, "(mem:SI (plus:SI (reg:SI 29 sp) (const_int 40)))",
                 /*load_feeds_subreg=*/true, /*expect_load_before_clob_in_seed=*/false);
    ASSERT_TRUE(ok);
    EXPECT_LT(clob_pos, load_pos);
  }
  // Negative 2: unrelated load not feeding `dh`'s `SUBREG`.
  {
    const auto [ok, load_pos, clob_pos] =
        run_case(BoundKind::kCall, "(mem:SI (plus:SI (reg:SI 29 sp) (const_int 40)))",
                 /*load_feeds_subreg=*/false, /*expect_load_before_clob_in_seed=*/false);
    ASSERT_TRUE(ok);
    EXPECT_LT(clob_pos, load_pos);
  }
}

TEST(SchedModelTest, CollectSched1GuidanceOrdersHoistsEliminatedFrameBaseStorePositiveAndNegative) {
  // Mirrors `sched.c:636-669` (`memrefs_conflict_p`), `sched.c:852`
  // (`anti_dependence`), `reload1.c:2480-2960` (`eliminate_regs`), and
  // `config/mips/mips.h:1734-1750` (`ELIMINABLE_REGS` / `CAN_ELIMINATE`):
  // - Positive 1 (`!frame_pointer_needed`, `argp` load -> `$fp` store):
  //   both eliminate to `$sp`, so `S` hoists ahead of `78`.
  // - Positive 2 (`frame_pointer_needed`, `$fp` load -> `argp` `/u` store):
  //   `argp -> $fp` eliminates and `sched.c:852` rejects `/u` only on the load
  //   (not the store), so `S` hoists ahead of `78`.
  // - Positive 3 (`!frame_pointer_needed`, `$fp` load -> `$sp` store):
  //   `$fp -> $sp` eliminates, so `S` hoists ahead of `78`.
  // - Negative 1 (`!frame_pointer_needed`, `argp` load -> same `argp+24` store):
  //   genuine same-base `REG_DEP_ANTI` never hoists `S` ahead of `78`.
  // - Negative 2 (`frame_pointer_needed`, `argp`/`$fp` load -> `$sp` store):
  //   `CAN_ELIMINATE` forbids `$sp` elimination when `frame_pointer_needed`, so
  //   `$sp` store never hoists ahead of `78`.
  const CompilationProfile r4k_prof{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  const MachineModel mm = MachineModel::FromProfile(r4k_prof);
  auto run_guidance = [&](bool fp_needed, std::string_view load_base,
                          std::string_view store_mem_expr) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched;
    cfg.sideband.frame_pointer_needed = fp_needed;
    cfg.sideband.max_regno = 86;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly(
        absl::StrCat("(set (reg:DF 76) (mem:DF (plus:SI ", load_base, " (const_int 16))))"));
    b0.AddPatternOnly(
        absl::StrCat("(set (reg:HI 77) (mem:HI (plus:SI ", load_base, " (const_int 34))))"));
    b0.AddPatternOnly(
        absl::StrCat("(set (reg:DI 78) (mem:DI (plus:SI ", load_base, " (const_int 24))))"));
    b0.AddPatternOnly("(set (reg:DF 82) (const_double:DF (cc0) 0 1071644672))");
    b0.AddPatternOnly(absl::StrCat("(set ", store_mem_expr, " (const_int 0))"));
    b0.AddPatternOnly(
        "(set (reg:DF 84) (mult:DF (reg:DF 76) (reg:DF 82))) "
        "(expr_list:REG_DEAD (reg:DF 82) (nil))");
    b0.AddPatternOnly("(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:DF 76))");
    b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:DI 78))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {b0};
    const absl::btree_set<int> live_end = {76, 77, 78, 84};
    ReconstructRtlLiveness(&cfg, r4k_prof);
    const RegFacts facts = RegFacts::FromCfg(cfg, r4k_prof, Phase::kSched1);
    const ParsedSchedRegion reg = ParseBlockForSchedModel(cfg.rpo_blocks[0], 0, Phase::kSched1);
    return detail::CollectSched1GuidanceOrders(reg.sched_block, facts, mm, live_end,
                                               /*max_orders=*/16);
  };
  auto has_store_before_di = [](const std::vector<std::vector<int>>& orders) {
    for (const auto& ord : orders) {
      const auto it_store = std::find(ord.begin(), ord.end(), 4);
      const auto it_di = std::find(ord.begin(), ord.end(), 2);
      if (it_store != ord.end() && it_di != ord.end() && it_store < it_di) {
        return true;
      }
    }
    return false;
  };

  // Positive 1: `!fp_needed`, `argp` load (`bu=1`) -> `$fp` store (`bv=2`).
  EXPECT_TRUE(has_store_before_di(run_guidance(
      /*fp_needed=*/false, "(reg:SI 0 argp)",
      "(mem:SI (plus:SI (reg:SI 30 $fp) (const_int 40)))")));
  // Positive 2: `fp_needed`, `$fp` load (`bu=2`) -> `argp` `/u` store (`bv=1`).
  EXPECT_TRUE(has_store_before_di(run_guidance(
      /*fp_needed=*/true, "(reg:SI 30 $fp)",
      "(mem/u:SI (plus:SI (reg:SI 0 argp) (const_int 40)))")));
  // Positive 3: `!fp_needed`, `$fp` load (`bu=2`) -> `$sp` store (`bv=3`).
  EXPECT_TRUE(has_store_before_di(run_guidance(
      /*fp_needed=*/false, "(reg:SI 30 $fp)", "(mem:SI (plus:SI (reg:SI 29 sp) (const_int 40)))")));

  // Negative 1: same `argp+24` base & offset.
  {
    const auto neg_orders = run_guidance(
        /*fp_needed=*/false, "(reg:SI 0 argp)",
        "(mem:SI (plus:SI (reg:SI 0 argp) (const_int 24)))");
    EXPECT_FALSE(has_store_before_di(neg_orders));
  }
  // Negative 2: `fp_needed == true` disallows `$sp` (`bv=3`) vs `$fp` (`bu=2`)
  // and `$sp` (`bv=3`) vs `argp` (`bu=1`).
  {
    const auto neg_fp_sp = run_guidance(
        /*fp_needed=*/true, "(reg:SI 30 $fp)", "(mem:SI (plus:SI (reg:SI 29 sp) (const_int 40)))");
    EXPECT_FALSE(has_store_before_di(neg_fp_sp));

    const auto neg_argp_sp = run_guidance(
        /*fp_needed=*/true, "(reg:SI 0 argp)", "(mem:SI (plus:SI (reg:SI 29 sp) (const_int 40)))");
    EXPECT_FALSE(has_store_before_di(neg_argp_sp));
  }
}

TEST(SchedModelTest, CollectSched1GuidanceOrdersJointMultiInversionResolutionPositiveAndNegative) {
  // Mirrors `sched.c:2385-2433, 3144-3345` (`rank_for_schedule` /
  // `schedule_block`): when a block contains two independent equal-priority
  // `Phase::kSched1` LUID inversions, `CollectSched1GuidanceOrders` climbs past
  // the first resolved inversion to emit a joint order resolving both
  // inversions in one round (Positive), while still preserving single-inversion
  // resolution and respecting true data dependencies when the second pair has a
  // true dependence (Negative).
  const CompilationProfile o2_mips1{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips1", "-funsigned-char"}};
  const MachineModel mm = MachineModel::FromProfile(o2_mips1);

  auto run_case = [&](bool second_site_true_dep) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.max_regno = 120;
    RtlBasicBlock b0;
    b0.id = 0;
    // Site 1 (indices 0..5): `r80` (0) -> `r82` (2) -> store 5, and `r81` (1)
    // -> `r83` (3) -> store 4, so `Schedule(kSched1)` sees equal-priority
    // stores (4, 5) inverted relative to (0, 1) and emits an inversion in
    // `[0..5]`.
    b0.AddPatternOnly("(set (reg:SI 80) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.AddPatternOnly("(set (reg:SI 81) (plus:SI (reg:SI 5 a1) (const_int 2)))");
    b0.AddPatternOnly(
        "(set (reg:SI 82) (plus:SI (reg:SI 80) (const_int 3))) "
        "(expr_list:REG_DEAD (reg:SI 80) (nil))");
    b0.AddPatternOnly(
        "(set (reg:SI 83) (plus:SI (reg:SI 81) (const_int 4))) "
        "(expr_list:REG_DEAD (reg:SI 81) (nil))");
    b0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 6 a2) (const_int 0))) (reg:SI 83)) "
        "(expr_list:REG_DEAD (reg:SI 83) (nil))");
    b0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 6 a2) (const_int 4))) (reg:SI 82)) "
        "(expr_list:REG_DEAD (reg:SI 82) (nil))");
    // Site 2 (indices 6..11), independent of Site 1 (uses `a3` base):
    b0.AddPatternOnly("(set (reg:SI 90) (plus:SI (reg:SI 4 a0) (const_int 11)))");
    if (second_site_true_dep) {
      b0.AddPatternOnly("(set (reg:SI 91) (plus:SI (reg:SI 90) (const_int 12)))");
    } else {
      b0.AddPatternOnly("(set (reg:SI 91) (plus:SI (reg:SI 5 a1) (const_int 12)))");
    }
    b0.AddPatternOnly(
        "(set (reg:SI 92) (plus:SI (reg:SI 90) (const_int 13))) "
        "(expr_list:REG_DEAD (reg:SI 90) (nil))");
    b0.AddPatternOnly(
        "(set (reg:SI 93) (plus:SI (reg:SI 91) (const_int 14))) "
        "(expr_list:REG_DEAD (reg:SI 91) (nil))");
    b0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 7 a3) (const_int 0))) (reg:SI 93)) "
        "(expr_list:REG_DEAD (reg:SI 93) (nil))");
    b0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 7 a3) (const_int 4))) (reg:SI 92)) "
        "(expr_list:REG_DEAD (reg:SI 92) (nil))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {b0};
    const absl::btree_set<int> live_end = {29, 31};
    ReconstructRtlLiveness(&cfg, o2_mips1);
    const RegFacts facts = RegFacts::FromCfg(cfg, o2_mips1, Phase::kSched1);
    const ParsedSchedRegion reg = ParseBlockForSchedModel(cfg.rpo_blocks[0], 0, Phase::kSched1);
    const DepGraph dg = Analyze(reg.sched_block, facts, mm, Phase::kSched1);
    const ScheduleResult base_res =
        Schedule(reg.sched_block, dg, facts, mm, Phase::kSched1, live_end);
    const std::vector<std::vector<int>> orders = detail::CollectSched1GuidanceOrders(
        reg.sched_block, facts, mm, live_end, /*max_orders=*/16);
    return std::make_pair(base_res.order, orders);
  };

  auto pos_in = [](const std::vector<int>& ord, int x) -> int {
    const auto it = std::find(ord.begin(), ord.end(), x);
    return (it == ord.end()) ? -1 : static_cast<int>(it - ord.begin());
  };

  // Positive: verify both Site 1 (`[0..5]`) and Site 2 (`[6..11]`) have
  // inversions in `pos_base`, and `CollectSched1GuidanceOrders` emits a single
  // guidance order resolving BOTH sites simultaneously.
  const auto [pos_base, pos_orders] = run_case(/*second_site_true_dep=*/false);
  ASSERT_FALSE(pos_orders.empty());
  std::optional<std::pair<int, int>> site1_inv;
  std::optional<std::pair<int, int>> site2_inv;
  for (int i = 0; i < static_cast<int>(pos_base.size()); ++i) {
    for (int j = i + 1; j < static_cast<int>(pos_base.size()); ++j) {
      const int u = pos_base[static_cast<size_t>(j)];
      const int v = pos_base[static_cast<size_t>(i)];
      if (u < v) {
        if (!site1_inv.has_value() && u >= 0 && v <= 5) site1_inv = {u, v};
        if (!site2_inv.has_value() && u >= 6 && v <= 11) site2_inv = {u, v};
      }
    }
  }
  ASSERT_TRUE(site1_inv.has_value());
  ASSERT_TRUE(site2_inv.has_value());
  bool found_joint = false;
  for (const std::vector<int>& ord : pos_orders) {
    if (pos_in(ord, site1_inv->first) < pos_in(ord, site1_inv->second) &&
        pos_in(ord, site2_inv->first) < pos_in(ord, site2_inv->second)) {
      found_joint = true;
      break;
    }
  }
  EXPECT_TRUE(found_joint);

  // Negative: when Site 2 has a true data dependence `6 -> 7` (`r90 -> r91`),
  // every returned guidance order MUST preserve `6` before `7`!
  const auto [neg_base, neg_orders] = run_case(/*second_site_true_dep=*/true);
  ASSERT_FALSE(neg_orders.empty());
  for (const std::vector<int>& ord : neg_orders) {
    EXPECT_LT(pos_in(ord, 6), pos_in(ord, 7));
  }
}

TEST(SchedModelTest, SchedNoteSetAndDeadOrSetUseWordSizeNotByteSize) {
  // Mirrors `sched.c:2300-2302`, `regs.h:29-30` (`REG_SIZE`), and
  // `rtlanal.c:1154-1159` (`dead_or_set_regno_p`): on 32-bit MIPS (`!gp64`,
  // `UNITS_PER_WORD == 4`), `REG_SIZE(SImode) == 1 == REG_SIZE(QImode)`, so a
  // write to `(subreg:QI (reg:SI 72) 0)` kills `r72`, whereas
  // `REG_SIZE(DImode) == 2 > REG_SIZE(SImode) == 1`, so a write to
  // `(subreg:SI (reg:DI 72) 0)` does NOT kill `r72`.
  const CompilationProfile o2_mips1{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  // Positive: `(set (subreg:QI (reg:SI 72) 0) ...)` kills `r72` at insn 1, so
  // `r72` is NOT live across insn 0 (`reg_live_length[72] == 2`).
  int pos_live_length = -1;
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kCombine;
    cfg.sideband.basic_block_live_at_start[0] = {4, 29, 31};
    cfg.sideband.reg_n_sets = {{72, 1}, {73, 1}};
    cfg.sideband.reg_n_refs = {{72, 2}, {73, 2}};
    cfg.sideband.reg_live_length = {{72, 1}, {73, 1}};
    cfg.sideband.max_regno = 74;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.AddPatternOnly(
        "(set (subreg:QI (reg:SI 72) 0) (subreg:QI (reg:SI 73) 0)) "
        "(expr_list:REG_DEAD (reg:SI 73) (nil))");
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (zero_extend:SI (subreg:QI (reg:SI 72) 0))) "
        "(expr_list:REG_DEAD (reg:SI 72) (nil))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {b0};
    const RtlControlFlowGraph out = RunScheduleInsns(cfg, o2_mips1, Phase::kSched1);
    ASSERT_TRUE(out.sideband.reg_live_length.contains(72));
    pos_live_length = out.sideband.reg_live_length.at(72);
    // Alive only across insn 2 and insn 1 (2 steps), NOT extended into insn 0.
    EXPECT_EQ(pos_live_length, 2);
  }

  // Negative: on 32-bit MIPS (`!gp64`), `(set (subreg:SI (reg:DI 72) 0) ...)`
  // has `REG_SIZE(DI) == 2 > REG_SIZE(SI) == 1` (`subreg_p == 1`), so it does
  // NOT kill `r72` — `r72` stays live through insn 2, insn 1, and insn 0
  // (`reg_live_length[72] == 3`).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kCombine;
    cfg.sideband.basic_block_live_at_start[0] = {4, 29, 31};
    cfg.sideband.reg_n_sets = {{72, 1}, {73, 1}};
    cfg.sideband.reg_n_refs = {{72, 2}, {73, 2}};
    cfg.sideband.reg_live_length = {{72, 1}, {73, 1}};
    cfg.sideband.max_regno = 74;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.AddPatternOnly(
        "(set (subreg:SI (reg:DI 72) 0) (reg:SI 73)) "
        "(expr_list:REG_DEAD (reg:SI 73) (nil))");
    b0.AddPatternOnly("(set (reg/i:DI 2 v0) (reg:DI 72)) (expr_list:REG_DEAD (reg:DI 72) (nil))");
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {b0};
    const RtlControlFlowGraph out = RunScheduleInsns(cfg, o2_mips1, Phase::kSched1);
    ASSERT_TRUE(out.sideband.reg_live_length.contains(72));
    EXPECT_EQ(out.sideband.reg_live_length.at(72), 3);
  }
}

TEST(SchedModelTest, EntryLivePseudoInBlock0PreservesCallsCrossedUnderSched1) {
  // Mirrors `flow.c:1200-1204` + `sched.c:4962-4964`: a pseudo live at entry of
  // basic block 0 gets `reg_basic_block[r] = REG_BLOCK_GLOBAL`, so `sched1`
  // must NOT zero its positive `reg_n_calls_crossed` when `sched_reg_n_calls_crossed`
  // is 0; by contrast, a block-0-defined pseudo (`reg_basic_block[r] == 0`)
  // MUST have its `reg_n_calls_crossed` cleared to 0 when it crosses no call.
  const CompilationProfile o2_mips1{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kCombine;
  cfg.sideband.basic_block_live_at_start[0] = {4, 29, 31, 72};
  cfg.sideband.reg_n_sets = {{73, 1}};
  cfg.sideband.reg_n_refs = {{72, 1}, {73, 2}};
  cfg.sideband.reg_live_length = {{72, 2}, {73, 2}};
  cfg.sideband.reg_n_calls_crossed = {{72, 1}, {73, 1}};
  cfg.sideband.max_regno = 74;

  RtlBasicBlock b0;
  b0.id = 0;
  b0.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 4 a0) (const_int 1)))");
  b0.AddPatternOnly(
      "(set (reg:SI 4 a0) (plus:SI (reg:SI 72) (reg:SI 73))) "
      "(expr_list:REG_DEAD (reg:SI 72) (expr_list:REG_DEAD (reg:SI 73) (nil)))");
  b0.AddPatternOnly(
      "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Callee\"))) (const_int 16))) "
      "(clobber (reg:SI 31 ra)) ] )");
  b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
  b0.SyncRtlInsnsFromInstructions();
  b0.rtl_insns[2].has_explicit_call_fusage = true;
  b0.rtl_insns[2].call_fusage = {RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4))};
  cfg.rpo_blocks = {b0};

  const RtlControlFlowGraph out = RunScheduleInsns(cfg, o2_mips1, Phase::kSched1);
  // Positive: entry-live pseudo 72 (`REG_BLOCK_GLOBAL`) preserves `reg_n_calls_crossed == 1`.
  ASSERT_TRUE(out.sideband.reg_n_calls_crossed.contains(72));
  EXPECT_EQ(out.sideband.reg_n_calls_crossed.at(72), 1);
  // Negative: block-0-local pseudo 73 (`reg_basic_block == 0`) is cleared to 0.
  const int cc73 =
      out.sideband.reg_n_calls_crossed.contains(73) ? out.sideband.reg_n_calls_crossed.at(73) : 0;
  EXPECT_EQ(cc73, 0);
}

TEST(SchedModelTest, MachineModelIsRecognizedDivAndDivmodOptimizeAndTarget64Gating) {
  // Mirrors `config/mips/mips.md:1285-1486`:
  // - 1-set `div{si,di}3` / `mod{si,di}3` / `udiv{si,di}3` / `umod{si,di}3` are
  //   gated on `!optimize` (`-O0`), with `DI` variants additionally gated on
  //   `TARGET_64BIT` (`-mips3`).
  // - 2-set `divmod{si,di}4` / `udivmod{si,di}4` are gated on `optimize`
  //   (`-O1`/`-O2`), with `DI` variants additionally gated on `TARGET_64BIT`.
  const MachineModel mm_o0_mips2 = MachineModel::FromProfile(
      CompilationProfile{.optimize_level = 0, .c_flags = {"-O0", "-mips2"}});
  const MachineModel mm_o2_mips2 = MachineModel::FromProfile(
      CompilationProfile{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}});
  const MachineModel mm_o0_mips3 = MachineModel::FromProfile(
      CompilationProfile{.optimize_level = 0, .c_flags = {"-O0", "-mips3"}});
  const MachineModel mm_o2_mips3 = MachineModel::FromProfile(
      CompilationProfile{.optimize_level = 2, .c_flags = {"-O2", "-mips3"}});
  // Explicit flag override beats stale `profile.optimize_level`.
  const MachineModel mm_flag_o0 = MachineModel::FromProfile(
      CompilationProfile{.optimize_level = 2, .c_flags = {"-O0", "-mips2"}});

  EXPECT_EQ(mm_o0_mips2.Optimize(), 0);
  EXPECT_EQ(mm_o2_mips2.Optimize(), 2);
  EXPECT_EQ(mm_flag_o0.Optimize(), 0);

  auto parse_pn = [](std::string_view text) -> RtlPatternAndNotes {
    auto p = ParsePatternAndNotes(text);
    EXPECT_TRUE(p.ok()) << text;
    return p.ok() ? *p : RtlPatternAndNotes{};
  };

  const RtlPatternAndNotes divsi3 = parse_pn(
      "(parallel[ (set (reg:SI 2 v0) (div:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
      "(clobber (reg:SI 65 lo)) (clobber (reg:SI 64 hi)) (clobber (reg:SI 66 hilo)) ] )");
  const RtlPatternAndNotes divmodsi4 = parse_pn(
      "(parallel[ (set (reg:SI 2 v0) (div:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
      "(set (reg:SI 3 v1) (mod:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
      "(clobber (reg:SI 65 lo)) (clobber (reg:SI 64 hi)) (clobber (reg:SI 66 hilo)) ] )");
  const RtlPatternAndNotes divdi3 = parse_pn(
      "(parallel[ (set (reg:DI 2 v0) (div:DI (reg:DI 4 a0) (reg:DI 5 a1))) "
      "(clobber (reg:DI 65 lo)) (clobber (reg:DI 64 hi)) (clobber (reg:DI 66 hilo)) ] )");
  const RtlPatternAndNotes udivmoddi4 = parse_pn(
      "(parallel[ (set (reg:DI 2 v0) (udiv:DI (reg:DI 4 a0) (reg:DI 5 a1))) "
      "(set (reg:DI 3 v1) (umod:DI (reg:DI 4 a0) (reg:DI 5 a1))) "
      "(clobber (reg:DI 65 lo)) (clobber (reg:DI 64 hi)) (clobber (reg:DI 66 hilo)) ] )");

  // Positives:
  EXPECT_TRUE(mm_o0_mips2.IsRecognized(divsi3));
  EXPECT_TRUE(mm_flag_o0.IsRecognized(divsi3));
  EXPECT_TRUE(mm_o2_mips2.IsRecognized(divmodsi4));
  EXPECT_TRUE(mm_o0_mips3.IsRecognized(divdi3));
  EXPECT_TRUE(mm_o2_mips3.IsRecognized(udivmoddi4));

  // Negatives:
  EXPECT_FALSE(mm_o2_mips2.IsRecognized(divsi3));
  EXPECT_FALSE(mm_o0_mips2.IsRecognized(divmodsi4));
  EXPECT_FALSE(mm_flag_o0.IsRecognized(divmodsi4));
  EXPECT_FALSE(mm_o0_mips2.IsRecognized(divdi3));      // !TARGET_64BIT
  EXPECT_FALSE(mm_o2_mips3.IsRecognized(divdi3));      // optimize != 0
  EXPECT_FALSE(mm_o2_mips2.IsRecognized(udivmoddi4));  // !TARGET_64BIT
  EXPECT_FALSE(mm_o0_mips3.IsRecognized(udivmoddi4));  // optimize == 0
}

TEST(SchedModelTest,
     BuildCanonicalPreSched1PreferenceOrderCombineHeadUseAnchorPositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const MachineModel mm = MachineModel::FromProfile(o2_prof);
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kSched;
  cfg.sideband.max_regno = 121;
  cfg.rpo_blocks.resize(1);
  RtlBasicBlock& blk = cfg.rpo_blocks[0];
  blk.id = 0;
  blk.AddPatternOnly("(set (mem:SI (reg:SI 4 a0)) (const_int 1))");
  blk.AddPatternOnly("(use (reg:SI 120)) (expr_list:REG_DEAD (reg:SI 120) (nil))");
  blk.AddPatternOnly("(set (reg:SI 81) (const_int 0))");
  blk.AddPatternOnly(
      "(set (pc) (if_then_else (le:SI (reg:SI 4 a0) (const_int 0)) (label_ref L0) (pc)))");
  blk.SyncRtlInsnsFromInstructions();

  const RegFacts facts = RegFacts::FromCfg(cfg, o2_prof, Phase::kSched1);
  const ParsedSchedRegion reg = ParseBlockForSchedModel(blk, 1, Phase::kSched1);
  ASSERT_TRUE(reg.valid);
  ASSERT_EQ(reg.sched_block.size(), 4u);

  // Positive: on `block_idx > 0`, dead-pseudo `(use (reg:SI 120))` is hoisted
  // to index 0 ahead of the load while keeping the jump at the tail.
  const std::vector<int> pos =
      BuildCanonicalPreSched1PreferenceOrder(reg.sched_block, /*block_idx=*/1, facts, mm);
  ASSERT_EQ(pos.size(), 4u);
  EXPECT_EQ(pos[0], 1);
  EXPECT_EQ(pos[3], 3);

  // Negative 1: on `block_idx == 0`, `(use (reg:SI 120))` is not hoisted to 0.
  const std::vector<int> neg_b0 =
      BuildCanonicalPreSched1PreferenceOrder(reg.sched_block, /*block_idx=*/0, facts, mm);
  ASSERT_EQ(neg_b0.size(), 4u);
  EXPECT_EQ(neg_b0[0], 0);

  // Negative 2: hard-reg epilogue `(use (reg/i:SI 2 v0))` stays pinned at tail.
  RtlBasicBlock ep_blk;
  ep_blk.id = 1;
  ep_blk.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 1))");
  ep_blk.AddPatternOnly("(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");
  ep_blk.SyncRtlInsnsFromInstructions();
  const ParsedSchedRegion ep_reg = ParseBlockForSchedModel(ep_blk, 1, Phase::kSched1);
  ASSERT_TRUE(ep_reg.valid);
  const std::vector<int> neg_hr =
      BuildCanonicalPreSched1PreferenceOrder(ep_reg.sched_block, /*block_idx=*/1, facts, mm);
  ASSERT_EQ(neg_hr.size(), 2u);
  EXPECT_EQ(neg_hr[0], 0);
  EXPECT_EQ(neg_hr[1], 1);
}

TEST(SchedModelTest, InvertBlockOrderSched1HoistsDeadPseudoUseAnchorOutOfJumpTail) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const MachineModel mm = MachineModel::FromProfile(o2_prof);

  // Positive: dead user-pseudo `(use (reg:SI 120))` adjacent to a branch has
  // `sched_group_p` / tail position before the branch, yet both
  // `BuildCanonicalPreSched1PreferenceOrder` and `InvertBlockOrder` hoist it
  // to index 0 ahead of the preceding load.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched;
    cfg.sideband.max_regno = 121;
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& blk = cfg.rpo_blocks[0];
    blk.id = 1;
    blk.AddPatternOnly("(set (reg:SI 80) (mem:SI (reg:SI 4 a0)))");
    blk.AddPatternOnly("(use (reg:SI 120)) (expr_list:REG_DEAD (reg:SI 120) (nil))");
    blk.AddPatternOnly(
        "(set (pc) (if_then_else (le:SI (reg:SI 80) (const_int 0)) (label_ref L0) (pc)))");
    blk.SyncRtlInsnsFromInstructions();

    const RegFacts facts = RegFacts::FromCfg(cfg, o2_prof, Phase::kSched1);
    const ParsedSchedRegion reg = ParseBlockForSchedModel(blk, 1, Phase::kSched1);
    ASSERT_TRUE(reg.valid);
    ASSERT_EQ(reg.sched_block.size(), 3u);
    const std::vector<int> pref =
        BuildCanonicalPreSched1PreferenceOrder(reg.sched_block, /*block_idx=*/1, facts, mm);
    ASSERT_EQ(pref.size(), 3u);
    EXPECT_EQ(pref[0], 1);
    EXPECT_EQ(pref[2], 2);
    const std::optional<std::vector<int>> inv =
        InvertBlockOrder(reg.sched_block, facts, mm, Phase::kSched1, /*live_at_end=*/{}, pref);
    ASSERT_TRUE(inv.has_value());
    ASSERT_EQ(inv->size(), 3u);
    EXPECT_EQ((*inv)[0], 1);
    EXPECT_EQ((*inv)[2], 2);
  }

  // Negative: hard-reg epilogue `(use (reg/i:SI 2 v0))` before `(return)` stays
  // pinned at the tail (never hoisted ahead of the preceding instruction).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched;
    cfg.sideband.max_regno = 82;
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& blk = cfg.rpo_blocks[0];
    blk.id = 1;
    blk.AddPatternOnly("(set (reg:SI 80) (mem:SI (reg:SI 4 a0)))");
    blk.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 80)) (expr_list:REG_DEAD (reg:SI 80) (nil))");
    blk.AddPatternOnly("(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");
    blk.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    blk.SyncRtlInsnsFromInstructions();

    const RegFacts facts = RegFacts::FromCfg(cfg, o2_prof, Phase::kSched1);
    const ParsedSchedRegion reg = ParseBlockForSchedModel(blk, 1, Phase::kSched1);
    ASSERT_TRUE(reg.valid);
    ASSERT_EQ(reg.sched_block.size(), 4u);
    const std::vector<int> pref = {2, 0, 1, 3};
    const std::optional<std::vector<int>> inv =
        InvertBlockOrder(reg.sched_block, facts, mm, Phase::kSched1, /*live_at_end=*/{2}, pref);
    ASSERT_TRUE(inv.has_value());
    ASSERT_EQ(inv->size(), 4u);
    EXPECT_EQ((*inv)[2], 2);
    EXPECT_EQ((*inv)[3], 3);
  }
}

TEST(SchedModelTest, ExtractSched2OutputMustPrecedeOmitsPureReaderRegDeadEdge) {
  // Mirrors `sched.c:3764` (`reload_completed != 0`) + `sched_analyze_2`:
  // post-reload `sched2` does not emit dependence edges between two pure
  // readers of a hard register even when the later reader carries `REG_DEAD`.
  // Positive: two disjoint `DF` loads reading `$a1` (second with `REG_DEAD $a1`)
  // emit NO `(0, 1)` pure-reader edge in `ExtractSched2OutputMustPrecede`.
  // Negative/contrast: when instruction 1 overwrites `$a1` (WAR dependence),
  // `(0, 1)` IS emitted.
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const MachineModel mm = MachineModel::FromProfile(o2_prof);
  auto extract_edges = [&](const std::string& second_insn) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.basic_block_live_at_start[0] = {5, 29, 31};
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& blk = cfg.rpo_blocks[0];
    blk.id = 0;
    blk.AddPatternOnly("(set (reg:DF 34 $f2) (mem:DF (reg:SI 5 a1)))");
    blk.AddPatternOnly(second_insn);
    blk.SyncRtlInsnsFromInstructions();

    const RegFacts facts = RegFacts::FromCfg(cfg, o2_prof, Phase::kSched2);
    const ParsedSchedRegion reg = ParseBlockForSchedModel(blk, 0, Phase::kSched2);
    EXPECT_TRUE(reg.valid);
    const std::vector<int> identity = {0, 1};
    return detail::ExtractSched2OutputMustPrecede(/*target_block=*/{}, reg.sched_block, identity,
                                                  facts, facts, mm, /*live_at_end_target=*/{});
  };

  const std::vector<std::pair<int, int>> pure_reader_edges = extract_edges(
      "(set (reg:DF 32 $f0) (mem:DF (plus:SI (reg:SI 5 a1) (const_int 8)))) "
      "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
  EXPECT_EQ(std::find(pure_reader_edges.begin(), pure_reader_edges.end(), std::make_pair(0, 1)),
            pure_reader_edges.end());

  const std::vector<std::pair<int, int>> war_writer_edges = extract_edges(
      "(set (reg:SI 5 a1) (plus:SI (reg:SI 5 a1) (const_int 8))) "
      "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
  EXPECT_NE(std::find(war_writer_edges.begin(), war_writer_edges.end(), std::make_pair(0, 1)),
            war_writer_edges.end());
}

INSTANTIATE_TEST_SUITE_P(SharedRoundTripSuite, SchedModelDifferentialTest,
                         ::testing::ValuesIn(GetSharedRoundTripTestCases()),
                         [](const ::testing::TestParamInfo<RoundTripTestCase>& info) {
                           return info.param.test_name;
                         });
}  // namespace
}  // namespace rom_nom_nom::lifter::sched_model
