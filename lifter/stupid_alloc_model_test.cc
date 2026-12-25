#include "lifter/stupid_alloc_model.h"

#include <string_view>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "gtest/gtest.h"

namespace rom_nom_nom::lifter {
namespace {

RtlPatternAndNotes MustParsePn(std::string_view sexpr) {
  auto parsed = ParsePatternAndNotes(sexpr);
  EXPECT_TRUE(parsed.ok()) << sexpr << ": " << parsed.status();
  return *std::move(parsed);
}

TEST(StupidAllocModelTest, BuildTrialO0PseudoModelPartitionsWebsAndPinsCallAbi) {
  // Block 0:
  //   i=0: (set (reg:SI 8 t0) (const_int 10))         -> non-ABI web -> pseudo
  //   i=1: (set (reg:SI 9 t1) (plus:SI (reg:SI 8 t0) (const_int 1))) -> non-ABI web -> pseudo
  //   i=2: (set (reg:SI 4 a0) (reg:SI 9 t1))          -> pinned by call_fusage ($a0)
  //   i=3: call returning (reg:SI 2 v0) with call_fusage (use (reg:SI 4 a0))
  //   i=4: (set (reg:SI 16 s0) (reg:SI 2 v0))         -> non-ABI web -> pseudo ($s0)
  //   i=5: (parallel [(set (reg:SI 65 lo) (mult:SI (reg:SI 16 s0) (reg:SI 16 s0)))
  //                   (clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum))]) -> scratch stripped
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kDbr;
  cfg.rpo_blocks.resize(1);
  cfg.rpo_blocks[0].id = 0;

  RtlPatternAndNotes call_pn = MustParsePn(
      "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"foo\"))) (const_int 16))) "
      "(clobber (reg:SI 31 ra)) ] )");
  call_pn.has_explicit_call_fusage = true;
  call_pn.call_fusage = {MustParsePn("(use (reg:SI 4 a0))").pattern};

  std::vector<std::vector<RtlPatternAndNotes>> all_blocks = {{
      MustParsePn("(set (reg:SI 8 t0) (const_int 10))"),
      MustParsePn("(set (reg:SI 9 t1) (plus:SI (reg:SI 8 t0) (const_int 1)))"),
      MustParsePn("(set (reg:SI 4 a0) (reg:SI 9 t1))"),
      std::move(call_pn),
      MustParsePn("(set (reg:SI 16 s0) (reg:SI 2 v0))"),
      MustParsePn("(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 16 s0) (reg:SI 16 s0))) "
                  "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )"),
  }};

  O0PrologueInfo pinfo;
  pinfo.prologue_end = 0;
  const TrialO0Model model =
      BuildTrialO0PseudoModel(cfg, pinfo, /*gp64=*/false, /*fp64=*/false, all_blocks);

  ASSERT_EQ(model.blocks.size(), 1u);
  ASSERT_EQ(model.blocks[0].size(), 6u);

  // Positive: `$t0`, `$t1`, and `$s0` are lifted to distinct pseudos `>= 72`.
  EXPECT_TRUE(model.blocks[0][0].pattern.SetDest().IsPseudoReg());
  EXPECT_TRUE(model.blocks[0][1].pattern.SetDest().IsPseudoReg());
  EXPECT_TRUE(model.blocks[0][4].pattern.SetDest().IsPseudoReg());
  const int p_t0 = model.blocks[0][0].pattern.SetDest().RegNo();
  const int p_t1 = model.blocks[0][1].pattern.SetDest().RegNo();
  const int p_s0 = model.blocks[0][4].pattern.SetDest().RegNo();
  EXPECT_EQ(model.reg_renumber.at(p_t0), 8);
  EXPECT_EQ(model.reg_renumber.at(p_t1), 9);
  EXPECT_EQ(model.reg_renumber.at(p_s0), 16);

  // Positive: `match_scratch` clobbers on `mulsi3` are stripped back to `(scratch:SI)`.
  EXPECT_EQ(model.blocks[0][5].pattern.children[1].children[0].op, RtlOp::kScratch);
  EXPECT_EQ(model.blocks[0][5].pattern.children[2].children[0].op, RtlOp::kScratch);

  // Negative: call-argument `$a0` (in `call_fusage`) and call-return `$v0` stay pinned hard regs.
  EXPECT_TRUE(model.blocks[0][2].pattern.SetDest().IsHardReg());
  EXPECT_EQ(model.blocks[0][2].pattern.SetDest().RegNo(), 4);
  EXPECT_TRUE(model.blocks[0][4].pattern.SetSrc().IsHardReg());
  EXPECT_EQ(model.blocks[0][4].pattern.SetSrc().RegNo(), 2);
}

TEST(StupidAllocModelTest, SimulateO0StupidAllocRespectsOrderConflictsCallsAndClasses) {
  // Construct a deterministic SUID timeline (`exit_suid = 12`) with:
  // - p72: long SI span [1, 10), crosses call at suid 5 -> must get `$s0` (16).
  // - p73: medium SI span [2, 9), no call crossing, `$v0` (2) busy at suid 4 -> gets `$v1` (3).
  // - p74: short SI span [6, 9), no call crossing, overlaps p73 (has 3) -> gets `$v0` (2).
  // - p75: SF span [2, 6), no call crossing, `!changes_size` -> gets `$f0` (32).
  // - p76: SF span [2, 6), `changes_size = true` -> MIPS `CLASS_CANNOT_CHANGE_SIZE`
  //        (`FP_REGS`, `stupid.c:358-362`) forbids FPR, so falls back to GPR `$a0` (4).
  O0StupidTimeline tl;
  tl.exit_suid = 12;
  tl.b0_prefix_suid = 1;
  tl.call_suids = {5};
  tl.after_hr.assign(15, std::array<bool, 68>{});
  tl.after_hr[4][2] = true;  // `$v0` (2) occupied at suid 4.

  tl.spans[72] = O0PseudoSuidSpan{
      .born = 1, .dead = 10, .n_refs = 2, .n_calls = 1, .mode = RtlMachineMode::kSi};
  tl.spans[73] = O0PseudoSuidSpan{
      .born = 2, .dead = 9, .n_refs = 2, .n_calls = 0, .mode = RtlMachineMode::kSi};
  tl.spans[74] = O0PseudoSuidSpan{
      .born = 6, .dead = 9, .n_refs = 2, .n_calls = 0, .mode = RtlMachineMode::kSi};
  tl.spans[75] = O0PseudoSuidSpan{
      .born = 2, .dead = 6, .n_refs = 2, .n_calls = 0, .mode = RtlMachineMode::kSf};
  tl.spans[76] = O0PseudoSuidSpan{.born = 2,
                                  .dead = 6,
                                  .n_refs = 2,
                                  .n_calls = 0,
                                  .mode = RtlMachineMode::kSf,
                                  .changes_size = true};

  const absl::btree_map<int, int> exp_renumber = {
      {72, 16}, {73, 3}, {74, 2}, {75, 32}, {76, 4},
  };
  const absl::btree_map<int, O0ScopeKind> empty_scopes;
  const O0OrderedScopes ord = OrderO0Scopes(tl, exp_renumber, empty_scopes);

  const absl::btree_map<int, int> sim =
      SimulateO0StupidAlloc(/*gp64=*/false, /*fp64=*/false, tl, exp_renumber, empty_scopes, ord);

  EXPECT_EQ(sim.at(72), 16);  // Call-crossing -> callee-saved `$s0` (16).
  EXPECT_EQ(sim.at(73), 3);   // `$v0` (2) blocked at suid 4 -> `$v1` (3).
  EXPECT_EQ(sim.at(74), 2);   // [6, 9) avoids suid 4 and `$v1` (taken by p73) -> `$v0` (2).
  EXPECT_EQ(sim.at(75), 32);  // Clean SF -> `$f0` (32).
  EXPECT_EQ(sim.at(76), 4);   // `changes_size` excludes FP_REGS; 2 & 3 busy in [2,6) -> `$a0` (4).
}

TEST(StupidAllocModelTest, SolveO0ScopesOnModelRecoversObeyRegdeclsScopeAndRejectsNonScoped) {
  // Positive case:
  // `p72` (`$s0 = 16`, local var born before a call, last used before the call)
  // was allocated to callee-saved `$s0` ONLY because `obey_regdecls` extended its
  // lifetime via `(use (reg:SI 16 s0))` at function exit across the later call.
  // Without scope extension, `SimulateO0StupidAlloc` assigns `p72` to `$v0` (2).
  // `p73` (`$v0 = 2`, short temporary after the call) does NOT cross any call and
  // needs NO `obey_regdecls` scope marker.
  TrialO0Model model;
  model.blocks = {{
      MustParsePn("(set (reg:SI 72) (const_int 42))"),
      MustParsePn("(set (mem:SI (reg:SI 29 sp)) (reg:SI 72))"),
      MustParsePn("(parallel[ (call (mem:SI (symbol_ref:SI (\"bar\"))) (const_int 16)) "
                  "(clobber (reg:SI 31 ra)) ] )"),
      MustParsePn("(set (reg:SI 73) (const_int 7))"),
      MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))) (reg:SI 73))"),
  }};
  model.orig_idx = {{0, 1, 2, 3, 4}};
  model.reg_renumber = {{72, 16}, {73, 2}};
  model.pseudo_modes = {{72, RtlMachineMode::kSi}, {73, RtlMachineMode::kSi}};

  const ScopeSolveResult solved = SolveO0ScopesOnModel(/*gp64=*/false, /*fp64=*/false, model);
  EXPECT_TRUE(solved.matched);
  ASSERT_TRUE(solved.scope_kinds.contains(72));
  EXPECT_EQ(solved.scope_kinds.at(72), O0ScopeKind::kBirthLocal);
  // Negative: short post-call temporary `p73` must NOT be falsely promoted to a scope.
  EXPECT_FALSE(solved.scope_kinds.contains(73));

  // Negative case: if `$s0` (16) is clobbered by a later explicit hard-reg write
  // before exit, `p72` cannot be extended to exit (`is_compatible_from` rejects it)
  // and `SolveO0ScopesOnModel` reports `matched == false` rather than fabricating an
  // illegal scope.
  TrialO0Model conflict_model = model;
  conflict_model.blocks[0].push_back(MustParsePn("(set (reg:SI 16 s0) (const_int 0))"));
  conflict_model.orig_idx[0].push_back(5);
  const ScopeSolveResult conflict_solved =
      SolveO0ScopesOnModel(/*gp64=*/false, /*fp64=*/false, conflict_model);
  EXPECT_FALSE(conflict_solved.matched);
  EXPECT_FALSE(conflict_solved.scope_kinds.contains(72));
}

TEST(StupidAllocModelTest, WrapO0SingleBlockDiSubregsHandlesRmwAndNoConflictPositiveAndNegative) {
  // Positive 1 (`final.c:1933`): RMW `DImode` arithmetic def `(plus:DI v0 v0 a2)`
  // followed by single-block `SI` subword reads of `$v0` and `$v1` wraps both
  // subword reads in `(subreg:SI (reg:DI 2 v0) 0/1)`.
  {
    std::vector<std::vector<RtlPatternAndNotes>> blocks = {{
        MustParsePn("(parallel[ (set (reg:DI 2 v0) (plus:DI (reg:DI 2 v0) (reg:DI 6 a2))) "
                    "(clobber (reg:SI 8 t0)) ] )"),
        MustParsePn("(parallel[ (set (reg:DI 64 hi) (mult:DI (zero_extend:DI (reg:SI 3 v1)) "
                    "(zero_extend:DI (reg:SI 5 a1)))) (clobber (reg:SI 66 accum)) ] )"),
        MustParsePn("(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 2 v0) (reg:SI 5 a1))) "
                    "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )"),
    }};
    WrapO0SingleBlockDiSubregs(/*prologue_end=*/0, &blocks);
    EXPECT_NE(blocks[0][1].ToGccPrintRtlString().find("(subreg:SI (reg:DI 2 v0) 1)"),
              std::string::npos)
        << blocks[0][1].ToGccPrintRtlString();
    EXPECT_NE(blocks[0][2].ToGccPrintRtlString().find("(subreg:SI (reg:DI 2 v0) 0)"),
              std::string::npos)
        << blocks[0][2].ToGccPrintRtlString();
  }

  // Positive 2 (`optabs.c:2485-2525`): `no_conflict` trailing self-move
  // `(set (reg:DI 10 t2) (reg:DI 10 t2))` preceded by `(clobber (reg:DI 10 t2))`
  // wraps subsequent `SI` subword reads of `$t2`/`$t3`.
  auto build_self_move_block = [](bool with_clobber) {
    std::vector<RtlPatternAndNotes> blk;
    if (with_clobber) {
      blk.push_back(MustParsePn("(clobber (reg:DI 10 t2))"));
    }
    blk.push_back(MustParsePn("(set (subreg:SI (reg:DI 10 t2) 1) (reg:SI 4 a0))"));
    blk.push_back(MustParsePn("(set (subreg:SI (reg:DI 10 t2) 0) (const_int 0))"));
    blk.push_back(MustParsePn("(set (reg:DI 10 t2) (reg:DI 10 t2))"));
    blk.push_back(
        MustParsePn("(parallel[ (set (reg:DI 64 hi) (mult:DI (zero_extend:DI (reg:SI 11 t3)) "
                    "(zero_extend:DI (reg:SI 5 a1)))) (clobber (reg:SI 66 accum)) ] )"));
    blk.push_back(
        MustParsePn("(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 10 t2) "
                    "(reg:SI 5 a1))) (clobber (reg:SI 64 hi)) "
                    "(clobber (reg:SI 66 accum)) ] )"));
    return std::vector<std::vector<RtlPatternAndNotes>>{std::move(blk)};
  };
  {
    auto pos = build_self_move_block(/*with_clobber=*/true);
    WrapO0SingleBlockDiSubregs(/*prologue_end=*/0, &pos);
    EXPECT_NE(pos[0][4].ToGccPrintRtlString().find("(subreg:SI (reg:DI 10 t2) 1)"),
              std::string::npos)
        << pos[0][4].ToGccPrintRtlString();
    EXPECT_NE(pos[0][5].ToGccPrintRtlString().find("(subreg:SI (reg:DI 10 t2) 0)"),
              std::string::npos)
        << pos[0][5].ToGccPrintRtlString();
  }

  // Negative contrast: bare `(set (reg:DI 10 t2) (reg:DI 10 t2))` without a
  // preceding `(clobber (reg:DI 10 t2))` must NOT wrap subsequent `SI` reads.
  {
    auto neg = build_self_move_block(/*with_clobber=*/false);
    WrapO0SingleBlockDiSubregs(/*prologue_end=*/0, &neg);
    EXPECT_EQ(neg[0][3].ToGccPrintRtlString().find("subreg:SI"), std::string::npos)
        << neg[0][3].ToGccPrintRtlString();
    EXPECT_EQ(neg[0][4].ToGccPrintRtlString().find("subreg:SI"), std::string::npos)
        << neg[0][4].ToGccPrintRtlString();
  }

  // Positive 3 / Negative 2 (`optabs.c:1146`): `DI` def -> `SI` subword write ->
  // trailing `(set (reg:DI 4 a0) (reg:DI 4 a0))` wraps the `SI` subword write
  // when followed by a genuine `(reg:DI 4 a0)` read, but rejects wrapping when
  // an unkilled narrow subword (`QI`/`HI`) read follows the self-move.
  auto build_muldi3_self_move_writes = [](bool narrow_qi_read_after) {
    return std::vector<std::vector<RtlPatternAndNotes>>{{
        MustParsePn("(set (reg:DI 4 a0) (reg:DI 64 hi))"),
        MustParsePn("(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (reg:SI 9 t1)))"),
        MustParsePn("(set (reg:DI 4 a0) (reg:DI 4 a0))"),
        MustParsePn(narrow_qi_read_after
                        ? "(set (mem:QI (reg:SI 30 $fp)) (reg:QI 4 a0))"
                        : "(parallel[ (set (reg:DI 2 v0) (plus:DI (reg:DI 2 v0) (reg:DI 4 a0))) "
                          "(clobber (reg:SI 6 a2)) ] )"),
    }};
  };
  {
    auto pos = build_muldi3_self_move_writes(/*narrow_qi_read_after=*/false);
    WrapO0SingleBlockDiSubregs(/*prologue_end=*/0, &pos);
    EXPECT_NE(pos[0][1].ToGccPrintRtlString().find("(subreg:SI (reg:DI 4 a0) 0)"),
              std::string::npos)
        << pos[0][1].ToGccPrintRtlString();
  }
  {
    auto neg = build_muldi3_self_move_writes(/*narrow_qi_read_after=*/true);
    WrapO0SingleBlockDiSubregs(/*prologue_end=*/0, &neg);
    EXPECT_EQ(neg[0][1].ToGccPrintRtlString().find("subreg:SI"), std::string::npos)
        << neg[0][1].ToGccPrintRtlString();
  }
}

TEST(StupidAllocModelTest, WrapO0SingleBlockDiSubregsSingleWordReadPositiveAndNegative) {
  // Mirrors `final.c:1933, 2095-2107` (`alter_subreg`): a single-block computed
  // `(reg:DI 4 a0)` def whose sole consumer reads word 1 `(reg:SI 5 a1)` wraps
  // `(reg:SI 5 a1)` in `(subreg:SI (reg:DI 4 a0) 1)` when all non-overwritten
  // words of `{4, 5}` are explicitly killed in the block (positive 1: explicit
  // overwrites; positive 2: call clobber on caller-saved `a0`/`a1`).
  {
    std::vector<std::vector<RtlPatternAndNotes>> blocks = {{
        MustParsePn("(parallel[ (set (reg:DI 4 a0) (ashiftrt:DI (reg:DI 6 a2) (const_int 32))) "
                    "(clobber (reg:SI 8 t0)) ] )"),
        MustParsePn("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 5 a1)))"),
        MustParsePn("(set (reg:SI 4 a0) (const_int 0))"),
        MustParsePn("(set (reg:SI 5 a1) (const_int 0))"),
    }};
    WrapO0SingleBlockDiSubregs(/*prologue_end=*/0, &blocks);
    EXPECT_NE(blocks[0][1].ToGccPrintRtlString().find("(subreg:SI (reg:DI 4 a0) 1)"),
              std::string::npos)
        << blocks[0][1].ToGccPrintRtlString();
  }
  {
    std::vector<std::vector<RtlPatternAndNotes>> blocks = {{
        MustParsePn("(parallel[ (set (reg:DI 4 a0) (ashiftrt:DI (reg:DI 6 a2) (const_int 32))) "
                    "(clobber (reg:SI 8 t0)) ] )"),
        MustParsePn("(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 5 a1)))"),
        MustParsePn("(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
                    "(const_int 16))) (clobber (reg:SI 31 ra)) ] )"),
    }};
    WrapO0SingleBlockDiSubregs(/*prologue_end=*/0, &blocks);
    EXPECT_NE(blocks[0][1].ToGccPrintRtlString().find("(subreg:SI (reg:DI 4 a0) 1)"),
              std::string::npos)
        << blocks[0][1].ToGccPrintRtlString();
  }

  // Negative 1: word 0 (`4 a0`) is NOT explicitly killed before block exit, so
  // the single-word read of `5 a1` must NOT be wrapped.
  {
    std::vector<std::vector<RtlPatternAndNotes>> blocks = {{
        MustParsePn("(parallel[ (set (reg:DI 4 a0) (ashiftrt:DI (reg:DI 6 a2) (const_int 32))) "
                    "(clobber (reg:SI 8 t0)) ] )"),
        MustParsePn("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 5 a1)))"),
        MustParsePn("(set (reg:SI 5 a1) (const_int 0))"),
    }};
    WrapO0SingleBlockDiSubregs(/*prologue_end=*/0, &blocks);
    EXPECT_EQ(blocks[0][1].ToGccPrintRtlString().find("subreg:SI"), std::string::npos)
        << blocks[0][1].ToGccPrintRtlString();
  }

  // Negative 2: a subsequent `CALL_INSN` reading word 0 (`4 a0`) via
  // `call_fusage` proves `4 a0` is still live across the `5 a1` consumer, so
  // Case C must NOT wrap `5 a1`.
  {
    RtlPatternAndNotes call_pn = MustParsePn(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    call_pn.has_explicit_call_fusage = true;
    call_pn.call_fusage = {RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4))};
    std::vector<std::vector<RtlPatternAndNotes>> fusage_blocks = {{
        MustParsePn("(parallel[ (set (reg:DI 4 a0) (ashiftrt:DI (reg:DI 6 a2) (const_int 32))) "
                    "(clobber (reg:SI 8 t0)) ] )"),
        MustParsePn("(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 5 a1)))"),
        std::move(call_pn),
    }};
    WrapO0SingleBlockDiSubregs(/*prologue_end=*/0, &fusage_blocks);
    EXPECT_EQ(fusage_blocks[0][1].ToGccPrintRtlString().find("subreg:SI"), std::string::npos)
        << fusage_blocks[0][1].ToGccPrintRtlString();
  }
}

TEST(StupidAllocModelTest, O0ReturnTailDiSubregWrapAndStolenHrB0LocalPromotion) {
  // Part 1: `-O0` `expand_return` tail (`(use (reg/i ...))` + jump to
  // `return_label`) kills non-return caller-saved words (positive), whereas a
  // normal jump without a return `USE` leaves unkilled word 0 live (negative).
  auto build_tail_blocks = [](bool with_return_use) {
    std::vector<RtlPatternAndNotes> b0 = {
        MustParsePn("(parallel[ (set (reg:DI 4 a0) (ashiftrt:DI (reg:DI 6 a2) (const_int 32))) "
                    "(clobber (reg:SI 8 t0)) ] )"),
        MustParsePn("(set (reg/i:SI 2 v0) (reg:SI 5 a1))"),
    };
    if (with_return_use) {
      b0.push_back(MustParsePn("(use (reg/i:SI 2 v0))"));
    }
    b0.push_back(MustParsePn("(set (pc) (label_ref L1))"));
    return std::vector<std::vector<RtlPatternAndNotes>>{std::move(b0)};
  };
  {
    auto pos = build_tail_blocks(/*with_return_use=*/true);
    WrapO0SingleBlockDiSubregs(/*prologue_end=*/0, &pos);
    EXPECT_NE(pos[0][1].ToGccPrintRtlString().find("(subreg:SI (reg:DI 4 a0) 1)"),
              std::string::npos)
        << pos[0][1].ToGccPrintRtlString();
  }
  {
    auto neg = build_tail_blocks(/*with_return_use=*/false);
    WrapO0SingleBlockDiSubregs(/*prologue_end=*/0, &neg);
    EXPECT_EQ(neg[0][1].ToGccPrintRtlString().find("subreg:SI"), std::string::npos)
        << neg[0][1].ToGccPrintRtlString();
  }

  // Part 2: `SolveO0ScopesOnModel` promotes a later-born pseudo `p72` even when
  // `sim[72] == 16` already matches, because earlier disjoint `p73` (expecting
  // `hr = 17`) stole `$16 s0` ahead of `p72`'s birth (`stupid.c:243-405`,
  // `stmt.c:3498-3499`) -> promotes `p72` to `kB0Local` (positive), and emits
  // no spurious promotion when both disjoint pseudos expect `16` (negative).
  auto build_model = [](bool p73_expects_s1) {
    TrialO0Model m;
    m.blocks.resize(1);
    m.orig_idx.resize(1);
    const std::string call_str =
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )";
    m.blocks[0] = {
        MustParsePn("(set (reg:SI 73) (const_int 2))"),
        MustParsePn(call_str),
        MustParsePn("(set (mem:SI (symbol_ref:SI (\"g1\"))) (reg:SI 73))"),
        MustParsePn("(set (reg:SI 72) (const_int 1))"),
        MustParsePn(call_str),
        MustParsePn("(set (mem:SI (symbol_ref:SI (\"g0\"))) (reg:SI 72))"),
    };
    for (size_t i = 0; i < m.blocks[0].size(); ++i) m.orig_idx[0].push_back(i);
    m.reg_renumber = {{72, 16}, {73, p73_expects_s1 ? 17 : 16}};
    m.pseudo_modes = {{72, RtlMachineMode::kSi}, {73, RtlMachineMode::kSi}};
    return m;
  };
  {
    const ScopeSolveResult pos =
        SolveO0ScopesOnModel(/*gp64=*/false, /*fp64=*/false, build_model(true));
    EXPECT_TRUE(pos.matched);
    ASSERT_TRUE(pos.scope_kinds.contains(72));
    EXPECT_EQ(pos.scope_kinds.at(72), O0ScopeKind::kB0Local);
  }
  {
    const ScopeSolveResult neg =
        SolveO0ScopesOnModel(/*gp64=*/false, /*fp64=*/false, build_model(false));
    EXPECT_TRUE(neg.matched);
    EXPECT_TRUE(neg.scope_kinds.empty());
  }
}

TEST(StupidAllocModelTest, WrapO0MultiBlockDiSubregsPositiveAndNegative) {
  // Mirrors `final.c:1933, 2095-2107` (`alter_subreg`) across multi-block
  // 32-bit `DImode` comparison regions: B0 computes `(reg:DI 2 v0)` and reads
  // word 0 `(reg:SI 2 v0)`, dominated fallthrough B1 reads word 1 `(reg:SI 3 v1)`,
  // and join exit B2 kills `{2, 3}` (positive). When `gp64 == true` (negative 1)
  // or when a word escapes live into join block B2 (negative 2), no wrapping occurs.
  auto build_case = [](bool live_escape_to_join) {
    RtlControlFlowGraph cfg;
    cfg.rpo_blocks.resize(3);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {2, 1};
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].successors = {2};
    cfg.rpo_blocks[2].id = 2;
    std::vector<std::vector<RtlPatternAndNotes>> blocks = {
        {
            MustParsePn("(parallel[ (set (reg:DI 2 v0) (neg:DI (reg:DI 8 t0))) "
                        "(clobber (reg:SI 6 a2)) ] )"),
            MustParsePn("(set (reg:SI 6 a2) (mem:SI (reg:SI 30 $fp)))"),
            MustParsePn("(set (pc) (if_then_else (ne:SI (reg:SI 2 v0) (reg:SI 6 a2)) "
                        "(label_ref L2) (pc)))"),
        },
        {
            MustParsePn("(set (reg:SI 6 a2) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 4))))"),
            MustParsePn("(set (pc) (if_then_else (ne:SI (reg:SI 3 v1) (reg:SI 6 a2)) "
                        "(label_ref L2) (pc)))"),
        },
        {
            MustParsePn(live_escape_to_join ? "(set (reg/i:SI 2 v0) (reg:SI 3 v1))"
                                            : "(set (reg/i:SI 2 v0) (const_int 0))"),
            MustParsePn("(use (reg/i:SI 2 v0))"),
        },
    };
    return std::make_pair(std::move(cfg), std::move(blocks));
  };
  {
    auto [cfg, blocks] = build_case(/*live_escape_to_join=*/false);
    WrapO0MultiBlockDiSubregs(cfg, /*prologue_end=*/0, /*gp64=*/false, /*fp64=*/false, &blocks);
    EXPECT_NE(blocks[0][2].ToGccPrintRtlString().find("(subreg:SI (reg:DI 2 v0) 0)"),
              std::string::npos)
        << blocks[0][2].ToGccPrintRtlString();
    EXPECT_NE(blocks[1][1].ToGccPrintRtlString().find("(subreg:SI (reg:DI 2 v0) 1)"),
              std::string::npos)
        << blocks[1][1].ToGccPrintRtlString();
  }
  {
    auto [cfg, blocks] = build_case(/*live_escape_to_join=*/false);
    WrapO0MultiBlockDiSubregs(cfg, /*prologue_end=*/0, /*gp64=*/true, /*fp64=*/false, &blocks);
    EXPECT_EQ(blocks[0][2].ToGccPrintRtlString().find("subreg:SI"), std::string::npos);
    EXPECT_EQ(blocks[1][1].ToGccPrintRtlString().find("subreg:SI"), std::string::npos);
  }
  {
    auto [cfg, blocks] = build_case(/*live_escape_to_join=*/true);
    WrapO0MultiBlockDiSubregs(cfg, /*prologue_end=*/0, /*gp64=*/false, /*fp64=*/false, &blocks);
    EXPECT_EQ(blocks[0][2].ToGccPrintRtlString().find("subreg:SI"), std::string::npos);
    EXPECT_EQ(blocks[1][1].ToGccPrintRtlString().find("subreg:SI"), std::string::npos);
  }
  {
    // Negative 3: `B0` has an implicit function-entry edge, so a backedge from
    // `B1` (defining `(reg:DI 4 a0)`) to `B0` must NOT treat `B0` as exclusively
    // single-predecessor dominated by `B1` or wrap `B0`'s subword reads.
    RtlControlFlowGraph cfg;
    cfg.rpo_blocks.resize(3);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {2};
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].successors = {0};
    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].successors = {1};
    std::vector<std::vector<RtlPatternAndNotes>> blocks = {
        {
            MustParsePn("(set (pc) (if_then_else (ne:SI (reg:SI 4 a0) (reg:SI 5 a1)) "
                        "(label_ref L2) (pc)))"),
        },
        {
            MustParsePn("(parallel[ (set (reg:DI 4 a0) (neg:DI (reg:DI 8 t0))) "
                        "(clobber (reg:SI 6 a2)) ] )"),
        },
        {
            MustParsePn("(set (reg/i:SI 2 v0) (const_int 0))"),
            MustParsePn("(use (reg/i:SI 2 v0))"),
        },
    };
    WrapO0MultiBlockDiSubregs(cfg, /*prologue_end=*/0, /*gp64=*/false, /*fp64=*/false, &blocks);
    EXPECT_EQ(blocks[0][0].ToGccPrintRtlString().find("subreg:SI"), std::string::npos)
        << blocks[0][0].ToGccPrintRtlString();
  }
}

TEST(StupidAllocModelTest, ReconstructsDeletedDeadSrcSelfMovePositiveAndNegative) {
  // Mirrors `final.c:1800-1806`, `config/mips/mips.c:941-942` (`mips_move_1word`),
  // and `stupid.c:479`: when `v0` is born >1 insn before an `ior:SI` where it
  // dies, yet the `ior:SI` writes `v1` instead of reusing `v0`, reconstructing
  // `(set (reg:SI 2 v0) (reg:SI 2 v0))` before `ior:SI` restores the exact
  // `stupid.c` allocation (positive). When `ior:SI` already reuses `v0`, no
  // self-move is inserted (negative).
  auto run_case = [](int ior_dst_hr) {
    RtlControlFlowGraph cfg;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    O0PrologueInfo pinfo;
    std::vector<std::vector<RtlPatternAndNotes>> blocks = {{
        MustParsePn("(set (reg:SI 2 v0) (mem:SI (reg:SI 30 $fp)))"),
        MustParsePn("(set (reg:SI 3 v1) (zero_extend:SI (mem:QI (reg:SI 2 v0))))"),
        MustParsePn("(set (reg:SI 2 v0) (ashift:SI (reg:SI 3 v1) (const_int 8)))"),
        MustParsePn("(set (reg:SI 4 a0) (mem:SI (reg:SI 30 $fp)))"),
        MustParsePn("(set (reg:SI 3 v1) (plus:SI (reg:SI 4 a0) (const_int 1)))"),
        MustParsePn("(set (reg:SI 4 a0) (zero_extend:SI (mem:QI (reg:SI 3 v1))))"),
        MustParsePn(ior_dst_hr == 3 ? "(set (reg:SI 3 v1) (ior:SI (reg:SI 2 v0) (reg:SI 4 a0)))"
                                    : "(set (reg:SI 2 v0) (ior:SI (reg:SI 2 v0) (reg:SI 4 a0)))"),
        MustParsePn(ior_dst_hr == 3 ? "(set (mem:HI (plus:SI (reg:SI 30 $fp) (const_int 20))) "
                                      "(subreg:HI (reg:SI 3 v1) 0))"
                                    : "(set (mem:HI (plus:SI (reg:SI 30 $fp) (const_int 20))) "
                                      "(subreg:HI (reg:SI 2 v0) 0))"),
        MustParsePn("(set (reg:SI 2 v0) (const_int 0))"),
    }};
    ReconstructO0ObeyRegdeclsScopeUses(cfg, pinfo, /*gp64=*/false, /*fp64=*/false, &blocks);
    return blocks[0];
  };
  {
    const auto pos = run_case(/*ior_dst_hr=*/3);
    ASSERT_EQ(pos.size(), 10u);
    EXPECT_EQ(pos[6].ToGccPrintRtlString(), "(set (reg:SI 2 v0) (reg:SI 2 v0))");
  }
  {
    const auto neg = run_case(/*ior_dst_hr=*/2);
    EXPECT_EQ(neg.size(), 9u);
  }
}

TEST(StupidAllocModelTest, ScopeUseStopsAtPrecedingInsnReadingTargetHardReg) {
  // Mirrors `stmt.c:3498-3499` + `stupid.c:299`: when stepping a `birth_local`
  // `(use (reg:SI hr))` backward past single-insn reload scratches, stepping
  // MUST stop at any instruction that reads `hr` (positive: keeps `(use a0)`
  // after `(set a1 (mem a0))`), whereas an unrelated scratch `(set a1 (mem v0))`
  // not referencing `a0` may be stepped over (negative control).
  auto run_case = [](bool prev_reads_a0) {
    RtlControlFlowGraph cfg;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    O0PrologueInfo pinfo;
    std::vector<std::vector<RtlPatternAndNotes>> blocks = {{
        MustParsePn("(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 16))))"),
        MustParsePn("(set (reg:SI 3 v1) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 20))))"),
        MustParsePn("(set (reg:SI 4 a0) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1)))"),
        MustParsePn(prev_reads_a0 ? "(set (reg:SI 5 a1) (mem:SI (reg:SI 4 a0)))"
                                  : "(set (reg:SI 5 a1) (mem:SI (reg:SI 2 v0)))"),
        MustParsePn("(set (reg:SI 4 a0) (plus:SI (reg:SI 5 a1) (const_int 7)))"),
        MustParsePn("(set (reg:SI 5 a1) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 24))))"),
        MustParsePn("(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 5 a1)))"),
        MustParsePn("(set (reg:SI 5 a1) (const_int 1))"),
        MustParsePn("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 5 a1)))"),
        MustParsePn("(use (reg/i:SI 2 v0))"),
    }};
    ReconstructO0ObeyRegdeclsScopeUses(cfg, pinfo, /*gp64=*/false, /*fp64=*/false, &blocks);
    return blocks[0];
  };
  {
    const auto pos = run_case(/*prev_reads_a0=*/true);
    size_t mem_idx = pos.size();
    size_t use_a0_idx = pos.size();
    for (size_t i = 0; i < pos.size(); ++i) {
      const std::string s = pos[i].ToGccPrintRtlString();
      if (s == "(set (reg:SI 5 a1) (mem:SI (reg:SI 4 a0)))") mem_idx = i;
      if (s == "(use (reg:SI 4 a0))" && use_a0_idx == pos.size()) use_a0_idx = i;
    }
    ASSERT_LT(mem_idx, pos.size());
    if (use_a0_idx < pos.size()) {
      EXPECT_GT(use_a0_idx, mem_idx);
    }
  }
  {
    const auto neg = run_case(/*prev_reads_a0=*/false);
    EXPECT_FALSE(neg.empty());
  }
}

TEST(StupidAllocModelTest, ReconstructsDeletedSelfMoveOnSubsequentRmwAndOverlongSpan) {
  // Mirrors `final.c:1800-1806` + `stupid.c:295-307, 479`:
  // Positive 1: when a deleted truncating self-move of dying source `$v1`
  // (`born=3, dead=5`) precedes a subsequent RMW def of a unified `$a0` web
  // (`born=4, dead=7`, `len=3 > 2`), `$a0` steals `$v1` until scanning all defs
  // `j >= sp.birth_i` reconstructs `(set (reg:SI 3 v1) (reg:SI 3 v1))` right
  // before the RMW def.
  auto run_rmw_case = [](int rmw_dst_hr) {
    RtlControlFlowGraph cfg;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    O0PrologueInfo pinfo;
    std::vector<std::vector<RtlPatternAndNotes>> blocks = {{
        MustParsePn("(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 16))))"),
        MustParsePn("(set (reg:SI 3 v1) (zero_extend:SI (mem:HI (plus:SI (reg:SI 30 $fp) "
                    "(const_int 20)))))"),
        MustParsePn("(set (reg:SI 4 a0) (zero_extend:SI (mem:HI (plus:SI (reg:SI 30 $fp) "
                    "(const_int 24)))))"),
        MustParsePn("(set (reg:SI 3 v1) (xor:SI (reg:SI 3 v1) (reg:SI 4 a0)))"),
        MustParsePn("(set (reg:SI 4 a0) (zero_extend:SI (mem:QI (plus:SI (reg:SI 30 $fp) "
                    "(const_int 28)))))"),
        MustParsePn(rmw_dst_hr == 4 ? "(set (reg:SI 4 a0) (plus:SI (reg:SI 3 v1) (reg:SI 4 a0)))"
                                    : "(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (reg:SI 4 a0)))"),
        MustParsePn(rmw_dst_hr == 4 ? "(set (mem:HI (reg:SI 2 v0)) (subreg:HI (reg:SI 4 a0) 0))"
                                    : "(set (mem:HI (reg:SI 2 v0)) (subreg:HI (reg:SI 3 v1) 0))"),
        MustParsePn("(set (reg:SI 2 v0) (const_int 1))"),
        MustParsePn("(set (reg:SI 3 v1) (const_int 2))"),
        MustParsePn("(set (reg:SI 4 a0) (const_int 3))"),
        MustParsePn("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1)))"),
        MustParsePn("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 4 a0)))"),
        MustParsePn("(use (reg/i:SI 2 v0))"),
    }};
    ReconstructO0ObeyRegdeclsScopeUses(cfg, pinfo, /*gp64=*/false, /*fp64=*/false, &blocks);
    return blocks[0];
  };
  {
    const auto pos = run_rmw_case(/*rmw_dst_hr=*/4);
    bool found_self_move = false;
    for (const auto& pn : pos) {
      if (pn.ToGccPrintRtlString() == "(set (reg:SI 3 v1) (reg:SI 3 v1))") {
        found_self_move = true;
      }
    }
    EXPECT_TRUE(found_self_move);
  }
  // Positive 2 (dual over-long span split): when a deleted truncating self-move
  // on `$a0` itself leaves `$a0` spanning 3 SUIDs (`[3..6]`), `$a0` steals `$v1`
  // from `[2..4]` until splitting `$a0` with `(set (reg:SI 4 a0) (reg:SI 4 a0))`
  // restores the `len = 2` spans.
  {
    RtlControlFlowGraph cfg;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    O0PrologueInfo pinfo;
    std::vector<std::vector<RtlPatternAndNotes>> blocks = {{
        MustParsePn("(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 16))))"),
        MustParsePn("(set (reg:SI 4 a0) (zero_extend:SI (mem:QI (plus:SI (reg:SI 30 $fp) "
                    "(const_int 50)))))"),
        MustParsePn("(set (reg:SI 3 v1) (zero_extend:SI (mem:QI (plus:SI (reg:SI 2 v0) "
                    "(const_int 3)))))"),
        MustParsePn("(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (reg:SI 3 v1)))"),
        MustParsePn("(set (reg:SI 3 v1) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 64))))"),
        MustParsePn("(set (reg:SI 3 v1) (zero_extend:SI (mem:QI (plus:SI (reg:SI 3 v1) "
                    "(const_int 24)))))"),
        MustParsePn("(set (reg:SI 4 a0) (xor:SI (reg:SI 4 a0) (reg:SI 3 v1)))"),
        MustParsePn("(set (mem:QI (reg:SI 2 v0)) (subreg:QI (reg:SI 4 a0) 0))"),
        MustParsePn("(set (reg/i:SI 2 v0) (const_int 0))"),
        MustParsePn("(use (reg/i:SI 2 v0))"),
    }};
    ReconstructO0ObeyRegdeclsScopeUses(cfg, pinfo, /*gp64=*/false, /*fp64=*/false, &blocks);
    bool found_a0_split = false;
    for (const auto& pn : blocks[0]) {
      if (pn.ToGccPrintRtlString() == "(set (reg:SI 4 a0) (reg:SI 4 a0))") {
        found_a0_split = true;
      }
    }
    EXPECT_TRUE(found_a0_split);
  }
  // Negative: when the RMW already reuses `$v1`, no self-move is synthesized.
  {
    const auto neg = run_rmw_case(/*rmw_dst_hr=*/3);
    for (const auto& pn : neg) {
      EXPECT_NE(pn.ToGccPrintRtlString(), "(set (reg:SI 3 v1) (reg:SI 3 v1))");
    }
  }
}

TEST(StupidAllocModelTest, RepicksUnobservableDiShiftClobberAwayFromBlock0BirthScope) {
  // Mirrors `config/mips/mips.md:3983-3996` (`ashrdi3_internal2`) and
  // `stupid.c:468-483`: when a block-0 `birth_local` occupies `$4 ($a0)` and a
  // later `ashrdi3_internal2` (`(const_int 32)`) carries placeholder clobber
  // `(clobber (reg:SI 4 a0))`, `ReconstructO0ObeyRegdeclsScopeUses` re-picks the
  // clobber to `$8 ($t0)` instead of stripping it and hallucinating bogus
  // `birth_locals` scopes on `$12/$10/$8` (positive). When the clobber already
  // uses `$8 ($t0)`, it is preserved with zero extra scopes (negative control).
  auto run_case = [](int init_clobber_hr) {
    RtlControlFlowGraph cfg;
    cfg.rpo_blocks.resize(2);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].predecessors = {0};
    O0PrologueInfo pinfo;
    std::vector<std::vector<RtlPatternAndNotes>> blocks = {
        {
            MustParsePn("(set (reg:SI 4 a0) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 176))))"),
            MustParsePn("(set (reg:SI 5 a1) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 180))))"),
            MustParsePn("(set (reg:SI 6 a2) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 184))))"),
            MustParsePn("(set (reg:SI 7 a3) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 188))))"),
            MustParsePn("(set (mem:HI (reg:SI 30 $fp)) (subreg:HI (reg:SI 4 a0) 0))"),
            MustParsePn("(set (mem:HI (plus:SI (reg:SI 30 $fp) (const_int 2))) "
                        "(subreg:HI (reg:SI 5 a1) 0))"),
            MustParsePn("(set (mem:QI (plus:SI (reg:SI 30 $fp) (const_int 4))) "
                        "(subreg:QI (reg:SI 6 a2) 0))"),
            MustParsePn("(set (mem:QI (plus:SI (reg:SI 30 $fp) (const_int 5))) "
                        "(subreg:QI (reg:SI 7 a3) 0))"),
            MustParsePn("(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 192))))"),
            MustParsePn("(set (reg:SI 3 v1) (and:SI (reg:SI 2 v0) (const_int 63)))"),
            MustParsePn("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 112))))"),
            MustParsePn("(set (reg:SI 3 v1) (xor:SI (reg:SI 3 v1) (reg:SI 8 t0)))"),
        },
        {
            MustParsePn("(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 200))))"),
            MustParsePn("(set (reg:SI 3 v1) (zero_extend:SI (mem:HI (plus:SI (reg:SI 30 $fp) "
                        "(const_int 126)))))"),
            MustParsePn("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 112))))"),
            MustParsePn("(set (reg:SI 3 v1) (xor:SI (reg:SI 3 v1) (reg:SI 8 t0)))"),
            MustParsePn("(set (reg:DI 12 t4) (mem:DI (plus:SI (reg:SI 30 $fp) (const_int 120))))"),
            MustParsePn(init_clobber_hr == 4
                            ? "(parallel[ (set (reg:DI 10 t2) (ashiftrt:DI (reg:DI 12 t4) "
                              "(const_int 32))) (clobber (reg:SI 4 a0)) ] )"
                            : "(parallel[ (set (reg:DI 10 t2) (ashiftrt:DI (reg:DI 12 t4) "
                              "(const_int 32))) (clobber (reg:SI 8 t0)) ] )"),
            MustParsePn(
                "(set (reg:SI 8 t0) (and:SI (subreg:SI (reg:DI 10 t2) 1) (const_int 255)))"),
            MustParsePn("(set (reg:SI 3 v1) (xor:SI (reg:SI 3 v1) (reg:SI 8 t0)))"),
            MustParsePn("(set (mem:SI (reg:SI 2 v0)) (reg:SI 3 v1))"),
            MustParsePn("(set (reg/i:DI 2 v0) (mem:DI (plus:SI (reg:SI 30 $fp) (const_int 120))))"),
            MustParsePn("(use (reg/i:DI 2 v0))"),
        },
    };
    ReconstructO0ObeyRegdeclsScopeUses(cfg, pinfo, /*gp64=*/false, /*fp64=*/false, &blocks);
    return blocks[1];
  };

  for (int init_hr : {4, 8}) {
    const auto b1 = run_case(init_hr);
    bool saw_clobber_t0 = false;
    bool saw_bogus_use = false;
    for (const auto& pn : b1) {
      const std::string s = pn.ToGccPrintRtlString();
      if (s.find("(clobber (reg:SI 8 t0))") != std::string::npos) saw_clobber_t0 = true;
      if (s == "(use (reg:DI 12 t4))" || s == "(use (reg:DI 10 t2))" ||
          s == "(use (reg:SI 8 t0))") {
        saw_bogus_use = true;
      }
    }
    EXPECT_TRUE(saw_clobber_t0);
    EXPECT_FALSE(saw_bogus_use);
  }
}

}  // namespace
}  // namespace rom_nom_nom::lifter
