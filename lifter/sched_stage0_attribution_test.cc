#include "lifter/sched_stage0_attribution.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "core/round_trip_test_cases.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "gcc_harness/function_hooks.h"
#include "gcc_harness/gcc_context.h"
#include "gtest/gtest.h"
#include "lifter/hard_reg_dataflow.h"
#include "lifter/pass01_dbr_schedule.h"
#include "lifter/pass02_jump2_cross_jump.h"
#include "lifter/pipeline_search.h"
#include "lifter/rtl_liveness.h"
#include "lifter/sched_model.h"
#include "lifter/sched_post_reload_bounds.h"

namespace rom_nom_nom::lifter::sched_model {
namespace {

using ::rom_nom_nom::gcc_harness::FunctionCompilationTrace;
using ::rom_nom_nom::gcc_harness::FunctionHooks;
using ::rom_nom_nom::gcc_harness::GccContext;
using ::rom_nom_nom::gcc_harness::SubfunctionBoundarySnapshot;
using ::rom_nom_nom::gcc_harness::SubfunctionId;

TEST(SchedStage0AttributionTest, ApplyStage2ConstDoubleChoicesSiRecoveryAndGuards) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000"}};

  auto make_unhoisted_si_cfg = [](bool bit31_set, bool hoist_const_to_top) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(2);
    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    const std::string hi_insn = bit31_set ? "(set (reg:SI 3 v1) (const_int -2139095040))"
                                          : "(set (reg:SI 3 v1) (const_int 109903872))";
    const std::string lo_insn =
        bit31_set ? "(set (reg:SI 3 v1) (ior:SI (reg:SI 3 v1) (const_int 32897)))"
                  : "(set (reg:SI 3 v1) (ior:SI (reg:SI 3 v1) (const_int 58287)))";
    b0.AddPatternOnly(
        "(set (reg:SI 3 v1) (zero_extend:SI (mem:QI (reg:SI 4 a0)))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    if (hoist_const_to_top) {
      b0.AddPatternOnly(hi_insn);
      b0.AddPatternOnly(lo_insn);
    }
    b0.AddPatternOnly("(set (reg:SI 2 v0) (ashift:SI (reg:SI 3 v1) (const_int 1)))");
    b0.AddPatternOnly(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 3 v1) (nil)))");
    if (!hoist_const_to_top) {
      b0.AddPatternOnly(hi_insn);
      b0.AddPatternOnly(lo_insn);
    }
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 64 hi) (truncate:SI (lshiftrt:DI (mult:DI "
        "(zero_extend:DI (reg:SI 2 v0)) (zero_extend:DI (reg:SI 3 v1))) (const_int 32)))) "
        "(clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] ) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 3 v1) "
        "(expr_list:REG_UNUSED (reg:SI 65 lo) (expr_list:REG_UNUSED (reg:SI 66 accum) (nil)))))");
    b0.AddPatternOnly(
        "(set (reg:SI 7 a3) (reg:SI 64 hi)) (expr_list:REG_DEAD (reg:SI 64 hi) (nil))");
    b0.AddPatternOnly(
        "(set (reg:SI 2 v0) (lshiftrt:SI (reg:SI 7 a3) (const_int 7))) "
        "(expr_list:REG_DEAD (reg:SI 7 a3) (nil))");
    b0.AddPatternOnly(
        "(sequence [(jump_insn/u (set (pc) (if_then_else (ge:SI (reg:SI 2 v0) (const_int 0)) "
        "(label_ref L1) (pc)))) "
        "(insn/s (set (reg:SI 6 a2) (plus:SI (reg:SI 2 v0) (const_int 1))))])");

    RtlBasicBlock& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    return cfg;
  };

  // Positive (`varasm.c:1857-1895`, `mips.md:3208-3221`, `mips.c:1047-1057`):
  // after Stage 1 unpacks the annulled tail branch `jump_insn/u`, unhoisted
  // bit-31-set `SI` `lui; ori` in an `-O2` block emits a 2-alt Stage 2
  // `ChoicePoint`: `alt = 0` keeps the original `lui; ori` fast path, and
  // `alt = 1` collapses to `(const_double (cc0) -2139062143 0)`.
  RtlControlFlowGraph pos_cfg =
      InvertPass01DbrSchedule(make_unhoisted_si_cfg(/*bit31_set=*/true, /*hoist=*/false), o2_prof);
  const std::vector<std::string> orig_pos = pos_cfg.rpo_blocks[0].instructions;
  std::vector<ChoicePoint> pos_choices;
  ApplyStage2ConstDoubleChoices(&pos_cfg, o2_prof, {}, &pos_choices);
  EXPECT_EQ(pos_cfg.rpo_blocks[0].instructions, orig_pos);
  ASSERT_EQ(pos_choices.size(), 1u);
  EXPECT_EQ(pos_choices[0].num_alternatives, 2u);
  StageAssignments pos_asgn;
  pos_asgn[pos_choices[0].choice_id] = 1;
  ApplyStage2ConstDoubleChoices(&pos_cfg, o2_prof, pos_asgn, nullptr);
  EXPECT_EQ(pos_cfg.rpo_blocks[0].instructions[3],
            "(set (reg:SI 3 v1) (const_double (cc0) -2139062143 0))");

  // Negative 1: positive `SI` `lui; ori` (`HI > 0`) is never `const_double` in
  // GCC 2.7.2 (`varasm.c:1857-1895`) and emits no `ChoicePoint`.
  RtlControlFlowGraph neg_pos_val =
      InvertPass01DbrSchedule(make_unhoisted_si_cfg(/*bit31_set=*/false, /*hoist=*/false), o2_prof);
  const std::vector<std::string> orig_pos_insns = neg_pos_val.rpo_blocks[0].instructions;
  std::vector<ChoicePoint> neg_pos_choices;
  ApplyStage2ConstDoubleChoices(&neg_pos_val, o2_prof, {}, &neg_pos_choices);
  EXPECT_TRUE(neg_pos_choices.empty());
  EXPECT_EQ(neg_pos_val.rpo_blocks[0].instructions, orig_pos_insns);

  // Negative 2: already-hoisted `lui; ori` stays untouched on `alt = 0`.
  RtlControlFlowGraph neg_hoisted =
      InvertPass01DbrSchedule(make_unhoisted_si_cfg(/*bit31_set=*/true, /*hoist=*/true), o2_prof);
  const std::vector<std::string> orig_hoisted_insns = neg_hoisted.rpo_blocks[0].instructions;
  ApplyStage2ConstDoubleChoices(&neg_hoisted, o2_prof, {}, nullptr);
  EXPECT_EQ(neg_hoisted.rpo_blocks[0].instructions, orig_hoisted_insns);

  // Negative 3: `-O1` (`!RunsSched1`) emits no `ChoicePoint` and is a no-op.
  RtlControlFlowGraph neg_o1 =
      InvertPass01DbrSchedule(make_unhoisted_si_cfg(/*bit31_set=*/true, /*hoist=*/false), o1_prof);
  const std::vector<std::string> orig_o1_insns = neg_o1.rpo_blocks[0].instructions;
  std::vector<ChoicePoint> neg_o1_choices;
  ApplyStage2ConstDoubleChoices(&neg_o1, o1_prof, {}, &neg_o1_choices);
  EXPECT_TRUE(neg_o1_choices.empty());
  EXPECT_EQ(neg_o1.rpo_blocks[0].instructions, orig_o1_insns);
}
TEST(SchedStage0AttributionTest, ApplyStage2MemAliasChoicesPositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  // Positive (`varasm.c:601-604`, `expr.c:4534, 4571-4586, 4889`, `sched.c:817-882`):
  // Compile a small synthetic function combining a read-only static table
  // (`k_ro_tbl`), a read-only struct pointer (`r`), and a writable pointer
  // (`out`) modified both directly (`*out`) and through a derived index
  // (`out[sel & 3]`). Erase `/s`/`/u` from its `.sched2` CFG (mirroring `final.c`),
  // and verify:
  //   - Negative 1: `-O1` emits no choices and is a complete no-op.
  //   - Positive: `-O2` emits a Stage 2 `ChoicePoint` whose `alt > 0` recovers
  //     `/u`/`/s` flags, preserves `kSched2` achievability, and NEVER marks
  //     derived-written `out` (`a1`) as `/u` across any emitted alternative.
  {
    constexpr std::string_view kSrc = R"c(
struct Rec {
  int a;
  int b;
  int c;
  int d;
};
extern const int k_ro_tbl[4];
int SynthAliasSched(const struct Rec* r, int* out, int sel) {
  int t0, t1, t2, t3, prev;
  t0 = r->a + k_ro_tbl[0];
  *out = t0 + 1;
  t1 = r->b + k_ro_tbl[1];
  out[sel & 3] = t1 * 3;
  t2 = r->c + k_ro_tbl[2];
  prev = *out;
  *out = t2 + t1;
  t3 = r->d + k_ro_tbl[3];
  return (t0 + t1) * (t2 + t3) + prev;
}
)c";
    GccContext ctx;
    FunctionHooks hooks(&ctx);
    const FunctionCompilationTrace trace =
        hooks.TraceForwardCompilation(kSrc, "SynthAliasSched", o2_prof.c_flags);
    const CompilationProfile& prof = trace.stage0_input.profile;
    const auto s2_it = trace.pass_snapshots.find(RtlPassKind::kSched2);
    ASSERT_NE(s2_it, trace.pass_snapshots.end());
    ASSERT_FALSE(s2_it->second.rpo_blocks.empty());

    auto strip_alias_flags = [](std::string s) {
      for (const char* tok : {"mem/s/u:", "mem/u:", "mem/s:"}) {
        size_t pos = 0;
        while ((pos = s.find(tok, pos)) != std::string::npos) {
          s.replace(pos, std::strlen(tok), "mem:");
        }
      }
      return s;
    };

    RtlControlFlowGraph cfg = s2_it->second;
    for (RtlBasicBlock& blk : cfg.rpo_blocks) {
      for (std::string& line : blk.instructions) {
        line = strip_alias_flags(std::move(line));
      }
      blk.SyncRtlInsnsFromInstructions();
    }

    // Negative 1: `-O1` emits no choices and is a complete no-op.
    RtlControlFlowGraph o1_cfg = cfg;
    std::vector<ChoicePoint> o1_choices;
    EXPECT_FALSE(ApplyStage2MemAliasChoices(&o1_cfg, o1_prof, {}, &o1_choices));
    EXPECT_TRUE(o1_choices.empty());
    EXPECT_EQ(o1_cfg.rpo_blocks[0].instructions, cfg.rpo_blocks[0].instructions);

    // Positive: `-O2` emits a Stage 2 alias `ChoicePoint` whose `alt > 0`
    // recovers `/u` / `/s` alias flags while never marking `a1` (`/u`).
    std::vector<ChoicePoint> choices;
    EXPECT_FALSE(ApplyStage2MemAliasChoices(&cfg, prof, {}, &choices));
    ASSERT_EQ(choices.size(), 1u);
    ASSERT_GT(choices[0].num_alternatives, 1u);
    bool saw_recovered_flag = false;
    for (size_t alt = 1; alt < choices[0].num_alternatives; ++alt) {
      RtlControlFlowGraph alt_cfg = cfg;
      StageAssignments asgn;
      asgn[choices[0].choice_id] = alt;
      EXPECT_TRUE(ApplyStage2MemAliasChoices(&alt_cfg, prof, asgn, nullptr));
      for (const std::string& line : alt_cfg.rpo_blocks[0].instructions) {
        if (line.find("mem/u:") != std::string::npos || line.find("mem/s:") != std::string::npos ||
            line.find("mem/s/u:") != std::string::npos) {
          saw_recovered_flag = true;
        }
        // Negative 2 (derived-pointer write suppression): `out` (`a1`) is written
        // via derived `(i0 << 2) + a1`, so `a1` must never get `/u`.
        if (line.find("(reg:SI 5 a1)") != std::string::npos &&
            line.find("(mem") != std::string::npos) {
          EXPECT_EQ(line.find("mem/u:"), std::string::npos) << line;
          EXPECT_EQ(line.find("mem/s/u:"), std::string::npos) << line;
        }
      }
    }
    EXPECT_TRUE(saw_recovered_flag);
  }
}
TEST(SchedStage0AttributionTest, ApplyStage2MemAliasChoicesSuppressesDerivedPtrFromWrittenBase) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  // Negative (`sched.c:817-882`): reading via a pointer `q` derived from a
  // written base `a0` (`q = a0 + idx` or `q = a0 - idx`) must NEVER mark
  // loads through `q` as `/u` in any emitted Stage 2 alternative, whether the
  // base write occurs before OR after the derived read.
  constexpr std::string_view kSrc = R"c(
struct Rec {
  const int a;
  const int b;
  const int c;
  const int d;
};
extern int g0;
int SynthDerivedStruct(const struct Rec* r, int k, int idx, int j) {
  int m, t_indep, t0;
  const struct Rec* q;
  m = idx * idx;
  t_indep = ((j ^ 7) + 9) ^ 3;
  g0 = k;
  q = r + (m & 3);
  t0 = q->a;
  t0 = ((t0 + 1) ^ 5) + 3;
  return t0 + t_indep + (r != 0);
}
)c";
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  const FunctionCompilationTrace trace =
      hooks.TraceForwardCompilation(kSrc, "SynthDerivedStruct", o2_prof.c_flags);
  const CompilationProfile& prof = trace.stage0_input.profile;
  const auto s2_it = trace.pass_snapshots.find(RtlPassKind::kSched2);
  ASSERT_NE(s2_it, trace.pass_snapshots.end());
  ASSERT_FALSE(s2_it->second.rpo_blocks.empty());

  auto strip_alias_flags = [](std::string s) {
    for (const char* tok : {"mem/s/u:", "mem/u:", "mem/s:"}) {
      size_t pos = 0;
      while ((pos = s.find(tok, pos)) != std::string::npos) {
        s.replace(pos, std::strlen(tok), "mem:");
      }
    }
    return s;
  };

  RtlControlFlowGraph base_cfg = s2_it->second;
  for (RtlBasicBlock& blk : base_cfg.rpo_blocks) {
    for (std::string& line : blk.instructions) line = strip_alias_flags(std::move(line));
    blk.SyncRtlInsnsFromInstructions();
  }

  // Locate the register `q_reg` derived from `a0` (`(plus:SI ... (reg:SI 4 a0))`).
  int q_reg = -1;
  size_t derive_idx = 0;
  for (size_t i = 0; i < base_cfg.rpo_blocks[0].instructions.size(); ++i) {
    auto pn = ParsePatternAndNotes(base_cfg.rpo_blocks[0].instructions[i]);
    ASSERT_TRUE(pn.ok());
    if (pn->pattern.op == RtlOp::kSet && pn->pattern.children.size() == 2 &&
        pn->pattern.SetDest().op == RtlOp::kReg && pn->pattern.SetSrc().op == RtlOp::kPlus &&
        pn->pattern.SetSrc().children.size() == 2 &&
        ((pn->pattern.SetSrc().children[0].op == RtlOp::kReg &&
          pn->pattern.SetSrc().children[0].RegNo() == 4) ||
         (pn->pattern.SetSrc().children[1].op == RtlOp::kReg &&
          pn->pattern.SetSrc().children[1].RegNo() == 4))) {
      q_reg = pn->pattern.SetDest().RegNo();
      derive_idx = i;
      break;
    }
  }
  ASSERT_GE(q_reg, 2);

  // Positive control: with `a0` unwritten, `ApplyStage2MemAliasChoices` offers
  // an alternative that attributes `/u` on `q_reg` (`q->a` at offset 0).
  const std::string q_needle = absl::StrCat(":SI ", q_reg, " ");
  {
    RtlControlFlowGraph pos_cfg = base_cfg;
    std::vector<ChoicePoint> choices;
    ApplyStage2MemAliasChoices(&pos_cfg, prof, {}, &choices);
    ASSERT_EQ(choices.size(), 1u);
    bool saw_u_on_q = false;
    for (size_t alt = 1; alt < choices[0].num_alternatives; ++alt) {
      RtlControlFlowGraph alt_cfg = base_cfg;
      StageAssignments asgn;
      asgn[choices[0].choice_id] = alt;
      ApplyStage2MemAliasChoices(&alt_cfg, prof, asgn, nullptr);
      for (const std::string& line : alt_cfg.rpo_blocks[0].instructions) {
        if (line.find(q_needle) != std::string::npos &&
            (line.find("mem/u:") != std::string::npos ||
             line.find("mem/s/u:") != std::string::npos)) {
          saw_u_on_q = true;
        }
      }
    }
    EXPECT_TRUE(saw_u_on_q);
  }

  auto assert_no_u_on_q_in_any_alt = [&](const RtlControlFlowGraph& base) {
    RtlControlFlowGraph probe = base;
    std::vector<ChoicePoint> choices;
    ApplyStage2MemAliasChoices(&probe, prof, {}, &choices);
    for (const ChoicePoint& cp : choices) {
      for (size_t alt = 1; alt < cp.num_alternatives; ++alt) {
        RtlControlFlowGraph alt_cfg = base;
        StageAssignments asgn;
        asgn[cp.choice_id] = alt;
        ApplyStage2MemAliasChoices(&alt_cfg, prof, asgn, nullptr);
        for (const std::string& line : alt_cfg.rpo_blocks[0].instructions) {
          if (line.find(q_needle) != std::string::npos && line.find("(mem") != std::string::npos) {
            EXPECT_EQ(line.find("mem/u:"), std::string::npos) << line;
            EXPECT_EQ(line.find("mem/s/u:"), std::string::npos) << line;
          }
        }
      }
    }
  };

  // Negative 1 (write to base `a0` BEFORE derived read, `kPlus`):
  {
    RtlControlFlowGraph cfg = base_cfg;
    auto& insns = cfg.rpo_blocks[0].instructions;
    insns.insert(insns.begin() + static_cast<ptrdiff_t>(derive_idx),
                 "(set (mem:SI (reg:SI 4 a0)) (reg:SI 7 a3))");
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    assert_no_u_on_q_in_any_alt(cfg);
  }

  // Negative 2 (write to base `a0` AFTER derived read `q->a`, `kPlus`):
  {
    RtlControlFlowGraph cfg = base_cfg;
    auto& insns = cfg.rpo_blocks[0].instructions;
    ASSERT_GT(insns.size(), derive_idx + 2);
    insns.insert(insns.begin() + static_cast<ptrdiff_t>(derive_idx + 2),
                 "(set (mem:SI (reg:SI 4 a0)) (reg:SI 7 a3))");
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    assert_no_u_on_q_in_any_alt(cfg);
  }

  // Negative 3 (`kMinus` derivation `q = a0 - idx` with write to `a0` after read):
  {
    RtlControlFlowGraph cfg = base_cfg;
    auto pn = ParsePatternAndNotes(cfg.rpo_blocks[0].instructions[derive_idx]);
    ASSERT_TRUE(pn.ok());
    RtlExpr& src = pn->pattern.children[1];
    src.op = RtlOp::kMinus;
    if (src.children[0].RegNo() != 4) std::swap(src.children[0], src.children[1]);
    cfg.rpo_blocks[0].instructions[derive_idx] = pn->ToGccPrintRtlString();
    auto& insns = cfg.rpo_blocks[0].instructions;
    insns.insert(insns.begin() + static_cast<ptrdiff_t>(derive_idx + 2),
                 "(set (mem:SI (reg:SI 4 a0)) (reg:SI 7 a3))");
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    assert_no_u_on_q_in_any_alt(cfg);
  }
}
TEST(SchedStage0AttributionTest,
     ApplyStage2MemAliasChoicesSuppressesCrossBlockWrittenOrEscapedSymbol) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  // Negative (`varasm.c:601-604`): a static symbol `k_ro_tbl` whose address is
  // hoisted into a register in B0 and written (or returned via `(use (reg v0))`)
  // in successor B1 must NEVER receive `/u` in B0 in any Stage 2 alternative.
  constexpr std::string_view kSrc = R"c(
struct Rec {
  int a;
  int b;
  int c;
  int d;
};
extern const int k_ro_tbl[4];
int SynthCrossBlockRo(const struct Rec* r, int* out, int sel) {
  int t0, t1, t2, t3;
  const int* p = k_ro_tbl;
  t0 = r->a + p[0];
  *out = t0 + 1;
  t1 = r->b + p[1];
  *out = t1 + t0;
  t2 = r->c + p[2];
  *out = t2 + t1;
  t3 = r->d + p[3];
  if (sel != 0) {
    return (t0 + t1) * (t2 + t3) + p[sel & 3];
  }
  return (t0 - t1) + (t2 - t3);
}
)c";
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  const FunctionCompilationTrace trace =
      hooks.TraceForwardCompilation(kSrc, "SynthCrossBlockRo", o2_prof.c_flags);
  const CompilationProfile& prof = trace.stage0_input.profile;
  const auto s2_it = trace.pass_snapshots.find(RtlPassKind::kSched2);
  ASSERT_NE(s2_it, trace.pass_snapshots.end());
  ASSERT_GE(s2_it->second.rpo_blocks.size(), 2u);

  auto strip_alias_flags = [](std::string s) {
    for (const char* tok : {"mem/s/u:", "mem/u:", "mem/s:"}) {
      size_t pos = 0;
      while ((pos = s.find(tok, pos)) != std::string::npos) {
        s.replace(pos, std::strlen(tok), "mem:");
      }
    }
    return s;
  };

  RtlControlFlowGraph base_cfg = s2_it->second;
  for (RtlBasicBlock& blk : base_cfg.rpo_blocks) {
    for (std::string& line : blk.instructions) line = strip_alias_flags(std::move(line));
    blk.SyncRtlInsnsFromInstructions();
  }

  // Find the register holding `&k_ro_tbl` in B0 (`symbol_ref` or `lo_sum`).
  int sym_reg = -1;
  for (const std::string& line : base_cfg.rpo_blocks[0].instructions) {
    if (line.find("k_ro_tbl") != std::string::npos && line.find("(mem") == std::string::npos) {
      auto pn = ParsePatternAndNotes(line);
      if (pn.ok() && pn->pattern.op == RtlOp::kSet && pn->pattern.SetDest().op == RtlOp::kReg) {
        sym_reg = pn->pattern.SetDest().RegNo();
        break;
      }
    }
  }
  ASSERT_GE(sym_reg, 2);

  auto any_alt_has_u_on_sym = [&](const RtlControlFlowGraph& base) {
    const std::string reg_needle = absl::StrCat("(reg:SI ", sym_reg, " ");
    RtlControlFlowGraph probe = base;
    std::vector<ChoicePoint> choices;
    ApplyStage2MemAliasChoices(&probe, prof, {}, &choices);
    for (const ChoicePoint& cp : choices) {
      if (!cp.scope.block_indices.contains(0)) continue;
      for (size_t alt = 1; alt < cp.num_alternatives; ++alt) {
        RtlControlFlowGraph alt_cfg = base;
        StageAssignments asgn;
        asgn[cp.choice_id] = alt;
        ApplyStage2MemAliasChoices(&alt_cfg, prof, asgn, nullptr);
        for (const std::string& line : alt_cfg.rpo_blocks[0].instructions) {
          if ((line.find("k_ro_tbl") != std::string::npos ||
               line.find(reg_needle) != std::string::npos) &&
              (line.find("mem/u:") != std::string::npos ||
               line.find("mem/s/u:") != std::string::npos)) {
            return true;
          }
        }
      }
    }
    return false;
  };

  // Positive control: with `k_ro_tbl` only read across blocks, B0 offers an
  // alternative recovering `/u` on `k_ro_tbl` accesses.
  EXPECT_TRUE(any_alt_has_u_on_sym(base_cfg));

  ASSERT_FALSE(base_cfg.rpo_blocks[0].successors.empty());
  const size_t succ_b = static_cast<size_t>(base_cfg.rpo_blocks[0].successors[0]);
  ASSERT_LT(succ_b, base_cfg.rpo_blocks.size());

  // Negative 1: cross-block write via hoisted `sym_reg` in successor B1
  // suppresses `/u` on `k_ro_tbl` in B0 across all alternatives.
  {
    RtlControlFlowGraph write_cfg = base_cfg;
    write_cfg.rpo_blocks[succ_b].instructions.insert(
        write_cfg.rpo_blocks[succ_b].instructions.begin(),
        absl::StrCat("(set (mem:SI (reg:SI ", sym_reg, " t0)) (reg:SI 2 v0))"));
    write_cfg.rpo_blocks[succ_b].SyncRtlInsnsFromInstructions();
    EXPECT_FALSE(any_alt_has_u_on_sym(write_cfg));
  }

  // Negative 2: cross-block address escape via `(use (reg/i:SI 2 v0))` in B1
  // suppresses `/u` on `k_ro_tbl` in B0 across all alternatives.
  {
    RtlControlFlowGraph esc_cfg = base_cfg;
    auto& sinsns = esc_cfg.rpo_blocks[succ_b].instructions;
    sinsns.insert(sinsns.begin(), absl::StrCat("(set (reg/i:SI 2 v0) (reg:SI ", sym_reg, " t0))"));
    sinsns.insert(sinsns.begin() + 1, "(use (reg/i:SI 2 v0))");
    esc_cfg.rpo_blocks[succ_b].SyncRtlInsnsFromInstructions();
    EXPECT_FALSE(any_alt_has_u_on_sym(esc_cfg));
  }
}
TEST(SchedStage0AttributionTest,
     ApplyStage2MemAliasChoicesSunkStackSpillStoreAndFramePointerGuard) {
  // Stage 2 `ApplyStage2MemAliasChoices` (`sched.c:817-840`, `rtlanal.c:96-102`)
  // restores erased `/u` & `/s` alias flags when `sched2` hoists a varying
  // read-only load past a sunk `$sp` stack spill store (`!frame_pointer_needed`),
  // while suppressing `/u` when the base pointer is written or when `$fp`-anchored
  // stack stores (`frame_pointer_needed`) already separate without `/u`.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  const CompilationProfile o2_fp_prof{
      .optimize_level = 2,
      .c_flags = {"-O2", "-fno-omit-frame-pointer", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  auto strip_alias_flags = [](std::string s) {
    for (const char* tok : {"mem/s/u:", "mem/u:", "mem/s:"}) {
      size_t pos = 0;
      while ((pos = s.find(tok, pos)) != std::string::npos) {
        s.replace(pos, std::strlen(tok), "mem:");
      }
    }
    return s;
  };

  constexpr std::string_view kSrc = R"c(
struct Pair {
  int x;
  int y;
  int z;
  int w;
};
int SynthSunkSpillAlias(const struct Pair* p, int* dst, int a, int b) {
  int t0, t1, t2, t3;
  t0 = p->x + a;
  *dst = t0 + 1;
  t1 = p->y + b;
  *dst = t1 + t0;
  t2 = p->z ^ a;
  *dst = t2 + t1;
  t3 = p->w - b;
  return (t0 + t1) * (t2 + t3);
}
)c";

  // Positive + Negative 1: under `-O2` (`!frame_pointer_needed`), erasing
  // `/s`/`/u` on `SynthSunkSpillAlias`'s `.sched2` CFG and running
  // `ApplyStage2MemAliasChoices` offers `/u` on read-only `p` (`a0`) while
  // never marking written `dst` (`a1`) as `/u`; inserting a varying write
  // through `p` (`a0`) suppresses `/u` on `p` across all alternatives.
  {
    GccContext ctx;
    FunctionHooks hooks(&ctx);
    const FunctionCompilationTrace trace =
        hooks.TraceForwardCompilation(kSrc, "SynthSunkSpillAlias", o2_prof.c_flags);
    const auto s2_it = trace.pass_snapshots.find(RtlPassKind::kSched2);
    ASSERT_NE(s2_it, trace.pass_snapshots.end());
    ASSERT_FALSE(s2_it->second.rpo_blocks.empty());

    RtlControlFlowGraph base_cfg = s2_it->second;
    for (RtlBasicBlock& blk : base_cfg.rpo_blocks) {
      for (std::string& line : blk.instructions) {
        line = strip_alias_flags(std::move(line));
      }
      blk.SyncRtlInsnsFromInstructions();
    }

    auto has_u_on_a0 = [](const RtlControlFlowGraph& cfg) {
      for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
        for (const std::string& line : blk.instructions) {
          if (line.find(" 4 a0)") != std::string::npos &&
              (line.find("mem/u:") != std::string::npos ||
               line.find("mem/s/u:") != std::string::npos)) {
            return true;
          }
        }
      }
      return false;
    };

    RtlControlFlowGraph probe_pos = base_cfg;
    std::vector<ChoicePoint> pos_choices;
    ApplyStage2MemAliasChoices(&probe_pos, trace.stage0_input.profile, {}, &pos_choices);
    ASSERT_EQ(pos_choices.size(), 1u);
    bool saw_u_on_a0 = false;
    for (size_t alt = 1; alt < pos_choices[0].num_alternatives; ++alt) {
      RtlControlFlowGraph alt_cfg = base_cfg;
      StageAssignments asgn;
      asgn[pos_choices[0].choice_id] = alt;
      EXPECT_TRUE(ApplyStage2MemAliasChoices(&alt_cfg, trace.stage0_input.profile, asgn, nullptr));
      if (has_u_on_a0(alt_cfg)) saw_u_on_a0 = true;
      for (const std::string& line : alt_cfg.rpo_blocks[0].instructions) {
        if (line.find(" 5 a1)") != std::string::npos && line.find("(mem") != std::string::npos) {
          EXPECT_EQ(line.find("mem/u:"), std::string::npos) << line;
          EXPECT_EQ(line.find("mem/s/u:"), std::string::npos) << line;
        }
      }
    }
    EXPECT_TRUE(saw_u_on_a0);

    // Negative 1: a preceding varying store through `a0` suppresses `/u` on `a0`.
    RtlControlFlowGraph written_a0_cfg = base_cfg;
    auto& insns = written_a0_cfg.rpo_blocks[0].instructions;
    size_t insert_at = 0;
    while (insert_at < insns.size() &&
           insns[insert_at].find("(reg:SI 29 sp)") != std::string::npos) {
      ++insert_at;
    }
    insns.insert(insns.begin() + static_cast<ptrdiff_t>(insert_at),
                 "(set (mem:SI (reg:SI 4 a0)) (const_int 1))");
    written_a0_cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    RtlControlFlowGraph probe_w = written_a0_cfg;
    std::vector<ChoicePoint> w_choices;
    ApplyStage2MemAliasChoices(&probe_w, trace.stage0_input.profile, {}, &w_choices);
    for (const ChoicePoint& cp : w_choices) {
      for (size_t alt = 1; alt < cp.num_alternatives; ++alt) {
        RtlControlFlowGraph alt_cfg = written_a0_cfg;
        StageAssignments asgn;
        asgn[cp.choice_id] = alt;
        ApplyStage2MemAliasChoices(&alt_cfg, trace.stage0_input.profile, asgn, nullptr);
        EXPECT_FALSE(has_u_on_a0(alt_cfg)) << alt_cfg.FormatSummary();
      }
    }
  }

  // Negative 2 (`frame_pointer_needed == true`, `rtlanal.c:96-102`,
  // `sched.c:817-839`): with `-fno-omit-frame-pointer`, `$fp` is fixed-address
  // (`!rtx_addr_varies_p`), so a pure local `$fp` stack store crossing a
  // varying load does not require `/u` on `alt = 0`.
  {
    constexpr std::string_view kFpLocalOnly = R"c(
int SynthFpLocalOnly(const int* p, int a, int b) {
  int buf[2];
  buf[0] = a + 1;
  buf[1] = b + 2;
  return p[0] + p[1] + buf[0] + buf[1];
}
)c";
    GccContext ctx;
    FunctionHooks hooks(&ctx);
    const FunctionCompilationTrace trace =
        hooks.TraceForwardCompilation(kFpLocalOnly, "SynthFpLocalOnly", o2_fp_prof.c_flags);
    const auto s2_it = trace.pass_snapshots.find(RtlPassKind::kSched2);
    ASSERT_NE(s2_it, trace.pass_snapshots.end());
    EXPECT_TRUE(s2_it->second.sideband.frame_pointer_needed);

    RtlControlFlowGraph fp_cfg = s2_it->second;
    for (RtlBasicBlock& blk : fp_cfg.rpo_blocks) {
      for (std::string& line : blk.instructions) {
        line = strip_alias_flags(std::move(line));
      }
      blk.SyncRtlInsnsFromInstructions();
    }
    EXPECT_FALSE(ApplyStage2MemAliasChoices(&fp_cfg, trace.stage0_input.profile, {}, nullptr));
    for (const RtlBasicBlock& blk : fp_cfg.rpo_blocks) {
      for (const std::string& line : blk.instructions) {
        if (line.find(" 4 a0)") != std::string::npos) {
          EXPECT_EQ(line.find("mem/u:"), std::string::npos) << line;
          EXPECT_EQ(line.find("mem/s/u:"), std::string::npos) << line;
        }
      }
    }
  }
}

TEST(SchedStage0AttributionTest, PreEquivPrologueHoistedUnchangingPtrPropagatesAndStopsAtCall) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-Wa,-g"}};
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kDbr;
  cfg.sideband.frame_size_bytes = 24;
  cfg.sideband.outgoing_args_size = 16;
  cfg.sideband.saved_gpr_regnos = {16, 31};
  cfg.sideband.is_leaf_function = false;
  cfg.rpo_blocks.push_back(RtlBasicBlock{
      .id = 0,
      .instructions =
          {
              "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -24)))",
              "(set (reg:SI 5 a1) (mem:SI (reg:SI 4 a0)))",
              "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 31 ra))",
              "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 16 s0))",
              "(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 4))))",
              "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"__callee_0\"))) "
              "(const_int 16))) (clobber (reg:SI 31 ra)) ] )",
              "(set (reg:SI 4 a0) (reg:SI 5 a1))",
              "(set (reg:SI 6 a2) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 8))))",
              "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 16 s0)))",
              "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 6 a2)))",
          },
  });
  cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();

  AttributeStage0PreEquivMemAliasAndVolatileFlags(&cfg, o2_prof);

  const auto hoisted_load = ParsePatternAndNotes(cfg.rpo_blocks[0].instructions[1]);
  ASSERT_TRUE(hoisted_load.ok()) << hoisted_load.status();
  EXPECT_TRUE(hoisted_load->pattern.SetSrc().flags.unchanging) << cfg.rpo_blocks[0].instructions[1];

  const auto downstream_load = ParsePatternAndNotes(cfg.rpo_blocks[0].instructions[4]);
  ASSERT_TRUE(downstream_load.ok()) << downstream_load.status();
  EXPECT_TRUE(downstream_load->pattern.SetSrc().flags.unchanging)
      << cfg.rpo_blocks[0].instructions[4];

  // After `jal` clobbers caller-saved `$4`, `8($4)` at index 7 must NOT be marked `mem/u`.
  const auto post_call_load = ParsePatternAndNotes(cfg.rpo_blocks[0].instructions[7]);
  ASSERT_TRUE(post_call_load.ok()) << post_call_load.status();
  EXPECT_FALSE(post_call_load->pattern.SetSrc().flags.unchanging)
      << cfg.rpo_blocks[0].instructions[7];
}

TEST(SchedStage0AttributionTest, PreEquivPrologueHoistedUnchangingPtrAscendingLuidAndFlushTrapped) {
  const CompilationProfile prof{2, {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-O2"}, {}};

  // Mirrors `sched.c:1740-1756, 2428`: when >32 MEM ops precede a `jal` and
  // two callee-saved `mem/u` loads from the same base pointer `$2` (`v0`) are
  // hoisted ahead of `last_prologue_store_step`, `(REG_DEAD $v0)` on a
  // flush-trapped call-used `mem/u` load after `first_flush_store_step` must
  // transfer to the LARGEST `l_s` (the second hoisted load, ascending `.09.greg`
  // LUID order) — NOT the first hoisted load (positive). When a non-`mem/u`
  // arithmetic consumer reads `$v0` after `c.consumer_s` before the call
  // (negative), `(REG_DEAD $v0)` must NOT transfer to the prologue-hoisted load.
  auto build_cfg = [](bool extra_non_mem_v0_use_before_call) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = false;
    cfg.sideband.frame_size_bytes = 128;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 31};

    std::vector<std::string> insns = {
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -128)))",
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 124))) (reg:SI 31 ra))",
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 120))) (reg:SI 16 s0))",
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 116))) (reg:SI 17 s1))",
        "(set (reg:SI 2 v0) (reg:SI 4 a0))",
        "(set (reg:SI 16 s0) (mem:SI (reg:SI 2 v0)))",
        "(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 2 v0) (const_int 4))))",
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 112))) (reg:SI 18 s2))",
    };
    for (int k = 0; k < 31; ++k) {
      const int off = (k % 8) * 4 + 32;
      insns.push_back(absl::StrCat("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int ",
                                   off, "))))"));
    }
    insns.push_back("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))) (reg:SI 8 t0))");
    if (extra_non_mem_v0_use_before_call) {
      insns.push_back("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 2 v0) (const_int 8))))");
      insns.push_back("(set (reg:SI 10 t2) (plus:SI (reg:SI 9 t1) (reg:SI 16 s0)))");
      insns.push_back("(set (reg:SI 11 t3) (plus:SI (reg:SI 10 t2) (reg:SI 17 s1)))");
      insns.push_back(
          "(set (reg:SI 4 a0) (plus:SI (reg:SI 11 t3) (reg:SI 2 v0))) "
          "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    } else {
      insns.push_back(
          "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 2 v0) (const_int 8)))) "
          "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
      insns.push_back("(set (reg:SI 4 a0) (plus:SI (reg:SI 9 t1) (reg:SI 16 s0)))");
    }
    insns.push_back(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"__callee_0\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    insns.push_back("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 17 s1)))");

    cfg.rpo_blocks.push_back(RtlBasicBlock{.id = 0, .instructions = std::move(insns)});
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    return cfg;
  };

  {
    RtlControlFlowGraph pos = build_cfg(/*extra_non_mem_v0_use_before_call=*/false);
    AttributeStage0PreEquivMemAliasAndVolatileFlags(&pos, prof);
    bool first_load_has_dead_v0 = false;
    bool second_load_has_dead_v0 = false;
    bool trapped_load_has_dead_v0 = false;
    for (const std::string& insn : pos.rpo_blocks[0].instructions) {
      const bool has_dead_v0 = insn.find("REG_DEAD (reg:SI 2 v0)") != std::string::npos;
      if (insn.find("(set (reg:SI 16 s0) (mem/u:SI (reg:SI 2 v0)))") != std::string::npos) {
        first_load_has_dead_v0 = has_dead_v0;
      }
      if (insn.find("(set (reg:SI 17 s1) (mem/u:SI (plus:SI (reg:SI 2 v0) (const_int 4))))") !=
          std::string::npos) {
        second_load_has_dead_v0 = has_dead_v0;
      }
      if (insn.find("(set (reg:SI 9 t1) (mem/u:SI (plus:SI (reg:SI 2 v0) (const_int 8))))") !=
          std::string::npos) {
        trapped_load_has_dead_v0 = has_dead_v0;
      }
    }
    EXPECT_FALSE(first_load_has_dead_v0) << pos.FormatSummary();
    EXPECT_TRUE(second_load_has_dead_v0) << pos.FormatSummary();
    EXPECT_FALSE(trapped_load_has_dead_v0) << pos.FormatSummary();
  }

  {
    RtlControlFlowGraph neg = build_cfg(/*extra_non_mem_v0_use_before_call=*/true);
    AttributeStage0PreEquivMemAliasAndVolatileFlags(&neg, prof);
    for (const std::string& insn : neg.rpo_blocks[0].instructions) {
      if (insn.find("(set (reg:SI 16 s0) (mem/u:SI") != std::string::npos ||
          insn.find("(set (reg:SI 17 s1) (mem/u:SI") != std::string::npos) {
        EXPECT_EQ(insn.find("REG_DEAD (reg:SI 2 v0)"), std::string::npos) << neg.FormatSummary();
      }
    }
  }
}

TEST(SchedStage0AttributionTest, PreEquivIndexedArrayInStructPositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mcpu=r4000"}};

  // Part 1: `base + (idx << 2)` SImode loads/stores get `mem/s`, never `/u`
  // across non-prologue spill stores; `QImode` store does NOT get `mem/s`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.saved_gpr_regnos = {31};
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))",
                "(set (reg:SI 8 t0) (ashift:SI (reg:SI 5 a1) (const_int 2)))",
                "(set (reg:SI 9 t1) (plus:SI (reg:SI 8 t0) (reg:SI 4 a0)))",
                "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 31 ra))",
                "(set (reg:SI 10 t2) (mem:SI (reg:SI 9 t1)))",
                "(set (reg:SI 11 t3) (plus:SI (reg:SI 8 t0) (reg:SI 6 a2)))",
                "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 10 t2))",
                "(set (reg:SI 12 t4) (mem:SI (reg:SI 11 t3)))",
                "(set (reg:SI 13 t5) (plus:SI (reg:SI 29 sp) (const_int 8)))",
                "(set (reg:SI 14 t6) (plus:SI (reg:SI 8 t0) (reg:SI 13 t5)))",
                "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 12 t4))",
                "(set (reg:SI 15 t7) (mem:SI (reg:SI 14 t6)))",
                "(set (mem:SI (reg:SI 9 t1)) (reg:SI 12 t4))",
                "(set (mem:QI (reg:SI 9 t1)) (reg:QI 12 t4))",
                "(set (reg:SI 2 v0) (plus:SI (reg:SI 12 t4) (reg:SI 15 t7)))",
            },
    });
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    AttributeStage0PreEquivMemAliasAndVolatileFlags(&cfg, o2_prof);

    bool saw_prologue_sep_load = false;
    bool saw_spill_sep_load = false;
    bool saw_stack_base_load = false;
    bool saw_si_store = false;
    bool saw_qi_store = false;
    for (const std::string& insn : cfg.rpo_blocks[0].instructions) {
      if (insn.find("(set (reg:SI 10 t2) (mem") != std::string::npos) {
        saw_prologue_sep_load = true;
        EXPECT_NE(insn.find("(mem/s:SI (reg:SI 9 t1))"), std::string::npos) << insn;
        EXPECT_EQ(insn.find("/u:"), std::string::npos) << insn;
      }
      if (insn.find("(set (reg:SI 12 t4) (mem") != std::string::npos) {
        saw_spill_sep_load = true;
        EXPECT_NE(insn.find("(mem/s:SI (reg:SI 11 t3))"), std::string::npos) << insn;
        EXPECT_EQ(insn.find("/u:"), std::string::npos) << insn;
      }
      if (insn.find("(set (reg:SI 15 t7) (mem") != std::string::npos) {
        saw_stack_base_load = true;
        EXPECT_NE(insn.find("(mem/s:SI (reg:SI 14 t6))"), std::string::npos) << insn;
        EXPECT_EQ(insn.find("/u:"), std::string::npos) << insn;
      }
      if (insn.find("(mem/s:SI (reg:SI 9 t1)) (reg:SI 12 t4)") != std::string::npos) {
        saw_si_store = true;
      }
      if (insn.find("(mem:QI (reg:SI 9 t1))") != std::string::npos) {
        saw_qi_store = true;
      }
    }
    EXPECT_TRUE(saw_prologue_sep_load) << cfg.FormatSummary();
    EXPECT_TRUE(saw_spill_sep_load) << cfg.FormatSummary();
    EXPECT_TRUE(saw_stack_base_load) << cfg.FormatSummary();
    EXPECT_TRUE(saw_si_store) << cfg.FormatSummary();
    EXPECT_TRUE(saw_qi_store) << cfg.FormatSummary();
  }

  // Part 2 (`expr.c:4569-4578, 4881-4890`): linear-combination struct-array
  // stride `((idx << 1) + idx) << 2` (stride 12) marks in-stride `SI`/`HI`
  // accesses as `mem/s`, rejects `QI` and out-of-stride `12($2)`, and
  // invalidates stale unscaled base after clobber.
  {
    const CompilationProfile mips2_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 2 v0) (ashift:SI (reg:SI 5 a1) (const_int 1)))",
                "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 5 a1)))",
                "(set (reg:SI 2 v0) (ashift:SI (reg:SI 2 v0) (const_int 2)))",
                "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 4 a0)))",
                "(set (mem:SI (plus:SI (reg:SI 2 v0) (const_int 4))) (reg:SI 6 a2))",
                "(set (reg:SI 3 v1) (zero_extend:SI (mem:HI (plus:SI (reg:SI 2 v0) "
                "(const_int 8)))))",
                "(set (reg:SI 7 a3) (sign_extend:SI (mem:QI (plus:SI (reg:SI 2 v0) "
                "(const_int 10)))))",
                "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 2 v0) (const_int 12))))",
            },
    });
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    AttributeStage0PreEquivMemAliasAndVolatileFlags(&cfg, mips2_o2);
    const std::string summary = cfg.FormatSummary();
    EXPECT_NE(summary.find("mem/s:SI (plus:SI (reg:SI 2 v0) (const_int 4))"), std::string::npos)
        << summary;
    EXPECT_NE(summary.find("zero_extend:SI (mem/s:HI (plus:SI (reg:SI 2 v0) (const_int 8)))"),
              std::string::npos)
        << summary;
    EXPECT_EQ(summary.find("mem/s:QI"), std::string::npos) << summary;
    EXPECT_EQ(summary.find("mem/s:SI (plus:SI (reg:SI 2 v0) (const_int 12))"), std::string::npos)
        << summary;

    RtlControlFlowGraph stale_cfg;
    stale_cfg.pass = RtlPassKind::kDbr;
    stale_cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 2 v0) (ashift:SI (reg:SI 5 a1) (const_int 2)))",
                "(set (reg:SI 5 a1) (plus:SI (reg:SI 6 a2) (const_int 1)))",
                "(set (reg:SI 2 v0) (minus:SI (reg:SI 2 v0) (reg:SI 5 a1)))",
                "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 4 a0)))",
                "(set (reg:SI 3 v1) (mem:SI (reg:SI 2 v0)))",
            },
    });
    stale_cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    AttributeStage0PreEquivMemAliasAndVolatileFlags(&stale_cfg, mips2_o2);
    EXPECT_EQ(stale_cfg.FormatSummary().find("mem/s:SI"), std::string::npos)
        << stale_cfg.FormatSummary();
  }
}

TEST(SchedStage0AttributionTest, PreEquivPrologueHoistedPlusRegPropagationAndPriorityInversion) {
  const CompilationProfile mips1_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  // Positive 1: `$4` hoisted -> `addu $9, $4, $5` -> `lw $10, 0($9)` gets `mem/u`.
  // Positive 2: `mul.s` (latency 7) -> `s.s 8($sp)` (`data_prio = 7`) ->
  // `lw $16, 0($6)` -> independent `add.s` (`data_prio = 1 < 7`) marks `0($6)` `mem/u`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.saved_gpr_regnos = {31, 16};
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))",
                "(set (reg:SI 8 t0) (mem:SI (reg:SI 4 a0)))",
                "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 31 ra))",
                "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 16 s0))",
                "(set (reg:SI 9 t1) (plus:SI (reg:SI 4 a0) (reg:SI 5 a1)))",
                "(set (reg:SI 10 t2) (mem:SI (reg:SI 9 t1)))",
                "(set (reg:SF 42 $f10) (mult:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))",
                "(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 8))) (reg:SF 42 $f10))",
                "(set (reg:SI 16 s0) (mem:SI (reg:SI 6 a2)))",
                "(set (reg:SF 32 $f0) (plus:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))",
                "(set (reg:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 10 t2)))",
            },
    });
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    AttributeStage0PreEquivMemAliasAndVolatileFlags(&cfg, mips1_o2);

    bool saw_plus_reg = false;
    bool saw_prio_inv = false;
    for (const std::string& insn : cfg.rpo_blocks[0].instructions) {
      if (insn.find("(set (reg:SI 10 t2) (mem") != std::string::npos) {
        saw_plus_reg = true;
        EXPECT_NE(insn.find("(mem/u:SI (reg:SI 9 t1))"), std::string::npos) << insn;
      }
      if (insn.find("(set (reg:SI 16 s0) (mem") != std::string::npos) {
        saw_prio_inv = true;
        EXPECT_NE(insn.find("(mem/u:SI (reg:SI 6 a2))"), std::string::npos) << insn;
      }
    }
    EXPECT_TRUE(saw_plus_reg) << cfg.FormatSummary();
    EXPECT_TRUE(saw_prio_inv) << cfg.FormatSummary();
  }

  // Negative (`sched.c:828, 1488, 2395`): `X` (`addu $12, $11, $4`) transitively
  // reads memory load `P` (`lw $11, 0($5)`), so `pure_data_cone[X]` is false
  // and `lw $16, 0($6)` must NOT receive `/u`.
  {
    RtlControlFlowGraph neg_cfg;
    neg_cfg.pass = RtlPassKind::kDbr;
    neg_cfg.sideband.frame_size_bytes = 32;
    neg_cfg.sideband.saved_gpr_regnos = {31, 16};
    neg_cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))",
                "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 31 ra))",
                "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 16 s0))",
                "(set (reg:SF 42 $f10) (mult:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))",
                "(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 8))) (reg:SF 42 $f10))",
                "(set (reg:SI 11 t3) (mem:SI (reg:SI 5 a1)))",
                "(set (reg:SI 16 s0) (mem:SI (reg:SI 6 a2)))",
                "(set (reg:SI 12 t4) (plus:SI (reg:SI 11 t3) (reg:SI 4 a0)))",
                "(set (reg:SI 2 v0) (plus:SI (reg:SI 12 t4) (reg:SI 4 a0)))",
            },
    });
    neg_cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    AttributeStage0PreEquivMemAliasAndVolatileFlags(&neg_cfg, mips1_o2);

    bool saw_mutable_load = false;
    for (const std::string& insn : neg_cfg.rpo_blocks[0].instructions) {
      if (insn.find("(set (reg:SI 16 s0) (mem") != std::string::npos) {
        saw_mutable_load = true;
        EXPECT_EQ(insn.find("mem/u"), std::string::npos) << insn;
      }
    }
    EXPECT_TRUE(saw_mutable_load) << neg_cfg.FormatSummary();
  }
}

TEST(SchedStage0AttributionTest, PreEquivMdOutputSpillUnchangingLoadsAndInheritedDeadNotes) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};

  // Part 1: `mult:DI` -> anti-dependent `lw $4, 0($6)` + independent `lw $8, 0($7)`
  // -> `mov:DI $16 <- hi` -> spill `16($sp) <- $16` (never read) -> inherited
  // `mov:DI $2 <- $16 (REG_DEAD $16)` -> matching-operand `adddi3` on `$2`.
  auto build_base = []() {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19};
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))",
                "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 16 s0))",
                "(parallel[ (set (reg:DI 64 hi) (mult:DI (sign_extend:DI (reg:SI 4 a0)) "
                "(sign_extend:DI (reg:SI 5 a1)))) (clobber (reg:SI 66 accum)) ] )",
                "(set (reg:SI 4 a0) (mem:SI (reg:SI 6 a2)))",
                "(set (reg:SI 8 t0) (mem:SI (reg:SI 7 a3)))",
                "(set (reg:DI 16 s0) (reg:DI 64 hi))",
                "(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:DI 16 s0))",
                "(set (reg:DI 2 v0) (reg:DI 16 s0)) (expr_list:REG_DEAD (reg:DI 16 s0) (nil))",
                "(parallel[ (set (reg:DI 2 v0) (plus:DI (reg:DI 2 v0) (reg:DI 18 s2))) "
                "(clobber (reg:SI 9 t1)) ] )",
                "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 4 a0)))",
                "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 8 t0)))",
            },
    });
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    return cfg;
  };

  {
    RtlControlFlowGraph pos = build_base();
    AttributeStage0PreEquivMemAliasAndVolatileFlags(&pos, o2_prof);
    const HardRegDataflowResult df = RunHardRegDataflow(pos, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&pos, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    const std::string summary = pos.FormatSummary();
    EXPECT_NE(summary.find("(set (reg:SI 4 a0) (mem/u:SI (reg:SI 6 a2)))"), std::string::npos)
        << summary;
    EXPECT_EQ(summary.find("(set (reg:SI 8 t0) (mem/u:SI (reg:SI 7 a3)))"), std::string::npos)
        << summary;
    EXPECT_NE(summary.find("REG_DEAD (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16)))"),
              std::string::npos)
        << summary;
  }

  // Negative 1: intervening non-stack store blocks `mem/u` on `lw $4, 0($6)`.
  {
    RtlControlFlowGraph neg = build_base();
    neg.rpo_blocks[0].instructions.insert(neg.rpo_blocks[0].instructions.begin() + 3,
                                          "(set (mem:SI (reg:SI 7 a3)) (reg:SI 5 a1))");
    neg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    AttributeStage0PreEquivMemAliasAndVolatileFlags(&neg, o2_prof);
    EXPECT_EQ(neg.FormatSummary().find("(set (reg:SI 4 a0) (mem/u:SI (reg:SI 6 a2)))"),
              std::string::npos)
        << neg.FormatSummary();
  }

  // Negative 2: later read of `16($sp)` prevents transferring `REG_DEAD (mem:DI ...)`.
  {
    RtlControlFlowGraph neg = build_base();
    neg.rpo_blocks[0].instructions.push_back(
        "(set (reg:SI 10 t2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))");
    neg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    const HardRegDataflowResult df = RunHardRegDataflow(neg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&neg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    EXPECT_EQ(neg.FormatSummary().find("REG_DEAD (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16)))"),
              std::string::npos)
        << neg.FormatSummary();
  }

  // Part 2: `mult:DI` latency-gap load hoisting with positive + 3 store-barrier negatives.
  enum class MdGapCase {
    kPositive,
    kNegNonStackStoreBeforeMult,
    kNegNonSpillSpStoreBeforeMult,
    kNegIndepNonSpillSpStoreAfterK,
  };
  auto build_md_gap = [](MdGapCase mode) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 24;
    std::vector<std::string> insns = {
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -24)))",
    };
    if (mode == MdGapCase::kNegNonStackStoreBeforeMult) {
      insns.push_back("(set (mem:SI (reg:SI 13 t5)) (reg:SI 8 t0))");
    } else if (mode == MdGapCase::kNegNonSpillSpStoreBeforeMult) {
      insns.push_back("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))) (reg:SI 8 t0))");
    }
    insns.push_back("(set (reg:SI 3 v1) (mem:SI (reg:SI 11 t3)))");
    insns.push_back("(set (reg:SI 2 v0) (xor:SI (reg:SI 3 v1) (reg:SI 25 t9)))");
    insns.push_back(
        "(parallel[ (set (reg:DI 64 hi) (mult:DI (sign_extend:DI (reg:SI 3 v1)) "
        "(sign_extend:DI (reg:SI 2 v0)))) (clobber (reg:SI 66 accum)) ] )");
    insns.push_back("(set (reg:SI 4 a0) (mem:SI (reg:SI 12 t4)))");
    insns.push_back("(set (reg:DI 16 s0) (reg:DI 64 hi))");
    insns.push_back("(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 24 t8)))");
    insns.push_back("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 8))) (reg:DI 16 s0))");
    if (mode == MdGapCase::kNegIndepNonSpillSpStoreAfterK) {
      insns.push_back("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))) (reg:SI 8 t0))");
    }
    insns.push_back("(set (mem:SI (reg:SI 13 t5)) (reg:SI 2 v0))");
    insns.push_back("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 24)))");
    cfg.rpo_blocks.push_back(RtlBasicBlock{.id = 0, .instructions = std::move(insns)});
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    return cfg;
  };

  {
    RtlControlFlowGraph pos = build_md_gap(MdGapCase::kPositive);
    AttributeStage0PreEquivMemAliasAndVolatileFlags(&pos, o2_prof);
    EXPECT_NE(pos.FormatSummary().find("mem/u:SI (reg:SI 12 t4)"), std::string::npos)
        << pos.FormatSummary();

    for (MdGapCase neg_case :
         {MdGapCase::kNegNonStackStoreBeforeMult, MdGapCase::kNegNonSpillSpStoreBeforeMult,
          MdGapCase::kNegIndepNonSpillSpStoreAfterK}) {
      RtlControlFlowGraph neg = build_md_gap(neg_case);
      AttributeStage0PreEquivMemAliasAndVolatileFlags(&neg, o2_prof);
      EXPECT_EQ(neg.FormatSummary().find("mem/u:SI (reg:SI 12 t4)"), std::string::npos)
          << neg.FormatSummary();
    }
  }
}

TEST(SchedStage0AttributionTest,
     PreEquivSunkOutputReloadCrossedUnchangingLoadsPositiveAndNegative) {
  const CompilationProfile mips1_o2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"}};
  auto build_cfg = [](bool fp_needed, bool varying_store_before, bool load_dep_on_prod,
                      bool varying_store_after) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 40;
    cfg.sideband.saved_gpr_regnos = fp_needed ? std::vector<int>{30, 31} : std::vector<int>{31};
    cfg.sideband.frame_pointer_needed = fp_needed;
    std::vector<std::string> insns = {
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -40)))",
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 31 ra))",
    };
    if (varying_store_before) {
      insns.push_back("(set (mem:SF (reg:SI 5 a1)) (reg:SF 44 $f12))");
    }
    insns.push_back("(set (reg:SF 40 $f8) (plus:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))");
    insns.push_back(load_dep_on_prod
                        ? "(set (reg:SF 46 $f14) (mem:SF (plus:SI (reg:SI 4 a0) (const_int 4))))"
                        : "(set (reg:SF 34 $f2) (mem:SF (plus:SI (reg:SI 4 a0) (const_int 4))))");
    insns.push_back("(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SF 40 $f8))");
    if (varying_store_after) {
      insns.push_back("(set (mem:SF (reg:SI 5 a1)) (reg:SF 40 $f8))");
    }
    insns.push_back(load_dep_on_prod
                        ? "(set (reg:SF 36 $f4) (plus:SF (reg:SF 40 $f8) (reg:SF 46 $f14)))"
                        : "(set (reg:SF 36 $f4) (plus:SF (reg:SF 40 $f8) (reg:SF 34 $f2)))");
    insns.push_back("(set (reg:SF 38 $f6) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 20))))");
    insns.push_back("(set (reg:SF 32 $f0) (plus:SF (reg:SF 38 $f6) (reg:SF 36 $f4)))");
    cfg.rpo_blocks.push_back(RtlBasicBlock{.id = 0, .instructions = std::move(insns)});
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    return cfg;
  };
  auto crossed_load_has_u = [](const RtlControlFlowGraph& cfg, std::string_view dst_reg) {
    for (const std::string& insn : cfg.rpo_blocks[0].instructions) {
      if (insn.find(absl::StrCat("(set ", dst_reg, " (mem")) != std::string::npos) {
        return insn.find("(mem/u:SF ") != std::string::npos;
      }
    }
    return false;
  };

  {
    RtlControlFlowGraph pos = build_cfg(false, false, true, false);
    AttributeStage0PreEquivMemAliasAndVolatileFlags(&pos, mips1_o2);
    EXPECT_TRUE(crossed_load_has_u(pos, "(reg:SF 46 $f14)")) << pos.FormatSummary();
  }
  {
    RtlControlFlowGraph neg_fp = build_cfg(true, false, true, false);
    AttributeStage0PreEquivMemAliasAndVolatileFlags(&neg_fp, mips1_o2);
    EXPECT_FALSE(crossed_load_has_u(neg_fp, "(reg:SF 46 $f14)")) << neg_fp.FormatSummary();
  }
  {
    RtlControlFlowGraph neg_pre_store = build_cfg(false, true, true, false);
    AttributeStage0PreEquivMemAliasAndVolatileFlags(&neg_pre_store, mips1_o2);
    EXPECT_FALSE(crossed_load_has_u(neg_pre_store, "(reg:SF 46 $f14)"))
        << neg_pre_store.FormatSummary();
  }
  {
    RtlControlFlowGraph neg_indep = build_cfg(false, false, false, true);
    AttributeStage0PreEquivMemAliasAndVolatileFlags(&neg_indep, mips1_o2);
    EXPECT_FALSE(crossed_load_has_u(neg_indep, "(reg:SF 34 $f2)")) << neg_indep.FormatSummary();
  }
}

TEST(SchedStage0AttributionTest,
     CanonicalizePostReloadStripsInheritedCrossBankFpDeadNotesOnlyWithoutSched2) {
  auto build_cfg = [](bool backing_live_after_sub) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.saved_gpr_regnos = {17};
    std::vector<std::string> insns = {
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))",
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 17 s1))",
        "(set (reg:SF 38 $f6) (plus:SF (reg:SF 32 $f0) (reg:SF 34 $f2)))",
        "(set (reg:SF 17 s1) (reg:SF 38 $f6))",
        "(set (reg:SF 36 $f4) (minus:SF (reg:SF 38 $f6) (reg:SF 34 $f2))) "
        "(expr_list:REG_DEAD (reg:SF 38 $f6) (nil))",
    };
    if (backing_live_after_sub) {
      insns.push_back("(set (reg:SF 40 $f8) (reg:SF 17 s1))");
      insns.push_back("(set (reg:SF 32 $f0) (plus:SF (reg:SF 36 $f4) (reg:SF 40 $f8)))");
    }
    cfg.rpo_blocks.push_back(RtlBasicBlock{.id = 0, .instructions = std::move(insns)});
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    return cfg;
  };
  auto has_dead_f6_on_sub = [](const RtlControlFlowGraph& cfg) {
    for (const std::string& insn : cfg.rpo_blocks[0].instructions) {
      if (insn.find("minus:SF") != std::string::npos &&
          insn.find("REG_DEAD (reg:SF 38 $f6)") != std::string::npos) {
        return true;
      }
    }
    return false;
  };

  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};

  RtlControlFlowGraph o1_live = build_cfg(/*backing_live_after_sub=*/true);
  NormalizeStage0PostReloadRegNotes(&o1_live, RunHardRegDataflow(o1_live, &o1_prof), o1_prof,
                                    /*strip_jump2_consumed_deaths=*/false);
  EXPECT_FALSE(has_dead_f6_on_sub(o1_live)) << o1_live.FormatSummary();

  RtlControlFlowGraph o2_live = build_cfg(/*backing_live_after_sub=*/true);
  NormalizeStage0PostReloadRegNotes(&o2_live, RunHardRegDataflow(o2_live, &o2_prof), o2_prof,
                                    /*strip_jump2_consumed_deaths=*/false);
  EXPECT_TRUE(has_dead_f6_on_sub(o2_live)) << o2_live.FormatSummary();

  RtlControlFlowGraph o1_dead = build_cfg(/*backing_live_after_sub=*/false);
  NormalizeStage0PostReloadRegNotes(&o1_dead, RunHardRegDataflow(o1_dead, &o1_prof), o1_prof,
                                    /*strip_jump2_consumed_deaths=*/false);
  EXPECT_TRUE(has_dead_f6_on_sub(o1_dead)) << o1_dead.FormatSummary();
}

TEST(SchedStage0AttributionTest, PreEquivMmioVolatileMemBaseRegsPositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  auto build_mmio_cfg = [](bool clobber_base, bool overlapping_offsets) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    std::vector<std::string> insns = {
        "(set (reg:SI 8 t0) (plus:SI (reg:SI 5 a1) (const_int 1)))",
        "(set (mem:SI (reg:SI 4 a0)) (reg:SI 6 a2))",
        overlapping_offsets ? "(set (mem:SI (reg:SI 4 a0)) (reg:SI 8 t0))"
                            : "(set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 4))) (reg:SI 8 t0))",
        "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 8))))",
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 8 t0) (const_int 2)))",
    };
    if (clobber_base) {
      insns.push_back("(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 4)))");
    }
    cfg.rpo_blocks.push_back(RtlBasicBlock{.id = 0, .instructions = std::move(insns)});
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    return cfg;
  };

  // Positive: unmodified MMIO base `$4` with anti-dependent ALU + two disjoint
  // stores + load + consumer marks all `$4` memory accesses `mem/v`.
  {
    RtlControlFlowGraph pos = build_mmio_cfg(/*clobber_base=*/false, /*overlapping_offsets=*/false);
    AttributeStage0PreEquivMemAliasAndVolatileFlags(&pos, o2_prof);
    const std::string summary = pos.FormatSummary();
    EXPECT_NE(summary.find("(set (mem/v:SI (reg:SI 4 a0)) (reg:SI 6 a2))"), std::string::npos)
        << summary;
    EXPECT_NE(summary.find("(set (mem/v:SI (plus:SI (reg:SI 4 a0) (const_int 4))) (reg:SI 8 t0))"),
              std::string::npos)
        << summary;
    EXPECT_NE(summary.find("(set (reg:SI 8 t0) (mem/v:SI (plus:SI (reg:SI 4 a0) (const_int 8))))"),
              std::string::npos)
        << summary;
  }

  // Negative 1: clobbered base register `$4` must NOT be marked `mem/v`.
  {
    RtlControlFlowGraph neg = build_mmio_cfg(/*clobber_base=*/true, /*overlapping_offsets=*/false);
    AttributeStage0PreEquivMemAliasAndVolatileFlags(&neg, o2_prof);
    EXPECT_EQ(neg.FormatSummary().find("mem/v:"), std::string::npos) << neg.FormatSummary();
  }

  // Negative 2: overlapping store offsets on `$4` do not prove a volatile barrier.
  {
    RtlControlFlowGraph neg = build_mmio_cfg(/*clobber_base=*/false, /*overlapping_offsets=*/true);
    AttributeStage0PreEquivMemAliasAndVolatileFlags(&neg, o2_prof);
    EXPECT_EQ(neg.FormatSummary().find("mem/v:"), std::string::npos) << neg.FormatSummary();
  }

  // Negative 3: multi-cycle FP pipeline ending in 3 disjoint stores to `$4`
  // is `kSched2`-achievable across the complete segment without `mem/v` and
  // must NOT be falsely attributed `mem/v` via mid-block truncation.
  {
    const CompilationProfile o2_wag{.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-Wa,-g"}};
    RtlControlFlowGraph fp_stores;
    fp_stores.pass = RtlPassKind::kDbr;
    fp_stores.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SF 32 $f0) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 20))))",
                "(set (reg:SF 42 $f10) (reg:SF 6 a2))",
                "(set (reg:SF 40 $f8) (mult:SF (reg:SF 42 $f10) (reg:SF 32 $f0)))",
                "(set (reg:SF 32 $f0) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 24))))",
                "(set (reg:SF 42 $f10) (reg:SF 7 a3))",
                "(set (reg:SF 38 $f6) (mult:SF (reg:SF 42 $f10) (reg:SF 32 $f0)))",
                "(set (reg:SF 34 $f2) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 16))))",
                "(set (reg:SF 32 $f0) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 28))))",
                "(set (reg:SF 36 $f4) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 32))))",
                "(set (reg:SF 34 $f2) (mult:SF (reg:SF 34 $f2) (reg:SF 32 $f0)))",
                "(set (reg:SF 40 $f8) (plus:SF (reg:SF 40 $f8) (reg:SF 36 $f4)))",
                "(set (reg:SF 32 $f0) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 36))))",
                "(set (reg:SF 38 $f6) (plus:SF (reg:SF 38 $f6) (reg:SF 32 $f0)))",
                "(set (mem:SF (reg:SI 4 a0)) (reg:SF 40 $f8))",
                "(set (mem:SF (plus:SI (reg:SI 4 a0) (const_int 8))) (reg:SF 34 $f2))",
                "(set (mem:SF (plus:SI (reg:SI 4 a0) (const_int 4))) (reg:SF 38 $f6))",
            },
    });
    fp_stores.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    AttributeStage0PreEquivMemAliasAndVolatileFlags(&fp_stores, o2_wag);
    EXPECT_EQ(fp_stores.FormatSummary().find("mem/v:"), std::string::npos)
        << fp_stores.FormatSummary();
  }

  // Positive 2 (`reorg.c:2916-2918`, `reorg.c:3185-3214`, `sched.c:3293-3310`):
  // when `lw $2, 16($4)` was moved across trailing `(use (reg/i:SI 2 v0))` into
  // either `sideband.epilogue_delay_pattern` OR a `(return)` `SEQUENCE` delay
  // slot, restoring pre-`reorg` order keeps the `lw -> use` `LOG_LINK` so H0
  // is refuted and `$4` is marked `mem/v` across both block insns and the slot.
  for (bool use_return_sequence : {false, true}) {
    RtlControlFlowGraph exit_mmio;
    exit_mmio.pass = RtlPassKind::kDbr;
    std::vector<std::string> insns = {
        "(set (reg:SI 2 v0) (const_int 16711680))",
        "(set (reg:SI 2 v0) (ior:SI (reg:SI 2 v0) (const_int 65535)))",
        "(set (reg:SI 2 v0) (and:SI (reg:SI 5 a1) (reg:SI 2 v0)))",
        "(set (mem:SI (reg:SI 4 a0)) (reg:SI 2 v0))",
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 7 a3) (const_int -1)))",
        "(set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 4))) (reg:SI 6 a2))",
        "(set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 12))) (reg:SI 2 v0))",
        "(use (reg/i:SI 2 v0))",
    };
    if (use_return_sequence) {
      insns.push_back(
          "(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
          "(insn (set (reg/i:SI 2 v0) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 16)))))])");
    } else {
      exit_mmio.sideband.epilogue_delay_pattern =
          "(set (reg/i:SI 2 v0) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 16))))";
    }
    exit_mmio.rpo_blocks.push_back(RtlBasicBlock{.id = 0, .instructions = std::move(insns)});
    exit_mmio.rpo_blocks[0].SyncRtlInsnsFromInstructions();

    AttributeStage0PreEquivMemAliasAndVolatileFlags(&exit_mmio, o2_prof);
    const std::string summary = exit_mmio.FormatSummary();
    EXPECT_NE(summary.find("(set (mem/v:SI (plus:SI (reg:SI 4 a0) (const_int 4))) (reg:SI 6 a2))"),
              std::string::npos)
        << summary;
    EXPECT_NE(summary.find("(set (mem/v:SI (plus:SI (reg:SI 4 a0) (const_int 12))) (reg:SI 2 v0))"),
              std::string::npos)
        << summary;
    if (use_return_sequence) {
      EXPECT_NE(summary.find("(mem/v:SI (plus:SI (reg:SI 4 a0) (const_int 16)))"),
                std::string::npos)
          << summary;
    } else {
      ASSERT_TRUE(exit_mmio.sideband.epilogue_delay_pattern.has_value());
      EXPECT_NE(exit_mmio.sideband.epilogue_delay_pattern->find(
                    "(mem/v:SI (plus:SI (reg:SI 4 a0) (const_int 16)))"),
                std::string::npos)
          << *exit_mmio.sideband.epilogue_delay_pattern;
    }
  }
}

TEST(SchedStage0AttributionTest,
     MaybeInsertStage0DeadLoopCombineUseUsesMachineModelLatencyAtLoopHeader) {
  const CompilationProfile o2_mips2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  const CompilationProfile o1_mips2{.optimize_level = 1,
                                    .c_flags = {"-O1", "-mips2", "-mcpu=r4000"}};

  auto build_cfg = [](bool leading_load, bool is_loop) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(3);
    // Block 0: touches `$2` (`v0`) so an earlier caller reg is globally touched,
    // and defines `$16` (`s0`) live across the loop so a higher reg is multiblock.
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 2 v0) (const_int 0))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 8 t0) (const_int 0))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 4 a0))");

    // Block 1: natural loop header (`has_label = true`, backedge `1 -> 1`).
    // `$3` (`v1`) is defined and consumed purely inside Block 1 while `$2` is free
    // in Block 1 and `$16` is multiblock-live, witnessing a deleted loop combine
    // death on `$3`.
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].has_label = true;
    cfg.rpo_blocks[1].successors = is_loop ? std::vector<size_t>{1, 2} : std::vector<size_t>{2};
    cfg.rpo_blocks[1].AddPatternOnly(
        leading_load ? "(set (reg:SI 8 t0) (mem:SI (reg:SI 16 s0)))"
                     : "(set (reg:SI 8 t0) (plus:SI (reg:SI 16 s0) (const_int 4)))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 5 a1) (const_int 1)))");
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (mem:SI (reg:SI 16 s0)) (plus:SI (reg:SI 8 t0) (reg:SI 3 v1)))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (const_int 4)))");
    if (is_loop) {
      cfg.rpo_blocks[1].AddPatternOnly(
          "(set (pc) (if_then_else (ne:SI (reg:SI 16 s0) (const_int 0)) (label_ref L1) (pc)))");
    }

    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 16 s0))");
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    return cfg;
  };

  // Positive 1 (`combine.c:10831-10846`, `sched.c:1382`): under `-O2`
  // (`RunsSched2`), a leading independent `mem:SI` load (`ResultReadyCost == 2`)
  // outranks the 1-cycle `(use (reg:SI 3 v1))`, placing the USE at index 1.
  {
    RtlControlFlowGraph cfg = build_cfg(/*leading_load=*/true, /*is_loop=*/true);
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_mips2);
    EXPECT_TRUE(MaybeInsertStage0DeadLoopCombineUse(&cfg, df, o2_mips2));
    ASSERT_GE(cfg.rpo_blocks[1].instructions.size(), 2u);
    EXPECT_NE(cfg.rpo_blocks[1].instructions[1].find("(use (reg:SI 3 v1))"), std::string::npos)
        << cfg.FormatSummary();
    EXPECT_NE(cfg.rpo_blocks[1].instructions[1].find("REG_DEAD (reg:SI 3 v1)"), std::string::npos)
        << cfg.FormatSummary();
  }

  // Positive 2: when the leading independent insn is a 1-cycle ALU op
  // (`ResultReadyCost == 1`), the USE is placed at index 0.
  {
    RtlControlFlowGraph cfg = build_cfg(/*leading_load=*/false, /*is_loop=*/true);
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_mips2);
    EXPECT_TRUE(MaybeInsertStage0DeadLoopCombineUse(&cfg, df, o2_mips2));
    EXPECT_NE(cfg.rpo_blocks[1].instructions[0].find("(use (reg:SI 3 v1))"), std::string::npos)
        << cfg.FormatSummary();
  }

  // Positive 3: under `-O1` (`!RunsSched2`), even a leading load keeps the USE at index 0.
  {
    RtlControlFlowGraph cfg = build_cfg(/*leading_load=*/true, /*is_loop=*/true);
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o1_mips2);
    EXPECT_TRUE(MaybeInsertStage0DeadLoopCombineUse(&cfg, df, o1_mips2));
    EXPECT_NE(cfg.rpo_blocks[1].instructions[0].find("(use (reg:SI 3 v1))"), std::string::npos)
        << cfg.FormatSummary();
  }

  // Negative: without a backedge (`is_loop == false`), no USE is inserted.
  {
    RtlControlFlowGraph cfg = build_cfg(/*leading_load=*/true, /*is_loop=*/false);
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_mips2);
    EXPECT_FALSE(MaybeInsertStage0DeadLoopCombineUse(&cfg, df, o2_mips2));
  }
}

TEST(SchedStage0AttributionTest,
     NormalizeStage0PostReloadRegNotesStripsDiEarlyclobberOutputReloadDeadNote) {
  const CompilationProfile o2_mips2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const CompilationProfile o2_mips3{.optimize_level = 2, .c_flags = {"-O2", "-mips3"}};

  auto build_cfg = [](bool plus_imm_same_dst_integrated) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& blk = cfg.rpo_blocks[0];
    blk.id = 0;
    if (plus_imm_same_dst_integrated) {
      // `adddi3_internal_2` (`config/mips/mips.md:482-486`): `"=d,d,d"` has NO
      // earlyclobber when adding an immediate to `a0` into an integrated temp.
      blk.AddPatternOnly(
          "(parallel[ (set (reg/i:DI 8 t0) (plus:DI (reg:DI 4 a0) (const_int 1))) "
          "(clobber (reg:SI 10 t2)) ] )");
    } else {
      // `adddi3_internal_1` (`config/mips/mips.md:407-411`): `"=d,&d"` forces
      // an earlyclobber output reload `(set (reg:DI 4 a0) (reg:DI 8 t0))` after
      // `flow`, so `REG_DEAD (reg:DI 8 t0)` must be stripped.
      blk.AddPatternOnly(
          "(parallel[ (set (reg:DI 8 t0) (plus:DI (reg:DI 4 a0) (reg:DI 6 a2))) "
          "(clobber (reg:SI 10 t2)) ] )");
    }
    blk.AddPatternOnly(
        "(set (reg:DI 4 a0) (reg:DI 8 t0)) (expr_list:REG_DEAD (reg:DI 8 t0) (nil))");
    blk.AddPatternOnly("(set (reg/i:DI 2 v0) (reg:DI 4 a0))");
    blk.AddPatternOnly("(use (reg/i:DI 2 v0))");
    blk.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    return cfg;
  };

  // Positive: under 32-bit `-mips2`, `adddi3_internal_1` output reload strips `REG_DEAD t0`.
  {
    RtlControlFlowGraph cfg = build_cfg(/*plus_imm_same_dst_integrated=*/false);
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_mips2);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_mips2, /*strip_jump2_consumed_deaths=*/false);
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[1].find("REG_DEAD (reg:DI 8 t0)"), std::string::npos)
        << cfg.FormatSummary();
  }

  // Negative 1: `plus_imm_same_dst` with `/i` dest preserves `REG_DEAD t0`.
  {
    RtlControlFlowGraph cfg = build_cfg(/*plus_imm_same_dst_integrated=*/true);
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_mips2);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_mips2, /*strip_jump2_consumed_deaths=*/false);
    EXPECT_NE(cfg.rpo_blocks[0].instructions[1].find("REG_DEAD (reg:DI 8 t0)"), std::string::npos)
        << cfg.FormatSummary();
  }

  // Negative 2: under 64-bit `-mips3` (`gp64 == true`), `DImode` fits in one GPR
  // and does not use the 32-bit `"=&d"` earlyclobber output reload.
  {
    RtlControlFlowGraph cfg = build_cfg(/*plus_imm_same_dst_integrated=*/false);
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_mips3);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_mips3, /*strip_jump2_consumed_deaths=*/false);
    EXPECT_NE(cfg.rpo_blocks[0].instructions[1].find("REG_DEAD (reg:DI 8 t0)"), std::string::npos)
        << cfg.FormatSummary();
  }
}

TEST(SchedStage0AttributionTest, StripStage0Jump2NoopMoveConsumedDeathsRespectsLabelsAndOptLevel) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const CompilationProfile o0_prof{.optimize_level = 0, .c_flags = {"-O0", "-mips2"}};

  auto build_cfg = [](bool label_between) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(2);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 8 t0) (plus:SI (reg:SI 6 a2) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].has_label = label_between;
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 6 a2) (reg:SI 4 a0))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 6 a2)))");
    cfg.rpo_blocks[1].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[1].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    return cfg;
  };

  // Positive (`jump.c:427-465`): same label-free run consumes prior `REG_DEAD a2`.
  {
    RtlControlFlowGraph cfg = build_cfg(/*label_between=*/false);
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    StripStage0Jump2NoopMoveConsumedDeaths(&cfg, df, o2_prof);
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[0].find("REG_DEAD (reg:SI 6 a2)"), std::string::npos)
        << cfg.FormatSummary();
  }

  // Negative 1: a `CODE_LABEL` barrier stops backward death consumption.
  {
    RtlControlFlowGraph cfg = build_cfg(/*label_between=*/true);
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    StripStage0Jump2NoopMoveConsumedDeaths(&cfg, df, o2_prof);
    EXPECT_NE(cfg.rpo_blocks[0].instructions[0].find("REG_DEAD (reg:SI 6 a2)"), std::string::npos)
        << cfg.FormatSummary();
  }

  // Negative 2: `-O0` does not strip notes.
  {
    RtlControlFlowGraph cfg = build_cfg(/*label_between=*/false);
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o0_prof);
    StripStage0Jump2NoopMoveConsumedDeaths(&cfg, df, o0_prof);
    EXPECT_NE(cfg.rpo_blocks[0].instructions[0].find("REG_DEAD (reg:SI 6 a2)"), std::string::npos)
        << cfg.FormatSummary();
  }
}

TEST(SchedStage0AttributionTest,
     SynthesizeStage0PostReloadMemRegEquivNotesSynthesizesAndGuardsClobbers) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  auto build_cfg = [](bool clobber_mem_between) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& blk = cfg.rpo_blocks[0];
    blk.id = 0;
    blk.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (symbol_ref:SI (\"g_val\"))))");
    if (clobber_mem_between) {
      blk.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"g_val\"))) (reg:SI 5 a1))");
    }
    blk.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (const_int 3))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    blk.AddPatternOnly("(use (reg/i:SI 2 v0))");
    blk.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    return cfg;
  };

  // Positive (`local-alloc.c:1049-1055`): unmodified static memory load gets `REG_EQUIV`.
  {
    RtlControlFlowGraph cfg = build_cfg(/*clobber_mem_between=*/false);
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    SynthesizeStage0PostReloadMemRegEquivNotes(&cfg, df, o2_prof);
    EXPECT_NE(
        cfg.rpo_blocks[0].instructions[0].find("REG_EQUIV (mem:SI (symbol_ref:SI (\"g_val\")))"),
        std::string::npos)
        << cfg.FormatSummary();
  }

  // Negative: an intervening store to `"g_val"` invalidates `validate_equiv_mem`.
  {
    RtlControlFlowGraph cfg = build_cfg(/*clobber_mem_between=*/true);
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    SynthesizeStage0PostReloadMemRegEquivNotes(&cfg, df, o2_prof);
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[0].find("REG_EQUIV"), std::string::npos)
        << cfg.FormatSummary();
  }
}

TEST(SchedStage0AttributionTest, PreEquivPrologueHoistedTemp2Reg13SmallFrameVsLargeFrame) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  // Positive (small frame, `config/mips/mips.c:4639-4676`): `$13` (`t5`) is NOT
  // derived from `$sp` in the prologue; a load through `$13` hoisted ahead of a
  // prologue save store MUST be attributed `mem/u`.
  {
    RtlControlFlowGraph small_frame;
    small_frame.pass = RtlPassKind::kDbr;
    small_frame.sideband.frame_size_bytes = 32;
    small_frame.sideband.saved_gpr_regnos = {31};
    small_frame.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))",
                "(set (reg:SI 13 t5) (reg:SI 4 a0))",
                "(set (reg:SI 8 t0) (mem:SI (reg:SI 13 t5)))",
                "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 31 ra))",
                "(set (reg:SI 2 v0) (plus:SI (reg:SI 8 t0) (const_int 1)))",
            },
    });
    small_frame.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    AttributeStage0PreEquivMemAliasAndVolatileFlags(&small_frame, o2_prof);
    EXPECT_NE(small_frame.FormatSummary().find("(set (reg:SI 8 t0) (mem/u:SI (reg:SI 13 t5)))"),
              std::string::npos)
        << small_frame.FormatSummary();
  }

  // Negative (large-frame `$sp`-derived `$13` per `config/mips/mips.c:4639-4676`):
  // when the prologue computes `$13 = $sp + const`, `$13` is a stack-derived
  // frame pointer and a load through `$13` ahead of a prologue save MUST NOT be
  // attributed `mem/u`.
  {
    RtlControlFlowGraph large_frame;
    large_frame.pass = RtlPassKind::kDbr;
    large_frame.sideband.frame_size_bytes = 40960;
    large_frame.sideband.saved_gpr_regnos = {31};
    large_frame.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -40960)))",
                "(set (reg:SI 13 t5) (const_int 32768))",
                "(set (reg:SI 13 t5) (plus:SI (reg:SI 13 t5) (reg:SI 29 sp)))",
                "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 13 t5) (const_int 16))))",
                "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 31 ra))",
                "(set (reg:SI 2 v0) (plus:SI (reg:SI 8 t0) (const_int 1)))",
            },
    });
    large_frame.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    AttributeStage0PreEquivMemAliasAndVolatileFlags(&large_frame, o2_prof);
    EXPECT_EQ(large_frame.FormatSummary().find("mem/u:"), std::string::npos)
        << large_frame.FormatSummary();
  }
}

TEST(SchedStage0AttributionTest,
     HasStage0DeletedSharedReturnMoveWitnessSingleWebCallLiveConflictAndBridge) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  // 1. Single-web Stage 0 `kDbr` diamond (including a `SEQUENCE` delay slot in
  //    B1 and `(return)` in B3): `$3` (`v1`) skips free `$2` (`v0`) ONLY when
  //    it crosses no call and does not conflict with a live `$2`
  //    (`global.c:781-883, 951-975`).
  auto build_single_web = [](bool cross_call, bool conflict_v0_live) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = !cross_call;
    cfg.rpo_blocks.resize(4);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {2, 1};
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 3 v1) (mem:SI (reg:SI 4 a0)))");
    if (cross_call) {
      cfg.rpo_blocks[0].AddPatternOnly(
          "(parallel[ (call (mem:SI (symbol_ref:SI (\"helper\"))) (const_int 16)) "
          "(clobber (reg:SI 31 ra)) ] )");
    }
    if (conflict_v0_live) {
      cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 2 v0) (const_int 7))");
    }
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) (label_ref L1) (pc)))");

    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].successors = {3};
    cfg.rpo_blocks[1].AddPatternOnly(
        conflict_v0_live ? "(sequence [(jump_insn (set (pc) (label_ref L2))) "
                           "(insn (set (reg:SI 2 v0) (plus:SI (reg:SI 3 v1) (reg:SI 2 v0))))])"
                         : "(sequence [(jump_insn (set (pc) (label_ref L2))) "
                           "(insn (set (reg:SI 2 v0) (plus:SI (reg:SI 3 v1) (const_int 2))))])");

    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].predecessors = {0};
    cfg.rpo_blocks[2].successors = {3};
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 3 v1) (reg:SI 5 a1)))");

    cfg.rpo_blocks[3].id = 3;
    cfg.rpo_blocks[3].has_label = true;
    cfg.rpo_blocks[3].predecessors = {1, 2};
    cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[3].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    return cfg;
  };

  EXPECT_TRUE(HasStage0DeletedSharedReturnMoveWitness(
      build_single_web(/*cross_call=*/false, /*conflict_v0_live=*/false), o2_prof, 2,
      RtlMachineMode::kSi));
  EXPECT_FALSE(HasStage0DeletedSharedReturnMoveWitness(
      build_single_web(/*cross_call=*/true, /*conflict_v0_live=*/false), o2_prof, 2,
      RtlMachineMode::kSi));
  EXPECT_FALSE(HasStage0DeletedSharedReturnMoveWitness(
      build_single_web(/*cross_call=*/false, /*conflict_v0_live=*/true), o2_prof, 2,
      RtlMachineMode::kSi));

  // 2. Two-hop preference bridge (`p0 -> p_ret -> p1`) in a Stage 0 `kDbr` CFG
  //    with `SEQUENCE` delay slots: positive when observed `(p0=$3, p1=$6)` can
  //    only be explained by the shared return pseudo bridging `$6 a2` into `p1`,
  //    and negative for the natural `(p0=$6, p1=$3)` allocation.
  auto build_bridge_cfg = [](bool swapped_obs_regs) {
    const std::string r0 = swapped_obs_regs ? "(reg:SI 3 v1)" : "(reg:SI 6 a2)";
    const std::string r1 = swapped_obs_regs ? "(reg:SI 6 a2)" : "(reg:SI 3 v1)";
    const int hr0 = swapped_obs_regs ? 3 : 6;
    const int hr1 = swapped_obs_regs ? 6 : 3;
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 6, 29, 31}},     {1, {4, 5, hr0, 29, 31}}, {2, {4, 5, hr0, 29, 31}},
        {3, {5, hr0, hr1, 29, 31}}, {4, {hr0, hr1, 29, 31}},  {5, {hr1, 29, 31}},
        {6, {2, 29, 31}},
    };
    cfg.rpo_blocks.resize(7);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {2, 1};
    cfg.rpo_blocks[0].AddPatternOnly("(set " + r0 +
                                     " (reg:SI 6 a2)) (expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 2 v0) (ltu:SI (reg:SI 4 a0) (const_int 2)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 2 v0) (const_int 0)) (label_ref L1) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].successors = {3};
    cfg.rpo_blocks[1].AddPatternOnly("(set " + r1 + " (plus:SI " + r0 + " (const_int 10)))");
    cfg.rpo_blocks[1].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (label_ref L2))) (insn (set " + r1 + " (xor:SI " + r1 +
        " (const_int 5))))])");
    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].predecessors = {0};
    cfg.rpo_blocks[2].successors = {3};
    cfg.rpo_blocks[2].AddPatternOnly("(set " + r1 + " (plus:SI " + r0 + " (const_int -7)))");
    cfg.rpo_blocks[2].AddPatternOnly("(set " + r1 + " (xor:SI " + r1 + " (const_int 3)))");
    cfg.rpo_blocks[3].id = 3;
    cfg.rpo_blocks[3].has_label = true;
    cfg.rpo_blocks[3].predecessors = {1, 2};
    cfg.rpo_blocks[3].successors = {5, 4};
    cfg.rpo_blocks[3].AddPatternOnly("(set (reg:SI 2 v0) (ltu:SI (reg:SI 5 a1) (const_int 2)))");
    cfg.rpo_blocks[3].AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 2 v0) (const_int 0)) (label_ref L4) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    cfg.rpo_blocks[4].id = 4;
    cfg.rpo_blocks[4].predecessors = {3};
    cfg.rpo_blocks[4].successors = {6};
    cfg.rpo_blocks[4].AddPatternOnly("(set (reg:SI 2 v0) (ashift:SI " + r1 +
                                     " (const_int 1))) (expr_list:REG_DEAD " + r1 + " (nil))");
    cfg.rpo_blocks[4].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (label_ref L5))) "
        "(insn (set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) " +
        r0 + ")) (expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD " + r0 + " (nil))))])");
    cfg.rpo_blocks[5].id = 5;
    cfg.rpo_blocks[5].has_label = true;
    cfg.rpo_blocks[5].predecessors = {3};
    cfg.rpo_blocks[5].successors = {6};
    cfg.rpo_blocks[5].AddPatternOnly("(set (reg:SI 2 v0) (and:SI " + r1 +
                                     " (const_int 4095))) (expr_list:REG_DEAD " + r1 + " (nil))");
    cfg.rpo_blocks[6].id = 6;
    cfg.rpo_blocks[6].has_label = true;
    cfg.rpo_blocks[6].predecessors = {4, 5};
    cfg.rpo_blocks[6].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[6].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    return cfg;
  };

  EXPECT_TRUE(HasStage0DeletedSharedReturnMoveWitness(build_bridge_cfg(/*swapped_obs_regs=*/true),
                                                      o2_prof, 2, RtlMachineMode::kSi));
  EXPECT_FALSE(HasStage0DeletedSharedReturnMoveWitness(build_bridge_cfg(/*swapped_obs_regs=*/false),
                                                       o2_prof, 2, RtlMachineMode::kSi));
}

TEST(SchedStage0AttributionTest,
     MemEquivLargeFrameUnusedCalleeSavedAndBareOffsetZeroEscapePositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  // 1. Large-frame leaf function (`ori $12,$0,33016; subu $sp,$sp,$12`) with
  //    top-of-frame `DFmode` local at `33008($sp)`:
  //    - Positive: when `$f20..$f30` are unused (`global.c:917-988`), `33008($sp)`
  //      cannot be a reload spill slot and receives `REG_EQUIV`.
  //    - Negative A: when all `$f20..$f30` are used, `33008($sp)` remains a spill
  //      candidate and `REG_EQUIV` is suppressed.
  //    - Negative B: when `_setjmp` is called (`calls.c:855-888`), `33008($sp)`
  //      remains a spill candidate even with `$f20..$f30` unused.
  auto build_large_df_cfg = [](bool exhaust_saved_fprs, bool call_setjmp) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = !call_setjmp;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.outgoing_args_size = call_setjmp ? 16 : 0;
    cfg.sideband.frame_size_bytes = 33016;
    if (exhaust_saved_fprs) {
      cfg.sideband.saved_fpr_regnos = {52, 54, 56, 58, 60, 62};
    }
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 12 t4) (ior:SI (reg:SI 0 $0) (const_int 33016)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (reg:SI 12 t4)))");
    // Invalidate lower offset `33000($sp)` (`SImode` at `slot_base + 0`).
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 33000))) (reg:SI 4 a0))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 33008))) (reg:DF 44 $f12))");
    if (call_setjmp) {
      cfg.rpo_blocks[0].AddPatternOnly(
          "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"_setjmp\"))) "
          "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    }
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:DF 34 $f2) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 33008))))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 34 $f2) (reg:DF 46 $f14))) "
        "(expr_list:REG_DEAD (reg:DF 34 $f2) (nil))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:DF 32 $f0))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 12 t4) (ior:SI (reg:SI 0 $0) (const_int 33016)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (reg:SI 12 t4)))");
    cfg.rpo_blocks[0].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    return cfg;
  };

  auto run_stage0_equiv = [&](RtlControlFlowGraph* cfg) {
    const HardRegDataflowResult df = RunHardRegDataflow(*cfg, &o2_prof);
    SynthesizeStage0PostReloadMemRegEquivNotes(cfg, df, o2_prof);
  };

  {
    RtlControlFlowGraph pos = build_large_df_cfg(/*exhaust_saved_fprs=*/false,
                                                 /*call_setjmp=*/false);
    run_stage0_equiv(&pos);
    EXPECT_NE(pos.FormatSummary().find(
                  "(expr_list:REG_EQUIV (mem:DF (plus:SI (reg:SI 29 sp) (const_int 33008)))"),
              std::string::npos)
        << pos.FormatSummary();
  }
  {
    RtlControlFlowGraph neg_exhausted = build_large_df_cfg(/*exhaust_saved_fprs=*/true,
                                                           /*call_setjmp=*/false);
    run_stage0_equiv(&neg_exhausted);
    EXPECT_EQ(neg_exhausted.FormatSummary().find("REG_EQUIV"), std::string::npos)
        << neg_exhausted.FormatSummary();
  }
  {
    RtlControlFlowGraph neg_setjmp = build_large_df_cfg(/*exhaust_saved_fprs=*/false,
                                                        /*call_setjmp=*/true);
    run_stage0_equiv(&neg_setjmp);
    EXPECT_EQ(neg_setjmp.FormatSummary().find("REG_EQUIV"), std::string::npos)
        << neg_setjmp.FormatSummary();
  }

  // 2. Bare offset-0 `$fp` escape in a leaf `$fp`-frame (`starting_frame_offset == 0`)
  //    plus a load-only upper slot (`has_load && !has_store` in escaped aggregate):
  //    gets `REG_EQUIV` even when all callee-saved GPRs are saved.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -40)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 31 ra))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:SI 30 $fp))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 30 $fp) (reg:SI 29 sp))");
    // Bare `$fp` escape at offset 0 -> `min_escaped_slot = 0`.
    cfg.rpo_blocks[0].AddPatternOnly("(set (mem:SI (reg:SI 4 a0)) (reg:SI 30 $fp))");
    // Load-only read of upper array slot `28($fp)` (`24 + 4`): invalidated as a spill!
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 3 v1) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 28))))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 3 v1) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 29 sp) (reg:SI 30 $fp))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 30 $fp) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 40)))");
    cfg.rpo_blocks[0].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    run_stage0_equiv(&cfg);
    EXPECT_NE(cfg.FormatSummary().find(
                  "(expr_list:REG_EQUIV (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 28)))"),
              std::string::npos)
        << cfg.FormatSummary();
  }
}

TEST(SchedStage0AttributionTest,
     AttributeSched2ErasedMemAliasFlagsHandlesAnnulledTailBranchSequence) {
  const CompilationProfile o2_prof{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"},
  };

  auto build_cfg = [](bool hoist_load_before_save) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 36064;
    cfg.sideband.saved_fpr_regnos = {54};
    cfg.rpo_blocks.resize(3);

    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {2, 1};
    b0.AddPatternOnly("(set (reg:SI 12 t4) (ior:SI (reg:SI 0 $0) (const_int 36064)))");
    if (hoist_load_before_save) {
      b0.AddPatternOnly("(set (reg:DF 44 $f12) (mem:DF (plus:SI (reg:SI 4 a0) (const_int 16))))");
    }
    b0.AddPatternOnly("(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (reg:SI 12 t4)))");
    b0.AddPatternOnly(
        "(set (reg:SI 13 t5) (plus:SI (reg:SI 12 t4) (reg:SI 29 sp))) "
        "(expr_list:REG_DEAD (reg:SI 12 t4) (nil))");
    b0.AddPatternOnly(
        "(set (mem:DF (plus:SI (reg:SI 13 t5) (const_int -40))) (reg:DF 54 $f22)) "
        "(expr_list:REG_DEAD (reg:SI 13 t5) (nil))");
    if (!hoist_load_before_save) {
      b0.AddPatternOnly("(set (reg:DF 44 $f12) (mem:DF (plus:SI (reg:SI 4 a0) (const_int 16))))");
    }
    b0.AddPatternOnly("(set (reg:DF 54 $f22) (mem:DF (plus:SI (reg:SI 4 a0) (const_int 48))))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (lt:SI (reg:SI 5 a1) (const_int 4501)))");
    // Annulled `beql` tail `SEQUENCE` (`reorg.c:3097-3180`): slot writes `$a1`
    // only on the taken edge (`L0` -> B2).
    b0.AddPatternOnly(
        "(sequence [(jump_insn/u/s (set (pc) (if_then_else (eq:SI (reg:SI 2 v0) (const_int 0)) "
        "(label_ref L0) (pc))) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))) "
        "(insn/s (set (reg:SI 5 a1) (const_int 4500)))])");

    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.AddPatternOnly("(set (reg:SI 5 a1) (const_int 4500))");

    auto& b2 = cfg.rpo_blocks[2];
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0, 1};
    b2.AddPatternOnly(
        "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 44 $f12) (reg:DF 54 $f22))) "
        "(expr_list:REG_DEAD (reg:DF 44 $f12) (expr_list:REG_DEAD (reg:DF 54 $f22) (nil)))");
    b2.AddPatternOnly("(use (reg/i:DF 32 $f0))");
    b2.AddPatternOnly("(set (reg:SI 12 t4) (ior:SI (reg:SI 0 $0) (const_int 36064)))");
    b2.AddPatternOnly(
        "(set (reg:SI 13 t5) (plus:SI (reg:SI 12 t4) (reg:SI 29 sp))) "
        "(expr_list:REG_DEAD (reg:SI 12 t4) (nil))");
    b2.AddPatternOnly(
        "(set (reg:DF 54 $f22) (mem:DF (plus:SI (reg:SI 13 t5) (const_int -40)))) "
        "(expr_list:REG_DEAD (reg:SI 13 t5) (nil))");
    b2.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (reg:SI 12 t4)))");
    b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    return cfg;
  };

  // Positive: after Stage 1 unpacks the annulled `beql` `kSequence`, Stage 2
  // `ApplyStage2MemAliasChoices` offers an alternative attributing `/u` onto
  // the hoisted load `l.d $f12, 16($4)` ahead of `subu $sp; addu $13; s.d $f22, -40($13)`.
  {
    RtlControlFlowGraph pos =
        InvertPass01DbrSchedule(build_cfg(/*hoist_load_before_save=*/true), o2_prof);
    std::vector<ChoicePoint> choices;
    ApplyStage2MemAliasChoices(&pos, o2_prof, {}, &choices);
    ASSERT_EQ(choices.size(), 1u);
    bool saw_u_on_hoisted_load = false;
    for (size_t alt = 1; alt < choices[0].num_alternatives; ++alt) {
      RtlControlFlowGraph alt_cfg = pos;
      StageAssignments asgn;
      asgn[choices[0].choice_id] = alt;
      if (ApplyStage2MemAliasChoices(&alt_cfg, o2_prof, asgn, nullptr) &&
          alt_cfg.rpo_blocks[0].instructions[1].find("/u:DF") != std::string::npos) {
        saw_u_on_hoisted_load = true;
      }
    }
    EXPECT_TRUE(saw_u_on_hoisted_load);
  }

  // Negative: when `l.d $f12, 16($4)` remains after the prologue save (no `/u`
  // needed on `alt = 0`), default `alt = 0` must NOT attach `/u`.
  {
    RtlControlFlowGraph neg =
        InvertPass01DbrSchedule(build_cfg(/*hoist_load_before_save=*/false), o2_prof);
    EXPECT_FALSE(ApplyStage2MemAliasChoices(&neg, o2_prof, {}, nullptr));
    EXPECT_EQ(neg.rpo_blocks[0].instructions[4].find("/u"), std::string::npos)
        << neg.rpo_blocks[0].instructions[4];
  }
}

TEST(SchedStage0AttributionTest, SynthesizeMemRegEquivRejectsReloadSpillStoreAsUniqueDeath) {
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};

  auto build_cfg = [](bool spill_to_frame_slot) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.frame_pointer_needed = false;
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& blk = cfg.rpo_blocks[0];
    blk.id = 0;
    blk.AddPatternOnly("(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (const_int 64)))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 31 ra))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))) (reg:SI 30 $fp))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))) (reg:SI 23 s7))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 22 s6))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 21 s5))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:SI 20 s4))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 19 s3))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:SI 18 s2))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 17 s1))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 16 s0))");
    // Target load (`idx == 11`):
    blk.AddPatternOnly("(set (reg:SI 3 v1) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 36))))");
    if (spill_to_frame_slot) {
      // Reload output spill store (`IsPostUeqFrameStep`, emitted without `REG_DEAD`),
      // with all callee-saved GPRs (`$s0..$s7`, `$fp`) live across a call so
      // `ComputeStage0MemEquivLayout` classifies `sp+16` as a genuine spill slot,
      // plus a later `(set $v1 $a1)` copy that would trigger
      // `HasLaterJump2ConsumingRegMove` if frame-spill steps were not excluded.
      blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 3 v1))");
      blk.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (reg:SI 4 a0)))");
      blk.AddPatternOnly("(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 4))))");
      blk.AddPatternOnly("(set (reg:SI 18 s2) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 8))))");
      blk.AddPatternOnly("(set (reg:SI 19 s3) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 12))))");
      blk.AddPatternOnly("(set (reg:SI 20 s4) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 16))))");
      blk.AddPatternOnly("(set (reg:SI 21 s5) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 20))))");
      blk.AddPatternOnly("(set (reg:SI 22 s6) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 24))))");
      blk.AddPatternOnly("(set (reg:SI 23 s7) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 28))))");
      blk.AddPatternOnly("(set (reg:SI 30 $fp) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 32))))");
      blk.AddPatternOnly("(set (reg:SI 3 v1) (reg:SI 5 a1))");
      blk.AddPatternOnly(
          "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"helper\"))) "
          "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
      blk.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 17 s1)))");
      blk.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 18 s2)))");
      blk.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 19 s3)))");
      blk.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 20 s4)))");
      blk.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 21 s5)))");
      blk.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 22 s6)))");
      blk.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 23 s7)))");
      blk.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 30 $fp)))");
      blk.AddPatternOnly("(set (reg:SI 3 v1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
      blk.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 3 v1)))");
    } else {
      // Genuine non-frame consumer with explicit `REG_DEAD (reg:SI 3 v1)`:
      blk.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 3 v1) (const_int 1))) "
          "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
    }
    blk.AddPatternOnly("(use (reg/i:SI 2 v0))");
    blk.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))))");
    blk.AddPatternOnly("(set (reg:SI 30 $fp) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))))");
    blk.AddPatternOnly("(set (reg:SI 23 s7) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))))");
    blk.AddPatternOnly("(set (reg:SI 22 s6) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))))");
    blk.AddPatternOnly("(set (reg:SI 21 s5) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))");
    blk.AddPatternOnly("(set (reg:SI 20 s4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))))");
    blk.AddPatternOnly("(set (reg:SI 19 s3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    blk.AddPatternOnly("(set (reg:SI 18 s2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))))");
    blk.AddPatternOnly("(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    blk.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))");
    blk.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 64)))");
    blk.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    return cfg;
  };

  // Negative (`reload1.c:658-675`, `local-alloc.c:580, 1051-1055`): a load whose
  // hard register flows directly into a reload spill store (`sp+16`) must NOT
  // get `REG_EQUIV (MEM)` even when a later `(set $v1 $a1)` copy exists.
  {
    RtlControlFlowGraph neg = build_cfg(/*spill_to_frame_slot=*/true);
    const HardRegDataflowResult df = RunHardRegDataflow(neg, &o1_prof);
    SynthesizeStage0PostReloadMemRegEquivNotes(&neg, df, o1_prof);
    EXPECT_EQ(neg.rpo_blocks[0].instructions[11].find("REG_EQUIV"), std::string::npos)
        << neg.rpo_blocks[0].instructions[11];
  }

  // Positive contrast: when `$v1` dies at a genuine non-frame consumer, Rule B
  // attaches `REG_EQUIV (mem:SI (plus:SI (reg:SI 4 a0) (const_int 36)))`.
  {
    RtlControlFlowGraph pos = build_cfg(/*spill_to_frame_slot=*/false);
    const HardRegDataflowResult df = RunHardRegDataflow(pos, &o1_prof);
    SynthesizeStage0PostReloadMemRegEquivNotes(&pos, df, o1_prof);
    EXPECT_NE(pos.rpo_blocks[0].instructions[11].find(
                  "REG_EQUIV (mem:SI (plus:SI (reg:SI 4 a0) (const_int 36)))"),
              std::string::npos)
        << pos.rpo_blocks[0].instructions[11];
  }
}

TEST(SchedStage0AttributionTest,
     AttributeSunkOutputReloadCrossedUnchangingLoadsMarksSiblingSpilledLoad) {
  // Mirrors `reload1.c:6389-6400` + `sched.c:834-863` (`true_dependence` /
  // `anti_dependence`): when `sched2` interleaves sibling load `k` (`prod < k < s`)
  // before sunk output-reload spill store `s` (`prod -> s`) and `k` itself feeds
  // a later read-back spill store `s2 > s`, `k` must carry `MEM_UNCHANGING_P` (`/u`).
  // When `k`'s result does not feed a later read-back spill store, `k` stays non-`/u`.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto build_cfg = [](bool sibling_has_spill_store) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& blk = cfg.rpo_blocks[0];
    blk.id = 0;
    blk.AddPatternOnly("(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (const_int 64)))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 31 ra))");
    // `prod` (idx 2): non-stack load into `$t1` (9)
    blk.AddPatternOnly("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 36))))");
    // `k` (idx 3): sibling non-stack load into `$t0` (8) interleaved before `s`
    blk.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 40))))");
    // `s` (idx 4): sunk output-reload spill store of `$t1` -> `[sp+36]`
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 9 t1))");
    if (sibling_has_spill_store) {
      // `s2` (idx 5): sibling's own read-back spill store `[sp+44]`
      blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 8 t0))");
      blk.AddPatternOnly("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
      blk.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))");
    } else {
      blk.AddPatternOnly("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    }
    blk.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 9 t1) (reg:SI 8 t0)))");
    blk.AddPatternOnly("(use (reg/i:SI 2 v0))");
    blk.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))))");
    blk.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 64)))");
    blk.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    return cfg;
  };
  {
    RtlControlFlowGraph pos = build_cfg(/*sibling_has_spill_store=*/true);
    AttributeStage0PreEquivMemAliasAndVolatileFlags(&pos, o2_prof);
    EXPECT_NE(pos.rpo_blocks[0].instructions[3].find("(mem/u:SI"), std::string::npos)
        << pos.rpo_blocks[0].instructions[3];
  }
  {
    RtlControlFlowGraph neg = build_cfg(/*sibling_has_spill_store=*/false);
    AttributeStage0PreEquivMemAliasAndVolatileFlags(&neg, o2_prof);
    EXPECT_EQ(neg.rpo_blocks[0].instructions[3].find("(mem/u:SI"), std::string::npos)
        << neg.rpo_blocks[0].instructions[3];
  }
}

TEST(SchedStage0AttributionTest,
     NormalizeStage0SpillNotesHandlesForwardAndHoistedInheritedCopyReloads) {
  // Mirrors `reload1.c:5276-5356, 5733-5751` (`choose_reload_regs` /
  // `find_equiv_reg` + `emit_reload_insns`):
  // 1. Forward (`-O1`): moves `(REG_DEAD a0)` back from inherited copy
  //    `(set v1 a0) (REG_DEAD a0)` onto spill store `(set [sp+20] a0)` and
  //    strips `(REG_DEAD v1)` from its consumer when `v1` is a proven spill
  //    load reg and `[sp+20]` remains live.
  // 2. Backward (`-O2` `sched2`-hoisted): strips `(REG_DEAD t0)` from the
  //    consumer of hoisted `(set t0 a0)` preceding `(set [sp+20] a0) (REG_DEAD a0)`.
  // 3. Negative: when the copy destination is NOT a proven spill load reg in
  //    the block, notes are left untouched.
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  // Positive 1 (forward -O1) & Negative (non-spill copy destination):
  for (bool dst_is_proven_spill_reg : {true, false}) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& blk = cfg.rpo_blocks[0];
    blk.id = 0;
    blk.AddPatternOnly("(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (const_int 64)))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 31 ra))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))) (reg:SI 30 $fp))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))) (reg:SI 23 s7))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 22 s6))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 21 s5))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:SI 20 s4))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 19 s3))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:SI 18 s2))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 17 s1))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 16 s0))");
    // idx 11: spill store `[sp+20] = a0` (missing `REG_DEAD a0` initially)
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 4 a0))");
    const std::string copy_dst = dst_is_proven_spill_reg ? "(reg:SI 3 v1)" : "(reg:SI 10 t2)";
    // idx 12: inherited copy with `REG_DEAD a0`
    blk.AddPatternOnly("(set " + copy_dst +
                       " (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    // idx 13: consumer killing `copy_dst` while `[sp+20]` is still live across call
    blk.AddPatternOnly("(parallel[ (set (mem:BLK " + copy_dst +
                       ") (mem:BLK (reg:SI 5 a1))) (clobber (reg:SI 2 v0)) "
                       "(clobber (reg:SI 8 t0)) (clobber (reg:SI 4 a0)) "
                       "(clobber (reg:SI 6 a2)) (use (const_int 17)) (use (const_int 1)) "
                       "(use (const_int 0)) ] ) (expr_list:REG_DEAD " +
                       copy_dst + " (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))");
    blk.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Touch\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    // read-back spill load of `[sp+20]` into `$v1` (proves `[sp+20]` & `$v1`)
    blk.AddPatternOnly("(set (reg:SI 3 v1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    blk.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (mem:SI (reg:SI 3 v1))) "
        "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
    blk.AddPatternOnly("(use (reg/i:SI 2 v0))");
    blk.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))))");
    blk.AddPatternOnly("(set (reg:SI 30 $fp) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))))");
    blk.AddPatternOnly("(set (reg:SI 23 s7) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))))");
    blk.AddPatternOnly("(set (reg:SI 22 s6) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))))");
    blk.AddPatternOnly("(set (reg:SI 21 s5) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))");
    blk.AddPatternOnly("(set (reg:SI 20 s4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))))");
    blk.AddPatternOnly("(set (reg:SI 19 s3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    blk.AddPatternOnly("(set (reg:SI 18 s2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))))");
    blk.AddPatternOnly("(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    blk.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))");
    blk.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 64)))");
    blk.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o1_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o1_prof, /*strip_jump2_consumed_deaths=*/false);
    if (dst_is_proven_spill_reg) {
      EXPECT_NE(blk.instructions[11].find("REG_DEAD (reg:SI 4 a0)"), std::string::npos)
          << blk.instructions[11];
      EXPECT_EQ(blk.instructions[12].find("REG_DEAD (reg:SI 4 a0)"), std::string::npos)
          << blk.instructions[12];
      EXPECT_EQ(blk.instructions[13].find("REG_DEAD (reg:SI 3 v1)"), std::string::npos)
          << blk.instructions[13];
    } else {
      EXPECT_EQ(blk.instructions[11].find("REG_DEAD (reg:SI 4 a0)"), std::string::npos)
          << blk.instructions[11];
      EXPECT_NE(blk.instructions[12].find("REG_DEAD (reg:SI 4 a0)"), std::string::npos)
          << blk.instructions[12];
      EXPECT_NE(blk.instructions[13].find("REG_DEAD (reg:SI 10 t2)"), std::string::npos)
          << blk.instructions[13];
    }
  }

  // Positive 2 (backward -O2 `sched2`-hoisted inherited copy):
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& blk = cfg.rpo_blocks[0];
    blk.id = 0;
    blk.AddPatternOnly("(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (const_int 64)))");
    // idx 1: `sched2`-hoisted inherited copy before prologue saves & spill store
    blk.AddPatternOnly("(set (reg:SI 8 t0) (reg:SI 4 a0))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 31 ra))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))) (reg:SI 30 $fp))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))) (reg:SI 23 s7))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 22 s6))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 21 s5))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:SI 20 s4))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 19 s3))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:SI 18 s2))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 17 s1))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 16 s0))");
    // idx 12: spill store carrying `REG_DEAD a0`
    blk.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 4 a0)) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    // idx 13: consumer carrying spurious `(REG_DEAD t0)` while `[sp+20]` is still live across call
    blk.AddPatternOnly(
        "(parallel[ (set (mem:BLK (reg:SI 8 t0)) (mem:BLK (reg:SI 5 a1))) "
        "(clobber (reg:SI 3 v1)) (clobber (reg:SI 4 a0)) (clobber (reg:SI 6 a2)) "
        "(clobber (reg:SI 9 t1)) (use (const_int 17)) (use (const_int 1)) (use (const_int 0)) ] ) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))");
    blk.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Touch\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    // read-back spill load proving `[sp+20]` and `$t0`
    blk.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    blk.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (mem:SI (reg:SI 8 t0))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    blk.AddPatternOnly("(use (reg/i:SI 2 v0))");
    blk.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))))");
    blk.AddPatternOnly("(set (reg:SI 30 $fp) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))))");
    blk.AddPatternOnly("(set (reg:SI 23 s7) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))))");
    blk.AddPatternOnly("(set (reg:SI 22 s6) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))))");
    blk.AddPatternOnly("(set (reg:SI 21 s5) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))");
    blk.AddPatternOnly("(set (reg:SI 20 s4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))))");
    blk.AddPatternOnly("(set (reg:SI 19 s3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    blk.AddPatternOnly("(set (reg:SI 18 s2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))))");
    blk.AddPatternOnly("(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    blk.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))");
    blk.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 64)))");
    blk.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    EXPECT_EQ(blk.instructions[13].find("REG_DEAD (reg:SI 8 t0)"), std::string::npos)
        << blk.instructions[13];
  }
}

TEST(SchedStage0AttributionTest, SynthesizeStage0MemRegEquivRejectsSpilledAddressBaseDeadAtLoad) {
  // Mirrors `local-alloc.c:594-599` (`validate_equiv_mem`) + `reload1.c:658, 5641`:
  // when a load `(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 8 t0) (const_int 16))))`
  // carries `(REG_DEAD (mem:SI [sp+28]))` and `$t0` was reloaded from `[sp+28]`,
  // the pre-reload address pseudo died at the load itself, so `validate_equiv_mem`
  // rejects `REG_EQUIV`. Without that spilled-base `REG_DEAD`, `REG_EQUIV` attaches.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  for (bool include_spilled_base_dead : {true, false}) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& blk = cfg.rpo_blocks[0];
    blk.id = 0;
    blk.AddPatternOnly("(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (const_int 64)))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 31 ra))");
    blk.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    // idx 3: target load using `$t0`
    if (include_spilled_base_dead) {
      blk.AddPatternOnly(
          "(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 8 t0) (const_int 16)))) "
          "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (nil))");
    } else {
      blk.AddPatternOnly("(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 8 t0) (const_int 16))))");
    }
    blk.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 2 v0))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    blk.AddPatternOnly("(use (reg/i:SI 2 v0))");
    blk.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))))");
    blk.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 64)))");
    blk.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    SynthesizeStage0PostReloadMemRegEquivNotes(&cfg, df, o2_prof);
    if (include_spilled_base_dead) {
      EXPECT_EQ(blk.instructions[3].find("REG_EQUIV"), std::string::npos) << blk.instructions[3];
    } else {
      EXPECT_NE(blk.instructions[3].find("REG_EQUIV"), std::string::npos) << blk.instructions[3];
    }
  }
}

TEST(SchedStage0AttributionTest, DelaySlotRmwRejectsLocalOutTailDeadWhenAnotherPredLiveOut) {
  // Mirrors `reorg.c:3607-3620` and `flow.c:2506`:
  // when an annulled delay-slot RMW (`slot_in_struct == true`, `/s` on `insn`)
  // updates `$t0` on entry to `B2` and another predecessor (`B0`) also delivers
  // `$t0` live into `B2`, `$t0` at `B2` is a multi-pred join value and `B1`'s
  // delay-slot RMW must NOT receive synthetic `(REG_DEAD (reg:SI 8 t0))`
  // (positive guard). Without that second live predecessor (negative contrast),
  // `B2` is a dedicated local tail of `B1` and `(REG_DEAD (reg:SI 8 t0))` attaches.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_case = [&](bool second_pred_delivers_t0) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(4);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors =
        second_pred_delivers_t0 ? std::vector<size_t>{3, 1} : std::vector<size_t>{1};
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    if (second_pred_delivers_t0) {
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) (label_ref L3) (pc)))");
    }
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].successors = {3, 2};
    cfg.rpo_blocks[1].AddPatternOnly(
        "(sequence[ "
        "(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 6 a2) (const_int 0)) "
        "(label_ref L3) (pc)))) "
        "(insn/s (set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (const_int 7)))) ] )");
    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].predecessors = {1};
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[3].id = 3;
    cfg.rpo_blocks[3].has_label = true;
    cfg.rpo_blocks[3].predecessors =
        second_pred_delivers_t0 ? std::vector<size_t>{0, 1} : std::vector<size_t>{1};
    cfg.rpo_blocks[3].AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (const_int 3)))");
    cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:SI 2 v0))");
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[1].instructions[0];
  };

  const std::string join_insn = run_case(/*second_pred_delivers_t0=*/true);
  EXPECT_EQ(join_insn.find("REG_DEAD"), std::string::npos) << join_insn;

  const std::string local_tail_insn = run_case(/*second_pred_delivers_t0=*/false);
  EXPECT_NE(local_tail_insn.find("REG_DEAD (const_int 0)"), std::string::npos) << local_tail_insn;
}

TEST(SchedStage0AttributionTest, SpilledIncomingArgOffsetsAndLoopPreheaderConstDoubleEquiv) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  // Part 1 (`reload1.c:1968-1988, 3690-3694` vs `local-alloc.c:2158-2182`):
  // non-B0 unmodified incoming stack-arg load (`off = 80 >= tsize(64) + 16`)
  // into a function-wide zero-use call-used GPR (`$t4 = 12`) while lower
  // function-used call-used `$t0` (`8`) is free across `[s_def..s_dead]`
  // upgrades consumer `(REG_DEAD t4)` to `(REG_DEAD (mem:SI (+ sp 80)))`
  // (positive); writing to `[sp+80]` suppresses that upgrade (negative).
  auto run_incoming_arg = [&](bool write_incoming_slot) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {31};
    cfg.rpo_blocks.resize(3);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1, 2};
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -64)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 31 ra))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    if (write_incoming_slot) {
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80))) (reg:SI 8 t0))");
    }
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 8 t0) (const_int 0)) (label_ref L2) (pc)))");
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].successors = {2};
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 12 t4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80))))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 5 a1) (reg:SI 12 t4)))");
    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].predecessors = {0, 1};
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[2].AddPatternOnly(
        "(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))))");
    cfg.rpo_blocks[2].AddPatternOnly(
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 64)))");
    cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[1].instructions[1];
  };
  {
    const std::string pos = run_incoming_arg(/*write_incoming_slot=*/false);
    EXPECT_NE(pos.find("REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80)))"),
              std::string::npos)
        << pos;
    const std::string neg = run_incoming_arg(/*write_incoming_slot=*/true);
    EXPECT_EQ(neg.find("REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80)))"),
              std::string::npos)
        << neg;
  }

  // Part 2 (`loop.c:1708-1713`, `local-alloc.c:1031-1032, 1064`):
  // loop-preheader `const_double` FPR def read unmodified in a self-loop block
  // receives `(expr_list:REG_EQUIV (const_double:DF ...))` (positive); when the
  // successor is not a self-loop (negative), `REG_EQUIV` does not attach.
  auto run_preheader_cd = [&](bool self_loop) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(3);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:DF 32 $f0) (const_double:DF (cc0) 0 1072693248))");
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].has_label = true;
    cfg.rpo_blocks[1].predecessors = self_loop ? std::vector<size_t>{0, 1} : std::vector<size_t>{0};
    cfg.rpo_blocks[1].successors = self_loop ? std::vector<size_t>{1, 2} : std::vector<size_t>{2};
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:DF 44 $f12) (plus:DF (reg:DF 44 $f12) (reg:DF 32 $f0)))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int -1)))");
    if (self_loop) {
      cfg.rpo_blocks[1].AddPatternOnly(
          "(set (pc) (if_then_else (ne:SI (reg:SI 4 a0) (const_int 0)) (label_ref L1) (pc)))");
    }
    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].predecessors = {1};
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:DF 32 $f0) (reg:DF 44 $f12))");
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:DF 32 $f0))");
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    SynthesizeStage0PostReloadMemRegEquivNotes(&cfg, df, o2_prof);
    return cfg.rpo_blocks[0].instructions[0];
  };
  {
    const std::string pos = run_preheader_cd(/*self_loop=*/true);
    EXPECT_NE(pos.find("REG_EQUIV (const_double:DF (cc0) 0 1072693248)"), std::string::npos) << pos;
    const std::string neg = run_preheader_cd(/*self_loop=*/false);
    EXPECT_EQ(neg.find("REG_EQUIV"), std::string::npos) << neg;
  }
}

TEST(SchedStage0AttributionTest, Stage0RmwAllowsDisjointLibcallClobberAndMemLoadScratchCallKill) {
  const CompilationProfile o2_mips1{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"},
  };

  // Part 1 (`optabs.c:2441, 2487-2525`): a standalone `(clobber (reg:DI dh))`
  // with `REG_LIBCALL` only constrains `dh..dh+1` and must NOT block entry ABI
  // arg RMW `(REG_DEAD a3)` when disjoint (`dh = 10 t2`, positive), while an
  // overlapping `(clobber (reg:DI 6 a2)) (REG_LIBCALL)` MUST block it (negative).
  auto run_libcall_case = [&](bool disjoint_clobber) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.basic_block_live_at_start[0] = {4, 6, 7, 29, 31};
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly(disjoint_clobber ? "(clobber (reg:DI 10 t2)) (insn_list:REG_LIBCALL (nil))"
                                       : "(clobber (reg:DI 6 a2)) (insn_list:REG_LIBCALL (nil))");
    b0.AddPatternOnly("(set (reg:SI 7 a3) (and:SI (reg:SI 7 a3) (const_int 15)))");
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 7 a3))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 7 a3) (nil)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_mips1);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_mips1, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[0].instructions[1];
  };
  {
    const std::string pos = run_libcall_case(/*disjoint_clobber=*/true);
    EXPECT_NE(pos.find("REG_DEAD (reg:SI 7 a3)"), std::string::npos) << pos;
    const std::string neg = run_libcall_case(/*disjoint_clobber=*/false);
    EXPECT_EQ(neg.find("REG_DEAD (reg:SI 7 a3)"), std::string::npos) << neg;
  }

  // Part 2 (`flow.c:1606-1614`, `local-alloc.c:1200-1700, 1722`): a `MEM`-loaded
  // call-used FP scratch modified in place and killed by a pure reader's
  // `(REG_DEAD $f2)` before a clobbering `CALL_INSN` receives `(REG_DEAD $f2)`
  // on the RMW (positive), whereas an ALU-defined (non-`MEM`) scratch or one
  // stored to memory before the call does NOT (negative).
  auto run_call_kill_case = [&](bool mem_load_def, bool store_before_call) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31, 44, 46};
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly(mem_load_def
                          ? "(set (reg:DF 34 $f2) (mem/u:DF (plus:SI (reg:SI 5 a1) (const_int 8))))"
                          : "(set (reg:DF 34 $f2) (plus:DF (reg:DF 44 $f12) (reg:DF 46 $f14)))");
    b0.AddPatternOnly(
        "(set (reg:DF 34 $f2) (minus:DF (reg:DF 34 $f2) (reg:DF 46 $f14))) "
        "(expr_list:REG_DEAD (reg:DF 46 $f14) (nil))");
    if (store_before_call) {
      b0.AddPatternOnly("(set (mem:DF (reg:SI 4 a0)) (reg:DF 34 $f2))");
    }
    b0.AddPatternOnly(
        "(set (reg:DF 44 $f12) (mult:DF (reg:DF 44 $f12) (reg:DF 34 $f2))) "
        "(expr_list:REG_DEAD (reg:DF 34 $f2) (nil))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 2 v0) (call (mem:SI (symbol_ref:SI (\"__fixdfdi\"))) "
        "(const_int 0))) (clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    const size_t call_idx = store_before_call ? 4u : 3u;
    b0.rtl_insns[call_idx].has_explicit_call_fusage = true;
    b0.rtl_insns[call_idx].call_fusage = {
        RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kDf, 44)),
    };
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_mips1);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_mips1, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[0].instructions[1];
  };
  {
    const std::string pos = run_call_kill_case(/*mem_load_def=*/true, /*store_before_call=*/false);
    EXPECT_NE(pos.find("REG_DEAD (reg:DF 34 $f2)"), std::string::npos) << pos;
    const std::string neg_alu =
        run_call_kill_case(/*mem_load_def=*/false, /*store_before_call=*/false);
    EXPECT_EQ(neg_alu.find("REG_DEAD (reg:DF 34 $f2)"), std::string::npos) << neg_alu;
    const std::string neg_store =
        run_call_kill_case(/*mem_load_def=*/true, /*store_before_call=*/true);
    EXPECT_EQ(neg_store.find("REG_DEAD (reg:DF 34 $f2)"), std::string::npos) << neg_store;
  }
}

TEST(SchedStage0AttributionTest,
     LargeFramePrologueUnchangingPtrAndO1SubregSpillMemUsesPositiveAndNegative) {
  // 1. Large-frame `ior($0, 33112)` `$12`/`$13` prologue save tracking
  // (`config/mips/mips.c:4639-4676`, `sched.c:817-863`): a load hoisted before
  // `$13`-based prologue saves is attributed `/u` (positive), whereas a load
  // after all prologue saves is not (negative).
  {
    const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
    RtlControlFlowGraph cfg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 33056;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 12 t4) (ior:SI (reg:SI 0 $0) (const_int 33112)))");
    b0.AddPatternOnly("(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (reg:SI 12 t4)))");
    b0.AddPatternOnly("(set (reg:SI 13 t5) (plus:SI (reg:SI 12 t4) (reg:SI 29 sp)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 13 t5) (const_int -12))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (reg:SI 4 a0)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 13 t5) (const_int -4))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 5 a1) (const_int 4))))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 17 s1)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks = {std::move(b0)};
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();

    AttributeStage0PreEquivMemAliasAndVolatileFlags(&cfg, o2_prof);
    EXPECT_NE(cfg.rpo_blocks[0].instructions[4].find("mem/u:SI"), std::string::npos)
        << cfg.rpo_blocks[0].instructions[4];
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[6].find("mem/u:SI"), std::string::npos)
        << cfg.rpo_blocks[0].instructions[6];
  }

  // 2. `ReconstructStage0ReloadSubregSpillMemUses` (`reload1.c:2910-2970`):
  // inserts `(use (mem:SI (+ sp 28)))` right before narrowed `QI` subreg spill
  // load `sp+31` under `-O1` with `!frame_pointer_needed` (positive), while
  // inserting nothing when `frame_pointer_needed == true` or `-O0` (negative).
  auto run_subreg_use = [](int opt_level, bool fp_needed, bool gp64 = false) {
    const CompilationProfile prof{
        .optimize_level = opt_level,
        .c_flags =
            gp64 ? std::vector<std::string>{opt_level == 0 ? "-O0" : "-O1", "-mips3", "-mgp64"}
                 : std::vector<std::string>{opt_level == 0 ? "-O0" : "-O1", "-mips2"},
    };
    const std::string pm = gp64 ? "DI" : "SI";
    const std::string sp_expr = "(reg:" + pm + " 29 sp)";
    auto sp_off = [&](int off) {
      return "(plus:" + pm + " " + sp_expr + " (const_int " + std::to_string(off) + "))";
    };
    RtlControlFlowGraph cfg;
    cfg.sideband.frame_pointer_needed = fp_needed;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set " + sp_expr + " " + sp_off(-80) + ")");
    b0.AddPatternOnly("(set (mem:" + pm + " " + sp_off(40) + ") (reg:" + pm + " 16 s0))");
    b0.AddPatternOnly("(set (mem:" + pm + " " + sp_off(48) + ") (reg:" + pm + " 31 ra))");
    b0.AddPatternOnly("(set (mem:SI " + sp_off(28) + ") (reg:SI 13 t5))");
    b0.AddPatternOnly("(set (reg:QI 14 t6) (mem:QI " + sp_off(31) + "))");
    b0.AddPatternOnly("(set (mem:QI " + sp_off(16) + ") (reg:QI 14 t6))");
    b0.AddPatternOnly("(set (reg:SI 12 t4) (mem:SI " + sp_off(28) + "))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 12 t4))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks = {std::move(b0)};
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    ReconstructStage0ReloadSubregSpillMemUses(&cfg, prof);
    return cfg.rpo_blocks[0].instructions;
  };
  {
    const auto pos = run_subreg_use(/*opt_level=*/1, /*fp_needed=*/false);
    ASSERT_EQ(pos.size(), 10u);
    EXPECT_EQ(pos[4], "(use (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    EXPECT_EQ(pos[5], "(set (reg:QI 14 t6) (mem:QI (plus:SI (reg:SI 29 sp) (const_int 31))))");
    const auto pos_gp64 = run_subreg_use(/*opt_level=*/1, /*fp_needed=*/false, /*gp64=*/true);
    ASSERT_EQ(pos_gp64.size(), 10u);
    EXPECT_EQ(pos_gp64[4], "(use (mem:SI (plus:DI (reg:DI 29 sp) (const_int 28))))");
    const auto neg_fp = run_subreg_use(/*opt_level=*/1, /*fp_needed=*/true);
    EXPECT_EQ(neg_fp.size(), 9u);
    const auto neg_o0 = run_subreg_use(/*opt_level=*/0, /*fp_needed=*/false);
    EXPECT_EQ(neg_o0.size(), 9u);
  }
}

TEST(SchedStage0AttributionTest,
     NarrowedSubregSpillNotesAndJoinBlockCombineUsePositiveAndNegative) {
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};

  // 1. `SynthesizeStage0PostReloadMemRegEquivNotes` +
  // `NormalizeStage0PostReloadRegNotes`: narrowed big-endian `QI` subreg spill
  // load `sp+31` inside proven `SI` spill bucket `sp+28` gets NO `REG_EQUIV`
  // note, and its consumer `sb $14, 16($sp)` has spurious `(REG_DEAD 14)`
  // stripped (`reload1.c:2928-2970`), whereas a non-spill load consumer keeps
  // `(REG_DEAD)`.
  {
    RtlControlFlowGraph cfg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -80)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (reg:SI 13 t5) (mem:SI (reg:SI 4 a0)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 13 t5))");
    b0.AddPatternOnly("(set (reg:QI 14 t6) (mem:QI (plus:SI (reg:SI 29 sp) (const_int 31))))");
    b0.AddPatternOnly(
        "(set (mem:QI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:QI 14 t6)) "
        "(expr_list:REG_DEAD (reg:QI 14 t6) (nil))");
    b0.AddPatternOnly("(set (reg:QI 12 t4) (mem:QI (reg:SI 5 a1)))");
    b0.AddPatternOnly(
        "(set (mem:QI (plus:SI (reg:SI 29 sp) (const_int 17))) (reg:QI 12 t4)) "
        "(expr_list:REG_DEAD (reg:QI 12 t4) (nil))");
    b0.AddPatternOnly("(set (reg:SI 11 t3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 11 t3))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks = {std::move(b0)};
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o1_prof);
    SynthesizeStage0PostReloadMemRegEquivNotes(&cfg, df, o1_prof);
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[5].find("REG_EQUIV"), std::string::npos)
        << cfg.rpo_blocks[0].instructions[5];
    NormalizeStage0PostReloadRegNotes(&cfg, df, o1_prof, /*strip_jump2_consumed_deaths=*/false);
    // Positive: narrowed subreg spill consumer `sb $14, 16($sp)` has `REG_DEAD` stripped.
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[6].find("REG_DEAD"), std::string::npos)
        << cfg.rpo_blocks[0].instructions[6];
    // Negative: non-spill load consumer `sb $12, 17($sp)` retains `REG_DEAD`.
    EXPECT_NE(cfg.rpo_blocks[0].instructions[8].find("REG_DEAD (reg:QI 12 t4)"), std::string::npos)
        << cfg.rpo_blocks[0].instructions[8];
  }

  // 2. `MaybeInsertStage0DeadLoopCombineUse` join-block global web recovery
  // (`combine.c:10831-10846`, `global.c:951-988`): inserts dead
  // `(use (reg:SI 7 a3)) (REG_DEAD (reg:SI 7 a3))` at labeled join-block B2
  // head when a non-call-crossing global web born in B2 gets `$7` while `$2`/`$3`
  // are occupied across B2 (positive), and does NOT insert when `$7` is already
  // live-in across B0->B2 (negative).
  auto run_join_combine = [&](bool r7_live_in_b2) {
    RtlControlFlowGraph cfg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 16;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1, 2};
    b0.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 4 a0))");
    b0.AddPatternOnly("(set (reg:SI 3 v1) (reg:SI 5 a1))");
    b0.AddPatternOnly("(set (reg:SI 17 s1) (reg:SI 6 a2))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (const_int 0))");
    if (r7_live_in_b2) {
      b0.AddPatternOnly("(set (reg:SI 7 a3) (const_int 5))");
    }
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (le:SI (reg:SI 16 s0) (const_int 0)) (label_ref L2) (pc)))");
    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.successors = {1, 2};
    b1.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (const_int 1)))");
    b1.AddPatternOnly(
        "(set (pc) (if_then_else (lt:SI (reg:SI 8 t0) (reg:SI 16 s0)) (label_ref L1) (pc)))");
    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.successors = {3};
    if (r7_live_in_b2) {
      b2.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (reg:SI 7 a3)))");
    }
    b2.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int "
        "16))) (clobber (reg:SI 31 ra)) ] )");
    b2.AddPatternOnly("(set (reg:SI 7 a3) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1)))");
    RtlBasicBlock b3;
    b3.id = 3;
    b3.has_label = true;
    b3.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 7 a3) (reg:SI 8 t0)))");
    b3.AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2), std::move(b3)};
    for (RtlBasicBlock& blk : cfg.rpo_blocks) blk.SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o1_prof);
    MaybeInsertStage0DeadLoopCombineUse(&cfg, df, o1_prof);
    return cfg.rpo_blocks[2].instructions;
  };
  {
    const auto pos = run_join_combine(/*r7_live_in_b2=*/false);
    ASSERT_FALSE(pos.empty());
    EXPECT_EQ(pos[0], "(use (reg:SI 7 a3)) (expr_list:REG_DEAD (reg:SI 7 a3) (nil))");
    const auto neg = run_join_combine(/*r7_live_in_b2=*/true);
    ASSERT_FALSE(neg.empty());
    EXPECT_EQ(neg[0].find("(use (reg:SI 7 a3))"), std::string::npos) << neg[0];
  }
}

TEST(SchedStage0AttributionTest,
     ReconstructStage0ReloadSubregSpillMemUsesO2Sched2PlacementPositiveAndNegative) {
  // Mirrors `reload1.c:2928-2970` + `sched.c` + `reorg.c:2800`: under `-O2`,
  // `ReconstructStage0ReloadSubregSpillMemUses` simulates forward `kSched2` on
  // canonical `.09.greg` seeds (allowing a non-stolen unpacked delay-slot insn)
  // and inserts each `(use (mem:SI (+ sp wide_off)))` strictly before the
  // trailing `sequence`, preserving tie-break order (`28` before `36`) when two
  // `(use ...)` insns share an insertion index (positive). Misaligned sub-offset
  // or `frame_pointer_needed = true` inserts no `(use ...)` (negative).
  const CompilationProfile o2_prof{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"},
  };
  auto build_cfg = [&](int sub_off_1, bool fp_needed, std::vector<size_t>* expected_use_positions) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_pointer_needed = fp_needed;
    cfg.sideband.frame_size_bytes = 24;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 16, 17, 18, 19, 20, 21, 22, 23, 29, 30, 31};
    cfg.sideband.basic_block_live_at_start[1] = {4, 12, 29, 31};

    // Start from canonical `.09.greg` order with all 9 callee-saved GPRs saved
    // (proving `$sp+28` and `$sp+36` as reload spill slots) and both
    // `(use (mem:SI ...))` insns immediately before their narrowed big-endian
    // `SUBREG` spill loads, run forward `Schedule(Phase::kSched2)` to produce
    // the exact `.10.sched2` order, then strip both `(use ...)` insns
    // (simulating `final.c` erasure) and pack the trailing delay-slot `sequence`.
    RtlBasicBlock greg_b0;
    greg_b0.id = 0;
    greg_b0.successors = {1};
    greg_b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -80)))");
    greg_b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))) (reg:SI 31 ra))");
    greg_b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))) (reg:SI 30 fp))");
    greg_b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))) (reg:SI 23 s7))");
    greg_b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))) (reg:SI 22 s6))");
    greg_b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 21 s5))");
    greg_b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))) (reg:SI 20 s4))");
    greg_b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))) (reg:SI 19 s3))");
    greg_b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 18 s2))");
    greg_b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 17 s1))");
    greg_b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:SI 16 s0))");
    greg_b0.AddPatternOnly(
        "(set (reg:SI 12 t4) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    greg_b0.AddPatternOnly(
        "(set (reg:SI 13 t5) (mem/u:SI (plus:SI (reg:SI 29 sp) (const_int 80))))");
    greg_b0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 13 t5)) "
        "(expr_list:REG_DEAD (reg:SI 13 t5) (nil))");
    greg_b0.AddPatternOnly(
        "(set (reg:SI 14 t6) (mem/u:SI (plus:SI (reg:SI 29 sp) (const_int 84))))");
    greg_b0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 14 t6)) "
        "(expr_list:REG_DEAD (reg:SI 14 t6) (nil))");
    greg_b0.AddPatternOnly("(use (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    greg_b0.AddPatternOnly("(set (reg:QI 13 t5) (mem:QI (plus:SI (reg:SI 29 sp) (const_int " +
                           std::to_string(sub_off_1) + "))))");
    greg_b0.AddPatternOnly(
        "(set (mem:QI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:QI 13 t5)) "
        "(expr_list:REG_DEAD (reg:QI 13 t5) (nil))");
    greg_b0.AddPatternOnly("(use (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    greg_b0.AddPatternOnly("(set (reg:QI 14 t6) (mem:QI (plus:SI (reg:SI 29 sp) (const_int 39))))");
    greg_b0.AddPatternOnly(
        "(set (mem:QI (plus:SI (reg:SI 29 sp) (const_int 17))) (reg:QI 14 t6)) "
        "(expr_list:REG_DEAD (reg:QI 14 t6) (nil))");
    greg_b0.AddPatternOnly("(set (reg:SI 4 a0) (const_int 0))");
    greg_b0.AddPatternOnly(
        "(set (pc) (if_then_else (le:SI (reg:SI 12 t4) (const_int 0)) (label_ref L1) (pc)))");
    greg_b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.AddPatternOnly("(set (reg:SI 13 t5) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    b1.AddPatternOnly("(set (reg:SI 14 t6) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    b1.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 13 t5) (reg:SI 14 t6)))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {greg_b0, b1};
    const MachineModel mm = MachineModel::FromProfile(o2_prof);
    const RegFacts facts_s2 = RegFacts::FromCfg(cfg, o2_prof, Phase::kSched2);
    const ParsedSchedRegion reg = ParseBlockForSchedModel(greg_b0, 0, Phase::kSched2);
    EXPECT_TRUE(reg.valid);
    const DepGraph graph = Analyze(reg.sched_block, facts_s2, mm, Phase::kSched2);
    const ScheduleResult sr =
        Schedule(reg.sched_block, graph, facts_s2, mm, Phase::kSched2, {4, 12, 29, 31});

    RtlBasicBlock dbr_b0;
    dbr_b0.id = 0;
    dbr_b0.successors = {1};
    std::string branch_text;
    std::string slot_text;
    for (int pos : sr.order) {
      const std::string& insn =
          greg_b0.instructions[reg.sched_orig_indices[static_cast<size_t>(pos)]];
      if (insn.rfind("(use (mem:SI", 0) == 0) {
        if (expected_use_positions != nullptr) {
          expected_use_positions->push_back(dbr_b0.instructions.size() +
                                            expected_use_positions->size());
        }
        continue;
      }
      if (insn == "(set (reg:SI 4 a0) (const_int 0))") {
        slot_text = insn;
        continue;
      }
      if (insn.find("(if_then_else") != std::string::npos) {
        branch_text = insn;
        continue;
      }
      dbr_b0.AddPatternOnly(insn);
    }
    dbr_b0.AddPatternOnly("(sequence [(jump_insn " + branch_text + ") (insn " + slot_text + ")])");
    dbr_b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(dbr_b0), std::move(b1)};
    return cfg;
  };

  // Positive: both `(use (mem:SI (+ sp 28)))` and `(use (mem:SI (+ sp 36)))` are
  // reconstructed at their exact forward-`sched2` positions strictly before the
  // trailing `sequence`, with `28` ahead of `36`.
  {
    std::vector<size_t> expected_pos;
    RtlControlFlowGraph pos = build_cfg(/*sub_off_1=*/31, /*fp_needed=*/false, &expected_pos);
    ASSERT_EQ(expected_pos.size(), 2u);
    ReconstructStage0ReloadSubregSpillMemUses(&pos, o2_prof);
    const auto& insns = pos.rpo_blocks[0].instructions;
    auto find_idx = [&](std::string_view needle) {
      for (size_t i = 0; i < insns.size(); ++i) {
        if (insns[i].find(needle) != std::string::npos) return i;
      }
      return insns.size();
    };
    const size_t use28 = find_idx("(use (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    const size_t use36 = find_idx("(use (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    const size_t seq_idx = find_idx("(sequence [");
    EXPECT_LT(use28, seq_idx) << pos.FormatSummary();
    EXPECT_LT(use36, seq_idx) << pos.FormatSummary();
    EXPECT_LT(use28, use36) << pos.FormatSummary();
    EXPECT_EQ(use28, expected_pos[0]) << pos.FormatSummary();
    EXPECT_EQ(use36, expected_pos[1]) << pos.FormatSummary();
  }

  // Negative 1: misaligned sub-offset `29` inside bucket `24..31` invalidates `28`
  // so no `(use (mem:SI (+ sp 28)))` is reconstructed.
  {
    RtlControlFlowGraph neg = build_cfg(/*sub_off_1=*/29, /*fp_needed=*/false, nullptr);
    ReconstructStage0ReloadSubregSpillMemUses(&neg, o2_prof);
    EXPECT_EQ(neg.FormatSummary().find("(use (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))"),
              std::string::npos)
        << neg.FormatSummary();
  }

  // Negative 2: `frame_pointer_needed = true` skips `$sp` subreg use reconstruction.
  {
    RtlControlFlowGraph neg_fp = build_cfg(/*sub_off_1=*/31, /*fp_needed=*/true, nullptr);
    ReconstructStage0ReloadSubregSpillMemUses(&neg_fp, o2_prof);
    EXPECT_EQ(neg_fp.FormatSummary().find("(use (mem:SI"), std::string::npos)
        << neg_fp.FormatSummary();
  }
}

TEST(SchedStage0AttributionTest,
     SynthesizeStage0MemRegEquivSubstitutesSpilledBasePointerSlotInNote) {
  // Mirrors `local-alloc.c:998-1000, 1054-1055` + `reload1.c:1980-1988`: when a
  // `REG_EQUIV (MEM)` base register is reloaded from a reload spill slot
  // `[sp+20]`, the synthesized `REG_EQUIV` note carries the nested spill `MEM`
  // `(mem:SI (plus:SI (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (const_int off)))`
  // for both load-equiv and store-equiv (positive). When the base register is
  // loaded from an ordinary pointer `[a0+20]` (negative), `REG_EQUIV` retains
  // the base hard register.
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};

  auto run_case = [&](bool reload_from_spill_slot) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 48;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    RtlBasicBlock blk;
    blk.id = 0;
    blk.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -48)))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 31 ra))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 4 a0))");
    const std::string base_load =
        reload_from_spill_slot
            ? "(set (reg:SI 6 a2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))"
            : "(set (reg:SI 6 a2) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 20))))";
    blk.AddPatternOnly(base_load);
    // Load-equiv target (idx 4).
    blk.AddPatternOnly("(set (reg:SI 3 v1) (mem:SI (plus:SI (reg:SI 6 a2) (const_int 24))))");
    // Store-equiv init (idx 5), reload (idx 6), and store (idx 7).
    blk.AddPatternOnly(
        "(set (reg:SI 2 v0) (minus:SI (reg:SI 5 a1) (reg:SI 3 v1))) "
        "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
    blk.AddPatternOnly(base_load);
    blk.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 6 a2) (const_int 16))) (reg:SI 2 v0)) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    blk.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 5 a1))");
    blk.AddPatternOnly("(use (reg/i:SI 2 v0))");
    blk.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    cfg.rpo_blocks = {std::move(blk)};
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o1_prof);
    SynthesizeStage0PostReloadMemRegEquivNotes(&cfg, df, o1_prof);
    return cfg.rpo_blocks[0].instructions;
  };

  const auto pos = run_case(/*reload_from_spill_slot=*/true);
  EXPECT_NE(pos[4].find("REG_EQUIV (mem:SI (plus:SI (mem:SI (plus:SI (reg:SI 29 sp) "
                        "(const_int 20))) (const_int 24)))"),
            std::string::npos)
      << pos[4];
  EXPECT_NE(pos[5].find("REG_EQUIV (mem:SI (plus:SI (mem:SI (plus:SI (reg:SI 29 sp) "
                        "(const_int 20))) (const_int 16)))"),
            std::string::npos)
      << pos[5];

  const auto neg = run_case(/*reload_from_spill_slot=*/false);
  EXPECT_NE(neg[4].find("REG_EQUIV (mem:SI (plus:SI (reg:SI 6 a2) (const_int 24)))"),
            std::string::npos)
      << neg[4];
  EXPECT_EQ(neg[5].find("REG_EQUIV"), std::string::npos) << neg[5];
}

TEST(SchedStage0AttributionTest,
     PostReloadParallelOutputSpillExplicitCallFusageAndInheritedSpillEquivGuard) {
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2", "-Wa,-g"}};

  // Part A (`reload1.c:5641-6639`): `PARALLEL` `divmodsi4` defining `$t1`
  // immediately before its spill store strips spurious `REG_DEAD t1` from the
  // spill store (positive), whereas a live-in `$t1` store without a preceding
  // defining `PARALLEL` preserves `REG_DEAD t1` (negative).
  auto run_parallel_spill = [&](bool has_parallel_def) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    RtlBasicBlock blk;
    blk.id = 0;
    blk.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -64)))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:SI 31 ra))");
    blk.AddPatternOnly(
        has_parallel_def ? "(parallel[ (set (reg:SI 22 s6) (div:SI (reg:SI 22 s6) (reg:SI 2 v0))) "
                           "(set (reg:SI 9 t1) (mod:SI (reg:SI 22 s6) (reg:SI 2 v0))) "
                           "(clobber (reg:SI 65 lo)) (clobber (reg:SI 64 hi)) "
                           "(clobber (reg:SI 66 accum)) ] )"
                         : "(set (reg:SI 22 s6) (plus:SI (reg:SI 22 s6) (reg:SI 2 v0)))");
    blk.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 9 t1)) "
        "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))");
    blk.AddPatternOnly("(set (reg:SI 10 t2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    blk.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 22 s6) (reg:SI 10 t2)))");
    blk.AddPatternOnly("(use (reg/i:SI 2 v0))");
    blk.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    cfg.rpo_blocks = {std::move(blk)};
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o1_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o1_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[0].instructions[3];
  };
  EXPECT_EQ(run_parallel_spill(/*has_parallel_def=*/true).find("REG_DEAD (reg:SI 9 t1)"),
            std::string::npos);
  EXPECT_NE(run_parallel_spill(/*has_parallel_def=*/false).find("REG_DEAD (reg:SI 9 t1)"),
            std::string::npos);

  // Part B (`flow.c:1593-1604`): explicit `call_fusage` using only `$f12` must
  // not poison `call_arg_dead_regnos` with `$a0`, so `(set a0 s0)` strips
  // `REG_DEAD a0` from the pre-call reader (positive); when `call_fusage`
  // explicitly uses `$a0`, the call absorbs the strip and preserves `REG_DEAD a0`
  // (negative).
  auto run_fusage_strip = [&](bool fusage_uses_a0) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    RtlBasicBlock blk;
    blk.id = 0;
    blk.AddPatternOnly("(set (reg:SI 4 a0) (const_int 7))");
    blk.AddPatternOnly(
        "(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    blk.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    blk.AddPatternOnly("(set (reg:SI 4 a0) (reg:SI 16 s0))");
    blk.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 4 a0)))");
    blk.AddPatternOnly("(use (reg/i:SI 2 v0))");
    blk.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    cfg.rpo_blocks = {std::move(blk)};
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks[0].rtl_insns[2].has_explicit_call_fusage = true;
    cfg.rpo_blocks[0].rtl_insns[2].call_fusage = {
        RtlExpr::MakeUse(RtlExpr::MakeReg(
            fusage_uses_a0 ? RtlMachineMode::kSi : RtlMachineMode::kDf, fusage_uses_a0 ? 4 : 44)),
    };
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o1_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o1_prof, /*strip_jump2_consumed_deaths=*/true);
    return cfg.rpo_blocks[0].instructions[1];
  };
  EXPECT_EQ(run_fusage_strip(/*fusage_uses_a0=*/false).find("REG_DEAD (reg:SI 4 a0)"),
            std::string::npos);
  EXPECT_NE(run_fusage_strip(/*fusage_uses_a0=*/true).find("REG_DEAD (reg:SI 4 a0)"),
            std::string::npos);

  // Part C (`reload1.c:5276-5356, 5641-6639` `IsReloadSpillScratchConsumerIn`):
  // when `$f4` is loaded from `[a1+16]`, spilled to proven reload slot `[sp+24]`,
  // and immediately read by `add.d` without `REG_DEAD $f4` before a reg-to-reg
  // overwrite of `$f4`, `HasLaterJump2ConsumingRegMove` returns true in both
  // branches so `IsReloadSpillScratchConsumerIn` directly controls whether
  // `SynthesizeStage0PostReloadMemRegEquivNotes` suppresses `REG_EQUIV [a1+16]`
  // (positive: spilled to proven reload slot) vs attaches it (negative: no spill).
  auto run_inherited_spill_equiv = [&](bool spill_to_reload_slot) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.sideband.saved_fpr_regnos = {52, 54, 56, 58, 60, 62};
    RtlBasicBlock blk;
    blk.id = 0;
    blk.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -64)))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:SI 31 ra))");
    blk.AddPatternOnly("(set (reg:DF 36 $f4) (mem/u:DF (plus:SI (reg:SI 5 a1) (const_int 16))))");
    if (spill_to_reload_slot) {
      blk.AddPatternOnly("(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:DF 36 $f4))");
    }
    blk.AddPatternOnly("(set (reg:DF 44 $f12) (plus:DF (reg:DF 36 $f4) (reg:DF 38 $f6)))");
    blk.AddPatternOnly("(set (reg:DF 36 $f4) (reg:DF 38 $f6))");
    if (spill_to_reload_slot) {
      blk.AddPatternOnly("(set (reg:DF 40 $f8) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24))))");
      blk.AddPatternOnly("(set (reg:DF 44 $f12) (plus:DF (reg:DF 44 $f12) (reg:DF 40 $f8)))");
    }
    blk.AddPatternOnly("(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 44 $f12) (reg:DF 36 $f4)))");
    blk.AddPatternOnly("(use (reg/i:DF 32 $f0))");
    blk.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    cfg.rpo_blocks = {std::move(blk)};
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o1_prof);
    SynthesizeStage0PostReloadMemRegEquivNotes(&cfg, df, o1_prof);
    return cfg.rpo_blocks[0].instructions[2];
  };
  EXPECT_EQ(run_inherited_spill_equiv(/*spill_to_reload_slot=*/true).find("REG_EQUIV"),
            std::string::npos);
  EXPECT_NE(run_inherited_spill_equiv(/*spill_to_reload_slot=*/false).find("REG_EQUIV"),
            std::string::npos);
}

TEST(SchedStage0AttributionTest, ParallelDivmodRmwQuotientRegDeadPositiveAndNegative) {
  // Mirrors `flow.c:2506-2515` + `local-alloc.c:1320-1393, 1722-1838` + `sched.c:2469-2501`
  // + `config/mips/mips.md:1285-1369`: `AttachStage0SplitLocalToGlobalRmwRegDeadNotes`
  // inspects every `SET` child of a multi-`SET` `PARALLEL` (`divmodsi4`), so a
  // self-RMW quotient write `(set s6 (div s6 v0))` preceded by a local init
  // `(set s6 (mem/u [a0+40]))` receives `(REG_DEAD (reg:SI 22 s6))` (positive).
  // When the quotient writes a different hard register `s5` (non-RMW) and `s6`
  // remains live, no `(REG_DEAD (reg:SI 22 s6))` is attached (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_divmod = [&](bool is_rmw_s6) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.saved_gpr_regnos = {21, 22, 31};
    cfg.sideband.basic_block_live_at_start[0] = {2, 4, 29, 31};
    RtlBasicBlock blk;
    blk.id = 0;
    blk.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -64)))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 31 ra))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))) (reg:SI 22 s6))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))) (reg:SI 21 s5))");
    blk.AddPatternOnly("(set (reg:SI 22 s6) (mem/u:SI (plus:SI (reg:SI 4 a0) (const_int 40))))");
    blk.AddPatternOnly(
        is_rmw_s6
            ? "(parallel[ (set (reg:SI 22 s6) (div:SI (reg:SI 22 s6) (reg:SI 2 v0))) "
              "(set (reg:SI 9 t1) (mod:SI (reg:SI 22 s6) (reg:SI 2 v0))) "
              "(clobber (reg:SI 65 lo)) (clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )"
            : "(parallel[ (set (reg:SI 21 s5) (div:SI (reg:SI 22 s6) (reg:SI 2 v0))) "
              "(set (reg:SI 9 t1) (mod:SI (reg:SI 22 s6) (reg:SI 2 v0))) "
              "(clobber (reg:SI 65 lo)) (clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )");
    blk.AddPatternOnly("(set (reg:SI 10 t2) (plus:SI (reg:SI 22 s6) (reg:SI 9 t1)))");
    if (!is_rmw_s6) {
      blk.AddPatternOnly("(set (reg:SI 10 t2) (plus:SI (reg:SI 10 t2) (reg:SI 21 s5)))");
    }
    blk.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 10 t2))");
    blk.AddPatternOnly("(use (reg/i:SI 2 v0))");
    blk.AddPatternOnly("(set (reg:SI 21 s5) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))))");
    blk.AddPatternOnly("(set (reg:SI 22 s6) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))))");
    blk.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))))");
    blk.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 64)))");
    blk.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    cfg.rpo_blocks = {std::move(blk)};
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[0].instructions[5];
  };

  EXPECT_NE(run_divmod(/*is_rmw_s6=*/true).find("REG_DEAD (reg:SI 22 s6)"), std::string::npos);
  EXPECT_EQ(run_divmod(/*is_rmw_s6=*/false).find("REG_DEAD (reg:SI 22 s6)"), std::string::npos);

  // Negative 2: a single-output `udivmodsi4` `PARALLEL` whose discarded
  // quotient arm carries `REG_UNUSED (reg:SI 1 at)` must NOT split the dying
  // divisor `a0` onto a new `REG_DEAD a0` note.
  {
    const CompilationProfile o1_prof{.optimize_level = 1,
                                     .c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    RtlBasicBlock blk;
    blk.id = 0;
    blk.AddPatternOnly("(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 5)))");
    blk.AddPatternOnly("(set (reg:SI 3 v1) (xor:SI (reg:SI 5 a1) (const_int 3)))");
    blk.AddPatternOnly(
        "(parallel[ (set (reg:SI 1 at) (udiv:SI (reg:SI 3 v1) (reg:SI 4 a0))) "
        "(set (reg:SI 4 a0) (umod:SI (reg:SI 3 v1) (reg:SI 4 a0))) "
        "(clobber (reg:SI 65 lo)) (clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] ) "
        "(expr_list:REG_UNUSED (reg:SI 1 at) (expr_list:REG_DEAD (reg:SI 3 v1) (nil)))");
    blk.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 4 a0))");
    blk.AddPatternOnly("(use (reg/i:SI 2 v0))");
    blk.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    cfg.rpo_blocks = {std::move(blk)};
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o1_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o1_prof, /*strip_jump2_consumed_deaths=*/false);
    const std::string& rem_insn = cfg.rpo_blocks[0].instructions[2];
    EXPECT_EQ(rem_insn.find("REG_DEAD (reg:SI 4 a0)"), std::string::npos) << rem_insn;
  }
}

TEST(SchedStage0AttributionTest, O1SubregOutputReloadSpillMemUseAnchoringPositiveAndNegative) {
  // Mirrors `reload1.c:2928-2934` (`eliminate_regs`) + `reload1.c:5641-6150`
  // (`emit_reload_insns`): under `-O1` (`!RunsSched2()`), an output-reload
  // subreg spill store (including inside a trailing branch delay slot
  // `(sequence [jump_insn (insn store)])`) anchors its `(use (mem:DI slot))`
  // before its defining ALU insn and immediately preceding spill input reload
  // (positive). When the store's source is defined by a plain reg-to-reg copy,
  // `(use (mem:DI slot))` stays directly before the store (negative).
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_case = [&](bool copy_def) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -64)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:DI 4 a0))");
    b0.AddPatternOnly("(set (reg:DI 16 s0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0, 1};
    b1.successors = {1, 2};
    if (!copy_def) {
      b1.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
      b1.AddPatternOnly("(set (reg:SI 8 t0) (xor:SI (reg:SI 8 t0) (const_int 1)))");
    } else {
      b1.AddPatternOnly("(set (reg:SI 8 t0) (reg:SI 5 a1))");
    }
    b1.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 6 a2) (const_int -1)))");
    b1.AddPatternOnly(
        "(sequence[ (jump_insn (set (pc) (if_then_else (ne (reg:SI 6 a2) (const_int 0)) "
        "(label_ref 1) (pc)))) "
        "(insn (set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 8 t0))) ] )");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {1};
    b2.AddPatternOnly("(set (reg:DI 2 v0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))))");
    b2.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b2.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    ReconstructStage0ReloadSubregSpillMemUses(&cfg, o1_prof);
    return cfg.rpo_blocks[1].instructions;
  };

  // Positive: BOTH `(use (mem:DI (+ sp 24)))` insns precede `lw $8, 28($sp)`.
  const auto pos = run_case(/*copy_def=*/false);
  ASSERT_GE(pos.size(), 5u);
  EXPECT_EQ(pos[0], "(use (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))))");
  EXPECT_EQ(pos[1], "(use (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))))");
  EXPECT_NE(pos[2].find("(set (reg:SI 8 t0) (mem:SI"), std::string::npos);

  // Negative: plain copy producer does NOT hoist `(use (mem:DI (+ sp 24)))` ahead of copy.
  const auto neg = run_case(/*copy_def=*/true);
  ASSERT_GE(neg.size(), 4u);
  EXPECT_NE(neg[0].find("(set (reg:SI 8 t0) (reg:SI 5 a1))"), std::string::npos);
  EXPECT_EQ(neg[2], "(use (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))))");
}

TEST(SchedStage0AttributionTest, Sched2SubregUseSeedSkipsSpillLoadProducerPositiveAndNegative) {
  // Mirrors `reload1.c:2928-2934, 5641-6639`: in `BuildSched2ReloadSubregUseSeed`,
  // a store `sb $13, 23($sp)` consuming `$13` loaded from a proven subreg spill
  // slot `lbu $13, 39($sp)` must NOT be hoisted ahead of an intervening store
  // `sb $14, 16($sp)` (positive — both `(use (mem:SI ...))` insns match
  // observed `sched2` order and are emitted). When the `sp+36` bucket is
  // address-escaped (not a proven spill slot), no `(use (mem:SI (+ sp 36)))`
  // is emitted (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  auto run_case = [&](bool escape_slot44) {
    RtlControlFlowGraph pre_cfg;
    pre_cfg.pass = RtlPassKind::kGreg;
    pre_cfg.sideband.frame_size_bytes = 80;
    pre_cfg.sideband.outgoing_args_size = 16;
    pre_cfg.sideband.frame_pointer_needed = false;
    pre_cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    pre_cfg.sideband.basic_block_live_at_start[0] = {4, 5, 16, 29, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    if (escape_slot44) {
      b0.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 29 sp) (const_int 40)))");
    }
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 4 a0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 5 a1))");
    b0.AddPatternOnly("(use (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    b0.AddPatternOnly(
        "(set (reg:SI 14 t6) (zero_extend:SI (mem:QI (plus:SI (reg:SI 29 sp) (const_int 39)))))");
    b0.AddPatternOnly("(set (mem:QI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:QI 14 t6))");
    b0.AddPatternOnly("(use (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))");
    b0.AddPatternOnly(
        "(set (reg:SI 13 t5) (zero_extend:SI (mem:QI (plus:SI (reg:SI 29 sp) (const_int 47)))))");
    b0.AddPatternOnly("(set (mem:QI (plus:SI (reg:SI 29 sp) (const_int 31))) (reg:QI 13 t5))");
    b0.AddPatternOnly(
        "(set (reg:SI 2 v0) (zero_extend:SI (mem:QI (plus:SI (reg:SI 29 sp) (const_int 16)))))");
    b0.AddPatternOnly(
        "(set (reg:SI 8 t0) (zero_extend:SI (mem:QI (plus:SI (reg:SI 29 sp) (const_int 31)))))");
    b0.AddPatternOnly("(set (reg:SI 3 v1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))");
    b0.AddPatternOnly("(set (reg:SI 7 a3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 8 t0)))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1)))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 7 a3)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    pre_cfg.rpo_blocks = {std::move(b0)};
    ctx.BeginFunction(escape_slot44 ? "sched2_subreg_seed_neg" : "sched2_subreg_seed_pos");
    hooks.ApplyCompilationProfile(o2_prof);
    const SubfunctionBoundarySnapshot snap = hooks.ExecuteSubfunctionBoundary(
        SubfunctionId::kScheduleBlockSched2, pre_cfg, {}, 2, o2_prof.c_flags);
    RtlControlFlowGraph cfg = snap.post_state;
    // Simulate `final.c:1548-1550` erasing synthetic `(use (mem:SI ...))`.
    auto& insns = cfg.rpo_blocks[0].instructions;
    insns.erase(std::remove_if(insns.begin(), insns.end(),
                               [](const std::string& s) {
                                 return s.find("(use (mem:SI") != std::string::npos;
                               }),
                insns.end());
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    ReconstructStage0ReloadSubregSpillMemUses(&cfg, o2_prof);
    return cfg.FormatSummary();
  };

  const std::string pos = run_case(/*escape_slot44=*/false);
  EXPECT_NE(pos.find("(use (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))"), std::string::npos)
      << pos;
  EXPECT_NE(pos.find("(use (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))"), std::string::npos)
      << pos;

  const std::string neg = run_case(/*escape_slot44=*/true);
  EXPECT_EQ(neg.find("(use (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))"), std::string::npos)
      << neg;
}

TEST(SchedStage0AttributionTest,
     BigEndianSubregSpillRmwSuppressesSpuriousRegDeadPositiveAndNegative) {
  // Mirrors `reload1.c:2941-2970, 5641-6150`: `NormalizeStage0PostReloadRegNotes`
  // and `sched_stage0_rmw_dead_notes.cc` resolve narrowed big-endian subreg
  // offsets (`sp+28` inside proven `DImode` spill slot `sp+24`) via
  // `ResolveProvenBigEndianSpillOffset`, suppressing spurious `REG_DEAD` on
  // the in-place RMW ALU op and its output-reload store (positive). When
  // `sp+24` is escaped (not a proven spill slot), the final store `sw $8, 28($sp)`
  // retains `(REG_DEAD (reg:SI 8 t0))` (negative).
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_case = [&](bool escape_slot24) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -64)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 31 ra))");
    if (escape_slot24) {
      b0.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 29 sp) (const_int 24)))");
    }
    b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:DI 4 a0))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    b0.AddPatternOnly(
        "(set (reg:SI 8 t0) (xor:SI (reg:SI 8 t0) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    b0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 8 t0)) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    b0.AddPatternOnly("(set (reg:DI 2 v0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))))");
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))))");
    b0.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))))");
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 64)))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o1_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o1_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[0].instructions;
  };

  auto find_insn = [](const std::vector<std::string>& insns, std::string_view needle) {
    for (const std::string& s : insns) {
      if (s.find(needle) != std::string::npos) return s;
    }
    return std::string{};
  };

  const auto pos = run_case(/*escape_slot24=*/false);
  const std::string pos_xor = find_insn(pos, "(xor:SI");
  const std::string pos_st =
      find_insn(pos, "(mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 8");
  EXPECT_EQ(pos_xor.find("REG_DEAD (reg:SI 8 t0)"), std::string::npos) << pos_xor;
  EXPECT_EQ(pos_st.find("REG_DEAD (reg:SI 8 t0)"), std::string::npos) << pos_st;

  const auto neg = run_case(/*escape_slot24=*/true);
  const std::string neg_st =
      find_insn(neg, "(mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 8");
  EXPECT_NE(neg_st.find("REG_DEAD (reg:SI 8 t0)"), std::string::npos) << neg_st;
}

TEST(SchedStage0AttributionTest, StripCleanCallerSavePreCallDeadNotesPositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mcpu=r4000"}};
  auto run_case = [&](bool restore_after_second_call) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {31};
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -64)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (reg:DI 14 t6) (mem/u:DI (reg:SI 4 a0)))");
    // Caller-save `$14/$15` before call #1 (`caller-save.c:455-468`).
    b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:DI 14 t6))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Foo\"))) (const_int 16))) "
        "(clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly("(set (reg:DI 14 t6) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))))");
    b0.AddPatternOnly(
        "(set (reg:SI 4 a0) (xor:SI (subreg:SI (reg:DI 14 t6) 1) (reg:SI 2 v0))) "
        "(expr_list:REG_DEAD (reg:DI 14 t6) (nil))");
    // No second save before call #2 because `$14/$15` stayed clean.
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Foo\"))) (const_int 16))) "
        "(clobber (reg:SI 31 ra)) ] )");
    if (restore_after_second_call) {
      b0.AddPatternOnly("(set (reg:DI 14 t6) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))))");
      b0.AddPatternOnly("(set (reg/i:DI 2 v0) (reg:DI 14 t6))");
    } else {
      b0.AddPatternOnly("(set (reg/i:DI 2 v0) (const_int 0))");
    }
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b0.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))))");
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 64)))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    for (const std::string& s : cfg.rpo_blocks[0].instructions) {
      if (s.find("(xor:SI") != std::string::npos) return s;
    }
    return std::string{};
  };

  // Positive: clean caller-save `$14/$15` restored again after call #2 must
  // NOT carry a spurious pre-call-#2 `(REG_DEAD (reg:DI 14 t6))`.
  const std::string pos_xor = run_case(/*restore_after_second_call=*/true);
  EXPECT_EQ(pos_xor.find("REG_DEAD (reg:DI 14 t6)"), std::string::npos) << pos_xor;

  // Negative: when `$14/$15` is NOT restored after call #2, its pre-call-#2
  // `(REG_DEAD (reg:DI 14 t6))` must be preserved.
  const std::string neg_xor = run_case(/*restore_after_second_call=*/false);
  EXPECT_NE(neg_xor.find("REG_DEAD (reg:DI 14 t6)"), std::string::npos) << neg_xor;
}

TEST(SchedStage0AttributionTest, ReconstructStage0ReloadSubregSpillMemUsesRestoresDiClobber) {
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mcpu=r4000"}};
  auto run_case = [&](bool include_prior_full_di_store) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -64)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 31 ra))");
    if (include_prior_full_di_store) {
      b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:DI 4 a0))");
    }
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 4 a0))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (ashiftrt:SI (reg:SI 4 a0) (const_int 31)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 8 t0))");
    b0.AddPatternOnly("(set (reg:DI 2 v0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))))");
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b0.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))))");
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 64)))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    ReconstructStage0ReloadSubregSpillMemUses(&cfg, o1_prof);
    return cfg.FormatSummary();
  };

  // Positive: both big-endian `SImode` subword stores before any full `DImode`
  // store reconstruct `(clobber (mem:DI [sp+24])) (REG_LIBCALL)` and `(use ...)`.
  const std::string pos = run_case(/*include_prior_full_di_store=*/false);
  EXPECT_NE(pos.find("(clobber (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))))"),
            std::string::npos)
      << pos;
  EXPECT_NE(pos.find("(use (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))))"), std::string::npos)
      << pos;

  // Negative: when a full `DImode` store already precedes the subword stores,
  // no leading `(clobber (mem:DI [sp+24]))` should be synthesized.
  const std::string neg = run_case(/*include_prior_full_di_store=*/true);
  EXPECT_EQ(neg.find("(clobber (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))))"),
            std::string::npos)
      << neg;
}

// Mirrors `function.c:3803-3835`, `combine.c:924-929`, `sched.c:2251-2257`,
// `local-alloc.c:1079-1082`, `calls.c:1880-1881`, `flow.c:2506-2515`, and
// `reload1.c:658, 1917-1929, 2362-2371`: in `B0`, an unmodified scalar
// incoming stack arg loaded strictly after the first `CALL_INSN` directly into
// a call-argument hard reg (`$a2`) consumed solely by `CALL_INSN_FUNCTION_USAGE`
// receives `(REG_DEAD (mem:SI [sp+...]))` on the load move itself while the
// `CALL_INSN` preserves `(REG_DEAD (reg:SI 6 a2))` (positive). A pre-call `B0`
// incoming-arg load (`sp+64`) or a post-call `SFmode` load under `-ffloat-store`
// is disqualified and does not receive `(REG_DEAD (mem ...))` (negatives).
TEST(SchedStage0AttributionTest,
     PostCallB0IncomingStackArgAndCallFusageDeadNotePositiveAndNegative) {
  auto run_case = [&](bool float_store) {
    CompilationProfile prof;
    prof.optimize_level = 2;
    prof.c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"};
    if (float_store) prof.c_flags.push_back("-ffloat-store");

    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 24;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {31};
    RtlBasicBlock b0;
    b0.id = 0;
    // Total frame = 48 bytes; incoming stack args start at `sp + 48 + 16 = 64`.
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -48)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 31 ra))");
    // Negative 1: pre-call load of incoming arg 5 (`sp+64`) — must be disqualified.
    b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))))");
    b0.AddPatternOnly(
        "(set (reg:SI 4 a0) (plus:SI (reg:SI 8 t0) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"f1\"))) (const_int 16))) "
        "(clobber (reg:SI 31 ra)) ] ) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    const size_t call1_idx = b0.instructions.size() - 1;
    // Positive: post-call load of incoming arg 6 (`sp+68`) directly into `$a2`,
    // consumed solely by call #2's `CALL_INSN_FUNCTION_USAGE`.
    b0.AddPatternOnly("(set (reg:SI 6 a2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))))");
    // Negative 2 (when `-ffloat-store`): post-call `SFmode` incoming arg 7 (`sp+72`).
    b0.AddPatternOnly("(set (reg:SF 44 $f12) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 72))))");
    b0.AddPatternOnly("(set (reg:SI 4 a0) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"f2\"))) (const_int 16))) "
        "(clobber (reg:SI 31 ra)) ] ) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 6 a2) "
        "(expr_list:REG_DEAD (reg:SF 44 $f12) (nil))))");
    const size_t call2_idx = b0.instructions.size() - 1;
    b0.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))");
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 48)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    auto parse_use = [](absl::string_view s) { return ParsePatternAndNotes(s)->pattern; };
    b0.rtl_insns[call1_idx].has_explicit_call_fusage = true;
    b0.rtl_insns[call1_idx].call_fusage = {parse_use("(use (reg:SI 4 a0))")};
    b0.rtl_insns[call2_idx].has_explicit_call_fusage = true;
    b0.rtl_insns[call2_idx].call_fusage = {parse_use("(use (reg:SI 4 a0))"),
                                           parse_use("(use (reg:SI 6 a2))"),
                                           parse_use("(use (reg:SF 44 $f12))")};
    cfg.rpo_blocks = {std::move(b0)};
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg;
  };

  // Positive + Negative 1 (`-O2` without `-ffloat-store`).
  const RtlControlFlowGraph pos_cfg = run_case(/*float_store=*/false);
  const auto& insns = pos_cfg.rpo_blocks[0].instructions;
  bool checked_arg6_load = false;
  bool checked_call2 = false;
  for (const std::string& s : insns) {
    if (s.find("(set (reg:SI 6 a2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))))") !=
        std::string::npos) {
      checked_arg6_load = true;
      EXPECT_NE(s.find("REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68)))"),
                std::string::npos)
          << s;
    }
    if (s.find("\"f2\"") != std::string::npos) {
      checked_call2 = true;
      EXPECT_NE(s.find("REG_DEAD (reg:SI 6 a2)"), std::string::npos) << s;
    }
    // Negative 1: pre-call load from `sp+64` stays disqualified (no `REG_DEAD (mem ...)`).
    EXPECT_EQ(s.find("REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64)))"),
              std::string::npos)
        << s;
  }
  EXPECT_TRUE(checked_arg6_load) << pos_cfg.FormatSummary();
  EXPECT_TRUE(checked_call2) << pos_cfg.FormatSummary();

  // Negative 2 (`-ffloat-store`): `SFmode` incoming arg 7 (`sp+72`) is disqualified,
  // while scalar `SImode` arg 6 (`sp+68`) still gets `(REG_DEAD (mem:SI ...))`.
  const RtlControlFlowGraph fstore_cfg = run_case(/*float_store=*/true);
  const std::string fstore_s = fstore_cfg.FormatSummary();
  EXPECT_EQ(fstore_s.find("REG_DEAD (mem:SF (plus:SI (reg:SI 29 sp) (const_int 72)))"),
            std::string::npos)
      << fstore_s;
  EXPECT_NE(fstore_s.find("REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68)))"),
            std::string::npos)
      << fstore_s;
}

TEST(SchedStage0AttributionTest,
     PrologueHoistedSymbolicTableLoadMarksMemUnchangingPositiveAndNegative) {
  // Mirrors `sched.c:645-668` (`memrefs_conflict_p`) + `sched.c:828-839`
  // (`true_dependence`): a canonical indexed symbolic table load
  // `(mem (plus (reg r) (symbol_ref S)))` hoisted ahead of a `$sp`-based
  // prologue save proves `RTX_UNCHANGING_P == 1` (`mem/u`) and propagates
  // across subsequent `(plus (reg) (const (plus (symbol_ref S) c)))` loads
  // of `S` (positive). Neither a load appearing only after all prologue saves
  // (negative 1) nor a load following a store to `S` (negative 2) receives `/u`.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto make_cfg = [](bool hoist_before_save, bool store_between) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (ashift:SI (reg:SI 4 a0) (const_int 2)))");
    if (hoist_before_save) {
      b0.AddPatternOnly(
          "(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 8 t0) (symbol_ref:SI (\"g_table\")))))");
    }
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 4 a0))");
    if (!hoist_before_save) {
      b0.AddPatternOnly(
          "(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 8 t0) (symbol_ref:SI (\"g_table\")))))");
    }
    if (store_between) {
      b0.AddPatternOnly(
          "(set (mem:SI (plus:SI (reg:SI 8 t0) (symbol_ref:SI (\"g_table\")))) (reg:SI 5 a1))");
    }
    b0.AddPatternOnly(
        "(set (reg:SI 3 v1) (mem:SI (plus:SI (reg:SI 8 t0) "
        "(const:SI (plus:SI (symbol_ref:SI (\"g_table\")) (const_int 4))))))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return cfg;
  };

  RtlControlFlowGraph pos = make_cfg(/*hoist_before_save=*/true, /*store_between=*/false);
  AttributeStage0PreEquivMemAliasAndVolatileFlags(&pos, o2_prof);
  EXPECT_NE(pos.rpo_blocks[0].instructions[2].find("mem/u:SI"), std::string::npos)
      << pos.FormatSummary();
  EXPECT_NE(pos.rpo_blocks[0].instructions[5].find("mem/u:SI"), std::string::npos)
      << pos.FormatSummary();

  RtlControlFlowGraph neg1 = make_cfg(/*hoist_before_save=*/false, /*store_between=*/false);
  AttributeStage0PreEquivMemAliasAndVolatileFlags(&neg1, o2_prof);
  EXPECT_EQ(neg1.rpo_blocks[0].instructions[4].find("mem/u:SI"), std::string::npos)
      << neg1.FormatSummary();
  EXPECT_EQ(neg1.rpo_blocks[0].instructions[5].find("mem/u:SI"), std::string::npos)
      << neg1.FormatSummary();

  RtlControlFlowGraph neg2 = make_cfg(/*hoist_before_save=*/true, /*store_between=*/true);
  AttributeStage0PreEquivMemAliasAndVolatileFlags(&neg2, o2_prof);
  EXPECT_NE(neg2.rpo_blocks[0].instructions[2].find("mem/u:SI"), std::string::npos)
      << neg2.FormatSummary();
  EXPECT_EQ(neg2.rpo_blocks[0].instructions[6].find("mem/u:SI"), std::string::npos)
      << neg2.FormatSummary();

  // Negative 3: a direct `(const (plus (symbol_ref "g_table") (const_int 4)))`
  // store also invalidates `unchanging_symbols` for `"g_table"`.
  RtlControlFlowGraph neg3 = make_cfg(/*hoist_before_save=*/true, /*store_between=*/false);
  neg3.rpo_blocks[0].instructions.insert(
      neg3.rpo_blocks[0].instructions.begin() + 5,
      "(set (mem:SI (const:SI (plus:SI (symbol_ref:SI (\"g_table\")) (const_int 4)))) "
      "(reg:SI 5 a1))");
  neg3.rpo_blocks[0].SyncRtlInsnsFromInstructions();
  AttributeStage0PreEquivMemAliasAndVolatileFlags(&neg3, o2_prof);
  EXPECT_NE(neg3.rpo_blocks[0].instructions[2].find("mem/u:SI"), std::string::npos)
      << neg3.FormatSummary();
  EXPECT_EQ(neg3.rpo_blocks[0].instructions[6].find("mem/u:SI"), std::string::npos)
      << neg3.FormatSummary();
}

TEST(SchedStage0AttributionTest, MmioVolatileSelfReloadWitnessAndEntryCopyGprPositiveAndNegative) {
  // Mirrors `cse.c:1942-1947` (`canon_hash` `MEM_VOLATILE_P`), `cse.c:6220`
  // (`invalidate_memory`), and `sched.c:834-863`: a store `[base + off] = x`
  // followed by an immediate self-reload `x = [base + off]` with zero other
  // stores anywhere in the segment and no intervening write to `base` or `x`
  // proves `base` is a `volatile` pointer (including a single entry-block
  // arg-copy GPR `s0 = a1`, positive). An intervening store (negative 1), a
  // second write to `s0` (negative 2), a trailing disjoint store after the
  // reload (negative 3), or an earlier hoisted disjoint store before the store
  // whose non-volatile `H0` schedule is `kSched2`-achievable (negative 4)
  // prevents marking `s0` accesses as `mem/v`.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto make_cfg = [](bool intervening_store, bool second_write_to_base, bool trailing_store,
                     bool earlier_hoisted_store) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 24;
    cfg.sideband.saved_gpr_regnos = {16, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -24)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 5 a1))");
    b0.AddPatternOnly("(set (pc) (label_ref 10))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    if (earlier_hoisted_store) {
      b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 16 s0) (const_int 4))) (reg:SI 4 a0))");
    }
    b1.AddPatternOnly("(set (mem:SI (reg:SI 16 s0)) (reg:SI 2 v0))");
    if (intervening_store) {
      b1.AddPatternOnly("(set (mem:SI (reg:SI 6 a2)) (reg:SI 4 a0))");
    }
    b1.AddPatternOnly("(set (reg:SI 2 v0) (mem:SI (reg:SI 16 s0)))");
    if (trailing_store) {
      b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 16 s0) (const_int 8))) (reg:SI 6 a2))");
    }
    if (!earlier_hoisted_store && !trailing_store) {
      b1.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 16 s0) (const_int 4))))");
      b1.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 8 t0)))");
    }
    if (second_write_to_base) {
      b1.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (const_int 4)))");
    }
    b1.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 3)))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    return cfg;
  };

  // Positive: zero other memory stores anywhere in `b1`'s straight-line segment.
  RtlControlFlowGraph pos = make_cfg(/*intervening_store=*/false, /*second_write_to_base=*/false,
                                     /*trailing_store=*/false, /*earlier_hoisted_store=*/false);
  AttributeStage0PreEquivMemAliasAndVolatileFlags(&pos, o2_prof);
  EXPECT_NE(pos.rpo_blocks[1].instructions[1].find("mem/v:SI"), std::string::npos)
      << pos.FormatSummary();
  EXPECT_NE(pos.rpo_blocks[1].instructions[2].find("mem/v:SI"), std::string::npos)
      << pos.FormatSummary();
  EXPECT_NE(pos.rpo_blocks[1].instructions[3].find("mem/v:SI"), std::string::npos)
      << pos.FormatSummary();

  // Negative 1: an intervening store between store and reload.
  RtlControlFlowGraph neg1 = make_cfg(/*intervening_store=*/true, /*second_write_to_base=*/false,
                                      /*trailing_store=*/false, /*earlier_hoisted_store=*/false);
  AttributeStage0PreEquivMemAliasAndVolatileFlags(&neg1, o2_prof);
  EXPECT_EQ(neg1.rpo_blocks[1].instructions[1].find("mem/v:SI"), std::string::npos)
      << neg1.FormatSummary();
  EXPECT_EQ(neg1.rpo_blocks[1].instructions[3].find("mem/v:SI"), std::string::npos)
      << neg1.FormatSummary();

  // Negative 2: a second write to `s0` disqualifies `s0` as an unmodified base.
  RtlControlFlowGraph neg2 = make_cfg(/*intervening_store=*/false, /*second_write_to_base=*/true,
                                      /*trailing_store=*/false, /*earlier_hoisted_store=*/false);
  AttributeStage0PreEquivMemAliasAndVolatileFlags(&neg2, o2_prof);
  EXPECT_EQ(neg2.rpo_blocks[1].instructions[1].find("mem/v:SI"), std::string::npos)
      << neg2.FormatSummary();
  EXPECT_EQ(neg2.rpo_blocks[1].instructions[2].find("mem/v:SI"), std::string::npos)
      << neg2.FormatSummary();

  // Negative 3 (`cse.c:6220` + `sched.c:834-863`): a trailing disjoint store
  // after the self-reload could have stood between store and reload pre-`sched2`.
  RtlControlFlowGraph neg3 = make_cfg(/*intervening_store=*/false, /*second_write_to_base=*/false,
                                      /*trailing_store=*/true, /*earlier_hoisted_store=*/false);
  AttributeStage0PreEquivMemAliasAndVolatileFlags(&neg3, o2_prof);
  EXPECT_EQ(neg3.rpo_blocks[1].instructions[1].find("mem/v:SI"), std::string::npos)
      << neg3.FormatSummary();
  EXPECT_EQ(neg3.rpo_blocks[1].instructions[2].find("mem/v:SI"), std::string::npos)
      << neg3.FormatSummary();

  // Negative 4 (`cse.c:6220` + `sched.c:834-863`): an earlier hoisted disjoint
  // store (`sw a0, 4(s0); lw t0, 0(a2); v0 = t0 + 1; sw v0, 0(s0); lw v0, 0(s0)`)
  // whose non-volatile `H0` schedule IS `kSched2`- and `kSched1`-achievable
  // must NOT mark `s0` as `mem/v`.
  {
    RtlControlFlowGraph neg4;
    neg4.pass = RtlPassKind::kDbr;
    neg4.sideband.frame_size_bytes = 24;
    neg4.sideband.saved_gpr_regnos = {16, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -24)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 5 a1))");
    b0.AddPatternOnly("(set (pc) (label_ref 10))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 16 s0) (const_int 4))) (reg:SI 4 a0))");
    b1.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (reg:SI 6 a2)))");
    b1.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 8 t0) (const_int 1)))");
    b1.AddPatternOnly("(set (mem:SI (reg:SI 16 s0)) (reg:SI 2 v0))");
    b1.AddPatternOnly("(set (reg:SI 2 v0) (mem:SI (reg:SI 16 s0)))");
    b1.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 3)))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();
    neg4.rpo_blocks = {std::move(b0), std::move(b1)};

    AttributeStage0PreEquivMemAliasAndVolatileFlags(&neg4, o2_prof);
    EXPECT_EQ(neg4.rpo_blocks[1].instructions[0].find("mem/v:SI"), std::string::npos)
        << neg4.FormatSummary();
    EXPECT_EQ(neg4.rpo_blocks[1].instructions[3].find("mem/v:SI"), std::string::npos)
        << neg4.FormatSummary();
    EXPECT_EQ(neg4.rpo_blocks[1].instructions[4].find("mem/v:SI"), std::string::npos)
        << neg4.FormatSummary();
  }

  // Positive 2: when an earlier store exists in `seg` AND `H0` is refuted while
  // `H1` is `kSched2`-achievable, `s0` IS marked `mem/v` via H0-vs-H1 refutation.
  RtlControlFlowGraph pos2 = make_cfg(/*intervening_store=*/false, /*second_write_to_base=*/false,
                                      /*trailing_store=*/false, /*earlier_hoisted_store=*/true);
  AttributeStage0PreEquivMemAliasAndVolatileFlags(&pos2, o2_prof);
  EXPECT_NE(pos2.rpo_blocks[1].instructions[1].find("mem/v:SI"), std::string::npos)
      << pos2.FormatSummary();
  EXPECT_NE(pos2.rpo_blocks[1].instructions[2].find("mem/v:SI"), std::string::npos)
      << pos2.FormatSummary();
  EXPECT_NE(pos2.rpo_blocks[1].instructions[3].find("mem/v:SI"), std::string::npos)
      << pos2.FormatSummary();
}

TEST(SchedStage0AttributionTest,
     ErasedMemAliasVolatilePtrTierBRefutationAndCfgPropagationPositiveAndNegative) {
  // Mirrors `sched.c:807-882` (`MEM_VOLATILE_P` in `true/anti/output/read_dependence`):
  // when a block has an unmodified pointer base `a0` with a disjoint store-then-load
  // pair `[a0+0] = a1; t0 = [a0+4]; v0 = t0 + 1` whose non-volatile `H0` schedule
  // is refuted (`lw` has priority 4 vs `sw` priority 1) while `mem/v` (`H1`)
  // restores `kSched2`+`kSched1` achievability, `AttributeSched2ErasedMemAliasFlags`
  // marks `a0` accesses `mem/v` and propagates `mem/v` to other blocks using `a0`
  // (positive). When `H0` IS achievable (`lw` scheduled before `sw`), neither
  // block is marked `mem/v` (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto make_cfg = [](bool store_before_load) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 24;
    cfg.sideband.saved_gpr_regnos = {31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -24)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 31 ra))");
    const char* sw0 = "(set (mem:SI (reg:SI 4 a0)) (reg:SI 5 a1))";
    const char* lw4 = "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 4))))";
    b0.AddPatternOnly(store_before_load ? sw0 : lw4);
    b0.AddPatternOnly(store_before_load ? lw4 : sw0);
    b0.AddPatternOnly(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 8 t0) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    b0.AddPatternOnly("(set (pc) (label_ref 10))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 8))) (reg:SI 5 a1))");
    b1.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 3)))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    return cfg;
  };

  // Positive: `sw 0(a0); lw 4(a0)` refutes non-volatile `H0` (`alt = 0`), while
  // Stage 0 `ApplyStage0VolatileBaseChoices` emits a `/v` `ChoicePoint` for
  // `$a0` whose `alt = 1` marks `mem/v` across both `b0` and `b1` and restores
  // `kSched2` replay achievability.
  RtlControlFlowGraph pos_base = make_cfg(/*store_before_load=*/true);
  EXPECT_FALSE(ApplyStage2MemAliasChoices(&pos_base, o2_prof, {}, nullptr))
      << pos_base.FormatSummary();
  std::vector<ChoicePoint> pos_choices;
  ApplyStage0VolatileBaseChoices(&pos_base, o2_prof, {}, &pos_choices);
  ASSERT_EQ(pos_choices.size(), 1u);
  EXPECT_EQ(pos_choices[0].stage, PipelineStage::kStage0FinalAndGas);
  EXPECT_EQ(pos_choices[0].num_alternatives, 2u);
  EXPECT_EQ(pos_choices[0].scope.block_indices, (absl::btree_set<size_t>{0, 1}));

  RtlControlFlowGraph pos_vol = make_cfg(/*store_before_load=*/true);
  StageAssignments vol_asgn;
  vol_asgn[pos_choices[0].choice_id] = 1;
  ApplyStage0VolatileBaseChoices(&pos_vol, o2_prof, vol_asgn, nullptr);
  EXPECT_NE(pos_vol.rpo_blocks[0].instructions[2].find("mem/v:SI"), std::string::npos)
      << pos_vol.FormatSummary();
  EXPECT_NE(pos_vol.rpo_blocks[0].instructions[3].find("mem/v:SI"), std::string::npos)
      << pos_vol.FormatSummary();
  EXPECT_NE(pos_vol.rpo_blocks[1].instructions[0].find("mem/v:SI"), std::string::npos)
      << pos_vol.FormatSummary();
  const RtlControlFlowGraph replayed_h0 = RunScheduleInsns(pos_base, o2_prof, Phase::kSched2);
  EXPECT_FALSE(replayed_h0.rpo_blocks[0].instructions == pos_base.rpo_blocks[0].instructions);
  const RtlControlFlowGraph replayed_h1 = RunScheduleInsns(pos_vol, o2_prof, Phase::kSched2);
  EXPECT_EQ(replayed_h1.rpo_blocks[0].instructions, pos_vol.rpo_blocks[0].instructions);

  // Negative: `lw 4(a0); sw 0(a0)` is already achievable under non-volatile
  // `H0` (`alt = 0`), so `mem/v` is not needed in `b0` or `b1`.
  RtlControlFlowGraph neg = make_cfg(/*store_before_load=*/false);
  EXPECT_FALSE(ApplyStage2MemAliasChoices(&neg, o2_prof, {}, nullptr)) << neg.FormatSummary();
  const RtlControlFlowGraph replayed_neg = RunScheduleInsns(neg, o2_prof, Phase::kSched2);
  EXPECT_EQ(replayed_neg.rpo_blocks[0].instructions, neg.rpo_blocks[0].instructions);
  EXPECT_EQ(neg.rpo_blocks[0].instructions[2].find("mem/v:SI"), std::string::npos)
      << neg.FormatSummary();
  EXPECT_EQ(neg.rpo_blocks[0].instructions[3].find("mem/v:SI"), std::string::npos)
      << neg.FormatSummary();
  EXPECT_EQ(neg.rpo_blocks[1].instructions[0].find("mem/v:SI"), std::string::npos)
      << neg.FormatSummary();
}

TEST(SchedStage0AttributionTest, MultiSetParallelDivModRmwAndNonZeroConstMinusDiBitwiseDeadNotes) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  // 1. `flow.c:2506-2515` + `global.c:950-1120` + `mips.md:1285-1369`: an
  //    acyclic global-to-global callee-saved (`$16 s0`) multi-SET `divmodsi4`
  //    `PARALLEL` RMW under `sched1` attaches self-set `REG_DEAD (reg:SI 16 s0)`
  //    (positive), while a single-SET `adddi3` `PARALLEL` does NOT (negative).
  auto run_parallel = [&](bool multi_set_divmod, bool diamond_merge) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.saved_gpr_regnos =
        multi_set_divmod ? std::vector<int>{16, 31} : std::vector<int>{16, 17, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = diamond_merge ? std::vector<size_t>{1, 2} : std::vector<size_t>{1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 16 s0))");
    if (!multi_set_divmod) {
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 17 s1))");
    }
    if (multi_set_divmod) {
      b0.AddPatternOnly(
          "(set (reg:SI 16 s0) (plus:SI (reg:SI 4 a0) (const_int 1))) "
          "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    } else {
      b0.AddPatternOnly(
          "(set (reg:DI 16 s0) (plus:DI (reg:DI 4 a0) (reg:DI 8 t0))) "
          "(expr_list:REG_DEAD (reg:DI 4 a0) (expr_list:REG_DEAD (reg:DI 8 t0) (nil)))");
    }
    if (diamond_merge) {
      b0.AddPatternOnly(
          "(set (pc) (if_then_else (eq (reg:SI 5 a1) (const_int 0)) (label_ref 2) (pc)))");
    }
    b0.SyncRtlInsnsFromInstructions();
    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.successors = {2};
    if (multi_set_divmod) {
      b1.AddPatternOnly(
          "(parallel[ (set (reg:SI 2 v0) (div:SI (reg:SI 5 a1) (reg:SI 16 s0))) "
          "(set (reg:SI 16 s0) (mod:SI (reg:SI 5 a1) (reg:SI 16 s0))) "
          "(clobber (reg:SI 65 lo)) (clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] ) "
          "(expr_list:REG_DEAD (reg:SI 5 a1) (expr_list:REG_UNUSED (reg:SI 2 v0) "
          "(expr_list:REG_UNUSED (reg:SI 66 accum) (expr_list:REG_UNUSED (reg:SI 64 hi) "
          "(expr_list:REG_UNUSED (reg:SI 65 lo) (nil))))))");
    } else {
      b1.AddPatternOnly(
          "(parallel[ (set (reg:DI 16 s0) (plus:DI (reg:DI 16 s0) (reg:DI 10 t2))) "
          "(clobber (reg:SI 2 v0)) ] ) "
          "(expr_list:REG_DEAD (reg:DI 10 t2) (expr_list:REG_UNUSED (reg:SI 2 v0) (nil)))");
    }
    b1.SyncRtlInsnsFromInstructions();
    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = diamond_merge ? std::vector<size_t>{0, 1} : std::vector<size_t>{1};
    b2.AddPatternOnly(multi_set_divmod ? "(set (reg/i:SI 2 v0) (reg:SI 16 s0)) "
                                         "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))"
                                       : "(set (reg/i:DI 2 v0) (reg:DI 16 s0)) "
                                         "(expr_list:REG_DEAD (reg:DI 16 s0) (nil))");
    b2.AddPatternOnly(multi_set_divmod ? "(use (reg/i:SI 2 v0))" : "(use (reg/i:DI 2 v0))");
    if (!multi_set_divmod) {
      b2.AddPatternOnly("(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    }
    b2.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))");
    b2.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    b2.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 32)))");
    b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b2.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 8, 9, 10, 11, 29, 31}},
        {1, multi_set_divmod ? absl::flat_hash_set<int>{5, 16, 29, 31}
                             : absl::flat_hash_set<int>{10, 11, 16, 17, 29, 31}},
        {2, multi_set_divmod ? absl::flat_hash_set<int>{16, 29, 31}
                             : absl::flat_hash_set<int>{16, 17, 29, 31}},
    };
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[1].instructions[0];
  };
  EXPECT_NE(run_parallel(/*multi_set_divmod=*/true, /*diamond_merge=*/false)
                .find("REG_DEAD (reg:SI 16 s0)"),
            std::string::npos);
  EXPECT_EQ(run_parallel(/*multi_set_divmod=*/false, /*diamond_merge=*/false)
                .find("REG_DEAD (reg:DI 16 s0)"),
            std::string::npos);
  // Negative diamond `B0 -> {B1, B2}; B1 -> B2`: unmodified `B0` `$16 s0`
  // merges with `B1`'s `divmodsi4` output at `B2`, so `flow.c:2506` emits NO
  // self-set `REG_DEAD (reg:SI 16 s0)` on `B1`.
  EXPECT_EQ(run_parallel(/*multi_set_divmod=*/true, /*diamond_merge=*/true)
                .find("REG_DEAD (reg:SI 16 s0)"),
            std::string::npos);

  // 2. `optabs.c:expand_binop` + `config/mips/mips.md:613-621, 1858-1971`:
  //    non-zero `const_int 64 -> (minus:SI v0, a1)` and `const_int 65537 ->
  //    (ior:DI s0, v0)` attach self-set `REG_DEAD` on `v0` (positives), while
  //    `const_int 0` or `SImode` `(ior:SI v0, 1)` does NOT (negatives).
  auto run_const_op = [&](const std::string& const_insn, const std::string& op_insn, bool is_di) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 16, 17, 29, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly(const_insn);
    b0.AddPatternOnly(op_insn);
    b0.AddPatternOnly(
        is_di ? "(set (reg/i:DI 2 v0) (xor:DI (reg:DI 4 a0) (reg:DI 2 v0))) "
                "(expr_list:REG_DEAD (reg:DI 4 a0) (expr_list:REG_DEAD (reg:DI 2 v0) (nil)))"
              : "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 2 v0))) "
                "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 2 v0) (nil)))");
    b0.AddPatternOnly(is_di ? "(use (reg/i:DI 2 v0))" : "(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[0].instructions[1];
  };
  EXPECT_NE(run_const_op("(set (reg:SI 2 v0) (const_int 64))",
                         "(set (reg:SI 2 v0) (minus:SI (reg:SI 2 v0) (reg:SI 5 a1))) "
                         "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
                         /*is_di=*/false)
                .find("REG_DEAD (reg:SI 2 v0)"),
            std::string::npos);
  EXPECT_NE(run_const_op("(set (reg:DI 2 v0) (const_int 65537))",
                         "(set (reg:DI 2 v0) (ior:DI (reg:DI 16 s0) (reg:DI 2 v0))) "
                         "(expr_list:REG_DEAD (reg:DI 16 s0) (nil))",
                         /*is_di=*/true)
                .find("REG_DEAD (reg:DI 2 v0)"),
            std::string::npos);
  EXPECT_EQ(run_const_op("(set (reg:SI 2 v0) (const_int 0))",
                         "(set (reg:SI 2 v0) (minus:SI (reg:SI 2 v0) (reg:SI 5 a1))) "
                         "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
                         /*is_di=*/false)
                .find("REG_DEAD (reg:SI 2 v0)"),
            std::string::npos);
  EXPECT_EQ(run_const_op("(set (reg:SI 2 v0) (const_int 65536))",
                         "(set (reg:SI 2 v0) (ior:SI (reg:SI 2 v0) (const_int 1)))",
                         /*is_di=*/false)
                .find("REG_DEAD (reg:SI 2 v0)"),
            std::string::npos);

  // 3. `flow.c:2506-2515` + `config/mips/mips.md:1285-1369`: local RMW
  //    consuming a live multi-`SET` `PARALLEL` (`divmodsi4`) arm attaches
  //    `REG_DEAD` (positive), while a `REG_UNUSED` arm does NOT (negative).
  EXPECT_NE(
      run_const_op("(parallel[ (set (reg:SI 2 v0) (div:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
                   "(set (reg:SI 3 v1) (mod:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
                   "(clobber (reg:SI 65 lo)) (clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) "
                   "] ) (expr_list:REG_UNUSED (reg:SI 3 v1) (nil))",
                   "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 5 a1))) "
                   "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
                   /*is_di=*/false)
          .find("REG_DEAD (reg:SI 2 v0)"),
      std::string::npos);
  EXPECT_EQ(
      run_const_op("(parallel[ (set (reg:SI 2 v0) (div:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
                   "(set (reg:SI 3 v1) (mod:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
                   "(clobber (reg:SI 65 lo)) (clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) "
                   "] ) (expr_list:REG_UNUSED (reg:SI 2 v0) (nil))",
                   "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 5 a1))) "
                   "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
                   /*is_di=*/false)
          .find("REG_DEAD (reg:SI 2 v0)"),
      std::string::npos);
}

TEST(SchedStage0AttributionTest, DelaySlotMemBaseExcludedFromMmioVolatileAttribution) {
  // Mirrors `reorg.c:320, 625, 712-718, 1143-1213, 2961-2969`: GCC 2.7.2 never
  // places a `MEM_VOLATILE_P` (`/v`) access inside a non-annulled, non-return
  // `SEQUENCE` delay slot, whereas `optimize_skip` CAN place a volatile store
  // inside an annulled (`jump_insn/u`) delay slot. An unmodified pointer base
  // (`$a0`) with a store-before-load Tier-B volatile refutation (`sw [a0+0], a1;
  // lw t0, [a0+4]; v0 = t0 + 1`) receives `mem/v:` when `$a0` is never
  // dereferenced in a non-annulled delay slot (positive) or only in an annulled
  // `optimize_skip` slot (annulled), but MUST NOT receive `mem/v:` when `$a0` is
  // dereferenced by a MIPS-legal store (`sw`) inside a non-annulled non-return
  // `SEQUENCE` delay slot (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  enum class SlotMode { kNone, kNonAnnulledStore, kAnnulledOptimizeSkipStore };
  auto build_cfg = [](SlotMode mode) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 24;
    cfg.sideband.saved_gpr_regnos = {31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -24)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (mem:SI (reg:SI 4 a0)) (reg:SI 5 a1))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 4))))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 8 t0) (const_int 1)))");
    b0.AddPatternOnly("(set (pc) (label_ref L0))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 12))) (reg:SI 5 a1))");
    b1.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 3)))");
    if (mode == SlotMode::kNonAnnulledStore) {
      b1.AddPatternOnly(
          "(sequence [(jump_insn (set (pc) (label_ref L1))) "
          "(insn (set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 8))) (reg:SI 5 a1)))])");
      b1.successors = {2};
    } else if (mode == SlotMode::kAnnulledOptimizeSkipStore) {
      b1.AddPatternOnly(
          "(sequence [(jump_insn/u (set (pc) (if_then_else (ne:SI (reg:SI 6 a2) (const_int 0)) "
          "(label_ref L1) (pc)))) "
          "(insn/s (set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 8))) (reg:SI 5 a1)))])");
      b1.successors = {2, 2};
    } else {
      b1.AddPatternOnly("(set (pc) (label_ref L1))");
      b1.successors = {2};
    }
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {1};
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    return cfg;
  };

  auto apply_vol_alt1 = [](RtlControlFlowGraph* cfg, const CompilationProfile& prof,
                           std::vector<ChoicePoint>* choices_out) {
    choices_out->clear();
    ApplyStage0VolatileBaseChoices(cfg, prof, {}, choices_out);
    if (!choices_out->empty()) {
      StageAssignments asgn;
      asgn[(*choices_out)[0].choice_id] = 1;
      ApplyStage0VolatileBaseChoices(cfg, prof, asgn, nullptr);
    }
  };
  {
    RtlControlFlowGraph pos = build_cfg(SlotMode::kNone);
    std::vector<ChoicePoint> choices;
    apply_vol_alt1(&pos, o2_prof, &choices);
    EXPECT_EQ(choices.size(), 1u);
    EXPECT_NE(pos.FormatSummary().find("mem/v:SI"), std::string::npos) << pos.FormatSummary();
  }
  {
    RtlControlFlowGraph neg = build_cfg(SlotMode::kNonAnnulledStore);
    std::vector<ChoicePoint> choices;
    apply_vol_alt1(&neg, o2_prof, &choices);
    EXPECT_TRUE(choices.empty()) << neg.FormatSummary();
    EXPECT_EQ(neg.FormatSummary().find("mem/v:SI"), std::string::npos) << neg.FormatSummary();
  }
  {
    // Annulled (`jump_insn/u`, `optimize_skip` at `reorg.c:1143-1213,
    // 2961-2969`) delay slots CAN hold a volatile store, so `$a0` is NOT
    // excluded.
    RtlControlFlowGraph annulled = build_cfg(SlotMode::kAnnulledOptimizeSkipStore);
    std::vector<ChoicePoint> choices;
    apply_vol_alt1(&annulled, o2_prof, &choices);
    EXPECT_EQ(choices.size(), 1u);
    EXPECT_NE(annulled.FormatSummary().find("mem/v:SI"), std::string::npos)
        << annulled.FormatSummary();
  }
  {
    // Under `-Wa,-O1` (`GasOptimizesAndReordersInsns`), GAS may move a volatile
    // `MEM` into an unfilled delay slot, so the base is NOT excluded.
    const CompilationProfile o2_wao1{.optimize_level = 2,
                                     .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-O1"}};
    RtlControlFlowGraph gas_reordered = build_cfg(SlotMode::kNonAnnulledStore);
    std::vector<ChoicePoint> choices;
    apply_vol_alt1(&gas_reordered, o2_wao1, &choices);
    EXPECT_EQ(choices.size(), 1u);
    EXPECT_NE(gas_reordered.FormatSummary().find("mem/v:SI"), std::string::npos)
        << gas_reordered.FormatSummary();
  }
}

TEST(SchedStage0AttributionTest,
     AttributeSched2ErasedMemAliasFlagsSched2OnlyVolatileFallbackPositiveAndNegative) {
  // Mirrors `sched.c:807-882` (`true_dependence`/`anti_dependence`): when
  // `!base_s2_ok` refutes non-volatile H0 at `kSched2` and `sched1` projection
  // cannot verify a flushed/large block, Tier-B `kVolatilePtr` attribution fires
  // iff NO non-volatile `/s`/`/u` mask passes `kSched2` while `mem/v` on the
  // pointer base does (positive). When a non-volatile `/u` mask already passes
  // `kSched2`, `mem/v` must NOT be attributed (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  auto build_cfg = [](bool non_vol_solves_s2) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.frame_size_bytes = 0;
    RtlBasicBlock b0;
    b0.id = 0;
    if (non_vol_solves_s2) {
      // Load from read-only `$a0` hoisted ahead of store to `$a1`: `/u` on
      // `$a0` suffices at `kSched2`, so `mem/v` must NOT be attributed.
      b0.instructions = {
          "(set (reg:SI 8 t0) (mem:SI (reg:SI 4 a0)))",
          "(set (mem:SI (reg:SI 5 a1)) (reg:SI 6 a2))",
          "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 4))))",
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 9 t1))) "
          "(expr_list:REG_DEAD (reg:SI 8 t0) (expr_list:REG_DEAD (reg:SI 9 t1) (nil)))",
          "(use (reg/i:SI 2 v0))",
          "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
      };
    } else {
      // Disjoint store `0($a0)` followed by higher-priority load `4($a0)`:
      // without `mem/v` on `$a0`, `sched2` hoists `lw t1, 4(a0)` ahead of
      // `sw a2, 0(a0)`. Non-volatile `/s`/`/u` cannot separate them; `mem/v`
      // on `$a0` restores exact `kSched2` achievability.
      b0.instructions = {
          "(set (mem:SI (reg:SI 4 a0)) (reg:SI 6 a2))",
          "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 4))))",
          "(set (reg:SI 10 t2) (plus:SI (reg:SI 9 t1) (const_int 1))) "
          "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))",
          "(set (reg:SI 11 t3) (xor:SI (reg:SI 10 t2) (const_int 3))) "
          "(expr_list:REG_DEAD (reg:SI 10 t2) (nil))",
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 11 t3) (reg:SI 5 a1))) "
          "(expr_list:REG_DEAD (reg:SI 11 t3) (nil))",
          "(use (reg/i:SI 2 v0))",
          "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
      };
    }
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return cfg;
  };

  // Non-volatile `/u`/`/s` cannot solve `sw 0($a0); lw 4($a0)`; Stage 0 `/v`
  // `ChoicePoint` `alt = 1` marks `mem/v` on `$a0` and restores exact `kSched2`
  // replay achievability.
  RtlControlFlowGraph pos = build_cfg(/*non_vol_solves_s2=*/false);
  EXPECT_FALSE(ApplyStage2MemAliasChoices(&pos, o2_prof, {}, nullptr)) << pos.FormatSummary();
  std::vector<ChoicePoint> pos_choices;
  ApplyStage0VolatileBaseChoices(&pos, o2_prof, {}, &pos_choices);
  ASSERT_EQ(pos_choices.size(), 1u);
  StageAssignments pos_asgn;
  pos_asgn[pos_choices[0].choice_id] = 1;
  ApplyStage0VolatileBaseChoices(&pos, o2_prof, pos_asgn, nullptr);
  EXPECT_NE(pos.FormatSummary().find("mem/v:SI"), std::string::npos) << pos.FormatSummary();
  const RtlControlFlowGraph pos_replayed = RunScheduleInsns(pos, o2_prof, Phase::kSched2);
  EXPECT_EQ(pos_replayed.rpo_blocks[0].instructions, pos.rpo_blocks[0].instructions);

  // Non-volatile `/u` solves `non_vol_solves_s2 = true` via `ApplyStage2MemAliasChoices`
  // without needing `mem/v`.
  RtlControlFlowGraph neg = build_cfg(/*non_vol_solves_s2=*/true);
  std::vector<ChoicePoint> neg_choices;
  ApplyStage2MemAliasChoices(&neg, o2_prof, {}, &neg_choices);
  if (!neg_choices.empty()) {
    StageAssignments neg_asgn;
    neg_asgn[neg_choices[0].choice_id] = 1;
    ApplyStage2MemAliasChoices(&neg, o2_prof, neg_asgn, nullptr);
  }
  EXPECT_EQ(neg.FormatSummary().find("mem/v:SI"), std::string::npos) << neg.FormatSummary();
  const RtlControlFlowGraph neg_replayed = RunScheduleInsns(neg, o2_prof, Phase::kSched2);
  EXPECT_EQ(neg_replayed.rpo_blocks[0].instructions, neg.rpo_blocks[0].instructions);

  // Multi-group non-monotonic negative (`sched.c:807-882`): `ApplyStage2MemAliasChoices`
  // never emits `mem/v` in any alternative.
  {
    RtlControlFlowGraph non_mono;
    non_mono.pass = RtlPassKind::kDbr;
    non_mono.sideband.is_leaf_function = true;
    non_mono.sideband.frame_size_bytes = 0;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.instructions = {
        "(set (reg:SF 32 $f0) (plus:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))",
        "(set (mem:SI (plus:SI (reg:SI 5 a1) (const_int 4))) (reg:SI 14 t6))",
        "(set (reg:SI 8 t0) (mem:SI (reg:SI 4 a0)))",
        "(set (reg:SI 9 t1) (mem:SI (reg:SI 6 a2)))",
        "(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (const_int 1)))",
        "(set (reg:SI 8 t0) (xor:SI (reg:SI 8 t0) (const_int 3)))",
        "(set (reg:SI 9 t1) (plus:SI (reg:SI 9 t1) (reg:SI 8 t0)))",
        "(set (reg:SF 34 $f2) (plus:SF (reg:SF 32 $f0) (reg:SF 46 $f14)))",
        "(set (mem:SI (reg:SI 7 a3)) (reg:SI 9 t1))",
        "(set (reg/i:SI 2 v0) (mem:SI (plus:SI (reg:SI 7 a3) (const_int 4))))",
        "(use (reg/i:SI 2 v0))",
        "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
    };
    b0.SyncRtlInsnsFromInstructions();
    non_mono.rpo_blocks = {std::move(b0)};
    std::vector<ChoicePoint> nm_choices;
    ApplyStage2MemAliasChoices(&non_mono, o2_prof, {}, &nm_choices);
    for (const ChoicePoint& cp : nm_choices) {
      for (size_t alt = 1; alt < cp.num_alternatives; ++alt) {
        RtlControlFlowGraph alt_cfg = non_mono;
        StageAssignments asgn;
        asgn[cp.choice_id] = alt;
        ApplyStage2MemAliasChoices(&alt_cfg, o2_prof, asgn, nullptr);
        EXPECT_EQ(alt_cfg.FormatSummary().find("mem/v:"), std::string::npos)
            << alt_cfg.FormatSummary();
      }
    }
  }
}

TEST(SchedStage0AttributionTest,
     RestoreInheritedMdOutputSpillDeadNotesSiAndDiDirectAndCopyPositiveAndNegative) {
  // Mirrors `reload1.c:2352, 5186-5356, 6217-6437` + `config/mips/mips.c:5582-5629`
  // + `sched.c:2095-2102`: verify widened `SImode` (`lo`/`hi`) and `DImode`
  // direct-inherited and copy-inherited write-only MD output-reload spill stores
  // upgrade `(REG_DEAD R)` -> `(REG_DEAD (mem:M [sp+off]))` on the dying consumer,
  // while rejecting read-back slots, misaligned slots, and non-MD producers.
  const CompilationProfile mips1_o2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"}};

  // Positive 1: `SImode` `mulsi3_internal` (`lo`) -> `mflo $s1` -> interleaved insn ->
  // `sw $s1, 44($sp)` (never read) -> direct-inherited `addu $a0, $a0, $s1 (REG_DEAD $s1)`.
  auto build_si_direct = [](int64_t slot_off, bool include_md_prod, bool read_slot_later) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 48;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30};
    std::vector<std::string> insns = {
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -88)))",
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 16 s0))",
    };
    if (include_md_prod) {
      insns.push_back(
          "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 7 a3) (reg:SI 2 v0))) "
          "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )");
    }
    insns.push_back("(set (reg:SI 17 s1) (reg:SI 65 lo))");
    insns.push_back("(set (reg:SI 12 t4) (plus:SI (reg:SI 12 t4) (const_int 1)))");
    insns.push_back("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int " + std::to_string(slot_off) +
                    "))) (reg:SI 17 s1))");
    insns.push_back(
        "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (reg:SI 17 s1))) "
        "(expr_list:REG_DEAD (reg:SI 17 s1) (nil))");
    if (read_slot_later) {
      insns.push_back("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int " +
                      std::to_string(slot_off) + "))))");
    }
    insns.push_back("(set (reg/i:SI 2 v0) (reg:SI 4 a0))");
    insns.push_back("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks.push_back(RtlBasicBlock{.id = 0, .instructions = std::move(insns)});
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    return cfg;
  };

  {
    RtlControlFlowGraph pos = build_si_direct(44, /*include_md_prod=*/true,
                                              /*read_slot_later=*/false);
    const HardRegDataflowResult df = RunHardRegDataflow(pos, &mips1_o2);
    NormalizeStage0PostReloadRegNotes(&pos, df, mips1_o2, /*strip_jump2_consumed_deaths=*/false);
    const std::string sum = pos.FormatSummary();
    EXPECT_NE(sum.find("REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44)))"),
              std::string::npos)
        << sum;
    EXPECT_EQ(sum.find("REG_DEAD (reg:SI 17 s1)"), std::string::npos) << sum;
  }

  // Positive 2: `SImode` `smulsi3_highpart` (`hi`) copy-inherited via `move $t0, $s1`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 48;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30};
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -88)))",
                "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 16 s0))",
                "(parallel[ (set (reg:SI 64 hi) (truncate:SI (lshiftrt:DI (mult:DI "
                "(sign_extend:DI (reg:SI 4 a0)) (sign_extend:DI (reg:SI 5 a1))) "
                "(const_int 32)))) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] )",
                "(set (reg:SI 17 s1) (reg:SI 64 hi))",
                "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 17 s1))",
                "(set (reg:SI 8 t0) (reg:SI 17 s1)) (expr_list:REG_DEAD (reg:SI 17 s1) (nil))",
                "(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (reg:SI 6 a2)))",
                "(set (reg/i:SI 2 v0) (reg:SI 8 t0))",
                "(use (reg/i:SI 2 v0))",
            },
    });
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &mips1_o2);
    NormalizeStage0PostReloadRegNotes(&cfg, df, mips1_o2, /*strip_jump2_consumed_deaths=*/false);
    const std::string sum = cfg.FormatSummary();
    EXPECT_NE(sum.find("REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44)))"),
              std::string::npos)
        << sum;
    EXPECT_EQ(sum.find("REG_DEAD (reg:SI 17 s1)"), std::string::npos) << sum;
  }

  // Positive 3: `DImode` `mulsidi3_internal` (`hi`) direct-inherited across separated insns.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19};
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))",
                "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 16 s0))",
                "(parallel[ (set (reg:DI 64 hi) (mult:DI (sign_extend:DI (reg:SI 4 a0)) "
                "(sign_extend:DI (reg:SI 5 a1)))) (clobber (reg:SI 66 accum)) ] )",
                "(set (reg:DI 16 s0) (reg:DI 64 hi))",
                "(set (reg:SI 12 t4) (plus:SI (reg:SI 12 t4) (const_int 1)))",
                "(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:DI 16 s0))",
                "(parallel[ (set (reg:DI 2 v0) (plus:DI (reg:DI 2 v0) (reg:DI 16 s0))) "
                "(clobber (reg:SI 9 t1)) ] ) (expr_list:REG_DEAD (reg:DI 16 s0) (nil))",
                "(use (reg/i:DI 2 v0))",
            },
    });
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &mips1_o2);
    NormalizeStage0PostReloadRegNotes(&cfg, df, mips1_o2, /*strip_jump2_consumed_deaths=*/false);
    const std::string sum = cfg.FormatSummary();
    EXPECT_NE(sum.find("REG_DEAD (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16)))"),
              std::string::npos)
        << sum;
    EXPECT_EQ(sum.find("REG_DEAD (reg:DI 16 s0)"), std::string::npos) << sum;
  }

  // Negative 1: later read of `44($sp)` suppresses upgrading `REG_DEAD $s1`.
  {
    RtlControlFlowGraph neg = build_si_direct(44, /*include_md_prod=*/true,
                                              /*read_slot_later=*/true);
    const HardRegDataflowResult df = RunHardRegDataflow(neg, &mips1_o2);
    NormalizeStage0PostReloadRegNotes(&neg, df, mips1_o2, /*strip_jump2_consumed_deaths=*/false);
    EXPECT_EQ(neg.FormatSummary().find("REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44)))"),
              std::string::npos)
        << neg.FormatSummary();
  }

  // Negative 2: misaligned `sp+40` (`40 % 8 != 8 - 4`) is NOT a big-endian `align == -1`
  // `SImode` spill slot and must NOT be upgraded.
  {
    RtlControlFlowGraph neg = build_si_direct(40, /*include_md_prod=*/true,
                                              /*read_slot_later=*/false);
    const HardRegDataflowResult df = RunHardRegDataflow(neg, &mips1_o2);
    NormalizeStage0PostReloadRegNotes(&neg, df, mips1_o2, /*strip_jump2_consumed_deaths=*/false);
    EXPECT_EQ(neg.FormatSummary().find("REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40)))"),
              std::string::npos)
        << neg.FormatSummary();
  }

  // Negative 3: missing prior matching MD producer suppresses upgrading `REG_DEAD $s1`.
  {
    RtlControlFlowGraph neg = build_si_direct(44, /*include_md_prod=*/false,
                                              /*read_slot_later=*/false);
    const HardRegDataflowResult df = RunHardRegDataflow(neg, &mips1_o2);
    NormalizeStage0PostReloadRegNotes(&neg, df, mips1_o2, /*strip_jump2_consumed_deaths=*/false);
    EXPECT_EQ(neg.FormatSummary().find("REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44)))"),
              std::string::npos)
        << neg.FormatSummary();
  }

  // B1 Positive & Negative 1: `$fp` (`reg 30`) store is upgraded ONLY when
  // `frame_pointer_needed == true`, and rejected when `frame_pointer_needed == false`.
  auto build_fp_base_case = [](bool fp_needed) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_pointer_needed = fp_needed;
    cfg.sideband.frame_size_bytes = 48;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30};
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -88)))",
                "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 16 s0))",
                "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))) (reg:SI 30 $fp))",
                "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 7 a3) (reg:SI 2 v0))) "
                "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )",
                "(set (reg:SI 17 s1) (reg:SI 65 lo))",
                "(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 44))) (reg:SI 17 s1))",
                "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (reg:SI 17 s1))) "
                "(expr_list:REG_DEAD (reg:SI 17 s1) (nil))",
                "(set (reg/i:SI 2 v0) (reg:SI 4 a0))",
                "(use (reg/i:SI 2 v0))",
            },
    });
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    return cfg;
  };
  {
    RtlControlFlowGraph pos_fp = build_fp_base_case(/*fp_needed=*/true);
    const HardRegDataflowResult df = RunHardRegDataflow(pos_fp, &mips1_o2);
    NormalizeStage0PostReloadRegNotes(&pos_fp, df, mips1_o2, /*strip_jump2_consumed_deaths=*/false);
    EXPECT_NE(
        pos_fp.FormatSummary().find("REG_DEAD (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 44)))"),
        std::string::npos)
        << pos_fp.FormatSummary();
  }
  {
    RtlControlFlowGraph neg_fp = build_fp_base_case(/*fp_needed=*/false);
    const HardRegDataflowResult df = RunHardRegDataflow(neg_fp, &mips1_o2);
    NormalizeStage0PostReloadRegNotes(&neg_fp, df, mips1_o2, /*strip_jump2_consumed_deaths=*/false);
    EXPECT_EQ(
        neg_fp.FormatSummary().find("REG_DEAD (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 44)))"),
        std::string::npos)
        << neg_fp.FormatSummary();
  }

  // B1 Negative 2: store at `off_tmp >= min_prologue_save_off` (`sp+60 >= 48`) is rejected.
  {
    RtlControlFlowGraph neg_hi = build_si_direct(60, /*include_md_prod=*/true,
                                                 /*read_slot_later=*/false);
    const HardRegDataflowResult df = RunHardRegDataflow(neg_hi, &mips1_o2);
    NormalizeStage0PostReloadRegNotes(&neg_hi, df, mips1_o2, /*strip_jump2_consumed_deaths=*/false);
    EXPECT_EQ(
        neg_hi.FormatSummary().find("REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60)))"),
        std::string::npos)
        << neg_hi.FormatSummary();
  }

  // B2 Negative: `mv < s2` with intervening overwrite of `r_in` rejects Path (a).
  {
    RtlControlFlowGraph neg_mv;
    neg_mv.pass = RtlPassKind::kDbr;
    neg_mv.sideband.frame_size_bytes = 32;
    neg_mv.sideband.saved_gpr_regnos = {16, 17, 18, 19};
    neg_mv.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))",
                "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 16 s0))",
                "(parallel[ (set (reg:DI 64 hi) (mult:DI (sign_extend:DI (reg:SI 4 a0)) "
                "(sign_extend:DI (reg:SI 5 a1)))) (clobber (reg:SI 66 accum)) ] )",
                "(set (reg:DI 16 s0) (reg:DI 64 hi))",
                "(set (reg:DI 2 v0) (reg:DI 16 s0))",
                "(set (reg:SI 2 v0) (const_int 5))",
                "(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:DI 16 s0)) "
                "(expr_list:REG_DEAD (reg:DI 16 s0) (nil))",
                "(parallel[ (set (reg:DI 2 v0) (plus:DI (reg:DI 2 v0) (reg:DI 18 s2))) "
                "(clobber (reg:SI 9 t1)) ] )",
                "(use (reg/i:DI 2 v0))",
            },
    });
    neg_mv.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    const HardRegDataflowResult df = RunHardRegDataflow(neg_mv, &mips1_o2);
    NormalizeStage0PostReloadRegNotes(&neg_mv, df, mips1_o2, /*strip_jump2_consumed_deaths=*/false);
    EXPECT_EQ(
        neg_mv.FormatSummary().find("REG_DEAD (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16)))"),
        std::string::npos)
        << neg_mv.FormatSummary();
  }

  // B2 Positive 1: conditional-branch consumer (`beq $s1, $0, L1`) upgrades `REG_DEAD $s1`
  // to `REG_DEAD (mem:SI [sp+44])`.
  {
    RtlControlFlowGraph pos_br;
    pos_br.pass = RtlPassKind::kDbr;
    pos_br.sideband.frame_size_bytes = 48;
    pos_br.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30};
    pos_br.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -88)))",
                "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 16 s0))",
                "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 7 a3) (reg:SI 2 v0))) "
                "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )",
                "(set (reg:SI 17 s1) (reg:SI 65 lo))",
                "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 17 s1))",
                "(set (pc) (if_then_else (eq:SI (reg:SI 17 s1) (const_int 0)) "
                "(label_ref L1) (pc))) (expr_list:REG_DEAD (reg:SI 17 s1) (nil))",
            },
        .successors = {1},
    });
    pos_br.rpo_blocks.push_back(RtlBasicBlock{
        .id = 1,
        .instructions = {"(set (reg/i:SI 2 v0) (const_int 1))", "(use (reg/i:SI 2 v0))"},
        .predecessors = {0},
        .has_label = true,
    });
    pos_br.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    pos_br.rpo_blocks[1].SyncRtlInsnsFromInstructions();
    const HardRegDataflowResult df = RunHardRegDataflow(pos_br, &mips1_o2);
    NormalizeStage0PostReloadRegNotes(&pos_br, df, mips1_o2, /*strip_jump2_consumed_deaths=*/false);
    const std::string sum = pos_br.FormatSummary();
    EXPECT_NE(sum.find("REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44)))"),
              std::string::npos)
        << sum;
    EXPECT_EQ(sum.find("REG_DEAD (reg:SI 17 s1)"), std::string::npos) << sum;
  }

  // B2 Positive 2: direct-inherited RMW consumer (`addu $s1, $s1, $a0`, no `REG_DEAD $s1`
  // from Stage 0 liveness and no subsequent writeback to `44($sp)`) inserts
  // `REG_DEAD (mem:SI [sp+44])`.
  {
    RtlControlFlowGraph pos_rmw;
    pos_rmw.pass = RtlPassKind::kDbr;
    pos_rmw.sideband.frame_size_bytes = 48;
    pos_rmw.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30};
    pos_rmw.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -88)))",
                "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 16 s0))",
                "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 7 a3) (reg:SI 2 v0))) "
                "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )",
                "(set (reg:SI 17 s1) (reg:SI 65 lo))",
                "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 17 s1))",
                "(set (reg:SI 17 s1) (plus:SI (reg:SI 17 s1) (reg:SI 4 a0)))",
                "(set (reg/i:SI 2 v0) (reg:SI 17 s1))",
                "(use (reg/i:SI 2 v0))",
            },
    });
    pos_rmw.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    const HardRegDataflowResult df = RunHardRegDataflow(pos_rmw, &mips1_o2);
    NormalizeStage0PostReloadRegNotes(&pos_rmw, df, mips1_o2,
                                      /*strip_jump2_consumed_deaths=*/false);
    const std::string sum = pos_rmw.FormatSummary();
    EXPECT_NE(sum.find("REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44)))"),
              std::string::npos)
        << sum;
  }
}

// Mirrors `combine.c:10831-10846` + `global.c:924-988` (`find_reg`):
// `MaybeInsertStage0DeadLoopCombineUse` recovers a dead
// `(use (reg:SI 16 s0)) (REG_DEAD (reg:SI 16 s0))` at a single-predecessor
// labeled block head for an escaping callee-saved web (including in-place RMW
// updates and excluding `B0` prologue saves) when a strict CFG ancestor has a
// `CALL_INSN` and a caller-saved register is free across the web (positive),
// while suppressing insertion when no ancestor call exists (negative 1) or
// when a non-RMW clobber breaks the single-web invariant (negative 2).
TEST(SchedStage0AttributionTest,
     MaybeInsertStage0DeadLoopCombineUseSinglePredRmwCalleeSavedAndB0PrologueGuard) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto run_case = [&](bool ancestor_has_call, bool non_rmw_overwrite) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 31 ra))");
    // B0 prologue save of `$s0`: must NOT count as a real touch blocking `$s0`.
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 17 s1))");
    b0.AddPatternOnly("(set (reg:SI 17 s1) (reg:SI 4 a0))");
    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    b1.successors = {2};
    if (ancestor_has_call) {
      b1.AddPatternOnly(
          "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"ext_f\"))) "
          "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    } else {
      b1.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 3)))");
    }
    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {1};
    b2.successors = {3};
    b2.AddPatternOnly("(set (reg:SI 16 s0) (const_int 1))");
    b2.AddPatternOnly(non_rmw_overwrite
                          ? "(set (reg:SI 16 s0) (reg:SI 2 v0))"
                          : "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 2 v0)))");
    RtlBasicBlock b3;
    b3.id = 3;
    b3.has_label = true;
    b3.predecessors = {2};
    b3.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 17 s1)))");
    b3.AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2), std::move(b3)};
    for (auto& blk : cfg.rpo_blocks) blk.SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    const bool inserted = MaybeInsertStage0DeadLoopCombineUse(&cfg, df, o2_prof);
    return std::make_pair(inserted, cfg.rpo_blocks[2].instructions);
  };

  {
    const auto [inserted, b1_insns] =
        run_case(/*ancestor_has_call=*/true, /*non_rmw_overwrite=*/false);
    EXPECT_TRUE(inserted);
    ASSERT_FALSE(b1_insns.empty());
    EXPECT_EQ(b1_insns[0], "(use (reg:SI 16 s0)) (expr_list:REG_DEAD (reg:SI 16 s0) (nil))");
  }
  {
    const auto [inserted, b1_insns] =
        run_case(/*ancestor_has_call=*/false, /*non_rmw_overwrite=*/false);
    EXPECT_FALSE(inserted);
    EXPECT_EQ(b1_insns[0].find("(use (reg:SI 16 s0))"), std::string::npos);
  }
  {
    const auto [inserted, b1_insns] =
        run_case(/*ancestor_has_call=*/true, /*non_rmw_overwrite=*/true);
    EXPECT_FALSE(inserted);
    EXPECT_EQ(b1_insns[0].find("(use (reg:SI 16 s0))"), std::string::npos);
  }

  // B5 Negative + Positive control: caller-saved web `$a3` (`7`) defined in
  // labeled non-loop block B2 inside an enclosing loop `B1 -> B2 -> B3 -> B1`
  // where latch B3 reads `$a3` (so `$a3` is live-in at B3) and then executes a
  // post-use `CALL_INSN` before looping back to B1 must NOT insert
  // `(use (reg:SI 7 a3))` at B2 (negative), whereas without the post-use call
  // in B3 it DOES insert `(use (reg:SI 7 a3))` (positive control).
  auto run_enclosing_loop_latch_call = [&](bool latch_has_post_use_call) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 17 s1))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 4 a0))");
    b0.AddPatternOnly("(set (reg:SI 17 s1) (reg:SI 5 a1))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (const_int 1))");
    b0.AddPatternOnly("(set (reg:SI 3 v1) (const_int 2))");
    b0.AddPatternOnly("(set (reg:SI 6 a2) (const_int 3))");
    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0, 3};
    b1.successors = {2};
    b1.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (const_int 1)))");
    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {1};
    b2.successors = {3};
    b2.AddPatternOnly("(set (reg:SI 7 a3) (plus:SI (reg:SI 16 s0) (const_int 9)))");
    RtlBasicBlock b3;
    b3.id = 3;
    b3.has_label = true;
    b3.predecessors = {2};
    b3.successors = {1, 4};
    b3.AddPatternOnly("(set (reg:SI 17 s1) (plus:SI (reg:SI 17 s1) (reg:SI 7 a3)))");
    if (latch_has_post_use_call) {
      b3.AddPatternOnly(
          "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"ext_f\"))) "
          "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    }
    b3.AddPatternOnly(
        "(set (pc) (if_then_else (lt:SI (reg:SI 16 s0) (const_int 10)) (label_ref L1) (pc)))");
    RtlBasicBlock b4;
    b4.id = 4;
    b4.has_label = true;
    b4.predecessors = {3};
    b4.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 17 s1))");
    b4.AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2), std::move(b3), std::move(b4)};
    for (auto& blk : cfg.rpo_blocks) blk.SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    const bool inserted = MaybeInsertStage0DeadLoopCombineUse(&cfg, df, o2_prof);
    return std::make_pair(inserted, cfg.rpo_blocks[2].instructions);
  };
  {
    const auto [inserted, b2_insns] =
        run_enclosing_loop_latch_call(/*latch_has_post_use_call=*/true);
    EXPECT_FALSE(inserted);
    EXPECT_EQ(b2_insns[0].find("(use (reg:SI 7 a3))"), std::string::npos);
  }
  {
    const auto [inserted, b2_insns] =
        run_enclosing_loop_latch_call(/*latch_has_post_use_call=*/false);
    EXPECT_TRUE(inserted);
    EXPECT_EQ(b2_insns[0], "(use (reg:SI 7 a3)) (expr_list:REG_DEAD (reg:SI 7 a3) (nil))");
  }
}

TEST(SchedStage0AttributionTest, IncomingArgSpillStoreAndWiderSubregRmwDeadNotes) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};

  // 1. `CollectStage0SpilledIncomingArgOffsets` (`reload1.c:5641-6639`,
  //    `config/mips/mips.md:3037-3539`): an incoming stack-argument load in
  //    `b > 0` into a spill-load register whose sole consumer is an output
  //    reload store to a proven spill slot MUST NOT be attributed as a spilled
  //    incoming argument (positive: no spurious `REG_DEAD (mem [sp+64])`).
  //    When the load feeds a non-spill consumer, it IS attributed (negative).
  auto add_full_prologue = [](RtlBasicBlock* b0) {
    b0->AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -96)))");
    b0->AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 92))) (reg:SI 31 ra))");
    b0->AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 88))) (reg:SI 30 $fp))");
    b0->AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 84))) (reg:SI 23 s7))");
    b0->AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80))) (reg:SI 22 s6))");
    b0->AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))) (reg:SI 21 s5))");
    b0->AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))) (reg:SI 20 s4))");
    b0->AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))) (reg:SI 19 s3))");
    b0->AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))) (reg:SI 18 s2))");
    b0->AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 17 s1))");
    b0->AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))) (reg:SI 16 s0))");
  };
  auto add_full_epilogue = [](RtlBasicBlock* b1) {
    b1->AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 92))))");
    b1->AddPatternOnly("(set (reg:SI 30 $fp) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 88))))");
    b1->AddPatternOnly("(set (reg:SI 23 s7) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 84))))");
    b1->AddPatternOnly("(set (reg:SI 22 s6) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80))))");
    b1->AddPatternOnly("(set (reg:SI 21 s5) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))))");
    b1->AddPatternOnly("(set (reg:SI 20 s4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))))");
    b1->AddPatternOnly("(set (reg:SI 19 s3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))))");
    b1->AddPatternOnly("(set (reg:SI 18 s2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))))");
    b1->AddPatternOnly("(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))))");
    b1->AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))))");
    b1->AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 96)))");
    b1->AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
  };

  enum class IncomingArgCase {
    kSpillStoreOnly,
    kNonSpillConsumer,
    kSpillStoreThenOtherBlockReload
  };
  auto run_incoming_arg = [&](IncomingArgCase kase) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 96;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {4, 5, 16, 17, 18, 19, 20, 21, 22, 23, 29, 30, 31};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    add_full_prologue(&b0);
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 4 a0))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    // Prove `$t0` (`8`) is a spill-load register on proven spill slot `[sp+28]`.
    b1.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    b1.AddPatternOnly(
        "(set (reg:SI 16 s0) (plus:SI (reg:SI 8 t0) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    // Incoming stack argument at `[sp+112]` (`>= tsize(96) + 16 = 112`).
    b1.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 112))))");
    if (kase == IncomingArgCase::kSpillStoreOnly) {
      b1.AddPatternOnly(
          "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 8 t0)) "
          "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
      b1.AddPatternOnly("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
      b1.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 9 t1))) "
          "(expr_list:REG_DEAD (reg:SI 16 s0) (expr_list:REG_DEAD (reg:SI 9 t1) (nil)))");
      b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
      add_full_epilogue(&b1);
      b1.SyncRtlInsnsFromInstructions();
      cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    } else if (kase == IncomingArgCase::kNonSpillConsumer) {
      b1.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 8 t0))) "
          "(expr_list:REG_DEAD (reg:SI 16 s0) (expr_list:REG_DEAD (reg:SI 8 t0) (nil)))");
      b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
      add_full_epilogue(&b1);
      b1.SyncRtlInsnsFromInstructions();
      cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    } else {
      // Evidence-neutral copy-to-spill-slot in B1 + genuine spill-register
      // reload consumer of the same incoming argument `[sp+112]` in B2.
      cfg.sideband.basic_block_live_at_start[2] = {16, 17, 18, 19, 20, 21, 22, 23, 29, 30, 31};
      b1.successors = {2};
      b1.AddPatternOnly(
          "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 8 t0)) "
          "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
      b1.SyncRtlInsnsFromInstructions();

      RtlBasicBlock b2;
      b2.id = 2;
      b2.has_label = true;
      b2.predecessors = {1};
      b2.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 112))))");
      b2.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 8 t0))) "
          "(expr_list:REG_DEAD (reg:SI 16 s0) (expr_list:REG_DEAD (reg:SI 8 t0) (nil)))");
      b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
      add_full_epilogue(&b2);
      b2.SyncRtlInsnsFromInstructions();
      cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    }

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    if (kase == IncomingArgCase::kSpillStoreThenOtherBlockReload) {
      return std::make_pair(cfg.rpo_blocks[2].instructions[0], cfg.rpo_blocks[2].instructions[1]);
    }
    return std::make_pair(cfg.rpo_blocks[1].instructions[2], cfg.rpo_blocks[1].instructions[3]);
  };
  {
    const auto [ld_insn, st_insn] = run_incoming_arg(IncomingArgCase::kSpillStoreOnly);
    EXPECT_EQ(ld_insn.find("REG_DEAD"), std::string::npos) << ld_insn;
    EXPECT_EQ(st_insn.find("REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 112)))"),
              std::string::npos)
        << st_insn;
  }
  {
    const auto [ld_insn, use_insn] = run_incoming_arg(IncomingArgCase::kNonSpillConsumer);
    EXPECT_NE(use_insn.find("REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 112)))"),
              std::string::npos)
        << use_insn;
  }
  {
    const auto [ld_insn, use_insn] =
        run_incoming_arg(IncomingArgCase::kSpillStoreThenOtherBlockReload);
    EXPECT_NE(use_insn.find("REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 112)))"),
              std::string::npos)
        << use_insn;
  }

  // 2. `AttachStage0SplitLocalToGlobalRmwRegDeadNotes` +
  //    `HasStage0OnlyUnpinnedReadsOfMask` (`flow.c:2506-2515`,
  //    `reload1.c:2309-2326`, `sched.c:2872-2907`, `final.c:alter_subreg`):
  //    an `SImode` set overwriting word 1 (`$t1` = `9`, exercising `read_hr !=
  //    hr`) of a dying 32-bit `DImode` pair `(subreg:SI (reg:DI 8 t0) 1)` after
  //    an earlier `SImode` read of word 0 (`$t0` = `8`, exercising
  //    `compatible_di_word_read`) attaches `(REG_DEAD (reg:DI 8 t0))`
  //    (positive). When word 0 (`$t0`) remains live after the step, when a
  //    later insn reads `(reg:DI 8 t0)` (in-place multi-word subreg RMW), OR
  //    when the insn already carries an overlapping partial-word `REG_DEAD`
  //    note (`(reg:SI 8 t0)`), it MUST NOT attach a duplicate
  //    `(REG_DEAD (reg:DI 8 t0))` (negatives).
  enum class SubregRmwCase { kDying, kOtherWordLive, kLaterWideRead, kAlreadyHasPartialDead };
  auto run_wider_subreg_rmw = [&](SubregRmwCase kase) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:DI 8 t0) (mem:DI (reg:SI 4 a0)))");
    b0.AddPatternOnly("(set (reg:SI 10 t2) (plus:SI (reg:SI 8 t0) (const_int 1)))");
    if (kase == SubregRmwCase::kAlreadyHasPartialDead) {
      b0.AddPatternOnly(
          "(set (reg:SI 9 t1) (plus:SI (subreg:SI (reg:DI 8 t0) 1) (reg:SI 5 a1))) "
          "(expr_list:REG_DEAD (reg:SI 8 t0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))");
    } else {
      b0.AddPatternOnly(
          "(set (reg:SI 9 t1) (plus:SI (subreg:SI (reg:DI 8 t0) 1) (reg:SI 5 a1))) "
          "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    }
    if (kase == SubregRmwCase::kDying || kase == SubregRmwCase::kAlreadyHasPartialDead) {
      b0.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 10 t2) (reg:SI 9 t1))) "
          "(expr_list:REG_DEAD (reg:SI 10 t2) (expr_list:REG_DEAD (reg:SI 9 t1) (nil)))");
      b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    } else if (kase == SubregRmwCase::kOtherWordLive) {
      b0.AddPatternOnly("(set (reg:SI 10 t2) (plus:SI (reg:SI 10 t2) (reg:SI 8 t0)))");
      b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 10 t2) (reg:SI 9 t1)))");
      b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    } else {
      b0.AddPatternOnly("(set (reg/i:DI 2 v0) (plus:DI (reg:DI 8 t0) (reg:DI 8 t0)))");
      b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    }
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[0].instructions[2];
  };
  EXPECT_NE(run_wider_subreg_rmw(SubregRmwCase::kDying).find("REG_DEAD (reg:DI 8 t0)"),
            std::string::npos);
  EXPECT_EQ(run_wider_subreg_rmw(SubregRmwCase::kOtherWordLive).find("REG_DEAD (reg:DI 8 t0)"),
            std::string::npos);
  EXPECT_EQ(run_wider_subreg_rmw(SubregRmwCase::kLaterWideRead).find("REG_DEAD (reg:DI 8 t0)"),
            std::string::npos);
  EXPECT_EQ(
      run_wider_subreg_rmw(SubregRmwCase::kAlreadyHasPartialDead).find("REG_DEAD (reg:DI 8 t0)"),
      std::string::npos);

  // 3. Call-arg `read_hr != hr` subreg RMW (`(set (reg:SI 5 a1) (plus:SI
  //    (subreg:SI (reg:DI 4 a0) 1) (const_int 1)))` before a `CALL`): must
  //    bypass `TryHandleStage0DelaySlotOrCallArgRmw` so `live_after_step` on
  //    `a0` (bit 4) is checked before the call. Positive when the call reads
  //    only `a1` (`a0` dies); negative when the call also reads `a0`.
  auto run_call_arg_wider_subreg_rmw = [&](bool call_reads_a0) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.basic_block_live_at_start[0] = {6, 29, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:DI 4 a0) (mem:DI (reg:SI 6 a2)))");
    b0.AddPatternOnly("(set (reg:SI 5 a1) (plus:SI (subreg:SI (reg:DI 4 a0) 1) (const_int 1)))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    auto parse_use = [](absl::string_view s) { return ParsePatternAndNotes(s)->pattern; };
    b0.rtl_insns[2].has_explicit_call_fusage = true;
    b0.rtl_insns[2].call_fusage = {parse_use("(use (reg:SI 5 a1))")};
    if (call_reads_a0) {
      b0.rtl_insns[2].call_fusage.push_back(parse_use("(use (reg:SI 4 a0))"));
    }
    cfg.rpo_blocks = {std::move(b0)};

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[0].instructions[1];
  };
  EXPECT_NE(run_call_arg_wider_subreg_rmw(/*call_reads_a0=*/false).find("REG_DEAD (reg:DI 4 a0)"),
            std::string::npos);
  EXPECT_EQ(run_call_arg_wider_subreg_rmw(/*call_reads_a0=*/true).find("REG_DEAD (reg:DI 4 a0)"),
            std::string::npos);
}

TEST(SchedStage0AttributionTest,
     NormalizeStage0PostReloadRegNotesFollowsClobberForcedReloadOverrideAndSpillConstDead) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};

  // 1. Positive (in-order & `sched2`-hoisted reload-override copy,
  //    `reload1.c:5227-5238, 6102-6130`): an output-reload spill store
  //    `[sp+16] <- a2` inherited via clobber-forced `(set s6 a2)` into
  //    `(parallel [(set s4 (lshiftrt s6 v0)) (clobber a2)])` strips spurious
  //    `REG_DEAD s6` when `[sp+16]` is live-out and upgrades it to
  //    `REG_DEAD (mem:DI [sp+16])` when `[sp+16]` dies.
  auto run_override = [&](bool hoisted_before_store, bool slot_live_out, bool clobbers_a2,
                          bool intervening_slot_store = false) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -64)))");
    if (!slot_live_out) {
      // Earlier `[sp+16]` store+load so `[sp+16]` is a proven CFG spill slot
      // even when dead after the reload-override consumer.
      b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:DI 4 a0))");
      b0.AddPatternOnly("(set (reg:DI 22 s6) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))))");
      b0.AddPatternOnly(
          "(set (reg:DI 6 a2) (ior:DI (reg:DI 6 a2) (reg:DI 22 s6))) "
          "(expr_list:REG_DEAD (reg:DI 22 s6) (nil))");
    } else {
      b0.AddPatternOnly(
          "(set (reg:DI 6 a2) (ior:DI (reg:DI 6 a2) (reg:DI 2 v0))) "
          "(expr_list:REG_DEAD (reg:DI 2 v0) (nil))");
    }
    if (hoisted_before_store) {
      b0.AddPatternOnly("(set (reg:DI 22 s6) (reg:DI 6 a2))");
      b0.AddPatternOnly(
          "(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:DI 6 a2)) "
          "(expr_list:REG_DEAD (reg:DI 6 a2) (nil))");
    } else {
      b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:DI 6 a2))");
      b0.AddPatternOnly(
          "(set (reg:DI 22 s6) (reg:DI 6 a2)) (expr_list:REG_DEAD (reg:DI 6 a2) (nil))");
    }
    if (intervening_slot_store) {
      b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:DI 4 a0))");
    }
    const size_t cons_idx = b0.instructions.size();
    if (clobbers_a2) {
      b0.AddPatternOnly(
          "(parallel[ (set (reg:DI 20 s4) (lshiftrt:DI (reg:DI 22 s6) (reg:SI 2 v0))) "
          "(clobber (reg:SI 6 a2)) ] ) "
          "(expr_list:REG_DEAD (reg:DI 22 s6) (expr_list:REG_UNUSED (reg:SI 6 a2) (nil)))");
    } else {
      b0.AddPatternOnly(
          "(set (reg:DI 20 s4) (not:DI (reg:DI 22 s6))) (expr_list:REG_DEAD (reg:DI 22 s6) (nil))");
    }
    b0.AddPatternOnly("(set (reg/i:DI 2 v0) (reg:DI 20 s4))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    if (slot_live_out) {
      b1.AddPatternOnly("(set (reg:DI 22 s6) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))))");
      b1.AddPatternOnly(
          "(set (reg/i:DI 2 v0) (xor:DI (reg:DI 2 v0) (reg:DI 22 s6))) "
          "(expr_list:REG_DEAD (reg:DI 22 s6) (nil))");
    } else {
      b1.AddPatternOnly("(set (reg:DI 22 s6) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 8))))");
      b1.AddPatternOnly(
          "(set (reg/i:DI 2 v0) (xor:DI (reg:DI 2 v0) (reg:DI 22 s6))) "
          "(expr_list:REG_DEAD (reg:DI 22 s6) (nil))");
    }
    b1.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0), std::move(b1)};

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[0].instructions[cons_idx];
  };

  // Positive 1: in-order override copy, slot live-out -> strips `REG_DEAD s6`.
  const std::string in_order_live =
      run_override(/*hoisted_before_store=*/false, /*slot_live_out=*/true, /*clobbers_a2=*/true);
  EXPECT_EQ(in_order_live.find("REG_DEAD (reg:DI 22 s6)"), std::string::npos) << in_order_live;

  // Positive 2: `sched2`-hoisted override copy before store, slot live-out -> strips `REG_DEAD s6`.
  const std::string hoisted_live =
      run_override(/*hoisted_before_store=*/true, /*slot_live_out=*/true, /*clobbers_a2=*/true);
  EXPECT_EQ(hoisted_live.find("REG_DEAD (reg:DI 22 s6)"), std::string::npos) << hoisted_live;

  // Positive 3: `sched2`-hoisted override copy, slot dead after `copy_u` -> upgrades
  // `REG_DEAD s6` to `REG_DEAD (mem:DI [sp+16])`.
  const std::string hoisted_dead =
      run_override(/*hoisted_before_store=*/true, /*slot_live_out=*/false, /*clobbers_a2=*/true);
  EXPECT_EQ(hoisted_dead.find("REG_DEAD (reg:DI 22 s6)"), std::string::npos) << hoisted_dead;
  EXPECT_NE(hoisted_dead.find("REG_DEAD (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16)))"),
            std::string::npos)
      << hoisted_dead;

  // Negative 1: intervening store to `[sp+16]` between `s` and `copy_u` (making
  // stale `slot_live_after[16][s] == false` while `[sp+16]` is live after `copy_u`)
  // must strip `REG_DEAD s6` without spuriously attaching `REG_DEAD (mem:DI [sp+16])`.
  const std::string hoisted_intervening =
      run_override(/*hoisted_before_store=*/true, /*slot_live_out=*/true, /*clobbers_a2=*/true,
                   /*intervening_slot_store=*/true);
  EXPECT_EQ(hoisted_intervening.find("REG_DEAD (reg:DI 22 s6)"), std::string::npos)
      << hoisted_intervening;
  EXPECT_EQ(hoisted_intervening.find("REG_DEAD (mem:DI"), std::string::npos) << hoisted_intervening;

  // Negative 2: consumer does NOT clobber `a2` -> keeps `REG_DEAD s6`.
  const std::string neg_no_clobber =
      run_override(/*hoisted_before_store=*/true, /*slot_live_out=*/true, /*clobbers_a2=*/false);
  EXPECT_NE(neg_no_clobber.find("REG_DEAD (reg:DI 22 s6)"), std::string::npos) << neg_no_clobber;

  // 2. Positive & negative (`reload1.c:517-524, 5641-6130`): proven GPR spill
  //    reg loaded with `const_int` strips spurious `REG_DEAD`; non-spill GPR
  //    retains `REG_DEAD`.
  auto run_const_int_dead = [&](bool use_proven_spill_reg) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_size_bytes = 96;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -96)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 92))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 88))) (reg:SI 30 $fp))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 84))) (reg:SI 23 s7))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80))) (reg:SI 22 s6))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))) (reg:SI 21 s5))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))) (reg:SI 20 s4))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))) (reg:SI 19 s3))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))) (reg:SI 18 s2))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 17 s1))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 4 a0))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    b0.AddPatternOnly(
        "(set (reg:SI 5 a1) (plus:SI (reg:SI 5 a1) (reg:SI 16 s0))) "
        "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))");
    const std::string r = use_proven_spill_reg ? "(reg:SI 16 s0)" : "(reg:SI 8 t0)";
    b0.AddPatternOnly(absl::StrCat("(set ", r, " (const_int 1))"));
    const size_t ior_idx = b0.instructions.size();
    b0.AddPatternOnly(absl::StrCat("(set (reg/i:SI 2 v0) (ior:SI (reg:SI 5 a1) ", r,
                                   ")) (expr_list:REG_DEAD ", r, " (nil))"));
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[0].instructions[ior_idx];
  };
  const std::string pos_ci = run_const_int_dead(/*use_proven_spill_reg=*/true);
  EXPECT_EQ(pos_ci.find("REG_DEAD (reg:SI 16 s0)"), std::string::npos) << pos_ci;
  const std::string neg_ci = run_const_int_dead(/*use_proven_spill_reg=*/false);
  EXPECT_NE(neg_ci.find("REG_DEAD (reg:SI 8 t0)"), std::string::npos) << neg_ci;
}

TEST(SchedStage0AttributionTest,
     NormalizeStage0SpillNotesStripsRegDeadOnMdOutputReloadSecondarySpill) {
  // Mirrors `reload1.c:6490, 6583` (`emit_reload_insns`): a secondary stack
  // spill store fed by a primary `HI`/`LO` (`64`/`65`) MD output reload carries
  // no `REG_DEAD` note on its spill register, whereas a normal GPR-to-GPR copy
  // feeding a spill store keeps `REG_DEAD`.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips1", "-mcpu=r4000", "-Wa,-g"}};
  auto run_case = [&](bool from_md_lo) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.frame_pointer_needed = false;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (const_int 64)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))) (reg:SI 16 s0))");
    if (from_md_lo) {
      b0.AddPatternOnly(
          "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
          "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )");
      b0.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 65 lo))");
    } else {
      b0.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 4 a0))");
    }
    const size_t store_idx = b0.instructions.size();
    b0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 16 s0)) "
        "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 5 a1)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))))");
    b0.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))))");
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 64)))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[0].instructions[store_idx];
  };
  const std::string pos = run_case(/*from_md_lo=*/true);
  EXPECT_EQ(pos.find("REG_DEAD (reg:SI 16 s0)"), std::string::npos) << pos;
  const std::string neg = run_case(/*from_md_lo=*/false);
  EXPECT_NE(neg.find("REG_DEAD (reg:SI 16 s0)"), std::string::npos) << neg;
}

TEST(SchedStage0AttributionTest,
     AttributeSunkOutputReloadCrossedUnchangingLoadsHandlesParallelAndMdProducers) {
  // Mirrors `reload1.c:3716-3721, 3773-3778` (`compare_spill_regs`),
  // `config/mips/mips.h:1217-1238` (`GP_REG_LAST < FP_REG_FIRST < MD_REG_FIRST`),
  // `reload1.c:4757-4768, 4860, 6490, 6583`, and `sched.c:828, 852`:
  // 1. A `PARALLEL` output-spill producer (`mulsi3_internal` -> `s0`) + sunk
  //    `[sp+28] = s0` with an intervening `SUBREG` non-stack load via `s1`
  //    ordered after `s0` by a preceding `HI` MD output-reload reset barrier
  //    proves the non-stack load carries `/u` (`MEM_UNCHANGING_P`); without the
  //    MD reset barrier, when an earlier block touches `r_hi` before `r_lo`
  //    (with `prod` on `r_hi`), when a 3rd CFG spill reg exists, or when `src_r`
  //    is live-out without redefinition, the mutable load stays non-`/u`.
  // 2. A `LO` MD output reload `(set s0 lo)` + sunk `[sp+28] = s0` with a
  //    `must_follow_prod` non-stack load marks that load `/u`.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  struct RrCaseOpts {
    bool include_md_reset_barrier = true;
    bool reverse_b0_and_roles = false;
    bool add_third_spill_reg = false;
    bool make_src_live_out = false;
    bool narrow_si_def_for_di_store = false;
  };
  auto run_parallel_rr_case = [&](RrCaseOpts opts) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 48;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (const_int 96)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))) (reg:SI 17 s1))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))) (reg:SI 16 s0))");
    if (opts.reverse_b0_and_roles) {
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 17 s1))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12))) (reg:SI 16 s0))");
    } else {
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12))) (reg:SI 16 s0))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 17 s1))");
    }
    if (opts.add_third_spill_reg) {
      // Spill and reload a 3rd GPR (`t0`) in `b0` only (never touched in `b1`)
      // to verify CFG-wide `bank_spill_regs` rejects 3-register spill banks.
      b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 8 t0))");
      b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
      b0.AddPatternOnly("(set (reg:SI 5 a1) (plus:SI (reg:SI 5 a1) (reg:SI 8 t0)))");
    }
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    if (opts.make_src_live_out) {
      b1.successors = {2};
      cfg.sideband.basic_block_live_at_start[2] = {16, 29, 31};
    }
    b1.has_label = true;
    if (opts.include_md_reset_barrier) {
      b1.AddPatternOnly("(set (reg:DI 14 t6) (reg:DI 64 hi))");
    } else {
      b1.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12))))");
    }
    if (opts.reverse_b0_and_roles) {
      b1.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12))))");
      b1.AddPatternOnly(
          "(parallel[ (set (reg:SI 17 s1) (mult:SI (reg:SI 10 t2) (reg:SI 2 v0))) "
          "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] )");
    } else {
      b1.AddPatternOnly("(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
      b1.AddPatternOnly(
          "(parallel[ (set (reg:SI 16 s0) (mult:SI (reg:SI 10 t2) (reg:SI 2 v0))) "
          "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] )");
    }
    const size_t load_idx = b1.instructions.size();
    b1.AddPatternOnly(
        opts.reverse_b0_and_roles
            ? "(set (subreg:SI (reg:DI 4 a0) 1) (zero_extend:SI (mem:HI (reg:SI 16 s0))))"
            : "(set (subreg:SI (reg:DI 4 a0) 1) (zero_extend:SI (mem:HI (reg:SI 17 s1))))");
    if (opts.narrow_si_def_for_di_store) {
      b1.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:DI 16 s0))");
      b1.AddPatternOnly("(set (reg:DI 16 s0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))))");
    } else if (opts.reverse_b0_and_roles) {
      b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 17 s1))");
    } else {
      b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 16 s0))");
    }
    if (!opts.make_src_live_out) {
      if (!opts.narrow_si_def_for_di_store) {
        b1.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12))))");
        b1.AddPatternOnly("(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
      }
      b1.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 17 s1) (reg:SI 16 s0)))");
      b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
      b1.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))))");
      b1.AddPatternOnly("(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))))");
      b1.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 96)))");
      b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    }
    b1.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    if (opts.make_src_live_out) {
      RtlBasicBlock b2;
      b2.id = 2;
      b2.predecessors = {1};
      b2.has_label = true;
      b2.AddPatternOnly("(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
      b2.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 17 s1)))");
      b2.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12))))");
      b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
      b2.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))))");
      b2.AddPatternOnly("(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))))");
      b2.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 96)))");
      b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
      b2.SyncRtlInsnsFromInstructions();
      cfg.rpo_blocks.push_back(std::move(b2));
    }
    AttributeStage0PreEquivMemAliasAndVolatileFlags(&cfg, o2_prof);
    return cfg.rpo_blocks[1].instructions[load_idx];
  };
  const std::string pos_rr = run_parallel_rr_case(RrCaseOpts{});
  EXPECT_NE(pos_rr.find("(mem/u:HI"), std::string::npos) << pos_rr;
  const std::string neg_no_md = run_parallel_rr_case(RrCaseOpts{.include_md_reset_barrier = false});
  EXPECT_EQ(neg_no_md.find("(mem/u:HI"), std::string::npos) << neg_no_md;
  const std::string neg_rev_b0 = run_parallel_rr_case(RrCaseOpts{.reverse_b0_and_roles = true});
  EXPECT_EQ(neg_rev_b0.find("(mem/u:HI"), std::string::npos) << neg_rev_b0;
  const std::string neg_3reg = run_parallel_rr_case(RrCaseOpts{.add_third_spill_reg = true});
  EXPECT_EQ(neg_3reg.find("(mem/u:HI"), std::string::npos) << neg_3reg;
  const std::string neg_live_out = run_parallel_rr_case(RrCaseOpts{.make_src_live_out = true});
  EXPECT_EQ(neg_live_out.find("(mem/u:HI"), std::string::npos) << neg_live_out;
  const std::string neg_narrow_di =
      run_parallel_rr_case(RrCaseOpts{.narrow_si_def_for_di_store = true});
  EXPECT_EQ(neg_narrow_di.find("(mem/u:HI"), std::string::npos) << neg_narrow_di;

  // Positive 2: `LO` MD output reload `(set s0 lo)` -> sunk `[sp+28] = s0`
  // with `must_follow_prod` non-stack load `lw t2, 0(s7)`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.frame_pointer_needed = false;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (const_int 64)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 65 lo))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 4 a0) (reg:SI 10 t2))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )");
    const size_t load_idx = b0.instructions.size();
    b0.AddPatternOnly("(set (reg:SI 10 t2) (mem:SI (reg:SI 23 s7)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 10 t2)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))))");
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 64)))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    AttributeStage0PreEquivMemAliasAndVolatileFlags(&cfg, o2_prof);
    EXPECT_NE(cfg.rpo_blocks[0].instructions[load_idx].find("(mem/u:SI"), std::string::npos)
        << cfg.rpo_blocks[0].instructions[load_idx];
  }
}

TEST(SchedStage0AttributionTest, SpillRegDeleteOutputRmwNoDeadNotePositiveAndNegative) {
  // Positive + negatives for `CollectStage0NonDummyBlockSpillLoadRegs` guard in
  // `AttachStage0SplitLocalToGlobalRmwRegDeadNotes` /
  // `NormalizeStage0SpillAndCallerSaveNotes`:
  // - Positive: an in-place non-MEM RMW on proven non-dummy block spill reg
  //   `20 s4` (loaded from `[sp+32]` and read without overwriting) immediately
  //   followed by a proven spill store `[sp+32]` must NOT receive
  //   `(REG_DEAD (reg:DI 20 s4))`.
  // - Negative: when `4 a0`'s only spill load in the block is a
  //   `find_dummy_reload` (`4 a0 = [sp+48]; 4 a0 = 4 a0 + 10 t2; use 4 a0` —
  //   overwritten and kept live without a spill store), `4 a0` is excluded from
  //   `non_dummy_spill_load_regs` so an earlier in-place RMW on `4 a0` feeding
  //   a spill store still receives `(REG_DEAD (reg:SI 4 a0))`.
  CompilationProfile o1_prof;
  o1_prof.optimize_level = 1;
  o1_prof.c_flags = {"-O1"};
  auto run_rmw_spill_case = [&](bool dummy_reload_only) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 56;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.frame_pointer_needed = false;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (const_int 104)))");
    for (int r = 16; r <= 23; ++r) {
      b0.AddPatternOnly(
          absl::StrFormat("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int %d))) "
                          "(reg:SI %d))",
                          64 + 4 * (r - 16), r));
    }
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 96))) (reg:SI 30 $fp))");
    b0.AddPatternOnly("(set (reg:DI 18 s2) (reg:DI 4 a0))");
    b0.AddPatternOnly("(set (reg:DI 2 v0) (reg:DI 6 a2))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 20 s4) (lshiftrt:DI (reg:DI 18 s2) (const_int 3))) "
        "(clobber (reg:SI 4 a0)) ] )");
    const size_t rmw_idx = b0.instructions.size();
    b0.AddPatternOnly("(set (reg:DI 20 s4) (ior:DI (reg:DI 20 s4) (reg:DI 2 v0)))");
    b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:DI 20 s4))");
    b0.AddPatternOnly("(set (reg:DI 20 s4) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 32))))");
    if (dummy_reload_only) {
      b0.AddPatternOnly("(set (reg:DI 20 s4) (xor:DI (reg:DI 20 s4) (reg:DI 18 s2)))");
    }
    b0.AddPatternOnly("(set (reg/i:DI 2 v0) (reg:DI 20 s4))");
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b0.AddPatternOnly("(set (reg:SI 30 $fp) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 96))))");
    for (int r = 16; r <= 23; ++r) {
      b0.AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (mem:SI (plus:SI (reg:SI 29 sp) "
                          "(const_int %d))))",
                          r, 64 + 4 * (r - 16)));
    }
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 104)))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o1_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o1_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[0].instructions[rmw_idx];
  };
  {
    const std::string pos = run_rmw_spill_case(/*dummy_reload_only=*/false);
    EXPECT_EQ(pos.find("REG_DEAD (reg:DI 20 s4)"), std::string::npos) << pos;
  }
  {
    const std::string neg = run_rmw_spill_case(/*dummy_reload_only=*/true);
    EXPECT_NE(neg.find("REG_DEAD (reg:DI 20 s4)"), std::string::npos) << neg;
  }
  // Negative 2: a spill load into `5 a1` whose only consumer is a `call`
  // (`(set (reg:SI 5 a1) (mem:SI [sp+36])); (call ...)`) is an explicit call
  // argument copy rather than a `spill_regs[]` reload, so an earlier in-place
  // RMW on `5 a1` feeding `[sp+36]` must still carry `(REG_DEAD (reg:SI 5 a1))`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 56;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (const_int 80)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (reg:SI 5 a1) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 4))))");
    const size_t rmw_idx = b0.instructions.size();
    b0.AddPatternOnly("(set (reg:SI 5 a1) (plus:SI (reg:SI 5 a1) (const_int 20)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 5 a1))");
    b0.AddPatternOnly("(set (reg:SI 5 a1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))))");
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 80)))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o1_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o1_prof, /*strip_jump2_consumed_deaths=*/false);
    EXPECT_NE(cfg.rpo_blocks[0].instructions[rmw_idx].find("REG_DEAD (reg:SI 5 a1)"),
              std::string::npos)
        << cfg.rpo_blocks[0].instructions[rmw_idx];
  }
  // Negative 3: a spill load into `16 s0` that is read and escapes live-out of
  // `B0` into `B1` without being killed/redefined is an ordinary allocated
  // pseudo rather than a `spill_regs[]` reg, so an earlier in-place RMW on
  // `16 s0` feeding `[sp+16]` must still carry `(REG_DEAD (reg:SI 16 s0))`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.frame_pointer_needed = false;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (const_int 48)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 4))))");
    const size_t rmw_idx = b0.instructions.size();
    b0.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (const_int 7)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 16 s0) (const_int 1)))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 16 s0)))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))))");
    b1.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 48)))");
    b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b1.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o1_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o1_prof, /*strip_jump2_consumed_deaths=*/false);
    EXPECT_NE(cfg.rpo_blocks[0].instructions[rmw_idx].find("REG_DEAD (reg:SI 16 s0)"),
              std::string::npos)
        << cfg.rpo_blocks[0].instructions[rmw_idx];
  }
  // Negative 4 (`HasStage0EarlierSameBlockDef`): when the nearest prior def of
  // `20 s4:21 s5` is a `PARALLEL` that sets `20 s4` and `(clobber (reg:SI 21 s5))`
  // (all bits in `defs`, but `21 s5` absent from `explicit_sets`),
  // `HasStage0EarlierSameBlockDef` stops on that `CLOBBER` and returns `false`
  // rather than skipping past it to the earlier full `SET`, so the following
  // in-place `DI` RMW feeding `[sp+32]` keeps `(REG_DEAD (reg:DI 20 s4))`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 56;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.frame_pointer_needed = false;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (const_int 104)))");
    for (int r = 16; r <= 23; ++r) {
      b0.AddPatternOnly(
          absl::StrFormat("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int %d))) (reg:SI %d))",
                          64 + 4 * (r - 16), r));
    }
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 96))) (reg:SI 30 $fp))");
    b0.AddPatternOnly("(set (reg:DI 18 s2) (reg:DI 4 a0))");
    b0.AddPatternOnly("(set (reg:DI 2 v0) (reg:DI 6 a2))");
    b0.AddPatternOnly("(set (reg:DI 20 s4) (xor:DI (reg:DI 18 s2) (reg:DI 2 v0)))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 20 s4) (plus:SI (reg:SI 18 s2) (const_int 1))) "
        "(clobber (reg:SI 21 s5)) ] )");
    const size_t rmw_idx = b0.instructions.size();
    b0.AddPatternOnly("(set (reg:DI 20 s4) (ior:DI (reg:DI 20 s4) (reg:DI 2 v0)))");
    b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:DI 20 s4))");
    b0.AddPatternOnly("(set (reg:DI 20 s4) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 32))))");
    b0.AddPatternOnly("(set (reg/i:DI 2 v0) (reg:DI 20 s4))");
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b0.AddPatternOnly("(set (reg:SI 30 $fp) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 96))))");
    for (int r = 16; r <= 23; ++r) {
      b0.AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (mem:SI (plus:SI (reg:SI 29 sp) (const_int %d))))", r,
                          64 + 4 * (r - 16)));
    }
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 104)))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0)};
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o1_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o1_prof, /*strip_jump2_consumed_deaths=*/false);
    EXPECT_NE(cfg.rpo_blocks[0].instructions[rmw_idx].find("REG_DEAD (reg:DI 20 s4)"),
              std::string::npos)
        << cfg.rpo_blocks[0].instructions[rmw_idx];
  }
}

TEST(SchedStage0AttributionTest, RestoreStage0DivModUnusedRegDeadNotesPositiveAndNegative) {
  const CompilationProfile o2_prof{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"},
  };

  auto run_divmod = [&](absl::string_view parallel_pat, bool keep_a1_live) -> std::string {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 0;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.frame_pointer_needed = false;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly(std::string(parallel_pat));
    if (keep_a1_live) {
      b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 5 a1)))");
    }
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0)};
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[0].instructions[0];
  };

  // Positive 1: `divmodsi4` where `dst0 == in0` (`4 a0`) is `REG_UNUSED` and
  // `in1` (`5 a1`) dies -> restores `(REG_DEAD (reg:SI 4 a0))` before
  // `(REG_DEAD (reg:SI 5 a1))` and before `(REG_UNUSED (reg:SI 4 a0))`.
  {
    const std::string out = run_divmod(
        "(parallel[ "
        "(set (reg:SI 4 a0) (div:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(set (reg:SI 2 v0) (mod:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] ) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (expr_list:REG_UNUSED (reg:SI 4 a0) (nil)))",
        /*keep_a1_live=*/false);
    const size_t dead_a0 = out.find("REG_DEAD (reg:SI 4 a0)");
    const size_t dead_a1 = out.find("REG_DEAD (reg:SI 5 a1)");
    const size_t unused_a0 = out.find("REG_UNUSED (reg:SI 4 a0)");
    EXPECT_NE(dead_a0, std::string::npos) << out;
    EXPECT_NE(dead_a1, std::string::npos) << out;
    EXPECT_NE(unused_a0, std::string::npos) << out;
    EXPECT_LT(dead_a0, dead_a1) << out;
    EXPECT_LT(dead_a1, unused_a0) << out;
  }

  // Positive 2: `udivmodsi4` where `dst1 == in1` (`5 a1`) is `REG_UNUSED` and
  // `in0` (`4 a0`) dies -> restores `(REG_DEAD (reg:SI 5 a1))` after
  // `(REG_DEAD (reg:SI 4 a0))` and before `(REG_UNUSED (reg:SI 5 a1))`.
  {
    const std::string out = run_divmod(
        "(parallel[ "
        "(set (reg:SI 2 v0) (udiv:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(set (reg:SI 5 a1) (umod:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] ) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_UNUSED (reg:SI 5 a1) (nil)))",
        /*keep_a1_live=*/false);
    const size_t dead_a0 = out.find("REG_DEAD (reg:SI 4 a0)");
    const size_t dead_a1 = out.find("REG_DEAD (reg:SI 5 a1)");
    const size_t unused_a1 = out.find("REG_UNUSED (reg:SI 5 a1)");
    EXPECT_NE(dead_a0, std::string::npos) << out;
    EXPECT_NE(dead_a1, std::string::npos) << out;
    EXPECT_NE(unused_a1, std::string::npos) << out;
    EXPECT_LT(dead_a0, dead_a1) << out;
    EXPECT_LT(dead_a1, unused_a1) << out;
  }

  // Negative: `REG_UNUSED` output `9 t1` is not an input operand -> must NOT
  // fabricate `(REG_DEAD (reg:SI 9 t1))`.
  {
    const std::string out = run_divmod(
        "(parallel[ "
        "(set (reg:SI 9 t1) (div:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(set (reg:SI 2 v0) (mod:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] ) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_UNUSED (reg:SI 9 t1) (nil)))",
        /*keep_a1_live=*/true);
    EXPECT_NE(out.find("REG_UNUSED (reg:SI 9 t1)"), std::string::npos) << out;
    EXPECT_EQ(out.find("REG_DEAD (reg:SI 9 t1)"), std::string::npos) << out;
  }
}

TEST(SchedStage0AttributionTest, CollectStage0SpilledIncomingArgOffsetsB0NonBoundaryLiveNeutral) {
  const CompilationProfile o2_prof{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"},
  };

  auto run_case = [&](bool b0_reg_boundary_live, bool b1_also_reloads_arg) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.frame_pointer_needed = false;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (const_int 48)))");
    // Give lower call-used `$8 t0` a use in the function while staying free
    // across the `$13 t5` incoming-arg reload spans so `$13 t5` qualifies as a
    // zero-use spill-reload register when not boundary-live.
    b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (reg:SI 8 t0)) (expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    b0.AddPatternOnly("(set (reg:SI 13 t5) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))))");
    const size_t b0_cons_idx = b0.instructions.size();
    b0.AddPatternOnly(b0_reg_boundary_live
                          ? "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 13 t5)))"
                          : "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 13 t5))) "
                            "(expr_list:REG_DEAD (reg:SI 13 t5) (nil))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    if (b0_reg_boundary_live) {
      b1.AddPatternOnly(
          "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 13 t5))) "
          "(expr_list:REG_DEAD (reg:SI 13 t5) (nil))");
    }
    const size_t b1_cons_idx = b1.instructions.size() + 1;
    if (b1_also_reloads_arg) {
      b1.AddPatternOnly("(set (reg:SI 13 t5) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))))");
      b1.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 13 t5))) "
          "(expr_list:REG_DEAD (reg:SI 13 t5) (nil))");
    }
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 48)))");
    b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b1.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    return std::make_pair(
        cfg.rpo_blocks[0].instructions[b0_cons_idx],
        b1_also_reloads_arg ? cfg.rpo_blocks[1].instructions[b1_cons_idx] : std::string());
  };

  // Positive: B0 loads incoming arg `[sp+64]` into non-boundary-live `$13 t5`
  // (evidence-neutral on B0, not polluting `non_incoming_def_regs`), and B1
  // reloads `[sp+64]` into `$13 t5` -> `[sp+64]` is classified as a spilled
  // incoming arg, stripping `(REG_DEAD (reg:SI 13 t5))` on both consumers.
  {
    const auto [b0_out, b1_out] =
        run_case(/*b0_reg_boundary_live=*/false, /*b1_also_reloads_arg=*/true);
    EXPECT_EQ(b0_out.find("REG_DEAD (reg:SI 13 t5)"), std::string::npos) << b0_out;
    EXPECT_EQ(b1_out.find("REG_DEAD (reg:SI 13 t5)"), std::string::npos) << b1_out;
  }

  // Negative 1: when B0 is the only block loading `[sp+64]` (no `b > 0`
  // spill-reg reload), B0's pre-call load remains evidence-neutral and does NOT
  // promote `[sp+64]` into `spilled_incoming_arg_offsets`.
  {
    const auto [b0_out, unused_b1] =
        run_case(/*b0_reg_boundary_live=*/false, /*b1_also_reloads_arg=*/false);
    EXPECT_NE(b0_out.find("REG_DEAD (reg:SI 13 t5)"), std::string::npos) << b0_out;
  }

  // Negative 2: when `$13 t5` is live across the B0->B1 boundary, `[sp+64]` is
  // disqualified even though B1 also loads `[sp+64]` into `$13 t5`, so B1's
  // consumer retains `(REG_DEAD (reg:SI 13 t5))`.
  {
    const auto [unused_b0, b1_out] =
        run_case(/*b0_reg_boundary_live=*/true, /*b1_also_reloads_arg=*/true);
    EXPECT_NE(b1_out.find("REG_DEAD (reg:SI 13 t5)"), std::string::npos) << b1_out;
  }
}

TEST(SchedStage0AttributionTest, SpillLoadBeforeDiSignExtendWriteDoesNotStrandMemDeadNote) {
  // Mirrors `optabs.c:2441-2525` + `reload1.c:2362-2371`: `last_u_reads_di_pair`
  // must inspect ONLY read positions of `steps[last_u]`, never `SetDest()`.
  // - Negative: `(set (reg:DI 2 v0) (sign_extend:DI (reg:SI 2 v0)))` after an
  //   unrelated `$3 v1` write only WRITES `(reg:DI 2 v0)`, so `(REG_DEAD (mem:SI
  //   [sp+24]))` must NOT be stranded on the `SImode` spill load.
  // - Positive control: `(set (reg/i:DI 2 v0) (plus:DI (reg:DI 2 v0) ...))`
  //   genuinely READS `(reg:DI 2 v0)` after `$3 v1` is written, so `(REG_DEAD
  //   (mem:SI [sp+24]))` stays directly on the `SImode` spill load.
  const CompilationProfile o2_prof{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"},
  };

  auto run_case = [&](absl::string_view consumer_insn) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 56;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.frame_pointer_needed = false;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (const_int 104)))");
    for (int r = 16; r <= 23; ++r) {
      b0.AddPatternOnly(
          absl::StrFormat("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int %d))) (reg:SI %d))",
                          64 + 4 * (r - 16), r));
    }
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 96))) (reg:SI 30 $fp))");
    // Write `[sp+20]` (big-endian `SImode` spill slot) from a computed temp
    // while all callee-saved GPRs are saved, then reload it into `$2 v0`.
    b0.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 4 a0) (const_int 5)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 5 a1) (const_int 1)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 16 s0))");
    const size_t load_idx = b0.instructions.size();
    b0.AddPatternOnly("(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    b0.AddPatternOnly("(set (reg:SI 3 v1) (const_int 7))");
    const size_t cons_idx = b0.instructions.size();
    b0.AddPatternOnly(std::string(consumer_insn));
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b0.AddPatternOnly("(set (reg:SI 30 $fp) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 96))))");
    for (int r = 16; r <= 23; ++r) {
      b0.AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (mem:SI (plus:SI (reg:SI 29 sp) (const_int %d))))", r,
                          64 + 4 * (r - 16)));
    }
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 104)))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0)};
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    return std::make_pair(cfg.rpo_blocks[0].instructions[load_idx],
                          cfg.rpo_blocks[0].instructions[cons_idx]);
  };

  // Negative: `sign_extend:DI` only writes `(reg:DI 2 v0)` -> spill load must
  // NOT get `(REG_DEAD (mem:SI ...))`.
  {
    const auto [load_out, cons_out] = run_case(
        "(set (reg/i:DI 2 v0) (sign_extend:DI (reg:SI 2 v0))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    EXPECT_EQ(load_out.find("REG_DEAD (mem:SI"), std::string::npos) << load_out;
    EXPECT_NE(cons_out.find("REG_DEAD (mem:SI"), std::string::npos) << cons_out;
  }

  // Positive control: `plus:DI` genuinely reads `(reg:DI 2 v0)` -> `(REG_DEAD
  // (mem:SI ...))` stays directly on the `SImode` spill load.
  {
    const auto [load_out, cons_out] = run_case(
        "(set (reg/i:DI 2 v0) (plus:DI (reg:DI 2 v0) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:DI 2 v0) (nil))");
    EXPECT_NE(load_out.find("REG_DEAD (mem:SI"), std::string::npos) << load_out;
    EXPECT_EQ(cons_out.find("REG_DEAD (mem:SI"), std::string::npos) << cons_out;
  }
}

TEST(SchedStage0AttributionTest,
     NormalizeStage0PostReloadRegNotesExtendingSpillLoadDeadMemPositiveAndNegative) {
  // Mirrors `reload1.c:2941-2970`: `(zero_extend:SI (mem:QI [sp+off]))` reading
  // a proven `QI` spill slot keeps that slot live across earlier reads and, when
  // it is the dying read, receives `(REG_DEAD (mem:QI [sp+off]))` directly while
  // its result consumer retains `(REG_DEAD (reg:SI dst))` (positive). When the
  // spill slot is read again later, the extending load does NOT receive
  // `(REG_DEAD (mem:QI [sp+off]))` (negative).
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_case = [&](bool read_slot_again_later) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 96;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -96)))");
    for (int r = 16; r <= 23; ++r) {
      b0.AddPatternOnly(
          absl::StrFormat("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int %d))) (reg:SI %d))",
                          56 + 4 * (r - 16), r));
    }
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 88))) (reg:SI 30 $fp))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 92))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (mem:QI (plus:SI (reg:SI 29 sp) (const_int 23))) (reg:QI 4 a0))");
    const size_t first_ld_idx = b0.instructions.size();
    b0.AddPatternOnly("(set (reg:QI 8 t0) (mem:QI (plus:SI (reg:SI 29 sp) (const_int 23))))");
    b0.AddPatternOnly("(set (mem:QI (reg:SI 5 a1)) (reg:QI 8 t0))");
    const size_t zext_ld_idx = b0.instructions.size();
    b0.AddPatternOnly(
        "(set (reg:SI 9 t1) (zero_extend:SI (mem:QI (plus:SI (reg:SI 29 sp) (const_int 23)))))");
    const size_t zext_cons_idx = b0.instructions.size();
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 9 t1) (reg:SI 6 a2))) "
        "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))");
    if (read_slot_again_later) {
      b0.AddPatternOnly(
          "(set (reg:SI 10 t2) (zero_extend:SI (mem:QI (plus:SI (reg:SI 29 sp) (const_int 23)))))");
      b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 10 t2)))");
    }
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 92))))");
    b0.AddPatternOnly("(set (reg:SI 30 $fp) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 88))))");
    for (int r = 16; r <= 23; ++r) {
      b0.AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (mem:SI (plus:SI (reg:SI 29 sp) (const_int %d))))", r,
                          56 + 4 * (r - 16)));
    }
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 96)))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0)};
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o1_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o1_prof, /*strip_jump2_consumed_deaths=*/false);
    return std::tuple<std::string, std::string, std::string>(
        cfg.rpo_blocks[0].instructions[first_ld_idx], cfg.rpo_blocks[0].instructions[zext_ld_idx],
        cfg.rpo_blocks[0].instructions[zext_cons_idx]);
  };

  // Positive: earlier plain load stays alive (no `REG_DEAD`), dying `zero_extend`
  // load receives `REG_DEAD (mem:QI [sp+23])`, consumer keeps `REG_DEAD t1`.
  {
    const auto [first_ld, zext_ld, zext_cons] = run_case(/*read_slot_again_later=*/false);
    EXPECT_EQ(first_ld.find("REG_DEAD (mem:QI"), std::string::npos) << first_ld;
    EXPECT_NE(zext_ld.find("REG_DEAD (mem:QI (plus:SI (reg:SI 29 sp) (const_int 23)))"),
              std::string::npos)
        << zext_ld;
    EXPECT_NE(zext_cons.find("REG_DEAD (reg:SI 9 t1)"), std::string::npos) << zext_cons;
  }

  // Negative: later extending load keeps `[sp+23]` live at the first `zero_extend` load.
  {
    const auto [first_ld, zext_ld, zext_cons] = run_case(/*read_slot_again_later=*/true);
    EXPECT_EQ(first_ld.find("REG_DEAD (mem:QI"), std::string::npos) << first_ld;
    EXPECT_EQ(zext_ld.find("REG_DEAD (mem:QI"), std::string::npos) << zext_ld;
    EXPECT_NE(zext_cons.find("REG_DEAD (reg:SI 9 t1)"), std::string::npos) << zext_cons;
  }
}

TEST(SchedStage0AttributionTest,
     SharedNonCallSequenceHeadSlotDeadSynthesizesMemEquivAndGuardsSlotInvalidation) {
  // Mirrors `reorg.c:2283-2306` (`update_reg_dead_notes`) +
  // `local-alloc.c:559-603, 1051-1055`: when a non-call branch head and its
  // delay slot both read loaded reg `v0`, `REG_DEAD v0` stays on the branch
  // head (`shared_head_slot_dead`). `SynthesizeStage0PostReloadMemRegEquivNotes`
  // synthesizes `REG_EQUIV (mem:SI (reg:SI 16 s0))` when the slot leaves the
  // address and memory intact (positive), and rejects it when the slot modifies
  // the base register or stores to aliasing memory (negatives).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_case = [&](std::string_view slot_insn) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.frame_size_bytes = 0;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1, 2};
    b0.AddPatternOnly("(set (reg:SI 2 v0) (mem:SI (reg:SI 16 s0)))");
    b0.AddPatternOnly(
        absl::StrCat("(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 2 v0) "
                     "(const_int 0)) (label_ref L1) (pc))) "
                     "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))) (insn ",
                     slot_insn, ")])"));
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 17 s1)))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.predecessors = {0};
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (const_int 1)))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    SynthesizeStage0PostReloadMemRegEquivNotes(&cfg, df, o2_prof);
    return cfg.rpo_blocks[0].instructions[0];
  };

  // Positive: delay slot reads `v0` without modifying `s0` or aliasing `mem[s0]`.
  const std::string pos = run_case("(set (reg:SI 17 s1) (plus:SI (reg:SI 17 s1) (reg:SI 2 v0)))");
  EXPECT_NE(pos.find("REG_EQUIV (mem:SI (reg:SI 16 s0))"), std::string::npos) << pos;

  // Negative 1: delay slot modifies address base `s0`.
  const std::string neg_base =
      run_case("(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 2 v0)))");
  EXPECT_EQ(neg_base.find("REG_EQUIV"), std::string::npos) << neg_base;

  // Negative 2: delay slot stores to aliasing memory.
  const std::string neg_alias = run_case("(set (mem:SI (reg:SI 18 s2)) (reg:SI 2 v0))");
  EXPECT_EQ(neg_alias.find("REG_EQUIV"), std::string::npos) << neg_alias;
}

TEST(SchedStage0AttributionTest, DirectInPlaceInheritedEntryArgSpillStoreRelocatesRegDead) {
  // Mirrors `reload1.c:5276-5356, 5733-5751` + `sched.c:2092-2102`: when `B0`
  // stores an unmodified incoming `DImode` ABI arg (`$a2`) into a proven spill
  // slot and a subsequent in-block insn inherits `$a2` in place with
  // `(REG_DEAD (reg:DI 6 a2))`, `NormalizeStage0PostReloadRegNotes` relocates
  // `(REG_DEAD (reg:DI 6 a2))` back onto the spill store (positive). An
  // intervening overwrite of the spill slot or non-entry source blocks
  // relocation (negatives).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_case = [&](bool overwrite_slot_between, bool def_arg_before_store) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 96;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -96)))");
    for (int r = 16; r <= 23; ++r) {
      b0.AddPatternOnly(
          absl::StrFormat("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int %d))) (reg:SI %d))",
                          56 + 4 * (r - 16), r));
    }
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 88))) (reg:SI 30 $fp))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 92))) (reg:SI 31 ra))");
    if (def_arg_before_store) {
      b0.AddPatternOnly("(set (reg:DI 6 a2) (reg:DI 16 s0))");
    }
    const size_t store_idx = b0.instructions.size();
    b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:DI 6 a2))");
    if (overwrite_slot_between) {
      b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:DI 18 s2))");
    }
    const size_t xor_idx = b0.instructions.size();
    b0.AddPatternOnly(
        "(set (reg:DI 4 a0) (xor:DI (reg:DI 6 a2) (reg:DI 16 s0))) "
        "(expr_list:REG_DEAD (reg:DI 6 a2) (nil))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Helper\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly("(set (reg:DI 4 a0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))))");
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 92))))");
    b0.AddPatternOnly("(set (reg:SI 30 $fp) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 88))))");
    for (int r = 16; r <= 23; ++r) {
      b0.AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (mem:SI (plus:SI (reg:SI 29 sp) (const_int %d))))", r,
                          56 + 4 * (r - 16)));
    }
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 96)))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0)};
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    return std::pair<std::string, std::string>(cfg.rpo_blocks[0].instructions[store_idx],
                                               cfg.rpo_blocks[0].instructions[xor_idx]);
  };

  // Positive: unmodified incoming `$a2` spill store receives `REG_DEAD (reg:DI 6 a2)`.
  {
    const auto [st, xr] =
        run_case(/*overwrite_slot_between=*/false, /*def_arg_before_store=*/false);
    EXPECT_NE(st.find("REG_DEAD (reg:DI 6 a2)"), std::string::npos) << st;
    EXPECT_EQ(xr.find("REG_DEAD (reg:DI 6 a2)"), std::string::npos) << xr;
  }
  // Negative 1: intervening overwrite of `[sp+16]` prevents relocation.
  {
    const auto [st, xr] = run_case(/*overwrite_slot_between=*/true, /*def_arg_before_store=*/false);
    EXPECT_EQ(st.find("REG_DEAD (reg:DI 6 a2)"), std::string::npos) << st;
    EXPECT_NE(xr.find("REG_DEAD (reg:DI 6 a2)"), std::string::npos) << xr;
  }
  // Negative 2: `$a2` defined before the spill store is not an unmodified entry arg.
  {
    const auto [st, xr] = run_case(/*overwrite_slot_between=*/false, /*def_arg_before_store=*/true);
    EXPECT_EQ(st.find("REG_DEAD (reg:DI 6 a2)"), std::string::npos) << st;
    EXPECT_NE(xr.find("REG_DEAD (reg:DI 6 a2)"), std::string::npos) << xr;
  }
  // Negative 3: narrower `SImode` read of `$a2` with a `DImode` `SET_DEST` or
  // `CLOBBER` must NOT relocate `REG_DEAD` onto the `DImode` spill store.
  for (std::string_view narrow_reader : {
           std::string_view("(set (reg:DI 6 a2) (sign_extend:DI (reg:SI 6 a2))) "
                            "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))"),
           std::string_view("(parallel[ (set (reg:SI 2 v0) (plus:SI (reg:SI 6 a2) (const_int 1))) "
                            "(clobber (reg:DI 6 a2)) ] ) (expr_list:REG_DEAD (reg:SI 6 a2) (nil))"),
       }) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = false;
    cfg.sideband.frame_size_bytes = 96;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -96)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 92))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 88))) (reg:SI 30 $fp))");
    for (int r = 16; r <= 23; ++r) {
      b0.AddPatternOnly(
          absl::StrFormat("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int %d))) (reg:SI %d))",
                          56 + 4 * (r - 16), r));
    }
    const size_t store_idx = b0.instructions.size();
    b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:DI 6 a2))");
    b0.AddPatternOnly(std::string(narrow_reader));
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Helper\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly("(set (reg:DI 4 a0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 5 a1)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 92))))");
    b0.AddPatternOnly("(set (reg:SI 30 $fp) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 88))))");
    for (int r = 16; r <= 23; ++r) {
      b0.AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (mem:SI (plus:SI (reg:SI 29 sp) (const_int %d))))", r,
                          56 + 4 * (r - 16)));
    }
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 96)))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[store_idx].find("REG_DEAD"), std::string::npos)
        << cfg.rpo_blocks[0].instructions[store_idx];
  }
}

TEST(SchedStage0AttributionTest,
     Stage0CrossJumpedSingleFpStoreEquivAndRmwStoreTailDeadNotesPositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  // 1. Cross-jumped 1-insn FP store before unconditional jump (`B3` = `j L4` +
  //    delay slot `s.s $f0, 12($fp)`): predecessors `B1`/`B2` defining `$f0`
  //    via multi-cycle `add.s` receive `REG_EQUIV (mem:SF [+ fp 12])` (positive),
  //    while a predecessor defining `$f0` via a `MEM` load, a `CALL`, or
  //    without a hoisted GPR ALU does not (negatives).
  auto run_fp_join = [&](std::string_view b2_def, bool hoist_gpr_alu) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.frame_size_bytes = 32;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1, 2};
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L2) (pc)))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    b1.successors = {3};
    b1.AddPatternOnly("(set (reg:SF 32 $f0) (plus:SF (reg:SF 34 $f2) (reg:SF 36 $f4)))");
    if (hoist_gpr_alu) {
      b1.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    }
    b1.AddPatternOnly("(set (pc) (label_ref L3))");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0};
    b2.successors = {3};
    b2.AddPatternOnly(std::string(b2_def));
    b2.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b3;
    b3.id = 3;
    b3.has_label = true;
    b3.predecessors = {1, 2};
    b3.successors = {4};
    b3.AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (label_ref L4))) "
        "(insn (set (mem:SF (plus:SI (reg:SI 30 $fp) (const_int 12))) (reg:SF 32 $f0)) "
        "(expr_list:REG_DEAD (const_int 0) (nil)))])");
    b3.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b4;
    b4.id = 4;
    b4.has_label = true;
    b4.predecessors = {3};
    b4.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    b4.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b4.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2), std::move(b3), std::move(b4)};
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    SynthesizeStage0PostReloadMemRegEquivNotes(&cfg, df, o2_prof);
    return cfg.rpo_blocks[1].instructions[0];
  };
  EXPECT_NE(run_fp_join("(set (reg:SF 32 $f0) (plus:SF (reg:SF 34 $f2) (reg:SF 38 $f6)))",
                        /*hoist_gpr_alu=*/true)
                .find("REG_EQUIV (mem:SF (plus:SI (reg:SI 30 $fp) (const_int 12)))"),
            std::string::npos);
  EXPECT_EQ(run_fp_join("(set (reg:SF 32 $f0) (mem:SF (plus:SI (reg:SI 30 $fp) (const_int 8))))",
                        /*hoist_gpr_alu=*/true)
                .find("REG_EQUIV"),
            std::string::npos);
  EXPECT_EQ(run_fp_join("(parallel[ (set (reg:SF 32 $f0) (call (mem:SI (symbol_ref:SI (\"Cal\"))) "
                        "(const_int 0))) (clobber (reg:SI 31 ra)) ] )",
                        /*hoist_gpr_alu=*/true)
                .find("REG_EQUIV"),
            std::string::npos);
  EXPECT_EQ(run_fp_join("(set (reg:SF 32 $f0) (plus:SF (reg:SF 34 $f2) (reg:SF 38 $f6)))",
                        /*hoist_gpr_alu=*/false)
                .find("REG_EQUIV"),
            std::string::npos);

  // 2. Cross-jumped fallthrough RMW+store tail (`B3`): attaches `REG_DEAD v0`
  //    and `REG_EQUIV (mem:SI [+ fp 16])` on `B3[0]` when both preds define `v0`
  //    and `other_dead_r` (including callee-saved `$s0` across a `CALL`) and
  //    `B3[1]` kills `v0` (positives), and skips when `v0` stays live out of
  //    `B3` or `B3` is an `addr_vec_target` (negatives).
  auto run_rmw_tail = [&](bool v0_dies_in_b3, bool b3_is_addr_vec_target = false,
                          bool callee_saved_across_call = false) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = !callee_saved_across_call;
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.frame_size_bytes = 32;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1, 2};
    if (b3_is_addr_vec_target) {
      b0.addr_vec_targets = {3};
    }
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L2) (pc)))");
    b0.SyncRtlInsnsFromInstructions();

    const std::string other_reg = callee_saved_across_call ? "(reg:SI 16 s0)" : "(reg:SI 3 v1)";
    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    b1.successors = {3};
    b1.AddPatternOnly(
        absl::StrCat("(set ", other_reg, " (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 4))))"));
    if (callee_saved_across_call) {
      b1.AddPatternOnly(
          "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Cal\"))) "
          "(const_int 0))) (clobber (reg:SI 31 ra)) ] )");
    } else {
      b1.AddPatternOnly("(set (reg:SI 2 v0) (mem:SI (reg:SI 30 $fp)))");
    }
    b1.AddPatternOnly("(set (pc) (label_ref L3))");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0};
    b2.successors = {3};
    b2.AddPatternOnly(
        absl::StrCat("(set ", other_reg, " (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 8))))"));
    b2.AddPatternOnly("(set (reg:SI 2 v0) (const_int 7))");
    b2.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b3;
    b3.id = 3;
    b3.has_label = true;
    b3.predecessors = {1, 2};
    b3.successors = {4};
    b3.AddPatternOnly(absl::StrCat("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) ", other_reg,
                                   ")) (expr_list:REG_DEAD ", other_reg, " (nil))"));
    b3.AddPatternOnly(
        v0_dies_in_b3 ? "(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 16))) (reg:SI 2 v0)) "
                        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))"
                      : "(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 16))) (reg:SI 2 v0))");
    b3.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b4;
    b4.id = 4;
    b4.has_label = true;
    b4.predecessors = {3};
    b4.AddPatternOnly(v0_dies_in_b3
                          ? "(set (reg/i:SI 2 v0) (const_int 0))"
                          : "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 1)))");
    b4.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b4.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2), std::move(b3), std::move(b4)};
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    SynthesizeStage0PostReloadMemRegEquivNotes(&cfg, df, o2_prof);
    return cfg.rpo_blocks[3].instructions[0];
  };
  const std::string pos_tail = run_rmw_tail(/*v0_dies_in_b3=*/true);
  EXPECT_NE(pos_tail.find("REG_DEAD (reg:SI 2 v0)"), std::string::npos) << pos_tail;
  EXPECT_NE(pos_tail.find("REG_EQUIV (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 16)))"),
            std::string::npos)
      << pos_tail;
  const std::string pos_cs_call = run_rmw_tail(
      /*v0_dies_in_b3=*/true, /*b3_is_addr_vec_target=*/false, /*callee_saved_across_call=*/true);
  EXPECT_NE(pos_cs_call.find("REG_DEAD (reg:SI 2 v0)"), std::string::npos) << pos_cs_call;
  const std::string neg_tail = run_rmw_tail(/*v0_dies_in_b3=*/false);
  EXPECT_EQ(neg_tail.find("REG_DEAD (reg:SI 2 v0)"), std::string::npos) << neg_tail;
  EXPECT_EQ(neg_tail.find("REG_EQUIV"), std::string::npos) << neg_tail;
  const std::string neg_addr_vec = run_rmw_tail(
      /*v0_dies_in_b3=*/true, /*b3_is_addr_vec_target=*/true);
  EXPECT_EQ(neg_addr_vec.find("REG_DEAD (reg:SI 2 v0)"), std::string::npos) << neg_addr_vec;
}

TEST(SchedStage0AttributionTest,
     CaseCDeadNoteSuppressesNonCallCrossingCalleeSavedWhenLowerCallerSavedFree) {
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};

  auto run_case = [&](bool is_fp, bool insert_call, bool exhaust_caller_saved_gpr) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = !insert_call;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    if (exhaust_caller_saved_gpr) {
      for (int r = 2; r <= 15; ++r) {
        b0.AddPatternOnly(absl::StrCat("(set (reg:SI ", r, ") (const_int ", r, "))"));
      }
    }
    if (is_fp) {
      b0.AddPatternOnly("(set (reg:DF 56 $f24) (mem:DF (reg:SI 4 a0)))");
    } else {
      b0.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (reg:SI 4 a0)))");
    }
    if (insert_call) {
      b0.AddPatternOnly(
          "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"helper\"))) "
          "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    }
    const size_t rmw_idx = b0.instructions.size();
    if (is_fp) {
      b0.AddPatternOnly("(set (reg:DF 56 $f24) (plus:DF (reg:DF 56 $f24) (reg:DF 44 $f12)))");
    } else {
      b0.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (const_int 7)))");
    }
    if (exhaust_caller_saved_gpr) {
      for (int r = 2; r <= 15; ++r) {
        b0.AddPatternOnly(absl::StrCat("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int ", r * 4,
                                       "))) (reg:SI ", r, "))"));
      }
    }
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    if (is_fp) {
      b1.AddPatternOnly("(set (reg/i:DF 32 $f0) (reg:DF 56 $f24))");
      b1.AddPatternOnly("(use (reg/i:DF 32 $f0))");
    } else {
      b1.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 16 s0))");
      b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    }
    b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b1.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o1_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o1_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[0].instructions[rmw_idx];
  };

  // Positive (`local-alloc.c:2103-2182`, `config/mips/mips.h:1186-1210`):
  // non-call-crossing callee-saved RMW with free lower caller-saved regs
  // (`GR_REGS` and `FP_REGS`) must NOT receive a spurious Case C `REG_DEAD`.
  const std::string pos_gpr =
      run_case(/*is_fp=*/false, /*insert_call=*/false, /*exhaust_caller_saved_gpr=*/false);
  EXPECT_EQ(pos_gpr.find("REG_DEAD (reg:SI 16 s0)"), std::string::npos) << pos_gpr;

  const std::string pos_fpr =
      run_case(/*is_fp=*/true, /*insert_call=*/false, /*exhaust_caller_saved_gpr=*/false);
  EXPECT_EQ(pos_fpr.find("REG_DEAD (reg:DF 56 $f24)"), std::string::npos) << pos_fpr;

  // Negative 1: when `[def_s .. s]` crosses a call, caller-saved regs are
  // unavailable (`local-alloc.c:2105-2106`), so Case C `REG_DEAD` is allowed.
  const std::string neg_call_gpr =
      run_case(/*is_fp=*/false, /*insert_call=*/true, /*exhaust_caller_saved_gpr=*/false);
  EXPECT_NE(neg_call_gpr.find("REG_DEAD (reg:SI 16 s0)"), std::string::npos) << neg_call_gpr;

  const std::string neg_call_fpr =
      run_case(/*is_fp=*/true, /*insert_call=*/true, /*exhaust_caller_saved_gpr=*/false);
  EXPECT_NE(neg_call_fpr.find("REG_DEAD (reg:DF 56 $f24)"), std::string::npos) << neg_call_fpr;

  // Negative 2: when all lower caller-saved GPRs `2..15` are live across
  // `[def_s .. s]`, `find_free_reg` reaches `s0` (`16`), so Case C attaches.
  const std::string neg_exhausted_gpr =
      run_case(/*is_fp=*/false, /*insert_call=*/false, /*exhaust_caller_saved_gpr=*/true);
  EXPECT_NE(neg_exhausted_gpr.find("REG_DEAD (reg:SI 16 s0)"), std::string::npos)
      << neg_exhausted_gpr;
}

TEST(SchedStage0AttributionTest, StripStage0Jump2NoopMoveConsumedDeathsPreservesNonRmwSlotDeath) {
  // Mirrors `jump.c:452-459` (`jump_optimize`), `flow.c:2506-2515`
  // (`mark_used_regs`), and `reorg.c:918-920` (`emit_delay_sequence`): a
  // delay-slot RMW insn carrying `const0_rtx` `REG_DEAD` note(s) attributes
  // them to non-RMW dying operands first and only falls back to RMW self-defs
  // when excess `const0_rtx` notes remain.
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  auto run_fp_case = [&](int num_const_zero_notes, bool f2_live_after) -> size_t {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(2);
    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.has_label = true;
    b0.successors = {0, 1};
    b0.AddPatternOnly("(set (reg:DF 34 $f2) (mem:DF (reg:SI 4 a0)))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (lt:SI (reg:SI 5 a1) (const_int 4)))");
    std::string notes;
    if (num_const_zero_notes == 1) {
      notes = " (expr_list:REG_DEAD (const_int 0) (nil))";
    } else if (num_const_zero_notes == 2) {
      notes = " (expr_list:REG_DEAD (const_int 0) (expr_list:REG_DEAD (const_int 0) (nil)))";
    }
    b0.AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 2 v0) (const_int 0)) "
        "(label_ref L0) (pc))) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))) "
        "(insn (set (reg:DF 36 $f4) (plus:DF (reg:DF 36 $f4) (reg:DF 34 $f2)))" +
        notes + ")])");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = false;
    b1.predecessors = {0};
    b1.AddPatternOnly("(set (reg:DF 36 $f4) (reg:DF 42 $f10))");
    if (f2_live_after) {
      b1.AddPatternOnly("(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 36 $f4) (reg:DF 34 $f2)))");
    } else {
      b1.AddPatternOnly("(set (reg/i:DF 32 $f0) (reg:DF 36 $f4))");
    }
    b1.AddPatternOnly("(use (reg/i:DF 32 $f0))");
    b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b1.SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    StripStage0Jump2NoopMoveConsumedDeaths(&cfg, df, o2_prof);
    auto parsed = ParsePatternAndNotes(cfg.rpo_blocks[0].instructions[2]);
    EXPECT_TRUE(parsed.ok()) << parsed.status();
    if (!parsed.ok() || parsed->pattern.op != RtlOp::kSequence ||
        parsed->pattern.children.size() != 2) {
      return 99;
    }
    auto slot_pn = RtlPatternAndNotes::FromSequenceSubInsn(parsed->pattern.children[1]);
    EXPECT_TRUE(slot_pn.ok()) << slot_pn.status();
    return slot_pn.ok() ? CountConstZeroRegDeadNotes(slot_pn->reg_notes) : 99;
  };

  // Positive: single `const0_rtx` death belongs to non-RMW dying `$f2`, so
  // following `(set $f4 $f10)` must NOT strip it.
  EXPECT_EQ(run_fp_case(/*num_const_zero_notes=*/1, /*f2_live_after=*/false), 1u);

  // Negative 1: when two `const0_rtx` deaths exist (one for `$f2` plus an
  // excess split-pseudo RMW death for `$f4`), `(set $f4 $f10)` strips exactly
  // one and preserves `$f2`'s death.
  EXPECT_EQ(run_fp_case(/*num_const_zero_notes=*/2, /*f2_live_after=*/false), 1u);

  // Negative 2: when `$f2` is live after the slot (`direct_mask == 0`), the
  // single `const0_rtx` death is an excess RMW self-def death on `$f4` and IS
  // consumed by `(set $f4 $f10)`.
  EXPECT_EQ(run_fp_case(/*num_const_zero_notes=*/1, /*f2_live_after=*/true), 0u);

  // Positive (partial multi-word `-mgp32` `DImode` RMW): slot reads `(reg:DI 6)`
  // and overwrites only high word `(reg:SI 6)` while low word `(reg:SI 7)` dies
  // (`direct_mask = {7}`, `rmw_self_mask = {6}`); following `(set $6 $4)` must
  // NOT strip `$7`'s single `const0_rtx` death.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(2);
    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.has_label = true;
    b0.successors = {0, 1};
    b0.AddPatternOnly("(set (reg:SI 7 a3) (mem:SI (reg:SI 4 a0)))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (lt:SI (reg:SI 5 a1) (const_int 4)))");
    b0.AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 2 v0) (const_int 0)) "
        "(label_ref L0) (pc))) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))) "
        "(insn (set (reg:SI 6 a2) (plus:SI (subreg:SI (reg:DI 6 a2) 0) "
        "(subreg:SI (reg:DI 6 a2) 1))) (expr_list:REG_DEAD (const_int 0) (nil)))])");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = false;
    b1.predecessors = {0};
    b1.AddPatternOnly("(set (reg:SI 6 a2) (reg:SI 4 a0))");
    b1.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 6 a2))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b1.SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    StripStage0Jump2NoopMoveConsumedDeaths(&cfg, df, o2_prof);
    auto parsed = ParsePatternAndNotes(cfg.rpo_blocks[0].instructions[2]);
    ASSERT_TRUE(parsed.ok()) << parsed.status();
    ASSERT_EQ(parsed->pattern.op, RtlOp::kSequence);
    ASSERT_EQ(parsed->pattern.children.size(), 2u);
    auto slot_pn = RtlPatternAndNotes::FromSequenceSubInsn(parsed->pattern.children[1]);
    ASSERT_TRUE(slot_pn.ok()) << slot_pn.status();
    EXPECT_EQ(CountConstZeroRegDeadNotes(slot_pn->reg_notes), 1u) << cfg.FormatSummary();
  }
}

TEST(SchedStage0AttributionTest,
     Stage0RmwDeadNotesBitfieldCrossCallFpConstArgAndSubwordDiamondPositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  // 1. Bitfield mask-and-ior RMW (`expmed.c:693-707`): `and` clearing a non-narrow
  //    mask followed by `ior` keeps the single multi-set pseudo (positive: NO
  //    `REG_DEAD` on `ior`), whereas replacing `ior` with `xor` splits as a local
  //    scratch RMW (negative: attaches `REG_DEAD`).
  auto run_bitfield_rmw = [&](std::string_view rmw_insn) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = true;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 2 v0) (zero_extend:SI (mem:QI (reg:SI 4 a0))))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (and:SI (reg:SI 2 v0) (const_int -16)))");
    b0.AddPatternOnly(std::string(rmw_insn));
    b0.AddPatternOnly("(set (mem:QI (reg:SI 4 a0)) (subreg:QI (reg:SI 2 v0) 0))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0)};
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[0].instructions[2];
  };
  {
    const std::string pos =
        run_bitfield_rmw("(set (reg:SI 2 v0) (ior:SI (reg:SI 2 v0) (const_int 5)))");
    EXPECT_EQ(pos.find("REG_DEAD (reg:SI 2 v0)"), std::string::npos) << pos;
    const std::string neg =
        run_bitfield_rmw("(set (reg:SI 2 v0) (xor:SI (reg:SI 2 v0) (const_int 5)))");
    EXPECT_NE(neg.find("REG_DEAD (reg:SI 2 v0)"), std::string::npos) << neg;
  }

  // 2. Cross-call callee-saved FP RMW chain (`sched.c:2385-2428` +
  //    `local-alloc.c:1869, 2103-2106`): continues a split chain across a
  //    `CALL_INSN` when the other operand was defined before the call (positive),
  //    and stops when the other operand is written after the call or between
  //    two intervening calls (negatives).
  auto run_cross_call_fp_chain = [&](bool other_op_written_after_call,
                                     bool mid_def_between_two_calls = false) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = false;
    cfg.sideband.frame_size_bytes = 40;
    cfg.sideband.outgoing_args_size = 16;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (const_int 40)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:SF 52 $f20))");
    b0.AddPatternOnly("(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SF 54 $f22))");
    b0.AddPatternOnly("(set (reg:SF 52 $f20) (reg:SF 44 $f12))");
    b0.AddPatternOnly("(set (reg:SF 54 $f22) (reg:SF 46 $f14))");
    b0.AddPatternOnly(
        "(set (reg:SF 52 $f20) (plus:SF (reg:SF 52 $f20) (reg:SF 54 $f22))) "
        "(expr_list:REG_DEAD (reg:SF 52 $f20) (nil))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SF 32 $f0) (call (mem:SI (symbol_ref:SI (\"Cal\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    if (other_op_written_after_call) {
      b0.AddPatternOnly("(set (reg:SF 54 $f22) (reg:SF 32 $f0))");
    }
    if (mid_def_between_two_calls) {
      b0.AddPatternOnly("(set (reg:SF 54 $f22) (reg:SF 32 $f0))");
      b0.AddPatternOnly(
          "(parallel[ (set (reg:SF 32 $f0) (call (mem:SI (symbol_ref:SI (\"Cal2\"))) "
          "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    }
    const size_t rmw_idx = b0.instructions.size();
    b0.AddPatternOnly("(set (reg:SF 52 $f20) (mult:SF (reg:SF 52 $f20) (reg:SF 54 $f22)))");
    b0.AddPatternOnly("(set (reg/i:SF 32 $f0) (reg:SF 52 $f20))");
    b0.AddPatternOnly("(use (reg/i:SF 32 $f0))");
    b0.AddPatternOnly("(set (reg:SF 54 $f22) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 28))))");
    b0.AddPatternOnly("(set (reg:SF 52 $f20) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 32))))");
    b0.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 40)))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0)};
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[0].instructions[rmw_idx];
  };
  {
    const std::string pos = run_cross_call_fp_chain(/*other_op_written_after_call=*/false);
    EXPECT_NE(pos.find("REG_DEAD (reg:SF 52 $f20)"), std::string::npos) << pos;
    const std::string neg = run_cross_call_fp_chain(/*other_op_written_after_call=*/true);
    EXPECT_EQ(neg.find("REG_DEAD (reg:SF 52 $f20)"), std::string::npos) << neg;
    const std::string neg_two_calls = run_cross_call_fp_chain(
        /*other_op_written_after_call=*/false, /*mid_def_between_two_calls=*/true);
    EXPECT_EQ(neg_two_calls.find("REG_DEAD (reg:SF 52 $f20)"), std::string::npos) << neg_two_calls;
  }

  // 3. Outgoing call-arg stack store killing FP `const_double`
  //    (`VerifyStage0LocalScratchForwardKill`): store within `outgoing_args_size`
  //    ahead of `CALL_INSN` allows attaching `REG_DEAD $f2` on the earlier RMW
  //    (positive), whereas a store outside `outgoing_args_size` does not (negative).
  auto run_fp_const_pool_call_arg = [&](int store_offset) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = false;
    cfg.sideband.frame_size_bytes = 40;
    cfg.sideband.outgoing_args_size = 24;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (const_int 40)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (reg:SF 34 $f2) (const_double:SF (cc0) 0 1056964608))");
    const size_t rmw_idx = b0.instructions.size();
    b0.AddPatternOnly("(set (reg:SF 34 $f2) (mult:SF (reg:SF 44 $f12) (reg:SF 34 $f2)))");
    b0.AddPatternOnly(
        absl::StrFormat("(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int %d))) (reg:SF 34 $f2)) "
                        "(expr_list:REG_DEAD (reg:SF 34 $f2) (nil))",
                        store_offset));
    b0.AddPatternOnly(
        "(parallel[ (set (reg/i:SF 32 $f0) (call (mem:SI (symbol_ref:SI (\"Cal\"))) "
        "(const_int 24))) (clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly("(use (reg/i:SF 32 $f0))");
    b0.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 40)))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0)};
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[0].instructions[rmw_idx];
  };
  {
    const std::string pos = run_fp_const_pool_call_arg(/*store_offset=*/16);
    EXPECT_NE(pos.find("REG_DEAD (reg:SF 34 $f2)"), std::string::npos) << pos;
    const std::string neg = run_fp_const_pool_call_arg(/*store_offset=*/28);
    EXPECT_EQ(neg.find("REG_DEAD (reg:SF 34 $f2)"), std::string::npos) << neg;
    // Negative (half-width `SFmode` outgoing-arg store of `DFmode` `$f2/$f3` on `-mfp32`):
    // must NOT treat the half-width store as killing the full `DFmode` span.
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = false;
    cfg.sideband.frame_size_bytes = 40;
    cfg.sideband.outgoing_args_size = 24;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (const_int 40)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (reg:DF 34 $f2) (const_double:DF (cc0) 0 1072693248))");
    const size_t df_rmw_idx = b0.instructions.size();
    b0.AddPatternOnly("(set (reg:DF 34 $f2) (mult:DF (reg:DF 44 $f12) (reg:DF 34 $f2)))");
    b0.AddPatternOnly(
        "(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SF 34 $f2)) "
        "(expr_list:REG_DEAD (reg:SF 34 $f2) (nil))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg/i:DF 32 $f0) (call (mem:SI (symbol_ref:SI (\"Cal\"))) "
        "(const_int 24))) (clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly("(use (reg/i:DF 32 $f0))");
    b0.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 40)))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[df_rmw_idx].find("REG_DEAD (reg:DF 34 $f2)"),
              std::string::npos)
        << cfg.rpo_blocks[0].instructions[df_rmw_idx];
  }

  // 4. Paradoxical subword diamond merge (`TryHandleStage0ModeChangeOrEntryOrCaseDRmw`):
  //    acyclic diamond with independent sibling arm attaches `(REG_DEAD (reg:HI 2 v0))`
  //    (positive), whereas a cyclic loop back to `B1` does not (negative).
  auto run_paradoxical_subword_diamond = [&](bool make_cycle) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = true;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1, 2};
    b0.AddPatternOnly("(set (reg:HI 2 v0) (mem:HI (reg:SI 4 a0)))");
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) (label_ref L2) (pc)))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = make_cycle;
    b1.predecessors = make_cycle ? std::vector<size_t>{0, 3} : std::vector<size_t>{0};
    b1.successors = {3};
    b1.AddPatternOnly(
        "(set (subreg:SI (reg:HI 2 v0) 0) (plus:SI (subreg:SI (reg:HI 2 v0) 0) (const_int -5)))");
    b1.AddPatternOnly("(set (pc) (label_ref L3))");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0};
    b2.successors = {3};
    b2.AddPatternOnly("(set (reg:HI 2 v0) (const_int 0))");
    b2.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b3;
    b3.id = 3;
    b3.has_label = true;
    b3.predecessors = {1, 2};
    if (make_cycle) {
      b3.successors = {1, 4};
      b3.AddPatternOnly("(set (mem:HI (reg:SI 4 a0)) (reg:HI 2 v0))");
      b3.AddPatternOnly(
          "(set (pc) (if_then_else (ne:SI (reg:SI 5 a1) (const_int 0)) (label_ref L1) (pc)))");
      b3.SyncRtlInsnsFromInstructions();

      RtlBasicBlock b4;
      b4.id = 4;
      b4.predecessors = {3};
      b4.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
      b4.AddPatternOnly("(use (reg/i:SI 2 v0))");
      b4.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
      b4.SyncRtlInsnsFromInstructions();
      cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2), std::move(b3), std::move(b4)};
    } else {
      b3.AddPatternOnly("(set (mem:HI (reg:SI 4 a0)) (reg:HI 2 v0))");
      b3.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
      b3.AddPatternOnly("(use (reg/i:SI 2 v0))");
      b3.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
      b3.SyncRtlInsnsFromInstructions();
      cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2), std::move(b3)};
    }
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[1].instructions[0];
  };
  {
    const std::string pos = run_paradoxical_subword_diamond(/*make_cycle=*/false);
    EXPECT_NE(pos.find("REG_DEAD (reg:HI 2 v0)"), std::string::npos) << pos;
    const std::string neg = run_paradoxical_subword_diamond(/*make_cycle=*/true);
    EXPECT_EQ(neg.find("REG_DEAD (reg:HI 2 v0)"), std::string::npos) << neg;
    // Negative (single-source multi-hop skip diamond: `B1 -> {B4, B2}` and
    // `B2 -> B3 -> B4` where `B4` is popped before `B3` is visited, yet all
    // paths to `B4` carry `B1`'s single definition of `v0` without an
    // independent sibling definition): must NOT attach `REG_DEAD (reg:HI 2 v0)`.
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = true;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:HI 2 v0) (mem:HI (reg:SI 4 a0)))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    b1.successors = {4, 2};
    b1.AddPatternOnly(
        "(set (subreg:SI (reg:HI 2 v0) 0) (plus:SI (subreg:SI (reg:HI 2 v0) 0) (const_int -5)))");
    b1.AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) (label_ref L4) (pc)))");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.predecessors = {1};
    b2.successors = {3};
    b2.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 6 a2) (const_int 1)))");
    b2.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b3;
    b3.id = 3;
    b3.predecessors = {2};
    b3.successors = {4};
    b3.AddPatternOnly("(set (reg:SI 7 a3) (plus:SI (reg:SI 7 a3) (const_int 2)))");
    b3.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b4;
    b4.id = 4;
    b4.has_label = true;
    b4.predecessors = {1, 3};
    b4.AddPatternOnly("(set (mem:HI (reg:SI 4 a0)) (reg:HI 2 v0))");
    b4.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    b4.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b4.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b4.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2), std::move(b3), std::move(b4)};
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    EXPECT_EQ(cfg.rpo_blocks[1].instructions[0].find("REG_DEAD (reg:HI 2 v0)"), std::string::npos)
        << cfg.rpo_blocks[1].instructions[0];
  }
}

TEST(SchedStage0AttributionTest,
     Stage0CrossJumpJoinNonCallLoadPrefixAndMemAluBlocksSpuriousEquivPositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_join = [&](const std::vector<std::string>& b3_prefix) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.frame_size_bytes = 32;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1, 2};
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L2) (pc)))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    b1.successors = {3};
    b1.AddPatternOnly("(set (reg:SF 36 $f4) (plus:SF (reg:SF 34 $f2) (reg:SF 38 $f6)))");
    b1.AddPatternOnly("(set (pc) (label_ref L3))");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0};
    b2.successors = {3};
    b2.AddPatternOnly("(set (reg:SF 36 $f4) (minus:SF (reg:SF 34 $f2) (reg:SF 38 $f6)))");
    b2.AddPatternOnly("(set (reg:SI 6 a2) (const_int 1))");
    b2.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b3;
    b3.id = 3;
    b3.has_label = true;
    b3.predecessors = {1, 2};
    for (const std::string& s : b3_prefix) {
      b3.AddPatternOnly(s);
    }
    b3.AddPatternOnly(
        "(set (reg:SI 3 v1) (const_int 100000)) "
        "(expr_list:REG_EQUAL (const_int 100000) (nil))");
    b3.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1)))");
    b3.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b3.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b3.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2), std::move(b3)};
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    SynthesizeStage0PostReloadMemRegEquivNotes(&cfg, df, o2_prof);
    return cfg.rpo_blocks[1].instructions[0];
  };

  // Positive 1: non-call join prefix starting with a `kLoad` without `REG_DEAD`
  // ahead of the store (`j_dead > 0`) must NOT synthesize spurious `REG_EQUIV`.
  {
    const std::string blocked = run_join({
        "(set (reg:SI 2 v0) (zero_extend:SI (mem:HI (reg:SI 4 a0))))",
        "(set (mem:SF (plus:SI (reg:SI 30 $fp) (const_int 12))) (reg:SF 36 $f4)) "
        "(expr_list:REG_DEAD (reg:SF 36 $f4) (nil))",
    });
    EXPECT_EQ(blocked.find("REG_EQUIV"), std::string::npos) << blocked;
  }

  // Positive 2: `j_dead == 0` store followed by a wrapped `MEM` load
  // (`sign_extend(mem:HI)`) must NOT pass the non-MEM ALU gate (`alu_src_has_mem`).
  {
    const std::string blocked = run_join({
        "(set (mem:SF (plus:SI (reg:SI 30 $fp) (const_int 12))) (reg:SF 36 $f4)) "
        "(expr_list:REG_DEAD (reg:SF 36 $f4) (nil))",
        "(set (reg:SI 2 v0) (sign_extend:SI (mem:HI (reg:SI 4 a0))))",
    });
    EXPECT_EQ(blocked.find("REG_EQUIV"), std::string::npos) << blocked;
  }

  // Negative: `j_dead == 0` store followed by a pure non-MEM GPR ALU ahead of
  // the `REG_EQUIV` epilogue head STILL synthesizes `REG_EQUIV`.
  {
    const std::string ok = run_join({
        "(set (mem:SF (plus:SI (reg:SI 30 $fp) (const_int 12))) (reg:SF 36 $f4)) "
        "(expr_list:REG_DEAD (reg:SF 36 $f4) (nil))",
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1)))",
    });
    EXPECT_NE(ok.find("REG_EQUIV (mem:SF (plus:SI (reg:SI 30 $fp) (const_int 12)))"),
              std::string::npos)
        << ok;
  }
}

TEST(SchedStage0AttributionTest, DelaySlotDiamondInStructRmwConstZeroDeadPositiveAndNegative) {
  // Mirrors `reorg.c:3508-3586, 3989-4035`, `flow.c:2506`, and
  // `sched.c:2489-2490`: in a `b -> ft_b -> target_b` diamond, a `/s`
  // target-stolen non-annulled delay-slot self-RMW whose fallthrough `ft_b`
  // overwrites `hr` without reading it and whose prior def in `b` was a
  // same-bank copy receives `(REG_DEAD (const_int 0))` (positive); omitting
  // `/s` (negative 1) or reading `hr` in `ft_b` (negative 2) suppresses it.
  const CompilationProfile o2_mips1{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"},
  };
  auto run_case = [&](bool mark_in_struct, bool ft_reads_s1) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(3);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {2, 1};
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 17 s1) (reg:SI 16 s0))");
    cfg.rpo_blocks[0].AddPatternOnly(
        std::string("(sequence[ "
                    "(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) "
                    "(label_ref L2) (pc)))) ") +
        (mark_in_struct ? "(insn/s " : "(insn ") +
        "(set (reg:SI 17 s1) (plus:SI (reg:SI 17 s1) (const_int 1)))) ] )");
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].successors = {2};
    cfg.rpo_blocks[1].AddPatternOnly(
        ft_reads_s1 ? "(set (reg:SI 17 s1) (plus:SI (reg:SI 17 s1) (const_int 4)))"
                    : "(set (reg:SI 17 s1) (plus:SI (reg:SI 16 s0) (const_int 4)))");
    cfg.rpo_blocks[1].SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].predecessors = {0, 1};
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 17 s1))");
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[2].SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_mips1);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_mips1, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[0].instructions[1];
  };

  const std::string pos = run_case(/*mark_in_struct=*/true, /*ft_reads_s1=*/false);
  EXPECT_NE(pos.find("REG_DEAD (const_int 0)"), std::string::npos) << pos;

  const std::string neg_no_s = run_case(/*mark_in_struct=*/false, /*ft_reads_s1=*/false);
  EXPECT_EQ(neg_no_s.find("REG_DEAD"), std::string::npos) << neg_no_s;

  const std::string neg_ft_read = run_case(/*mark_in_struct=*/true, /*ft_reads_s1=*/true);
  EXPECT_EQ(neg_ft_read.find("REG_DEAD"), std::string::npos) << neg_ft_read;

  // Negative 3: branching `ft_b` (`successors.size() > 1`) is NOT a closed
  // single-successor diamond and must NOT synthesize `(REG_DEAD (const_int 0))`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(4);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {2, 1};
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 17 s1) (reg:SI 16 s0))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(sequence[ "
        "(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) "
        "(label_ref L2) (pc)))) "
        "(insn/s (set (reg:SI 17 s1) (plus:SI (reg:SI 17 s1) (const_int 1)))) ] )");
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].successors = {2, 3};
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 17 s1) (plus:SI (reg:SI 16 s0) (const_int 4)))");
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (pc) (if_then_else (ne:SI (reg:SI 6 a2) (const_int 0)) (label_ref L3) (pc)))");
    cfg.rpo_blocks[1].SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].predecessors = {0, 1};
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 17 s1))");
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[2].SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks[3].id = 3;
    cfg.rpo_blocks[3].has_label = true;
    cfg.rpo_blocks[3].predecessors = {1};
    cfg.rpo_blocks[3].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[3].SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_mips1);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_mips1, /*strip_jump2_consumed_deaths=*/false);
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[1].find("REG_DEAD"), std::string::npos)
        << cfg.rpo_blocks[0].instructions[1];
  }

  // Negative 4: partial-word `-mgp32` `DImode` prior copy touching only word 1
  // (`$s1` of `DImode` `$s0:$s1`) does NOT cover `hr_m` and must NOT synthesize
  // `(REG_DEAD (const_int 0))` on the `DImode` delay-slot RMW.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(3);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {2, 1};
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 4 a0))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 17 s1) (reg:SI 5 a1))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(sequence[ "
        "(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 6 a2) (const_int 0)) "
        "(label_ref L2) (pc)))) "
        "(insn/s (set (reg:DI 16 s0) (plus:DI (reg:DI 16 s0) (const_int 1)))) ] )");
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].successors = {2};
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:DI 16 s0) (const_int 7))");
    cfg.rpo_blocks[1].SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].predecessors = {0, 1};
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:DI 2 v0) (reg:DI 16 s0))");
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:DI 2 v0))");
    cfg.rpo_blocks[2].SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_mips1);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_mips1, /*strip_jump2_consumed_deaths=*/false);
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[2].find("REG_DEAD"), std::string::npos)
        << cfg.rpo_blocks[0].instructions[2];
  }
}

TEST(SchedStage0AttributionTest, LoopPreheaderConstDoubleGprEquivPositiveAndNegative) {
  // Mirrors `loop.c:1708-1713` (`move_movables`), `local-alloc.c:1031-1032,
  // 1058-1064` (`update_equiv_regs`), `config/mips/mips.c:3445-3453`, and
  // `config/mips/mips.md:3449-3460, 3497-3509`: a loop-hoisted `const_double`
  // allocated to an allocatable `GR_REGS` hard register (`$fp` when
  // `!frame_pointer_needed`, `$s7` for `SFmode`, or even `$s6` for `DFmode`
  // under `-mgp32`) receives `(expr_list:REG_EQUIV (const_double ...))`
  // (positives). When `frame_pointer_needed` is true (`$fp` fixed) or when an
  // odd GPR (`$s7`) holds `DFmode` under `-mgp32`, `REG_EQUIV` must NOT attach
  // (negatives).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  const CompilationProfile single_float_prof{
      .optimize_level = 2, .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-msingle-float", "-Wa,-g"}};
  auto run_case = [&](const std::string& def_insn, const std::string& use_insn,
                      bool frame_pointer_needed, const CompilationProfile& prof) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_pointer_needed = frame_pointer_needed;
    cfg.rpo_blocks.resize(3);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[0].AddPatternOnly(def_insn);
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].has_label = true;
    cfg.rpo_blocks[1].predecessors = {0, 1};
    cfg.rpo_blocks[1].successors = {1, 2};
    cfg.rpo_blocks[1].AddPatternOnly(use_insn);
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SF 44 $f12) (plus:SF (reg:SF 44 $f12) (reg:SF 38 $f6)))");
    cfg.rpo_blocks[1].AddPatternOnly(
        "(parallel[ (set (reg:SF 32 $f0) (call (mem:SI (symbol_ref:SI (\"Helper\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (const_int -1)))");
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (pc) (if_then_else (ne:SI (reg:SI 16 s0) (const_int 0)) (label_ref L1) (pc)))");
    cfg.rpo_blocks[1].SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].predecessors = {1};
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SF 32 $f0) (reg:SF 44 $f12))");
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SF 32 $f0))");
    cfg.rpo_blocks[2].SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &prof);
    SynthesizeStage0PostReloadMemRegEquivNotes(&cfg, df, prof);
    return cfg.rpo_blocks[0].instructions[0];
  };

  // Positive 1: `$fp` (`30`) holding `SFmode` `const_double` when `!frame_pointer_needed`.
  {
    const std::string pos_fp =
        run_case("(set (reg:SF 30 $fp) (const_double:SF (cc0) 0 1070596096))",
                 "(set (reg:SF 38 $f6) (reg:SF 30 $fp))", /*frame_pointer_needed=*/false, o2_prof);
    EXPECT_NE(pos_fp.find("REG_EQUIV (const_double:SF (cc0) 0 1070596096)"), std::string::npos)
        << pos_fp;
  }
  // Positive 2: `$s7` (`23`) holding `SFmode` `const_double` across a loop call.
  {
    const std::string pos_s7 =
        run_case("(set (reg:SF 23 s7) (const_double:SF (cc0) 0 1069547520))",
                 "(set (reg:SF 38 $f6) (reg:SF 23 s7))", /*frame_pointer_needed=*/false, o2_prof);
    EXPECT_NE(pos_s7.find("REG_EQUIV (const_double:SF (cc0) 0 1069547520)"), std::string::npos)
        << pos_s7;
  }
  // Positive 3: even GPR `$s6` (`22`) holding `DFmode` `const_double` under `-mgp32`.
  {
    const std::string pos_df =
        run_case("(set (reg:DF 22 s6) (const_double:DF (cc0) 0 1070596096))",
                 "(set (reg:DF 38 $f6) (reg:DF 22 s6))", /*frame_pointer_needed=*/false, o2_prof);
    EXPECT_NE(pos_df.find("REG_EQUIV (const_double:DF (cc0) 0 1070596096)"), std::string::npos)
        << pos_df;
  }
  // Negative 1: `$fp` (`30`) is fixed when `frame_pointer_needed == true`.
  {
    const std::string neg_fp =
        run_case("(set (reg:SF 30 $fp) (const_double:SF (cc0) 0 1070596096))",
                 "(set (reg:SF 38 $f6) (reg:SF 30 $fp))", /*frame_pointer_needed=*/true, o2_prof);
    EXPECT_EQ(neg_fp.find("REG_EQUIV"), std::string::npos) << neg_fp;
  }
  // Negative 2: odd GPR `$s7` (`23`) cannot hold `DFmode` under `-mgp32` (`mips.c:3445-3446`).
  {
    const std::string neg_odd_df =
        run_case("(set (reg:DF 23 s7) (const_double:DF (cc0) 0 1070596096))",
                 "(set (reg:DF 38 $f6) (reg:DF 23 s7))", /*frame_pointer_needed=*/false, o2_prof);
    EXPECT_EQ(neg_odd_df.find("REG_EQUIV"), std::string::npos) << neg_odd_df;
  }
  // Negative 3: `-msingle-float` forbids `DFmode` in FPRs (`mips.c:3453`).
  {
    const std::string neg_sf_fpr =
        run_case("(set (reg:DF 52 $f20) (const_double:DF (cc0) 0 1070596096))",
                 "(set (reg:DF 38 $f6) (reg:DF 52 $f20))", /*frame_pointer_needed=*/false,
                 single_float_prof);
    EXPECT_EQ(neg_sf_fpr.find("REG_EQUIV"), std::string::npos) << neg_sf_fpr;
  }
}

TEST(SchedStage0AttributionTest,
     Stage0RmwCallKillRematCalleeSavedFpSpillAndSched2AchievableStoreTailEquiv) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  const CompilationProfile mips1_o2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"}};

  // Part 1 (`flow.c:1606-1615`): single-step ALU RMW on call-used `$v1 (3)`
  // dying at a non-copy ALU reader before a clobbering `CALL_INSN` receives
  // `(REG_DEAD v1)` on the RMW (positive), whereas a plain reg-to-reg copy
  // consumer (`move a0, v1`) — even across a 2-step GPR RMW chain — or a
  // non-outgoing memory store suppresses it (negative).
  auto run_rmw_call = [&](bool plain_copy_consumer, bool store_v1_to_mem, bool two_step_rmw) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 24;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.AddPatternOnly("(set (reg:SI 3 v1) (xor:SI (reg:SI 3 v1) (const_int 7)))");
    if (two_step_rmw) {
      b0.AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (const_int 3)))");
    }
    if (store_v1_to_mem) {
      b0.AddPatternOnly(
          "(set (mem:SI (reg:SI 5 a1)) (reg:SI 3 v1)) (expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
    } else if (plain_copy_consumer) {
      b0.AddPatternOnly(
          "(set (reg:SI 4 a0) (reg:SI 3 v1)) (expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
    } else {
      b0.AddPatternOnly(
          "(set (reg:SI 4 a0) (plus:SI (reg:SI 3 v1) (reg:SI 5 a1))) "
          "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
    }
    const size_t call_idx = b0.instructions.size();
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Helper\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    b0.rtl_insns[call_idx].has_explicit_call_fusage = true;
    b0.rtl_insns[call_idx].call_fusage = {
        RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4))};
    cfg.rpo_blocks = {std::move(b0)};
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof);
    return cfg.rpo_blocks[0].instructions[1];
  };
  EXPECT_NE(
      run_rmw_call(/*plain_copy_consumer=*/false, /*store_v1_to_mem=*/false, /*two_step_rmw=*/false)
          .find("REG_DEAD (reg:SI 3 v1)"),
      std::string::npos);
  EXPECT_EQ(
      run_rmw_call(/*plain_copy_consumer=*/true, /*store_v1_to_mem=*/false, /*two_step_rmw=*/false)
          .find("REG_DEAD (reg:SI 3 v1)"),
      std::string::npos);
  EXPECT_EQ(
      run_rmw_call(/*plain_copy_consumer=*/true, /*store_v1_to_mem=*/false, /*two_step_rmw=*/true)
          .find("REG_DEAD (reg:SI 3 v1)"),
      std::string::npos);
  EXPECT_EQ(
      run_rmw_call(/*plain_copy_consumer=*/false, /*store_v1_to_mem=*/true, /*two_step_rmw=*/false)
          .find("REG_DEAD (reg:SI 3 v1)"),
      std::string::npos);

  // Part 2 (`reload1.c:657-663, 2204-2240, 2769-2782`): prologue-saved `$f30 (62)`
  // carrying >= 2 note-less `const_double` rematerialization loads in a body block
  // has `(REG_DEAD $f30)` stripped from its `mult:DF` consumers (positive), whereas
  // a single `const_double` load OR a non-stack `(mem:DF (reg:SI 4 a0))` load into
  // `$f30` in the exit block keeps `(REG_DEAD $f30)` (negative).
  auto run_remat_f30 = [&](bool two_const_double_defs, bool non_stack_exit_load) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.saved_fpr_regnos = {62};
    cfg.rpo_blocks.resize(3);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:DF 62 $f30))");
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].has_label = true;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].successors = {2};
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:DF 62 $f30) (const_double:DF (cc0) 0 1071644672))");
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:DF 34 $f2) (mult:DF (reg:DF 44 $f12) (reg:DF 62 $f30))) "
        "(expr_list:REG_DEAD (reg:DF 62 $f30) (nil))");
    if (two_const_double_defs) {
      cfg.rpo_blocks[1].AddPatternOnly(
          "(set (reg:DF 62 $f30) (const_double:DF (cc0) 0 1070596096))");
      cfg.rpo_blocks[1].AddPatternOnly(
          "(set (reg:DF 36 $f4) (mult:DF (reg:DF 44 $f12) (reg:DF 62 $f30))) "
          "(expr_list:REG_DEAD (reg:DF 62 $f30) (nil))");
    } else {
      cfg.rpo_blocks[1].AddPatternOnly(
          "(set (reg:DF 36 $f4) (mult:DF (reg:DF 44 $f12) (reg:DF 46 $f14)))");
    }
    cfg.rpo_blocks[1].SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].predecessors = {1};
    cfg.rpo_blocks[2].AddPatternOnly(
        "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 34 $f2) (reg:DF 36 $f4)))");
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:DF 32 $f0))");
    cfg.rpo_blocks[2].AddPatternOnly(
        non_stack_exit_load
            ? "(set (reg:DF 62 $f30) (mem:DF (reg:SI 4 a0)))"
            : "(set (reg:DF 62 $f30) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24))))");
    cfg.rpo_blocks[2].AddPatternOnly(
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 32)))");
    cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    cfg.rpo_blocks[2].SyncRtlInsnsFromInstructions();
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &mips1_o2);
    NormalizeStage0PostReloadRegNotes(&cfg, df, mips1_o2);
    return cfg.rpo_blocks[1].instructions[1];
  };
  EXPECT_EQ(run_remat_f30(/*two_const_double_defs=*/true, /*non_stack_exit_load=*/false)
                .find("REG_DEAD (reg:DF 62 $f30)"),
            std::string::npos);
  EXPECT_NE(run_remat_f30(/*two_const_double_defs=*/false, /*non_stack_exit_load=*/false)
                .find("REG_DEAD (reg:DF 62 $f30)"),
            std::string::npos);
  EXPECT_NE(run_remat_f30(/*two_const_double_defs=*/true, /*non_stack_exit_load=*/true)
                .find("REG_DEAD (reg:DF 62 $f30)"),
            std::string::npos);

  // Part 3 (`jump.c:2371-2563` + `local-alloc.c:990-1005`): pure fallthrough
  // store tail preceded by load-containing preds synthesizes `REG_EQUIV` when
  // expanded `pred + tail` is `kSched2`-achievable (positive), and skips it when
  // an independent tail insn would be hoisted into the load-delay slot (negative).
  auto run_store_tail_equiv = [&](bool make_sched2_unachievable) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(5);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {2, 1};
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 6 a2) (const_int 0)) (label_ref L2) (pc)))");
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].successors = {3};
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 12))))");
    if (!make_sched2_unachievable) {
      cfg.rpo_blocks[1].AddPatternOnly(
          "(set (reg:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 5 a1))) "
          "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    } else {
      cfg.rpo_blocks[1].AddPatternOnly(
          "(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 8))))");
    }
    cfg.rpo_blocks[1].AddPatternOnly("(set (pc) (label_ref L3))");
    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].predecessors = {0};
    cfg.rpo_blocks[2].successors = {3};
    cfg.rpo_blocks[2].AddPatternOnly(
        "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 12))))");
    cfg.rpo_blocks[2].AddPatternOnly(
        "(set (reg:SI 2 v0) (minus:SI (reg:SI 8 t0) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    cfg.rpo_blocks[3].id = 3;
    cfg.rpo_blocks[3].has_label = true;
    cfg.rpo_blocks[3].predecessors = {1, 2};
    cfg.rpo_blocks[3].successors = {4};
    cfg.rpo_blocks[3].AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 12))) (reg:SI 2 v0)) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    if (make_sched2_unachievable) {
      cfg.rpo_blocks[3].AddPatternOnly("(set (reg:SI 3 v1) (const_int 22))");
      cfg.rpo_blocks[3].AddPatternOnly(
          "(set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 16))) (reg:SI 3 v1)) "
          "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
    }
    cfg.rpo_blocks[4].id = 4;
    cfg.rpo_blocks[4].has_label = true;
    cfg.rpo_blocks[4].predecessors = {3};
    cfg.rpo_blocks[4].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 12))))");
    cfg.rpo_blocks[4].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[4].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    for (auto& blk : cfg.rpo_blocks) blk.SyncRtlInsnsFromInstructions();
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    SynthesizeStage0PostReloadMemRegEquivNotes(&cfg, df, o2_prof);
    return cfg.rpo_blocks[2].instructions[1];
  };
  EXPECT_NE(run_store_tail_equiv(/*make_sched2_unachievable=*/false)
                .find("REG_EQUIV (mem:SI (plus:SI (reg:SI 4 a0) (const_int 12)))"),
            std::string::npos);
  EXPECT_EQ(run_store_tail_equiv(/*make_sched2_unachievable=*/true)
                .find("REG_EQUIV (mem:SI (plus:SI (reg:SI 4 a0) (const_int 12)))"),
            std::string::npos);
}

TEST(SchedStage0AttributionTest,
     CaseCDeadNoteAllowsSingleSetParallelProducerUnderExpensiveOptsOnly) {
  // Mirrors `stmt.c:2435-2451` (`preserve_subexpressions_p`) +
  // `expr.c:4066-4067`: under `-fexpensive-optimizations` (`-O2`), a
  // single-`SET` `PARALLEL` producer (e.g., `ashldi3` with scratch clobber)
  // writes a fresh pseudo that dies (`REG_DEAD`) at the consuming RMW, whereas
  // at `-O1` (`!flag_expensive_optimizations`) or for a multi-`SET` `PARALLEL`
  // producer, Case C must NOT attach `REG_DEAD`.
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};

  auto run_case = [&](const CompilationProfile& prof, bool multi_set_parallel) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = true;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly(
        multi_set_parallel
            ? "(parallel[ (set (reg:DI 8 t0) (ashift:DI (reg:DI 4 a0) (const_int 3))) "
              "(set (reg:SI 10 t2) (const_int 0)) ] )"
            : "(parallel[ (set (reg:DI 8 t0) (ashift:DI (reg:DI 4 a0) (const_int 3))) "
              "(clobber (reg:SI 1 at)) ] )");
    b0.AddPatternOnly("(set (reg:DI 8 t0) (ior:DI (reg:DI 8 t0) (reg:DI 6 a2)))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.AddPatternOnly("(set (reg/i:DI 2 v0) (reg:DI 8 t0))");
    b1.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b1.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[0].instructions[1];
  };

  // Positive: `-O2` (`flag_expensive_optimizations`) with single-`SET` `PARALLEL`.
  const std::string pos_o2 = run_case(o2_prof, /*multi_set_parallel=*/false);
  EXPECT_NE(pos_o2.find("REG_DEAD (reg:DI 8 t0)"), std::string::npos) << pos_o2;

  // Contrast / Negative 1: `-O1` (`!flag_expensive_optimizations`) does NOT attach.
  const std::string neg_o1 = run_case(o1_prof, /*multi_set_parallel=*/false);
  EXPECT_EQ(neg_o1.find("REG_DEAD (reg:DI 8 t0)"), std::string::npos) << neg_o1;

  // Negative 2: multi-`SET` `PARALLEL` under `-O2` does NOT attach.
  const std::string neg_multi = run_case(o2_prof, /*multi_set_parallel=*/true);
  EXPECT_EQ(neg_multi.find("REG_DEAD (reg:DI 8 t0)"), std::string::npos) << neg_multi;
}

TEST(SchedStage0AttributionTest, Stage0RmwMuldi3HiWordExtendDiPairAndAcyclicDiamondJoin) {
  const CompilationProfile o2_mips1{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"},
  };

  // Part 1 (`optabs.c:1059-1138`, `config/mips/mips.md:1014-1023`): stepping
  // back past O32 `muldi3` in-place high-word `plus:SI` updates (both bare
  // `(reg:SI 12 t4)` and `(subreg:SI (reg:DI 12 t4) 0)`) reaches the dead
  // `DImode` `HI:LO` output reload and attaches `(REG_DEAD (reg:DI 12 t4))`
  // on the consuming `DI` RMW (positives); without the `HI:LO` reload, or when
  // the other `plus:SI` operand reads `t5` (low word of `t4:DI`), `t4` does
  // NOT receive `REG_DEAD` (negatives).
  auto run_muldi3_case = [&](bool has_md_def, bool use_subreg_hi, bool other_reads_lo) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    if (has_md_def) {
      b0.AddPatternOnly(
          "(parallel[ (set (reg:DI 64 hi) (mult:DI (zero_extend:DI (reg:SI 4 a0)) "
          "(zero_extend:DI (reg:SI 5 a1)))) (clobber (reg:SI 66 accum)) ] )");
      b0.AddPatternOnly("(set (reg:DI 12 t4) (reg:DI 64 hi))");
    }
    const std::string hi_op = use_subreg_hi ? "(subreg:SI (reg:DI 12 t4) 0)" : "(reg:SI 12 t4)";
    const std::string other_op = other_reads_lo ? "(reg:SI 13 t5)" : "(reg:SI 11 t3)";
    const std::string note_str = other_reads_lo ? "" : " (expr_list:REG_DEAD (reg:SI 11 t3) (nil))";
    b0.AddPatternOnly("(set " + hi_op + " (plus:SI " + hi_op + " " + other_op + "))" + note_str);
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 12 t4) (plus:DI (reg:DI 12 t4) (reg:DI 6 a2))) "
        "(clobber (reg:SI 2 v0)) ] )");
    b0.AddPatternOnly(
        "(set (reg/i:DI 2 v0) (reg:DI 12 t4)) (expr_list:REG_DEAD (reg:DI 12 t4) (nil))");
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_mips1);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_mips1, /*strip_jump2_consumed_deaths=*/false);
    return b0.instructions[has_md_def ? 3u : 1u];
  };
  {
    const std::string pos_bare =
        run_muldi3_case(/*has_md_def=*/true, /*use_subreg_hi=*/false, /*other_reads_lo=*/false);
    EXPECT_NE(pos_bare.find("REG_DEAD (reg:DI 12 t4)"), std::string::npos) << pos_bare;
    const std::string pos_subreg =
        run_muldi3_case(/*has_md_def=*/true, /*use_subreg_hi=*/true, /*other_reads_lo=*/false);
    EXPECT_NE(pos_subreg.find("REG_DEAD (reg:DI 12 t4)"), std::string::npos) << pos_subreg;
    const std::string neg_no_md =
        run_muldi3_case(/*has_md_def=*/false, /*use_subreg_hi=*/false, /*other_reads_lo=*/false);
    EXPECT_EQ(neg_no_md.find("REG_DEAD (reg:DI 12 t4)"), std::string::npos) << neg_no_md;
    const std::string neg_reads_lo =
        run_muldi3_case(/*has_md_def=*/true, /*use_subreg_hi=*/true, /*other_reads_lo=*/true);
    EXPECT_EQ(neg_reads_lo.find("REG_DEAD (reg:DI 12 t4)"), std::string::npos) << neg_reads_lo;
  }

  // Part 2 (`optabs.c:2441-2525` `emit_no_conflict_block`): O32 2-insn
  // `zero_extend:DI` word pair (`(subreg:SI (reg:DI 4 a0) 1)` from non-const
  // load + `(subreg:SI (reg:DI 4 a0) 0) = 0`) attaches `(REG_DEAD (reg:DI 4 a0))`
  // on a following `DI` RMW (positive); a pure 2-word constant `(0, 7)` does
  // NOT trigger `emit_no_conflict_block` (negative).
  auto run_extend_pair_case = [&](bool non_const_low_word) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly(
        non_const_low_word
            ? "(set (subreg:SI (reg:DI 4 a0) 1) (zero_extend:SI (mem:HI (reg:SI 16 s0))))"
            : "(set (subreg:SI (reg:DI 4 a0) 1) (const_int 7))");
    b0.AddPatternOnly("(set (subreg:SI (reg:DI 4 a0) 0) (const_int 0))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 4 a0) (ashift:DI (reg:DI 4 a0) (const_int 3))) "
        "(clobber (reg:SI 8 t0)) ] )");
    b0.AddPatternOnly(
        "(set (reg/i:DI 2 v0) (reg:DI 4 a0)) (expr_list:REG_DEAD (reg:DI 4 a0) (nil))");
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_mips1);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_mips1, /*strip_jump2_consumed_deaths=*/false);
    return b0.instructions[2];
  };
  {
    const std::string pos = run_extend_pair_case(/*non_const_low_word=*/true);
    EXPECT_NE(pos.find("REG_DEAD (reg:DI 4 a0)"), std::string::npos) << pos;
    const std::string neg = run_extend_pair_case(/*non_const_low_word=*/false);
    EXPECT_EQ(neg.find("REG_DEAD (reg:DI 4 a0)"), std::string::npos) << neg;

    // Also verify `REG_LIBCALL` clobber + `REG_NO_CONFLICT` input-sharing
    // (`v1 = v0; v0 = v0 >> 31`, where both word sets read `v0`) still attaches
    // `(REG_DEAD (reg:DI 2 v0))` on the subsequent `ashift:DI` RMW.
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 2 v0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b0.AddPatternOnly("(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))");
    b0.AddPatternOnly("(set (reg:SI 3 v1) (reg:SI 2 v0))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (ashiftrt:SI (reg:SI 2 v0) (const_int 31)))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 2 v0) (ashift:DI (reg:DI 2 v0) (const_int 4))) "
        "(clobber (reg:SI 8 t0)) ] )");
    b0.AddPatternOnly(
        "(parallel[ (set (reg/i:DI 2 v0) (plus:DI (reg:DI 2 v0) (reg:DI 6 a2))) "
        "(clobber (reg:SI 8 t0)) ] )");
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_mips1);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_mips1, /*strip_jump2_consumed_deaths=*/false);
    EXPECT_NE(b0.instructions[4].find("REG_DEAD (reg:DI 2 v0)"), std::string::npos)
        << b0.instructions[4];
  }

  // Part 3 (`flow.c:2506-2515` + `ComputeTransitiveForbidMergeOut`):
  // - Standard C diamonds `if (cond) x += b; else x = b ^ 5;` (both `SI` and
  //   `DI` call-used GPRs, as well as FPR `$f2:SF`) represent a single
  //   multi-set user variable (`reg_n_sets == 3`) and MUST NOT receive a
  //   spurious `(REG_DEAD t0)` in `NormalizeStage0PostReloadRegNotes`.
  // - Multi-word `ComputeTransitiveForbidMergeOut`: in an acyclic diamond
  //   where a paradoxical-subword arm RMW `(subreg:SI (reg:HI 8 t0) 0)` can
  //   split into a join (positive when sibling arm independently defines `t0`),
  //   an in-place `(subreg:SI (reg:HI 8 t0) 0)` RMW in the sibling arm
  //   propagates `forbid` and suppresses the split (negative).
  auto run_standard_diamond_case = [&](int mode_kind) {
    // 0 = SI GPR (`if (cond) x = x + a2; else x = a2 ^ 5`),
    // 1 = DI GPR, 2 = SF FPR.
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(4);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1, 2};
    if (mode_kind == 0) {
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg:SI 8 t0) (ashift:SI (reg:SI 4 a0) (const_int 2)))");
    } else if (mode_kind == 1) {
      cfg.rpo_blocks[0].AddPatternOnly("(set (reg:DI 8 t0) (xor:DI (reg:DI 4 a0) (reg:DI 6 a2)))");
    } else {
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg:SF 34 $f2) (plus:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))");
    }
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L2) (pc)))");

    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].successors = {3};
    if (mode_kind == 0) {
      cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (reg:SI 6 a2)))");
    } else if (mode_kind == 1) {
      cfg.rpo_blocks[1].AddPatternOnly("(set (reg:DI 8 t0) (xor:DI (reg:DI 6 a2) (reg:DI 8 t0)))");
    } else {
      cfg.rpo_blocks[1].AddPatternOnly(
          "(set (reg:SF 34 $f2) (mult:SF (reg:SF 34 $f2) (reg:SF 44 $f12)))");
    }
    cfg.rpo_blocks[1].AddPatternOnly("(set (pc) (label_ref L3))");

    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].predecessors = {0};
    cfg.rpo_blocks[2].successors = {3};
    if (mode_kind == 0) {
      cfg.rpo_blocks[2].AddPatternOnly("(set (reg:SI 8 t0) (xor:SI (reg:SI 6 a2) (const_int 5)))");
    } else if (mode_kind == 1) {
      cfg.rpo_blocks[2].AddPatternOnly("(set (reg:DI 8 t0) (not:DI (reg:DI 6 a2)))");
    } else {
      cfg.rpo_blocks[2].AddPatternOnly(
          "(set (reg:SF 34 $f2) (minus:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))");
    }

    cfg.rpo_blocks[3].id = 3;
    cfg.rpo_blocks[3].has_label = true;
    cfg.rpo_blocks[3].predecessors = {1, 2};
    if (mode_kind == 0) {
      cfg.rpo_blocks[3].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 8 t0))");
      cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:SI 2 v0))");
    } else if (mode_kind == 1) {
      cfg.rpo_blocks[3].AddPatternOnly("(set (reg/i:DI 2 v0) (reg:DI 8 t0))");
      cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:DI 2 v0))");
    } else {
      cfg.rpo_blocks[3].AddPatternOnly("(set (reg/i:SF 32 $f0) (reg:SF 34 $f2))");
      cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:SF 32 $f0))");
    }
    cfg.rpo_blocks[3].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_mips1);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_mips1, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[1].instructions[0];
  };
  {
    const std::string neg_si = run_standard_diamond_case(/*mode_kind=*/0);
    EXPECT_EQ(neg_si.find("REG_DEAD (reg:SI 8 t0)"), std::string::npos) << neg_si;
    const std::string neg_di = run_standard_diamond_case(/*mode_kind=*/1);
    EXPECT_EQ(neg_di.find("REG_DEAD (reg:DI 8 t0)"), std::string::npos) << neg_di;
    const std::string neg_fp = run_standard_diamond_case(/*mode_kind=*/2);
    EXPECT_EQ(neg_fp.find("REG_DEAD (reg:SF 34 $f2)"), std::string::npos) << neg_fp;
  }

  auto run_subword_forbid_diamond_case = [&](bool sibling_in_place_subreg_rmw) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(4);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1, 2};
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:HI 8 t0) (mem:HI (reg:SI 4 a0)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) (label_ref L2) (pc)))");

    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].successors = {3};
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (subreg:SI (reg:HI 8 t0) 0) (plus:SI (subreg:SI (reg:HI 8 t0) 0) (reg:SI 6 a2)))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (pc) (label_ref L3))");

    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].predecessors = {0};
    cfg.rpo_blocks[2].successors = {3};
    if (sibling_in_place_subreg_rmw) {
      cfg.rpo_blocks[2].AddPatternOnly(
          "(set (subreg:SI (reg:HI 8 t0) 0) (xor:SI (subreg:SI (reg:HI 8 t0) 0) (const_int 5)))");
    } else {
      cfg.rpo_blocks[2].AddPatternOnly("(set (reg:HI 8 t0) (mem:HI (reg:SI 6 a2)))");
    }

    cfg.rpo_blocks[3].id = 3;
    cfg.rpo_blocks[3].has_label = true;
    cfg.rpo_blocks[3].predecessors = {1, 2};
    cfg.rpo_blocks[3].AddPatternOnly("(set (reg/i:SI 2 v0) (zero_extend:SI (reg:HI 8 t0)))");
    cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[3].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_mips1);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_mips1, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[1].instructions[0];
  };
  {
    const std::string pos = run_subword_forbid_diamond_case(/*sibling_in_place_subreg_rmw=*/false);
    EXPECT_NE(pos.find("REG_DEAD (reg:HI 8 t0)"), std::string::npos) << pos;
    const std::string neg = run_subword_forbid_diamond_case(/*sibling_in_place_subreg_rmw=*/true);
    EXPECT_EQ(neg.find("REG_DEAD (reg:HI 8 t0)"), std::string::npos) << neg;
  }

  // Part 4 (`sched.c:2469-2501` `birthing_insn_p` + `flow.c:2506-2515`):
  // `ApplyStage2BirthingSplitChoices` emits a 2-alternative `ChoicePoint`
  // scoped to `{0, 1}` for an acyclic global diamond RMW under `-O2` (`alt = 0`
  // keeps merged fast path, `alt = 1` attaches `(REG_DEAD (reg:SI 8 t0))`),
  // while `-O1` (`!RunsSched1`) emits no choice and leaves `B1` untouched.
  auto run_sched1_birthing_diamond_case = [&](const CompilationProfile& prof, size_t alt,
                                              std::vector<ChoicePoint>* choices_out) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(4);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1, 2};
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 4 a0) (const_int 3)))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 8 t0) (xor:SI (reg:SI 4 a0) (reg:SI 5 a1)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 6 a2) (const_int 0)) (label_ref L2) (pc)))");

    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].successors = {3};
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (reg:SI 6 a2)))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (pc) (label_ref L3))");

    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].predecessors = {0};
    cfg.rpo_blocks[2].successors = {3};
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg:SI 8 t0) (xor:SI (reg:SI 6 a2) (const_int 5)))");

    cfg.rpo_blocks[3].id = 3;
    cfg.rpo_blocks[3].has_label = true;
    cfg.rpo_blocks[3].predecessors = {1, 2};
    cfg.rpo_blocks[3].AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 9 t1)))");
    cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[3].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, prof, /*strip_jump2_consumed_deaths=*/false);
    std::vector<ChoicePoint> local_choices;
    ApplyStage2BirthingSplitChoices(&cfg, prof, {}, &local_choices);
    if (choices_out != nullptr) {
      *choices_out = local_choices;
    }
    if (alt > 0 && !local_choices.empty()) {
      StageAssignments asgn;
      asgn[local_choices[0].choice_id] = alt;
      ApplyStage2BirthingSplitChoices(&cfg, prof, asgn, nullptr);
    }
    return cfg.rpo_blocks[1].instructions[0];
  };
  {
    const CompilationProfile o1_mips1{.optimize_level = 1, .c_flags = {"-O1", "-mips1"}};
    std::vector<ChoicePoint> o2_choices;
    const std::string alt0 = run_sched1_birthing_diamond_case(o2_mips1, /*alt=*/0, &o2_choices);
    EXPECT_EQ(alt0.find("REG_DEAD (reg:SI 8 t0)"), std::string::npos) << alt0;
    ASSERT_EQ(o2_choices.size(), 1u);
    EXPECT_EQ(o2_choices[0].num_alternatives, 2u);
    EXPECT_EQ(o2_choices[0].scope.block_indices, (absl::btree_set<size_t>{0, 1}));

    const std::string alt1 = run_sched1_birthing_diamond_case(o2_mips1, /*alt=*/1, nullptr);
    EXPECT_NE(alt1.find("REG_DEAD (reg:SI 8 t0)"), std::string::npos) << alt1;

    std::vector<ChoicePoint> o1_choices;
    const std::string neg_o1 = run_sched1_birthing_diamond_case(o1_mips1, /*alt=*/1, &o1_choices);
    EXPECT_TRUE(o1_choices.empty());
    EXPECT_EQ(neg_o1.find("REG_DEAD (reg:SI 8 t0)"), std::string::npos) << neg_o1;
  }
}

TEST(SchedStage0AttributionTest, EntryAbiParamCopyRmwAndCallSlotDeadPositiveAndNegative) {
  // Mirrors `function.c:3680` (`assign_parms`) + `local-alloc.c:1211-1297, 1722`
  // (`block_alloc` / `combine_regs`) + `reorg.c:2889-2955`:
  // 1. Entry block `0` copies unmodified ABI arg `$a0` -> `$t0 (REG_DEAD a0)`,
  //    performs RMW `$t0 = $t0 + 3`, and consumes `$t0` in a non-copy ALU call
  //    delay slot carrying `(REG_DEAD (const_int 0))` where `$t0` is clobbered
  //    and unused by the call -> attaches `(REG_DEAD (reg:SI 8 t0))` (positive).
  //    Non-entry block, modified `$a0`, non-ABI-arg source, missing `(REG_DEAD a0)`,
  //    or plain-copy delay-slot consumer all suppress the note (negatives).
  // 2. Entry block `0` copies unmodified ABI arg `$a1` -> callee-saved `$s0
  //    (REG_DEAD a1)` across an intervening `CALL_INSN` before RMW `$s0 = ($a2 < $s0)`
  //    -> attaches `(REG_DEAD (reg:SI 16 s0))` (positive); non-ABI-arg source or
  //    modified `$a1` suppresses the note (negatives).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-O2"}};

  enum class CallerCase {
    kPositive,
    kNegNonEntryBlock,
    kNegModifiedArg,
    kNegNonAbiSource,
    kNegMissingSrcDead,
    kNegCopySlotConsumer,
  };
  auto run_caller_case = [&](CallerCase c) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = false;
    cfg.sideband.frame_size_bytes = 24;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {31};
    const bool two_blocks = (c == CallerCase::kNegNonEntryBlock);
    cfg.rpo_blocks.resize(two_blocks ? 2 : 1);
    if (two_blocks) {
      cfg.rpo_blocks[0].id = 0;
      cfg.rpo_blocks[0].successors = {1};
      cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 5 a1) (const_int 1)))");
      cfg.rpo_blocks[1].id = 1;
      cfg.rpo_blocks[1].predecessors = {0};
    } else {
      cfg.rpo_blocks[0].id = 0;
    }
    RtlBasicBlock& blk = cfg.rpo_blocks.back();
    blk.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -24)))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 31 ra))");
    if (c == CallerCase::kNegModifiedArg) {
      blk.AddPatternOnly("(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    }
    const std::string src_reg =
        (c == CallerCase::kNegNonAbiSource) ? "(reg:SI 9 t1)" : "(reg:SI 4 a0)";
    const std::string copy_notes = (c == CallerCase::kNegMissingSrcDead)
                                       ? ""
                                       : absl::StrCat(" (expr_list:REG_DEAD ", src_reg, " (nil))");
    blk.AddPatternOnly(absl::StrCat("(set (reg:SI 8 t0) ", src_reg, ")", copy_notes));
    const size_t rmw_idx = blk.instructions.size();
    blk.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (const_int 3)))");
    const std::string slot_pat =
        (c == CallerCase::kNegCopySlotConsumer)
            ? "(set (reg:SI 5 a1) (reg:SI 8 t0))"
            : "(set (reg:SI 5 a1) (ashift:SI (reg:SI 8 t0) (const_int 2)))";
    blk.AddPatternOnly(
        absl::StrCat("(sequence [(call_insn (parallel[ (set (reg:SI 2 v0) "
                     "(call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 16))) "
                     "(clobber (reg:SI 31 ra)) ] )) (insn ",
                     slot_pat, " (expr_list:REG_DEAD (const_int 0) (nil)))])"));
    blk.AddPatternOnly("(use (reg/i:SI 2 v0))");
    blk.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    for (RtlBasicBlock& b : cfg.rpo_blocks) b.SyncRtlInsnsFromInstructions();
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks.back().instructions[rmw_idx];
  };

  EXPECT_NE(run_caller_case(CallerCase::kPositive).find("REG_DEAD (reg:SI 8 t0)"),
            std::string::npos);
  for (CallerCase neg :
       {CallerCase::kNegNonEntryBlock, CallerCase::kNegModifiedArg, CallerCase::kNegNonAbiSource,
        CallerCase::kNegMissingSrcDead, CallerCase::kNegCopySlotConsumer}) {
    EXPECT_EQ(run_caller_case(neg).find("REG_DEAD (reg:SI 8 t0)"), std::string::npos);
  }

  enum class CalleeSavedCase { kPositive, kNegNonAbiSource, kNegModifiedArg };
  auto run_cs_case = [&](CalleeSavedCase c) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = false;
    cfg.sideband.frame_size_bytes = 24;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 31};
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -24)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 16 s0))");
    if (c == CalleeSavedCase::kNegModifiedArg) {
      b0.AddPatternOnly("(set (reg:SI 5 a1) (plus:SI (reg:SI 5 a1) (const_int 1)))");
    }
    const std::string src_reg =
        (c == CalleeSavedCase::kNegNonAbiSource) ? "(reg:SI 9 t1)" : "(reg:SI 5 a1)";
    b0.AddPatternOnly(absl::StrCat("(set (reg:SI 16 s0) ", src_reg, ") (expr_list:REG_DEAD ",
                                   src_reg, " (nil))"));
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int "
        "16))) (clobber (reg:SI 31 ra)) ] )");
    const size_t rmw_idx = b0.instructions.size();
    b0.AddPatternOnly("(set (reg:SI 16 s0) (lt:SI (reg:SI 2 v0) (reg:SI 16 s0)))");
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (const_int 7))) "
        "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    return b0.instructions[rmw_idx];
  };

  EXPECT_NE(run_cs_case(CalleeSavedCase::kPositive).find("REG_DEAD (reg:SI 16 s0)"),
            std::string::npos);
  EXPECT_EQ(run_cs_case(CalleeSavedCase::kNegNonAbiSource).find("REG_DEAD (reg:SI 16 s0)"),
            std::string::npos);
  EXPECT_EQ(run_cs_case(CalleeSavedCase::kNegModifiedArg).find("REG_DEAD (reg:SI 16 s0)"),
            std::string::npos);

  // Negative (`local-alloc.c:1303-1350` `REG_NO_CONFLICT` multi-word sign-extend):
  // entry ABI arg copy `v0 = a0 (REG_DEAD a0)` followed by `v1 = v0; v0 = v0 >> 31`
  // consumed as a wider `(reg:DI 2 v0)` must NOT attach `(REG_DEAD (reg:SI 2 v0))`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 2 v0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b0.AddPatternOnly("(set (reg:SI 3 v1) (reg:SI 2 v0))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (ashiftrt:SI (reg:SI 2 v0) (const_int 31)))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg/i:DI 2 v0) (ashift:DI (reg:DI 2 v0) (const_int 4))) "
        "(clobber (reg:SI 8 t0)) ] )");
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    EXPECT_EQ(b0.instructions[2].find("REG_DEAD (reg:SI 2 v0)"), std::string::npos)
        << b0.instructions[2];
  }
}

TEST(SchedStage0AttributionTest, LocalOutTailAllowsDisjointAnnulledDelaySlotAndRejectsTouching) {
  // Mirrors `reorg.c:3588-3620` (`fill_slots_from_thread`): in
  // `CheckStage0LocalOutTail`, a trailing `in_struct` annulled delay slot on
  // disjoint registers must NOT block a global-to-local FP RMW `(REG_DEAD $f2)`
  // (positive), whereas an `in_struct` annulled delay slot that reads or writes
  // `$f2` must still block it (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-O2"}};
  auto run_case = [&](bool slot_touches_f2) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(4);

    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SF 34 $f2) (plus:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))");

    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].successors = {2, 3};
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SF 34 $f2) (mult:SF (reg:SF 34 $f2) (reg:SF 44 $f12)))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (mem:SF (reg:SI 4 a0)) (reg:SF 34 $f2))");
    const std::string slot_pat =
        slot_touches_f2 ? "(set (reg:SF 38 $f6) (plus:SF (reg:SF 34 $f2) (reg:SF 44 $f12)))"
                        : "(set (reg:SI 2 v0) (lt:SI (reg:SI 8 t0) (const_int 2048)))";
    cfg.rpo_blocks[1].AddPatternOnly(absl::StrCat(
        "(sequence [(jump_insn/u (set (pc) (if_then_else (ne:SI (reg:SI 5 a1) (const_int 0)) "
        "(label_ref L3) (pc)))) (insn/s ",
        slot_pat, ")])"));

    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].predecessors = {1};
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SF 32 $f0) (reg:SF 44 $f12))");
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SF 32 $f0))");
    cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    cfg.rpo_blocks[3].id = 3;
    cfg.rpo_blocks[3].has_label = true;
    cfg.rpo_blocks[3].predecessors = {1};
    cfg.rpo_blocks[3].AddPatternOnly("(set (reg/i:SF 32 $f0) (reg:SF 46 $f14))");
    cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:SF 32 $f0))");
    cfg.rpo_blocks[3].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    for (RtlBasicBlock& b : cfg.rpo_blocks) b.SyncRtlInsnsFromInstructions();
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[1].instructions[0];
  };

  const std::string pos = run_case(/*slot_touches_f2=*/false);
  EXPECT_NE(pos.find("REG_DEAD (reg:SF 34 $f2)"), std::string::npos) << pos;
  const std::string neg = run_case(/*slot_touches_f2=*/true);
  EXPECT_EQ(neg.find("REG_DEAD (reg:SF 34 $f2)"), std::string::npos) << neg;
}

TEST(SchedStage0AttributionTest, ApplyStage2BirthingSplitChoicesHandlesFprAndUnpackedDelaySlotRmw) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-O2"}};

  // Part 1 (`sched.c:2469-2549` `birthing_insn_p` / `adjust_priority`):
  // In an acyclic non-diamond CFG `B0 -> {B1, B2}, B1 -> B3`, B1 has both a
  // global-to-global FP RMW on `$f8` and a global-to-local FP RMW on `$f2`.
  // `NormalizeStage0PostReloadRegNotes` deterministically attaches
  // `(REG_DEAD $f2)` for the global-to-local RMW, and Stage 2
  // `ApplyStage2BirthingSplitChoices` emits a 2-alternative `ChoicePoint`
  // scoped to `{0, 1}` for `$f8` (`alt = 0` keeps merged, `alt = 1` attaches
  // `(REG_DEAD (reg:SF 40 $f8))`). Adding a cycle `B3 -> B0` makes the web
  // cyclic and suppresses the birthing split `ChoicePoint` (negative).
  auto build_fpr_cfg = [&](bool add_backedge) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(4);

    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1, 2};
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SF 36 $f4) (mult:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SF 34 $f2) (plus:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SF 40 $f8) (minus:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (mem:SF (reg:SI 6 a2)) (reg:SF 36 $f4))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) (label_ref L2) (pc)))");

    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].predecessors = {0};
    if (add_backedge) {
      cfg.rpo_blocks[1].has_label = true;
      cfg.rpo_blocks[1].predecessors.push_back(3);
    }
    cfg.rpo_blocks[1].successors = {3};
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SF 40 $f8) (plus:SF (reg:SF 40 $f8) (reg:SF 44 $f12)))");
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SF 34 $f2) (plus:SF (reg:SF 34 $f2) (reg:SF 46 $f14)))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (mem:SF (reg:SI 4 a0)) (reg:SF 34 $f2))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (pc) (label_ref L3))");

    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].predecessors = {0};
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SF 32 $f0) (reg:SF 44 $f12))");
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SF 32 $f0))");
    cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    cfg.rpo_blocks[3].id = 3;
    cfg.rpo_blocks[3].has_label = true;
    cfg.rpo_blocks[3].predecessors = {1};
    cfg.rpo_blocks[3].AddPatternOnly(
        "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 40 $f8) (reg:SF 44 $f12)))");
    if (add_backedge) {
      cfg.rpo_blocks[3].successors = {1};
      cfg.rpo_blocks[3].AddPatternOnly("(set (pc) (label_ref L1))");
    } else {
      cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:SF 32 $f0))");
      cfg.rpo_blocks[3].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    }

    for (RtlBasicBlock& b : cfg.rpo_blocks) b.SyncRtlInsnsFromInstructions();
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg;
  };
  {
    RtlControlFlowGraph pos_cfg = build_fpr_cfg(/*add_backedge=*/false);
    EXPECT_NE(pos_cfg.rpo_blocks[1].instructions[1].find("REG_DEAD (reg:SF 34 $f2)"),
              std::string::npos);
    std::vector<ChoicePoint> choices;
    ApplyStage2BirthingSplitChoices(&pos_cfg, o2_prof, {}, &choices);
    EXPECT_EQ(pos_cfg.rpo_blocks[1].instructions[0].find("REG_DEAD (reg:SF 40 $f8)"),
              std::string::npos);
    ASSERT_EQ(choices.size(), 1u);
    EXPECT_EQ(choices[0].scope.block_indices, (absl::btree_set<size_t>{0, 1}));
    StageAssignments asgn;
    asgn[choices[0].choice_id] = 1;
    ApplyStage2BirthingSplitChoices(&pos_cfg, o2_prof, asgn, nullptr);
    EXPECT_NE(pos_cfg.rpo_blocks[1].instructions[0].find("REG_DEAD (reg:SF 40 $f8)"),
              std::string::npos)
        << pos_cfg.rpo_blocks[1].instructions[0];

    RtlControlFlowGraph cyclic_cfg = build_fpr_cfg(/*add_backedge=*/true);
    std::vector<ChoicePoint> cyclic_choices;
    ApplyStage2BirthingSplitChoices(&cyclic_cfg, o2_prof, {}, &cyclic_choices);
    EXPECT_TRUE(cyclic_choices.empty());
  }

  // Part 2: after Stage 1 unpacks call + jump delay slots in an acyclic CFG,
  // `ApplyStage2BirthingSplitChoices` emits a 2-alternative split choice for
  // B1's callee-saved RMW on `$s2` (`alt = 1` attaches `(REG_DEAD (reg:SI 18 s2))`).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = false;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {17, 18, 21, 31};
    cfg.rpo_blocks.resize(4);

    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1, 2};
    b0.AddPatternOnly("(note NOTE_INSN_LOOP_BEG)");
    b0.AddPatternOnly("(set (reg:SI 10 t2) (plus:SI (reg:SI 4 a0) (const_int 4)))");
    b0.AddPatternOnly("(set (reg:SI 17 s1) (plus:SI (reg:SI 6 a2) (const_int 3)))");
    b0.AddPatternOnly("(set (reg:SI 18 s2) (xor:SI (reg:SI 5 a1) (const_int 5)))");
    const size_t call_idx = b0.instructions.size();
    b0.AddPatternOnly(
        "(sequence [(call_insn (parallel[ (set (reg:SI 2 v0) "
        "(call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 16))) "
        "(clobber (reg:SI 31 ra)) ] )) "
        "(insn (set (reg:SI 4 a0) (mem:SI (reg:SI 10 t2))))])");
    b0.AddPatternOnly("(set (reg:SI 7 a3) (plus:SI (reg:SI 2 v0) (const_int 1)))");
    b0.AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 7 a3) (const_int 0)) "
        "(label_ref L2) (pc)))) "
        "(insn (set (reg:SI 8 t0) (ashift:SI (reg:SI 21 s5) (const_int 2))) "
        "(expr_list:REG_DEAD (const_int 0) (nil)))])");

    RtlBasicBlock& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.predecessors = {0};
    b1.successors = {3};
    b1.AddPatternOnly("(set (reg:SI 18 s2) (plus:SI (reg:SI 18 s2) (reg:SI 8 t0)))");
    b1.AddPatternOnly("(set (pc) (label_ref L3))");

    RtlBasicBlock& b2 = cfg.rpo_blocks[2];
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0};
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 17 s1) (reg:SI 21 s5)))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    RtlBasicBlock& b3 = cfg.rpo_blocks[3];
    b3.id = 3;
    b3.has_label = true;
    b3.predecessors = {1};
    b3.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 17 s1) (reg:SI 18 s2)))");
    b3.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b3.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    for (RtlBasicBlock& b : cfg.rpo_blocks) b.SyncRtlInsnsFromInstructions();
    b0.rtl_insns[call_idx].has_explicit_call_fusage = true;
    b0.rtl_insns[call_idx].call_fusage = {
        RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4))};
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    RtlControlFlowGraph unpacked = InvertPass01DbrSchedule(cfg, o2_prof);
    std::vector<ChoicePoint> choices;
    ApplyStage2BirthingSplitChoices(&unpacked, o2_prof, {}, &choices);
    ASSERT_EQ(choices.size(), 1u);
    EXPECT_EQ(choices[0].scope.block_indices, (absl::btree_set<size_t>{0, 1}));
    StageAssignments asgn;
    asgn[choices[0].choice_id] = 1;
    ApplyStage2BirthingSplitChoices(&unpacked, o2_prof, asgn, nullptr);
    bool saw_s2_dead = false;
    for (const std::string& line : unpacked.rpo_blocks[1].instructions) {
      if (line.find("REG_DEAD (reg:SI 18 s2)") != std::string::npos) {
        saw_s2_dead = true;
      }
    }
    EXPECT_TRUE(saw_s2_dead) << unpacked.FormatSummary();
  }
}

TEST(SchedStage0AttributionTest, FpConstPoolRmwForwardKillPureReaderBeforeCallPositiveAndNegative) {
  // Mirrors `flow.c:1606-1615` (`propagate_block`) + `local-alloc.c:1200-1700, 1722`
  // (`VerifyStage0LocalScratchForwardKill`): when a `const_double` constant-pool
  // load into call-used `$f2` (`34`) is updated in place by an RMW and then dies
  // at a pure non-store reader `(REG_DEAD $f2)` before a clobbering `CALL_INSN`,
  // Stage 0 attaches `(REG_DEAD (reg:DF 34 $f2))` on the RMW (positive). An
  // intervening second RMW, a non-`const_double` FP ALU def, or an intervening
  // memory store of `$f2` suppresses the note (negatives).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-O2"}};
  enum class Mode { kPositive, kNegInterveningRmw, kNegNonConstPoolDef, kNegMemStore };
  auto run_case = [&](Mode mode) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = false;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 31 ra))");
    b0.AddPatternOnly(mode == Mode::kNegNonConstPoolDef
                          ? "(set (reg:DF 34 $f2) (neg:DF (reg:DF 46 $f14)))"
                          : "(set (reg:DF 34 $f2) (const_double:DF (cc0) 0 1072693248))");
    const size_t rmw_idx = b0.instructions.size();
    b0.AddPatternOnly("(set (reg:DF 34 $f2) (plus:DF (reg:DF 34 $f2) (reg:DF 44 $f12)))");
    if (mode == Mode::kNegInterveningRmw) {
      b0.AddPatternOnly("(set (reg:DF 34 $f2) (mult:DF (reg:DF 34 $f2) (reg:DF 46 $f14)))");
    }
    if (mode == Mode::kNegMemStore) {
      b0.AddPatternOnly("(set (mem:DF (reg:SI 4 a0)) (reg:DF 34 $f2))");
    }
    b0.AddPatternOnly(
        "(set (reg:DF 44 $f12) (div:DF (reg:DF 46 $f14) (reg:DF 34 $f2))) "
        "(expr_list:REG_DEAD (reg:DF 34 $f2) (nil))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg/i:DF 32 $f0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly("(use (reg/i:DF 32 $f0))");
    b0.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 32)))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[0].instructions[rmw_idx];
  };

  EXPECT_NE(run_case(Mode::kPositive).find("REG_DEAD (reg:DF 34 $f2)"), std::string::npos);
  for (Mode neg : {Mode::kNegInterveningRmw, Mode::kNegNonConstPoolDef, Mode::kNegMemStore}) {
    EXPECT_EQ(run_case(neg).find("REG_DEAD (reg:DF 34 $f2)"), std::string::npos);
  }
}

TEST(SchedStage0AttributionTest, ApplyStage0VolatileBaseChoicesPriorityEncodedInChoiceId) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kDbr;
  RtlBasicBlock b0;
  b0.id = 0;
  // `r4` (`a0`): disjoint store + load -> priority 2
  // `r5` (`a1`): two reads -> priority 1
  // `r16` (`s0`): single read in a multi-mem block -> priority 0
  b0.AddPatternOnly("(set (mem:SI (reg:SI 4 a0)) (reg:SI 6 a2))");
  b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 4))))");
  b0.AddPatternOnly("(set (reg:SI 9 t1) (mem:SI (reg:SI 5 a1)))");
  b0.AddPatternOnly("(set (reg:SI 10 t2) (mem:SI (plus:SI (reg:SI 5 a1) (const_int 4))))");
  b0.AddPatternOnly("(set (reg:SI 11 t3) (mem:SI (reg:SI 16 s0)))");
  b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 9 t1)))");
  b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
  b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
  b0.SyncRtlInsnsFromInstructions();
  cfg.rpo_blocks = {std::move(b0)};

  std::vector<ChoicePoint> choices;
  ApplyStage0VolatileBaseChoices(&cfg, o2_prof, {}, &choices);

  absl::btree_map<std::string, uint64_t> label_to_cid;
  for (const ChoicePoint& cp : choices) {
    label_to_cid[cp.debug_label] = cp.choice_id;
  }
  ASSERT_TRUE(label_to_cid.contains("s0_vol_base_r4"));
  ASSERT_TRUE(label_to_cid.contains("s0_vol_base_r5"));
  ASSERT_TRUE(label_to_cid.contains("s0_vol_base_r16"));
  // Even though `4 < 5 < 16`, priority bits in `choice_id` must place `r4`
  // (priority 2) strictly above `r5` (priority 1) and `r16` (priority 0) so
  // `PipelineSolver`'s `btree_map` + `*explain_keys.rbegin()` flips `r4` first.
  EXPECT_LT(label_to_cid["s0_vol_base_r16"], label_to_cid["s0_vol_base_r5"]);
  EXPECT_LT(label_to_cid["s0_vol_base_r5"], label_to_cid["s0_vol_base_r4"]);
}

TEST(SchedStage0AttributionTest, ApplyStage2RmwRetractChoicesPositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000"}};

  auto build_cfg = [](bool attach_rmw_dead) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.AddPatternOnly(attach_rmw_dead ? "(set (reg:SI 8 t0) (xor:SI (reg:SI 8 t0) (reg:SI 5 a1))) "
                                        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))"
                                      : "(set (reg:SI 8 t0) (xor:SI (reg:SI 8 t0) (reg:SI 5 a1)))");
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (const_int 7))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return cfg;
  };

  // Positive: self-set RMW carrying `(REG_DEAD t0)` emits a 2-alt Stage 2
  // retraction `ChoicePoint` (`alt = 0` keeps note, `alt = 1` strips it and
  // records `orig_idx = 1` in `retracted_orig_idxs_out`).
  RtlControlFlowGraph pos = build_cfg(/*attach_rmw_dead=*/true);
  std::vector<ChoicePoint> choices;
  ApplyStage2RmwRetractChoices(&pos, o2_prof, {}, &choices);
  ASSERT_EQ(choices.size(), 1u);
  EXPECT_EQ(choices[0].num_alternatives, 2u);
  EXPECT_NE(pos.rpo_blocks[0].instructions[1].find("REG_DEAD (reg:SI 8 t0)"), std::string::npos);

  StageAssignments asgn;
  asgn[choices[0].choice_id] = 1;
  absl::btree_map<size_t, absl::btree_set<size_t>> retracted;
  ApplyStage2RmwRetractChoices(&pos, o2_prof, asgn, nullptr, &retracted);
  EXPECT_EQ(pos.rpo_blocks[0].instructions[1].find("REG_DEAD (reg:SI 8 t0)"), std::string::npos);
  EXPECT_EQ(retracted[0], (absl::btree_set<size_t>{1}));

  // Negative 1: without `(REG_DEAD t0)` on the RMW, no choice is emitted.
  RtlControlFlowGraph neg_no_dead = build_cfg(/*attach_rmw_dead=*/false);
  std::vector<ChoicePoint> neg_choices;
  ApplyStage2RmwRetractChoices(&neg_no_dead, o2_prof, {}, &neg_choices);
  EXPECT_TRUE(neg_choices.empty());

  // Negative 2: `-O1` emits no choice and leaves the note untouched.
  RtlControlFlowGraph neg_o1 = build_cfg(/*attach_rmw_dead=*/true);
  std::vector<ChoicePoint> o1_choices;
  ApplyStage2RmwRetractChoices(&neg_o1, o1_prof, {}, &o1_choices);
  EXPECT_TRUE(o1_choices.empty());
  EXPECT_NE(neg_o1.rpo_blocks[0].instructions[1].find("REG_DEAD (reg:SI 8 t0)"), std::string::npos);
}

TEST(SchedStage0AttributionTest,
     ApplyStage2SubwordAndiChoicesNarrowStoreAndInPlacePositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips1", "-funsigned-char"}};

  auto build_cfg = [](bool clobber_between) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    // Intervening narrow `mem:QI` store of `$t0` still allows narrowing the
    // following `andi 255` (`zero_extend:SI (reg:QI 8 t0)`).
    b0.AddPatternOnly("(set (mem:QI (reg:SI 5 a1)) (reg:QI 8 t0))");
    if (clobber_between) {
      b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (reg:SI 6 a2)))");
    }
    b0.AddPatternOnly("(set (reg:SI 8 t0) (and:SI (reg:SI 8 t0) (const_int 255)))");
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (const_int 3))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return cfg;
  };

  // Positive: `andi 255` after a `mem:QI` store emits a Stage 2 subword
  // narrowing choice converting `(and:SI (reg:SI 8 t0) (const_int 255))` to
  // `(zero_extend:SI (reg:QI 8 t0))` with `(REG_DEAD (reg:QI 8 t0))`.
  RtlControlFlowGraph pos = build_cfg(/*clobber_between=*/false);
  std::vector<ChoicePoint> pos_choices;
  ApplyStage2SubwordAndiChoices(&pos, o2_prof, {}, &pos_choices);
  ASSERT_EQ(pos_choices.size(), 1u);
  ASSERT_GT(pos_choices[0].num_alternatives, 1u);
  bool saw_narrowed_qi = false;
  for (size_t alt = 1; alt < pos_choices[0].num_alternatives; ++alt) {
    RtlControlFlowGraph cand = pos;
    StageAssignments asgn;
    asgn[pos_choices[0].choice_id] = alt;
    ApplyStage2SubwordAndiChoices(&cand, o2_prof, asgn, nullptr);
    const std::string& andi_line = cand.rpo_blocks[0].instructions[2];
    if (andi_line.find("(zero_extend:SI (reg:QI 8 t0))") != std::string::npos &&
        andi_line.find("REG_DEAD (reg:QI 8 t0)") != std::string::npos) {
      saw_narrowed_qi = true;
    }
  }
  EXPECT_TRUE(saw_narrowed_qi);

  // Negative: an intervening `mem:SI` load into `$t0` produces a full `SI`
  // value (not a narrowable subword producer), suppressing producer-narrowing
  // `(zero_extend:SI (reg:QI 8 t0))` on `$t0` (only the full-`SI`
  // `(zero_extend:SI (subreg:QI (reg:SI 8 t0) 0))` form from `final.c:2542-2543`
  // may be offered).
  RtlControlFlowGraph neg = build_cfg(/*clobber_between=*/true);
  std::vector<ChoicePoint> neg_choices;
  ApplyStage2SubwordAndiChoices(&neg, o2_prof, {}, &neg_choices);
  for (const ChoicePoint& cp : neg_choices) {
    for (size_t alt = 1; alt < cp.num_alternatives; ++alt) {
      RtlControlFlowGraph cand = neg;
      StageAssignments asgn;
      asgn[cp.choice_id] = alt;
      ApplyStage2SubwordAndiChoices(&cand, o2_prof, asgn, nullptr);
      EXPECT_EQ(cand.rpo_blocks[0].instructions[3].find("(zero_extend:SI (reg:QI 8 t0))"),
                std::string::npos)
          << cand.rpo_blocks[0].instructions[3];
    }
  }
}

TEST(SchedStage0AttributionTest,
     ApplyStage2CombineRmwChoicesRespectsRetractedExclusionPositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};

  auto build_cfg = []() {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (xor:SI (reg:SI 8 t0) (reg:SI 5 a1)))");
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (const_int 5))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return cfg;
  };

  // Positive: un-split RMW at `orig_idx = 1` emits a Stage 2 `combine_regs` RMW
  // split choice attaching `(REG_DEAD (reg:SI 8 t0))` and reporting `1` in
  // `split_rmw_orig_idxs_out`.
  RtlControlFlowGraph pos = build_cfg();
  std::vector<ChoicePoint> choices;
  ApplyStage2CombineRmwChoices(&pos, o2_prof, {}, &choices);
  ASSERT_EQ(choices.size(), 1u);
  ASSERT_EQ(choices[0].num_alternatives, 2u);
  StageAssignments asgn;
  asgn[choices[0].choice_id] = 1;
  absl::btree_map<size_t, absl::btree_set<size_t>> splits;
  ApplyStage2CombineRmwChoices(&pos, o2_prof, asgn, nullptr, /*retracted_orig_idxs=*/{}, &splits);
  EXPECT_NE(pos.rpo_blocks[0].instructions[1].find("REG_DEAD (reg:SI 8 t0)"), std::string::npos);
  EXPECT_EQ(splits[0], (absl::btree_set<size_t>{1}));

  // Negative: when `orig_idx = 1` is listed in `retracted_orig_idxs`, it is
  // skipped and no split choice is emitted.
  RtlControlFlowGraph neg = build_cfg();
  std::vector<ChoicePoint> neg_choices;
  const absl::btree_map<size_t, absl::btree_set<size_t>> retracted = {{0, {1}}};
  ApplyStage2CombineRmwChoices(&neg, o2_prof, {}, &neg_choices, retracted);
  EXPECT_TRUE(neg_choices.empty());
}

TEST(SchedStage0AttributionTest,
     ApplyStage2PureReaderChoicesTransfersInvertedDeadPositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};

  auto build_cfg = [](bool independent_earlier_load) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    if (independent_earlier_load) {
      // `sched2` hoisted 3-cycle load insn 1 ahead of 1-cycle ALU insn 2; Stage 0
      // places `(REG_DEAD t0)` on post-`sched2` last reader insn 2, while
      // pre-`sched2` order `[0, 2, 1, 3]` had `(REG_DEAD t0)` on insn 1.
      b0.AddPatternOnly("(set (reg:SI 9 t1) (mem:SI (reg:SI 8 t0)))");
      b0.AddPatternOnly(
          "(set (reg:SI 10 t2) (xor:SI (reg:SI 8 t0) (const_int 3))) "
          "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    } else {
      // Insn 2 depends directly on insn 1 (`t1`), so insn 1 could never have
      // followed insn 2 pre-`sched2`.
      b0.AddPatternOnly("(set (reg:SI 9 t1) (mem:SI (reg:SI 8 t0)))");
      b0.AddPatternOnly(
          "(set (reg:SI 10 t2) (xor:SI (reg:SI 8 t0) (reg:SI 9 t1))) "
          "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    }
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 9 t1) (reg:SI 10 t2))) "
        "(expr_list:REG_DEAD (reg:SI 9 t1) (expr_list:REG_DEAD (reg:SI 10 t2) (nil)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return cfg;
  };

  // Positive: independent hoisted load insn 1 before `(REG_DEAD t0)` reader
  // insn 2 emits a Stage 2 pure-reader choice transferring `(REG_DEAD t0)` from
  // insn 2 back to insn 1.
  RtlControlFlowGraph pos = build_cfg(/*independent_earlier_load=*/true);
  std::vector<ChoicePoint> pos_choices;
  ApplyStage2PureReaderChoices(&pos, o2_prof, {}, &pos_choices);
  ASSERT_EQ(pos_choices.size(), 1u);
  ASSERT_GT(pos_choices[0].num_alternatives, 1u);
  bool saw_transferred = false;
  for (size_t alt = 0; alt < pos_choices[0].num_alternatives; ++alt) {
    RtlControlFlowGraph cand = build_cfg(/*independent_earlier_load=*/true);
    StageAssignments asgn;
    asgn[pos_choices[0].choice_id] = alt;
    ApplyStage2PureReaderChoices(&cand, o2_prof, asgn, nullptr);
    if (cand.rpo_blocks[0].instructions[1].find("REG_DEAD (reg:SI 8 t0)") != std::string::npos &&
        cand.rpo_blocks[0].instructions[2].find("REG_DEAD (reg:SI 8 t0)") == std::string::npos) {
      saw_transferred = true;
    }
  }
  EXPECT_TRUE(saw_transferred);

  // Negative: when insn 2 depends on insn 1 (`CanReach(1, 2)`), no pure-reader
  // transfer choice is emitted.
  RtlControlFlowGraph neg = build_cfg(/*independent_earlier_load=*/false);
  std::vector<ChoicePoint> neg_choices;
  ApplyStage2PureReaderChoices(&neg, o2_prof, {}, &neg_choices);
  EXPECT_TRUE(neg_choices.empty());
}

TEST(SchedStage0AttributionTest,
     ApplyStage2Sched2AttributionChoicesTierOrderingAndNumAlternativesInvariance) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips1", "-funsigned-char"}};

  // Block containing BOTH an `S2SW` subword `andi 255` candidate (`t0`) AND an
  // `S2RM` un-split RMW candidate (`t1`) so `ApplyStage2Sched2AttributionChoices`
  // exercises Tier 1 `S2SW` ordering, `S2RM` + `S2SW` cross-family candidates,
  // and strict `num_alternatives` invariance across all `alt` values.
  auto build_cfg = []() {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (and:SI (reg:SI 8 t0) (const_int 255)))");
    b0.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 5 a1) (const_int 2)))");
    b0.AddPatternOnly("(set (reg:SI 9 t1) (xor:SI (reg:SI 9 t1) (reg:SI 6 a2)))");
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 9 t1))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (expr_list:REG_DEAD (reg:SI 9 t1) (nil)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return cfg;
  };

  RtlControlFlowGraph cfg0 = build_cfg();
  std::vector<ChoicePoint> choices0;
  ApplyStage2Sched2AttributionChoices(&cfg0, o2_prof, {}, /*on_alias_update=*/{}, &choices0);
  ASSERT_EQ(choices0.size(), 1u);
  EXPECT_EQ(choices0[0].debug_label, "stage2_attr_b0");
  ASSERT_GE(choices0[0].num_alternatives, 4u);

  // Tier 1 places `S2SW` narrowing at `alt = 1` ahead of `S2RM` / cross-family
  // candidates, and `num_alternatives` must be identical regardless of which
  // `alt` is assigned.
  bool saw_sw_only_at_alt1 = false;
  bool saw_combined_rm_sw = false;
  for (size_t alt = 1; alt < choices0[0].num_alternatives; ++alt) {
    RtlControlFlowGraph cand = build_cfg();
    StageAssignments asgn;
    asgn[choices0[0].choice_id] = alt;
    std::vector<ChoicePoint> choices_alt;
    ApplyStage2Sched2AttributionChoices(&cand, o2_prof, asgn, /*on_alias_update=*/{}, &choices_alt);
    ASSERT_EQ(choices_alt.size(), 1u);
    EXPECT_EQ(choices_alt[0].choice_id, choices0[0].choice_id);
    EXPECT_EQ(choices_alt[0].num_alternatives, choices0[0].num_alternatives);
    const bool has_sw = cand.rpo_blocks[0].instructions[1].find("(zero_extend:SI (reg:QI 8 t0))") !=
                        std::string::npos;
    const bool has_rm =
        cand.rpo_blocks[0].instructions[3].find("REG_DEAD (reg:SI 9 t1)") != std::string::npos;
    if (alt == 1 && has_sw && !has_rm) {
      saw_sw_only_at_alt1 = true;
    }
    if (has_sw && has_rm) {
      saw_combined_rm_sw = true;
    }
  }
  EXPECT_TRUE(saw_sw_only_at_alt1);
  EXPECT_TRUE(saw_combined_rm_sw);
}

TEST(SchedStage0AttributionTest,
     ApplyStage2MemAliasChoicesVolatileStructFieldsAndZeroOffsetStructPtr) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};

  // Positive: volatile struct pointer `$a0` accessed at BOTH `off == 0` and
  // `off != 0` (`+4`, `+8`) alongside a fixed scalar stack store
  // `(mem:SI (+ sp 16))` (`!rtx_addr_varies_p`) must allow `mem/s/v:SI` on the
  // `off != 0` fields AND on the `off == 0` field (`kStructPtrZeroOffset`),
  // while never setting `/u` on any volatile `MEM`.
  auto build_cfg = [](bool include_nonzero_fields) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 8 t0) (mem/v:SI (reg:SI 4 a0)))");
    if (include_nonzero_fields) {
      b0.AddPatternOnly("(set (reg:SI 9 t1) (mem/v:SI (plus:SI (reg:SI 4 a0) (const_int 4))))");
      b0.AddPatternOnly("(set (mem/v:SI (plus:SI (reg:SI 4 a0) (const_int 8))) (reg:SI 5 a1))");
    }
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 6 a2))");
    b0.AddPatternOnly("(set (reg:SI 10 t2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 10 t2)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return cfg;
  };

  {
    RtlControlFlowGraph pos = build_cfg(/*include_nonzero_fields=*/true);
    std::vector<ChoicePoint> choices;
    ApplyStage2MemAliasChoices(&pos, o2_prof, {}, &choices);
    ASSERT_EQ(choices.size(), 1u);
    ASSERT_GT(choices[0].num_alternatives, 1u);
    bool saw_nonzero_sv = false;
    bool saw_zero_and_nonzero_sv = false;
    for (size_t alt = 1; alt < choices[0].num_alternatives; ++alt) {
      RtlControlFlowGraph cand = build_cfg(/*include_nonzero_fields=*/true);
      StageAssignments asgn;
      asgn[choices[0].choice_id] = alt;
      ApplyStage2MemAliasChoices(&cand, o2_prof, asgn, nullptr);
      const auto& insns = cand.rpo_blocks[0].instructions;
      const bool z0_sv = insns[0].find("mem/s/v:SI") != std::string::npos;
      const bool f4_sv = insns[1].find("mem/s/v:SI") != std::string::npos;
      const bool f8_sv = insns[2].find("mem/s/v:SI") != std::string::npos;
      // Volatile accesses must never be marked `/u`.
      EXPECT_EQ(insns[0].find("/u"), std::string::npos) << insns[0];
      EXPECT_EQ(insns[1].find("/u"), std::string::npos) << insns[1];
      EXPECT_EQ(insns[2].find("/u"), std::string::npos) << insns[2];
      if (f4_sv && f8_sv) saw_nonzero_sv = true;
      if (z0_sv && f4_sv && f8_sv) saw_zero_and_nonzero_sv = true;
    }
    EXPECT_TRUE(saw_nonzero_sv);
    EXPECT_TRUE(saw_zero_and_nonzero_sv);
  }

  // Negative: a scalar volatile pointer (`off == 0` ONLY, no `off != 0` accesses
  // on `(a0, ver)`) must NOT synthesize `kStructPtrZeroOffset` `/s` on `[a0+0]`.
  {
    RtlControlFlowGraph neg = build_cfg(/*include_nonzero_fields=*/false);
    std::vector<ChoicePoint> choices;
    ApplyStage2MemAliasChoices(&neg, o2_prof, {}, &choices);
    for (const ChoicePoint& cp : choices) {
      for (size_t alt = 1; alt < cp.num_alternatives; ++alt) {
        RtlControlFlowGraph cand = build_cfg(/*include_nonzero_fields=*/false);
        StageAssignments asgn;
        asgn[cp.choice_id] = alt;
        ApplyStage2MemAliasChoices(&cand, o2_prof, asgn, nullptr);
        EXPECT_EQ(cand.rpo_blocks[0].instructions[0].find("mem/s"), std::string::npos)
            << cand.rpo_blocks[0].instructions[0];
      }
    }
  }
}

TEST(SchedStage0AttributionTest,
     SynthesizeStage0MemRegEquivIdempotentWithConstDoubleAndStoreEquiv) {
  // Mirrors `local-alloc.c:990-1000, 1031-1032`: calling
  // `SynthesizeStage0PostReloadMemRegEquivNotes` twice (e.g. Stage 0 followed
  // by Stage 1 delay-slot recombination) must preserve BOTH `REG_EQUIV (MEM)`
  // (Rule A) and `REG_EQUIV (const_double)` on a single-def FP constant stored
  // to an outgoing stack argument slot.
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kDbr;
  cfg.sideband.frame_pointer_needed = false;
  cfg.sideband.frame_size_bytes = 0;
  cfg.sideband.outgoing_args_size = 32;
  cfg.sideband.saved_gpr_regnos = {31};
  RtlBasicBlock blk;
  blk.id = 0;
  blk.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -40)))");
  blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 31 ra))");
  blk.AddPatternOnly("(set (reg:SF 32 $f0) (const_double:SF (cc0) 0 1072693248))");
  blk.AddPatternOnly(
      "(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SF 32 $f0)) "
      "(expr_list:REG_DEAD (reg:SF 32 $f0) (nil))");
  blk.AddPatternOnly(
      "(parallel[ (call (mem:SI (symbol_ref:SI (\"Setup\"))) (const_int 32)) "
      "(clobber (reg:SI 31 ra)) ] )");
  blk.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
  blk.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
  blk.SyncRtlInsnsFromInstructions();
  cfg.rpo_blocks = {std::move(blk)};

  const HardRegDataflowResult df1 = RunHardRegDataflow(cfg, &o1_prof);
  SynthesizeStage0PostReloadMemRegEquivNotes(&cfg, df1, o1_prof);
  const std::string after_first = cfg.rpo_blocks[0].instructions[2];
  EXPECT_NE(after_first.find("REG_EQUIV (mem:SF (plus:SI (reg:SI 29 sp) (const_int 24)))"),
            std::string::npos)
      << after_first;
  EXPECT_NE(after_first.find("REG_EQUIV (const_double:SF (cc0) 0 1072693248)"), std::string::npos)
      << after_first;

  const HardRegDataflowResult df2 = RunHardRegDataflow(cfg, &o1_prof);
  SynthesizeStage0PostReloadMemRegEquivNotes(&cfg, df2, o1_prof);
  EXPECT_EQ(cfg.rpo_blocks[0].instructions[2], after_first);
}

TEST(SchedStage0AttributionTest, Stage2AttrMemoPreservesDistinctBlockMetadataAndAliasCallback) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips1", "-funsigned-char"}};

  // 1. Two distinct functions with identical block-0 instructions/successors/
  //    liveness (and different block-1 instructions so the full-CFG ring
  //    misses) must preserve block 0's distinct `start_vram`, `end_vram`,
  //    `has_label`, and `machine_instructions`.
  auto build_two_block_cfg = [](uint64_t b0_vram, bool b0_has_label, uint32_t raw_word,
                                int b1_ret_const) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.rpo_blocks.resize(2);

    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.start_vram = b0_vram;
    b0.end_vram = b0_vram + 0x20;
    b0.has_label = b0_has_label;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (and:SI (reg:SI 8 t0) (const_int 255)))");
    b0.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 5 a1) (const_int 2)))");
    b0.AddPatternOnly("(set (reg:SI 9 t1) (xor:SI (reg:SI 9 t1) (reg:SI 6 a2)))");
    b0.AddPatternOnly(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 9 t1))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (expr_list:REG_DEAD (reg:SI 9 t1) (nil)))");
    b0.SyncRtlInsnsFromInstructions();
    b0.rtl_insns[0].vram = b0_vram;
    Instruction minsn;
    minsn.raw_word = raw_word;
    minsn.vram = b0_vram;
    b0.rtl_insns[0].machine_instructions.push_back(minsn);

    RtlBasicBlock& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.AddPatternOnly(absl::StrCat("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int ",
                                   b1_ret_const, ")))"));
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b1.SyncRtlInsnsFromInstructions();
    return cfg;
  };

  RtlControlFlowGraph cfg_a = build_two_block_cfg(/*b0_vram=*/0x80001000u, /*b0_has_label=*/false,
                                                  /*raw_word=*/0x11111111u, /*b1_ret_const=*/1);
  RtlControlFlowGraph cfg_b = build_two_block_cfg(/*b0_vram=*/0x80002000u, /*b0_has_label=*/true,
                                                  /*raw_word=*/0x22222222u, /*b1_ret_const=*/2);

  std::vector<ChoicePoint> choices_a;
  ApplyStage2Sched2AttributionChoices(&cfg_a, o2_prof, {}, /*on_alias_update=*/{}, &choices_a);
  ASSERT_FALSE(choices_a.empty());

  std::vector<ChoicePoint> choices_b;
  ApplyStage2Sched2AttributionChoices(&cfg_b, o2_prof, {}, /*on_alias_update=*/{}, &choices_b);
  ASSERT_FALSE(choices_b.empty());
  EXPECT_EQ(cfg_b.rpo_blocks[0].start_vram, 0x80002000u);
  EXPECT_EQ(cfg_b.rpo_blocks[0].end_vram, 0x80002020u);
  EXPECT_TRUE(cfg_b.rpo_blocks[0].has_label);
  ASSERT_FALSE(cfg_b.rpo_blocks[0].rtl_insns.empty());
  ASSERT_EQ(cfg_b.rpo_blocks[0].rtl_insns[0].machine_instructions.size(), 1u);
  EXPECT_EQ(cfg_b.rpo_blocks[0].rtl_insns[0].machine_instructions[0].raw_word, 0x22222222u);
  EXPECT_EQ(cfg_b.rpo_blocks[0].rtl_insns[0].machine_instructions[0].vram, 0x80002000u);

  // 2. Outer memo ring must distinguish null vs non-null `on_alias_update` on
  //    the exact same CFG and profile so a prior null-callback call never
  //    suppresses `on_alias_update` during candidate building.
  RtlControlFlowGraph cfg_cb1 = build_two_block_cfg(/*b0_vram=*/0x80003000u, /*b0_has_label=*/false,
                                                    /*raw_word=*/0x33333333u, /*b1_ret_const=*/3);
  RtlControlFlowGraph cfg_cb2 = cfg_cb1;
  std::vector<ChoicePoint> choices_null_cb;
  ApplyStage2Sched2AttributionChoices(&cfg_cb1, o2_prof, {}, /*on_alias_update=*/{},
                                      &choices_null_cb);
  int alias_cb_calls = 0;
  std::vector<ChoicePoint> choices_with_cb;
  ApplyStage2Sched2AttributionChoices(
      &cfg_cb2, o2_prof, {}, [&](RtlControlFlowGraph*) { ++alias_cb_calls; }, &choices_with_cb);
  EXPECT_GT(alias_cb_calls, 0);
}

TEST(SchedStage0AttributionTest, ApplyStage2BirthingSplitPreservesDisjointBlockMemRegEquivNotes) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};

  // 4-block CFG with a cross-block FPR RMW birthing split scoped strictly to
  // `{0, 1}`, while disjoint block `2` carries a custom `REG_EQUIV (mem ...)`
  // note (mirroring a prior `stage2_attr_b2` alternative). Applying `alt = 1`
  // for `{0, 1}` must update `{0, 1}` without stripping block `2`'s note.
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kSched2;
  cfg.rpo_blocks.resize(4);

  cfg.rpo_blocks[0].id = 0;
  cfg.rpo_blocks[0].successors = {1, 2};
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SF 36 $f4) (mult:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SF 34 $f2) (plus:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SF 40 $f8) (minus:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))");
  cfg.rpo_blocks[0].AddPatternOnly("(set (mem:SF (reg:SI 6 a2)) (reg:SF 36 $f4))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) (label_ref L2) (pc)))");

  cfg.rpo_blocks[1].id = 1;
  cfg.rpo_blocks[1].predecessors = {0};
  cfg.rpo_blocks[1].successors = {3};
  cfg.rpo_blocks[1].AddPatternOnly(
      "(set (reg:SF 40 $f8) (plus:SF (reg:SF 40 $f8) (reg:SF 44 $f12)))");
  cfg.rpo_blocks[1].AddPatternOnly(
      "(set (reg:SF 34 $f2) (plus:SF (reg:SF 34 $f2) (reg:SF 46 $f14)))");
  cfg.rpo_blocks[1].AddPatternOnly("(set (mem:SF (reg:SI 4 a0)) (reg:SF 34 $f2))");
  cfg.rpo_blocks[1].AddPatternOnly("(set (pc) (label_ref L3))");

  cfg.rpo_blocks[2].id = 2;
  cfg.rpo_blocks[2].has_label = true;
  cfg.rpo_blocks[2].predecessors = {0};
  cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SF 32 $f0) (reg:SF 44 $f12))");
  cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SF 32 $f0))");
  cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

  cfg.rpo_blocks[3].id = 3;
  cfg.rpo_blocks[3].has_label = true;
  cfg.rpo_blocks[3].predecessors = {1};
  cfg.rpo_blocks[3].AddPatternOnly(
      "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 40 $f8) (reg:SF 44 $f12)))");
  cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:SF 32 $f0))");
  cfg.rpo_blocks[3].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

  for (RtlBasicBlock& b : cfg.rpo_blocks) b.SyncRtlInsnsFromInstructions();
  const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
  NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);

  // Inject a disjoint block-2 `REG_EQUIV (mem ...)` note as a prior Stage 2
  // per-block choice would produce.
  const std::string custom_b2_insn =
      "(set (reg/i:SF 32 $f0) (reg:SF 44 $f12)) "
      "(expr_list:REG_EQUIV (mem:SF (plus:SI (reg:SI 29 sp) (const_int 16))) (nil))";
  cfg.rpo_blocks[2].instructions[0] = custom_b2_insn;
  cfg.rpo_blocks[2].SyncRtlInsnsFromInstructions();

  std::vector<ChoicePoint> choices;
  ApplyStage2BirthingSplitChoices(&cfg, o2_prof, {}, &choices);
  ASSERT_EQ(choices.size(), 1u);
  EXPECT_EQ(choices[0].scope.block_indices, (absl::btree_set<size_t>{0, 1}));

  StageAssignments asgn;
  asgn[choices[0].choice_id] = 1;
  ApplyStage2BirthingSplitChoices(&cfg, o2_prof, asgn, nullptr);
  EXPECT_NE(cfg.rpo_blocks[1].instructions[0].find("REG_DEAD (reg:SF 40 $f8)"), std::string::npos)
      << cfg.rpo_blocks[1].instructions[0];
  EXPECT_EQ(cfg.rpo_blocks[2].instructions[0], custom_b2_insn);
}

TEST(SchedStage0AttributionTest, ApplyStage0FinalNoteChoicesLibcallAndNoConflictNotes) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const CompilationProfile o0_prof{.optimize_level = 0, .c_flags = {"-O0", "-mips1"}};

  // 1. Positive + Negative for `s0_libcall_notes_b0` (`optabs.c:2554-2625`):
  //    compiler `__*` libcall attaches `REG_LIBCALL` on the opening ABI arg
  //    setup and `REG_RETVAL` on the post-call return-value copy under `alt = 1`
  //    while leaving `alt = 0` untouched; regular user callees and `-O0` emit
  //    no choice.
  auto make_libcall_cfg = [](const std::string& callee) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:DI 4 a0) (reg:DI 16 s0))");
    b0.AddPatternOnly("(set (reg:DI 6 a2) (reg:DI 18 s2))");
    b0.AddPatternOnly("(parallel[ (set (reg:DI 2 v0) (call (mem:SI (symbol_ref:SI (\"" + callee +
                      "\"))) (const_int 0))) (clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly("(set (reg:DI 20 s4) (reg:DI 2 v0))");
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    return cfg;
  };
  {
    RtlControlFlowGraph cfg0 = make_libcall_cfg("__divdi3");
    const std::vector<std::string> orig_insns = cfg0.rpo_blocks[0].instructions;
    std::vector<ChoicePoint> choices;
    ApplyStage0FinalNoteChoices(&cfg0, o2_prof, {}, &choices);
    ASSERT_EQ(choices.size(), 1u);
    EXPECT_EQ(choices[0].stage, PipelineStage::kStage0FinalAndGas);
    EXPECT_EQ(choices[0].debug_label, "s0_libcall_notes_b0");
    EXPECT_EQ(choices[0].scope.block_indices, (absl::btree_set<size_t>{0}));
    EXPECT_EQ(choices[0].num_alternatives, 2u);
    EXPECT_EQ(cfg0.rpo_blocks[0].instructions, orig_insns);

    RtlControlFlowGraph cfg1 = make_libcall_cfg("__divdi3");
    StageAssignments asgn;
    asgn[choices[0].choice_id] = 1;
    ApplyStage0FinalNoteChoices(&cfg1, o2_prof, asgn, nullptr);
    EXPECT_NE(cfg1.rpo_blocks[0].instructions[0].find("insn_list:REG_LIBCALL"), std::string::npos)
        << cfg1.rpo_blocks[0].instructions[0];
    EXPECT_EQ(cfg1.rpo_blocks[0].instructions[1].find("REG_LIBCALL"), std::string::npos);
    EXPECT_NE(cfg1.rpo_blocks[0].instructions[3].find("insn_list:REG_RETVAL"), std::string::npos)
        << cfg1.rpo_blocks[0].instructions[3];

    // Negative 1a: non-libcall user callees and retail-style `__*` callees
    // (`__osDisableInt`, `__osGetSR`) emit 0 `s0_libcall_notes_b*` choices.
    for (const char* non_libcall : {"user_div64", "__osDisableInt", "__osGetSR"}) {
      RtlControlFlowGraph user_cfg = make_libcall_cfg(non_libcall);
      std::vector<ChoicePoint> user_choices;
      ApplyStage0FinalNoteChoices(&user_cfg, o2_prof, {}, &user_choices);
      EXPECT_TRUE(user_choices.empty()) << non_libcall;
    }

    // Negative 1b: `-O0` emits no choice even for `__divdi3`.
    RtlControlFlowGraph o0_cfg = make_libcall_cfg("__divdi3");
    std::vector<ChoicePoint> o0_choices;
    ApplyStage0FinalNoteChoices(&o0_cfg, o0_prof, {}, &o0_choices);
    EXPECT_TRUE(o0_choices.empty());

    // Positive 1c (`reorg.c:553, 2948`): when `reorg` packs the sole ABI arg
    // setup into a libcall's delay slot `(sequence [call, arg_setup])`, `alt = 1`
    // attaches a balanced `REG_LIBCALL` on `sequence.children[1]` and `REG_RETVAL`
    // on the return copy.
    {
      RtlControlFlowGraph dslot_cfg;
      dslot_cfg.pass = RtlPassKind::kDbr;
      dslot_cfg.rpo_blocks.resize(1);
      auto& b0 = dslot_cfg.rpo_blocks[0];
      b0.id = 0;
      b0.AddPatternOnly(
          "(sequence[ (call_insn (parallel[ (set (reg:DI 2 v0) (call (mem:SI "
          "(symbol_ref:SI (\"__fixdfdi\"))) (const_int 0))) (clobber (reg:SI 31 ra)) ] )) "
          "(insn (set (reg:DF 44 $f12) (reg:DF 52 $f20))) ] )");
      b0.AddPatternOnly("(set (reg:DI 16 s0) (reg:DI 2 v0))");
      b0.AddPatternOnly("(use (reg/i:DI 16 s0))");
      b0.SyncRtlInsnsFromInstructions();

      std::vector<ChoicePoint> dslot_choices;
      ApplyStage0FinalNoteChoices(&dslot_cfg, o2_prof, {}, &dslot_choices);
      ASSERT_EQ(dslot_choices.size(), 1u);
      StageAssignments alt1;
      alt1[dslot_choices[0].choice_id] = 1;
      ApplyStage0FinalNoteChoices(&dslot_cfg, o2_prof, alt1, nullptr);
      EXPECT_NE(dslot_cfg.rpo_blocks[0].instructions[0].find("insn_list:REG_LIBCALL"),
                std::string::npos)
          << dslot_cfg.rpo_blocks[0].instructions[0];
      EXPECT_NE(dslot_cfg.rpo_blocks[0].instructions[1].find("insn_list:REG_RETVAL"),
                std::string::npos)
          << dslot_cfg.rpo_blocks[0].instructions[1];
    }

    // Positive 1d (`jump.c:432-497, 3393-3456`, `gcc_context.cc:3414-3416`):
    // when `jump2` deletes the redundant incoming ABI arg copy ahead of a
    // libcall, `alt = 1` restores `REG_RETVAL` on the return copy without
    // pushing an unpaired `REG_LIBCALL`.
    {
      RtlControlFlowGraph elided_arg_cfg;
      elided_arg_cfg.pass = RtlPassKind::kDbr;
      elided_arg_cfg.rpo_blocks.resize(1);
      auto& b0 = elided_arg_cfg.rpo_blocks[0];
      b0.id = 0;
      b0.AddPatternOnly(
          "(parallel[ (set (reg:DF 32 $f0) (call (mem:SI (symbol_ref:SI (\"__floatdidf\"))) "
          "(const_int 0))) (clobber (reg:SI 31 ra)) ] )");
      b0.AddPatternOnly("(set (reg:DF 52 $f20) (reg:DF 32 $f0))");
      b0.AddPatternOnly("(use (reg/i:DF 52 $f20))");
      b0.SyncRtlInsnsFromInstructions();

      std::vector<ChoicePoint> elided_choices;
      ApplyStage0FinalNoteChoices(&elided_arg_cfg, o2_prof, {}, &elided_choices);
      ASSERT_EQ(elided_choices.size(), 1u);
      StageAssignments alt1;
      alt1[elided_choices[0].choice_id] = 1;
      ApplyStage0FinalNoteChoices(&elided_arg_cfg, o2_prof, alt1, nullptr);
      EXPECT_EQ(elided_arg_cfg.rpo_blocks[0].instructions[0].find("REG_LIBCALL"),
                std::string::npos);
      EXPECT_NE(elided_arg_cfg.rpo_blocks[0].instructions[1].find("insn_list:REG_RETVAL"),
                std::string::npos)
          << elided_arg_cfg.rpo_blocks[0].instructions[1];
    }

    // Negative 1c (`gcc_context.cc:3393-3416`): a libcall with no return copy
    // (`retval_idx`) emits 0 choices and never pushes an unpaired `REG_LIBCALL`,
    // and a crossing libcall whose return copy falls inside a subsequent
    // libcall's `[arg_start, retval]` span is never annotated.
    {
      RtlControlFlowGraph no_ret_cfg;
      no_ret_cfg.pass = RtlPassKind::kDbr;
      no_ret_cfg.rpo_blocks.resize(1);
      auto& b0 = no_ret_cfg.rpo_blocks[0];
      b0.id = 0;
      b0.AddPatternOnly("(set (reg:SI 4 a0) (reg:SI 16 s0))");
      b0.AddPatternOnly(
          "(parallel[ (set (reg:DI 2 v0) (call (mem:SI (symbol_ref:SI (\"__divdi3\"))) "
          "(const_int 0))) (clobber (reg:SI 31 ra)) ] )");
      b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
      b0.SyncRtlInsnsFromInstructions();
      const std::vector<std::string> before = b0.instructions;

      std::vector<ChoicePoint> no_ret_choices;
      ApplyStage0FinalNoteChoices(&no_ret_cfg, o2_prof, {}, &no_ret_choices);
      EXPECT_TRUE(no_ret_choices.empty());
      StageAssignments forced_alt1;
      forced_alt1[choices[0].choice_id] = 1;
      ApplyStage0FinalNoteChoices(&no_ret_cfg, o2_prof, forced_alt1, nullptr);
      EXPECT_EQ(no_ret_cfg.rpo_blocks[0].instructions, before);
    }
    {
      RtlControlFlowGraph cross_cfg;
      cross_cfg.pass = RtlPassKind::kDbr;
      cross_cfg.rpo_blocks.resize(1);
      auto& b0 = cross_cfg.rpo_blocks[0];
      b0.id = 0;
      b0.AddPatternOnly("(set (reg:SI 4 a0) (reg:SI 16 s0))");
      b0.AddPatternOnly(
          "(parallel[ (set (reg:DF 32 $f0) (call (mem:SI (symbol_ref:SI (\"__floatdidf\"))) "
          "(const_int 0))) (clobber (reg:SI 31 ra)) ] )");
      b0.AddPatternOnly("(set (reg:SI 5 a1) (reg:SI 17 s1))");
      b0.AddPatternOnly("(set (reg:DF 52 $f20) (reg:DF 32 $f0))");
      b0.AddPatternOnly(
          "(parallel[ (set (reg:SF 32 $f0) (call (mem:SI (symbol_ref:SI (\"__floatdisf\"))) "
          "(const_int 0))) (clobber (reg:SI 31 ra)) ] )");
      b0.AddPatternOnly("(set (reg:SF 54 $f22) (reg:SF 32 $f0))");
      b0.SyncRtlInsnsFromInstructions();

      std::vector<ChoicePoint> cross_choices;
      ApplyStage0FinalNoteChoices(&cross_cfg, o2_prof, {}, &cross_choices);
      ASSERT_EQ(cross_choices.size(), 1u);
      StageAssignments alt1;
      alt1[cross_choices[0].choice_id] = 1;
      ApplyStage0FinalNoteChoices(&cross_cfg, o2_prof, alt1, nullptr);
      // Both libcalls keep balanced `open_libcalls` depth: libcall 1's retval
      // does not cross libcall 2 (`arg_start` stops at non-ABI-arg `mov.d`), so
      // `open_libcalls` net depth is strictly 0.
      int depth = 0;
      for (const std::string& insn_s : cross_cfg.rpo_blocks[0].instructions) {
        if (insn_s.find("REG_LIBCALL") != std::string::npos) ++depth;
        if (insn_s.find("REG_RETVAL") != std::string::npos && depth > 0) --depth;
      }
      EXPECT_EQ(depth, 0);
    }
    // Negative 1d (`gcc_context.cc:3393-3416`): an arg-elided libcall inside or
    // after an open pre-existing `(clobber (reg:DI 16)) (insn_list:REG_LIBCALL
    // (nil))` (same block or prior block) must NOT receive an unpaired
    // `REG_RETVAL` that would pop the pre-existing `REG_LIBCALL`. Once a
    // pre-existing `REG_LIBCALL` is closed by a pre-existing `REG_RETVAL`,
    // downstream arg-elided libcalls remain eligible.
    {
      RtlControlFlowGraph open_same_blk;
      open_same_blk.pass = RtlPassKind::kDbr;
      open_same_blk.rpo_blocks.resize(1);
      auto& b0 = open_same_blk.rpo_blocks[0];
      b0.id = 0;
      b0.AddPatternOnly("(clobber (reg:DI 16 s0)) (insn_list:REG_LIBCALL (nil))");
      b0.AddPatternOnly(
          "(parallel[ (set (reg:DF 32 $f0) (call (mem:SI (symbol_ref:SI (\"__floatdidf\"))) "
          "(const_int 0))) (clobber (reg:SI 31 ra)) ] )");
      b0.AddPatternOnly("(set (reg:DF 52 $f20) (reg:DF 32 $f0))");
      b0.AddPatternOnly("(use (reg/i:DF 52 $f20))");
      b0.SyncRtlInsnsFromInstructions();

      std::vector<ChoicePoint> open_choices;
      ApplyStage0FinalNoteChoices(&open_same_blk, o2_prof, {}, &open_choices);
      EXPECT_TRUE(open_choices.empty());
      StageAssignments forced_alt1;
      forced_alt1[choices[0].choice_id] = 1;
      ApplyStage0FinalNoteChoices(&open_same_blk, o2_prof, forced_alt1, nullptr);
      EXPECT_EQ(open_same_blk.rpo_blocks[0].instructions[2].find("REG_RETVAL"), std::string::npos)
          << open_same_blk.rpo_blocks[0].instructions[2];
    }
    {
      RtlControlFlowGraph open_cross_blk;
      open_cross_blk.pass = RtlPassKind::kDbr;
      open_cross_blk.rpo_blocks.resize(2);
      auto& b0 = open_cross_blk.rpo_blocks[0];
      b0.id = 0;
      b0.successors = {1};
      b0.AddPatternOnly("(clobber (reg:DI 16 s0)) (insn_list:REG_LIBCALL (nil))");
      b0.SyncRtlInsnsFromInstructions();

      auto& b1 = open_cross_blk.rpo_blocks[1];
      b1.id = 1;
      b1.AddPatternOnly(
          "(parallel[ (set (reg:DF 32 $f0) (call (mem:SI (symbol_ref:SI (\"__floatdidf\"))) "
          "(const_int 0))) (clobber (reg:SI 31 ra)) ] )");
      b1.AddPatternOnly("(set (reg:DF 52 $f20) (reg:DF 32 $f0))");
      b1.AddPatternOnly("(set (reg:DI 4 a0) (reg:DI 18 s2))");
      b1.AddPatternOnly("(set (reg:DI 6 a2) (reg:DI 20 s4))");
      b1.AddPatternOnly(
          "(parallel[ (set (reg:DI 2 v0) (call (mem:SI (symbol_ref:SI (\"__divdi3\"))) "
          "(const_int 0))) (clobber (reg:SI 31 ra)) ] )");
      b1.AddPatternOnly("(set (reg:DI 22 s6) (reg:DI 2 v0))");
      b1.AddPatternOnly("(use (reg/i:DI 22 s6))");
      b1.SyncRtlInsnsFromInstructions();

      std::vector<ChoicePoint> cross_blk_choices;
      ApplyStage0FinalNoteChoices(&open_cross_blk, o2_prof, {}, &cross_blk_choices);
      ASSERT_EQ(cross_blk_choices.size(), 1u);
      EXPECT_EQ(cross_blk_choices[0].debug_label, "s0_libcall_notes_b1");
      StageAssignments alt1;
      alt1[cross_blk_choices[0].choice_id] = 1;
      ApplyStage0FinalNoteChoices(&open_cross_blk, o2_prof, alt1, nullptr);
      EXPECT_EQ(open_cross_blk.rpo_blocks[1].instructions[1].find("REG_RETVAL"), std::string::npos)
          << open_cross_blk.rpo_blocks[1].instructions[1];
      EXPECT_NE(open_cross_blk.rpo_blocks[1].instructions[2].find("insn_list:REG_LIBCALL"),
                std::string::npos)
          << open_cross_blk.rpo_blocks[1].instructions[2];
      EXPECT_NE(open_cross_blk.rpo_blocks[1].instructions[5].find("insn_list:REG_RETVAL"),
                std::string::npos)
          << open_cross_blk.rpo_blocks[1].instructions[5];
    }
    {
      RtlControlFlowGraph closed_cross_blk;
      closed_cross_blk.pass = RtlPassKind::kDbr;
      closed_cross_blk.rpo_blocks.resize(2);
      auto& b0 = closed_cross_blk.rpo_blocks[0];
      b0.id = 0;
      b0.successors = {1};
      b0.AddPatternOnly("(clobber (reg:DI 16 s0)) (insn_list:REG_LIBCALL (nil))");
      b0.AddPatternOnly("(set (reg:DI 16 s0) (reg:DI 16 s0)) (insn_list:REG_RETVAL (nil))");
      b0.SyncRtlInsnsFromInstructions();

      auto& b1 = closed_cross_blk.rpo_blocks[1];
      b1.id = 1;
      b1.AddPatternOnly(
          "(parallel[ (set (reg:DF 32 $f0) (call (mem:SI (symbol_ref:SI (\"__floatdidf\"))) "
          "(const_int 0))) (clobber (reg:SI 31 ra)) ] )");
      b1.AddPatternOnly("(set (reg:DF 52 $f20) (reg:DF 32 $f0))");
      b1.AddPatternOnly("(use (reg/i:DF 52 $f20))");
      b1.SyncRtlInsnsFromInstructions();

      std::vector<ChoicePoint> closed_choices;
      ApplyStage0FinalNoteChoices(&closed_cross_blk, o2_prof, {}, &closed_choices);
      ASSERT_EQ(closed_choices.size(), 1u);
      EXPECT_EQ(closed_choices[0].debug_label, "s0_libcall_notes_b1");
      StageAssignments alt1;
      alt1[closed_choices[0].choice_id] = 1;
      ApplyStage0FinalNoteChoices(&closed_cross_blk, o2_prof, alt1, nullptr);
      EXPECT_NE(closed_cross_blk.rpo_blocks[1].instructions[1].find("insn_list:REG_RETVAL"),
                std::string::npos)
          << closed_cross_blk.rpo_blocks[1].instructions[1];
    }
  }

  // 2. Positive + Negative for `s2_noconflict_notes_b0` (`optabs.c:2485-2526`):
  //    disjoint `(clobber (reg:DI dh)) (REG_LIBCALL)` subreg word-write pair
  //    with observable `src` attaches `REG_NO_CONFLICT` to both subreg writes
  //    under `alt = 1`; overlapping `src_reg` (`dh + 1`), unannotated
  //    `CLOBBER`, or inert live-in/live-out `src != dh` emits no choice.
  auto make_nc_cfg = [](bool clobber_has_libcall, const std::string& lo_src_reg,
                        bool src_dead = true) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly(clobber_has_libcall ? "(clobber (reg:DI 8 t0)) (insn_list:REG_LIBCALL (nil))"
                                          : "(clobber (reg:DI 8 t0))");
    b0.AddPatternOnly("(set (subreg:SI (reg:DI 8 t0) 1) " + lo_src_reg + ")");
    std::string hi_insn =
        "(set (subreg:SI (reg:DI 8 t0) 0) (ashiftrt:SI " + lo_src_reg + " (const_int 31)))";
    if (src_dead) {
      hi_insn += " (expr_list:REG_DEAD " + lo_src_reg + " (nil))";
    }
    b0.AddPatternOnly(hi_insn);
    b0.AddPatternOnly("(set (reg:DI 8 t0) (reg:DI 8 t0)) (insn_list:REG_RETVAL (nil))");
    b0.SyncRtlInsnsFromInstructions();
    return cfg;
  };
  {
    RtlControlFlowGraph cfg0 = make_nc_cfg(/*clobber_has_libcall=*/true, "(reg:SI 4 a0)");
    const std::vector<std::string> orig_insns = cfg0.rpo_blocks[0].instructions;
    std::vector<ChoicePoint> s0_choices;
    ApplyStage0FinalNoteChoices(&cfg0, o2_prof, {}, &s0_choices);
    EXPECT_TRUE(s0_choices.empty());

    std::vector<ChoicePoint> choices;
    ApplyStage2NoConflictNotesChoices(&cfg0, o2_prof, {}, &choices);
    ASSERT_EQ(choices.size(), 1u);
    EXPECT_EQ(choices[0].stage, PipelineStage::kStage2Jump2CrossJump);
    EXPECT_EQ(choices[0].debug_label, "s2_noconflict_notes_b0");
    EXPECT_EQ(choices[0].scope.block_indices, (absl::btree_set<size_t>{0}));
    EXPECT_EQ(choices[0].num_alternatives, 2u);
    EXPECT_EQ(cfg0.rpo_blocks[0].instructions, orig_insns);

    RtlControlFlowGraph cfg1 = make_nc_cfg(/*clobber_has_libcall=*/true, "(reg:SI 4 a0)");
    StageAssignments asgn;
    asgn[choices[0].choice_id] = 1;
    ApplyStage2NoConflictNotesChoices(&cfg1, o2_prof, asgn, nullptr);
    EXPECT_NE(cfg1.rpo_blocks[0].instructions[1].find("expr_list:REG_NO_CONFLICT (reg:SI 4 a0)"),
              std::string::npos)
        << cfg1.rpo_blocks[0].instructions[1];
    EXPECT_NE(cfg1.rpo_blocks[0].instructions[2].find("expr_list:REG_NO_CONFLICT (reg:SI 4 a0)"),
              std::string::npos)
        << cfg1.rpo_blocks[0].instructions[2];

    // Negative 2a: overlapping source register `t1 == dh + 1` emits no choice.
    RtlControlFlowGraph overlap_cfg = make_nc_cfg(/*clobber_has_libcall=*/true, "(reg:SI 9 t1)");
    std::vector<ChoicePoint> overlap_choices;
    ApplyStage2NoConflictNotesChoices(&overlap_cfg, o2_prof, {}, &overlap_choices);
    EXPECT_TRUE(overlap_choices.empty());

    // Negative 2b: `(clobber (reg:DI 8 t0))` without `REG_LIBCALL` emits no choice.
    RtlControlFlowGraph no_lc_cfg = make_nc_cfg(/*clobber_has_libcall=*/false, "(reg:SI 4 a0)");
    std::vector<ChoicePoint> no_lc_choices;
    ApplyStage2NoConflictNotesChoices(&no_lc_cfg, o2_prof, {}, &no_lc_choices);
    EXPECT_TRUE(no_lc_choices.empty());

    // Negative 2c: an earlier `(clobber (reg:DI 8 t0)) (REG_LIBCALL)` followed
    // by a nested `(clobber (reg:DI 8 t0))` must stop at the inner clobber and
    // NEVER steal the inner clobber's subreg writes (`optabs.c:2485-2525`).
    {
      // Subcase (i): outer clobber has only a partial `lo` write from `$a0` and
      // inner clobber carries `REG_LIBCALL` with `$a1` writes; outer clobber
      // must NOT steal inner `hi` with `$a0`, so only inner writes get
      // `REG_NO_CONFLICT (reg:SI 5 a1)`.
      RtlControlFlowGraph nested_cfg;
      nested_cfg.pass = RtlPassKind::kSched2;
      nested_cfg.rpo_blocks.resize(1);
      auto& b0 = nested_cfg.rpo_blocks[0];
      b0.id = 0;
      b0.AddPatternOnly("(clobber (reg:DI 8 t0)) (insn_list:REG_LIBCALL (nil))");
      b0.AddPatternOnly("(set (subreg:SI (reg:DI 8 t0) 1) (reg:SI 4 a0))");
      b0.AddPatternOnly("(clobber (reg:DI 8 t0)) (insn_list:REG_LIBCALL (nil))");
      b0.AddPatternOnly("(set (subreg:SI (reg:DI 8 t0) 1) (reg:SI 5 a1))");
      b0.AddPatternOnly(
          "(set (subreg:SI (reg:DI 8 t0) 0) (ashiftrt:SI (reg:SI 5 a1) (const_int 31))) "
          "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
      b0.AddPatternOnly("(set (reg:DI 8 t0) (reg:DI 8 t0)) (insn_list:REG_RETVAL (nil))");
      b0.SyncRtlInsnsFromInstructions();

      std::vector<ChoicePoint> nested_choices;
      ApplyStage2NoConflictNotesChoices(&nested_cfg, o2_prof, {}, &nested_choices);
      ASSERT_EQ(nested_choices.size(), 1u);
      StageAssignments nested_asgn;
      nested_asgn[nested_choices[0].choice_id] = 1;
      ApplyStage2NoConflictNotesChoices(&nested_cfg, o2_prof, nested_asgn, nullptr);
      EXPECT_EQ(nested_cfg.rpo_blocks[0].instructions[1].find("REG_NO_CONFLICT"), std::string::npos)
          << nested_cfg.rpo_blocks[0].instructions[1];
      EXPECT_NE(
          nested_cfg.rpo_blocks[0].instructions[3].find("expr_list:REG_NO_CONFLICT (reg:SI 5 a1)"),
          std::string::npos)
          << nested_cfg.rpo_blocks[0].instructions[3];
      EXPECT_NE(
          nested_cfg.rpo_blocks[0].instructions[4].find("expr_list:REG_NO_CONFLICT (reg:SI 5 a1)"),
          std::string::npos)
          << nested_cfg.rpo_blocks[0].instructions[4];
    }
    {
      // Subcase (ii): outer `(clobber (reg:DI 8 t0)) (REG_LIBCALL)` followed by
      // an unannotated inner `(clobber (reg:DI 8 t0))` must emit 0 choices
      // rather than stealing the inner clobber's subreg writes.
      RtlControlFlowGraph bare_inner_cfg;
      bare_inner_cfg.pass = RtlPassKind::kSched2;
      bare_inner_cfg.rpo_blocks.resize(1);
      auto& b0 = bare_inner_cfg.rpo_blocks[0];
      b0.id = 0;
      b0.AddPatternOnly("(clobber (reg:DI 8 t0)) (insn_list:REG_LIBCALL (nil))");
      b0.AddPatternOnly("(clobber (reg:DI 8 t0))");
      b0.AddPatternOnly("(set (subreg:SI (reg:DI 8 t0) 1) (reg:SI 5 a1))");
      b0.AddPatternOnly(
          "(set (subreg:SI (reg:DI 8 t0) 0) (ashiftrt:SI (reg:SI 5 a1) (const_int 31))) "
          "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
      b0.AddPatternOnly("(set (reg:DI 8 t0) (reg:DI 8 t0)) (insn_list:REG_RETVAL (nil))");
      b0.SyncRtlInsnsFromInstructions();

      std::vector<ChoicePoint> bare_inner_choices;
      ApplyStage2NoConflictNotesChoices(&bare_inner_cfg, o2_prof, {}, &bare_inner_choices);
      EXPECT_TRUE(bare_inner_choices.empty());
    }

    // Negative 2d: live-in/live-out `src != dh` with no same-block definition
    // and no `REG_DEAD` is inert across all GCC 2.7.2 passes (`combine.c:922`,
    // `local-alloc.c:1374, 2276`, `global.c:703`) and emits no choice.
    RtlControlFlowGraph inert_cfg =
        make_nc_cfg(/*clobber_has_libcall=*/true, "(reg:SI 4 a0)", /*src_dead=*/false);
    std::vector<ChoicePoint> inert_choices;
    ApplyStage2NoConflictNotesChoices(&inert_cfg, o2_prof, {}, &inert_choices);
    EXPECT_TRUE(inert_choices.empty());
  }
}

TEST(SchedStage0AttributionTest,
     NormalizeCrossJumpedStage0FprOutputReloadNotesPositiveAndNegative) {
  // Mirrors `jump.c:2371-2563` (`do_cross_jump`) + `reload.c:922-972` +
  // `reload1.c:6237-6315` + `reorg.c:915-920`:
  // 1. Positive: shared cross-jumped tail `B2` starts with `(set (reg:SF 2 v0)
  //    (reg:SF 32 $f0)) (REG_DEAD $f0)` while `B0` ends with a normal FPR RMW
  //    producer and `B1` ends with a delay-slot FPR RMW producer -> strips
  //    `REG_DEAD $f0` on `B2[0]`, restores `REG_DEAD $f0` on `B0`, and restores
  //    `REG_DEAD (const_int 0)` on `B1`'s delay-slot producer.
  // 2. Negative 1: when one arm produces `$f0` from a non-FPR-only load
  //    `(mem:SF ...)`, `B2[0]` retains `REG_DEAD $f0` and neither arm changes.
  // 3. Negative 2: when `$f0` remains live after `B2[0]`, notes stay untouched.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_case = [&](bool arm0_is_mem_load, bool f0_live_after_copy,
                      bool arm1_f0_live_in_across_label) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.frame_size_bytes = 0;
    cfg.rpo_blocks.resize(3);

    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {2};
    if (arm0_is_mem_load) {
      b0.AddPatternOnly("(set (reg:SF 32 $f0) (mem:SF (reg:SI 4 a0)))");
    } else {
      b0.AddPatternOnly("(set (reg:SF 32 $f0) (mem/u:SF (symbol_ref:SF (\"$LC0\"))))");
      b0.AddPatternOnly("(set (reg:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 34 $f2)))");
    }
    b0.AddPatternOnly("(set (pc) (label_ref L2))");

    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.successors = {2};
    if (!arm1_f0_live_in_across_label) {
      b1.AddPatternOnly("(set (reg:SF 32 $f0) (mem/u:SF (symbol_ref:SF (\"$LC1\"))))");
    }
    b1.AddPatternOnly(
        "(sequence[ (jump_insn (set (pc) (label_ref L2))) "
        "(insn (set (reg:SF 32 $f0) (mult:SF (reg:SF 32 $f0) (reg:SF 36 $f4)))) ] )");

    auto& b2 = cfg.rpo_blocks[2];
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0, 1};
    b2.AddPatternOnly(
        "(set (reg:SF 2 v0) (reg:SF 32 $f0)) (expr_list:REG_DEAD (reg:SF 32 $f0) (nil))");
    if (f0_live_after_copy) {
      b2.AddPatternOnly("(set (reg:SF 34 $f2) (plus:SF (reg:SF 32 $f0) (reg:SF 34 $f2)))");
    }
    b2.AddPatternOnly("(use (reg/i:SF 2 v0))");
    b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg;
  };

  // Positive:
  {
    const RtlControlFlowGraph pos =
        run_case(/*arm0_is_mem_load=*/false, /*f0_live_after_copy=*/false,
                 /*arm1_f0_live_in_across_label=*/false);
    EXPECT_EQ(pos.rpo_blocks[2].instructions[0].find("REG_DEAD"), std::string::npos)
        << pos.rpo_blocks[2].instructions[0];
    EXPECT_NE(pos.rpo_blocks[0].instructions[1].find("REG_DEAD (reg:SF 32 $f0)"), std::string::npos)
        << pos.rpo_blocks[0].instructions[1];
    EXPECT_NE(pos.rpo_blocks[1].instructions[1].find("REG_DEAD (const_int 0)"), std::string::npos)
        << pos.rpo_blocks[1].instructions[1];
  }
  // Negative 1: non-FPR-only load arm blocks normalization (`B2[0]` keeps `REG_DEAD $f0`).
  {
    const RtlControlFlowGraph neg_mem =
        run_case(/*arm0_is_mem_load=*/true, /*f0_live_after_copy=*/false,
                 /*arm1_f0_live_in_across_label=*/false);
    EXPECT_NE(neg_mem.rpo_blocks[2].instructions[0].find("REG_DEAD (reg:SF 32 $f0)"),
              std::string::npos)
        << neg_mem.rpo_blocks[2].instructions[0];
  }
  // Negative 2: `$f0` still live after `B2[0]` blocks normalization (`B2[0]` keeps `REG_DEAD $f0`).
  {
    const RtlControlFlowGraph neg_live =
        run_case(/*arm0_is_mem_load=*/false, /*f0_live_after_copy=*/true,
                 /*arm1_f0_live_in_across_label=*/false);
    EXPECT_NE(neg_live.rpo_blocks[2].instructions[0].find("REG_DEAD (reg:SF 32 $f0)"),
              std::string::npos)
        << neg_live.rpo_blocks[2].instructions[0];
  }
  // Negative 3 (`reload1.c:3965-3971`): `$f0` live-in across `CODE_LABEL` in
  // labeled predecessor `B1` proves `$f0` is a real cross-block FPR pseudo,
  // not a reload scratch reg, so normalization must NOT fire.
  {
    const RtlControlFlowGraph neg_live_in =
        run_case(/*arm0_is_mem_load=*/false, /*f0_live_after_copy=*/false,
                 /*arm1_f0_live_in_across_label=*/true);
    EXPECT_NE(neg_live_in.rpo_blocks[2].instructions[0].find("REG_DEAD (reg:SF 32 $f0)"),
              std::string::npos)
        << neg_live_in.rpo_blocks[2].instructions[0];
    EXPECT_EQ(neg_live_in.rpo_blocks[1].instructions[0].find("REG_DEAD"), std::string::npos)
        << neg_live_in.rpo_blocks[1].instructions[0];
  }

  // Positive 2 (R4): 2-operand RMW delay-slot producer (`mul.s $f0, $f0, $f4`)
  // where `$f4` ALSO dies already carries one `(REG_DEAD (const_int 0))` for
  // `$f4` and must receive a SECOND `(REG_DEAD (const_int 0))` for RMW `$f0`
  // (and running again with 2 notes present must not add a 3rd).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.frame_size_bytes = 0;
    cfg.rpo_blocks.resize(3);

    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {2};
    b0.AddPatternOnly("(set (reg:SF 32 $f0) (mem/u:SF (symbol_ref:SF (\"$LC0\"))))");
    b0.AddPatternOnly("(set (reg:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 34 $f2)))");
    b0.AddPatternOnly("(set (pc) (label_ref L2))");

    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.successors = {2};
    b1.AddPatternOnly("(set (reg:SF 32 $f0) (mem/u:SF (symbol_ref:SF (\"$LC1\"))))");
    b1.AddPatternOnly(
        "(sequence[ (jump_insn (set (pc) (label_ref L2))) "
        "(insn (set (reg:SF 32 $f0) (mult:SF (reg:SF 32 $f0) (reg:SF 36 $f4))) "
        "(expr_list:REG_DEAD (const_int 0) (nil))) ] )");

    auto& b2 = cfg.rpo_blocks[2];
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0, 1};
    b2.AddPatternOnly(
        "(set (reg:SF 2 v0) (reg:SF 32 $f0)) (expr_list:REG_DEAD (reg:SF 32 $f0) (nil))");
    b2.AddPatternOnly("(use (reg/i:SF 2 v0))");
    b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    auto count_zero_dead = [](const std::string& insn) {
      size_t count = 0;
      size_t pos = 0;
      while ((pos = insn.find("REG_DEAD (const_int 0)", pos)) != std::string::npos) {
        ++count;
        pos += 22;
      }
      return count;
    };
    EXPECT_EQ(cfg.rpo_blocks[2].instructions[0].find("REG_DEAD"), std::string::npos)
        << cfg.rpo_blocks[2].instructions[0];
    EXPECT_EQ(count_zero_dead(cfg.rpo_blocks[1].instructions[1]), 2u)
        << cfg.rpo_blocks[1].instructions[1];

    // Idempotence: if both notes are already present, do not add a 3rd.
    cfg.rpo_blocks[2].instructions[0] =
        "(set (reg:SF 2 v0) (reg:SF 32 $f0)) (expr_list:REG_DEAD (reg:SF 32 $f0) (nil))";
    cfg.rpo_blocks[2].SyncRtlInsnsFromInstructions();
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    EXPECT_EQ(count_zero_dead(cfg.rpo_blocks[1].instructions[1]), 2u)
        << cfg.rpo_blocks[1].instructions[1];
  }
}

TEST(SchedStage0AttributionTest,
     ApplyStage0FinalNoteChoicesLibcallBoundedNonArgGapPositiveAndNegative) {
  // Mirrors `sched.c:3790-3937` + `reorg.c:2932-2950` + `optabs.c:2554-2618`:
  // 1. Positive: up to 3 unrelated non-arg insns interleaved between `$a0`
  //    arg setup and a libcall whose delay slot sets `$a1` still attaches
  //    `REG_LIBCALL` to the `$a0` setup (not the delay slot) and `REG_RETVAL`
  //    to the return-value copy.
  // 2. Negative 1: 4 interleaved non-arg insns exceed the bounded gap, so the
  //    earlier `$a0` setup is NOT marked with `REG_LIBCALL`.
  // 3. Negative 2: when the call's delay slot already sets `$a0`, pre-seeding
  //    `seen_arg_regs` stops backward scanning from claiming an earlier
  //    unrelated `$a0` write across the gap (`REG_LIBCALL` stays on the delay slot).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  auto run_case = [&](size_t non_arg_gap, int slot_arg_reg) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    // idx 0: earlier `$a0` arg setup.
    b0.AddPatternOnly("(set (reg:SI 4 a0) (reg:SI 16 s0))");
    for (size_t k = 0; k < non_arg_gap; ++k) {
      b0.AddPatternOnly(absl::StrCat("(set (reg:SI ", 8 + static_cast<int>(k), " t", k,
                                     ") (const_int ", k + 1, "))"));
    }
    const std::string slot_dst = (slot_arg_reg == 5)
                                     ? "(reg:SI 5 a1)"
                                     : ((slot_arg_reg == 4) ? "(reg:SI 4 a0)" : "(reg:SI 12 t4)");
    b0.AddPatternOnly(
        absl::StrCat("(sequence[ (call_insn (parallel[ (set (reg:SI 2 v0) (call (mem:SI "
                     "(symbol_ref:SI (\"__divsi3\"))) (const_int 16))) (clobber (reg:SI 31 ra)) ] "
                     ")) (insn (set ",
                     slot_dst, " (reg:SI 17 s1))) ] )"));
    b0.AddPatternOnly("(set (reg:SI 18 s2) (reg:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();

    std::vector<ChoicePoint> choices;
    ApplyStage0FinalNoteChoices(&cfg, o2_prof, {}, &choices);
    EXPECT_EQ(choices.size(), 1u);
    if (!choices.empty()) {
      StageAssignments asgn;
      asgn[choices[0].choice_id] = 1;
      ApplyStage0FinalNoteChoices(&cfg, o2_prof, asgn, nullptr);
    }
    return cfg;
  };

  // Positive: 2 interleaved non-arg insns + delay-slot `$a1` setup.
  {
    const RtlControlFlowGraph pos = run_case(/*non_arg_gap=*/2, /*slot_arg_reg=*/5);
    EXPECT_NE(pos.rpo_blocks[0].instructions[0].find("insn_list:REG_LIBCALL"), std::string::npos)
        << pos.rpo_blocks[0].instructions[0];
    EXPECT_EQ(pos.rpo_blocks[0].instructions[3].find("insn_list:REG_LIBCALL"), std::string::npos)
        << pos.rpo_blocks[0].instructions[3];
    EXPECT_NE(pos.rpo_blocks[0].instructions[4].find("insn_list:REG_RETVAL"), std::string::npos)
        << pos.rpo_blocks[0].instructions[4];
  }

  // Negative 1: 4 interleaved non-arg insns (> 3) with non-arg delay slot.
  {
    const RtlControlFlowGraph neg_gap = run_case(/*non_arg_gap=*/4, /*slot_arg_reg=*/12);
    EXPECT_EQ(neg_gap.rpo_blocks[0].instructions[0].find("REG_LIBCALL"), std::string::npos)
        << neg_gap.rpo_blocks[0].instructions[0];
  }

  // Negative 2: delay slot sets `$a0`, blocking earlier `$a0` across gap.
  {
    const RtlControlFlowGraph neg_dup = run_case(/*non_arg_gap=*/2, /*slot_arg_reg=*/4);
    EXPECT_EQ(neg_dup.rpo_blocks[0].instructions[0].find("REG_LIBCALL"), std::string::npos)
        << neg_dup.rpo_blocks[0].instructions[0];
    EXPECT_NE(neg_dup.rpo_blocks[0].instructions[3].find("insn_list:REG_LIBCALL"),
              std::string::npos)
        << neg_dup.rpo_blocks[0].instructions[3];
  }

  // Positive 2 (R5): GP32 `DI` split-arg with `(subreg:SI (reg:DI 4 a0) 0)` in
  // the call delay slot (physical reg 4) and `(subreg:SI (reg:DI 4 a0) 1)`
  // before the call (physical reg 5) tracks physical words cleanly so
  // `REG_LIBCALL` attaches to word 1 ahead of the call.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (subreg:SI (reg:DI 4 a0) 1) (reg:SI 16 s0))");
    b0.AddPatternOnly(
        "(sequence[ (call_insn (parallel[ (set (reg:SI 2 v0) (call (mem:SI "
        "(symbol_ref:SI (\"__divdi3\"))) (const_int 16))) (clobber (reg:SI 31 ra)) ] )) "
        "(insn (set (subreg:SI (reg:DI 4 a0) 0) (reg:SI 17 s1))) ] )");
    b0.AddPatternOnly("(set (reg:SI 18 s2) (reg:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();

    std::vector<ChoicePoint> choices;
    ApplyStage0FinalNoteChoices(&cfg, o2_prof, {}, &choices);
    ASSERT_EQ(choices.size(), 1u);
    StageAssignments asgn;
    asgn[choices[0].choice_id] = 1;
    ApplyStage0FinalNoteChoices(&cfg, o2_prof, asgn, nullptr);
    EXPECT_NE(cfg.rpo_blocks[0].instructions[0].find("insn_list:REG_LIBCALL"), std::string::npos)
        << cfg.rpo_blocks[0].instructions[0];
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[1].find("insn_list:REG_LIBCALL"), std::string::npos)
        << cfg.rpo_blocks[0].instructions[1];
    EXPECT_NE(cfg.rpo_blocks[0].instructions[2].find("insn_list:REG_RETVAL"), std::string::npos)
        << cfg.rpo_blocks[0].instructions[2];
  }

  // Positive 3 (R5): bounded non-arg gap interleaved BETWEEN two ABI arg setups
  // (`$a0`, non-arg `$t0`, `$a1`, bare `call`) attaches `REG_LIBCALL` to `$a0`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 4 a0) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (const_int 1))");
    b0.AddPatternOnly("(set (reg:SI 5 a1) (reg:SI 17 s1))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"__divsi3\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly("(set (reg:SI 18 s2) (reg:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();

    std::vector<ChoicePoint> choices;
    ApplyStage0FinalNoteChoices(&cfg, o2_prof, {}, &choices);
    ASSERT_EQ(choices.size(), 1u);
    StageAssignments asgn;
    asgn[choices[0].choice_id] = 1;
    ApplyStage0FinalNoteChoices(&cfg, o2_prof, asgn, nullptr);
    EXPECT_NE(cfg.rpo_blocks[0].instructions[0].find("insn_list:REG_LIBCALL"), std::string::npos)
        << cfg.rpo_blocks[0].instructions[0];
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[2].find("insn_list:REG_LIBCALL"), std::string::npos)
        << cfg.rpo_blocks[0].instructions[2];
    EXPECT_NE(cfg.rpo_blocks[0].instructions[4].find("insn_list:REG_RETVAL"), std::string::npos)
        << cfg.rpo_blocks[0].instructions[4];
  }

  // Negative 3 (R5): intervening non-arg insn killing `$a1` (`REG_DEAD $a1`)
  // prevents grabbing the dead `$a1` setup into the libcall span.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 5 a1) (reg:SI 17 s1))");
    b0.AddPatternOnly(
        "(set (reg:SI 8 t0) (plus:SI (reg:SI 5 a1) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    b0.AddPatternOnly("(set (reg:SI 4 a0) (reg:SI 16 s0))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"__floatsidf\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly("(set (reg:SI 18 s2) (reg:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();

    std::vector<ChoicePoint> choices;
    ApplyStage0FinalNoteChoices(&cfg, o2_prof, {}, &choices);
    ASSERT_EQ(choices.size(), 1u);
    StageAssignments asgn;
    asgn[choices[0].choice_id] = 1;
    ApplyStage0FinalNoteChoices(&cfg, o2_prof, asgn, nullptr);
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[0].find("insn_list:REG_LIBCALL"), std::string::npos)
        << cfg.rpo_blocks[0].instructions[0];
    EXPECT_NE(cfg.rpo_blocks[0].instructions[2].find("insn_list:REG_LIBCALL"), std::string::npos)
        << cfg.rpo_blocks[0].instructions[2];
  }
}

TEST(SchedStage0AttributionTest, Stage2NoConflictSubwordZextAndBitwiseRmwPositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  // 1. Uniform Stage 2 `s2_noconflict_notes_b0` (`optabs.c:2485-2526`,
  //    `local-alloc.c:2282-2312`), also emitted inside unified `stage2_attr_b0`:
  //    Positive 1a: single-use `zero_extend:DI` with `src == dh` (word 0 of
  //    `target:DI`) across an interleaved `REG_RETVAL` for a distinct `DI` reg
  //    `$4 a0` emits `s2_noconflict_notes_b0` at Stage 2 (and NOT at Stage 0).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))");
    b0.AddPatternOnly("(set (reg:DI 4 a0) (reg:DI 4 a0)) (insn_list:REG_RETVAL (nil))");
    b0.AddPatternOnly("(set (subreg:SI (reg:DI 2 v0) 1) (reg:SI 2 v0))");
    b0.AddPatternOnly("(set (subreg:SI (reg:DI 2 v0) 0) (const_int 0))");
    b0.SyncRtlInsnsFromInstructions();

    std::vector<ChoicePoint> s0_choices;
    RtlControlFlowGraph s0_copy = cfg;
    ApplyStage0FinalNoteChoices(&s0_copy, o2_prof, {}, &s0_choices);
    EXPECT_TRUE(s0_choices.empty());

    std::vector<ChoicePoint> s2_choices;
    ApplyStage2NoConflictNotesChoices(&cfg, o2_prof, {}, &s2_choices);
    ASSERT_EQ(s2_choices.size(), 1u);
    EXPECT_EQ(s2_choices[0].stage, PipelineStage::kStage2Jump2CrossJump);
    EXPECT_EQ(s2_choices[0].debug_label, "s2_noconflict_notes_b0");
    EXPECT_EQ(s2_choices[0].num_alternatives, 2u);

    StageAssignments asgn;
    asgn[s2_choices[0].choice_id] = 1;
    ApplyStage2NoConflictNotesChoices(&cfg, o2_prof, asgn, nullptr);
    EXPECT_NE(cfg.rpo_blocks[0].instructions[2].find("REG_NO_CONFLICT (reg:SI 2 v0)"),
              std::string::npos)
        << cfg.rpo_blocks[0].instructions[2];
    EXPECT_NE(cfg.rpo_blocks[0].instructions[3].find("REG_NO_CONFLICT (reg:SI 2 v0)"),
              std::string::npos)
        << cfg.rpo_blocks[0].instructions[3];
  }

  // 1b. Negative: self-move `(set (subreg:SI (reg:DI 2 v0) 1) (reg:SI 3 v1))`
  //     (`src == dh + 1`) does NOT emit `s2_noconflict_notes_b0`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))");
    b0.AddPatternOnly("(set (subreg:SI (reg:DI 2 v0) 1) (reg:SI 3 v1))");
    b0.AddPatternOnly("(set (subreg:SI (reg:DI 2 v0) 0) (const_int 0))");
    b0.SyncRtlInsnsFromInstructions();

    std::vector<ChoicePoint> s2_choices;
    ApplyStage2NoConflictNotesChoices(&cfg, o2_prof, {}, &s2_choices);
    EXPECT_TRUE(s2_choices.empty());
  }

  // 1c. Multi-use `sign_extend:DI` (`expr.c:959-985`, `hi_idx` reads `src` via
  //     `ashiftrt 31`) is owned uniformly at Stage 2 alongside `zero_extend:DI`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))");
    b0.AddPatternOnly("(set (subreg:SI (reg:DI 2 v0) 1) (reg:SI 8 t0))");
    b0.AddPatternOnly(
        "(set (subreg:SI (reg:DI 2 v0) 0) (ashiftrt:SI (reg:SI 8 t0) (const_int 31))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    b0.SyncRtlInsnsFromInstructions();

    std::vector<ChoicePoint> s0_choices;
    ApplyStage0FinalNoteChoices(&cfg, o2_prof, {}, &s0_choices);
    EXPECT_TRUE(s0_choices.empty());

    std::vector<ChoicePoint> s2_choices;
    ApplyStage2NoConflictNotesChoices(&cfg, o2_prof, {}, &s2_choices);
    ASSERT_EQ(s2_choices.size(), 1u);
    EXPECT_EQ(s2_choices[0].debug_label, "s2_noconflict_notes_b0");
  }

  // 1d. Positive: `src != dh` with no `REG_DEAD` IS observable when `src` is
  //     defined earlier in the same block (`combine.c:920-923`).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (reg:SI 4 a0)))");
    b0.AddPatternOnly("(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))");
    b0.AddPatternOnly("(set (subreg:SI (reg:DI 2 v0) 1) (reg:SI 8 t0))");
    b0.AddPatternOnly("(set (subreg:SI (reg:DI 2 v0) 0) (const_int 0))");
    b0.SyncRtlInsnsFromInstructions();

    std::vector<ChoicePoint> s2_choices;
    ApplyStage2NoConflictNotesChoices(&cfg, o2_prof, {}, &s2_choices);
    ASSERT_EQ(s2_choices.size(), 1u);
    EXPECT_EQ(s2_choices[0].debug_label, "s2_noconflict_notes_b0");
  }

  // 2. General `kSched2`-verified `ApplyStage2SubwordAndiChoices` (`final.c:2542-2543`
  //    + `config/mips/mips.md:2190-2249`):
  //    Positive: general `andi 255` (even with non-`and:SI` producer `plus:SI`)
  //    emits a `kSched2`-verified candidate rewriting to
  //    `(zero_extend:SI (subreg:QI (reg:SI 8 t0) 0))`.
  //    Negative: non-byte/halfword mask (`andi 15`) emits no choice.
  {
    auto make_andi_cfg = [](int mask) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kSched2;
      cfg.rpo_blocks.resize(1);
      auto& b0 = cfg.rpo_blocks[0];
      b0.id = 0;
      b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (reg:SI 5 a1)))");
      b0.AddPatternOnly(absl::StrCat("(set (reg:SI 9 t1) (and:SI (reg:SI 8 t0) (const_int ", mask,
                                     "))) "
                                     "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))"));
      b0.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 9 t1) (const_int 3))) "
          "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))");
      b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
      b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
      b0.SyncRtlInsnsFromInstructions();
      return cfg;
    };
    RtlControlFlowGraph pos_cfg = make_andi_cfg(255);
    std::vector<ChoicePoint> pos_choices;
    ApplyStage2SubwordAndiChoices(&pos_cfg, o2_prof, {}, &pos_choices);
    ASSERT_EQ(pos_choices.size(), 1u);
    bool found_subreg_zext = false;
    for (size_t alt = 1; alt < pos_choices[0].num_alternatives; ++alt) {
      RtlControlFlowGraph trial = make_andi_cfg(255);
      StageAssignments asgn;
      asgn[pos_choices[0].choice_id] = alt;
      ApplyStage2SubwordAndiChoices(&trial, o2_prof, asgn, nullptr);
      if (trial.rpo_blocks[0].instructions[1].find(
              "(zero_extend:SI (subreg:QI (reg:SI 8 t0) 0))") != std::string::npos) {
        found_subreg_zext = true;
        break;
      }
    }
    EXPECT_TRUE(found_subreg_zext);

    RtlControlFlowGraph neg_cfg = make_andi_cfg(15);
    std::vector<ChoicePoint> neg_choices;
    ApplyStage2SubwordAndiChoices(&neg_cfg, o2_prof, {}, &neg_choices);
    EXPECT_TRUE(neg_choices.empty());
  }

  // 3. General `kSched2`-verified `ApplyStage2CombineRmwChoices`
  //    (`local-alloc.c:1266-1300`):
  //    Positive: consecutive bitwise RMW chain `(and:SI a0 a2) -> (and:SI a0 65535)
  //    -> (ior:SI a0 a1)` followed by return in `$v0` emits a `kSched2`-verified
  //    choice attaching `(REG_DEAD (reg:SI 4 a0))` onto both `and_const` and `ior`.
  //    Negative: when `$a0` is overwritten by neither a later kill nor block exit
  //    (still read by a live-out successor), no RMW split choice is emitted.
  {
    auto make_bitwise_rmw_cfg = [](bool keep_a0_live_out) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kSched2;
      cfg.rpo_blocks.resize(keep_a0_live_out ? 2 : 1);
      auto& b0 = cfg.rpo_blocks[0];
      b0.id = 0;
      b0.AddPatternOnly("(set (reg:SI 4 a0) (and:SI (reg:SI 4 a0) (reg:SI 6 a2)))");
      b0.AddPatternOnly("(set (reg:SI 4 a0) (and:SI (reg:SI 4 a0) (const_int 65535)))");
      b0.AddPatternOnly("(set (reg:SI 4 a0) (ior:SI (reg:SI 4 a0) (reg:SI 5 a1)))");
      if (keep_a0_live_out) {
        b0.successors = {1};
        auto& b1 = cfg.rpo_blocks[1];
        b1.id = 1;
        b1.has_label = true;
        b1.predecessors = {0};
        b1.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 4 a0))");
        b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
        b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
        b1.SyncRtlInsnsFromInstructions();
      } else {
        b0.AddPatternOnly(
            "(set (reg/i:SI 2 v0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
        b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
        b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
      }
      b0.SyncRtlInsnsFromInstructions();
      return cfg;
    };
    RtlControlFlowGraph pos_cfg = make_bitwise_rmw_cfg(/*keep_a0_live_out=*/false);
    std::vector<ChoicePoint> pos_choices;
    ApplyStage2CombineRmwChoices(&pos_cfg, o2_prof, {}, &pos_choices);
    ASSERT_EQ(pos_choices.size(), 1u);
    bool found_both_split = false;
    for (size_t alt = 1; alt < pos_choices[0].num_alternatives; ++alt) {
      RtlControlFlowGraph trial = make_bitwise_rmw_cfg(/*keep_a0_live_out=*/false);
      StageAssignments asgn;
      asgn[pos_choices[0].choice_id] = alt;
      ApplyStage2CombineRmwChoices(&trial, o2_prof, asgn, nullptr);
      if (trial.rpo_blocks[0].instructions[1].find("REG_DEAD (reg:SI 4 a0)") != std::string::npos &&
          trial.rpo_blocks[0].instructions[2].find("REG_DEAD (reg:SI 4 a0)") != std::string::npos) {
        found_both_split = true;
        break;
      }
    }
    EXPECT_TRUE(found_both_split);

    RtlControlFlowGraph neg_cfg = make_bitwise_rmw_cfg(/*keep_a0_live_out=*/true);
    std::vector<ChoicePoint> neg_choices;
    ApplyStage2CombineRmwChoices(&neg_cfg, o2_prof, {}, &neg_choices);
    EXPECT_TRUE(neg_choices.empty());
  }
}

TEST(SchedStage0AttributionTest, PredecessorDelaySlotLuiHighHalfSuppressesOriSelfDeadNote) {
  // Mirrors `config/mips/mips.md:3208-3221` (`movsi` `large_int` split into
  // `lui` + `ori` during `sched1` / `dbr` delay-slot filling): when the sole
  // predecessor's branch delay slot defines `$t0` with a `0xffff0000`-aligned
  // `lui` constant, the successor's `(set (reg:SI 8 t0) (ior:SI (reg:SI 8 t0)
  // (const_int 0x1234)))` is the second half of a single `large_int` pseudo and
  // must NOT attach self-`REG_DEAD (reg:SI 8 t0)` (positive). When the
  // predecessor delay slot loads a non-`lui` constant (e.g. `const_int 1`),
  // the `lui`-suppression guard does not fire (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_case = [&](int64_t pred_const) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.rpo_blocks.resize(2);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly(
        absl::StrCat("(sequence[ (jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 4 a0) "
                     "(const_int 0)) (label_ref 1) (pc)))) "
                     "(insn (set (reg:SI 8 t0) (const_int ",
                     pred_const, "))) ] )"));
    b0.SyncRtlInsnsFromInstructions();

    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.AddPatternOnly("(set (reg:SI 8 t0) (ior:SI (reg:SI 8 t0) (const_int 4660)))");
    b1.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b1.SyncRtlInsnsFromInstructions();
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 29, 31}},
        {1, {5, 8, 29, 31}},
    };
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[1].instructions[0];
  };

  // Positive: `0x12340000` (`305397760`) is `lui`-aligned -> suppresses self-`REG_DEAD`.
  EXPECT_EQ(run_case(305397760).find("REG_DEAD (reg:SI 8 t0)"), std::string::npos);
  // Negative: `const_int 7` is not `lui`-aligned (fits in 16-bit signed imm) -> self-`REG_DEAD`
  // attaches normally.
  EXPECT_NE(run_case(7).find("REG_DEAD (reg:SI 8 t0)"), std::string::npos);
}

TEST(SchedStage0AttributionTest, CaseCDeadNoteRejectsHigherCallerSavedWhenLowerRegFreeAtO1) {
  // Mirrors `local-alloc.c:470-478, 2103-2182` (`find_free_reg`,
  // `#ifndef REG_ALLOC_ORDER`) + `toplev.c:3092-3120` (`!RunsSched2()`):
  // - Positive (suppression): at `-O1` (no `sched2`), a non-call-crossing
  //   caller-saved span `$13 t5` (`def_s..s`) with lower caller-saved `$3 v1`
  //   completely free across `[def_s..s]` cannot be a distinct local pseudo,
  //   so Case C must NOT attach self-`REG_DEAD (reg:SI 13 t5)` at `s`.
  // - Negative 1: when all lower caller-saved GPRs (`$2..$12`) are busy across
  //   `[def_s..s]`, Case C attaches `REG_DEAD (reg:SI 13 t5)`.
  // - Negative 2: at `-O2` (`RunsSched2()`), `sched2` can move a lower caller-
  //   saved register's lifetime out of `[def_s..s]`, so Case C still attaches
  //   for caller-saved `$13 t5`.
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  auto run_case = [&](const CompilationProfile& prof, bool keep_all_lower_busy) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = true;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 13 t5) (xor:SI (reg:SI 14 t6) (reg:SI 15 t7)))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.AddPatternOnly("(set (reg:SI 13 t5) (xor:SI (reg:SI 13 t5) (reg:SI 2 v0)))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    if (keep_all_lower_busy) {
      // Keep `$3, $4, $5, $6, $7, $8, $9, $10, $11, $12` live across `b0`.
      for (int r : {3, 4, 5, 6, 7, 8, 9, 10, 11, 12}) {
        b1.AddPatternOnly(
            absl::StrCat("(set (reg:SI 13 t5) (plus:SI (reg:SI 13 t5) (reg:SI ", r, ")))"));
      }
    }
    b1.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 13 t5))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b1.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[0].instructions[2];
  };

  EXPECT_EQ(run_case(o1_prof, /*keep_all_lower_busy=*/false).find("REG_DEAD (reg:SI 13 t5)"),
            std::string::npos);
  EXPECT_NE(run_case(o1_prof, /*keep_all_lower_busy=*/true).find("REG_DEAD (reg:SI 13 t5)"),
            std::string::npos);
  EXPECT_NE(run_case(o2_prof, /*keep_all_lower_busy=*/false).find("REG_DEAD (reg:SI 13 t5)"),
            std::string::npos);
}

TEST(SchedStage0AttributionTest, DelaySlotMemRegEquivAcceptsBranchReadingDefPastNonReadingFtHead) {
  // Mirrors `reorg.c:3026-3100, 3508-3645` (`fill_simple_delay_slots` vs
  // `fill_slots_from_thread`) + `local-alloc.c:990-1055`:
  // - Positive: when the branch head reads `$2 v0` (`head_reads_def`), a delay
  //   slot `(set (reg:QI 2 v0) (const_int 3))` must have been stolen from `ft_b`
  //   even though `ft_b[0]` is an unrelated constant load (`$18 s2 = -2`) before
  //   the unique dying store `(set (mem:QI (+ s0 24)) (reg:QI 2 v0))`, so the
  //   delay slot receives `REG_EQUIV (mem:QI (+ s0 24))`.
  // - Negative: when the branch reads an unrelated register (`$4 a0`) and
  //   `ft_b[0]` does not read `$2 v0`, the delay slot could have originated
  //   before the branch in `B0`, so `REG_EQUIV` is NOT synthesized.
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};

  auto run_case = [&](int branch_reg) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.saved_gpr_regnos = {16, 18, 31};
    cfg.rpo_blocks.resize(3);

    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1, 2};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 18 s2))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 4 a0))");
    b0.AddPatternOnly(absl::StrCat("(sequence[ (jump_insn (set (pc) (if_then_else (eq:SI (reg:SI ",
                                   branch_reg,
                                   ") (const_int 0)) (label_ref 2) (pc)))) "
                                   "(insn (set (reg:QI 2 v0) (const_int 3))) ] )"));
    b0.SyncRtlInsnsFromInstructions();

    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.AddPatternOnly("(set (reg:SI 18 s2) (const_int -2))");
    b1.AddPatternOnly(
        "(set (mem/s:QI (plus:SI (reg:SI 16 s0) (const_int 24))) (reg:QI 2 v0)) "
        "(expr_list:REG_DEAD (reg:QI 2 v0) (nil))");
    b1.SyncRtlInsnsFromInstructions();

    auto& b2 = cfg.rpo_blocks[2];
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0, 1};
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 18 s2))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    b2.AddPatternOnly("(set (reg:SI 18 s2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))");
    b2.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    b2.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 32)))");
    b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b2.SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o1_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o1_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[0].instructions[5];
  };

  const std::string pos = run_case(/*branch_reg=*/2);
  EXPECT_NE(pos.find("REG_EQUIV (mem/s:QI (plus:SI (reg:SI 16 s0) (const_int 24)))"),
            std::string::npos)
      << pos;
  const std::string neg = run_case(/*branch_reg=*/4);
  EXPECT_EQ(neg.find("REG_EQUIV"), std::string::npos) << neg;
}

TEST(SchedStage0AttributionTest, SpilledIncomingArgBaseSubstitutedInEquivMemNote) {
  // Mirrors `reload1.c:1980-1988`: when an unmodified incoming stack argument
  // (`off = 80 >= post_reload_tsize(64) + 16`) is classified as a spilled
  // incoming arg and loaded into a spill base register `$12 t4` before a unique
  // dying store `(set (mem:SF (+ t4 4)) $f0)`, `SubstituteSpilledBaseInEquivMemNote`
  // rewrites the base inside `REG_EQUIV` to `(mem:SI (+ sp 80))` (positive).
  // When `[sp+80]` is written in `B0` (so it is NOT a spilled incoming arg),
  // `$12 t4` is NOT substituted (negative).
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};

  auto run_case = [&](bool write_incoming_slot) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {31};
    cfg.rpo_blocks.resize(3);

    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1, 2};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -64)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    if (write_incoming_slot) {
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80))) (reg:SI 8 t0))");
    }
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 8 t0) (const_int 0)) (label_ref 2) (pc)))");
    b0.SyncRtlInsnsFromInstructions();

    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.AddPatternOnly("(set (reg:SI 12 t4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80))))");
    b1.AddPatternOnly("(set (reg:SF 32 $f0) (float_truncate:SF (reg:DF 44 $f12)))");
    b1.AddPatternOnly(
        "(set (mem:SF (plus:SI (reg:SI 12 t4) (const_int 4))) (reg:SF 32 $f0)) "
        "(expr_list:REG_DEAD (reg:SF 32 $f0) (expr_list:REG_DEAD (reg:SI 12 t4) (nil)))");
    b1.SyncRtlInsnsFromInstructions();

    auto& b2 = cfg.rpo_blocks[2];
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0, 1};
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))))");
    b2.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 64)))");
    b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b2.SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o1_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o1_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[1].instructions[1];
  };

  const std::string pos = run_case(/*write_incoming_slot=*/false);
  EXPECT_NE(pos.find("REG_EQUIV (mem:SF (plus:SI (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80))) "
                     "(const_int 4)))"),
            std::string::npos)
      << pos;
  const std::string neg = run_case(/*write_incoming_slot=*/true);
  EXPECT_NE(neg.find("REG_EQUIV (mem:SF (plus:SI (reg:SI 12 t4) (const_int 4)))"),
            std::string::npos)
      << neg;
}

TEST(SchedStage0AttributionTest,
     FunctionWideCalleeSavedSpillConstStripsRegDeadAtO1OnlyWhenLowerGprFree) {
  // Mirrors `reload1.c:3445-3508` (`spill_hard_reg`) + `local-alloc.c:2103-2182`:
  // - Positive 1: at `-O1` (`!RunsSched2()`), callee-saved `$23 s7` is proven to
  //   be a reload spill reg in `B1` and never live across non-entry block
  //   boundaries; a note-less `const_int` load into `$23 s7` in `B2` with free
  //   lower GPRs across `[s..last_u]` strips `REG_DEAD (reg:SI 23 s7)`.
  // - Positive 2: when `$2..$15` are busy but lower callee-saved `$16..$22`
  //   are still free across `[s..last_u]`, natural `local-alloc.c:2103-2182`
  //   order (`2..25`, no call crossed) still picks `$16` before `$23`, so
  //   `REG_DEAD (reg:SI 23 s7)` is stripped.
  // - Negative 1: when all non-fixed GPRs strictly lower than `$23 s7`
  //   (`$2..$22`) are busy across `[s..last_u]`, `$23 s7` may be a surviving
  //   `local_alloc` pseudo (`reload1.c:3471-3490`), so `REG_DEAD (reg:SI 23 s7)`
  //   is preserved even if higher caller-saved `$24 ($t8)` and `$25 ($t9)` are
  //   free (`local-alloc.c:2103-2182`, `config/mips/mips.h:1186-1210`).
  // - Negative 2: at `-O2` (`RunsSched2()`), `REG_DEAD (reg:SI 23 s7)` is
  //   preserved.
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  auto run_case = [&](const CompilationProfile& prof, const std::vector<int>& busy_regs) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.rpo_blocks.resize(3);

    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -64)))");
    const std::vector<std::pair<int, int>> saved_regs = {
        {31, 60}, {30, 56}, {23, 52}, {22, 48}, {21, 44},
        {20, 40}, {19, 36}, {18, 32}, {17, 28}, {16, 24},
    };
    for (const auto& [regno, off] : saved_regs) {
      b0.AddPatternOnly(absl::StrCat("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int ", off,
                                     "))) (reg:SI ", regno, "))"));
    }
    // Store to proven top-of-frame spill slot `[16..23]` (big-endian SI at +4 -> 20).
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 4 a0))");
    b0.SyncRtlInsnsFromInstructions();

    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.successors = {2};
    // Reload proven spill slot into `$23 s7` so `func_spill_regs` records bit 23.
    b1.AddPatternOnly("(set (reg:SI 23 s7) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    b1.AddPatternOnly(
        "(set (reg:SI 5 a1) (plus:SI (reg:SI 5 a1) (reg:SI 23 s7))) "
        "(expr_list:REG_DEAD (reg:SI 23 s7) (nil))");
    b1.SyncRtlInsnsFromInstructions();

    auto& b2 = cfg.rpo_blocks[2];
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {1};
    b2.AddPatternOnly("(set (reg:SI 23 s7) (const_int 1513922071))");
    b2.AddPatternOnly(
        "(set (reg:SI 5 a1) (xor:SI (reg:SI 5 a1) (reg:SI 23 s7))) "
        "(expr_list:REG_DEAD (reg:SI 23 s7) (nil))");
    for (int r : busy_regs) {
      b2.AddPatternOnly(
          absl::StrCat("(set (reg:SI 5 a1) (plus:SI (reg:SI 5 a1) (reg:SI ", r, ")))"));
    }
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 5 a1))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    for (const auto& [regno, off] : saved_regs) {
      b2.AddPatternOnly(absl::StrCat("(set (reg:SI ", regno,
                                     ") (mem:SI (plus:SI (reg:SI 29 sp) (const_int ", off, "))))"));
    }
    b2.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 64)))");
    b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b2.SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[2].instructions[1];
  };

  EXPECT_EQ(run_case(o1_prof, /*busy_regs=*/{}).find("REG_DEAD (reg:SI 23 s7)"), std::string::npos);
  // Lower callee-saved `$16..$22` still precede `$23 s7` in natural
  // `local-alloc.c:2103-2182` scan order (`2..25`, no call crossed).
  EXPECT_EQ(run_case(o1_prof, /*busy_regs=*/{2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15})
                .find("REG_DEAD (reg:SI 23 s7)"),
            std::string::npos);
  // Leaving `$24/$25` free while all strictly lower GPRs `$2..$22` are busy
  // must NOT strip `$23 s7` because `$24/$25` sort after `$16..$23`.
  EXPECT_NE(run_case(o1_prof,
                     /*busy_regs=*/{2,  3,  4,  6,  7,  8,  9,  10, 11, 12,
                                    13, 14, 15, 16, 17, 18, 19, 20, 21, 22})
                .find("REG_DEAD (reg:SI 23 s7)"),
            std::string::npos);
  EXPECT_NE(run_case(o1_prof,
                     /*busy_regs=*/{2,  3,  4,  6,  7,  8,  9,  10, 11, 12, 13,
                                    14, 15, 16, 17, 18, 19, 20, 21, 22, 24, 25})
                .find("REG_DEAD (reg:SI 23 s7)"),
            std::string::npos);
  EXPECT_NE(run_case(o2_prof, /*busy_regs=*/{}).find("REG_DEAD (reg:SI 23 s7)"), std::string::npos);
}

TEST(SchedStage0AttributionTest,
     PrioritizesReusedFprOutputReloadDeadNotesAndGuardsInheritedOutputRmw) {
  // Mirrors `reload.c:1575-1606` (`find_dummy_reload`) + `reload1.c:5186-5258,
  // 6582-6636`: at `-O1` (`!RunsSched2()`), a reused-input cross-bank FP
  // output reload `(set (reg:SF 32 $f0) (plus:SF (reg:SF 34 $f2) (reg:SF 32 $f0))) ;
  // (set (reg:SF 16 s0) (reg:SF 32 $f0))` orders `REG_DEAD (reg:SF 32 $f0)`
  // ahead of `REG_DEAD (reg:SF 34 $f2)`, and a subsequent overwriting
  // `(set (reg:DF 32 $f0) (float_extend:DF (reg:SF 32 $f0)))` while `$s0`
  // remains live does not receive spurious `REG_DEAD (reg:SF 32 $f0)`
  // (positive). Under `-O2` or when `$s0` is dead before the `float_extend`,
  // the `-O1` rules do not suppress/reorder (negative).
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_case = [&](const CompilationProfile& prof, bool s0_live_past_extend) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SF 34 $f2) (reg:SF 44 $f12))");
    b0.AddPatternOnly("(set (reg:SF 32 $f0) (reg:SF 46 $f14))");
    b0.AddPatternOnly(
        "(set (reg:SF 32 $f0) (plus:SF (reg:SF 34 $f2) (reg:SF 32 $f0))) "
        "(expr_list:REG_DEAD (reg:SF 34 $f2) (expr_list:REG_DEAD (reg:SF 32 $f0) (nil)))");
    b0.AddPatternOnly("(set (reg:SF 16 s0) (reg:SF 32 $f0))");
    b0.AddPatternOnly("(set (reg:DF 32 $f0) (float_extend:DF (reg:SF 32 $f0)))");
    if (s0_live_past_extend) {
      b0.AddPatternOnly("(set (mem:SF (reg:SI 4 a0)) (reg:SF 16 s0))");
    }
    b0.AddPatternOnly("(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 32 $f0) (reg:DF 46 $f14)))");
    b0.AddPatternOnly("(use (reg/i:DF 32 $f0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, prof, /*strip_jump2_consumed_deaths=*/false);
    return std::make_pair(cfg.rpo_blocks[0].instructions[2], cfg.rpo_blocks[0].instructions[4]);
  };

  const auto [pos_prod, pos_ext] = run_case(o1_prof, /*s0_live_past_extend=*/true);
  const size_t pos_f0 = pos_prod.find("REG_DEAD (reg:SF 32 $f0)");
  const size_t pos_f2 = pos_prod.find("REG_DEAD (reg:SF 34 $f2)");
  ASSERT_NE(pos_f0, std::string::npos) << pos_prod;
  ASSERT_NE(pos_f2, std::string::npos) << pos_prod;
  EXPECT_LT(pos_f0, pos_f2) << pos_prod;
  EXPECT_EQ(pos_ext.find("REG_DEAD (reg:SF 32 $f0)"), std::string::npos) << pos_ext;

  const auto [neg_o2_prod, neg_o2_ext] = run_case(o2_prof, /*s0_live_past_extend=*/true);
  const size_t o2_f0 = neg_o2_prod.find("REG_DEAD (reg:SF 32 $f0)");
  const size_t o2_f2 = neg_o2_prod.find("REG_DEAD (reg:SF 34 $f2)");
  ASSERT_NE(o2_f0, std::string::npos) << neg_o2_prod;
  ASSERT_NE(o2_f2, std::string::npos) << neg_o2_prod;
  EXPECT_LT(o2_f2, o2_f0) << neg_o2_prod;

  const auto [neg_dead_prod, neg_dead_ext] = run_case(o1_prof, /*s0_live_past_extend=*/false);
  EXPECT_NE(neg_dead_ext.find("REG_DEAD (reg:SF 32 $f0)"), std::string::npos) << neg_dead_ext;
}

TEST(SchedStage0AttributionTest, NormalizesCrossBlockFallthroughFprAndSpillReloadDeadNotes) {
  // Mirrors `reload1.c:3965-3981, 5186-5258` + `flow.c:2506-2515`: across an
  // unlabeled fallthrough `B0 -> B1`, `NormalizeCrossBlockFallthroughFprInputReloadNotes`
  // strips `REG_DEAD` on the inherited FPR reload reg (`$f6`) and attaches
  // `REG_DEAD` on its dying backing GPR (`$s0`) (positive). When `B1` has a
  // `CODE_LABEL`, `REG_DEAD (reg:SF 38 $f6)` is preserved (negative).
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_case = [&](bool b1_has_label) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.rpo_blocks.resize(3);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {2, 1};
    b0.AddPatternOnly("(set (reg:SF 38 $f6) (reg:SF 16 s0))");
    b0.AddPatternOnly("(set (reg:CC_FP 67 $fcr31) (lt:CC_FP (reg:SF 52 $f20) (reg:SF 38 $f6)))");
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (eq:CC_FP (reg:CC_FP 67 $fcr31) (const_int 0)) "
        "(label_ref L2) (pc))) (expr_list:REG_DEAD (reg:CC_FP 67 $fcr31) (nil))");
    b0.SyncRtlInsnsFromInstructions();

    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = b1_has_label;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.AddPatternOnly(
        "(set (reg/i:SF 32 $f0) (minus:SF (reg:SF 52 $f20) (reg:SF 38 $f6))) "
        "(expr_list:REG_DEAD (reg:SF 52 $f20) (expr_list:REG_DEAD (reg:SF 38 $f6) (nil)))");
    b1.AddPatternOnly("(set (pc) (label_ref L2))");
    b1.SyncRtlInsnsFromInstructions();

    auto& b2 = cfg.rpo_blocks[2];
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0, 1};
    b2.AddPatternOnly("(use (reg/i:SF 32 $f0))");
    b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b2.SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o1_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o1_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[1].instructions[0];
  };

  const std::string pos = run_case(/*b1_has_label=*/false);
  EXPECT_EQ(pos.find("REG_DEAD (reg:SF 38 $f6)"), std::string::npos) << pos;
  EXPECT_NE(pos.find("REG_DEAD (reg:SF 16 s0)"), std::string::npos) << pos;

  const std::string neg = run_case(/*b1_has_label=*/true);
  EXPECT_NE(neg.find("REG_DEAD (reg:SF 38 $f6)"), std::string::npos) << neg;
}

TEST(SchedStage0AttributionTest, NormalizesCrossBlockFallthroughSpillLoadDeadNotesAndRmwWriteback) {
  // Mirrors `reload1.c:3965-3981, 5186-5258` + `flow.c:2506-2515`: across an
  // unlabeled fallthrough `B0 -> B1`, `NormalizeCrossBlockFallthroughSpillLoadDeadNotes`
  // rewrites a dying spill-reload scratch `REG_DEAD (reg:SI 8 t0)` into
  // `REG_DEAD (mem:SI (+ sp 28))` (positive); suppresses `REG_DEAD (mem:SI ...)`
  // when `B1[0]` is an in-place RMW followed by a writeback store to `[sp+28]`
  // (negative 1); and leaves `REG_DEAD (reg:SI 8 t0)` intact when `B1` has a
  // `CODE_LABEL` (negative 2).
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_case = [&](bool b1_has_label, bool rmw_writeback) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 80;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.rpo_blocks.resize(3);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {2, 1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -80)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 4 a0))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 8 t0) (const_int 0)) (label_ref L2) (pc)))");
    b0.SyncRtlInsnsFromInstructions();

    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = b1_has_label;
    b1.predecessors = {0};
    b1.successors = {2};
    if (rmw_writeback) {
      b1.AddPatternOnly(
          "(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (const_int 1))) "
          "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
      b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 8 t0))");
      b1.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 8 t0))");
    } else {
      b1.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 8 t0))) "
          "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    }
    b1.AddPatternOnly("(set (pc) (label_ref L2))");
    b1.SyncRtlInsnsFromInstructions();

    auto& b2 = cfg.rpo_blocks[2];
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0, 1};
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))))");
    b2.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 80)))");
    b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b2.SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o1_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o1_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[1].instructions[0];
  };

  const std::string pos = run_case(/*b1_has_label=*/false, /*rmw_writeback=*/false);
  EXPECT_EQ(pos.find("REG_DEAD (reg:SI 8 t0)"), std::string::npos) << pos;
  EXPECT_NE(pos.find("REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28)))"),
            std::string::npos)
      << pos;

  const std::string neg_rmw = run_case(/*b1_has_label=*/false, /*rmw_writeback=*/true);
  EXPECT_EQ(neg_rmw.find("REG_DEAD (reg:SI 8 t0)"), std::string::npos) << neg_rmw;
  EXPECT_EQ(neg_rmw.find("REG_DEAD (mem:SI"), std::string::npos) << neg_rmw;

  const std::string neg_label = run_case(/*b1_has_label=*/true, /*rmw_writeback=*/false);
  EXPECT_NE(neg_label.find("REG_DEAD (reg:SI 8 t0)"), std::string::npos) << neg_label;
  EXPECT_EQ(neg_label.find("REG_DEAD (mem:SI"), std::string::npos) << neg_label;
}

TEST(SchedStage0AttributionTest,
     SpilledIncomingArgOffsets8BDedupAndB0NoConflictZextDiPositiveAndNegative) {
  // Mirrors `function.c:3803-3835`, `combine.c:920-923`, `local-alloc.c:1079-1082,
  // 2158-2182`, and `reload1.c:1917-1929, 3445-3508`:
  // 1. `IsStage0B0SpilledNoConflictZextDiArgLoad`: an out-of-order GP32 `B0`
  //    `zero_extend:DI` low-word incoming-arg load `[sp+96]` (after earlier
  //    `[sp+104]`) when `first_free_gpr` over `[first_b0_arg_step .. s-1]` is in
  //    `spill_load_regs` receives `(REG_DEAD (mem:SI (+ sp 96)))` in both
  //    post-clobber (`(clobber (reg:DI P))[REG_LIBCALL]`) and pre-clobber bare
  //    `SImode` + `hi = 0` forms (positives); when `v0` (not in `spill_load_regs`)
  //    is free, or the offset is ascending (`108 > 104`), or `[sp+96]` is
  //    address-taken, it does NOT receive `(REG_DEAD (mem:SI ...))` (negatives).
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_b0_zext_case = [&](bool post_clobber_form, bool keep_v0_busy, int64_t second_ioff,
                              bool take_addr) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 80;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -80)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 17 s1))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))) (reg:SI 31 ra))");
    // Proven spill slot `[sp+28]` (4B big-endian in bucket 24) loaded into `t0` (`8`).
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 4 a0))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 8 t0) (const_int 1)))");
    // Occupy lower caller-saved regs `2..7` across `[first_b0_arg_step .. s-1]`
    // when `keep_v0_busy` is true so `first_free_gpr == 8 (t0)`.
    if (keep_v0_busy) {
      b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 5 a1)))");
      b0.AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 6 a2) (reg:SI 7 a3)))");
    }
    if (take_addr) {
      b0.AddPatternOnly(absl::StrCat("(set (reg:SI 17 s1) (plus:SI (reg:SI 29 sp) (const_int ",
                                     second_ioff, ")))"));
    }
    // Earlier incoming-arg load `[sp+104]` establishes `first_b0_arg_step` and
    // `max_earlier_b0_arg_off = 104`.
    b0.AddPatternOnly("(set (reg:SI 12 t4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 104))))");
    const size_t target_idx =
        post_clobber_form ? (b0.instructions.size() + 1) : b0.instructions.size();
    if (post_clobber_form) {
      b0.AddPatternOnly("(clobber (reg:DI 10 t2)) (insn_list:REG_LIBCALL (nil))");
      b0.AddPatternOnly(absl::StrCat(
          "(set (subreg:SI (reg:DI 10 t2) 1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int ",
          second_ioff, "))))"));
      b0.AddPatternOnly("(set (subreg:SI (reg:DI 10 t2) 0) (const_int 0))");
      b0.AddPatternOnly(
          "(set (reg:DI 10 t2) (reg:DI 10 t2)) "
          "(insn_list:REG_RETVAL (expr_list:REG_EQUAL (zero_extend:DI (reg:SI 11 t3)) (nil)))");
    } else {
      b0.AddPatternOnly(absl::StrCat(
          "(set (reg:SI 11 t3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int ", second_ioff, "))))"));
      b0.AddPatternOnly("(set (reg:SI 10 t2) (const_int 0))");
    }
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 10 t2) (plus:DI (reg:DI 10 t2) (reg:DI 4 a0))) "
        "(clobber (reg:SI 13 t5)) ] )");
    if (keep_v0_busy) {
      b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1)))");
      b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 4 a0)))");
      b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 5 a1)))");
      b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 6 a2)))");
      b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 7 a3)))");
    }
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 11 t3) (reg:SI 12 t4)))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 16 s0)))");
    if (take_addr) {
      b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 17 s1)))");
    }
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))))");
    b0.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))))");
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 80)))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o1_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o1_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[0].instructions[target_idx];
  };

  const std::string pos_post =
      run_b0_zext_case(/*post_clobber_form=*/true, /*keep_v0_busy=*/true, /*second_ioff=*/96,
                       /*take_addr=*/false);
  EXPECT_NE(pos_post.find("REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 96)))"),
            std::string::npos)
      << pos_post;

  const std::string pos_pre =
      run_b0_zext_case(/*post_clobber_form=*/false, /*keep_v0_busy=*/true, /*second_ioff=*/96,
                       /*take_addr=*/false);
  EXPECT_NE(pos_pre.find("REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 96)))"),
            std::string::npos)
      << pos_pre;

  const std::string neg_free_v0 =
      run_b0_zext_case(/*post_clobber_form=*/true, /*keep_v0_busy=*/false, /*second_ioff=*/96,
                       /*take_addr=*/false);
  EXPECT_EQ(neg_free_v0.find("REG_DEAD (mem:SI"), std::string::npos) << neg_free_v0;

  const std::string neg_asc =
      run_b0_zext_case(/*post_clobber_form=*/true, /*keep_v0_busy=*/true, /*second_ioff=*/108,
                       /*take_addr=*/false);
  EXPECT_EQ(neg_asc.find("REG_DEAD (mem:SI"), std::string::npos) << neg_asc;

  const std::string neg_addr =
      run_b0_zext_case(/*post_clobber_form=*/true, /*keep_v0_busy=*/true, /*second_ioff=*/96,
                       /*take_addr=*/true);
  EXPECT_EQ(neg_addr.find("REG_DEAD (mem:SI"), std::string::npos) << neg_addr;

  // 2. 8-byte `max_access_size` dedup + sub-offset disqualification propagation:
  //    when `[sp+96]` (`DImode`) and its big-endian sub-word `[sp+100]` (`SImode`)
  //    are both loaded in `B1` into proven spill reg `t0`, `96` is deduped as an
  //    8B spilled incoming-arg slot and `[sp+100]`'s dying consumer upgrades to
  //    `(REG_DEAD (mem:DI (+ sp 96)))` (positive); if `[sp+100]` is instead loaded
  //    into a non-spill callee-saved reg `s0`, disqualification propagates onto
  //    `base8 = 96` so neither gets `(REG_DEAD (mem:...))` (negative).
  auto run_8b_dedup_case = [&](bool sub_loads_into_non_spill_s0) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 80;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.rpo_blocks.resize(2);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -80)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:DI 4 a0))");
    b0.AddPatternOnly("(set (reg:DI 8 t0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 8 t0) (const_int 1)))");
    b0.SyncRtlInsnsFromInstructions();

    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.AddPatternOnly("(set (reg:DI 8 t0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 96))))");
    b1.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 8 t0)))");
    b1.AddPatternOnly(
        sub_loads_into_non_spill_s0
            ? "(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 100))))"
            : "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 100))))");
    b1.AddPatternOnly(sub_loads_into_non_spill_s0
                          ? "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 16 s0))) "
                            "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))"
                          : "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 8 t0))) "
                            "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))))");
    b1.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))))");
    b1.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 80)))");
    b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b1.SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o1_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o1_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[1].instructions[3];
  };

  const std::string dedup_pos = run_8b_dedup_case(/*sub_loads_into_non_spill_s0=*/false);
  EXPECT_NE(dedup_pos.find("REG_DEAD (mem:DI (plus:SI (reg:SI 29 sp) (const_int 96)))"),
            std::string::npos)
      << dedup_pos;
  const std::string dedup_neg = run_8b_dedup_case(/*sub_loads_into_non_spill_s0=*/true);
  EXPECT_EQ(dedup_neg.find("REG_DEAD (mem:"), std::string::npos) << dedup_neg;
}

TEST(SchedStage0AttributionTest,
     ReconstructReloadSubregSpillMemUsesIncomingArgAndFallthroughPositiveAndNegative) {
  // Mirrors `reload1.c:2928-2934, 3932-3940`: `ReconstructStage0ReloadSubregSpillMemUses`
  // includes `spilled_incoming_arg_offsets` alongside `proven_reload_spill_offsets`
  // and under `!flags.RunsSched2()` (`-O1`) tracks reload inheritance across
  // unlabeled single-pred fallthrough edges so an inherited consumer in `B1`
  // emits `(use (mem:DI (+ sp 96)))` (positive); `B1.has_label = true`, a
  // `CALL_INSN` in `B0`, or `-O2` (`RunsSched2()`) suppresses the inherited
  // `B1` `(use ...)` (negatives).
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_case = [&](const CompilationProfile& prof, bool b1_has_label, bool call_before_b1) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 80;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.rpo_blocks.resize(3);

    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {2, 1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -80)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:DI 4 a0))");
    b0.AddPatternOnly("(set (reg:DI 8 t0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 8 t0) (const_int 1)))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 100))))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (ltu:SI (reg:SI 8 t0) (reg:SI 4 a0)))");
    if (call_before_b1) {
      b0.AddPatternOnly("(call (mem:QI (symbol_ref:SI \"helper\")) (const_int 16))");
    }
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (ne:SI (reg:SI 2 v0) (const_int 0)) (label_ref L2) (pc)))");
    b0.SyncRtlInsnsFromInstructions();

    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = b1_has_label;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 8 t0)))");
    b1.SyncRtlInsnsFromInstructions();

    auto& b2 = cfg.rpo_blocks[2];
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0, 1};
    // Full `DImode` load of `[sp+96]` into proven spill reg `t0` in `b > 0`
    // proves `[sp+96]` is an 8B spilled incoming-arg slot.
    b2.AddPatternOnly("(set (reg:DI 8 t0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 96))))");
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 8 t0)))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))))");
    b2.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))))");
    b2.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 80)))");
    b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b2.SyncRtlInsnsFromInstructions();

    ReconstructStage0ReloadSubregSpillMemUses(&cfg, prof);
    return cfg;
  };

  auto count_use_mem96 = [](const RtlBasicBlock& blk) {
    int count = 0;
    for (const std::string& insn : blk.instructions) {
      if (insn.find("(use (mem:DI (plus:SI (reg:SI 29 sp) (const_int 96))))") !=
          std::string::npos) {
        ++count;
      }
    }
    return count;
  };

  const RtlControlFlowGraph pos =
      run_case(o1_prof, /*b1_has_label=*/false, /*call_before_b1=*/false);
  EXPECT_EQ(count_use_mem96(pos.rpo_blocks[0]), 1) << pos.FormatSummary();
  EXPECT_EQ(count_use_mem96(pos.rpo_blocks[1]), 1) << pos.FormatSummary();

  const RtlControlFlowGraph neg_label =
      run_case(o1_prof, /*b1_has_label=*/true, /*call_before_b1=*/false);
  EXPECT_EQ(count_use_mem96(neg_label.rpo_blocks[0]), 1) << neg_label.FormatSummary();
  EXPECT_EQ(count_use_mem96(neg_label.rpo_blocks[1]), 0) << neg_label.FormatSummary();

  const RtlControlFlowGraph neg_call =
      run_case(o1_prof, /*b1_has_label=*/false, /*call_before_b1=*/true);
  EXPECT_EQ(count_use_mem96(neg_call.rpo_blocks[1]), 0) << neg_call.FormatSummary();

  const RtlControlFlowGraph neg_o2 =
      run_case(o2_prof, /*b1_has_label=*/false, /*call_before_b1=*/false);
  EXPECT_EQ(count_use_mem96(neg_o2.rpo_blocks[1]), 0) << neg_o2.FormatSummary();

  // Negative (`reorg.c:3375-3388, 3432-3433`): a non-annulled `in_struct`
  // delay slot on `B0`'s conditional branch DOES execute on fallthrough, so
  // overwriting `$8 t0` in that slot invalidates inherited reload tracking in `B1`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 80;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.rpo_blocks.resize(3);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {2, 1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -80)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:DI 4 a0))");
    b0.AddPatternOnly("(set (reg:DI 8 t0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 8 t0) (const_int 1)))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 100))))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (ltu:SI (reg:SI 8 t0) (reg:SI 4 a0)))");
    b0.AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 2 v0) (const_int 0)) "
        "(label_ref L2) (pc)))) (insn/s (set (reg:SI 8 t0) (const_int 0)))])");
    b0.SyncRtlInsnsFromInstructions();

    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = false;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 8 t0)))");
    b1.SyncRtlInsnsFromInstructions();

    auto& b2 = cfg.rpo_blocks[2];
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0, 1};
    b2.AddPatternOnly("(set (reg:DI 8 t0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 96))))");
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 8 t0)))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))))");
    b2.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))))");
    b2.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 80)))");
    b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b2.SyncRtlInsnsFromInstructions();

    ReconstructStage0ReloadSubregSpillMemUses(&cfg, o1_prof);
    EXPECT_EQ(count_use_mem96(cfg.rpo_blocks[1]), 0) << cfg.FormatSummary();
  }
}

TEST(SchedStage0AttributionTest,
     WideSpillDeadMemUpgradeAndUnobservableDiShiftClobberRepickPositiveAndNegative) {
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  // 1. `CollectWideSpillMemByOffset` + `ResolveWideSpillDeadMem`: a dying
  //    big-endian subword load `(mem:SI (+ sp 28))` of a proven 8B `DImode` spill
  //    slot `[sp+24]` upgrades its `(REG_DEAD ...)` to `(mem:DI (+ sp 24))`
  //    (positive), whereas a 4B `SImode` spill slot `[sp+32]` stays
  //    `(REG_DEAD (mem:SI (+ sp 32)))` (negative).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 80;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -80)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:DI 4 a0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 6 a2))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    b0.AddPatternOnly(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 8 t0) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    b0.AddPatternOnly("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 9 t1))) "
        "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))))");
    b0.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))))");
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 80)))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o1_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o1_prof, /*strip_jump2_consumed_deaths=*/false);
    EXPECT_NE(cfg.rpo_blocks[0].instructions[6].find(
                  "REG_DEAD (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24)))"),
              std::string::npos)
        << cfg.FormatSummary();
    EXPECT_NE(cfg.rpo_blocks[0].instructions[8].find(
                  "REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36)))"),
              std::string::npos)
        << cfg.FormatSummary();
  }

  // 2. `RepickUnobservableDiShiftClobbersOffSpillRegs` (`mips.md` `ashldi3` with
  //    `(amt & 32) != 0`): when the unobservable `SImode` clobber lands on a pure
  //    spill GPR `8 t0`, it is repicked to the first free non-spill GPR (`2 v0`,
  //    positive); when `amt == 5` (`(amt & 32) == 0`) or clobber is on a non-spill
  //    GPR `12 t4`, it is left untouched (negatives).
  auto run_shift_clobber_case = [&](int shift_amt, int clobber_hr) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 80;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -80)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 7)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 8 t0))");
    const size_t shift_idx = b0.instructions.size();
    b0.AddPatternOnly(
        absl::StrCat("(parallel[ (set (reg:DI 10 t2) (ashift:DI (reg:DI 4 a0) (const_int ",
                     shift_amt, "))) (clobber (reg:SI ", clobber_hr, " ",
                     (clobber_hr == 8 ? "t0" : "t4"), ")) ] ) (expr_list:REG_UNUSED (reg:SI ",
                     clobber_hr, " ", (clobber_hr == 8 ? "t0" : "t4"), ") (nil))"));
    b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 11 t3) (reg:SI 8 t0)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))))");
    b0.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))))");
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 80)))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o1_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o1_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[0].instructions[shift_idx];
  };

  const std::string repick_pos = run_shift_clobber_case(/*shift_amt=*/35, /*clobber_hr=*/8);
  EXPECT_NE(repick_pos.find("(clobber (reg:SI 2 v0))"), std::string::npos) << repick_pos;
  EXPECT_NE(repick_pos.find("REG_UNUSED (reg:SI 2 v0)"), std::string::npos) << repick_pos;

  const std::string repick_neg_amt = run_shift_clobber_case(/*shift_amt=*/5, /*clobber_hr=*/8);
  EXPECT_NE(repick_neg_amt.find("(clobber (reg:SI 8 t0))"), std::string::npos) << repick_neg_amt;

  const std::string repick_neg_non_spill =
      run_shift_clobber_case(/*shift_amt=*/35, /*clobber_hr=*/12);
  EXPECT_NE(repick_neg_non_spill.find("(clobber (reg:SI 12 t4))"), std::string::npos)
      << repick_neg_non_spill;

  // Negative (`local-alloc.c:1400, 2119-2129`): when every GPR in `2..25` is
  // busy or unsaved, `$30` (`FRAME_POINTER_REGNUM`) is NOT picked as a
  // candidate scratch GPR even when `$30` is saved and `!frame_pointer_needed`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 80;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -80)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))) (reg:SI 30 fp))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 7)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 8 t0))");
    for (int r : {2, 3, 6, 7, 9, 12, 13, 14, 15, 24, 25}) {
      b0.AddPatternOnly(absl::StrCat("(set (reg:SI ", r, ") (const_int 1))"));
    }
    const size_t shift_idx = b0.instructions.size();
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 10 t2) (ashift:DI (reg:DI 4 a0) (const_int 35))) "
        "(clobber (reg:SI 8 t0)) ] ) (expr_list:REG_UNUSED (reg:SI 8 t0) (nil))");
    for (int r : {3, 6, 7, 9, 12, 13, 14, 15, 24, 25}) {
      b0.AddPatternOnly(
          absl::StrCat("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI ", r, ")))"));
    }
    b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 8 t0)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(set (reg:SI 30 fp) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))))");
    b0.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))))");
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 80)))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o1_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o1_prof, /*strip_jump2_consumed_deaths=*/false);
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[shift_idx].find("(clobber (reg:SI 30"),
              std::string::npos)
        << cfg.rpo_blocks[0].instructions[shift_idx];
  }
}

TEST(SchedStage0AttributionTest,
     CaseCDeadNoteO1SingleSetParallelWithInnerUnusedCalleeSavedClobberPositiveAndNegative) {
  // Mirrors `local-alloc.c:2103-2182`: under `-O1` (`!flag_expensive_optimizations`),
  // `TryAttachStage0CaseCDeadNote` attaches `(REG_DEAD (reg:DI 8 t0))` on the
  // first in-place RMW fed by a single-`SET` `PARALLEL` `DI` def (with a later
  // in-place RMW on `8 t0` live into `B1`) when an inner single-insn
  // `(REG_UNUSED (reg:SI 16 s0))` clobber proves `local_alloc` exhausted lower
  // caller-saved GPRs over `[p .. s]` (positive); without the inner callee-saved
  // `REG_UNUSED` clobber, it does NOT attach `(REG_DEAD (reg:DI 8 t0))` (negative).
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_case = [&](int target_hr, bool include_inner_unused_callee_saved, bool s0_live_before_m,
                      bool disjoint_s0_live_out_later) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.saved_gpr_regnos = {16, 31};
    cfg.rpo_blocks.resize(2);

    const std::string target_reg = (target_hr == 24) ? "(reg:DI 24 t8)" : "(reg:DI 8 t0)";
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    // Keep caller-saved pairs `2..7` live across `[p .. s]` so no lower
    // caller-saved `DI` pair is free.
    b0.AddPatternOnly("(set (reg:DI 2 v0) (mem:DI (reg:SI 4 a0)))");
    if (s0_live_before_m) {
      b0.AddPatternOnly("(set (reg:SI 16 s0) (const_int 9))");
    }
    b0.AddPatternOnly(
        absl::StrCat("(parallel[ (set ", target_reg,
                     " (ashift:DI (reg:DI 4 a0) (const_int 2))) "
                     "(clobber (reg:SI 10 t2)) ] ) (expr_list:REG_UNUSED (reg:SI 10 t2) (nil))"));
    if (include_inner_unused_callee_saved) {
      if (s0_live_before_m) {
        b0.AddPatternOnly(
            "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (const_int 1))) "
            "(expr_list:REG_UNUSED (reg:SI 16 s0) (nil))");
      } else {
        b0.AddPatternOnly(
            "(parallel[ (set (reg:DI 12 t4) (ashift:DI (reg:DI 6 a2) (const_int 1))) "
            "(clobber (reg:SI 16 s0)) ] ) (expr_list:REG_UNUSED (reg:SI 16 s0) (nil))");
      }
    }
    const size_t first_rmw_idx = b0.instructions.size();
    b0.AddPatternOnly(
        absl::StrCat("(set ", target_reg, " (ior:DI ", target_reg, " (reg:DI 6 a2)))"));
    b0.AddPatternOnly(
        absl::StrCat("(set ", target_reg, " (xor:DI ", target_reg, " (reg:DI 2 v0)))"));
    b0.AddPatternOnly("(set (reg:DI 2 v0) (plus:DI (reg:DI 2 v0) (reg:DI 4 a0)))");
    b0.AddPatternOnly("(set (reg:DI 2 v0) (plus:DI (reg:DI 2 v0) (reg:DI 6 a2)))");
    if (disjoint_s0_live_out_later) {
      b0.AddPatternOnly("(set (reg:SI 16 s0) (const_int 9))");
    }
    b0.SyncRtlInsnsFromInstructions();

    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    if (disjoint_s0_live_out_later) {
      b1.AddPatternOnly("(set (reg:SI 4 a0) (plus:SI (reg:SI 16 s0) (const_int 1)))");
    }
    b1.AddPatternOnly(
        absl::StrCat("(set (reg/i:DI 2 v0) (ior:DI ", target_reg, " (reg:DI 2 v0)))"));
    b1.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b1.SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o1_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o1_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[0].instructions[first_rmw_idx];
  };

  // Positive 1: `hr = 8` (`< 16`) with single-insn unused callee-saved `$16`
  // clobber (dead before `m`, unread at `m`, dead after `m`).
  const std::string pos = run_case(/*target_hr=*/8, /*include_inner_unused_callee_saved=*/true,
                                   /*s0_live_before_m=*/false,
                                   /*disjoint_s0_live_out_later=*/false);
  EXPECT_NE(pos.find("REG_DEAD (reg:DI 8 t0)"), std::string::npos) << pos;

  // Positive 2: a disjoint later web redefining `$16 s0` into `live_out[0]`
  // does NOT prevent a dead-before/dead-after single-insn clobber at `m` from
  // proving `[p .. s]` occupied `hr = 8`.
  const std::string pos_disjoint_later =
      run_case(/*target_hr=*/8, /*include_inner_unused_callee_saved=*/true,
               /*s0_live_before_m=*/false, /*disjoint_s0_live_out_later=*/true);
  EXPECT_NE(pos_disjoint_later.find("REG_DEAD (reg:DI 8 t0)"), std::string::npos)
      << pos_disjoint_later;

  // Negative 1: without the inner unused callee-saved clobber, no `REG_DEAD`.
  const std::string neg_no_cs =
      run_case(/*target_hr=*/8, /*include_inner_unused_callee_saved=*/false,
               /*s0_live_before_m=*/false, /*disjoint_s0_live_out_later=*/false);
  EXPECT_EQ(neg_no_cs.find("REG_DEAD (reg:DI 8 t0)"), std::string::npos) << neg_no_cs;

  // Negative 2 (`local-alloc.c:2158-2182`): `hr == 24` (`t8`) sorts AFTER
  // `16..23`, so an unused `$16` clobber does NOT prove `t8` was a distinct local.
  const std::string neg_hr24 =
      run_case(/*target_hr=*/24, /*include_inner_unused_callee_saved=*/true,
               /*s0_live_before_m=*/false, /*disjoint_s0_live_out_later=*/false);
  EXPECT_EQ(neg_hr24.find("REG_DEAD (reg:DI 24 t8)"), std::string::npos) << neg_hr24;

  // Negative 3: when `$16 s0` is live immediately before `m` (and read at `m`),
  // it is NOT a single-insn block-local clobber and must NOT trigger Case C.
  const std::string neg_live_cs =
      run_case(/*target_hr=*/8, /*include_inner_unused_callee_saved=*/true,
               /*s0_live_before_m=*/true, /*disjoint_s0_live_out_later=*/false);
  EXPECT_EQ(neg_live_cs.find("REG_DEAD (reg:DI 8 t0)"), std::string::npos) << neg_live_cs;
}

TEST(SchedStage0AttributionTest, RuleAEquivMemValidatesNestedSpilledBaseAcrossDisjointStore) {
  // Mirrors `local-alloc.c:990-1000` + `reload1.c:1980-1988`: when a pointer
  // pseudo is spilled to proven stack slot `[sp+36]` and reloaded into transient
  // scratch `$12 t4`, Rule A canonicalizes `(mem:SI (plus:SI (reg:SI 12 t4) 4))`
  // to `[[sp+36]+4]` before calling `ValidateEquivMem` and `MemrefUsedBetween`.
  // An intervening disjoint store `[[sp+36]+0]` via the same spilled base does
  // NOT alias `[[sp+36]+4]`, so `REG_EQUIV` IS attached (positive). Overwriting
  // `[sp+36]` itself or writing the aliasing offset `[[sp+36]+4]` rejects
  // `REG_EQUIV` (negative).
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000"}};
  auto run_case = [&](const std::string& middle_store) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 88;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -88)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 4 a0))");
    const size_t def_idx = b0.instructions.size();
    b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 5 a1) (const_int 1)))");
    b0.AddPatternOnly("(set (reg:SI 12 t4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    b0.AddPatternOnly(middle_store);
    b0.AddPatternOnly("(set (reg:SI 12 t4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    b0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 12 t4) (const_int 4))) (reg:SI 8 t0)) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o1_prof);
    SynthesizeStage0PostReloadMemRegEquivNotes(&cfg, df, o1_prof);
    return cfg.rpo_blocks[0].instructions[def_idx];
  };

  // Positive: disjoint store to `[$12+0]` through `[sp+36]`.
  const std::string pos = run_case("(set (mem:SI (reg:SI 12 t4)) (reg:SI 6 a2))");
  EXPECT_NE(pos.find("REG_EQUIV (mem:SI (plus:SI (mem:SI (plus:SI (reg:SI 29 sp) "
                     "(const_int 36))) (const_int 4)))"),
            std::string::npos)
      << pos;

  // Negative 1: intervening store overwrites the nested spilled base `[sp+36]`.
  const std::string neg_clobber_base =
      run_case("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 6 a2))");
  EXPECT_EQ(neg_clobber_base.find("REG_EQUIV"), std::string::npos) << neg_clobber_base;

  // Negative 2: intervening store writes to the aliasing offset `[$12+4]`.
  const std::string neg_alias =
      run_case("(set (mem:SI (plus:SI (reg:SI 12 t4) (const_int 4))) (reg:SI 6 a2))");
  EXPECT_EQ(neg_alias.find("REG_EQUIV"), std::string::npos) << neg_alias;
}

TEST(SchedStage0AttributionTest,
     ReconstructSubregSpillUsesHandlesSameSizeGpFpModePunAndO1PreLoadAnchoring) {
  // Mirrors `reload1.c:2941-2970` + `reload1.c:6239`: a proven spill slot
  // written in `SFmode` and reloaded in `SImode` (`SI <-> SF` mode pun) emits
  // `(use (mem:SF [sp+36]))` preferring the defining-store mode `SF`, and under
  // `-O1` (`!RunsSched2()`) anchors ahead of a preceding spill reload feeding
  // the same consumer (positive). When callee-saved regs are NOT exhausted so
  // `[sp+36]` is not a proven spill slot, no `(use ...)` is emitted (negative).
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000"}};
  auto run_case = [&](bool all_gprs_saved) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 88;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = all_gprs_saved
                                        ? std::vector<int>{16, 17, 18, 19, 20, 21, 22, 23, 30, 31}
                                        : std::vector<int>{16, 31};
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -88)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 4 a0))");
    b0.AddPatternOnly("(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SF 44 $f12))");
    b0.AddPatternOnly("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 9 t1)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    ReconstructStage0ReloadSubregSpillMemUses(&cfg, o1_prof);
    return cfg.rpo_blocks[0].instructions;
  };

  // Positive: `(use (mem:SF [sp+36]))` emitted in defining-store mode `SF` and
  // anchored ahead of the preceding spill reload of `[sp+28]`.
  const std::vector<std::string> pos = run_case(/*all_gprs_saved=*/true);
  int use_idx = -1;
  int first_reload_idx = -1;
  for (size_t i = 0; i < pos.size(); ++i) {
    if (pos[i] == "(use (mem:SF (plus:SI (reg:SI 29 sp) (const_int 36))))") {
      use_idx = static_cast<int>(i);
    }
    if (pos[i] == "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))") {
      first_reload_idx = static_cast<int>(i);
    }
  }
  EXPECT_GE(use_idx, 0);
  EXPECT_LT(use_idx, first_reload_idx);

  // Negative: not a proven spill slot -> no `(use (mem:SF ...))` emitted.
  const std::vector<std::string> neg = run_case(/*all_gprs_saved=*/false);
  for (const std::string& s : neg) {
    EXPECT_EQ(s.find("(use (mem:SF"), std::string::npos) << s;
  }
}

TEST(SchedStage0AttributionTest,
     FallthroughStolenSpillStoreStripsDeadAndSelfMoveSuppressesSpuriousMemDead) {
  // Part 1 (`reorg.c:3120-3435, 3691-3714`): when `B0`'s non-annulled branch
  // delay slot defines `$8 t0` (dead on taken edge `B2`) and sole fallthrough
  // `B1` immediately stores `$8 t0` into a proven spill slot `[sp+36]`,
  // `CollectTargetStolenStage0SpillStoreSites` suppresses `(REG_DEAD (reg:SI 8 t0))`
  // on `B1[0]` (positive). When `$8 t0` is live in `B2`, it is NOT suppressed
  // (negative).
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000"}};
  auto run_stolen_case = [&](bool t0_live_in_b2) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 88;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.rpo_blocks.resize(3);

    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {2, 1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -88)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 16 s0))");
    b0.AddPatternOnly(
        "(sequence[ (jump_insn 0 0 0 (set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) "
        "(label_ref L2) (pc))) -1 (nil) (nil)) "
        "(insn 0 0 0 (set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1))) -1 (nil) (nil)) "
        "] )");
    b0.SyncRtlInsnsFromInstructions();

    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.predecessors = {0};
    b1.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 8 t0)) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    b1.AddPatternOnly("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    b1.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 9 t1))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b1.SyncRtlInsnsFromInstructions();

    auto& b2 = cfg.rpo_blocks[2];
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0};
    b2.AddPatternOnly(t0_live_in_b2 ? "(set (reg/i:SI 2 v0) (reg:SI 8 t0))"
                                    : "(set (reg/i:SI 2 v0) (const_int 0))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b2.SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o1_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o1_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[1].instructions[0];
  };

  EXPECT_EQ(run_stolen_case(/*t0_live_in_b2=*/false).find("REG_DEAD (reg:SI 8 t0)"),
            std::string::npos);
  EXPECT_NE(run_stolen_case(/*t0_live_in_b2=*/true).find("REG_DEAD (reg:SI 8 t0)"),
            std::string::npos);

  // Part 2 (`optabs.c:2429-2526`, `flow.c:2506-2515`): a reload-expanded
  // self-move `(set $8 [sp+36]) ; (set [sp+36] $8)` must NOT attach a spurious
  // `(REG_DEAD (mem:SI [sp+36]))` onto the self-store (positive), whereas a
  // real consuming store to a different address DOES carry `(REG_DEAD [sp+36])`
  // when `[sp+36]` dies (negative).
  auto run_self_move_case = [&](const std::string& second_store) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 88;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -88)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 4 a0))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    const size_t store_idx = b0.instructions.size();
    b0.AddPatternOnly(second_store);
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o1_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o1_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[0].instructions[store_idx];
  };

  const std::string pos_self =
      run_self_move_case("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 8 t0))");
  EXPECT_EQ(pos_self.find("REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36)))"),
            std::string::npos)
      << pos_self;

  const std::string neg_other = run_self_move_case("(set (mem:SI (reg:SI 5 a1)) (reg:SI 8 t0))");
  EXPECT_NE(neg_other.find("REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36)))"),
            std::string::npos)
      << neg_other;
}

TEST(SchedStage0AttributionTest, StripProvenSpillConstDeadNotesHandlesCondJumpConsumer) {
  // Mirrors `local-alloc.c:2103-2182` + `reload1.c:5641-6130`: when a proven
  // function-wide spill GPR (`$12 t4`, used as a spill load scratch in `B1`)
  // loads `(const_int 7)` in `B0` and dies purely as an operand of a
  // conditional jump while a lower caller-saved GPR (`$2 v0`) is free across
  // `[s .. last_u]`, `StripProvenSpillConstDeadNotes` strips `(REG_DEAD
  // (reg:SI 12 t4))` from the conditional jump (positive). When `$12 t4` is NOT
  // a proven spill register, `(REG_DEAD (reg:SI 12 t4))` is preserved
  // (negative).
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000"}};
  auto run_case = [&](bool make_t4_proven_spill) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 88;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.rpo_blocks.resize(3);

    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {2, 1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -88)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 4 a0))");
    b0.AddPatternOnly("(set (reg:SI 12 t4) (const_int 7))");
    const size_t jmp_idx = b0.instructions.size();
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (reg:SI 12 t4)) (label_ref L2) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 12 t4) (nil))");
    b0.SyncRtlInsnsFromInstructions();

    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.predecessors = {0};
    b1.AddPatternOnly(make_t4_proven_spill
                          ? "(set (reg:SI 12 t4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))"
                          : "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    b1.AddPatternOnly(make_t4_proven_spill ? "(set (reg/i:SI 2 v0) (reg:SI 12 t4))"
                                           : "(set (reg/i:SI 2 v0) (reg:SI 8 t0))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b1.SyncRtlInsnsFromInstructions();

    auto& b2 = cfg.rpo_blocks[2];
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0};
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 1))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b2.SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o1_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o1_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[0].instructions[jmp_idx];
  };

  EXPECT_EQ(run_case(/*make_t4_proven_spill=*/true).find("REG_DEAD (reg:SI 12 t4)"),
            std::string::npos);
  EXPECT_NE(run_case(/*make_t4_proven_spill=*/false).find("REG_DEAD (reg:SI 12 t4)"),
            std::string::npos);
}

TEST(SchedStage0AttributionTest, Stage0VolatileFieldChoicesForStructWithNonAnnulledDelaySlotField) {
  // Mirrors `reorg.c:2901-2955` + `sched.c:807-882`: when one field offset of
  // a struct base (`(s0, 0)`) fills a non-annulled branch delay slot (so
  // whole-base `s0` is excluded from whole-base volatile attribution), a
  // skipped `s0` field at offset `4` immediately before a non-annulled branch
  // delay slot (plus a co-occurring disjoint field at offset `8`) emits
  // per-`(base, offset)` volatile `ChoicePoint`s that mark ONLY the selected
  // field offset and strip its `REG_EQUIV` while leaving `(s0, 0)` non-volatile
  // (positive). When no field of `s0` is skipped ahead of a non-annulled branch
  // delay slot, zero per-field choices are emitted (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto make_cfg = [](bool include_skipped_field_branch) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 24;
    cfg.sideband.saved_gpr_regnos = {16, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {2, 1};
    // Non-annulled branch whose delay slot is filled by `(a0, 0)` (`mem:SI (reg:SI 4 a0)`),
    // proving whole-base `$a0` is NOT uniformly volatile (`reorg.c:2903-2954`).
    b0.AddPatternOnly(
        "(sequence[ "
        "(jump_insn 0 0 0 (set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) "
        "(label_ref L2) (pc))) -1 (nil) (nil)) "
        "(insn 0 0 0 (set (mem:SI (reg:SI 4 a0)) (reg:SI 6 a2)) -1 (nil) (nil)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.AddPatternOnly(
        "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 4)))) "
        "(expr_list:REG_EQUIV (mem:SI (plus:SI (reg:SI 4 a0) (const_int 4))) (nil))");
    b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 8))) (reg:SI 8 t0))");
    if (include_skipped_field_branch) {
      // Non-annulled `SEQUENCE` branch whose delay slot is filled by an
      // unrelated ALU insn (`t2 = 0`), proving `reorg` skipped `sw 8(a0)` /
      // `lw 4(a0)` as volatile (`reorg.c:2901-2955`).
      b1.AddPatternOnly(
          "(sequence[ "
          "(jump_insn 0 0 0 (set (pc) (if_then_else (le:SI (reg:SI 5 a1) (const_int 0)) "
          "(label_ref L2) (pc))) -1 (nil) (nil)) "
          "(insn 0 0 0 (set (reg:SI 10 t2) (const_int 0)) -1 (nil) (nil)) ] )");
    } else {
      b1.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 8 t0))");
      b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
      b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    }
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0, 1};
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 1))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b2.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    return cfg;
  };

  // Positive: field choices emitted for `(a0, 4)` and `(a0, 8)`, NEVER `(a0, 0)`.
  {
    RtlControlFlowGraph cfg = make_cfg(/*include_skipped_field_branch=*/true);
    std::vector<ChoicePoint> choices;
    ApplyStage0VolatileBaseChoices(&cfg, o2_prof, {}, &choices);
    bool saw_field_4 = false;
    bool saw_field_8 = false;
    bool saw_field_0 = false;
    uint64_t cid_field_4 = 0;
    for (const ChoicePoint& cp : choices) {
      if (cp.debug_label == "s0_vol_field_r4_o4") {
        saw_field_4 = true;
        cid_field_4 = cp.choice_id;
      } else if (cp.debug_label == "s0_vol_field_r4_o8") {
        saw_field_8 = true;
      } else if (cp.debug_label == "s0_vol_field_r4_o0") {
        saw_field_0 = true;
      }
    }
    EXPECT_TRUE(saw_field_4);
    EXPECT_TRUE(saw_field_8);
    EXPECT_FALSE(saw_field_0);

    RtlControlFlowGraph applied = make_cfg(/*include_skipped_field_branch=*/true);
    StageAssignments asgn;
    asgn[cid_field_4] = 1;
    ApplyStage0VolatileBaseChoices(&applied, o2_prof, asgn, nullptr);
    EXPECT_NE(applied.rpo_blocks[1].instructions[0].find("mem/v:SI"), std::string::npos)
        << applied.FormatSummary();
    EXPECT_EQ(applied.rpo_blocks[1].instructions[0].find("REG_EQUIV"), std::string::npos)
        << applied.FormatSummary();
    EXPECT_EQ(applied.rpo_blocks[1].instructions[1].find("mem/v:SI"), std::string::npos)
        << applied.FormatSummary();
    EXPECT_EQ(applied.rpo_blocks[0].instructions[0].find("mem/v:SI"), std::string::npos)
        << applied.FormatSummary();
  }

  // Negative: without a skipped non-annulled branch delay slot, zero per-field
  // choices are emitted.
  {
    RtlControlFlowGraph neg = make_cfg(/*include_skipped_field_branch=*/false);
    std::vector<ChoicePoint> choices;
    ApplyStage0VolatileBaseChoices(&neg, o2_prof, {}, &choices);
    for (const ChoicePoint& cp : choices) {
      EXPECT_EQ(cp.debug_label.find("s0_vol_field_"), std::string::npos) << cp.debug_label;
    }
  }
}

TEST(SchedStage0AttributionTest, PrologueHoistedSymbolicTableSkipsNonConstCalleeSavedFieldOffset) {
  // Mirrors `c-typeck.c:1288-1291, 1448-1450`, `expr.c:4586, 4679`, and
  // `sched.c:817-840, 3098-3230`: when a global aggregate `g_lut` has one
  // `const` member array (`+64`) hoisted before a prologue save, a post-prologue
  // load at a *different* offset (`+48`) whose index register (`$t7`) was
  // already ready before the first prologue save, whose destination is
  // untouched in `[first_prologue_store_step, s)`, and which stays behind at
  // least one independent leaf prologue save is NOT speculatively marked
  // `mem/u` — both for a prologue-saved destination (`$s2`, positive 1) and for
  // a caller-saved GPR destination (`$t2`) behind a single leaf save (positive
  // 2). When the post-prologue load uses the same offset (`+64`, negative 1),
  // recomputes `$t7` after the first prologue save (negative 2), or has no
  // remaining independent leaf save after its own save (negative 3), `/u` is
  // propagated.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_case = [&](int64_t post_off, bool recompute_idx_after_save, int dst_reg,
                      const char* dst_name, bool single_leaf_save, bool overwrite_s5_no_s0_save) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 24;
    if (single_leaf_save) {
      cfg.sideband.saved_gpr_regnos = {16};
    } else if (overwrite_s5_no_s0_save) {
      cfg.sideband.saved_gpr_regnos = {18, 21};
    } else {
      cfg.sideband.saved_gpr_regnos = {16, 18, 21};
    }
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -24)))");
    b0.AddPatternOnly("(set (reg:SI 15 t7) (ashift:SI (reg:SI 4 a0) (const_int 2)))");
    b0.AddPatternOnly(
        "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 15 t7) "
        "(const:SI (plus:SI (symbol_ref:SI (\"g_lut\")) (const_int 64))))))");
    if (single_leaf_save) {
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 0))) (reg:SI 16 s0))");
    } else if (overwrite_s5_no_s0_save) {
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 21 s5))");
      b0.AddPatternOnly("(set (reg:SI 21 s5) (reg:SI 5 a1))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 8))) (reg:SI 18 s2))");
    } else {
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 21 s5))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 8))) (reg:SI 18 s2))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 0))) (reg:SI 16 s0))");
    }
    if (recompute_idx_after_save) {
      b0.AddPatternOnly("(set (reg:SI 15 t7) (plus:SI (reg:SI 15 t7) (const_int 4)))");
    }
    const size_t post_idx = b0.instructions.size();
    b0.AddPatternOnly(absl::StrCat(
        "(set (reg:SI ", dst_reg, " ", dst_name, ") (mem:SI (plus:SI (reg:SI 15 t7) ",
        "(const:SI (plus:SI (symbol_ref:SI (\"g_lut\")) (const_int ", post_off, "))))))"));
    b0.AddPatternOnly(absl::StrCat("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 9 t1) (reg:SI ", dst_reg,
                                   " ", dst_name, ")))"));
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    AttributeStage0PreEquivMemAliasAndVolatileFlags(&cfg, o2_prof);
    return std::make_pair(cfg.rpo_blocks[0].instructions[2],
                          cfg.rpo_blocks[0].instructions[post_idx]);
  };

  // Positive 1: hoisted `+64` gets `/u`, post-prologue `$s2` load at `+48`
  // behind leaf save `sw $s0` does not.
  {
    const auto [hoisted, post] =
        run_case(/*post_off=*/48, /*recompute_idx_after_save=*/false, /*dst_reg=*/18,
                 /*dst_name=*/"s2", /*single_leaf_save=*/false,
                 /*overwrite_s5_no_s0_save=*/false);
    EXPECT_NE(hoisted.find("mem/u:SI"), std::string::npos) << hoisted;
    EXPECT_EQ(post.find("mem/u:SI"), std::string::npos) << post;
  }
  // Positive 2: caller-saved GPR destination (`$t2`) at `+48` behind a single
  // leaf prologue save (`sw $s0`) does NOT get `/u`.
  {
    const auto [hoisted, post] =
        run_case(/*post_off=*/48, /*recompute_idx_after_save=*/false, /*dst_reg=*/10,
                 /*dst_name=*/"t2", /*single_leaf_save=*/true,
                 /*overwrite_s5_no_s0_save=*/false);
    EXPECT_NE(hoisted.find("mem/u:SI"), std::string::npos) << hoisted;
    EXPECT_EQ(post.find("mem/u:SI"), std::string::npos) << post;
  }
  // Negative 1: same offset `+64` propagates `/u`.
  {
    const auto [hoisted, post] =
        run_case(/*post_off=*/64, /*recompute_idx_after_save=*/false, /*dst_reg=*/18,
                 /*dst_name=*/"s2", /*single_leaf_save=*/false,
                 /*overwrite_s5_no_s0_save=*/false);
    EXPECT_NE(hoisted.find("mem/u:SI"), std::string::npos) << hoisted;
    EXPECT_NE(post.find("mem/u:SI"), std::string::npos) << post;
  }
  // Negative 2: recomputing `$t7` after the first prologue save propagates `/u`.
  {
    const auto [hoisted, post] =
        run_case(/*post_off=*/48, /*recompute_idx_after_save=*/true, /*dst_reg=*/18,
                 /*dst_name=*/"s2", /*single_leaf_save=*/false,
                 /*overwrite_s5_no_s0_save=*/false);
    EXPECT_NE(hoisted.find("mem/u:SI"), std::string::npos) << hoisted;
    EXPECT_NE(post.find("mem/u:SI"), std::string::npos) << post;
  }
  // Negative 3: `sw $s5` is overwritten immediately (non-leaf save) and
  // `sw $s2` is the last save (anti-dep on destination `$s2`), so no later leaf
  // save remains ahead of `$s2 = mem(t7 + g_lut + 48)` and `/u` propagates.
  {
    const auto [hoisted, post] =
        run_case(/*post_off=*/48, /*recompute_idx_after_save=*/false, /*dst_reg=*/18,
                 /*dst_name=*/"s2", /*single_leaf_save=*/false,
                 /*overwrite_s5_no_s0_save=*/true);
    EXPECT_NE(hoisted.find("mem/u:SI"), std::string::npos) << hoisted;
    EXPECT_NE(post.find("mem/u:SI"), std::string::npos) << post;
  }
}

TEST(SchedStage0AttributionTest,
     RepickUnobservableDiShiftClobbersPreservesObservableScratchSpillPair) {
  // Mirrors `reload1.c:3445-3531, 4700-5150`: when a `DImode` spill pair
  // (`$t0:$t1`, `8:9`) has an observable `(clobber (reg:SI 9 t1))` on a real
  // `PARALLEL` insn in the same block, `reload` actively allocated scratch
  // clobbers onto `{8, 9}`, so `RepickUnobservableDiShiftClobbersOffSpillRegs`
  // must preserve `(clobber (reg:SI 8 t0))` on an unobservable `(amt & 32) != 0`
  // `DI` shift (positive). Without the observable `9 t1` clobber, `8 t0` is
  // repicked off the pure spill register (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_case = [&](bool include_observable_t1_clobber) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 80;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -80)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))) (reg:SI 31 ra))");
    // Keep `$2..$7` live across the shifts; spill `$t0:$t1` (`reg:DI 8 t0`) to `24(sp)`.
    b0.AddPatternOnly("(set (reg:DI 2 v0) (reg:DI 4 a0))");
    b0.AddPatternOnly("(set (reg:DI 6 a2) (reg:DI 20 s4))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 8 t0) (plus:DI (reg:DI 20 s4) (reg:DI 18 s2))) "
        "(clobber (reg:SI 10 t2)) ] )");
    b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:DI 8 t0))");
    // Read `$t0` immediately after the spill store (just like an output-reload
    // spill followed by a consumer) so the spill store does NOT kill `$t0`
    // (`store_kills_r == false`), classifying `{8, 9}` as a `DImode` spill pair.
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 2 v0) (plus:DI (reg:DI 2 v0) (reg:DI 8 t0))) "
        "(clobber (reg:SI 11 t3)) ] )");
    const size_t shift_idx = b0.instructions.size();
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 4 a0) (ashift:DI (reg:DI 20 s4) (const_int 32))) "
        "(clobber (reg:SI 8 t0)) ] ) (expr_list:REG_UNUSED (reg:SI 8 t0) (nil))");
    if (include_observable_t1_clobber) {
      b0.AddPatternOnly(
          "(parallel[ (set (reg:DI 4 a0) (ashiftrt:DI (reg:DI 20 s4) (const_int 7))) "
          "(clobber (reg:SI 9 t1)) ] ) (expr_list:REG_UNUSED (reg:SI 9 t1) (nil))");
    }
    b0.AddPatternOnly("(set (reg:DI 8 t0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))))");
    b0.AddPatternOnly("(set (reg:DI 2 v0) (xor:DI (reg:DI 2 v0) (reg:DI 4 a0)))");
    b0.AddPatternOnly("(set (reg:DI 2 v0) (xor:DI (reg:DI 2 v0) (reg:DI 6 a2)))");
    b0.AddPatternOnly("(set (reg/i:DI 2 v0) (xor:DI (reg:DI 2 v0) (reg:DI 8 t0)))");
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))))");
    b0.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))))");
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 80)))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[0].instructions[shift_idx];
  };

  const std::string pos = run_case(/*include_observable_t1_clobber=*/true);
  EXPECT_NE(pos.find("(clobber (reg:SI 8 t0))"), std::string::npos) << pos;

  const std::string neg = run_case(/*include_observable_t1_clobber=*/false);
  EXPECT_EQ(neg.find("(clobber (reg:SI 8 t0))"), std::string::npos) << neg;
  EXPECT_NE(neg.find("(clobber (reg:SI 10 t2))"), std::string::npos) << neg;
}

TEST(SchedStage0AttributionTest,
     AttributeStage0PropagatesUnchangingPtrAcrossCfgAndS2AlRealignsLibcallClobber) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  // 1. `PropagateUnchangingPtrRegsAcrossCfg` (`expr.c:4586, 4679`,
  //    `c-typeck.c:1288-1291`): B0 proves `$a1` unchanging via a prologue-hoisted
  //    load and copies `$t3 = $a1`; B1's `mem(t3 + 4)` receives `mem/u` when all
  //    predecessors agree on `$t3` (positive), but stays plain `mem:` when an
  //    alternate predecessor B2 overwrites `$t3` from a non-unchanging source
  //    before joining at B1 (negative).
  auto run_unchanging_prop = [&](bool clobber_t3_in_alt_pred) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.saved_gpr_regnos = {16, 31};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = clobber_t3_in_alt_pred ? std::vector<size_t>{1, 2} : std::vector<size_t>{1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (reg:SI 5 a1)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (reg:SI 11 t3) (reg:SI 5 a1))");
    if (clobber_t3_in_alt_pred) {
      b0.AddPatternOnly(
          "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L2) (pc)))");
    }
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = clobber_t3_in_alt_pred ? std::vector<size_t>{0, 2} : std::vector<size_t>{0};
    b1.AddPatternOnly("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 11 t3) (const_int 4))))");
    b1.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 9 t1)))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))");
    b1.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    b1.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 32)))");
    b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b1.SyncRtlInsnsFromInstructions();

    if (clobber_t3_in_alt_pred) {
      RtlBasicBlock b2;
      b2.id = 2;
      b2.has_label = true;
      b2.predecessors = {0};
      b2.successors = {1};
      b2.AddPatternOnly("(set (reg:SI 11 t3) (reg:SI 6 a2))");
      b2.SyncRtlInsnsFromInstructions();
      cfg.rpo_blocks = {std::move(b0), std::move(b2), std::move(b1)};
      cfg.rpo_blocks[0].successors = {2, 1};
      cfg.rpo_blocks[1].id = 1;
      cfg.rpo_blocks[1].successors = {2};
      cfg.rpo_blocks[2].id = 2;
      cfg.rpo_blocks[2].predecessors = {0, 1};
    } else {
      cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    }
    AttributeStage0PreEquivMemAliasAndVolatileFlags(&cfg, o2_prof);
    return cfg.rpo_blocks.back().instructions[0];
  };

  EXPECT_NE(run_unchanging_prop(/*clobber_t3_in_alt_pred=*/false).find("mem/u:SI"),
            std::string::npos);
  EXPECT_EQ(run_unchanging_prop(/*clobber_t3_in_alt_pred=*/true).find("mem/u:SI"),
            std::string::npos);

  // 2. Witnessed `S2AL` (`CollectErasedMemAliasGroupsForBlock` +
  //    `TryRealignInvisibleClobbersForMemAliasCand` + Round-1 front ordering in
  //    `BuildUnifiedStage2CandidatesForBlock`; `expr.c:4569-4578`,
  //    `optabs.c:2485-2498`, `sched.c:834-882`):
  //    - Positive: compile a live-GCC `-O2 -mips1` function combining a
  //      writable struct pointer (`out->b`, `out->c`), an opposing non-struct
  //      global scalar (`g_s2al_acc`), and a `long long` sign-extension
  //      (`REG_LIBCALL` `(clobber (reg:DI ...))`); erase `mem/s` from `.sched2`
  //      and shift the `REG_LIBCALL` clobber earlier (mirroring pre-`S2AL`
  //      Stage-0 alignment). Verify `ApplyStage2Sched2AttributionChoices` emits
  //      a front-ranked (`alt <= 2`) `S2AL` candidate restoring `mem/s` AND
  //      re-anchoring the `REG_LIBCALL` clobber back to its `kSched2`-valid
  //      slot ahead of its `SUBREG` write.
  //    - Negative: on a pure-load block with no opposing store or call,
  //      `CanMemAliasGroupAffectSchedDeps` suppresses `S2AL` and emits zero
  //      `mem/s` candidates.
  {
    constexpr std::string_view kS2AlSrc = R"c(
struct S2AlBox {
  int a;
  int b;
  int c;
  long long d;
};
extern int g_s2al_acc;
long long WitnessedS2AlProbe(struct S2AlBox* out, int x, int y) {
  int v;
  long long w;
  v = out->b + x;
  g_s2al_acc = v ^ y;
  out->c = v + 3;
  w = (long long)g_s2al_acc;
  out->d = w + (long long)out->b;
  return out->d;
}
)c";
    const CompilationProfile o2_mips1{.optimize_level = 2,
                                      .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"}};
    GccContext ctx;
    FunctionHooks hooks(&ctx);
    const FunctionCompilationTrace trace =
        hooks.TraceForwardCompilation(kS2AlSrc, "WitnessedS2AlProbe", o2_mips1.c_flags);
    const auto s2_it = trace.pass_snapshots.find(RtlPassKind::kSched2);
    ASSERT_NE(s2_it, trace.pass_snapshots.end());
    ASSERT_FALSE(s2_it->second.rpo_blocks.empty());

    RtlControlFlowGraph pos_cfg = s2_it->second;
    RtlBasicBlock& b0 = pos_cfg.rpo_blocks[0];
    size_t clob_idx = b0.instructions.size();
    for (size_t i = 0; i < b0.instructions.size(); ++i) {
      std::string& line = b0.instructions[i];
      for (const char* tok : {"mem/s/u:", "mem/s:"}) {
        size_t p = 0;
        while ((p = line.find(tok, p)) != std::string::npos) {
          line.replace(p, std::strlen(tok), std::strcmp(tok, "mem/s/u:") == 0 ? "mem/u:" : "mem:");
        }
      }
      if (clob_idx == b0.instructions.size() &&
          line.find("(clobber (reg:DI ") != std::string::npos &&
          line.find("REG_LIBCALL") != std::string::npos) {
        clob_idx = i;
      }
    }
    ASSERT_LT(clob_idx, b0.instructions.size());
    // Shift the `REG_LIBCALL` clobber earlier to simulate stale Stage-0
    // alignment prior to `S2AL` restoring `mem/s`.
    if (clob_idx >= 2) {
      std::string clob = std::move(b0.instructions[clob_idx]);
      b0.instructions.erase(b0.instructions.begin() + static_cast<ptrdiff_t>(clob_idx));
      b0.instructions.insert(b0.instructions.begin() + static_cast<ptrdiff_t>(clob_idx - 2),
                             std::move(clob));
    }
    b0.SyncRtlInsnsFromInstructions();

    std::vector<ChoicePoint> pos_choices;
    ApplyStage2Sched2AttributionChoices(&pos_cfg, trace.stage0_input.profile, {}, nullptr,
                                        &pos_choices);
    bool pos_any = false;
    bool pos_front = false;
    bool pos_reanchored = false;
    for (const ChoicePoint& cp : pos_choices) {
      for (size_t alt = 1; alt < cp.num_alternatives; ++alt) {
        RtlControlFlowGraph trial = pos_cfg;
        StageAssignments asgn;
        asgn[cp.choice_id] = alt;
        ApplyStage2Sched2AttributionChoices(&trial, trace.stage0_input.profile, asgn, nullptr,
                                            nullptr);
        const auto& insns = trial.rpo_blocks[0].instructions;
        bool has_s = false;
        size_t new_clob_idx = insns.size();
        for (size_t i = 0; i < insns.size(); ++i) {
          if (insns[i].find("mem/s") != std::string::npos) has_s = true;
          if (new_clob_idx == insns.size() &&
              insns[i].find("(clobber (reg:DI ") != std::string::npos &&
              insns[i].find("REG_LIBCALL") != std::string::npos) {
            new_clob_idx = i;
          }
        }
        if (has_s) {
          pos_any = true;
          if (alt <= 2) pos_front = true;
          if (new_clob_idx > clob_idx - 2) pos_reanchored = true;
        }
      }
    }
    EXPECT_TRUE(pos_any);
    EXPECT_TRUE(pos_front);
    EXPECT_TRUE(pos_reanchored);

    // Negative: pure-load block with struct offsets and zero opposing stores or
    // calls has no scheduling alias conflict -> emits zero `mem/s` candidates.
    RtlControlFlowGraph neg_cfg;
    neg_cfg.pass = RtlPassKind::kSched2;
    RtlBasicBlock nb;
    nb.id = 0;
    nb.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 4))))");
    nb.AddPatternOnly("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 8))))");
    nb.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 9 t1))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (expr_list:REG_DEAD (reg:SI 9 t1) (nil)))");
    nb.AddPatternOnly("(use (reg/i:SI 2 v0))");
    nb.SyncRtlInsnsFromInstructions();
    neg_cfg.rpo_blocks = {std::move(nb)};

    std::vector<ChoicePoint> neg_choices;
    ApplyStage2Sched2AttributionChoices(&neg_cfg, o2_prof, {}, nullptr, &neg_choices);
    bool neg_any = false;
    for (const ChoicePoint& cp : neg_choices) {
      for (size_t alt = 1; alt < cp.num_alternatives; ++alt) {
        RtlControlFlowGraph trial = neg_cfg;
        StageAssignments asgn;
        asgn[cp.choice_id] = alt;
        ApplyStage2Sched2AttributionChoices(&trial, o2_prof, asgn, nullptr, nullptr);
        for (const std::string& line : trial.rpo_blocks[0].instructions) {
          if (line.find("mem/s") != std::string::npos) neg_any = true;
        }
      }
    }
    EXPECT_FALSE(neg_any);
  }
}

TEST(SchedStage0AttributionTest, Stage2PureReaderSubwordMultiwordDeadAndLiveOutCallUsedRmwSplit) {
  const CompilationProfile o2_mips1{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"}};

  // 1. `flow.c:2387-2406, 2510-2534`: a post-`alter_subreg` sub-word read of
  //    `(reg:DI 6 a2)` (`(reg:SI 7 a3)` inside `xor:SI`) is recognized as a
  //    pure-reader transfer target for `(REG_DEAD (reg:DI 6 a2))` on a later
  //    `sched2`-delayed store `(mem/s:DI (+ t4 33224)) <- a2:DI` (positive),
  //    whereas overwriting word 0 `(reg:SI 6 a2)` blocks the transfer (negative).
  auto run_subword_dead_transfer = [&](bool overwrite_hi_word) {
    // Build a genuine pre-`sched2` block where `store (mem/s:DI (+ t4 33224)), a2:DI`
    // precedes an independent 2-cycle load + ALU + sub-word `xor (a3, t2)` chain,
    // run `RunScheduleInsns(..., kSched2)` so `sched2` delays the store after `xor`,
    // and place `REG_DEAD (reg:DI 6 a2)` on the delayed store (mirroring Stage 0).
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kGreg;
    RtlBasicBlock pb;
    pb.id = 0;
    pb.AddPatternOnly("(set (reg:DI 6 a2) (mem/u:DI (reg:SI 4 a0)))");
    pb.AddPatternOnly("(set (mem/s:DI (plus:SI (reg:SI 12 t4) (const_int 33224))) (reg:DI 6 a2))");
    pb.AddPatternOnly("(set (reg:SI 10 t2) (mem/u:SI (reg:SI 5 a1)))");
    pb.AddPatternOnly("(set (reg:SI 10 t2) (plus:SI (reg:SI 10 t2) (const_int 1)))");
    pb.AddPatternOnly(
        "(set (reg:SI 2 v0) (xor:SI (reg:SI 7 a3) (reg:SI 10 t2))) "
        "(expr_list:REG_DEAD (reg:SI 10 t2) (nil))");
    pb.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 3))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    pb.AddPatternOnly("(use (reg/i:SI 2 v0))");
    pb.SyncRtlInsnsFromInstructions();
    pre.rpo_blocks = {std::move(pb)};

    RtlControlFlowGraph cfg = RunScheduleInsns(pre, o2_mips1, Phase::kSched2);
    cfg.pass = RtlPassKind::kSched2;
    size_t store_idx = std::string::npos;
    size_t xor_idx = std::string::npos;
    for (size_t i = 0; i < cfg.rpo_blocks[0].instructions.size(); ++i) {
      if (cfg.rpo_blocks[0].instructions[i].find("33224") != std::string::npos) {
        store_idx = i;
        cfg.rpo_blocks[0].instructions[i] =
            "(set (mem/s:DI (plus:SI (reg:SI 12 t4) (const_int 33224))) (reg:DI 6 a2)) "
            "(expr_list:REG_DEAD (reg:SI 12 t4) (expr_list:REG_DEAD (reg:DI 6 a2) (nil)))";
      } else if (cfg.rpo_blocks[0].instructions[i].find("xor:SI") != std::string::npos) {
        xor_idx = i;
        if (overwrite_hi_word) {
          cfg.rpo_blocks[0].instructions[i] =
              "(set (reg:SI 6 a2) (xor:SI (reg:SI 7 a3) (reg:SI 10 t2))) "
              "(expr_list:REG_DEAD (reg:SI 10 t2) (nil))";
        }
      }
    }
    EXPECT_NE(store_idx, std::string::npos);
    EXPECT_NE(xor_idx, std::string::npos);
    EXPECT_GT(store_idx, xor_idx);
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();

    std::vector<ChoicePoint> choices;
    ApplyStage2PureReaderChoices(&cfg, o2_mips1, {}, &choices);
    for (const ChoicePoint& cp : choices) {
      for (size_t alt = 1; alt < cp.num_alternatives; ++alt) {
        RtlControlFlowGraph trial = cfg;
        StageAssignments asgn;
        asgn[cp.choice_id] = alt;
        ApplyStage2PureReaderChoices(&trial, o2_mips1, asgn, nullptr);
        if (trial.rpo_blocks[0].instructions[xor_idx].find("REG_DEAD (reg:DI 6 a2)") !=
                std::string::npos &&
            trial.rpo_blocks[0].instructions[store_idx].find("REG_DEAD (reg:DI 6 a2)") ==
                std::string::npos) {
          return true;
        }
      }
    }
    return false;
  };

  EXPECT_TRUE(run_subword_dead_transfer(/*overwrite_hi_word=*/false));
  EXPECT_FALSE(run_subword_dead_transfer(/*overwrite_hi_word=*/true));

  // 2. `global.c:718-750` (`global_conflicts` deaths before births) +
  //    `global.c:904-1030` (`find_reg`) + `flow.c:2505-2555` (`REG_DEAD`)
  //    (`IsGeneralCombineRegsRmwSplitCandidate`): a call-used register (`$t0`)
  //    born in-block via non-copy load and updated by a live-out RMW emits a
  //    Stage 2 RMW split attaching `(REG_DEAD (reg:SI 8 t0))` (positive),
  //    whereas a live-in `$t0` (born in a predecessor) does not (negative).
  auto run_liveout_rmw_split = [&](bool born_in_block) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    if (born_in_block) {
      b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (reg:SI 4 a0)))");
    } else {
      b0.AddPatternOnly("(set (reg:SI 9 t1) (mem:SI (reg:SI 4 a0)))");
    }
    const size_t rmw_idx = b0.instructions.size();
    b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (const_int 1)))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0), std::move(b1)};

    std::vector<ChoicePoint> choices;
    ApplyStage2CombineRmwChoices(&cfg, o2_mips1, {}, &choices);
    for (const ChoicePoint& cp : choices) {
      for (size_t alt = 1; alt < cp.num_alternatives; ++alt) {
        RtlControlFlowGraph trial = cfg;
        StageAssignments asgn;
        asgn[cp.choice_id] = alt;
        ApplyStage2CombineRmwChoices(&trial, o2_mips1, asgn, nullptr);
        if (trial.rpo_blocks[0].instructions[rmw_idx].find("REG_DEAD (reg:SI 8 t0)") !=
            std::string::npos) {
          return true;
        }
      }
    }
    return false;
  };

  EXPECT_TRUE(run_liveout_rmw_split(/*born_in_block=*/true));
  EXPECT_FALSE(run_liveout_rmw_split(/*born_in_block=*/false));
}

TEST(SchedStage0AttributionTest, ExpmedBitfieldConstMaskAndIorVsNonConstantMaskMemAndIorDeadNotes) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  // 1. Positive (`expmed.c:691-709` `store_fixed_bit_field` with `lui+ori`
  //    constant clearing mask): `and` consuming the `lui+ori` mask register
  //    attaches `REG_DEAD` on `and` while the subsequent in-place `ior`
  //    remains deathless (single multi-set `temp` pseudo live-out to successor).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = true;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 10 t2) (const_int -134217728))");
    b0.AddPatternOnly("(set (reg:SI 10 t2) (ior:SI (reg:SI 10 t2) (const_int 65535)))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0)))");
    b0.AddPatternOnly("(set (reg:SI 10 t2) (and:SI (reg:SI 2 v0) (reg:SI 10 t2)))");
    b0.AddPatternOnly("(set (reg:SI 10 t2) (ior:SI (reg:SI 10 t2) (reg:SI 5 a1)))");
    b0.AddPatternOnly("(set (mem:SI (reg:SI 4 a0)) (reg:SI 10 t2))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.AddPatternOnly("(set (reg/i:SI 2 v0) (lshiftrt:SI (reg:SI 10 t2) (const_int 27)))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b1.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    EXPECT_NE(cfg.rpo_blocks[0].instructions[3].find("REG_DEAD (reg:SI 10 t2)"), std::string::npos)
        << cfg.FormatSummary();
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[4].find("REG_DEAD (reg:SI 10 t2)"), std::string::npos)
        << cfg.FormatSummary();
  }

  // 2. Negative/contrast (`expmed.c:693-707`): when `and` combines a runtime
  //    variable with a runtime memory load (neither operand is a compile-time
  //    constant mask) followed by `ior` and `xor`, it is NOT `store_fixed_bit_field`
  //    so BOTH `and` and `ior` attach `REG_DEAD` on the scratch register.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = true;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 6 a2) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 8))))");
    b0.AddPatternOnly("(set (reg:SI 7 a3) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 12))))");
    b0.AddPatternOnly("(set (reg:SI 6 a2) (and:SI (reg:SI 5 a1) (reg:SI 6 a2)))");
    b0.AddPatternOnly("(set (reg:SI 7 a3) (and:SI (reg:SI 8 t0) (reg:SI 7 a3)))");
    b0.AddPatternOnly("(set (reg:SI 6 a2) (ior:SI (reg:SI 6 a2) (reg:SI 7 a3)))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (xor:SI (reg:SI 6 a2) (reg:SI 5 a1)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0)};
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    EXPECT_NE(cfg.rpo_blocks[0].instructions[2].find("REG_DEAD (reg:SI 6 a2)"), std::string::npos)
        << cfg.FormatSummary();
    EXPECT_NE(cfg.rpo_blocks[0].instructions[4].find("REG_DEAD (reg:SI 6 a2)"), std::string::npos)
        << cfg.FormatSummary();
  }

  // 3. Negative (`IsStage0ConstMaskRegAtStep`): unpaired `r |= imm` on an
  //    incoming/runtime argument `$a2` (no `const_int` origin) must NOT be
  //    treated as a compile-time constant bitfield mask; the subsequent `ior`
  //    attaches `REG_DEAD (reg:SI 2 v0)` normally.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = true;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 6 a2) (ior:SI (reg:SI 6 a2) (const_int 4660)))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0)))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (and:SI (reg:SI 2 v0) (reg:SI 6 a2)))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (ior:SI (reg:SI 2 v0) (reg:SI 5 a1)))");
    b0.AddPatternOnly("(set (mem:SI (reg:SI 4 a0)) (reg:SI 2 v0))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0)};
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    EXPECT_NE(cfg.rpo_blocks[0].instructions[3].find("REG_DEAD (reg:SI 2 v0)"), std::string::npos)
        << cfg.FormatSummary();
  }

  // 4. Negative (`IsStage0BitfieldMaskAndExpr`): `(and:SI ... (const_int 0))`
  //    is never a bitfield clear mask, so the subsequent `ior` attaches `REG_DEAD`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = true;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0)))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (and:SI (reg:SI 2 v0) (const_int 0)))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (ior:SI (reg:SI 2 v0) (reg:SI 5 a1)))");
    b0.AddPatternOnly("(set (mem:SI (reg:SI 4 a0)) (reg:SI 2 v0))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0)};
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    EXPECT_NE(cfg.rpo_blocks[0].instructions[2].find("REG_DEAD (reg:SI 2 v0)"), std::string::npos)
        << cfg.FormatSummary();
  }

  // 5. Negative (`FindStage0LocalScratchDefStep`): regular multi-set
  //    `r = a; r &= x; r |= y; r ^= z;` (runtime `x`, no `REG_DEAD` on
  //    `r &= x`, forward-killed in the block) must NOT trigger
  //    `p_is_bitfield_ior_second` to attach a spurious `REG_DEAD` on `r ^= z`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = true;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 8 t0) (reg:SI 4 a0))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (and:SI (reg:SI 8 t0) (reg:SI 5 a1)))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (ior:SI (reg:SI 8 t0) (reg:SI 6 a2)))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (xor:SI (reg:SI 8 t0) (reg:SI 7 a3)))");
    b0.AddPatternOnly("(set (mem:SI (reg:SI 4 a0)) (reg:SI 8 t0))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0)};
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[1].find("REG_DEAD (reg:SI 8 t0)"), std::string::npos)
        << cfg.FormatSummary();
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[2].find("REG_DEAD (reg:SI 8 t0)"), std::string::npos)
        << cfg.FormatSummary();
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[3].find("REG_DEAD (reg:SI 8 t0)"), std::string::npos)
        << cfg.FormatSummary();
  }
}

TEST(SchedStage0AttributionTest, CrossBlockMultiPredSpillLoadDeadNotes) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};

  enum class MultiPredMode {
    kTwoPredSpillLiveAfter,
    kThreePredSpillDiesAtMerge,
    kMismatchedSpillOffsets,
    kSingleDefPassThroughPred,
    kReturnUseConsumer,
    kMultiWordDiPreExistingDeadMemDedup,
    kJumpSequenceHeadConsumerSlotReloadsSlot,
    kNegativeSelfLoopPredecessor,
  };

  auto run_case = [&](MultiPredMode mode) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 96;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -96)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 92))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 88))) (reg:SI 30 $fp))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 84))) (reg:SI 23 s7))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80))) (reg:SI 22 s6))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))) (reg:SI 21 s5))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))) (reg:SI 20 s4))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))) (reg:SI 19 s3))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))) (reg:SI 18 s2))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 17 s1))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))) (reg:SI 16 s0))");
    if (mode == MultiPredMode::kMultiWordDiPreExistingDeadMemDedup) {
      b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:DI 4 a0))");
    } else {
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))) (reg:SI 4 a0))");
    }
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 5 a1))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 6 a2))");
    if (mode == MultiPredMode::kSingleDefPassThroughPred) {
      b0.AddPatternOnly("(set (reg:SI 9 t1) (reg:SI 7 a3))");
    }
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) (label_ref L2) (pc)))");
    b0.successors = {2, 1};

    const bool use_three_preds = (mode == MultiPredMode::kThreePredSpillDiesAtMerge);
    const bool has_exit_block = (mode == MultiPredMode::kJumpSequenceHeadConsumerSlotReloadsSlot ||
                                 mode == MultiPredMode::kNegativeSelfLoopPredecessor);
    const size_t merge_id = use_three_preds ? 4 : 3;

    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    if (use_three_preds) {
      b1.AddPatternOnly(
          "(set (pc) (if_then_else (lt:SI (reg:SI 6 a2) (const_int 0)) (label_ref L3) (pc)))");
      b1.AddPatternOnly("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))))");
      b1.AddPatternOnly("(set (pc) (label_ref L4))");
      b1.successors = {3, 4};
    } else if (mode == MultiPredMode::kMultiWordDiPreExistingDeadMemDedup) {
      b1.AddPatternOnly("(set (reg:DI 8 t0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 48))))");
      b1.AddPatternOnly("(set (pc) (label_ref L3))");
      b1.successors = {3};
    } else {
      b1.AddPatternOnly("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))))");
      b1.AddPatternOnly("(set (pc) (label_ref L3))");
      b1.successors = {3};
    }

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0};
    if (mode == MultiPredMode::kMismatchedSpillOffsets) {
      b2.AddPatternOnly("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))");
    } else if (mode == MultiPredMode::kSingleDefPassThroughPred) {
      b2.AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 16 s0) (const_int 1)))");
    } else if (mode == MultiPredMode::kMultiWordDiPreExistingDeadMemDedup) {
      b2.AddPatternOnly("(set (reg:DI 8 t0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 48))))");
    } else {
      b2.AddPatternOnly("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))))");
    }
    b2.successors = {merge_id};

    RtlBasicBlock b3_pred;
    b3_pred.id = 3;
    b3_pred.has_label = true;
    b3_pred.predecessors = {1};
    b3_pred.AddPatternOnly("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))))");
    b3_pred.successors = {4};

    RtlBasicBlock b_merge;
    b_merge.id = merge_id;
    b_merge.has_label = true;
    b_merge.predecessors = use_three_preds ? std::vector<size_t>{1, 2, 3}
                                           : (mode == MultiPredMode::kNegativeSelfLoopPredecessor
                                                  ? std::vector<size_t>{1, 2, 3}
                                                  : std::vector<size_t>{1, 2});
    if (mode == MultiPredMode::kReturnUseConsumer) {
      b_merge.AddPatternOnly("(use (reg:SI 9 t1)) (expr_list:REG_DEAD (reg:SI 9 t1) (nil))");
      b_merge.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 16 s0))");
    } else if (mode == MultiPredMode::kMultiWordDiPreExistingDeadMemDedup) {
      b_merge.AddPatternOnly(
          "(set (reg:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 9 t1))) "
          "(expr_list:REG_DEAD (mem:DI (plus:SI (reg:SI 29 sp) (const_int 48))) "
          "(expr_list:REG_DEAD (reg:SI 8 t0) (expr_list:REG_DEAD (reg:SI 9 t1) (nil))))");
    } else if (mode == MultiPredMode::kJumpSequenceHeadConsumerSlotReloadsSlot) {
      // `JUMP_INSN` `SEQUENCE`: branch head consumes and kills `$9 t1`, while
      // its delay slot overwrites `$9 t1` by reloading `[sp+52]`. Forward scan
      // must visit `head` before `slot`, and reverse spill-slot liveness must
      // visit `slot` before `head` so `[sp+52]` is seen as live-after `head`.
      b_merge.AddPatternOnly(
          "(sequence[(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 9 t1) (const_int 0)) "
          "(label_ref L4) (pc))) (expr_list:REG_DEAD (reg:SI 9 t1) (nil))) "
          "(insn (set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52)))))])");
      b_merge.successors = {4};
    } else if (mode == MultiPredMode::kNegativeSelfLoopPredecessor) {
      b_merge.AddPatternOnly(
          "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 9 t1))) "
          "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))");
      b_merge.AddPatternOnly(
          "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))))");
      b_merge.AddPatternOnly(
          "(set (pc) (if_then_else (ne:SI (reg:SI 16 s0) (const_int 0)) (label_ref L3) (pc)))");
      b_merge.successors = {3, 4};
    } else {
      b_merge.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 9 t1))) "
          "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))");
    }
    if (mode == MultiPredMode::kTwoPredSpillLiveAfter) {
      b_merge.AddPatternOnly(
          "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))))");
      b_merge.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg/i:SI 2 v0) (reg:SI 8 t0))) "
          "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    }
    auto add_epilogue = [](RtlBasicBlock* blk) {
      blk->AddPatternOnly("(use (reg/i:SI 2 v0))");
      blk->AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 92))))");
      blk->AddPatternOnly("(set (reg:SI 30 $fp) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 88))))");
      blk->AddPatternOnly("(set (reg:SI 23 s7) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 84))))");
      blk->AddPatternOnly("(set (reg:SI 22 s6) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80))))");
      blk->AddPatternOnly("(set (reg:SI 21 s5) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))))");
      blk->AddPatternOnly("(set (reg:SI 20 s4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))))");
      blk->AddPatternOnly("(set (reg:SI 19 s3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))))");
      blk->AddPatternOnly("(set (reg:SI 18 s2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))))");
      blk->AddPatternOnly("(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))))");
      blk->AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))))");
      blk->AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 96)))");
      blk->AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    };
    RtlBasicBlock b_exit;
    if (has_exit_block) {
      b_exit.id = 4;
      b_exit.has_label = true;
      b_exit.predecessors = {3};
      b_exit.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 9 t1))) "
          "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))");
      add_epilogue(&b_exit);
      cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2), std::move(b_merge),
                        std::move(b_exit)};
    } else if (use_three_preds) {
      add_epilogue(&b_merge);
      cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2), std::move(b3_pred),
                        std::move(b_merge)};
    } else {
      add_epilogue(&b_merge);
      cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2), std::move(b_merge)};
    }
    for (auto& blk : cfg.rpo_blocks) blk.SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[merge_id].instructions[0];
  };

  // Positive 1: 2-pred labeled merge with spill slot live-after strips `REG_DEAD scr`.
  {
    const std::string merge0 = run_case(MultiPredMode::kTwoPredSpillLiveAfter);
    EXPECT_EQ(merge0.find("REG_DEAD (reg:SI 9 t1)"), std::string::npos) << merge0;
    EXPECT_EQ(merge0.find("REG_DEAD (mem:SI"), std::string::npos) << merge0;
  }
  // Positive 2: 3-pred labeled merge with spill slot dying at `last_k` upgrades
  // `REG_DEAD scr` to `REG_DEAD (mem [sp+52])`.
  {
    const std::string merge0 = run_case(MultiPredMode::kThreePredSpillDiesAtMerge);
    EXPECT_EQ(merge0.find("REG_DEAD (reg:SI 9 t1)"), std::string::npos) << merge0;
    EXPECT_NE(merge0.find("REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52)))"),
              std::string::npos)
        << merge0;
  }
  // Positive 3: multi-word `DImode` spill load with pre-existing `REG_DEAD mem`
  // strips BOTH `scr` (`8 t0`) and `scr+1` (`9 t1`) without duplicating `dead_mem`.
  {
    const std::string merge0 = run_case(MultiPredMode::kMultiWordDiPreExistingDeadMemDedup);
    EXPECT_EQ(merge0.find("REG_DEAD (reg:SI 8 t0)"), std::string::npos) << merge0;
    EXPECT_EQ(merge0.find("REG_DEAD (reg:SI 9 t1)"), std::string::npos) << merge0;
    const std::string needle = "REG_DEAD (mem:DI (plus:SI (reg:SI 29 sp) (const_int 48)))";
    const size_t first = merge0.find(needle);
    ASSERT_NE(first, std::string::npos) << merge0;
    EXPECT_EQ(merge0.find(needle, first + needle.size()), std::string::npos) << merge0;
  }
  // Positive 4: `JUMP_INSN` `SEQUENCE` branch head consuming `$9 t1` while its
  // delay slot reloads `[sp+52]` into `$9 t1` visits `head` before `slot`
  // forward and `slot` before `head` in reverse spill-slot liveness, stripping
  // `REG_DEAD (reg:SI 9 t1)` without emitting a spurious `REG_DEAD (mem ...)`.
  {
    const std::string merge0 = run_case(MultiPredMode::kJumpSequenceHeadConsumerSlotReloadsSlot);
    EXPECT_EQ(merge0.find("REG_DEAD (reg:SI 9 t1)"), std::string::npos) << merge0;
    EXPECT_EQ(merge0.find("REG_DEAD (mem:SI"), std::string::npos) << merge0;
  }
  // Negative 1: predecessors load different spill offsets -> preserve `REG_DEAD scr`.
  {
    const std::string merge0 = run_case(MultiPredMode::kMismatchedSpillOffsets);
    EXPECT_NE(merge0.find("REG_DEAD (reg:SI 9 t1)"), std::string::npos) << merge0;
  }
  // Negative 2: pass-through predecessor without its own spill load -> preserve `REG_DEAD scr`.
  {
    const std::string merge0 = run_case(MultiPredMode::kSingleDefPassThroughPred);
    EXPECT_NE(merge0.find("REG_DEAD (reg:SI 9 t1)"), std::string::npos) << merge0;
  }
  // Negative 3: `(use ...)` consumer -> preserve `REG_DEAD scr`.
  {
    const std::string merge0 = run_case(MultiPredMode::kReturnUseConsumer);
    EXPECT_NE(merge0.find("REG_DEAD (reg:SI 9 t1)"), std::string::npos) << merge0;
  }
  // Negative 4: self-loop predecessor (`p == b`) -> preserve `REG_DEAD scr`.
  {
    const std::string merge0 = run_case(MultiPredMode::kNegativeSelfLoopPredecessor);
    EXPECT_NE(merge0.find("REG_DEAD (reg:SI 9 t1)"), std::string::npos) << merge0;
  }
}

TEST(SchedStage0AttributionTest, DeadLoopHeaderEscapingCombineUseWithPriorConstMask) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000"}};

  enum class LoopUseMode {
    kPositivePriorLuiOriAllFreeInStrictAnc,
    kPositivePriorGeneralLocalWebAtIndex0,
    kPositiveSched2HoistedIndependentReg,
    kNegativeSched2HoistedBlockedByLoopNoteBarrier,
    kNegativeSched2HoistedBlockedByUnspecVolatileBarrier,
    kNegativeFreeRegOnlyInLocalPrefixFeedingBirth,
    kNegativePriorLocalWebCrossesCall,
    kNegativeNoFreeEarlierInTruePreConflict,
  };

  auto run_case = [&](LoopUseMode mode, const CompilationProfile& prof) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = (mode != LoopUseMode::kNegativePriorLocalWebCrossesCall);

    // B0: entry into natural loop header B1.
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 4 a0))");
    b0.AddPatternOnly("(set (reg:SI 17 s1) (const_int 0))");

    // B1: natural loop header (back-edge B4 -> B1). `10 t2` is NOT live-in.
    // In `B1[birth..end] + B2 + B3`, `2,3,4,5,6,9` are busy (`w_busy`), while
    // `7 a3` and `8 t0` are free of `w_busy`.
    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0, 4};
    b1.successors = {3, 2};
    if (mode == LoopUseMode::kPositivePriorGeneralLocalWebAtIndex0) {
      // Prior non-constant block-local web of `10 t2` starting at index 0
      // (verifies generalized `ClassifyPreBirthLocalWebInBlock` AND that
      // `first_r_touch_k == 0` is legal when `insert_idx == 0`).
      b1.AddPatternOnly("(set (reg:SI 10 t2) (plus:SI (reg:SI 16 s0) (const_int 7)))");
      b1.AddPatternOnly("(set (reg:SI 2 v0) (const_int 4096))");
    } else {
      b1.AddPatternOnly("(set (reg:SI 2 v0) (const_int 4096))");
      b1.AddPatternOnly("(set (reg:SI 10 t2) (const_int -134217728))");
      b1.AddPatternOnly("(set (reg:SI 10 t2) (ior:SI (reg:SI 10 t2) (const_int 65535)))");
    }
    if (mode == LoopUseMode::kNegativePriorLocalWebCrossesCall) {
      b1.AddPatternOnly(
          "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"ext_f\"))) "
          "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    }
    const bool independent_t0_store =
        (mode == LoopUseMode::kPositiveSched2HoistedIndependentReg ||
         mode == LoopUseMode::kNegativeSched2HoistedBlockedByLoopNoteBarrier ||
         mode == LoopUseMode::kNegativeSched2HoistedBlockedByUnspecVolatileBarrier);
    if (independent_t0_store) {
      // Keep `7 a3` in `B1[2..birth-1]` (independent of `8 t0`) so `i = 1`
      // (`lui 10`) has zero free earlier regs and only `birth` (`and 10`) is a
      // candidate. The independent `8 t0` store (`u < i`) has no register or
      // memory dependence on ALU birth `i`, so under `sched2` (`-O2`) it can
      // sink past `i` unless separated by a full scheduling barrier.
      b1.AddPatternOnly("(set (reg:SI 7 a3) (plus:SI (reg:SI 16 s0) (const_int 3)))");
      b1.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 7 a3)))");
      b1.AddPatternOnly("(set (reg:SI 8 t0) (const_int -8))");
      b1.AddPatternOnly("(set (mem:SI (reg:SI 16 s0)) (reg:SI 8 t0))");
      if (mode == LoopUseMode::kNegativeSched2HoistedBlockedByLoopNoteBarrier) {
        b1.AddLoopNote(RtlLoopNoteKind::kLoopBeg);
      } else if (mode == LoopUseMode::kNegativeSched2HoistedBlockedByUnspecVolatileBarrier) {
        b1.AddPatternOnly("(unspec_volatile [(const_int 0)] 0)");
      }
    } else {
      // `8 t0` -> `7 a3` -> `2 v0` -> `10 t2` data-dependence chain inside B1
      // before birth `i`: cannot sink past `i` under `sched2`.
      b1.AddPatternOnly("(set (reg:SI 8 t0) (const_int -8))");
      b1.AddPatternOnly("(set (reg:SI 7 a3) (plus:SI (reg:SI 8 t0) (const_int 3)))");
      b1.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 7 a3)))");
    }
    // Escaping web birth in `10 t2` consuming/overwriting the prior local web:
    b1.AddPatternOnly("(set (reg:SI 10 t2) (and:SI (reg:SI 2 v0) (reg:SI 10 t2)))");
    b1.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 16 s0) (const_int 1)))");
    b1.AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 2 v0) (const_int 1)))");
    b1.AddPatternOnly("(set (reg:SI 4 a0) (plus:SI (reg:SI 3 v1) (const_int 2)))");
    b1.AddPatternOnly("(set (reg:SI 5 a1) (plus:SI (reg:SI 4 a0) (const_int 3)))");
    b1.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 5 a1) (const_int 4)))");
    b1.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 6 a2) (const_int 5)))");
    b1.AddPatternOnly("(set (reg:SI 10 t2) (ior:SI (reg:SI 10 t2) (reg:SI 9 t1)))");
    b1.AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 9 t1) (const_int 0)) (label_ref L3) (pc)))");

    RtlBasicBlock b2;
    b2.id = 2;
    b2.predecessors = {1};
    b2.successors = {4};
    b2.AddPatternOnly("(set (reg:SI 17 s1) (plus:SI (reg:SI 17 s1) (reg:SI 10 t2)))");
    b2.AddPatternOnly("(set (pc) (label_ref L4))");

    RtlBasicBlock b3;
    b3.id = 3;
    b3.has_label = true;
    b3.predecessors = {1};
    b3.successors = {4};
    b3.AddPatternOnly("(set (reg:SI 17 s1) (xor:SI (reg:SI 17 s1) (reg:SI 10 t2)))");

    // B4: loop latch (strict ancestor of B1).
    RtlBasicBlock b4;
    b4.id = 4;
    b4.has_label = true;
    b4.predecessors = {2, 3};
    b4.successors = {1, 5};
    if (mode == LoopUseMode::kPositivePriorLuiOriAllFreeInStrictAnc ||
        mode == LoopUseMode::kPositivePriorGeneralLocalWebAtIndex0 ||
        mode == LoopUseMode::kNegativePriorLocalWebCrossesCall) {
      // Both free earlier regs (`7 a3`, `8 t0`) are genuinely touched in strict
      // ancestor B4, explaining why neither could host `10 t2` in `global_alloc`.
      b4.AddPatternOnly("(set (reg:SI 8 t0) (const_int -1))");
      b4.AddPatternOnly("(set (reg:SI 7 a3) (plus:SI (reg:SI 16 s0) (reg:SI 8 t0)))");
      b4.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 7 a3))");
    } else if (mode == LoopUseMode::kNegativeFreeRegOnlyInLocalPrefixFeedingBirth ||
               independent_t0_store) {
      // Only `7 a3` is touched in strict ancestor B4; `8 t0` appears ONLY in B1
      // prior to birth `i`.
      b4.AddPatternOnly("(set (reg:SI 7 a3) (plus:SI (reg:SI 16 s0) (const_int -1)))");
      b4.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 7 a3))");
    } else {
      b4.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (const_int -1)))");
    }
    b4.AddPatternOnly(
        "(set (pc) (if_then_else (ne:SI (reg:SI 16 s0) (const_int 0)) (label_ref L1) (pc)))");

    RtlBasicBlock b5;
    b5.id = 5;
    b5.has_label = true;
    b5.predecessors = {4};
    b5.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 17 s1))");
    b5.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b5.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2),
                      std::move(b3), std::move(b4), std::move(b5)};
    for (auto& blk : cfg.rpo_blocks) blk.SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &prof);
    const bool inserted = MaybeInsertStage0DeadLoopCombineUse(&cfg, df, prof);
    return std::make_pair(inserted, cfg.rpo_blocks[1].instructions);
  };

  // Positive 1: loop-header escaping web overwriting prior disjoint `lui+ori`
  // constant mask with EVERY free earlier reg (`7 a3`, `8 t0`) genuinely
  // blocked in strict ancestor B4.
  {
    const auto [inserted, b1_insns] =
        run_case(LoopUseMode::kPositivePriorLuiOriAllFreeInStrictAnc, o2_prof);
    EXPECT_TRUE(inserted);
    ASSERT_FALSE(b1_insns.empty());
    EXPECT_EQ(b1_insns[0], "(use (reg:SI 10 t2)) (expr_list:REG_DEAD (reg:SI 10 t2) (nil))");
  }
  // Positive 2: generalized call-free non-constant local web of `10 t2`
  // starting at `first_r_touch_k == 0` when `insert_idx == 0`.
  {
    const auto [inserted, b1_insns] =
        run_case(LoopUseMode::kPositivePriorGeneralLocalWebAtIndex0, o2_prof);
    EXPECT_TRUE(inserted);
    ASSERT_FALSE(b1_insns.empty());
    EXPECT_EQ(b1_insns[0], "(use (reg:SI 10 t2)) (expr_list:REG_DEAD (reg:SI 10 t2) (nil))");
  }
  // Positive 3 + `-O1` negative control (`sched.c:1800-2200`): `7 a3` is in
  // strict ancestor B4 (`true_pre_conflict`), while `8 t0` is ONLY in an
  // independent store `u < i` with no barrier between `u` and `i`: fires under
  // `-O2` (`RunsSched2() == true`) and does NOT fire under `-O1` (`!RunsSched2`).
  {
    const auto [inserted_o2, b1_o2] =
        run_case(LoopUseMode::kPositiveSched2HoistedIndependentReg, o2_prof);
    EXPECT_TRUE(inserted_o2);
    ASSERT_FALSE(b1_o2.empty());
    EXPECT_EQ(b1_o2[0], "(use (reg:SI 10 t2)) (expr_list:REG_DEAD (reg:SI 10 t2) (nil))");
    const auto [inserted_o1, b1_o1] =
        run_case(LoopUseMode::kPositiveSched2HoistedIndependentReg, o1_prof);
    EXPECT_FALSE(inserted_o1) << b1_o1[0];
  }
  // Negative 1 (barrier guards, `sched.c:1957-1971, 2058-2081, 2264-2268`):
  // separating the independent `8 t0` store from birth `i` by a full scheduling
  // barrier (`NOTE_INSN_LOOP_BEG` or `UNSPEC_VOLATILE`) prevents `sched2`
  // hoisting, so `8 t0` is NOT explained and `(use ...)` must NOT fire.
  {
    const auto [inserted_note, b1_note] =
        run_case(LoopUseMode::kNegativeSched2HoistedBlockedByLoopNoteBarrier, o2_prof);
    EXPECT_FALSE(inserted_note) << b1_note[0];
    const auto [inserted_uv, b1_uv] =
        run_case(LoopUseMode::kNegativeSched2HoistedBlockedByUnspecVolatileBarrier, o2_prof);
    EXPECT_FALSE(inserted_uv) << b1_uv[0];
  }
  // Negative 2: free earlier reg `8 t0` touched ONLY in `B1[insert_idx+1..i-1]`
  // feeding birth `i` (not in `strict_anc_touched`/`df.live_in[b]`/`w_busy`)
  // must NOT falsely trigger `(use ...)` insertion.
  {
    const auto [inserted, b1_insns] =
        run_case(LoopUseMode::kNegativeFreeRegOnlyInLocalPrefixFeedingBirth, o2_prof);
    EXPECT_FALSE(inserted) << b1_insns[0];
  }
  // Negative 3: prior local web crossing a `CALL_INSN` before `i` must NOT fire.
  {
    const auto [inserted, b1_insns] =
        run_case(LoopUseMode::kNegativePriorLocalWebCrossesCall, o2_prof);
    EXPECT_FALSE(inserted) << b1_insns[0];
  }
  // Negative 4: no free earlier reg in `true_pre_conflict` must NOT fire.
  {
    const auto [inserted, b1_insns] =
        run_case(LoopUseMode::kNegativeNoFreeEarlierInTruePreConflict, o2_prof);
    EXPECT_FALSE(inserted) << b1_insns[0];
  }
}

TEST(SchedStage0AttributionTest, RotateShiftIorSuppressesCaseCRmwDeadNotePositiveAndNegative) {
  // Mirrors `fold-const.c:3909-3929` + `expmed.c:1781-1800` (`expand_shift`
  // for `LROTATE_EXPR`/`RROTATE_EXPR`):
  // 1. Positive: complementary shifts `(ashift x 7)` into `$t0` and
  //    `(lshiftrt x 25)` into `$t1` combined via `(set $t0 (ior $t0 $t1))`
  //    suppresses `(REG_DEAD (reg:SI 8 t0))` on the `ior` insn.
  // 2. Negative 1: non-complementary shifts (`7 + 20 != 32`) still attach
  //    `(REG_DEAD (reg:SI 8 t0))` on the `ior` insn.
  // 3. Negative 2: clobbering the shifted source `$a0` between the two shifts
  //    still attaches `(REG_DEAD (reg:SI 8 t0))` on the `ior` insn.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_case = [&](int shift2_amt, bool clobber_src_between) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = true;
    cfg.rpo_blocks.resize(2);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 8 t0) (ashift:SI (reg:SI 4 a0) (const_int 7)))");
    if (clobber_src_between) {
      b0.AddPatternOnly("(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    }
    b0.AddPatternOnly(absl::StrCat("(set (reg:SI 9 t1) (lshiftrt:SI (reg:SI 4 a0) (const_int ",
                                   shift2_amt, "))) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))"));
    b0.AddPatternOnly(
        "(set (reg:SI 8 t0) (ior:SI (reg:SI 8 t0) (reg:SI 9 t1))) "
        "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))");

    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (xor:SI (reg:SI 8 t0) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    for (auto& blk : cfg.rpo_blocks) blk.SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    const size_t ior_idx = clobber_src_between ? 3 : 2;
    return cfg.rpo_blocks[0].instructions[ior_idx];
  };

  // Positive: complementary rotate (`7 + 25 == 32`).
  const std::string pos_ior = run_case(/*shift2_amt=*/25, /*clobber_src_between=*/false);
  EXPECT_EQ(pos_ior.find("REG_DEAD (reg:SI 8 t0)"), std::string::npos) << pos_ior;

  // Negative 1: non-complementary shifts (`7 + 20 != 32`).
  const std::string neg_amt_ior = run_case(/*shift2_amt=*/20, /*clobber_src_between=*/false);
  EXPECT_NE(neg_amt_ior.find("REG_DEAD (reg:SI 8 t0)"), std::string::npos) << neg_amt_ior;

  // Negative 2: source `$a0` modified between shifts.
  const std::string neg_clobber_ior = run_case(/*shift2_amt=*/25, /*clobber_src_between=*/true);
  EXPECT_NE(neg_clobber_ior.find("REG_DEAD (reg:SI 8 t0)"), std::string::npos) << neg_clobber_ior;

  // Single-block local scratch symmetry (`FindStage0LocalScratchDefStep`):
  // complementary rotate (`7 + 25 == 32`) entirely inside a single block
  // suppresses `(REG_DEAD (reg:SI 8 t0))` on `ior` (positive), whereas
  // non-complementary shifts (`7 + 20 != 32`) in a single block still attach
  // `(REG_DEAD (reg:SI 8 t0))` (negative).
  auto run_single_block = [&](int shift2_amt) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = true;
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 8 t0) (ashift:SI (reg:SI 4 a0) (const_int 7)))");
    b0.AddPatternOnly(absl::StrCat("(set (reg:SI 9 t1) (lshiftrt:SI (reg:SI 4 a0) (const_int ",
                                   shift2_amt, "))) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))"));
    b0.AddPatternOnly(
        "(set (reg:SI 8 t0) (ior:SI (reg:SI 8 t0) (reg:SI 9 t1))) "
        "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))");
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (xor:SI (reg:SI 8 t0) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[0].instructions[2];
  };
  const std::string single_pos = run_single_block(/*shift2_amt=*/25);
  EXPECT_EQ(single_pos.find("REG_DEAD (reg:SI 8 t0)"), std::string::npos) << single_pos;
  const std::string single_neg = run_single_block(/*shift2_amt=*/20);
  EXPECT_NE(single_neg.find("REG_DEAD (reg:SI 8 t0)"), std::string::npos) << single_neg;
}

TEST(SchedStage0AttributionTest,
     Stage0PredecessorStolenLuiAndFpFloatConvForwardKillPositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  // 1. Predecessor-stolen `lui` (`config/mips/mips.md:3208-3221` +
  //    `reorg.c:3508-3620` `fill_slots_from_thread`):
  //    Positive: all predecessors end with the same `lui` into `$a2`, `B3[0]`
  //    finishes the `ori`, and `B3[1]` does an RMW `and` into `$a2` -> attaches
  //    `(REG_DEAD (reg:SI 6 a2))` on `B3[1]`.
  //    Negative 1: one predecessor does not define `$a2` with `lui`,
  //    suppressing `(REG_DEAD (reg:SI 6 a2))` on `B3[1]`.
  //    Negative 2: two predecessors load differing `lui` constants (`0x0f0f0000`
  //    vs `0x12340000`), suppressing `(REG_DEAD (reg:SI 6 a2))` on `B3[1]`.
  {
    enum class LuiPredMode {
      kPositiveSameLui,
      kNegMissingLui,
      kNegDifferingLuiConst,
    };
    auto run_lui_case = [&](LuiPredMode mode) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kDbr;
      cfg.sideband.is_leaf_function = true;
      cfg.rpo_blocks.resize(4);

      auto& b0 = cfg.rpo_blocks[0];
      b0.id = 0;
      b0.successors = {1, 2};
      b0.AddPatternOnly(
          "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L2) (pc)))");

      auto& b1 = cfg.rpo_blocks[1];
      b1.id = 1;
      b1.predecessors = {0};
      b1.successors = {3};
      if (mode == LuiPredMode::kPositiveSameLui) {
        b1.AddPatternOnly(
            "(sequence[ (jump_insn (set (pc) (label_ref L3))) "
            "(insn (set (reg:SI 6 a2) (const_int 252641280))) ] )");
      } else if (mode == LuiPredMode::kNegDifferingLuiConst) {
        b1.AddPatternOnly(
            "(sequence[ (jump_insn (set (pc) (label_ref L3))) "
            "(insn (set (reg:SI 6 a2) (const_int 305397760))) ] )");
      } else {
        // Incoming ABI parameter `$a2` reaches `B3` untouched along `B1`
        // (not a predecessor-stolen `lui`).
        b1.AddPatternOnly("(set (pc) (label_ref L3))");
      }

      auto& b2 = cfg.rpo_blocks[2];
      b2.id = 2;
      b2.has_label = true;
      b2.predecessors = {0};
      b2.successors = {3};
      b2.AddPatternOnly("(set (reg:SI 6 a2) (const_int 252641280))");

      auto& b3 = cfg.rpo_blocks[3];
      b3.id = 3;
      b3.has_label = true;
      b3.predecessors = {1, 2};
      b3.AddPatternOnly("(set (reg:SI 6 a2) (ior:SI (reg:SI 6 a2) (const_int 3855)))");
      b3.AddPatternOnly("(set (reg:SI 6 a2) (and:SI (reg:SI 5 a1) (reg:SI 6 a2)))");
      b3.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (xor:SI (reg:SI 6 a2) (reg:SI 7 a3))) "
          "(expr_list:REG_DEAD (reg:SI 6 a2) (expr_list:REG_DEAD (reg:SI 7 a3) (nil)))");
      b3.AddPatternOnly("(use (reg/i:SI 2 v0))");
      b3.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
      for (auto& blk : cfg.rpo_blocks) blk.SyncRtlInsnsFromInstructions();

      const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
      NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
      return std::make_pair(cfg.rpo_blocks[3].instructions[0], cfg.rpo_blocks[3].instructions[1]);
    };

    const auto [pos_ori, pos_and] = run_lui_case(LuiPredMode::kPositiveSameLui);
    EXPECT_EQ(pos_ori.find("REG_DEAD (reg:SI 6 a2)"), std::string::npos) << pos_ori;
    EXPECT_NE(pos_and.find("REG_DEAD (reg:SI 6 a2)"), std::string::npos) << pos_and;

    const auto [neg_ori, neg_and] = run_lui_case(LuiPredMode::kNegMissingLui);
    EXPECT_EQ(neg_ori.find("REG_DEAD (reg:SI 6 a2)"), std::string::npos) << neg_ori;
    EXPECT_EQ(neg_and.find("REG_DEAD (reg:SI 6 a2)"), std::string::npos) << neg_and;

    // Differing predecessor `lui` constants (`0x12340000` vs `0x0f0f0000`) are
    // NOT a single `large_int` split, so `B3[0]` (`ior:SI`) is NOT suppressed
    // as a `large_int` second half and receives `(REG_DEAD (reg:SI 6 a2))`
    // (contrast with `pos_ori` above, which suppresses `REG_DEAD` on `ior:SI`).
    const auto [diff_ori, diff_and] = run_lui_case(LuiPredMode::kNegDifferingLuiConst);
    EXPECT_NE(diff_ori.find("REG_DEAD (reg:SI 6 a2)"), std::string::npos) << diff_ori;
    EXPECT_NE(diff_and.find("REG_DEAD (reg:SI 6 a2)"), std::string::npos) << diff_and;
  }

  // 2. `def_is_fp_conv_op` forward kill before clobbering `CALL_INSN`
  //    (`optabs.c:3408-3662`, `expr.c:547-879, 5134-5157, 5480-5491`,
  //    `flow.c:1606-1615`, `local-alloc.c:1200-1700, 1722`):
  //    Positive 1: `(set $f0 (float:DF $f0))` -> RMW `(set $f0 (mult:DF $f0 $f2))`
  //    -> pure non-copy consumer `(plus:DF $f12 $f0) (REG_DEAD $f0)` -> `call`
  //    attaches `(REG_DEAD (reg:DF 32 $f0))` on `mult:DF`.
  //    Positive 2: sibling FP conversion `(set $f0 (float_extend:DF $f0))`
  //    also attaches `(REG_DEAD (reg:DF 32 $f0))` on `mult:DF`.
  //    Negative 1: plain copy consumer `(set $f12 $f0) (REG_DEAD $f0)` does NOT.
  //    Negative 2: intervening second RMW on `$f0` before `call` does NOT.
  {
    enum class FloatConvMode {
      kPositiveFloat,
      kPositiveFloatExtend,
      kNegCopyOnlyConsumer,
      kNegInterveningRmw,
    };
    auto run_fp_case = [&](FloatConvMode mode) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kDbr;
      cfg.sideband.is_leaf_function = false;
      cfg.rpo_blocks.resize(1);
      auto& b0 = cfg.rpo_blocks[0];
      b0.id = 0;
      if (mode == FloatConvMode::kPositiveFloatExtend) {
        b0.AddPatternOnly("(set (reg:SF 32 $f0) (mem:SF (reg:SI 4 a0)))");
        b0.AddPatternOnly(
            "(set (reg:DF 32 $f0) (float_extend:DF (reg:SF 32 $f0))) "
            "(expr_list:REG_DEAD (reg:SF 32 $f0) (nil))");
      } else {
        b0.AddPatternOnly("(set (reg:SI 32 $f0) (reg:SI 4 a0))");
        b0.AddPatternOnly(
            "(set (reg:DF 32 $f0) (float:DF (reg:SI 32 $f0))) "
            "(expr_list:REG_DEAD (reg:SI 32 $f0) (nil))");
      }
      b0.AddPatternOnly("(set (reg:DF 32 $f0) (mult:DF (reg:DF 32 $f0) (reg:DF 34 $f2)))");
      if (mode == FloatConvMode::kNegInterveningRmw) {
        b0.AddPatternOnly("(set (reg:DF 32 $f0) (plus:DF (reg:DF 32 $f0) (reg:DF 36 $f4)))");
      }
      if (mode == FloatConvMode::kNegCopyOnlyConsumer) {
        b0.AddPatternOnly(
            "(set (reg:DF 44 $f12) (reg:DF 32 $f0)) (expr_list:REG_DEAD (reg:DF 32 $f0) (nil))");
      } else {
        b0.AddPatternOnly(
            "(set (reg:DF 44 $f12) (plus:DF (reg:DF 44 $f12) (reg:DF 32 $f0))) "
            "(expr_list:REG_DEAD (reg:DF 32 $f0) (nil))");
      }
      b0.AddPatternOnly(
          "(parallel[ (set (reg:DF 32 $f0) (call (mem:SI (symbol_ref:SI (\"sqrt\"))) "
          "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
      b0.AddPatternOnly("(use (reg/i:DF 32 $f0))");
      b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
      b0.SyncRtlInsnsFromInstructions();

      const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
      NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
      return cfg.rpo_blocks[0].instructions[2];
    };

    const std::string pos = run_fp_case(FloatConvMode::kPositiveFloat);
    EXPECT_NE(pos.find("REG_DEAD (reg:DF 32 $f0)"), std::string::npos) << pos;

    const std::string pos_ext = run_fp_case(FloatConvMode::kPositiveFloatExtend);
    EXPECT_NE(pos_ext.find("REG_DEAD (reg:DF 32 $f0)"), std::string::npos) << pos_ext;

    const std::string neg_copy = run_fp_case(FloatConvMode::kNegCopyOnlyConsumer);
    EXPECT_EQ(neg_copy.find("REG_DEAD (reg:DF 32 $f0)"), std::string::npos) << neg_copy;

    const std::string neg_rmw = run_fp_case(FloatConvMode::kNegInterveningRmw);
    EXPECT_EQ(neg_rmw.find("REG_DEAD (reg:DF 32 $f0)"), std::string::npos) << neg_rmw;
  }

  // 3. `def_is_cross_bank_mode_pun_copy` (`reload1.c:2928-2970` +
  //    `local-alloc.c:1200-1700, 1722`):
  //    Positive 1: call-used `v0` (`!is_callee_saved_hr`) receives cross-bank
  //    `(set (reg:SF 2 v0) (reg:SF 34 $f2))` -> mode-punned RMW
  //    `(set (reg:SI 2 v0) (xor:SI (reg:SI 2 v0) (reg:SI 4 a0)))` -> dying
  //    output-reload proven spill store `(set (mem:SI [sp+20]) (reg:SI 2 v0))`
  //    before a clobbering `call` attaches `(REG_DEAD (reg:SI 2 v0))` on `xor`.
  //    Positive 2: an unrelated interleaved insn between the mode-punned RMW
  //    and the dying proven spill store still attaches `(REG_DEAD (reg:SI 2 v0))`.
  //    Negative 1: callee-saved `s2` (`$18:$19`) cross-bank `(set (reg:DF 18 s2)
  //    (reg:DF 34 $f2))` -> in-place union RMW `(plus:DI (reg:DI 18 s2) ...)`
  //    living across a call MUST NOT attach `(REG_DEAD (reg:DI 18 s2))`.
  //    Negative 2: call-used `v0` cross-bank `SF->SI` union RMW without a
  //    dying proven spill store (`xor:SI` read back via `mtc1`) MUST NOT
  //    attach `(REG_DEAD (reg:SI 2 v0))`.
  //    Negative 3: call-used `t0` saved to a `caller_save_offsets` slot (saved
  //    before and restored into the same register `$t0` after the call) MUST
  //    NOT attach `(REG_DEAD (reg:SI 8 t0))`.
  {
    enum class ModePunMode {
      kPositiveCallUsedWithSpillStore,
      kPositiveInterleavedInsnBeforeSpillStore,
      kNegCalleeSavedUnionAcrossCall,
      kNegCallUsedUnionNoSpillStore,
      kNegCallerSaveSlotStore,
    };
    auto run_mode_pun_case = [&](ModePunMode mode) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kDbr;
      cfg.sideband.is_leaf_function = false;
      cfg.sideband.frame_size_bytes = 64;
      cfg.sideband.outgoing_args_size = 16;
      cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
      cfg.rpo_blocks.resize(1);
      auto& b0 = cfg.rpo_blocks[0];
      b0.id = 0;
      b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -64)))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 31 ra))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))) (reg:SI 30 fp))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))) (reg:SI 23 s7))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 22 s6))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 21 s5))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:SI 20 s4))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 19 s3))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:SI 18 s2))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 17 s1))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 16 s0))");
      size_t rmw_idx = 0;
      if (mode == ModePunMode::kNegCalleeSavedUnionAcrossCall) {
        b0.AddPatternOnly("(set (reg:DF 18 s2) (reg:DF 34 $f2))");
        rmw_idx = b0.instructions.size();
        b0.AddPatternOnly(
            "(parallel[ (set (reg:DI 18 s2) (plus:DI (reg:DI 18 s2) (reg:DI 6 a2))) "
            "(clobber (reg:SI 8 t0)) ] ) (expr_list:REG_DEAD (reg:DI 6 a2) "
            "(expr_list:REG_UNUSED (reg:SI 8 t0) (nil)))");
        b0.AddPatternOnly("(set (reg:DF 44 $f12) (reg:DF 18 s2))");
        b0.AddPatternOnly(
            "(parallel[ (set (reg:DF 32 $f0) (call (mem:SI (symbol_ref:SI (\"Mix\"))) "
            "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
        b0.AddPatternOnly(
            "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 32 $f0) (reg:DF 18 s2))) "
            "(expr_list:REG_DEAD (reg:DF 18 s2) (nil))");
        b0.AddPatternOnly("(use (reg/i:DF 32 $f0))");
      } else if (mode == ModePunMode::kNegCallerSaveSlotStore) {
        b0.AddPatternOnly("(set (reg:SF 8 t0) (reg:SF 34 $f2))");
        rmw_idx = b0.instructions.size();
        b0.AddPatternOnly("(set (reg:SI 8 t0) (xor:SI (reg:SI 8 t0) (reg:SI 4 a0)))");
        b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 8 t0))");
        b0.AddPatternOnly(
            "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Helper\"))) "
            "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
        b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
        b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 8 t0)))");
        b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
      } else {
        b0.AddPatternOnly("(set (reg:SF 2 v0) (reg:SF 34 $f2))");
        rmw_idx = b0.instructions.size();
        b0.AddPatternOnly("(set (reg:SI 2 v0) (xor:SI (reg:SI 2 v0) (reg:SI 4 a0)))");
        if (mode == ModePunMode::kPositiveInterleavedInsnBeforeSpillStore) {
          b0.AddPatternOnly("(set (reg:SI 9 t1) (const_int 7))");
        }
        if (mode == ModePunMode::kPositiveCallUsedWithSpillStore ||
            mode == ModePunMode::kPositiveInterleavedInsnBeforeSpillStore) {
          b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 2 v0))");
          b0.AddPatternOnly(
              "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Helper\"))) "
              "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
          b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
          b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 8 t0)))");
          b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
        } else {
          b0.AddPatternOnly("(set (reg/i:SF 32 $f0) (reg:SF 2 v0))");
          b0.AddPatternOnly("(use (reg/i:SF 32 $f0))");
        }
      }
      b0.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))))");
      b0.AddPatternOnly("(set (reg:SI 30 fp) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))))");
      b0.AddPatternOnly("(set (reg:SI 23 s7) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))))");
      b0.AddPatternOnly("(set (reg:SI 22 s6) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))))");
      b0.AddPatternOnly("(set (reg:SI 21 s5) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))");
      b0.AddPatternOnly("(set (reg:SI 20 s4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))))");
      b0.AddPatternOnly("(set (reg:SI 19 s3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
      b0.AddPatternOnly("(set (reg:SI 18 s2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))))");
      b0.AddPatternOnly("(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
      b0.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))");
      b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 64)))");
      b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
      b0.SyncRtlInsnsFromInstructions();

      const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
      NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
      return cfg.rpo_blocks[0].instructions[rmw_idx];
    };

    const std::string pos = run_mode_pun_case(ModePunMode::kPositiveCallUsedWithSpillStore);
    EXPECT_NE(pos.find("REG_DEAD (reg:SI 2 v0)"), std::string::npos) << pos;

    const std::string pos_interleaved =
        run_mode_pun_case(ModePunMode::kPositiveInterleavedInsnBeforeSpillStore);
    EXPECT_NE(pos_interleaved.find("REG_DEAD (reg:SI 2 v0)"), std::string::npos) << pos_interleaved;

    const std::string neg_cs = run_mode_pun_case(ModePunMode::kNegCalleeSavedUnionAcrossCall);
    EXPECT_EQ(neg_cs.find("REG_DEAD (reg:DI 18 s2)"), std::string::npos) << neg_cs;

    const std::string neg_no_spill = run_mode_pun_case(ModePunMode::kNegCallUsedUnionNoSpillStore);
    EXPECT_EQ(neg_no_spill.find("REG_DEAD (reg:SI 2 v0)"), std::string::npos) << neg_no_spill;

    const std::string neg_caller_save = run_mode_pun_case(ModePunMode::kNegCallerSaveSlotStore);
    EXPECT_EQ(neg_caller_save.find("REG_DEAD (reg:SI 8 t0)"), std::string::npos) << neg_caller_save;
  }
}

TEST(SchedStage0AttributionTest,
     CrossBlockSpilledBaseEquivAndChainedPureFallthroughPositiveAndNegative) {
  // Mirrors `local-alloc.c:990-1000` (`update_equiv_regs`),
  // `reload1.c:2309-2420` (`alter_reg`), and `jump.c:2371-2563`
  // (`do_cross_jump`):
  // 1. Positive: two predecessors `B1`/`B2` each compute `$v0` (`plus:SI`) and
  //    reload spilled base pointer `$a0` from proven spill slot `[sp+32]`, then
  //    join into pure-fallthrough store tail `B3` (`(set (mem:SI $a0) $v0)
  //    (REG_DEAD $v0)`) which falls through into `B4` -> both `B1` and `B2`
  //    attach `(REG_EQUIV (mem:SI (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32)))))`.
  // 2. Negative 1: when `B2` reloads `$a0` from a mismatched spill slot
  //    `[sp+36]`, `pb_store_mem != store_mem` blocks `REG_EQUIV` on both arms.
  // 3. Negative 2: when `$a0` is reloaded from a non-spilled address
  //    `(mem:SI (reg:SI 16 s0))`, `SubstituteSpilledBaseAcrossPredJoin` leaves
  //    `(mem:SI $a0)` un-substituted and blocks `REG_EQUIV`.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"}};
  enum class BaseMode {
    kPositiveSameSpillSlot,
    kNegMismatchedPredSpillSlot,
    kNegNonSpillBaseLoad,
  };
  auto run_case = [&](BaseMode mode) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = false;
    cfg.sideband.frame_size_bytes = 96;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.rpo_blocks.resize(5);

    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1, 2};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -96)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 92))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 88))) (reg:SI 30 fp))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 84))) (reg:SI 23 s7))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80))) (reg:SI 22 s6))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))) (reg:SI 21 s5))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))) (reg:SI 20 s4))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))) (reg:SI 19 s3))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))) (reg:SI 18 s2))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 17 s1))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 4 a0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 5 a1))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 6 a2))");
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 7 a3) (const_int 0)) (label_ref L2) (pc)))");

    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.predecessors = {0};
    b1.successors = {3};
    if (mode == BaseMode::kNegNonSpillBaseLoad) {
      b1.AddPatternOnly("(set (reg:SI 4 a0) (mem:SI (reg:SI 16 s0)))");
    } else {
      b1.AddPatternOnly("(set (reg:SI 4 a0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    }
    b1.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 16 s0) (const_int 11)))");
    b1.AddPatternOnly("(set (pc) (label_ref L3))");

    auto& b2 = cfg.rpo_blocks[2];
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0};
    b2.successors = {3};
    if (mode == BaseMode::kNegNonSpillBaseLoad) {
      b2.AddPatternOnly("(set (reg:SI 4 a0) (mem:SI (reg:SI 16 s0)))");
    } else if (mode == BaseMode::kNegMismatchedPredSpillSlot) {
      b2.AddPatternOnly("(set (reg:SI 4 a0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))");
    } else {
      b2.AddPatternOnly("(set (reg:SI 4 a0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    }
    b2.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 16 s0) (const_int 22)))");

    auto& b3 = cfg.rpo_blocks[3];
    b3.id = 3;
    b3.has_label = true;
    b3.predecessors = {1, 2};
    b3.successors = {4};
    b3.AddPatternOnly(
        "(set (mem:SI (reg:SI 4 a0)) (reg:SI 2 v0)) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))");

    auto& b4 = cfg.rpo_blocks[4];
    b4.id = 4;
    b4.has_label = true;
    b4.predecessors = {3};
    // Keep spill slots `[sp+36]` and `[sp+44]` live past `B3` so `B1[0]` and
    // `B2[0]` model non-dying spilled-base reload loads rather than dying
    // copies into an allocated cross-block register.
    b4.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    b4.AddPatternOnly("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))");
    b4.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (reg:SI 9 t1)))");
    b4.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 8 t0)))");
    b4.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 92))))");
    b4.AddPatternOnly("(set (reg:SI 30 fp) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 88))))");
    b4.AddPatternOnly("(set (reg:SI 23 s7) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 84))))");
    b4.AddPatternOnly("(set (reg:SI 22 s6) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80))))");
    b4.AddPatternOnly("(set (reg:SI 21 s5) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))))");
    b4.AddPatternOnly("(set (reg:SI 20 s4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))))");
    b4.AddPatternOnly("(set (reg:SI 19 s3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))))");
    b4.AddPatternOnly("(set (reg:SI 18 s2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))))");
    b4.AddPatternOnly("(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))))");
    b4.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))))");
    b4.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 96)))");
    b4.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b4.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    for (auto& blk : cfg.rpo_blocks) blk.SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    return std::make_pair(cfg.rpo_blocks[1].instructions[1], cfg.rpo_blocks[2].instructions[1]);
  };

  constexpr std::string_view kExpectedEquiv =
      "expr_list:REG_EQUIV (mem:SI (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))";
  const auto [pos_b1, pos_b2] = run_case(BaseMode::kPositiveSameSpillSlot);
  EXPECT_NE(pos_b1.find(kExpectedEquiv), std::string::npos) << pos_b1;
  EXPECT_NE(pos_b2.find(kExpectedEquiv), std::string::npos) << pos_b2;

  const auto [neg_mis_b1, neg_mis_b2] = run_case(BaseMode::kNegMismatchedPredSpillSlot);
  EXPECT_EQ(neg_mis_b1.find("REG_EQUIV"), std::string::npos) << neg_mis_b1;
  EXPECT_EQ(neg_mis_b2.find("REG_EQUIV"), std::string::npos) << neg_mis_b2;

  const auto [neg_ns_b1, neg_ns_b2] = run_case(BaseMode::kNegNonSpillBaseLoad);
  EXPECT_EQ(neg_ns_b1.find("(mem:SI (mem:SI"), std::string::npos) << neg_ns_b1;
  EXPECT_EQ(neg_ns_b2.find("(mem:SI (mem:SI"), std::string::npos) << neg_ns_b2;

  // 4. Positive 2-block chained pure-fallthrough store tail (`chained_tail_blocks.size() == 2`):
  //    `B2` and `B3` each start with `mult:SI $t1` (latency 10) ahead of
  //    `lw $a0, 36($sp)`, `addiu $v0`, and store tail `B4` (`sw $v0, 0($a0)`).
  //    With only `tail_len == 1` (`B4` alone), `$t1` has no consumer in
  //    `B2 + B4`, so backward `sched2` schedules `mult:SI` (priority 10) at
  //    the end AFTER `sw $v0` (making `B2 + B4` NOT `kSched2`-achievable).
  //    Adding chained pure-fallthrough join `B5` (with second pred `B0` and a
  //    consumer of `$t1`) blocks `mult:SI` behind `B5`, making `tail_len == 2`
  //    `kSched2`-achievable and attaching the nested spill-slot `REG_EQUIV`.
  //    Dropping `B5`'s second pred (so `chained_tail_blocks` stops at size 1)
  //    suppresses `REG_EQUIV`.
  {
    auto run_chained_tail = [&](bool enable_second_chain_block) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kDbr;
      cfg.sideband.is_leaf_function = false;
      cfg.sideband.frame_size_bytes = 96;
      cfg.sideband.outgoing_args_size = 16;
      cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
      cfg.rpo_blocks.resize(7);

      auto& b0 = cfg.rpo_blocks[0];
      b0.id = 0;
      b0.successors =
          enable_second_chain_block ? std::vector<size_t>{1, 5} : std::vector<size_t>{1, 6};
      b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -96)))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 92))) (reg:SI 31 ra))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 88))) (reg:SI 30 fp))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 84))) (reg:SI 23 s7))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80))) (reg:SI 22 s6))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))) (reg:SI 21 s5))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))) (reg:SI 20 s4))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))) (reg:SI 19 s3))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))) (reg:SI 18 s2))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 17 s1))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))) (reg:SI 16 s0))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 4 a0))");
      b0.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 5 a1))");
      b0.AddPatternOnly("(set (reg:SI 17 s1) (reg:SI 6 a2))");
      b0.AddPatternOnly("(set (reg:SI 9 t1) (const_int 0))");
      b0.AddPatternOnly(enable_second_chain_block
                            ? "(set (pc) (if_then_else (eq:SI (reg:SI 7 a3) (const_int 0)) "
                              "(label_ref L5) (pc)))"
                            : "(set (pc) (if_then_else (eq:SI (reg:SI 7 a3) (const_int 0)) "
                              "(label_ref L6) (pc)))");

      auto& b1 = cfg.rpo_blocks[1];
      b1.id = 1;
      b1.predecessors = {0};
      b1.successors = {2, 3};
      b1.AddPatternOnly(
          "(set (pc) (if_then_else (eq:SI (reg:SI 16 s0) (const_int 0)) (label_ref L3) (pc)))");

      auto& b2 = cfg.rpo_blocks[2];
      b2.id = 2;
      b2.predecessors = {1};
      b2.successors = {4};
      b2.AddPatternOnly(
          "(parallel[ (set (reg:SI 9 t1) (mult:SI (reg:SI 17 s1) (reg:SI 17 s1))) "
          "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) ] ) "
          "(expr_list:REG_UNUSED (reg:SI 64 hi) (expr_list:REG_UNUSED (reg:SI 65 lo) (nil)))");
      b2.AddPatternOnly("(set (reg:SI 4 a0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
      b2.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 16 s0) (const_int 11)))");
      b2.AddPatternOnly("(set (pc) (label_ref L4))");

      auto& b3 = cfg.rpo_blocks[3];
      b3.id = 3;
      b3.has_label = true;
      b3.predecessors = {1};
      b3.successors = {4};
      b3.AddPatternOnly(
          "(parallel[ (set (reg:SI 9 t1) (mult:SI (reg:SI 17 s1) (reg:SI 17 s1))) "
          "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) ] ) "
          "(expr_list:REG_UNUSED (reg:SI 64 hi) (expr_list:REG_UNUSED (reg:SI 65 lo) (nil)))");
      b3.AddPatternOnly("(set (reg:SI 4 a0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
      b3.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 16 s0) (const_int 22)))");

      auto& b4 = cfg.rpo_blocks[4];
      b4.id = 4;
      b4.has_label = true;
      b4.predecessors = {2, 3};
      b4.successors = {5};
      b4.AddPatternOnly(
          "(set (mem:SI (reg:SI 4 a0)) (reg:SI 2 v0)) "
          "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))");

      auto& b5 = cfg.rpo_blocks[5];
      b5.id = 5;
      b5.has_label = true;
      b5.predecessors =
          enable_second_chain_block ? std::vector<size_t>{0, 4} : std::vector<size_t>{4};
      b5.successors = {6};
      b5.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 9 t1) (const_int 1)))");
      b5.AddPatternOnly(
          "(set (mem:SI (plus:SI (reg:SI 17 s1) (const_int 4))) (reg:SI 9 t1)) "
          "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))");

      auto& b6 = cfg.rpo_blocks[6];
      b6.id = 6;
      b6.has_label = true;
      b6.predecessors =
          enable_second_chain_block ? std::vector<size_t>{5} : std::vector<size_t>{0, 5};
      b6.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 16 s0))");
      b6.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 92))))");
      b6.AddPatternOnly("(set (reg:SI 30 fp) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 88))))");
      b6.AddPatternOnly("(set (reg:SI 23 s7) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 84))))");
      b6.AddPatternOnly("(set (reg:SI 22 s6) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80))))");
      b6.AddPatternOnly("(set (reg:SI 21 s5) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))))");
      b6.AddPatternOnly("(set (reg:SI 20 s4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))))");
      b6.AddPatternOnly("(set (reg:SI 19 s3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))))");
      b6.AddPatternOnly("(set (reg:SI 18 s2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))))");
      b6.AddPatternOnly("(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))))");
      b6.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))))");
      b6.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 96)))");
      b6.AddPatternOnly("(use (reg/i:SI 2 v0))");
      b6.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
      for (auto& blk : cfg.rpo_blocks) blk.SyncRtlInsnsFromInstructions();

      const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
      NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
      return std::make_pair(cfg.rpo_blocks[2].instructions[2], cfg.rpo_blocks[3].instructions[2]);
    };

    const auto [chain2_b2, chain2_b3] = run_chained_tail(/*enable_second_chain_block=*/true);
    EXPECT_NE(chain2_b2.find(kExpectedEquiv), std::string::npos) << chain2_b2;
    EXPECT_NE(chain2_b3.find(kExpectedEquiv), std::string::npos) << chain2_b3;

    const auto [chain1_b2, chain1_b3] = run_chained_tail(/*enable_second_chain_block=*/false);
    EXPECT_EQ(chain1_b2.find("REG_EQUIV"), std::string::npos) << chain1_b2;
    EXPECT_EQ(chain1_b3.find("REG_EQUIV"), std::string::npos) << chain1_b3;
  }

  // 5. Negative: spill slot `[sp+36]` overwritten between the base reload in
  //    `B1` and the store in `B3` -> `SubstituteSpilledBaseInEquivMemNote`
  //    rejects nested spill-slot substitution (no `REG_EQUIV`).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = false;
    cfg.sideband.frame_size_bytes = 96;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.rpo_blocks.resize(5);

    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1, 2};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -96)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 92))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 88))) (reg:SI 30 fp))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 84))) (reg:SI 23 s7))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80))) (reg:SI 22 s6))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))) (reg:SI 21 s5))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))) (reg:SI 20 s4))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))) (reg:SI 19 s3))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))) (reg:SI 18 s2))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 17 s1))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 4 a0))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 6 a2))");
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 7 a3) (const_int 0)) (label_ref L2) (pc)))");

    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.predecessors = {0};
    b1.successors = {3};
    b1.AddPatternOnly("(set (reg:SI 4 a0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 5 a1))");
    b1.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 16 s0) (const_int 11)))");
    b1.AddPatternOnly("(set (pc) (label_ref L3))");

    auto& b2 = cfg.rpo_blocks[2];
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0};
    b2.successors = {3};
    b2.AddPatternOnly("(set (reg:SI 4 a0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    b2.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 16 s0) (const_int 22)))");

    auto& b3 = cfg.rpo_blocks[3];
    b3.id = 3;
    b3.has_label = true;
    b3.predecessors = {1, 2};
    b3.successors = {4};
    b3.AddPatternOnly(
        "(set (mem:SI (reg:SI 4 a0)) (reg:SI 2 v0)) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))");

    auto& b4 = cfg.rpo_blocks[4];
    b4.id = 4;
    b4.has_label = true;
    b4.predecessors = {3};
    b4.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 16 s0))");
    b4.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 92))))");
    b4.AddPatternOnly("(set (reg:SI 30 fp) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 88))))");
    b4.AddPatternOnly("(set (reg:SI 23 s7) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 84))))");
    b4.AddPatternOnly("(set (reg:SI 22 s6) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80))))");
    b4.AddPatternOnly("(set (reg:SI 21 s5) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))))");
    b4.AddPatternOnly("(set (reg:SI 20 s4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))))");
    b4.AddPatternOnly("(set (reg:SI 19 s3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))))");
    b4.AddPatternOnly("(set (reg:SI 18 s2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))))");
    b4.AddPatternOnly("(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))))");
    b4.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))))");
    b4.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 96)))");
    b4.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b4.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    for (auto& blk : cfg.rpo_blocks) blk.SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    const std::string& neg_overwritten = cfg.rpo_blocks[1].instructions[2];
    EXPECT_EQ(neg_overwritten.find("(mem:SI (mem:SI"), std::string::npos) << neg_overwritten;
  }

  // 6. Negative + paired positive control: annulled branch-likely (`in_struct`)
  //    delay-slot base reload on fallthrough edge `B2 -> B3` (with `B2 -> {3, 4}`
  //    and `B1 -> {3}` ending in non-stolen `(set $a0 [sp+36])`):
  //    - With `jump_insn/u` + `insn/s`, `SubstituteSpilledBaseAcrossPredJoin`
  //      skips `B2`'s annulled slot on fallthrough `B2 -> B3`, so `B1[0]` gets
  //      NO nested spill-slot `REG_EQUIV`.
  //    - Paired positive control with non-`/u`/non-`/s` executes `B2`'s slot on
  //      `B2 -> B3`, so `B1[0]` receives `kExpectedEquiv`.
  {
    auto run_annulled_pred_join_case = [&](bool test_annulled_slot) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kDbr;
      cfg.sideband.is_leaf_function = false;
      cfg.sideband.frame_size_bytes = 96;
      cfg.sideband.outgoing_args_size = 16;
      cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
      cfg.rpo_blocks.resize(5);

      auto& b0 = cfg.rpo_blocks[0];
      b0.id = 0;
      b0.successors = {1, 2};
      b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -96)))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 92))) (reg:SI 31 ra))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 88))) (reg:SI 30 fp))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 84))) (reg:SI 23 s7))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80))) (reg:SI 22 s6))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))) (reg:SI 21 s5))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))) (reg:SI 20 s4))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))) (reg:SI 19 s3))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))) (reg:SI 18 s2))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 17 s1))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))) (reg:SI 16 s0))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 4 a0))");
      b0.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 6 a2))");
      b0.AddPatternOnly(
          "(set (pc) (if_then_else (eq:SI (reg:SI 7 a3) (const_int 0)) (label_ref L2) (pc)))");

      auto& b1 = cfg.rpo_blocks[1];
      b1.id = 1;
      b1.predecessors = {0};
      b1.successors = {3};
      b1.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 16 s0) (const_int 11)))");
      b1.AddPatternOnly(
          "(sequence[ (jump_insn (set (pc) (label_ref L3))) "
          "(insn (set (reg:SI 4 a0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))) ] )");

      auto& b2 = cfg.rpo_blocks[2];
      b2.id = 2;
      b2.has_label = true;
      b2.predecessors = {0};
      b2.successors = {3, 4};
      b2.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 16 s0) (const_int 22)))");
      if (test_annulled_slot) {
        b2.AddPatternOnly(
            "(sequence[ (jump_insn/u (set (pc) (if_then_else (eq:SI (reg:SI 7 a3) (const_int 0)) "
            "(label_ref L4) (pc)))) (insn/s (set (reg:SI 4 a0) (mem:SI (plus:SI (reg:SI 29 sp) "
            "(const_int 36))))) ] )");
      } else {
        b2.AddPatternOnly(
            "(sequence[ (jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 7 a3) (const_int 0)) "
            "(label_ref L4) (pc)))) (insn (set (reg:SI 4 a0) (mem:SI (plus:SI (reg:SI 29 sp) "
            "(const_int 36))))) ] )");
      }

      auto& b3 = cfg.rpo_blocks[3];
      b3.id = 3;
      b3.has_label = true;
      b3.predecessors = {1, 2};
      b3.successors = {4};
      b3.AddPatternOnly(
          "(set (mem:SI (reg:SI 4 a0)) (reg:SI 2 v0)) "
          "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))");
      b3.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 16 s0) (const_int 1)))");
      b3.AddPatternOnly("(set (reg:SI 10 t2) (plus:SI (reg:SI 16 s0) (const_int 2)))");
      b3.AddPatternOnly("(set (pc) (label_ref L4))");

      auto& b4 = cfg.rpo_blocks[4];
      b4.id = 4;
      b4.has_label = true;
      b4.predecessors = {2, 3};
      b4.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 16 s0))");
      b4.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 92))))");
      b4.AddPatternOnly("(set (reg:SI 30 fp) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 88))))");
      b4.AddPatternOnly("(set (reg:SI 23 s7) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 84))))");
      b4.AddPatternOnly("(set (reg:SI 22 s6) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80))))");
      b4.AddPatternOnly("(set (reg:SI 21 s5) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))))");
      b4.AddPatternOnly("(set (reg:SI 20 s4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))))");
      b4.AddPatternOnly("(set (reg:SI 19 s3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))))");
      b4.AddPatternOnly("(set (reg:SI 18 s2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))))");
      b4.AddPatternOnly("(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))))");
      b4.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))))");
      b4.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 96)))");
      b4.AddPatternOnly("(use (reg/i:SI 2 v0))");
      b4.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
      for (auto& blk : cfg.rpo_blocks) blk.SyncRtlInsnsFromInstructions();

      const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
      NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
      return cfg.rpo_blocks[1].instructions[0];
    };

    const std::string pos_non_annulled = run_annulled_pred_join_case(/*test_annulled_slot=*/false);
    EXPECT_NE(pos_non_annulled.find(kExpectedEquiv), std::string::npos) << pos_non_annulled;

    const std::string neg_annulled = run_annulled_pred_join_case(/*test_annulled_slot=*/true);
    EXPECT_EQ(neg_annulled.find("(mem:SI (mem:SI"), std::string::npos) << neg_annulled;
  }
}

TEST(SchedStage0AttributionTest,
     RepickUnobservableDiShiftClobbersSunkConsumerDefsPositiveAndNegative) {
  // Mirrors `config/mips/mips.md:3756-3770, 3983-3996, 4208-4222`,
  // `local-alloc.c:1400, 2119-2129, 2158-2182`, and `sched.c:2385-2429`:
  // 1. Positive: unobservable `ashiftrt:DI` with `(clobber (reg:SI 6 a2))`
  //    whose destination `$4:$5` dies at `minus:DI` carrying observable
  //    `(clobber (reg:SI 8 t0))` while both `$6` and `$7` are free across
  //    `[s..k]` and defined after `k` (`mflo $6`, `sign_extend:DI $6:$7`)
  //    repicks the unobservable clobber and `REG_UNUSED` note to `(reg:SI 8 t0)`.
  // 2. Negative 1: when consumer `minus:DI` has observable clobber `<= scr`
  //    (`(clobber (reg:SI 6 a2))`), the clobber stays `(reg:SI 6 a2)`.
  // 3. Negative 2: when `$6` is NOT redefined after `minus:DI`, the clobber
  //    stays `(reg:SI 6 a2)`.
  // 4. Negative 3: when `dst` (`$4:$5`) remains live after `minus:DI`, the
  //    clobber stays `(reg:SI 6 a2)`.
  // 5. Negative 4: at `-O1` (`!RunsSched2()`), sunk-def inference is disabled
  //    and the clobber stays `(reg:SI 6 a2)`.
  // 6. Negative 5: when the post-`k` def of `$6` is data-dependent on `k`'s
  //    output (`v0`), `sched2` could not have sunk it from before `k`, so the
  //    clobber stays `(reg:SI 6 a2)`.
  // 7. Negative 6: when `$6` is only defined in a trailing `JUMP_INSN`
  //    `SEQUENCE` delay slot after `k`, `BuildStage0ForwardExecOrder` stops at
  //    the jump head before the slot, so the clobber stays `(reg:SI 6 a2)`.
  // 8. Negative 7: an epilogue callee-saved restore `(set $s0 [sp+16])` after
  //    `k` is excluded from `later_defs_after_k`, so a shift clobber on `$s0`
  //    stays `(reg:SI 16 s0)`.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"}};
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips1", "-funsigned-char", "-Wa,-O2"}};
  enum class DiShiftMode {
    kPositive,
    kNegLowerObsClobber,
    kNegNoSunkDefAfterConsumer,
    kNegDstLiveAfterConsumer,
    kNegO1NoSched2,
    kNegDataDependentAfterConsumer,
    kNegJumpDelaySlotAfterConsumer,
  };
  auto run_case = [&](DiShiftMode mode) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = true;
    cfg.rpo_blocks.resize(mode == DiShiftMode::kNegJumpDelaySlotAfterConsumer ? 2 : 1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 4 a0) (ashiftrt:DI (reg:DI 18 s2) (const_int 35))) "
        "(clobber (reg:SI 6 a2)) ] ) (expr_list:REG_UNUSED (reg:SI 6 a2) (nil))");
    const std::string obs_clobber =
        (mode == DiShiftMode::kNegLowerObsClobber) ? "(reg:SI 6 a2)" : "(reg:SI 8 t0)";
    b0.AddPatternOnly(
        absl::StrCat("(parallel[ (set (reg:DI 2 v0) (minus:DI (reg:DI 2 v0) (reg:DI 4 a0))) "
                     "(clobber ",
                     obs_clobber, ") ] ) (expr_list:REG_UNUSED ", obs_clobber, " (nil))"));
    if (mode == DiShiftMode::kNegDataDependentAfterConsumer) {
      b0.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 2 v0) (const_int 1)))");
      b0.AddPatternOnly("(set (reg:SI 7 a3) (plus:SI (reg:SI 6 a2) (const_int 2)))");
      b0.AddPatternOnly("(set (reg:SI 2 v0) (xor:SI (reg:SI 2 v0) (reg:SI 7 a3)))");
    } else if (mode == DiShiftMode::kNegJumpDelaySlotAfterConsumer) {
      b0.successors = {1};
      b0.AddPatternOnly(
          "(sequence[ (jump_insn (set (pc) (label_ref L1))) "
          "(insn (set (reg:SI 6 a2) (reg:SI 65 lo))) ] )");
      auto& b1 = cfg.rpo_blocks[1];
      b1.id = 1;
      b1.has_label = true;
      b1.predecessors = {0};
      b1.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 6 a2)))");
      b1.AddPatternOnly("(use (reg/i:DI 2 v0))");
      b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    } else if (mode != DiShiftMode::kNegNoSunkDefAfterConsumer) {
      b0.AddPatternOnly("(set (reg:SI 6 a2) (reg:SI 65 lo))");
      b0.AddPatternOnly("(set (reg:SI 7 a3) (reg:SI 6 a2))");
      b0.AddPatternOnly("(set (reg:SI 6 a2) (ashiftrt:SI (reg:SI 6 a2) (const_int 31)))");
      b0.AddPatternOnly(
          "(parallel[ (set (reg:DI 2 v0) (plus:DI (reg:DI 2 v0) (reg:DI 6 a2))) "
          "(clobber (reg:SI 9 t1)) ] ) (expr_list:REG_DEAD (reg:DI 6 a2) "
          "(expr_list:REG_UNUSED (reg:SI 9 t1) (nil)))");
    }
    if (mode == DiShiftMode::kNegDstLiveAfterConsumer) {
      b0.AddPatternOnly(
          "(parallel[ (set (reg:DI 2 v0) (plus:DI (reg:DI 2 v0) (reg:DI 4 a0))) "
          "(clobber (reg:SI 9 t1)) ] ) (expr_list:REG_DEAD (reg:DI 4 a0) "
          "(expr_list:REG_UNUSED (reg:SI 9 t1) (nil)))");
    }
    if (mode != DiShiftMode::kNegJumpDelaySlotAfterConsumer) {
      b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
      b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    }
    for (auto& blk : cfg.rpo_blocks) blk.SyncRtlInsnsFromInstructions();

    const CompilationProfile& prof = (mode == DiShiftMode::kNegO1NoSched2) ? o1_prof : o2_prof;
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[0].instructions[0];
  };

  const std::string pos = run_case(DiShiftMode::kPositive);
  EXPECT_NE(pos.find("(clobber (reg:SI 8 t0))"), std::string::npos) << pos;
  EXPECT_NE(pos.find("REG_UNUSED (reg:SI 8 t0)"), std::string::npos) << pos;

  const std::string neg_obs = run_case(DiShiftMode::kNegLowerObsClobber);
  EXPECT_NE(neg_obs.find("(clobber (reg:SI 6 a2))"), std::string::npos) << neg_obs;

  const std::string neg_no_def = run_case(DiShiftMode::kNegNoSunkDefAfterConsumer);
  EXPECT_NE(neg_no_def.find("(clobber (reg:SI 6 a2))"), std::string::npos) << neg_no_def;

  const std::string neg_live = run_case(DiShiftMode::kNegDstLiveAfterConsumer);
  EXPECT_NE(neg_live.find("(clobber (reg:SI 6 a2))"), std::string::npos) << neg_live;

  const std::string neg_o1 = run_case(DiShiftMode::kNegO1NoSched2);
  EXPECT_NE(neg_o1.find("(clobber (reg:SI 6 a2))"), std::string::npos) << neg_o1;

  const std::string neg_dep = run_case(DiShiftMode::kNegDataDependentAfterConsumer);
  EXPECT_NE(neg_dep.find("(clobber (reg:SI 6 a2))"), std::string::npos) << neg_dep;

  const std::string neg_slot = run_case(DiShiftMode::kNegJumpDelaySlotAfterConsumer);
  EXPECT_NE(neg_slot.find("(clobber (reg:SI 6 a2))"), std::string::npos) << neg_slot;

  // Negative 7: epilogue callee-saved restore of `$16` (`s0`) after `k` is not
  // a sunk def, so unobservable shift clobber `(clobber (reg:SI 16 s0))` stays
  // on `$16`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.saved_gpr_regnos = {16, 17};
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 17 s1))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 16 s0))");
    const size_t shift_idx = b0.instructions.size();
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 4 a0) (ashiftrt:DI (reg:DI 18 s2) (const_int 35))) "
        "(clobber (reg:SI 16 s0)) ] ) (expr_list:REG_UNUSED (reg:SI 16 s0) (nil))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 2 v0) (minus:DI (reg:DI 2 v0) (reg:DI 4 a0))) "
        "(clobber (reg:SI 17 s1)) ] ) (expr_list:REG_UNUSED (reg:SI 17 s1) (nil))");
    b0.AddPatternOnly("(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 32)))");
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    EXPECT_NE(cfg.rpo_blocks[0].instructions[shift_idx].find("(clobber (reg:SI 16 s0))"),
              std::string::npos)
        << cfg.rpo_blocks[0].instructions[shift_idx];
  }

  // Negative 8: when `obs_c` (`$8 t0`) is in `pure_spill_gpr_mask` (a reload
  // spill reg), `obs_c > scr` proves nothing about `$6` being busy during
  // `local_alloc`, so `(clobber (reg:SI 6 a2))` must stay `$6`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.is_leaf_function = false;
    cfg.sideband.frame_size_bytes = 80;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -80)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))) (reg:SI 31 ra))");
    // Prove `$8:$9` as a spill pair in `pure_spill_gpr_mask` (`sp+24`).
    b0.AddPatternOnly("(set (reg:DI 8 t0) (plus:DI (reg:DI 18 s2) (reg:DI 20 s4)))");
    b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:DI 8 t0))");
    b0.AddPatternOnly("(set (reg:DI 2 v0) (xor:DI (reg:DI 2 v0) (reg:DI 8 t0)))");
    const size_t shift_idx = b0.instructions.size();
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 4 a0) (ashiftrt:DI (reg:DI 18 s2) (const_int 35))) "
        "(clobber (reg:SI 6 a2)) ] ) (expr_list:REG_UNUSED (reg:SI 6 a2) (nil))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 2 v0) (minus:DI (reg:DI 2 v0) (reg:DI 4 a0))) "
        "(clobber (reg:SI 8 t0)) ] ) (expr_list:REG_UNUSED (reg:SI 8 t0) (nil))");
    b0.AddPatternOnly("(set (reg:SI 6 a2) (reg:SI 65 lo))");
    b0.AddPatternOnly("(set (reg:SI 7 a3) (reg:SI 6 a2))");
    b0.AddPatternOnly("(set (reg:SI 6 a2) (ashiftrt:SI (reg:SI 6 a2) (const_int 31)))");
    b0.AddPatternOnly("(set (reg:DI 2 v0) (xor:DI (reg:DI 2 v0) (reg:DI 6 a2)))");
    b0.AddPatternOnly("(set (reg:DI 8 t0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))))");
    b0.AddPatternOnly("(set (reg/i:DI 2 v0) (xor:DI (reg:DI 2 v0) (reg:DI 8 t0)))");
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))))");
    b0.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))))");
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 80)))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    EXPECT_NE(cfg.rpo_blocks[0].instructions[shift_idx].find("(clobber (reg:SI 6 a2))"),
              std::string::npos)
        << cfg.rpo_blocks[0].instructions[shift_idx];
  }

  // Negative 9: post-`k` def of `$6` depends on an instruction strictly between
  // `s` and `k` (defining `$10`), so it could only have lived between `s` and
  // `k` (NOT above `s`), and `(clobber (reg:SI 6 a2))` must stay `$6`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = true;
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 4 a0) (ashiftrt:DI (reg:DI 18 s2) (const_int 35))) "
        "(clobber (reg:SI 6 a2)) ] ) (expr_list:REG_UNUSED (reg:SI 6 a2) (nil))");
    b0.AddPatternOnly("(set (reg:SI 10 t2) (plus:SI (reg:SI 18 s2) (const_int 5)))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 2 v0) (minus:DI (reg:DI 2 v0) (reg:DI 4 a0))) "
        "(clobber (reg:SI 8 t0)) ] ) (expr_list:REG_UNUSED (reg:SI 8 t0) (nil))");
    b0.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 10 t2) (const_int 1)))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (xor:SI (reg:SI 2 v0) (reg:SI 6 a2)))");
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    EXPECT_NE(cfg.rpo_blocks[0].instructions[0].find("(clobber (reg:SI 6 a2))"), std::string::npos)
        << cfg.rpo_blocks[0].instructions[0];
  }

  // Negative 10: post-`k` def of `$6` is dead immediately after `j` (unused
  // scratch clobber, never live past `j`), so `(clobber (reg:SI 6 a2))` stays `$6`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = true;
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 4 a0) (ashiftrt:DI (reg:DI 18 s2) (const_int 35))) "
        "(clobber (reg:SI 6 a2)) ] ) (expr_list:REG_UNUSED (reg:SI 6 a2) (nil))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 2 v0) (minus:DI (reg:DI 2 v0) (reg:DI 4 a0))) "
        "(clobber (reg:SI 8 t0)) ] ) (expr_list:REG_UNUSED (reg:SI 8 t0) (nil))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 10 t2) (plus:DI (reg:DI 18 s2) (reg:DI 20 s4))) "
        "(clobber (reg:SI 6 a2)) ] ) (expr_list:REG_UNUSED (reg:SI 6 a2) (nil))");
    b0.AddPatternOnly("(set (reg/i:DI 2 v0) (xor:DI (reg:DI 2 v0) (reg:DI 10 t2)))");
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    EXPECT_NE(cfg.rpo_blocks[0].instructions[0].find("(clobber (reg:SI 6 a2))"), std::string::npos)
        << cfg.rpo_blocks[0].instructions[0];
  }
}

TEST(SchedStage0AttributionTest, SingleBlockSiVoidConstDoubleRegEquivPositiveAndNegative) {
  // Mirrors `cse.c:6923-6934`, `local-alloc.c:1031-1032, 1058-1064`, and
  // `expmed.c:2556-2593`: at `-O1+` under `!gp64`, a single-block `SImode`
  // `VOIDmode` negative `const_double` load (`int_val < 0 && int_val_high == 0`)
  // dying with explicit `REG_DEAD` on its consumer receives `REG_EQUIV`.
  const CompilationProfile o2_mips2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  const CompilationProfile o2_mips3{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips3", "-mcpu=r4000", "-Wa,-g"}};
  auto run_case = [&](const CompilationProfile& prof, std::string_view cd_expr,
                      bool with_reg_dead) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = true;
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly(absl::StrCat("(set (reg:SI 8 t0) ", cd_expr, ")"));
    std::string umul =
        "(parallel[ (set (reg:SI 64 hi) (truncate:SI (lshiftrt:DI "
        "(mult:DI (zero_extend:DI (reg:SI 4 a0)) (zero_extend:DI (reg:SI 8 t0))) "
        "(const_int 32)))) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] )";
    if (with_reg_dead) {
      absl::StrAppend(&umul, " (expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    }
    b0.AddPatternOnly(umul);
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 64 hi))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[0].instructions[0];
  };

  // Positive: `!gp64`, `int_val < 0`, `int_val_high == 0`, explicit `REG_DEAD`.
  {
    const std::string pos =
        run_case(o2_mips2, "(const_double (cc0) -858993459 0)", /*with_reg_dead=*/true);
    EXPECT_NE(pos.find("REG_EQUIV (const_double (cc0) -858993459 0)"), std::string::npos) << pos;
  }

  // Negative 1: `int_val_high != 0` does NOT receive `REG_EQUIV`.
  {
    const std::string neg_hi =
        run_case(o2_mips2, "(const_double (cc0) -858993459 1)", /*with_reg_dead=*/true);
    EXPECT_EQ(neg_hi.find("REG_EQUIV"), std::string::npos) << neg_hi;
  }

  // Negative 2: `-mips3` (`gp64 == true`) does NOT receive `REG_EQUIV`.
  {
    const std::string neg_gp64 =
        run_case(o2_mips3, "(const_double (cc0) -858993459 0)", /*with_reg_dead=*/true);
    EXPECT_EQ(neg_gp64.find("REG_EQUIV"), std::string::npos) << neg_gp64;
  }

  // Negative 3: missing explicit `REG_DEAD` (reload rematerialization) suppresses
  // `REG_EQUIV` when the consumer note is absent. Note: Stage 0's own dead-note
  // synthesizer adds `REG_DEAD` for plain defs, so test with a frame-step
  // consumer (`(use (reg:SI 8 t0))`) that cannot carry a pre-reload `REG_EQUIV`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = true;
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 8 t0) (const_double (cc0) -858993459 0))");
    b0.AddPatternOnly("(use (reg:SI 8 t0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_mips2);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_mips2, /*strip_jump2_consumed_deaths=*/false);
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[0].find("REG_EQUIV"), std::string::npos)
        << cfg.rpo_blocks[0].instructions[0];
  }
}

TEST(SchedStage0AttributionTest, ReconcileUnobservableDiShiftClobberRoundRobinPositiveAndNegative) {
  // Mirrors `reload1.c:5181-5215` (`allocate_reload_reg` strict 2-reg
  // round-robin) and `reload1.c:6254-6262`: with a unique 2-reg `DImode` spill
  // pair `($8, $9)` carrying observable single-reg clobbers, an unobservable
  // `DI`-shift clobber `(amt & 32) != 0` between fixed anchors `{8, ?, 8}` is
  // reconciled to `$9`, while conflicting parity `{8, ?, 9}` or >2 pure spill
  // GPRs leaves it untouched.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  enum class RrVariant {
    kPositive,
    kNegConflictingParity,
    kNegExtraSpillGpr,
    kNegParallelDiTouchFlushes,
    kNegUnmodeledConstReloadFlushes,
    kNegBranchDelaySlotAnchorIgnored,
  };
  auto run_case = [&](RrVariant variant) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.is_leaf_function = false;
    cfg.sideband.frame_size_bytes = 80;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.rpo_blocks.resize(variant == RrVariant::kNegBranchDelaySlotAnchorIgnored ? 2 : 1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -80)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))) (reg:SI 31 ra))");
    // Establish `($8, $9)` as the unique `DImode` spill pair via a `DI` spill
    // store on `sp+24` immediately followed by a consumer reading `$8:$9` so
    // `store_kills_r == false`.
    b0.AddPatternOnly("(set (reg:DI 2 v0) (reg:DI 4 a0))");
    b0.AddPatternOnly("(set (reg:DI 6 a2) (reg:DI 20 s4))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 8 t0) (plus:DI (reg:DI 20 s4) (reg:DI 18 s2))) "
        "(clobber (reg:SI 10 t2)) ] )");
    b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:DI 8 t0))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 2 v0) (plus:DI (reg:DI 2 v0) (reg:DI 8 t0))) "
        "(clobber (reg:SI 11 t3)) ] )");
    if (variant == RrVariant::kNegExtraSpillGpr) {
      // Establish a third pure spill GPR `$14` on `sp+32` so
      // `pure_spill_gpr_mask != pair_mask`.
      b0.AddPatternOnly("(set (reg:SI 14 t6) (plus:SI (reg:SI 4 a0) (const_int 3)))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:SI 14 t6))");
      b0.AddPatternOnly("(set (reg:SI 2 v0) (xor:SI (reg:SI 2 v0) (reg:SI 14 t6)))");
    }
    if (variant != RrVariant::kNegBranchDelaySlotAnchorIgnored) {
      // Anchor 0: observable `adddi3` clobber on `$8`.
      b0.AddPatternOnly(
          "(parallel[ (set (reg:DI 2 v0) (plus:DI (reg:DI 2 v0) (reg:DI 6 a2))) "
          "(clobber (reg:SI 8 t0)) ] ) (expr_list:REG_UNUSED (reg:SI 8 t0) (nil))");
    }
    if (variant == RrVariant::kNegParallelDiTouchFlushes) {
      // Intervening `PARALLEL` `DImode` arithmetic writing `(reg:DI 8 t0)`
      // must flush the round-robin segment so Anchor 0 and Anchor 2 cannot
      // bridge across it.
      b0.AddPatternOnly(
          "(parallel[ (set (reg:DI 8 t0) (plus:DI (reg:DI 2 v0) (reg:DI 6 a2))) "
          "(clobber (reg:SI 10 t2)) ] ) (expr_list:REG_UNUSED (reg:SI 10 t2) (nil))");
      b0.AddPatternOnly("(set (reg:DI 2 v0) (xor:DI (reg:DI 2 v0) (reg:DI 8 t0)))");
    } else if (variant == RrVariant::kNegUnmodeledConstReloadFlushes) {
      // Intervening unmodeled constant reload onto `$8` must flush the segment.
      b0.AddPatternOnly("(set (reg:SI 8 t0) (const_int 123))");
      b0.AddPatternOnly("(set (reg:SI 2 v0) (xor:SI (reg:SI 2 v0) (reg:SI 8 t0)))");
    }
    // Unobservable `DI`-shift (`amt = 35`, `(35 & 32) != 0`) currently on `$8`.
    const size_t shift_idx = b0.instructions.size();
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 12 t4) (ashiftrt:DI (reg:DI 2 v0) (const_int 35))) "
        "(clobber (reg:SI 8 t0)) ] ) (expr_list:REG_UNUSED (reg:SI 8 t0) (nil))");
    if (variant == RrVariant::kNegBranchDelaySlotAnchorIgnored) {
      // Only observable anchor on `$8` is inside a trailing branch delay slot,
      // which `BuildStage0ForwardExecOrder` visits AFTER the jump head and skips.
      b0.successors = {1};
      b0.AddPatternOnly(
          "(sequence[ (jump_insn (set (pc) (label_ref L1))) "
          "(insn (parallel[ (set (reg:DI 4 a0) (plus:DI (reg:DI 4 a0) (reg:DI 6 a2))) "
          "(clobber (reg:SI 8 t0)) ] )) ] )");
      auto& b1 = cfg.rpo_blocks[1];
      b1.id = 1;
      b1.has_label = true;
      b1.predecessors = {0};
      b1.AddPatternOnly("(set (reg:DI 8 t0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))))");
      b1.AddPatternOnly("(set (reg:DI 2 v0) (xor:DI (reg:DI 2 v0) (reg:DI 12 t4)))");
      b1.AddPatternOnly("(set (reg:DI 2 v0) (xor:DI (reg:DI 2 v0) (reg:DI 4 a0)))");
      b1.AddPatternOnly("(set (reg/i:DI 2 v0) (xor:DI (reg:DI 2 v0) (reg:DI 8 t0)))");
      b1.AddPatternOnly("(use (reg/i:DI 2 v0))");
      b1.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))))");
      b1.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))))");
      b1.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 80)))");
      b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    } else {
      // Anchor 2: observable `adddi3` clobber on `$8` (or `$9` for conflicting
      // parity) operating on `$4:$5`. Omitted for the flush negative tests so
      // Anchor 0 (`$8`) alone would flip `{8, ?}` to `$9` unless the
      // intervening unmodeled touch flushes the segment.
      if (variant != RrVariant::kNegParallelDiTouchFlushes &&
          variant != RrVariant::kNegUnmodeledConstReloadFlushes) {
        const std::string anc2_reg =
            (variant == RrVariant::kNegConflictingParity) ? "(reg:SI 9 t1)" : "(reg:SI 8 t0)";
        b0.AddPatternOnly(
            absl::StrCat("(parallel[ (set (reg:DI 4 a0) (plus:DI (reg:DI 4 a0) (reg:DI 6 a2))) "
                         "(clobber ",
                         anc2_reg, ") ] ) (expr_list:REG_UNUSED ", anc2_reg, " (nil))"));
      }
      b0.AddPatternOnly("(set (reg:DI 8 t0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))))");
      b0.AddPatternOnly("(set (reg:DI 2 v0) (xor:DI (reg:DI 2 v0) (reg:DI 12 t4)))");
      b0.AddPatternOnly("(set (reg:DI 2 v0) (xor:DI (reg:DI 2 v0) (reg:DI 4 a0)))");
      b0.AddPatternOnly("(set (reg/i:DI 2 v0) (xor:DI (reg:DI 2 v0) (reg:DI 8 t0)))");
      if (variant == RrVariant::kNegExtraSpillGpr) {
        b0.AddPatternOnly("(set (reg:SI 14 t6) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))))");
        b0.AddPatternOnly("(set (reg:SI 2 v0) (xor:SI (reg:SI 2 v0) (reg:SI 14 t6)))");
      }
      b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
      b0.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))))");
      b0.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))))");
      b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 80)))");
      b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    }
    for (auto& blk : cfg.rpo_blocks) blk.SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[0].instructions[shift_idx];
  };

  // Positive: unique parity `{8, ?, 8}` flips unobservable shift clobber to `$9`.
  {
    const std::string pos = run_case(RrVariant::kPositive);
    EXPECT_NE(pos.find("(clobber (reg:SI 9 t1))"), std::string::npos) << pos;
    EXPECT_NE(pos.find("REG_UNUSED (reg:SI 9 t1)"), std::string::npos) << pos;
  }

  // Negative 1: conflicting anchor parity `{8, ?, 9}` leaves shift clobber on `$8`.
  {
    const std::string neg_parity = run_case(RrVariant::kNegConflictingParity);
    EXPECT_NE(neg_parity.find("(clobber (reg:SI 8 t0))"), std::string::npos) << neg_parity;
  }

  // Negative 2: extra pure spill GPR `$14` (`pure_spill_gpr_mask != pair_mask`)
  // leaves shift clobber on `$8`.
  {
    const std::string neg_extra = run_case(RrVariant::kNegExtraSpillGpr);
    EXPECT_NE(neg_extra.find("(clobber (reg:SI 8 t0))"), std::string::npos) << neg_extra;
  }

  // Negative 3: intervening `PARALLEL` `DImode` arithmetic writing `(reg:DI 8 t0)`
  // flushes the segment so Anchor 0 (`$8`) alone cannot flip `{8, ?}` to `$9`.
  {
    const std::string neg_par_di = run_case(RrVariant::kNegParallelDiTouchFlushes);
    EXPECT_NE(neg_par_di.find("(clobber (reg:SI 8 t0))"), std::string::npos) << neg_par_di;
  }

  // Negative 4: intervening unmodeled constant reload `(set (reg:SI 8 t0) (const_int 123))`
  // flushes the segment so Anchor 0 (`$8`) alone cannot flip `{8, ?}` to `$9`.
  {
    const std::string neg_const = run_case(RrVariant::kNegUnmodeledConstReloadFlushes);
    EXPECT_NE(neg_const.find("(clobber (reg:SI 8 t0))"), std::string::npos) << neg_const;
  }

  // Negative 5: observable anchor in a trailing branch delay slot is skipped
  // by `BuildStage0ForwardExecOrder`, leaving the shift clobber on `$8`.
  {
    const std::string neg_slot = run_case(RrVariant::kNegBranchDelaySlotAnchorIgnored);
    EXPECT_NE(neg_slot.find("(clobber (reg:SI 8 t0))"), std::string::npos) << neg_slot;
  }
}

TEST(SchedStage0AttributionTest,
     PureReaderChoicesSelectConsumerLatestSiblingLoadAndRetainPlainRegDead) {
  // Mirrors `toplev.c:3028-3054`, `local-alloc.c:575-600, 1039-1056`, and
  // `sched.c:2385-2429`: when `Phase::kSched1` already hoisted a `(REG_DEAD $15)`
  // sibling load (`lw`/`lhu $6, 8($15)`) ahead of an earlier load pair's consumer
  // (`xor $3, $3, $4`), neither `lw`/`lhu $3, 0($15)` nor `lw`/`lhu $4, 4($15)`
  // carries `(REG_EQUIV (mem ...))`. After `Phase::kSched2` hoists `$6` into
  // an early load stall above `$3`, `$4`, and `sw $2, 12($15)` (even across `> 8`
  // intervening instructions and subword `zero_extend` loads), moving
  // `(REG_DEAD $15)` onto `sw $2, 12($15)`, `ApplyStage2PureReaderChoices` ranks
  // `$6` (`best_cons_j`, latest downstream consumer) and retains the plain
  // `hoist_consumers_for_equiv = false` `REG_DEAD`-only transfer without
  // fabricating `REG_EQUIV` on `$3` or `$4` (positive). When a dependent
  // mid-block reader of `$15` sits after `$6`, dominance pruning forbids
  // transferring `(REG_DEAD $15)` onto `$6` (negative).
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  for (bool subword_and_long_span : {false, true}) {
    const std::string load6_pat =
        subword_and_long_span
            ? "(set (reg:SI 6 a2) (zero_extend:SI (mem:HI (plus:SI (reg:SI 15 t7) (const_int 8)))))"
            : "(set (reg:SI 6 a2) (mem:SI (plus:SI (reg:SI 15 t7) (const_int 8))))";
    const std::string load3_pat =
        subword_and_long_span ? "(set (reg:SI 3 v1) (zero_extend:SI (mem:HI (reg:SI 15 t7))))"
                              : "(set (reg:SI 3 v1) (mem:SI (reg:SI 15 t7)))";
    const std::string load4_pat =
        subword_and_long_span
            ? "(set (reg:SI 4 a0) (zero_extend:SI (mem:HI (plus:SI (reg:SI 15 t7) (const_int 4)))))"
            : "(set (reg:SI 4 a0) (mem:SI (plus:SI (reg:SI 15 t7) (const_int 4))))";

    auto build_post_sched2_cfg = [&](bool add_dependent_mid_reader) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kJump2;
      cfg.sideband.is_leaf_function = true;
      RtlBasicBlock b0;
      b0.id = 0;
      b0.AddPatternOnly(
          "(set (reg:SI 15 t7) (plus:SI (reg:SI 7 a3) (const_int 16))) "
          "(expr_list:REG_DEAD (reg:SI 7 a3) (nil))");
      b0.AddPatternOnly(
          "(set (reg:SI 2 v0) (mem:SI (reg:SI 5 a1))) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
      b0.AddPatternOnly(load6_pat);
      if (add_dependent_mid_reader) {
        b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 6 a2) (reg:SI 15 t7)))");
      }
      if (subword_and_long_span) {
        for (int step = 1; step <= 5; ++step) {
          b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int " +
                            std::to_string(step) + ")))");
        }
      }
      b0.AddPatternOnly(
          "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1))) "
          "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
      b0.AddPatternOnly(
          "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 4 a0))) "
          "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
      b0.AddPatternOnly(load3_pat);
      b0.AddPatternOnly(load4_pat);
      b0.AddPatternOnly(
          "(set (mem:SI (plus:SI (reg:SI 15 t7) (const_int 12))) (reg:SI 2 v0)) "
          "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 15 t7) (nil)))");
      b0.AddPatternOnly(
          "(set (reg:SI 3 v1) (xor:SI (reg:SI 3 v1) (reg:SI 4 a0))) "
          "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
      if (add_dependent_mid_reader) {
        b0.AddPatternOnly(
            "(set (reg:SI 3 v1) (xor:SI (reg:SI 3 v1) (reg:SI 8 t0))) "
            "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
      }
      b0.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 3 v1) (reg:SI 6 a2))) "
          "(expr_list:REG_DEAD (reg:SI 3 v1) (expr_list:REG_DEAD (reg:SI 6 a2) (nil)))");
      b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
      b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
      b0.SyncRtlInsnsFromInstructions();
      cfg.rpo_blocks = {std::move(b0)};
      return cfg;
    };

    auto has_plain_load6_dead_without_load34_equiv = [&](const RtlBasicBlock& blk) {
      bool load6_has_dead15 = false;
      bool load34_has_equiv = false;
      bool sw12_has_dead15 = false;
      for (const std::string& insn : blk.instructions) {
        if (insn.find(load6_pat) != std::string::npos) {
          if (insn.find("REG_DEAD (reg:SI 15 t7)") != std::string::npos) load6_has_dead15 = true;
        }
        if (insn.find(load3_pat) != std::string::npos ||
            insn.find(load4_pat) != std::string::npos) {
          if (insn.find("REG_EQUIV") != std::string::npos) load34_has_equiv = true;
        }
        if (insn.find("(set (mem:SI (plus:SI (reg:SI 15 t7) (const_int 12))) (reg:SI 2 v0))") !=
            std::string::npos) {
          if (insn.find("REG_DEAD (reg:SI 15 t7)") != std::string::npos) sw12_has_dead15 = true;
        }
      }
      return load6_has_dead15 && !load34_has_equiv && !sw12_has_dead15;
    };

    // Positive: Stage 2 pure-reader choices include the plain `(REG_DEAD $15)`
    // transfer back to `load6_pat` with zero fabricated `REG_EQUIV` notes on
    // `load3_pat` / `load4_pat`.
    {
      const RtlControlFlowGraph post = build_post_sched2_cfg(/*add_dependent_mid_reader=*/false);
      ASSERT_FALSE(has_plain_load6_dead_without_load34_equiv(post.rpo_blocks[0]))
          << post.FormatSummary();
      RtlControlFlowGraph alt0 = post;
      std::vector<ChoicePoint> choices;
      ApplyStage2PureReaderChoices(&alt0, o2_prof, {}, &choices);
      ASSERT_EQ(choices.size(), 1u);
      bool found_plain_transfer = false;
      for (size_t alt = 0; alt < choices[0].num_alternatives; ++alt) {
        RtlControlFlowGraph cand = post;
        StageAssignments asgn;
        asgn[choices[0].choice_id] = alt;
        ApplyStage2PureReaderChoices(&cand, o2_prof, asgn, nullptr);
        if (has_plain_load6_dead_without_load34_equiv(cand.rpo_blocks[0])) {
          found_plain_transfer = true;
          break;
        }
      }
      EXPECT_TRUE(found_plain_transfer) << post.FormatSummary();
    }

    // Negative: when `add $8, $6, $15` depends on `load6_pat` and reads `$15`,
    // no alternative transfers `(REG_DEAD $15)` onto `load6_pat`.
    {
      const RtlControlFlowGraph post = build_post_sched2_cfg(/*add_dependent_mid_reader=*/true);
      RtlControlFlowGraph alt0 = post;
      std::vector<ChoicePoint> choices;
      ApplyStage2PureReaderChoices(&alt0, o2_prof, {}, &choices);
      const size_t num_alts = choices.empty() ? 1 : choices[0].num_alternatives;
      for (size_t alt = 0; alt < num_alts; ++alt) {
        RtlControlFlowGraph cand = post;
        StageAssignments asgn;
        if (!choices.empty()) asgn[choices[0].choice_id] = alt;
        ApplyStage2PureReaderChoices(&cand, o2_prof, asgn, nullptr);
        bool saw_lw6 = false;
        for (const std::string& insn : cand.rpo_blocks[0].instructions) {
          if (insn.find(load6_pat) != std::string::npos) {
            saw_lw6 = true;
            EXPECT_EQ(insn.find("REG_DEAD (reg:SI 15 t7)"), std::string::npos) << insn;
          }
        }
        EXPECT_TRUE(saw_lw6) << cand.FormatSummary();
      }
    }
  }
}

TEST(SchedStage0AttributionTest,
     SubwordExtendRmwDeadBeforeOutgoingStackArgAndLoopCycleSpillSymbolRefDeadNotes) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  // Part 1 (`mips.md:2340-2359` `extendhisi2` + `calls.c:1141, 2005-2025,
  // 3076-3088`): both 2-step `sll $2, $4, 16 ; sra $2, $2, 16` and in-place
  // 3-step `addiu $2, $4, 1 ; sll $2, $2, 16 ; sra $2, $2, 16`
  // (`p_is_sign_ext_ashift`) feeding outgoing stack-arg store `sw $2, 16($sp)`
  // before `CALL_INSN` preserve `(REG_DEAD (reg:SI 2 v0))` on the `sra` RMW
  // step (positives); a plain `SImode` ALU `addiu $2, $2, 7` RMW before
  // `sw $2, 16($sp)` + `CALL_INSN` does not synthesize `(REG_DEAD $2)` on
  // `addiu` (negative).
  auto run_outgoing_rmw = [&](int mode_kind) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 48;
    cfg.sideband.outgoing_args_size = 24;
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (const_int 48)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 31 ra))");
    size_t target_idx = 3;
    if (mode_kind == 0) {
      b0.AddPatternOnly(
          "(set (reg:SI 2 v0) (ashift:SI (subreg:SI (reg:HI 4 a0) 0) (const_int 16)))");
      b0.AddPatternOnly("(set (reg:SI 2 v0) (ashiftrt:SI (reg:SI 2 v0) (const_int 16)))");
    } else if (mode_kind == 1) {
      b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
      b0.AddPatternOnly("(set (reg:SI 2 v0) (ashift:SI (reg:SI 2 v0) (const_int 16)))");
      b0.AddPatternOnly("(set (reg:SI 2 v0) (ashiftrt:SI (reg:SI 2 v0) (const_int 16)))");
      target_idx = 4;
    } else {
      b0.AddPatternOnly("(set (reg:SI 2 v0) (reg:SI 4 a0))");
      b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 7)))");
    }
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 2 v0))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee_fn\"))) "
        "(const_int 24))) (clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))");
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 48)))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[0].instructions[target_idx];
  };
  EXPECT_NE(run_outgoing_rmw(/*mode_kind=*/0).find("REG_DEAD (reg:SI 2 v0)"), std::string::npos);
  EXPECT_NE(run_outgoing_rmw(/*mode_kind=*/1).find("REG_DEAD (reg:SI 2 v0)"), std::string::npos);
  EXPECT_EQ(run_outgoing_rmw(/*mode_kind=*/2).find("REG_DEAD (reg:SI 2 v0)"), std::string::npos);

  // Part 2 (`reload1.c:566-573, 5589-5595` + `sched.c:2808-2928`): inside a
  // loop-cycle block (`B1 -> B1`), a `symbol_ref` reload at index `0` into a
  // proven spill GPR `$11` (`func_spill_regs`, spilled/reloaded via `[sp+20]`)
  // has `(REG_DEAD (reg:SI 11 t3))` stripped from its sole consumer at index
  // `1` under `RunsSched2()` (positive); with the exact same `B1` instructions
  // (`$11` neither live-in nor live-out of `B1`), `(REG_DEAD (reg:SI 11 t3))`
  // is preserved both when (a) `B1` is acyclic (`vis[1] == false`) and when
  // (b) `B1` is cyclic (`B1 -> B1`) while `B0` branches `{1, 3}` with a
  // non-spill `(set (reg:SI 11 t3) (reg:SI 5 a1))` live across `B0 -> B3`
  // (`last_def_is_eff_spill_load == false`) (negatives).
  auto run_loop_sym = [&](bool b1_is_cyclic, bool b0_nonspill_live_to_b3) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.rpo_blocks.resize(b0_nonspill_live_to_b3 ? 4 : 3);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors =
        b0_nonspill_live_to_b3 ? std::vector<size_t>{1, 3} : std::vector<size_t>{1};
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -64)))");
    const std::vector<std::pair<int, int>> saved_regs = {
        {31, 60}, {30, 56}, {23, 52}, {22, 48}, {21, 44},
        {20, 40}, {19, 36}, {18, 32}, {17, 28}, {16, 24},
    };
    for (const auto& [regno, off] : saved_regs) {
      cfg.rpo_blocks[0].AddPatternOnly(absl::StrCat(
          "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int ", off, "))) (reg:SI ", regno, "))"));
    }
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 4 a0))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 16 s0) (const_int 0))");
    if (b0_nonspill_live_to_b3) {
      cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 11 t3) (reg:SI 5 a1))");
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L3) (pc)))");
    }
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].has_label = b1_is_cyclic;
    cfg.rpo_blocks[1].predecessors =
        b1_is_cyclic ? std::vector<size_t>{0, 1} : std::vector<size_t>{0};
    cfg.rpo_blocks[1].successors =
        b1_is_cyclic ? std::vector<size_t>{1, 2} : std::vector<size_t>{2};
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 11 t3) (symbol_ref:SI (\"kDispatchTbl\")))");
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 11 t3))) "
        "(expr_list:REG_DEAD (reg:SI 11 t3) (nil))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (const_int 1)))");
    if (b1_is_cyclic) {
      cfg.rpo_blocks[1].AddPatternOnly(
          "(set (pc) (if_then_else (ne:SI (reg:SI 16 s0) (const_int 4)) (label_ref L1) (pc)))");
    }
    cfg.rpo_blocks[1].SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = b0_nonspill_live_to_b3;
    cfg.rpo_blocks[2].predecessors =
        b0_nonspill_live_to_b3 ? std::vector<size_t>{1, 3} : std::vector<size_t>{1};
    cfg.rpo_blocks[2].AddPatternOnly(
        "(set (reg:SI 11 t3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    cfg.rpo_blocks[2].AddPatternOnly(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 11 t3))) "
        "(expr_list:REG_DEAD (reg:SI 11 t3) (nil))");
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
    for (const auto& [regno, off] : saved_regs) {
      cfg.rpo_blocks[2].AddPatternOnly(absl::StrCat(
          "(set (reg:SI ", regno, ") (mem:SI (plus:SI (reg:SI 29 sp) (const_int ", off, "))))"));
    }
    cfg.rpo_blocks[2].AddPatternOnly(
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 64)))");
    cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    cfg.rpo_blocks[2].SyncRtlInsnsFromInstructions();

    if (b0_nonspill_live_to_b3) {
      cfg.rpo_blocks[3].id = 3;
      cfg.rpo_blocks[3].has_label = true;
      cfg.rpo_blocks[3].predecessors = {0};
      cfg.rpo_blocks[3].successors = {2};
      cfg.rpo_blocks[3].AddPatternOnly(
          "(set (reg:SI 2 v0) (plus:SI (reg:SI 11 t3) (const_int 1)))");
      cfg.rpo_blocks[3].AddPatternOnly("(set (pc) (label_ref L2))");
      cfg.rpo_blocks[3].SyncRtlInsnsFromInstructions();
    }

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    EXPECT_EQ((df.live_in[1] | df.live_out[1]) & (HardRegMask{1} << 11), 0u);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[1].instructions[1];
  };
  EXPECT_EQ(run_loop_sym(/*b1_is_cyclic=*/true, /*b0_nonspill_live_to_b3=*/false)
                .find("REG_DEAD (reg:SI 11 t3)"),
            std::string::npos);
  EXPECT_NE(run_loop_sym(/*b1_is_cyclic=*/false, /*b0_nonspill_live_to_b3=*/false)
                .find("REG_DEAD (reg:SI 11 t3)"),
            std::string::npos);
  EXPECT_NE(run_loop_sym(/*b1_is_cyclic=*/true, /*b0_nonspill_live_to_b3=*/true)
                .find("REG_DEAD (reg:SI 11 t3)"),
            std::string::npos);
}

TEST(SchedStage0AttributionTest,
     StripProvenSpillConstDeadNotesRequireFreeLowerFprPositiveAndNegative) {
  // Mirrors `reload1.c:3445-3508, 5641-6130` + `local-alloc.c:2103-2182`:
  // a function-wide proven FP spill reg `$f14` (`46`) never live across any
  // non-entry block boundary holding a note-less `const_double` read-and-dead
  // consumer chain in a call-free segment where a strictly lower caller-saved
  // FPR (`32..51`) is untouched is a reload rematerialization without
  // `REG_DEAD` (positive). Preserves `REG_DEAD` both when all lower caller-saved
  // FPR pairs (`$f0..$f12`) are busy across the segment and when `$f14` is live
  // across a block boundary (negatives).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  const std::vector<std::pair<int, int>> saved_fprs = {
      {52, 80}, {54, 88}, {56, 96}, {58, 104}, {60, 112}, {62, 120},
  };
  auto run_case = [&](bool busy_lower_fprs, bool f14_live_across_boundary) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 128;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.saved_gpr_regnos = {31};
    cfg.sideband.saved_fpr_regnos = {52, 54, 56, 58, 60, 62};
    cfg.rpo_blocks.resize(f14_live_across_boundary ? 3 : 2);

    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -128)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))) (reg:SI 31 ra))");
    for (const auto& [regno, off] : saved_fprs) {
      b0.AddPatternOnly(absl::StrCat("(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int ", off,
                                     "))) (reg:DF ", regno, "))"));
    }
    // Prove `[sp+24]` as a reload spill slot and `$f14` (`46`) as a function-wide spill reg.
    b0.AddPatternOnly("(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:DF 44 $f12))");
    b0.AddPatternOnly("(set (reg:DF 46 $f14) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24))))");
    b0.AddPatternOnly(
        "(set (reg:DF 52 $f20) (plus:DF (reg:DF 46 $f14) (reg:DF 46 $f14))) "
        "(expr_list:REG_DEAD (reg:DF 46 $f14) (nil))");
    b0.SyncRtlInsnsFromInstructions();

    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    if (f14_live_across_boundary) {
      b1.successors = {2};
    }
    if (busy_lower_fprs) {
      for (int r : {32, 34, 36, 38, 40, 42, 44}) {
        b1.AddPatternOnly(
            absl::StrCat("(set (reg:DF ", r, ") (plus:DF (reg:DF ", r, ") (reg:DF 52 $f20)))"));
      }
    }
    const size_t cons_idx = b1.instructions.size() + 1;
    b1.AddPatternOnly("(set (reg:DF 46 $f14) (const_double:DF (cc0) 0 1072693248))");
    b1.AddPatternOnly(
        "(set (reg:DF 52 $f20) (plus:DF (reg:DF 52 $f20) (reg:DF 46 $f14))) "
        "(expr_list:REG_DEAD (reg:DF 46 $f14) (nil))");
    if (busy_lower_fprs) {
      for (int r : {32, 34, 36, 38, 40, 42, 44}) {
        b1.AddPatternOnly(
            absl::StrCat("(set (reg:DF 52 $f20) (plus:DF (reg:DF 52 $f20) (reg:DF ", r, ")))"));
      }
    }
    auto add_epilogue = [&](RtlBasicBlock& blk) {
      for (const auto& [regno, off] : saved_fprs) {
        blk.AddPatternOnly(absl::StrCat(
            "(set (reg:DF ", regno, ") (mem:DF (plus:SI (reg:SI 29 sp) (const_int ", off, "))))"));
      }
      blk.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))))");
      blk.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 128)))");
      blk.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
      blk.SyncRtlInsnsFromInstructions();
    };
    if (f14_live_across_boundary) {
      b1.AddPatternOnly("(set (reg:DF 46 $f14) (reg:DF 52 $f20))");
      b1.SyncRtlInsnsFromInstructions();
      auto& b2 = cfg.rpo_blocks[2];
      b2.id = 2;
      b2.has_label = true;
      b2.predecessors = {1};
      b2.AddPatternOnly("(set (reg/i:DF 32 $f0) (reg:DF 46 $f14))");
      b2.AddPatternOnly("(use (reg/i:DF 32 $f0))");
      add_epilogue(b2);
    } else {
      b1.AddPatternOnly("(set (reg/i:DF 32 $f0) (reg:DF 52 $f20))");
      b1.AddPatternOnly("(use (reg/i:DF 32 $f0))");
      add_epilogue(b1);
    }

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[1].instructions[cons_idx];
  };

  EXPECT_EQ(run_case(/*busy_lower_fprs=*/false, /*f14_live_across_boundary=*/false)
                .find("REG_DEAD (reg:DF 46 $f14)"),
            std::string::npos);
  EXPECT_NE(run_case(/*busy_lower_fprs=*/true, /*f14_live_across_boundary=*/false)
                .find("REG_DEAD (reg:DF 46 $f14)"),
            std::string::npos);
  EXPECT_NE(run_case(/*busy_lower_fprs=*/false, /*f14_live_across_boundary=*/true)
                .find("REG_DEAD (reg:DF 46 $f14)"),
            std::string::npos);
}

TEST(SchedStage0AttributionTest,
     NormalizeStage0SpillAndCallerSaveNotesLiveOutDirectSpillLoadPositiveAndNegative) {
  // Mirrors `reload1.c:1968-1988, 3965-3971` + `flow.c:2506-2515`: a direct
  // load `(set (reg:SF 40 $f8) (mem:SF (+ sp 24)))` of a dying spilled pseudo
  // into a live-out allocated register entering a labeled successor attaches
  // `(REG_DEAD (mem:SF (+ sp 24)))` directly on the load (positive). When the
  // slot is still read in the successor OR when the successor is unlabeled
  // (fallthrough where an inherited reload scratch could survive), no
  // `REG_DEAD` is attached on the load (negatives).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  const std::vector<std::pair<int, int>> saved_fprs = {
      {52, 80}, {54, 88}, {56, 96}, {58, 104}, {60, 112}, {62, 120},
  };
  auto run_case = [&](bool slot_live_in_b1, bool b1_has_label) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 128;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.saved_gpr_regnos = {31};
    cfg.sideband.saved_fpr_regnos = {52, 54, 56, 58, 60, 62};
    cfg.rpo_blocks.resize(2);

    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -128)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))) (reg:SI 31 ra))");
    for (const auto& [regno, off] : saved_fprs) {
      b0.AddPatternOnly(absl::StrCat("(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int ", off,
                                     "))) (reg:DF ", regno, "))"));
    }
    b0.AddPatternOnly("(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:DF 44 $f12))");
    const size_t load_idx = b0.instructions.size();
    b0.AddPatternOnly("(set (reg:DF 40 $f8) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24))))");
    b0.SyncRtlInsnsFromInstructions();

    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = b1_has_label;
    b1.predecessors = {0};
    if (slot_live_in_b1) {
      b1.AddPatternOnly("(set (reg:DF 34 $f2) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24))))");
      b1.AddPatternOnly("(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 40 $f8) (reg:DF 34 $f2)))");
    } else {
      b1.AddPatternOnly("(set (reg/i:DF 32 $f0) (reg:DF 40 $f8))");
    }
    b1.AddPatternOnly("(use (reg/i:DF 32 $f0))");
    for (const auto& [regno, off] : saved_fprs) {
      b1.AddPatternOnly(absl::StrCat("(set (reg:DF ", regno,
                                     ") (mem:DF (plus:SI (reg:SI 29 sp) (const_int ", off, "))))"));
    }
    b1.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))))");
    b1.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 128)))");
    b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b1.SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[0].instructions[load_idx];
  };

  EXPECT_NE(run_case(/*slot_live_in_b1=*/false, /*b1_has_label=*/true)
                .find("REG_DEAD (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24)))"),
            std::string::npos);
  EXPECT_EQ(run_case(/*slot_live_in_b1=*/true, /*b1_has_label=*/true).find("REG_DEAD"),
            std::string::npos);
  EXPECT_EQ(run_case(/*slot_live_in_b1=*/false, /*b1_has_label=*/false).find("REG_DEAD"),
            std::string::npos);

  // Multi-predecessor join (`jump.c:2371-2534` + `reload1.c:5641-6486`):
  // - Positive (same-offset cross-jumped spill reload): both `B1` and `B2`
  //   reload `$f8` from `[sp+24]` into labeled join `B3` where `$f8` dies ->
  //   `IsCrossJumpSplitSpillReloadIntoSucc` suppresses direct `(REG_DEAD [sp+24])`
  //   on both loads so `B3`'s merged consumer carries `(REG_DEAD [sp+24])`.
  // - Negative (distinct-offset allocated cross-block reg): `B1` loads `[sp+24]`
  //   and `B2` loads `[sp+32]` into `$f8` -> `IsCrossJumpSplitSpillReloadIntoSucc`
  //   returns false and each arm preserves its own direct `(REG_DEAD [sp+off])`.
  auto run_diamond_case = [&](bool same_spill_slot) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 128;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.saved_gpr_regnos = {31};
    cfg.sideband.saved_fpr_regnos = {52, 54, 56, 58, 60, 62};
    cfg.rpo_blocks.resize(4);

    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1, 2};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -128)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))) (reg:SI 31 ra))");
    for (const auto& [regno, off] : saved_fprs) {
      b0.AddPatternOnly(absl::StrCat("(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int ", off,
                                     "))) (reg:DF ", regno, "))"));
    }
    b0.AddPatternOnly("(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:DF 44 $f12))");
    if (!same_spill_slot) {
      b0.AddPatternOnly("(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:DF 48 $f16))");
    }
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L2) (pc)))");
    b0.SyncRtlInsnsFromInstructions();

    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.predecessors = {0};
    b1.successors = {3};
    b1.AddPatternOnly("(set (reg:DF 40 $f8) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24))))");
    b1.AddPatternOnly("(set (pc) (label_ref L3))");
    b1.SyncRtlInsnsFromInstructions();

    auto& b2 = cfg.rpo_blocks[2];
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0};
    b2.successors = {3};
    b2.AddPatternOnly(
        same_spill_slot ? "(set (reg:DF 40 $f8) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24))))"
                        : "(set (reg:DF 40 $f8) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 32))))");
    b2.SyncRtlInsnsFromInstructions();

    auto& b3 = cfg.rpo_blocks[3];
    b3.id = 3;
    b3.has_label = true;
    b3.predecessors = {1, 2};
    b3.AddPatternOnly(
        "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 40 $f8) (reg:DF 44 $f12))) "
        "(expr_list:REG_DEAD (reg:DF 40 $f8) (nil))");
    b3.AddPatternOnly("(use (reg/i:DF 32 $f0))");
    for (const auto& [regno, off] : saved_fprs) {
      b3.AddPatternOnly(absl::StrCat("(set (reg:DF ", regno,
                                     ") (mem:DF (plus:SI (reg:SI 29 sp) (const_int ", off, "))))"));
    }
    b3.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))))");
    b3.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 128)))");
    b3.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b3.SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    return std::tuple<std::string, std::string, std::string>(cfg.rpo_blocks[1].instructions[0],
                                                             cfg.rpo_blocks[2].instructions[0],
                                                             cfg.rpo_blocks[3].instructions[0]);
  };

  {
    const auto [b1_ld, b2_ld, b3_use] = run_diamond_case(/*same_spill_slot=*/true);
    EXPECT_EQ(b1_ld.find("REG_DEAD"), std::string::npos) << b1_ld;
    EXPECT_EQ(b2_ld.find("REG_DEAD"), std::string::npos) << b2_ld;
    EXPECT_NE(b3_use.find("REG_DEAD (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24)))"),
              std::string::npos)
        << b3_use;
  }
  {
    const auto [b1_ld, b2_ld, b3_use] = run_diamond_case(/*same_spill_slot=*/false);
    EXPECT_NE(b1_ld.find("REG_DEAD (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24)))"),
              std::string::npos)
        << b1_ld;
    EXPECT_NE(b2_ld.find("REG_DEAD (mem:DF (plus:SI (reg:SI 29 sp) (const_int 32)))"),
              std::string::npos)
        << b2_ld;
    EXPECT_EQ(b3_use.find("REG_DEAD (mem:DF"), std::string::npos) << b3_use;
  }
}

TEST(SchedStage0AttributionTest,
     NormalizeCrossBlockFallthroughFprInputReloadNotesInPlaceOrderPositiveAndNegative) {
  // Mirrors `reload1.c:5641-6486` + `flow.c:2504-2532` + `sched.c:2840-2890`:
  // when a cross-bank GPR-to-FPR input reload `(set (reg:SF 48 $f16) (reg:SF 16 s0))
  // (REG_DEAD s0)` in `B0` is consumed in `B0` and falls through past a
  // conditional branch to unlabeled `B1` whose consumer carries
  // `(REG_DEAD $f2)(REG_DEAD $f16)`, `NormalizeCrossBlockFallthroughFprInputReloadNotes`
  // replaces `(REG_DEAD $f16)` IN PLACE with `(REG_DEAD s0)` (preserving note
  // order `(REG_DEAD $f2)(REG_DEAD s0)`) (positive). When `B1` has a label,
  // cross-block fallthrough transfer does not fire (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-O2"}};
  auto run_case = [&](bool b1_has_label) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = true;
    cfg.rpo_blocks.resize(3);

    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1, 2};
    b0.AddPatternOnly(
        "(set (reg:SF 48 $f16) (reg:SF 16 s0)) (expr_list:REG_DEAD (reg:SF 16 s0) (nil))");
    b0.AddPatternOnly("(set (reg:SF 36 $f4) (plus:SF (reg:SF 36 $f4) (reg:SF 48 $f16)))");
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L2) (pc)))");
    b0.SyncRtlInsnsFromInstructions();

    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = b1_has_label;
    b1.predecessors = {0};
    b1.AddPatternOnly(
        "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 34 $f2) (reg:SF 48 $f16))) "
        "(expr_list:REG_DEAD (reg:SF 34 $f2) (expr_list:REG_DEAD (reg:SF 48 $f16) (nil)))");
    b1.AddPatternOnly("(use (reg/i:SF 32 $f0))");
    b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b1.SyncRtlInsnsFromInstructions();

    auto& b2 = cfg.rpo_blocks[2];
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0};
    b2.AddPatternOnly("(set (reg/i:SF 32 $f0) (reg:SF 36 $f4))");
    b2.AddPatternOnly("(use (reg/i:SF 32 $f0))");
    b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b2.SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    return std::make_pair(cfg.rpo_blocks[0].instructions[0], cfg.rpo_blocks[1].instructions[0]);
  };

  // Positive: `REG_DEAD $f16` at note index 1 is replaced in place by `REG_DEAD s0`,
  // keeping `REG_DEAD $f2` before `REG_DEAD s0`.
  {
    const auto [b0_i0, b1_i0] = run_case(/*b1_has_label=*/false);
    EXPECT_EQ(b0_i0.find("REG_DEAD"), std::string::npos) << b0_i0;
    const size_t pos_f2 = b1_i0.find("REG_DEAD (reg:SF 34 $f2)");
    const size_t pos_s0 = b1_i0.find("REG_DEAD (reg:SF 16 s0)");
    ASSERT_NE(pos_f2, std::string::npos) << b1_i0;
    ASSERT_NE(pos_s0, std::string::npos) << b1_i0;
    EXPECT_LT(pos_f2, pos_s0) << b1_i0;
    EXPECT_EQ(b1_i0.find("REG_DEAD (reg:SF 48 $f16)"), std::string::npos) << b1_i0;
  }
  // Negative: labeled `B1` blocks unlabeled-fallthrough transfer.
  {
    const auto [b0_i0, b1_i0] = run_case(/*b1_has_label=*/true);
    EXPECT_NE(b0_i0.find("REG_DEAD (reg:SF 16 s0)"), std::string::npos) << b0_i0;
    EXPECT_NE(b1_i0.find("REG_DEAD (reg:SF 48 $f16)"), std::string::npos) << b1_i0;
  }
}

TEST(SchedStage0AttributionTest, SynthesizeStage0CrossBlockConstDoubleRegEquivPositiveAndNegative) {
  // Mirrors `cse.c:6497-6505, 6923-6935`, `local-alloc.c:1019-1032, 1058-1064`,
  // `reload1.c:517, 569, 3965-3971, 5641-6486`, and `reorg.c:3258-3760`:
  // - Positive 1 (FPR): single-def cross-block `const_double:DF` in `$f30` with
  //   explicit `(REG_DEAD $f30)` in `B1` synthesizes `(REG_EQUIV (const_double ...))`.
  // - Positive 2 (GPR-to-FPR `mtc1` input reload): single-def cross-block
  //   `const_double:DF` in `$22 s6`, reloaded via `(set $f10 $s6)` and killed on
  //   consumer via `(REG_DEAD $s6)`, synthesizes `(REG_EQUIV (const_double ...))`.
  // - Negative 1 (multi-def join): second predecessor also feeds `$f30` live-out
  //   into `B1` -> no `REG_EQUIV`.
  // - Negative 2 (note-less consumer): no explicit `REG_DEAD` on `B1` consumer
  //   -> no `REG_EQUIV`.
  // - Negative 3 (stolen delay-slot join duplication): another predecessor's
  //   stolen `(insn/s ...)` delay slot duplicates `B1[0]` reading `$f30` -> no `REG_EQUIV`.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  auto run_fpr_case = [&](bool multi_def_join, bool explicit_dead, bool stolen_slot_dup) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = true;
    cfg.rpo_blocks.resize((multi_def_join || stolen_slot_dup) ? 4 : 2);

    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors =
        (multi_def_join || stolen_slot_dup) ? std::vector<size_t>{1, 2} : std::vector<size_t>{1};
    b0.AddPatternOnly("(set (reg:DF 62 $f30) (const_double:DF (cc0) 0 1072693248))");
    if (multi_def_join || stolen_slot_dup) {
      b0.AddPatternOnly(
          "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L2) (pc)))");
    }
    b0.SyncRtlInsnsFromInstructions();

    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = multi_def_join ? std::vector<size_t>{0, 2} : std::vector<size_t>{0};
    if (multi_def_join || stolen_slot_dup) {
      b1.successors = {3};
    }
    b1.AddPatternOnly(explicit_dead
                          ? "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 44 $f12) (reg:DF 62 $f30))) "
                            "(expr_list:REG_DEAD (reg:DF 62 $f30) (nil))"
                          : "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 44 $f12) (reg:DF 62 $f30)))");
    if (multi_def_join || stolen_slot_dup) {
      b1.AddPatternOnly("(set (pc) (label_ref L3))");
    } else {
      b1.AddPatternOnly("(use (reg/i:DF 32 $f0))");
      b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    }
    b1.SyncRtlInsnsFromInstructions();

    if (multi_def_join) {
      auto& b2 = cfg.rpo_blocks[2];
      b2.id = 2;
      b2.has_label = true;
      b2.predecessors = {0};
      b2.successors = {1};
      b2.AddPatternOnly("(set (reg:DF 62 $f30) (const_double:DF (cc0) 0 1073741824))");
      b2.AddPatternOnly("(set (pc) (label_ref L1))");
      b2.SyncRtlInsnsFromInstructions();

      auto& b3 = cfg.rpo_blocks[3];
      b3.id = 3;
      b3.has_label = true;
      b3.predecessors = {1};
      b3.AddPatternOnly("(use (reg/i:DF 32 $f0))");
      b3.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
      b3.SyncRtlInsnsFromInstructions();
    } else if (stolen_slot_dup) {
      auto& b2 = cfg.rpo_blocks[2];
      b2.id = 2;
      b2.has_label = true;
      b2.predecessors = {0};
      b2.successors = {3};
      b2.AddPatternOnly("(set (reg:DF 62 $f30) (const_double:DF (cc0) 0 1073741824))");
      b2.AddPatternOnly(
          "(sequence[ (jump_insn (set (pc) (label_ref L3))) "
          "(insn/s (set (reg/i:DF 32 $f0) (plus:DF (reg:DF 44 $f12) (reg:DF 62 $f30))) "
          "(expr_list:REG_DEAD (const_int 0) (nil))) ] )");
      b2.SyncRtlInsnsFromInstructions();

      auto& b3 = cfg.rpo_blocks[3];
      b3.id = 3;
      b3.has_label = true;
      b3.predecessors = {1, 2};
      b3.AddPatternOnly("(use (reg/i:DF 32 $f0))");
      b3.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
      b3.SyncRtlInsnsFromInstructions();
    }

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    SynthesizeStage0PostReloadMemRegEquivNotes(&cfg, df, o2_prof);
    return cfg.rpo_blocks[0].instructions[0];
  };

  EXPECT_NE(run_fpr_case(/*multi_def_join=*/false, /*explicit_dead=*/true,
                         /*stolen_slot_dup=*/false)
                .find("REG_EQUIV (const_double:DF (cc0) 0 1072693248)"),
            std::string::npos);
  EXPECT_EQ(run_fpr_case(/*multi_def_join=*/true, /*explicit_dead=*/true,
                         /*stolen_slot_dup=*/false)
                .find("REG_EQUIV"),
            std::string::npos);
  EXPECT_EQ(run_fpr_case(/*multi_def_join=*/false, /*explicit_dead=*/false,
                         /*stolen_slot_dup=*/false)
                .find("REG_EQUIV"),
            std::string::npos);
  EXPECT_EQ(run_fpr_case(/*multi_def_join=*/false, /*explicit_dead=*/true,
                         /*stolen_slot_dup=*/true)
                .find("REG_EQUIV"),
            std::string::npos);

  // Positive 2: GPR-resident DF `const_double` (`$22 s6`) reloaded via
  // `(set (reg:DF 42 $f10) (reg:DF 22 s6))` with `(REG_DEAD (reg:DF 22 s6))`
  // on the subsequent consumer of `$f10`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = true;
    cfg.rpo_blocks.resize(2);

    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:DF 22 s6) (const_double:DF (cc0) 0 1072693248))");
    b0.SyncRtlInsnsFromInstructions();

    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.AddPatternOnly("(set (reg:DF 42 $f10) (reg:DF 22 s6))");
    b1.AddPatternOnly(
        "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 44 $f12) (reg:DF 42 $f10))) "
        "(expr_list:REG_DEAD (reg:DF 22 s6) (nil))");
    b1.AddPatternOnly("(use (reg/i:DF 32 $f0))");
    b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b1.SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    SynthesizeStage0PostReloadMemRegEquivNotes(&cfg, df, o2_prof);
    EXPECT_NE(
        cfg.rpo_blocks[0].instructions[0].find("REG_EQUIV (const_double:DF (cc0) 0 1072693248)"),
        std::string::npos)
        << cfg.rpo_blocks[0].instructions[0];
  }
}

TEST(SchedStage0AttributionTest, CollectEntryFpReloadRoundRobinDeadRepairsPositiveAndNegative) {
  // Mirrors `reload1.c:702, 2229, 4758-4766` + `config/mips/mips.h:1186-1193` +
  // `sched.c:3764`: when two independent first-use FP output-reload producers
  // `j < i` use spill FPRs `r1 ($f14) > r2 ($f10)` (neither touched earlier in
  // the function, with `j` hoisted ahead of `i` by `sched2`) and `i` carries a
  // pure-reader `(REG_DEAD r)` for an allocatable GPR or FPR also read by `j`,
  // `ApplyStage2PureReaderChoices` transfers `(REG_DEAD r)` from `i` to `j` on
  // `alt = 0`:
  // - Positive 1 (`B0`, GPR `$a0`): transfers `(REG_DEAD (reg:SI 4 a0))`.
  // - Positive 2 (`B1` with no prior FPR use in `B0`, FPR `$f18`): transfers
  //   `(REG_DEAD (reg:DF 50 $f18))`.
  // - Negative (`B1` where prior block `B0` already touched `$f10`): prior-block
  //   FPR use blocks first-use repair, so `(REG_DEAD (reg:SI 4 a0))` stays on `i`.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_case = [&](bool in_entry_block, bool b0_touches_f10, bool transfer_fpr_dead) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.is_leaf_function = true;
    cfg.rpo_blocks.resize(in_entry_block ? 2 : 3);

    const size_t target_b = in_entry_block ? 0 : 1;
    const size_t exit_b = in_entry_block ? 1 : 2;
    if (!in_entry_block) {
      auto& b0 = cfg.rpo_blocks[0];
      b0.id = 0;
      b0.successors = {1};
      b0.AddPatternOnly(b0_touches_f10 ? "(set (reg:SF 42 $f10) (reg:SF 44 $f12))"
                                       : "(set (reg:SI 8 t0) (const_int 1))");
      b0.SyncRtlInsnsFromInstructions();
    }

    const std::string dead_note_str = transfer_fpr_dead
                                          ? "(expr_list:REG_DEAD (reg:DF 50 $f18) (nil))"
                                          : "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))";
    auto& bt = cfg.rpo_blocks[target_b];
    bt.id = static_cast<int>(target_b);
    bt.has_label = !in_entry_block;
    if (!in_entry_block) {
      bt.predecessors = {0};
    }
    bt.successors = {exit_b};
    // Build the canonical pre-`sched2` order (`i` using `$f10` before `j` using
    // `$f14` with `REG_DEAD` on `j`), schedule `bt` with `Phase::kSched2` so
    // `j` (`div:DF` high latency) is hoisted ahead of `i` (`plus`), and then
    // move `REG_DEAD` onto `i` to mirror Stage 0's reverse liveness.
    if (transfer_fpr_dead) {
      bt.AddPatternOnly("(set (reg:DF 42 $f10) (plus:DF (reg:DF 50 $f18) (mem:DF (reg:SI 4 a0))))");
      bt.AddPatternOnly("(set (reg:DF 18 s2) (reg:DF 42 $f10))");
      bt.AddPatternOnly(
          absl::StrCat("(set (reg:DF 46 $f14) "
                       "(div:DF (reg:DF 50 $f18) (mem:DF (plus:SI (reg:SI 4 a0) (const_int 8))))) ",
                       dead_note_str));
      bt.AddPatternOnly("(set (reg:DF 16 s0) (reg:DF 46 $f14))");
      bt.AddPatternOnly("(set (reg:SI 20 s4) (plus:SI (reg:SI 16 s0) (reg:SI 17 s1)))");
    } else {
      bt.AddPatternOnly("(set (reg:SF 42 $f10) (plus:SF (reg:SF 44 $f12) (mem:SF (reg:SI 4 a0))))");
      bt.AddPatternOnly("(set (reg:SF 18 s2) (reg:SF 42 $f10))");
      bt.AddPatternOnly(
          absl::StrCat("(set (reg:DF 46 $f14) "
                       "(div:DF (reg:DF 48 $f16) (mem:DF (plus:SI (reg:SI 4 a0) (const_int 8))))) ",
                       dead_note_str));
      bt.AddPatternOnly("(set (reg:DF 16 s0) (reg:DF 46 $f14))");
      bt.AddPatternOnly("(set (reg:SI 20 s4) (plus:SI (reg:SI 16 s0) (reg:SI 17 s1)))");
    }
    bt.SyncRtlInsnsFromInstructions();

    auto& be = cfg.rpo_blocks[exit_b];
    be.id = static_cast<int>(exit_b);
    be.has_label = true;
    be.predecessors = {target_b};
    be.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 20 s4) (reg:SI 18 s2)))");
    be.AddPatternOnly("(use (reg/i:SI 2 v0))");
    be.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    be.SyncRtlInsnsFromInstructions();

    const MachineModel mm = MachineModel::FromProfile(o2_prof);
    const RegFacts facts = RegFacts::FromCfg(cfg, o2_prof, Phase::kSched2);
    const ParsedSchedRegion pre_reg = ParseBlockForSchedModel(bt, target_b, Phase::kSched2);
    EXPECT_TRUE(pre_reg.valid);
    const DepGraph g = Analyze(pre_reg.sched_block, facts, mm, Phase::kSched2);
    const absl::btree_set<int> live_end = {18, 20, 29, 31};
    const ScheduleResult s2 = Schedule(pre_reg.sched_block, g, facts, mm, Phase::kSched2, live_end);
    EXPECT_EQ(s2.order.size(), bt.instructions.size());
    std::vector<std::string> sched_insns;
    sched_insns.reserve(s2.order.size());
    size_t j_idx = std::string::npos;
    size_t i_idx = std::string::npos;
    const std::string space_note = absl::StrCat(" ", dead_note_str);
    for (size_t pos = 0; pos < s2.order.size(); ++pos) {
      std::string s = bt.instructions[static_cast<size_t>(s2.order[pos])];
      if (s.find("(reg:DF 46 $f14)") != std::string::npos &&
          s.find("div:DF") != std::string::npos) {
        const size_t note_pos = s.find(space_note);
        EXPECT_NE(note_pos, std::string::npos) << s;
        if (note_pos != std::string::npos) {
          s.erase(note_pos);
        }
        j_idx = pos;
      } else if ((s.find("(reg:SF 42 $f10)") != std::string::npos ||
                  s.find("(reg:DF 42 $f10)") != std::string::npos) &&
                 s.find("plus:") != std::string::npos) {
        s += space_note;
        i_idx = pos;
      }
      sched_insns.push_back(std::move(s));
    }
    EXPECT_LT(j_idx, i_idx);
    bt.instructions = std::move(sched_insns);
    bt.SyncRtlInsnsFromInstructions();

    ApplyStage2PureReaderChoices(&cfg, o2_prof, {}, /*out_choices=*/nullptr);
    return std::make_pair(cfg.rpo_blocks[target_b].instructions[j_idx],
                          cfg.rpo_blocks[target_b].instructions[i_idx]);
  };

  // Positive 1: in entry block `B0`, GPR `(REG_DEAD (reg:SI 4 a0))` transfers
  // from `i` (`$f10`) to `j` (`$f14`).
  {
    const auto [j_str, i_str] =
        run_case(/*in_entry_block=*/true, /*b0_touches_f10=*/false, /*transfer_fpr_dead=*/false);
    EXPECT_NE(j_str.find("REG_DEAD (reg:SI 4 a0)"), std::string::npos) << j_str;
    EXPECT_EQ(i_str.find("REG_DEAD (reg:SI 4 a0)"), std::string::npos) << i_str;
  }
  // Positive 2: in non-entry block `B1` where no prior block touched `$f10` or
  // `$f14`, allocatable FPR `(REG_DEAD (reg:DF 50 $f18))` transfers from `i` to `j`.
  {
    const auto [j_str, i_str] =
        run_case(/*in_entry_block=*/false, /*b0_touches_f10=*/false, /*transfer_fpr_dead=*/true);
    EXPECT_NE(j_str.find("REG_DEAD (reg:DF 50 $f18)"), std::string::npos) << j_str;
    EXPECT_EQ(i_str.find("REG_DEAD (reg:DF 50 $f18)"), std::string::npos) << i_str;
  }
  // Negative: when prior block `B0` already touched `$f10`, `(REG_DEAD a0)` stays on `i`.
  {
    const auto [j_str, i_str] =
        run_case(/*in_entry_block=*/false, /*b0_touches_f10=*/true, /*transfer_fpr_dead=*/false);
    EXPECT_EQ(j_str.find("REG_DEAD (reg:SI 4 a0)"), std::string::npos) << j_str;
    EXPECT_NE(i_str.find("REG_DEAD (reg:SI 4 a0)"), std::string::npos) << i_str;
  }
}

TEST(SchedStage0AttributionTest,
     StripProvenSpillConstDeadNotesPartialGprOverlapPositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  auto run_case = [&](bool spill_load_in_b1, bool boundary_global_load_in_b1) -> std::string {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 88;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.rpo_blocks.resize(2);

    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -88)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 4 a0))");
    if (!spill_load_in_b1) {
      b0.AddPatternOnly("(set (reg:SI 24 t8) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
      b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 24 t8) (reg:SI 5 a1)))");
    }
    if (boundary_global_load_in_b1) {
      b0.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 4 a0) (const_int 2)))");
    }
    b0.AddPatternOnly("(set (reg:DI 14 t6) (mem:DI (reg:SI 5 a1)))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    if (spill_load_in_b1) {
      b1.AddPatternOnly("(set (reg:SI 24 t8) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
      b1.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 24 t8) (reg:SI 5 a1)))");
    } else if (boundary_global_load_in_b1) {
      // `$16 s0` is live-in to B1 (a boundary-live global pseudo), then
      // reloaded from `[sp+36]` and read before dying in B1: B1 has NO real
      // `func_non_dummy_spill_gprs` reload (`basic_block_needs[GR_REGS][1] == 0`).
      b1.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 16 s0) (const_int 1)))");
      b1.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
      b1.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 16 s0) (reg:SI 9 t1)))");
    }
    b1.AddPatternOnly("(set (reg:DI 24 t8) (const_int 1))");
    const size_t ior_idx = b1.instructions.size();
    b1.AddPatternOnly(
        "(set (reg:DI 6 a2) (ior:DI (reg:DI 14 t6) (reg:DI 24 t8))) "
        "(expr_list:REG_DEAD (reg:DI 24 t8) (nil))");
    b1.AddPatternOnly("(set (mem:DI (reg:SI 5 a1)) (reg:DI 6 a2))");
    b1.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 8 t0))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b1.SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[1].instructions[ior_idx];
  };

  // Positive (`reload1.c:3445-3508`): B1 has a non-dummy GPR spill load on `$24`,
  // so partial overlap on `(reg:DI 24 t8)` strips `(REG_DEAD (reg:DI 24 t8))`.
  EXPECT_EQ(run_case(/*spill_load_in_b1=*/true, /*boundary_global_load_in_b1=*/false)
                .find("REG_DEAD (reg:DI 24 t8)"),
            std::string::npos);

  // Negative 1: when only B0 has the spill load and B1 has no non-dummy GPR
  // spill load, B1's `(REG_DEAD (reg:DI 24 t8))` is preserved.
  EXPECT_NE(run_case(/*spill_load_in_b1=*/false, /*boundary_global_load_in_b1=*/false)
                .find("REG_DEAD (reg:DI 24 t8)"),
            std::string::npos);

  // Negative 2: when B1's only spill-slot load targets boundary-live global
  // pseudo `$16 s0` (excluded from `func_non_dummy_spill_gprs`), B1's
  // `(REG_DEAD (reg:DI 24 t8))` is preserved.
  EXPECT_NE(run_case(/*spill_load_in_b1=*/false, /*boundary_global_load_in_b1=*/true)
                .find("REG_DEAD (reg:DI 24 t8)"),
            std::string::npos);
}

TEST(SchedStage0AttributionTest, Stage2NoConflictNotesDelaySlotSubInsnAndRedefinedSrcGuard) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  // Positive (`reorg.c:2948`): `hi` subreg write in a `CALL_INSN` `SEQUENCE`
  // delay slot receives `(REG_NO_CONFLICT (reg:SI 2 v0))` alongside `lo`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(clobber (reg:DI 18 s2)) (insn_list:REG_LIBCALL (nil))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (ior:SI (reg:SI 4 a0) (const_int 5)))");
    b0.AddPatternOnly(
        "(set (subreg:SI (reg:DI 18 s2) 1) (reg:SI 2 v0)) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    b0.AddPatternOnly(
        "(sequence [(call_insn (parallel[ (set (reg:DI 2 v0) (call (mem:SI (symbol_ref:SI "
        "(\"helper\"))) (const_int 16))) (clobber (reg:SI 31 ra)) ] )) "
        "(insn (set (subreg:SI (reg:DI 18 s2) 0) (const_int 0)))])");
    b0.AddPatternOnly("(set (reg:DI 18 s2) (reg:DI 18 s2)) (insn_list:REG_RETVAL (nil))");
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    std::vector<ChoicePoint> choices;
    RtlControlFlowGraph probe = cfg;
    ApplyStage2NoConflictNotesChoices(&probe, o2_prof, {}, &choices);
    auto nc_it = std::find_if(choices.begin(), choices.end(), [](const ChoicePoint& cp) {
      return cp.debug_label.find("s2_noconflict_notes") != std::string::npos;
    });
    ASSERT_NE(nc_it, choices.end()) << probe.FormatSummary();
    StageAssignments asgn;
    asgn[nc_it->choice_id] = 1;
    ApplyStage2NoConflictNotesChoices(&cfg, o2_prof, asgn, nullptr);
    EXPECT_NE(cfg.rpo_blocks[0].instructions[2].find("REG_NO_CONFLICT (reg:SI 2 v0)"),
              std::string::npos)
        << cfg.rpo_blocks[0].instructions[2];
    EXPECT_NE(cfg.rpo_blocks[0].instructions[3].find("REG_NO_CONFLICT (reg:SI 2 v0)"),
              std::string::npos)
        << cfg.rpo_blocks[0].instructions[3];
  }

  // Negative (`rtl.h:290` `INSN_FROM_TARGET_P`): a target-stolen `(insn/s ...)`
  // delay slot on a `JUMP_INSN` `SEQUENCE` must NOT be matched as part of B0's
  // `emit_no_conflict_block`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(2);
    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(clobber (reg:DI 18 s2)) (insn_list:REG_LIBCALL (nil))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (ior:SI (reg:SI 4 a0) (const_int 5)))");
    b0.AddPatternOnly(
        "(set (subreg:SI (reg:DI 18 s2) 1) (reg:SI 2 v0)) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    b0.AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 5 a1) (const_int 0)) "
        "(label_ref 1) (pc)))) "
        "(insn/s (set (subreg:SI (reg:DI 18 s2) 0) (const_int 0)))])");
    RtlBasicBlock& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    std::vector<ChoicePoint> choices;
    RtlControlFlowGraph probe = cfg;
    ApplyStage2NoConflictNotesChoices(&probe, o2_prof, {}, &choices);
    auto nc_it = std::find_if(choices.begin(), choices.end(), [](const ChoicePoint& cp) {
      return cp.debug_label.find("s2_noconflict_notes") != std::string::npos;
    });
    EXPECT_EQ(nc_it, choices.end()) << probe.FormatSummary();
  }

  // Negative (`local-alloc.c:2306-2308`): when `hi` does not mention `src_reg`
  // (`$2`) and an intervening instruction redefines `$2` between `lo` and `hi`,
  // `REG_NO_CONFLICT` is attached to `lo` but skipped on `hi`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(clobber (reg:DI 22 s6)) (insn_list:REG_LIBCALL (nil))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (ior:SI (reg:SI 4 a0) (const_int 3)))");
    b0.AddPatternOnly(
        "(set (subreg:SI (reg:DI 22 s6) 1) (reg:SI 2 v0)) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 5 a1) (const_int 7)))");
    b0.AddPatternOnly("(set (subreg:SI (reg:DI 22 s6) 0) (const_int 0))");
    b0.AddPatternOnly("(set (reg:DI 22 s6) (reg:DI 22 s6)) (insn_list:REG_RETVAL (nil))");
    b0.AddPatternOnly("(set (mem:DI (reg:SI 6 a2)) (reg:DI 22 s6))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    std::vector<ChoicePoint> choices;
    RtlControlFlowGraph probe = cfg;
    ApplyStage2Sched2AttributionChoices(&probe, o2_prof, {}, /*on_alias_update=*/{}, &choices);
    ASSERT_FALSE(choices.empty());
    bool found_lo_only_nc = false;
    for (size_t alt = 1; alt < choices[0].num_alternatives; ++alt) {
      RtlControlFlowGraph cand = cfg;
      StageAssignments asgn{{choices[0].choice_id, alt}};
      ApplyStage2Sched2AttributionChoices(&cand, o2_prof, asgn, /*on_alias_update=*/{}, nullptr);
      const bool lo_has_nc = cand.rpo_blocks[0].instructions[2].find(
                                 "REG_NO_CONFLICT (reg:SI 2 v0)") != std::string::npos;
      const bool hi_has_nc = cand.rpo_blocks[0].instructions[4].find(
                                 "REG_NO_CONFLICT (reg:SI 2 v0)") != std::string::npos;
      if (lo_has_nc && !hi_has_nc) {
        found_lo_only_nc = true;
        break;
      }
      EXPECT_FALSE(hi_has_nc) << "Must never attach REG_NO_CONFLICT across redefined src_reg:\n"
                              << cand.FormatSummary();
    }
    EXPECT_TRUE(found_lo_only_nc);
  }
}

TEST(SchedStage0AttributionTest, Stage2UnifiedCandidatesLibcallFrontAndOrthogonalComposition) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  auto build_cfg = [](const std::string& callee) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:DI 4 a0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))))");
    b0.AddPatternOnly("(parallel[ (set (reg:DF 32 $f0) (call (mem:SI (symbol_ref:SI (\"" + callee +
                      "\"))) (const_int 0))) (clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly(
        "(set (reg:DF 52 $f20) (reg:DF 32 $f0)) "
        "(expr_list:REG_DEAD (reg:DF 32 $f0) (nil))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 16 s0) (const_int 1)))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (and:SI (reg:SI 8 t0) (const_int 255)))");
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (const_int 3))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    b0.AddPatternOnly("(set (mem:DF (reg:SI 17 s1)) (reg:DF 52 $f20))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    return cfg;
  };

  // Positive (`optabs.c:2362-2383`): `__floatdidf` exposes both standalone `S2LC`
  // and composed `(S2SW + S2LC)` within the front alternatives (`alt < 8`).
  {
    const RtlControlFlowGraph cfg = build_cfg("__floatdidf");
    std::vector<ChoicePoint> choices;
    RtlControlFlowGraph probe = cfg;
    ApplyStage2Sched2AttributionChoices(&probe, o2_prof, {}, /*on_alias_update=*/{}, &choices);
    ASSERT_FALSE(choices.empty());
    bool found_standalone_lc = false;
    bool found_composed_sw_lc = false;
    const size_t limit = std::min<size_t>(choices[0].num_alternatives, 8);
    for (size_t alt = 1; alt < limit; ++alt) {
      RtlControlFlowGraph cand = cfg;
      StageAssignments asgn{{choices[0].choice_id, alt}};
      ApplyStage2Sched2AttributionChoices(&cand, o2_prof, asgn, /*on_alias_update=*/{}, nullptr);
      const bool has_lc =
          cand.rpo_blocks[0].instructions[0].find("REG_LIBCALL") != std::string::npos &&
          cand.rpo_blocks[0].instructions[2].find("REG_RETVAL") != std::string::npos;
      const bool has_sw = cand.rpo_blocks[0].instructions[4].find(
                              "(zero_extend:SI (reg:QI 8 t0))") != std::string::npos;
      if (has_lc && !has_sw) found_standalone_lc = true;
      if (has_lc && has_sw) found_composed_sw_lc = true;
    }
    EXPECT_TRUE(found_standalone_lc);
    EXPECT_TRUE(found_composed_sw_lc);
  }

  // Negative: a user function call never receives `REG_LIBCALL` / `REG_RETVAL`.
  {
    const RtlControlFlowGraph cfg = build_cfg("UserHelper");
    std::vector<ChoicePoint> choices;
    RtlControlFlowGraph probe = cfg;
    ApplyStage2Sched2AttributionChoices(&probe, o2_prof, {}, /*on_alias_update=*/{}, &choices);
    if (!choices.empty()) {
      for (size_t alt = 0; alt < choices[0].num_alternatives; ++alt) {
        RtlControlFlowGraph cand = cfg;
        StageAssignments asgn{{choices[0].choice_id, alt}};
        ApplyStage2Sched2AttributionChoices(&cand, o2_prof, asgn, /*on_alias_update=*/{}, nullptr);
        EXPECT_EQ(cand.rpo_blocks[0].instructions[0].find("REG_LIBCALL"), std::string::npos);
        EXPECT_EQ(cand.rpo_blocks[0].instructions[2].find("REG_RETVAL"), std::string::npos);
      }
    }
  }
}

TEST(SchedStage0AttributionTest,
     PropagateProvenUnchangingPtrRegVersionsPropagatesAndGuardsWritesVolatileAndSymbols) {
  // Mirrors `expr.c:4586, 4886`, `emit-rtl.c:1319`, `sched.c:828, 852`:
  // once one load from an unmodified, never-written-through, non-symbol-derived,
  // non-stack-derived general pointer register carries `/u` (`MEM_UNCHANGING_P`),
  // sibling non-volatile loads from the same register version receive `/u`
  // (positive); writing through the pointer (directly or via `ptr + idx`),
  // volatile loads, or symbol-derived pointers suppress propagation (negatives).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_case = [&](bool write_through_ptr, bool write_through_indexed_ptr,
                      bool volatile_second_load, bool symbol_derived_ptr) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    if (symbol_derived_ptr) {
      b0.AddPatternOnly("(set (reg:SI 16 s0) (symbol_ref:SI (\"kTable\")))");
    }
    b0.AddPatternOnly("(set (reg:DF 32 $f0) (mem/u:DF (reg:SI 16 s0)))");
    if (write_through_ptr) {
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 16 s0) (const_int 16))) (reg:SI 5 a1))");
    }
    if (write_through_indexed_ptr) {
      b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 16 s0) (reg:SI 5 a1)))");
      b0.AddPatternOnly("(set (mem:SI (reg:SI 8 t0)) (reg:SI 6 a2))");
    }
    const size_t target_idx = b0.instructions.size();
    b0.AddPatternOnly(
        volatile_second_load
            ? "(set (reg:DF 34 $f2) (mem/v:DF (plus:SI (reg:SI 16 s0) (const_int 8))))"
            : "(set (reg:DF 34 $f2) (mem:DF (plus:SI (reg:SI 16 s0) (const_int 8))))");
    b0.AddPatternOnly(
        "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 32 $f0) (reg:DF 34 $f2))) "
        "(expr_list:REG_DEAD (reg:DF 32 $f0) (expr_list:REG_DEAD (reg:DF 34 $f2) (nil)))");
    b0.AddPatternOnly("(use (reg/i:DF 32 $f0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    AttributeStage0PreEquivMemAliasAndVolatileFlags(&cfg, o2_prof);
    return b0.instructions[target_idx];
  };

  // Positive: unmodified non-volatile pointer propagates `/u` to sibling load.
  const std::string pos = run_case(/*write_through_ptr=*/false, /*write_through_indexed_ptr=*/false,
                                   /*volatile_second_load=*/false, /*symbol_derived_ptr=*/false);
  EXPECT_NE(pos.find("mem/u:DF"), std::string::npos) << pos;

  // Negative 1: writing through `$s0` directly blocks `/u` propagation.
  const std::string neg_write =
      run_case(/*write_through_ptr=*/true, /*write_through_indexed_ptr=*/false,
               /*volatile_second_load=*/false, /*symbol_derived_ptr=*/false);
  EXPECT_EQ(neg_write.find("mem/u:DF"), std::string::npos) << neg_write;

  // Negative 2: writing through `*(ptr + idx)` (`reg + reg` `PLUS`) taints `$s0`
  // and blocks `/u` propagation.
  const std::string neg_idx_write =
      run_case(/*write_through_ptr=*/false, /*write_through_indexed_ptr=*/true,
               /*volatile_second_load=*/false, /*symbol_derived_ptr=*/false);
  EXPECT_EQ(neg_idx_write.find("mem/u:DF"), std::string::npos) << neg_idx_write;

  // Negative 3: volatile load never acquires `/u`.
  const std::string neg_vol =
      run_case(/*write_through_ptr=*/false, /*write_through_indexed_ptr=*/false,
               /*volatile_second_load=*/true, /*symbol_derived_ptr=*/false);
  EXPECT_EQ(neg_vol.find("/u"), std::string::npos) << neg_vol;

  // Negative 4: symbol-derived pointer does not propagate `/u`.
  const std::string neg_sym =
      run_case(/*write_through_ptr=*/false, /*write_through_indexed_ptr=*/false,
               /*volatile_second_load=*/false, /*symbol_derived_ptr=*/true);
  EXPECT_EQ(neg_sym.find("mem/u:DF"), std::string::npos) << neg_sym;

  // Negative 5: ambiguous `reg + reg` (`t0 = s0 + a1; mem/u (t0)`) must never
  // back-propagate `proven_u_vers` onto shared index register `$a1`, so
  // `t1 = s1 + a1; mem (t1)` in B0 does not acquire `/u` and `$a1` does not
  // leak into `b0_exit_unchanging_regs` across blocks into B1.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(2);
    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 16 s0) (reg:SI 5 a1)))");
    b0.AddPatternOnly("(set (reg:SF 32 $f0) (mem/u:SF (reg:SI 8 t0)))");
    b0.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 17 s1) (reg:SI 5 a1)))");
    const size_t b0_t1_load_idx = b0.instructions.size();
    b0.AddPatternOnly("(set (reg:SF 34 $f2) (mem:SF (reg:SI 9 t1)))");
    b0.AddPatternOnly("(set (reg:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 34 $f2)))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.predecessors = {0};
    b1.AddPatternOnly("(set (reg:SI 10 t2) (plus:SI (reg:SI 18 s2) (reg:SI 5 a1)))");
    const size_t b1_t2_load_idx = b1.instructions.size();
    b1.AddPatternOnly("(set (reg:SF 36 $f4) (mem:SF (reg:SI 10 t2)))");
    const size_t b1_a1_load_idx = b1.instructions.size();
    b1.AddPatternOnly("(set (reg:SF 38 $f6) (mem:SF (reg:SI 5 a1)))");
    b1.AddPatternOnly("(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 36 $f4)))");
    b1.AddPatternOnly("(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 38 $f6)))");
    b1.AddPatternOnly("(use (reg/i:SF 32 $f0))");
    b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b1.SyncRtlInsnsFromInstructions();

    AttributeStage0PreEquivMemAliasAndVolatileFlags(&cfg, o2_prof);
    EXPECT_EQ(b0.instructions[b0_t1_load_idx].find("mem/u:SF"), std::string::npos)
        << b0.instructions[b0_t1_load_idx];
    EXPECT_EQ(b1.instructions[b1_t2_load_idx].find("mem/u:SF"), std::string::npos)
        << b1.instructions[b1_t2_load_idx];
    EXPECT_EQ(b1.instructions[b1_a1_load_idx].find("mem/u:SF"), std::string::npos)
        << b1.instructions[b1_a1_load_idx];
  }
}

TEST(SchedStage0AttributionTest,
     ReconstructReloadSubregSpillMemUsesHandlesCallBoundedMultiCallBlock) {
  // Mirrors `reload1.c:2910-2970` + `sched.c:2223-2261`: in a multi-call block
  // where a stack spill slot written in `SImode` is reloaded via a mode-punned
  // `SFmode` `SUBREG` inside a call-bounded segment, call-bounded placement
  // inserts `(use (mem:SI (+ sp off)))` (positive); same-mode `SImode` reload
  // needs no `(use (mem ...))` marker (negative 1), and a const libcall
  // (`in_const_libcall`, `sched.c:2251`) is NOT treated as a
  // `flush_pending_lists` split barrier (negative 2).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips1", "-mcpu=r4000"}};
  auto run_case = [&](bool pun_sf_reload, bool const_libcall_only) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 24;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 16, 17, 18, 19, 20, 21, 22, 23, 29, 30, 31};
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    // Segment 0: prologue + call `First` with an un-hoisted Stage 1 delay slot
    // (breaking whole-block `kSched2` achievability so the call-bounded
    // fallback `FindCallBoundedSched2ReloadSubregUsePlacements` handles segment 1).
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -80)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))) (reg:SI 30 $fp))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))) (reg:SI 23 s7))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))) (reg:SI 22 s6))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 21 s5))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))) (reg:SI 20 s4))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))) (reg:SI 19 s3))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 18 s2))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 17 s1))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:SI 16 s0))");
    if (const_libcall_only) {
      b0.AddPatternOnly(
          "(set (reg:SI 16 s0) (reg:SI 5 a1)) "
          "(expr_list:REG_DEAD (reg:SI 5 a1) (insn_list:REG_LIBCALL (nil)))");
      b0.AddPatternOnly(
          "(sequence[ (call_insn (parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI "
          "(\"__mulsi3\"))) (const_int 16))) (clobber (reg:SI 31 ra)) ] )) "
          "(insn (set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 1)))) ] )");
      b0.AddPatternOnly("(set (reg:SI 17 s1) (reg:SI 2 v0)) (insn_list:REG_RETVAL (nil))");
    } else {
      b0.AddPatternOnly(
          "(set (reg:SI 16 s0) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
      b0.AddPatternOnly(
          "(sequence[ (call_insn (parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI "
          "(\"First\"))) (const_int 16))) (clobber (reg:SI 31 ra)) ] )) "
          "(insn (set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 1)))) ] )");
    }
    // Segment 1 (between `First` and `Second`): spill `v0` to `[sp+28]` and
    // reload in `SFmode` (positive) or same `SImode` (negative 1).
    b0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 2 v0)) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    if (pun_sf_reload) {
      b0.AddPatternOnly("(set (reg:SF 40 $f8) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 28))))");
      b0.AddPatternOnly("(set (mem:SF (reg:SI 16 s0)) (reg:SF 40 $f8))");
    } else {
      b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
      b0.AddPatternOnly("(set (mem:SI (reg:SI 16 s0)) (reg:SI 8 t0))");
    }
    if (!const_libcall_only) {
      b0.AddPatternOnly(
          "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Second\"))) (const_int "
          "16))) "
          "(clobber (reg:SI 31 ra)) ] )");
    }
    // Segment 2: full-width `SImode` reload of `[sp+28]` + epilogue.
    b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 8 t0))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))))");
    b0.AddPatternOnly("(set (reg:SI 30 $fp) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))))");
    b0.AddPatternOnly("(set (reg:SI 23 s7) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))))");
    b0.AddPatternOnly("(set (reg:SI 22 s6) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))))");
    b0.AddPatternOnly("(set (reg:SI 21 s5) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))))");
    b0.AddPatternOnly("(set (reg:SI 20 s4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))))");
    b0.AddPatternOnly("(set (reg:SI 19 s3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))))");
    b0.AddPatternOnly("(set (reg:SI 18 s2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))))");
    b0.AddPatternOnly("(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))))");
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 80)))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    ReconstructStage0ReloadSubregSpillMemUses(&cfg, o2_prof);
    return cfg.rpo_blocks[0].instructions;
  };

  auto has_use28 = [](const std::vector<std::string>& insns) {
    return std::any_of(insns.begin(), insns.end(), [](const std::string& insn) {
      return insn.find("(use (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))") !=
             std::string::npos;
    });
  };
  EXPECT_TRUE(has_use28(run_case(/*pun_sf_reload=*/true, /*const_libcall_only=*/false)));
  EXPECT_FALSE(has_use28(run_case(/*pun_sf_reload=*/false, /*const_libcall_only=*/false)));
  EXPECT_FALSE(has_use28(run_case(/*pun_sf_reload=*/true, /*const_libcall_only=*/true)));
}

TEST(SchedStage0AttributionTest,
     PureReaderTransferRedirectsCrossBankMtc1ToSoleDyingFpConsumerOnly) {
  // Mirrors `flow.c:2506-2534` and `reload1.c:5641-6494`: when `sched2` flips a
  // pure-reader GPR consumer `(and:SI $s2 4095)` past a note-less cross-bank
  // `mtc1` `(set (reg:SF fpr) (reg:SF $s2))`, transferring `(REG_DEAD $s2)`
  // onto the `mtc1` redirects onto `fpr`'s sole dying single-`SET` (or
  // single-`SET` `PARALLEL`) FP consumer (including callee-saved FP spill regs,
  // stripping any stale `(REG_DEAD fpr)`). When `fpr` stays live into a second
  // FP consumer (negative 1) or an intervening instruction defines `$s2`
  // between `mtc1` and the FP consumer (negative 2), no redirect occurs.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_case = [&](bool fpr_stays_live_after_add, bool intervening_gpr_def,
                      bool callee_saved_parallel_consumer) {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kJump2;
    pre.sideband.basic_block_live_at_start[0] = {16, 17, 18, 29, 31, 46};
    pre.rpo_blocks.resize(1);
    RtlBasicBlock& pre_b0 = pre.rpo_blocks[0];
    pre_b0.id = 0;
    const std::string fpr_str =
        callee_saved_parallel_consumer ? "(reg:SF 52 $f20)" : "(reg:SF 48 $f16)";
    // Pre-`sched2` order: `and:SI` reads `$s2` before `mtc1` + FP consumer
    // (which originally carried `(REG_DEAD (reg:SI 18 s2))`).
    pre_b0.AddPatternOnly("(set (reg:SI 2 v0) (and:SI (reg:SI 18 s2) (const_int 4095)))");
    pre_b0.AddPatternOnly("(set " + fpr_str + " (reg:SF 18 s2))");
    if (callee_saved_parallel_consumer) {
      pre_b0.AddPatternOnly("(parallel[ (set (reg:SI 3 v1) (fix:SI " + fpr_str +
                            ")) (clobber (reg:SI 8 t0)) (clobber (reg:SF 36 $f4)) ] ) "
                            "(expr_list:REG_DEAD (reg:SI 18 s2) (nil))");
      pre_b0.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1))) "
          "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
      pre_b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
      pre_b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    } else {
      if (intervening_gpr_def) {
        pre_b0.AddPatternOnly("(set (reg:SI 18 s2) (const_int 7))");
      }
      pre_b0.AddPatternOnly("(set (reg:SF 38 $f6) (plus:SF (reg:SF 46 $f14) " + fpr_str +
                            ")) "
                            "(expr_list:REG_DEAD (reg:SI 18 s2) (nil))");
      if (fpr_stays_live_after_add) {
        pre_b0.AddPatternOnly("(set (reg:SF 38 $f6) (plus:SF (reg:SF 38 $f6) " + fpr_str + "))");
      } else {
        pre_b0.AddPatternOnly("(set (reg:SF 38 $f6) (plus:SF (reg:SF 38 $f6) (reg:SF 46 $f14)))");
      }
      pre_b0.AddPatternOnly("(set (reg/i:SF 32 $f0) (mult:SF (reg:SF 38 $f6) (reg:SF 38 $f6)))");
      if (intervening_gpr_def) {
        pre_b0.AddPatternOnly(
            "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 18 s2))) "
            "(expr_list:REG_DEAD (reg:SI 18 s2) (nil))");
      }
      pre_b0.AddPatternOnly(
          "(set (mem:SI (reg:SI 16 s0)) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
      pre_b0.AddPatternOnly("(use (reg/i:SF 32 $f0))");
      pre_b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    }
    pre_b0.SyncRtlInsnsFromInstructions();

    const MachineModel mm = MachineModel::FromProfile(o2_prof);
    const RegFacts facts_s2 = RegFacts::FromCfg(pre, o2_prof, Phase::kSched2);
    const ParsedSchedRegion reg = ParseBlockForSchedModel(pre_b0, 0, Phase::kSched2);
    EXPECT_TRUE(reg.valid);
    const DepGraph graph = Analyze(reg.sched_block, facts_s2, mm, Phase::kSched2);
    const absl::btree_set<int> live_end = callee_saved_parallel_consumer
                                              ? absl::btree_set<int>{2, 29, 31}
                                              : absl::btree_set<int>{29, 31, 32};
    const ScheduleResult sr =
        Schedule(reg.sched_block, graph, facts_s2, mm, Phase::kSched2, live_end);

    // Build the Stage 0 post-`sched2` observation where `REG_DEAD $s2` sits on
    // the post-`sched2` last reader (`and:SI`) instead of the FP consumer (and
    // for the `PARALLEL` case, attach a stale `(REG_DEAD $f20)` to verify
    // stripping).
    RtlControlFlowGraph obs = pre;
    obs.rpo_blocks[0].instructions.clear();
    for (int pos : sr.order) {
      std::string insn = pre_b0.instructions[reg.sched_orig_indices[static_cast<size_t>(pos)]];
      if (callee_saved_parallel_consumer && insn.find("(fix:SI ") != std::string::npos) {
        insn = "(parallel[ (set (reg:SI 3 v1) (fix:SI " + fpr_str +
               ")) (clobber (reg:SI 8 t0)) (clobber (reg:SF 36 $f4)) ] ) "
               "(expr_list:REG_DEAD " +
               fpr_str + " (nil))";
      } else if (!callee_saved_parallel_consumer &&
                 insn.find("(plus:SF (reg:SF 46 $f14) " + fpr_str + ")") != std::string::npos) {
        insn = "(set (reg:SF 38 $f6) (plus:SF (reg:SF 46 $f14) " + fpr_str + "))";
      } else if (insn.find("(and:SI (reg:SI 18 s2) (const_int 4095))") != std::string::npos) {
        insn =
            "(set (reg:SI 2 v0) (and:SI (reg:SI 18 s2) (const_int 4095))) "
            "(expr_list:REG_DEAD (reg:SI 18 s2) (nil))";
      }
      obs.rpo_blocks[0].instructions.push_back(std::move(insn));
    }
    obs.rpo_blocks[0].SyncRtlInsnsFromInstructions();

    std::vector<ChoicePoint> choices;
    RtlControlFlowGraph probe = obs;
    ApplyStage2PureReaderChoices(&probe, o2_prof, {}, &choices);
    bool redirected_to_cons = false;
    auto check_cfg = [&](const RtlControlFlowGraph& cand) {
      bool mtc_has_dead = false;
      bool cons_has_gpr_dead = false;
      bool cons_has_stale_fpr_dead = false;
      for (const std::string& insn : cand.rpo_blocks[0].instructions) {
        if (insn.find("(set " + fpr_str + " (reg:SF 18 s2))") != std::string::npos &&
            insn.find("REG_DEAD") != std::string::npos) {
          mtc_has_dead = true;
        }
        const bool is_cons =
            callee_saved_parallel_consumer
                ? (insn.find("(fix:SI " + fpr_str + ")") != std::string::npos)
                : (insn.find("(plus:SF (reg:SF 46 $f14) " + fpr_str + ")") != std::string::npos);
        if (is_cons) {
          if (insn.find("REG_DEAD (reg:SI 18 s2)") != std::string::npos) {
            cons_has_gpr_dead = true;
          }
          if (insn.find("REG_DEAD " + fpr_str) != std::string::npos) {
            cons_has_stale_fpr_dead = true;
          }
        }
      }
      if (!mtc_has_dead && cons_has_gpr_dead && !cons_has_stale_fpr_dead) {
        redirected_to_cons = true;
      }
    };
    check_cfg(probe);
    for (const ChoicePoint& cp : choices) {
      for (size_t alt = 1; alt < cp.num_alternatives; ++alt) {
        RtlControlFlowGraph cand = obs;
        ApplyStage2PureReaderChoices(&cand, o2_prof, {{cp.choice_id, alt}}, nullptr);
        check_cfg(cand);
      }
    }
    return redirected_to_cons;
  };

  EXPECT_TRUE(run_case(/*fpr_stays_live_after_add=*/false, /*intervening_gpr_def=*/false,
                       /*callee_saved_parallel_consumer=*/false));
  EXPECT_TRUE(run_case(/*fpr_stays_live_after_add=*/false, /*intervening_gpr_def=*/false,
                       /*callee_saved_parallel_consumer=*/true));
  EXPECT_FALSE(run_case(/*fpr_stays_live_after_add=*/true, /*intervening_gpr_def=*/false,
                        /*callee_saved_parallel_consumer=*/false));
  EXPECT_FALSE(run_case(/*fpr_stays_live_after_add=*/false, /*intervening_gpr_def=*/true,
                        /*callee_saved_parallel_consumer=*/false));
}

TEST(SchedStage0AttributionTest,
     IntraBlockCalleeSavedCallCrossingBirthingSplitChoicePositiveAndNegative) {
  // Mirrors `local-alloc.c:1240-1300, 1722-1886` (`block_alloc` /
  // `combine_regs`), `sched.c:2468-2548` (`birthing_insn_p` /
  // `adjust_priority`), and `config/mips/mips.h:1203-1210`
  // (`CALL_USED_REGISTERS`):
  // 1. Positive: a 3-block CFG with prologue-saved callee-saved `s0` &
  //    `s1` born before a `CALL_INSN`, updated via post-call RMW chains,
  //    stored to memory, and epilogue-restored emits ONE unified per-block
  //    `ChoicePoint` (`s2_intra_birthing_rmw_b1`); `alt 0` leaves both RMW
  //    chains un-split, while `alt 1` attaches `(REG_DEAD s0)` & `(REG_DEAD s1)`
  //    and synthesizes `(REG_EQUIV mem)` onto the dying RMWs.
  // 2. Negative 1 (non-call-crossing): without an intervening `CALL_INSN`
  //    between birth and RMW, no intra-block birthing choice is emitted.
  // 3. Negative 2 (live-out): a callee-saved register still live-out without
  //    an intra-block kill emits no intra-block birthing choice.
  // 4. Negative 3 (`$30` with `frame_pointer_needed = true`): frame pointer is
  //    never treated as a callee-saved birthing candidate.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  auto build_multi_block_cfg = [&](bool include_call, bool kill_in_b1,
                                   bool use_fp_reg_with_fp_needed, bool kill_by_mem_store = true) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_size_bytes = 48;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = use_fp_reg_with_fp_needed;
    cfg.rpo_blocks.resize(3);
    const std::string r0 = use_fp_reg_with_fp_needed ? "(reg:SI 30 $fp)" : "(reg:SI 16 s0)";
    const std::string r1 = "(reg:SI 17 s1)";

    // B0: prologue saves and `s2 <- a0`, branching unconditionally to B1.
    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -48)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))) " + r0 + ")");
    if (!use_fp_reg_with_fp_needed) {
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) " + r1 + ")");
    }
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:SI 18 s2))");
    b0.AddPatternOnly(
        "(set (reg:SI 18 s2) (reg:SI 4 a0)) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b0.SyncRtlInsnsFromInstructions();

    // B1: strictly block-local call-crossing callee-saved RMW chains on `r0`/`r1`.
    RtlBasicBlock& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.AddPatternOnly("(set " + r0 + " (mem:SI (reg:SI 18 s2)))");
    if (!use_fp_reg_with_fp_needed) {
      b1.AddPatternOnly("(set " + r1 + " (mem:SI (plus:SI (reg:SI 18 s2) (const_int 4))))");
    }
    if (include_call) {
      b1.AddPatternOnly(
          "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI "
          "(\"helper_fn\"))) (const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    } else {
      b1.AddPatternOnly("(set (reg:SI 2 v0) (const_int 9))");
    }
    b1.AddPatternOnly("(set " + r0 + " (plus:SI " + r0 + " (reg:SI 2 v0)))");
    if (kill_by_mem_store) {
      b1.AddPatternOnly(kill_in_b1 ? "(set (mem:SI (reg:SI 18 s2)) " + r0 +
                                         ") (expr_list:REG_DEAD " + r0 + " (nil))"
                                   : "(set (mem:SI (reg:SI 18 s2)) " + r0 + ")");
    } else {
      b1.AddPatternOnly("(set (reg:SI 3 v1) (plus:SI " + r0 +
                        " (const_int 7))) "
                        "(expr_list:REG_DEAD " +
                        r0 + " (nil))");
    }
    if (!use_fp_reg_with_fp_needed) {
      b1.AddPatternOnly("(set " + r1 + " (xor:SI " + r1 +
                        " (reg:SI 2 v0))) "
                        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
      if (kill_by_mem_store) {
        b1.AddPatternOnly(kill_in_b1
                              ? "(set (mem:SI (plus:SI (reg:SI 18 s2) (const_int 4))) " + r1 +
                                    ") (expr_list:REG_DEAD " + r1 + " (nil))"
                              : "(set (mem:SI (plus:SI (reg:SI 18 s2) (const_int 4))) " + r1 + ")");
      } else {
        b1.AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) " + r1 +
                          ")) (expr_list:REG_DEAD " + r1 + " (nil))");
      }
    }
    b1.SyncRtlInsnsFromInstructions();

    // B2: optional read of `r0`/`r1` (when `!kill_in_b1`) + epilogue restores.
    RtlBasicBlock& b2 = cfg.rpo_blocks[2];
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {1};
    if (!kill_in_b1) {
      b2.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI " + r0 + " " + r1 + "))");
    } else {
      b2.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    }
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))");
    b2.AddPatternOnly("(set " + r0 + " (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))))");
    if (!use_fp_reg_with_fp_needed) {
      b2.AddPatternOnly("(set " + r1 + " (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    }
    b2.AddPatternOnly("(set (reg:SI 18 s2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))))");
    b2.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 48)))");
    b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b2.SyncRtlInsnsFromInstructions();
    return cfg;
  };

  // Positive: single unified per-block choice `s2_intra_birthing_rmw_b1` splits
  // both `s0` and `s1` on `alt = 1` and synthesizes `REG_EQUIV`.
  {
    const RtlControlFlowGraph base =
        build_multi_block_cfg(/*include_call=*/true, /*kill_in_b1=*/true,
                              /*use_fp_reg_with_fp_needed=*/false);
    RtlControlFlowGraph alt0 = base;
    std::vector<ChoicePoint> choices;
    ApplyStage2BirthingSplitChoices(&alt0, o2_prof, {}, &choices);
    const ChoicePoint* intra_cp = nullptr;
    for (const ChoicePoint& cp : choices) {
      if (cp.debug_label == "s2_intra_birthing_rmw_b1") {
        intra_cp = &cp;
      }
    }
    ASSERT_NE(intra_cp, nullptr);
    EXPECT_GE(intra_cp->num_alternatives, 2u);
    auto find_insn = [](const RtlBasicBlock& blk, std::string_view needle) -> std::string {
      for (const std::string& insn : blk.instructions) {
        if (insn.find(needle) != std::string::npos) return insn;
      }
      return {};
    };
    const std::string alt0_rmw0 = find_insn(alt0.rpo_blocks[1], "(plus:SI (reg:SI 16 s0)");
    const std::string alt0_rmw1 = find_insn(alt0.rpo_blocks[1], "(xor:SI (reg:SI 17 s1)");
    EXPECT_EQ(alt0_rmw0.find("REG_DEAD (reg:SI 16 s0)"), std::string::npos) << alt0_rmw0;
    EXPECT_EQ(alt0_rmw1.find("REG_DEAD (reg:SI 17 s1)"), std::string::npos) << alt0_rmw1;

    RtlControlFlowGraph alt1 = base;
    ApplyStage2BirthingSplitChoices(&alt1, o2_prof, {{intra_cp->choice_id, 1}}, nullptr);
    const std::string alt1_rmw0 = find_insn(alt1.rpo_blocks[1], "(plus:SI (reg:SI 16 s0)");
    const std::string alt1_rmw1 = find_insn(alt1.rpo_blocks[1], "(xor:SI (reg:SI 17 s1)");
    EXPECT_NE(alt1_rmw0.find("REG_DEAD (reg:SI 16 s0)"), std::string::npos) << alt1_rmw0;
    EXPECT_NE(alt1_rmw1.find("REG_DEAD (reg:SI 17 s1)"), std::string::npos) << alt1_rmw1;
    EXPECT_NE(alt1_rmw0.find("REG_EQUIV (mem:SI (reg:SI 18 s2))"), std::string::npos) << alt1_rmw0;
  }

  // Negative 1: non-call-crossing RMW emits no intra-block birthing choice.
  {
    RtlControlFlowGraph cfg = build_multi_block_cfg(/*include_call=*/false, /*kill_in_b1=*/true,
                                                    /*use_fp_reg_with_fp_needed=*/false);
    std::vector<ChoicePoint> choices;
    ApplyStage2BirthingSplitChoices(&cfg, o2_prof, {}, &choices);
    for (const ChoicePoint& cp : choices) {
      EXPECT_NE(cp.debug_label, "s2_intra_birthing_rmw_b1");
    }
  }

  // Negative 2: live-out callee-saved RMW (not killed in B1) emits no choice.
  {
    RtlControlFlowGraph cfg = build_multi_block_cfg(/*include_call=*/true, /*kill_in_b1=*/false,
                                                    /*use_fp_reg_with_fp_needed=*/false);
    std::vector<ChoicePoint> choices;
    ApplyStage2BirthingSplitChoices(&cfg, o2_prof, {}, &choices);
    for (const ChoicePoint& cp : choices) {
      EXPECT_NE(cp.debug_label, "s2_intra_birthing_rmw_b1");
    }
  }

  // Negative 3: `$30` (`$fp`) when `frame_pointer_needed = true` emits no choice.
  {
    RtlControlFlowGraph cfg = build_multi_block_cfg(/*include_call=*/true, /*kill_in_b1=*/true,
                                                    /*use_fp_reg_with_fp_needed=*/true);
    std::vector<ChoicePoint> choices;
    ApplyStage2BirthingSplitChoices(&cfg, o2_prof, {}, &choices);
    for (const ChoicePoint& cp : choices) {
      EXPECT_NE(cp.debug_label, "s2_intra_birthing_rmw_b1");
    }
  }

  // Negative 4: register-only consumer (no dying memory store) emits no choice.
  {
    RtlControlFlowGraph cfg =
        build_multi_block_cfg(/*include_call=*/true, /*kill_in_b1=*/true,
                              /*use_fp_reg_with_fp_needed=*/false, /*kill_by_mem_store=*/false);
    std::vector<ChoicePoint> choices;
    ApplyStage2BirthingSplitChoices(&cfg, o2_prof, {}, &choices);
    for (const ChoicePoint& cp : choices) {
      EXPECT_NE(cp.debug_label, "s2_intra_birthing_rmw_b1");
    }
  }
}

TEST(SchedStage0AttributionTest,
     OutOfUnsignedImmConstSiBitwiseDyingSpillStoreBeforeCallPositiveAndNegative) {
  // Mirrors `config/mips/mips.h:1507-1508` (`SMALL_INT_UNSIGNED` = `0..65535`),
  // `config/mips/mips.c:364-372` (`uns_arith_operand`),
  // `config/mips/mips.md:1889-2000` (`anddi3_internal1`, `iorsi3`, `iordi3`,
  // `xorsi3`, `xordi3_immed`), and `optabs.c:expand_binop`:
  // 1. Positive (`SImode`): out-of-`SMALL_INT_UNSIGNED` `const_int -2147483648`
  //    loaded into call-used `v0`, consumed by `xor:SI` into `v0`,
  //    output-reloaded to a proven spill slot `[sp+44]` before a clobbering
  //    `CALL_INSN`, attaches `(REG_DEAD (reg:SI 2 v0))` onto the `xor:SI`.
  // 2. Negative 1 (`SImode`): in-range `const_int 255` (`0..65535`) does NOT
  //    attach `(REG_DEAD v0)`.
  // 3. Negative 2 (`SImode`): storing `v0` to a non-spill user memory address
  //    instead of a proven spill slot does NOT attach `(REG_DEAD v0)`.
  // 4. `DImode` (`gp64` `-mips3` vs `!gp64` `-mips1`): under `-mips3`,
  //    `xordi3_immed` accepts `'K'` (`0..65535`), so `const_int 255` does NOT
  //    attach `(REG_DEAD (reg:DI 2 v0))`, whereas `const_int 70000` (out of
  //    `'K'`) and `iordi3` (`const_int 255`, no `'K'` pattern) DO attach it;
  //    under `!gp64` (`-mips1`), `xordi3` has no `'K'` pattern so even
  //    `const_int 255` attaches `(REG_DEAD (reg:DI 2 v0))`.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"}};
  const CompilationProfile o2_mips3{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips3", "-funsigned-char", "-Wa,-O2"}};

  auto run_case = [&](int64_t const_val, bool store_to_proven_spill) -> std::string {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 96;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -96)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 88))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 84))) (reg:SI 30 $fp))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80))) (reg:SI 23 s7))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))) (reg:SI 22 s6))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))) (reg:SI 21 s5))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))) (reg:SI 20 s4))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))) (reg:SI 19 s3))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 18 s2))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))) (reg:SI 17 s1))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 4 a0))");
    b0.AddPatternOnly("(set (reg:SI 17 s1) (reg:SI 5 a1))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (const_int " + std::to_string(const_val) + "))");
    const size_t xor_idx = b0.instructions.size();
    b0.AddPatternOnly("(set (reg:SI 2 v0) (xor:SI (reg:SI 16 s0) (reg:SI 2 v0)))");
    if (store_to_proven_spill) {
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 2 v0))");
    } else {
      b0.AddPatternOnly("(set (mem:SI (reg:SI 17 s1)) (reg:SI 2 v0))");
    }
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI "
        "(\"callee_fn\"))) (const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    if (store_to_proven_spill) {
      b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))");
      b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 8 t0)))");
    }
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 88))))");
    b0.AddPatternOnly("(set (reg:SI 30 $fp) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 84))))");
    b0.AddPatternOnly("(set (reg:SI 23 s7) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80))))");
    b0.AddPatternOnly("(set (reg:SI 22 s6) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))))");
    b0.AddPatternOnly("(set (reg:SI 21 s5) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))))");
    b0.AddPatternOnly("(set (reg:SI 20 s4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))))");
    b0.AddPatternOnly("(set (reg:SI 19 s3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))))");
    b0.AddPatternOnly("(set (reg:SI 18 s2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))))");
    b0.AddPatternOnly("(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))))");
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 96)))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[0].instructions[xor_idx];
  };

  auto run_di_case = [&](const CompilationProfile& prof, std::string_view op_name,
                         int64_t const_val) -> std::string {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 96;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -96)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 88))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 84))) (reg:SI 30 $fp))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80))) (reg:SI 23 s7))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))) (reg:SI 22 s6))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))) (reg:SI 21 s5))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))) (reg:SI 20 s4))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))) (reg:SI 19 s3))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 18 s2))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))) (reg:SI 17 s1))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (reg:DI 16 s0) (reg:DI 4 a0))");
    b0.AddPatternOnly("(set (reg:DI 2 v0) (const_int " + std::to_string(const_val) + "))");
    const size_t op_idx = b0.instructions.size();
    b0.AddPatternOnly(
        absl::StrCat("(set (reg:DI 2 v0) (", op_name, ":DI (reg:DI 16 s0) (reg:DI 2 v0)))"));
    b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:DI 2 v0))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 2 v0) (call (mem:SI (symbol_ref:SI "
        "(\"callee_fn\"))) (const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly("(set (reg:DI 8 t0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 40))))");
    b0.AddPatternOnly("(set (reg/i:DI 2 v0) (plus:DI (reg:DI 2 v0) (reg:DI 8 t0)))");
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b0.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 88))))");
    b0.AddPatternOnly("(set (reg:SI 30 $fp) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 84))))");
    b0.AddPatternOnly("(set (reg:SI 23 s7) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80))))");
    b0.AddPatternOnly("(set (reg:SI 22 s6) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))))");
    b0.AddPatternOnly("(set (reg:SI 21 s5) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))))");
    b0.AddPatternOnly("(set (reg:SI 20 s4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))))");
    b0.AddPatternOnly("(set (reg:SI 19 s3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))))");
    b0.AddPatternOnly("(set (reg:SI 18 s2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))))");
    b0.AddPatternOnly("(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))))");
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 96)))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[0].instructions[op_idx];
  };

  const std::string pos = run_case(-2147483648LL, /*store_to_proven_spill=*/true);
  EXPECT_NE(pos.find("REG_DEAD (reg:SI 2 v0)"), std::string::npos) << pos;

  const std::string neg_in_range = run_case(255, /*store_to_proven_spill=*/true);
  EXPECT_EQ(neg_in_range.find("REG_DEAD (reg:SI 2 v0)"), std::string::npos) << neg_in_range;

  const std::string neg_non_spill = run_case(-2147483648LL, /*store_to_proven_spill=*/false);
  EXPECT_EQ(neg_non_spill.find("REG_DEAD (reg:SI 2 v0)"), std::string::npos) << neg_non_spill;

  const std::string di_gp64_xor_in_k = run_di_case(o2_mips3, "xor", 255);
  EXPECT_EQ(di_gp64_xor_in_k.find("REG_DEAD (reg:DI 2 v0)"), std::string::npos) << di_gp64_xor_in_k;

  const std::string di_gp64_xor_out_k = run_di_case(o2_mips3, "xor", 70000);
  EXPECT_NE(di_gp64_xor_out_k.find("REG_DEAD (reg:DI 2 v0)"), std::string::npos)
      << di_gp64_xor_out_k;

  const std::string di_gp64_ior_in_k = run_di_case(o2_mips3, "ior", 255);
  EXPECT_NE(di_gp64_ior_in_k.find("REG_DEAD (reg:DI 2 v0)"), std::string::npos) << di_gp64_ior_in_k;

  const std::string di_gp32_xor_in_k = run_di_case(o2_prof, "xor", 255);
  EXPECT_NE(di_gp32_xor_in_k.find("REG_DEAD (reg:DI 2 v0)"), std::string::npos) << di_gp32_xor_in_k;
}

TEST(SchedStage0AttributionTest,
     SynthesizeStage0PostReloadMemRegEquivNotesSkipsReloadSpillUseMemPositiveAndNegative) {
  // Mirrors `reload1.c:2928-2934` (`eliminate_regs`) + `local-alloc.c:990-1000`
  // (`update_equiv_regs`): a reload-emitted `(use (mem ...))` targeting a
  // proven stack spill slot is a post-`update_equiv_regs` frame step and must
  // NOT suppress Rule A `REG_EQUIV (mem ...)` on an unrelated store, whereas a
  // non-spill `(use (mem ...))` or aliasing load MUST still suppress it.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips1", "-funsigned-char"}};
  enum class InterveningKind { kSpillUse, kNonSpillUse, kAliasingLoad };
  auto run_case = [&](InterveningKind kind) -> std::string {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_size_bytes = 96;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -96)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 88))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 84))) (reg:SI 30 $fp))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80))) (reg:SI 23 s7))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))) (reg:SI 22 s6))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))) (reg:SI 21 s5))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))) (reg:SI 20 s4))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))) (reg:SI 19 s3))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 18 s2))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))) (reg:SI 17 s1))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))) (reg:SI 16 s0))");
    b0.AddPatternOnly(
        "(set (reg:SI 22 s6) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    // Prove `44($sp)` as a reload spill slot via spill store + call + reload load.
    b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 5 a1) (const_int 1)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 2 v0))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DF 32 $f0) (call (mem:SI (symbol_ref:SI (\"callee_fn\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    const size_t def_idx = b0.instructions.size();
    b0.AddPatternOnly(
        "(set (reg:DF 36 $f4) (plus:DF (reg:DF 32 $f0) (reg:DF 32 $f0))) "
        "(expr_list:REG_DEAD (reg:DF 32 $f0) (nil))");
    if (kind == InterveningKind::kSpillUse) {
      b0.AddPatternOnly("(use (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))");
    } else if (kind == InterveningKind::kNonSpillUse) {
      b0.AddPatternOnly("(use (mem:DF (plus:SI (reg:SI 22 s6) (const_int 16))))");
    } else {
      b0.AddPatternOnly("(set (reg:DF 40 $f8) (mem:DF (plus:SI (reg:SI 22 s6) (const_int 16))))");
      b0.AddPatternOnly(
          "(set (reg:DF 40 $f8) (plus:DF (reg:DF 40 $f8) (reg:DF 40 $f8))) "
          "(expr_list:REG_DEAD (reg:DF 40 $f8) (nil))");
    }
    b0.AddPatternOnly(
        "(set (mem:DF (plus:SI (reg:SI 22 s6) (const_int 16))) (reg:DF 36 $f4)) "
        "(expr_list:REG_DEAD (reg:DF 36 $f4) (nil))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))");
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (const_int 7))) "
        "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (nil))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))))");
    b0.AddPatternOnly("(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))))");
    b0.AddPatternOnly("(set (reg:SI 18 s2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))))");
    b0.AddPatternOnly("(set (reg:SI 19 s3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))))");
    b0.AddPatternOnly("(set (reg:SI 20 s4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))))");
    b0.AddPatternOnly("(set (reg:SI 21 s5) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))))");
    b0.AddPatternOnly("(set (reg:SI 22 s6) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))))");
    b0.AddPatternOnly("(set (reg:SI 23 s7) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80))))");
    b0.AddPatternOnly("(set (reg:SI 30 $fp) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 84))))");
    b0.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 88))))");
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 96)))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    SynthesizeStage0PostReloadMemRegEquivNotes(&cfg, df, o2_prof);
    return cfg.rpo_blocks[0].instructions[def_idx];
  };

  const std::string pos = run_case(InterveningKind::kSpillUse);
  EXPECT_NE(pos.find("REG_EQUIV (mem:DF (plus:SI (reg:SI 22 s6) (const_int 16)))"),
            std::string::npos)
      << pos;

  const std::string neg_use = run_case(InterveningKind::kNonSpillUse);
  EXPECT_EQ(neg_use.find("REG_EQUIV"), std::string::npos) << neg_use;

  const std::string neg_load = run_case(InterveningKind::kAliasingLoad);
  EXPECT_EQ(neg_load.find("REG_EQUIV"), std::string::npos) << neg_load;
}

TEST(SchedStage0AttributionTest,
     ApplyStage2BirthingSplitChoicesSingleBlockCalleeSavedAndPreCallFpRmwPositiveAndNegative) {
  // Mirrors `flow.c:1606-1615, 2506-2515` + `local-alloc.c:1295, 1722-1870`:
  // - Positive 1: single-block function (`!has_cfg_pred && !has_cfg_succ`) with
  //   a callee-saved GPR (`$s0`) RMW chain crossing a LATER `CALL_INSN`
  //   (`saw_call_after_s`) and dying in a pure non-copy ALU op after a store
  //   emits `s2_intra_birthing_rmw_b0` and splits `$s0` on `alt = 1`.
  // - Positive 2: pre-call call-used FP (`$f2`) ALU self-RMW chain dying at a
  //   pure non-copy ALU reader before a clobbering `CALL_INSN` emits
  //   `s2_intra_birthing_rmw_b0` and splits `$f2` on `alt = 1`.
  // - Negative 1: callee-saved GPR RMW chain with NO `CALL_INSN` before or
  //   after in the block emits NO `s2_intra_birthing_rmw_b0`.
  // - Negative 2: pre-call call-used FP self-RMW dying in a pure copy (not a
  //   non-copy ALU op) emits NO `s2_intra_birthing_rmw_b0`.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips1", "-funsigned-char"}};
  auto make_base_single_block = []() {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {16, 17, 31};
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -64)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))) (reg:SI 17 s1))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 16 s0))");
    return cfg;
  };
  auto finish_single_block = [](RtlControlFlowGraph* cfg) {
    RtlBasicBlock& b0 = cfg->rpo_blocks[0];
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))))");
    b0.AddPatternOnly("(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))))");
    b0.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))))");
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 64)))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
  };

  // Positive 1 & Negative 1: single-block callee-saved `$s0` RMW with vs without later call.
  auto run_callee_saved = [&](bool with_later_call) {
    RtlControlFlowGraph cfg = make_base_single_block();
    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.AddPatternOnly(
        "(set (reg:SI 17 s1) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 4 a0) (const_int 3)))");
    const size_t rmw_idx = b0.instructions.size();
    b0.AddPatternOnly("(set (reg:SI 16 s0) (xor:SI (reg:SI 16 s0) (const_int 255)))");
    b0.AddPatternOnly("(set (mem:SI (reg:SI 17 s1)) (reg:SI 16 s0))");
    if (with_later_call) {
      b0.AddPatternOnly(
          "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee_fn\"))) "
          "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
      b0.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 16 s0))) "
          "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))");
    } else {
      b0.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 16 s0))) "
          "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 16 s0) (nil)))");
    }
    finish_single_block(&cfg);
    std::vector<ChoicePoint> choices;
    ApplyStage2BirthingSplitChoices(&cfg, o2_prof, {}, &choices);
    return std::make_tuple(cfg, choices, rmw_idx);
  };
  {
    auto [cfg, choices, rmw_idx] = run_callee_saved(/*with_later_call=*/true);
    uint64_t cid = 0;
    for (const ChoicePoint& cp : choices) {
      if (cp.debug_label == "s2_intra_birthing_rmw_b0") cid = cp.choice_id;
    }
    ASSERT_NE(cid, 0u);
    ApplyStage2BirthingSplitChoices(&cfg, o2_prof, {{cid, 1}}, nullptr);
    EXPECT_NE(cfg.rpo_blocks[0].instructions[rmw_idx].find("REG_DEAD (reg:SI 16 s0)"),
              std::string::npos)
        << cfg.rpo_blocks[0].instructions[rmw_idx];
  }
  {
    auto [cfg, choices, rmw_idx] = run_callee_saved(/*with_later_call=*/false);
    for (const ChoicePoint& cp : choices) {
      EXPECT_NE(cp.debug_label, "s2_intra_birthing_rmw_b0");
    }
  }

  // Positive 2 & Negative 2: pre-call call-used FP `$f2` ALU self-RMW chain.
  auto run_precall_fp = [&](bool non_copy_alu_death) {
    RtlControlFlowGraph cfg = make_base_single_block();
    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.AddPatternOnly("(set (reg:DF 34 $f2) (mult:DF (reg:DF 44 $f12) (reg:DF 44 $f12)))");
    const size_t rmw_idx = b0.instructions.size();
    b0.AddPatternOnly("(set (reg:DF 34 $f2) (plus:DF (reg:DF 34 $f2) (reg:DF 46 $f14)))");
    if (non_copy_alu_death) {
      b0.AddPatternOnly(
          "(set (reg:DF 44 $f12) (plus:DF (reg:DF 34 $f2) (reg:DF 46 $f14))) "
          "(expr_list:REG_DEAD (reg:DF 34 $f2) (expr_list:REG_DEAD (reg:DF 46 $f14) (nil)))");
    } else {
      b0.AddPatternOnly(
          "(set (reg:DF 44 $f12) (reg:DF 34 $f2)) "
          "(expr_list:REG_DEAD (reg:DF 34 $f2) (nil))");
    }
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee_fn\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    finish_single_block(&cfg);
    std::vector<ChoicePoint> choices;
    ApplyStage2BirthingSplitChoices(&cfg, o2_prof, {}, &choices);
    return std::make_tuple(cfg, choices, rmw_idx);
  };
  {
    auto [cfg, choices, rmw_idx] = run_precall_fp(/*non_copy_alu_death=*/true);
    uint64_t cid = 0;
    for (const ChoicePoint& cp : choices) {
      if (cp.debug_label == "s2_intra_birthing_rmw_b0") cid = cp.choice_id;
    }
    ASSERT_NE(cid, 0u);
    ApplyStage2BirthingSplitChoices(&cfg, o2_prof, {{cid, 1}}, nullptr);
    EXPECT_NE(cfg.rpo_blocks[0].instructions[rmw_idx].find("REG_DEAD (reg:DF 34 $f2)"),
              std::string::npos)
        << cfg.rpo_blocks[0].instructions[rmw_idx];
  }
  {
    auto [cfg, choices, rmw_idx] = run_precall_fp(/*non_copy_alu_death=*/false);
    for (const ChoicePoint& cp : choices) {
      EXPECT_NE(cp.debug_label, "s2_intra_birthing_rmw_b0");
    }
  }
}

TEST(SchedStage0AttributionTest,
     MemEquivRuleBSkipsInterveningReturnUseBeforeReturnDelaySlotPositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  auto run_case = [&](bool store_in_return_delay_slot, bool clobber_base_before_return) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = true;
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (mem:SI (reg:SI 4 a0)))");
    b0.AddPatternOnly("(set (reg:SI 3 v1) (mem:SI (reg:SI 2 v0)))");
    if (clobber_base_before_return) {
      b0.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    }
    b0.AddPatternOnly("(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");
    if (store_in_return_delay_slot) {
      b0.AddPatternOnly(
          "(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
          "(insn (set (mem:SI (reg:SI 4 a0)) (reg:SI 3 v1)) "
          "(expr_list:REG_DEAD (const_int 0) (expr_list:REG_DEAD (const_int 0) (nil))))])");
    } else {
      b0.AddPatternOnly(
          "(set (mem:SI (reg:SI 4 a0)) (reg:SI 3 v1)) "
          "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 3 v1) (nil)))");
      b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    }
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    SynthesizeStage0PostReloadMemRegEquivNotes(&cfg, df, o2_prof);
    return cfg;
  };

  // Positive: when `dead_s` is in `(return)`'s delay slot, Rule B skips the
  // intervening `(use (reg/i:SI 2 v0)) (REG_DEAD v0)` and attaches both
  // `(REG_EQUIV (mem:SI (reg:SI 4 a0)))` and `(REG_EQUIV (mem:SI (reg:SI 2 v0)))`.
  {
    const RtlControlFlowGraph pos =
        run_case(/*store_in_return_delay_slot=*/true, /*clobber_base_before_return=*/false);
    EXPECT_NE(pos.rpo_blocks[0].instructions[1].find("REG_EQUIV (mem:SI (reg:SI 2 v0))"),
              std::string::npos)
        << pos.FormatSummary();
    EXPECT_NE(pos.rpo_blocks[0].instructions[1].find("REG_EQUIV (mem:SI (reg:SI 4 a0))"),
              std::string::npos)
        << pos.FormatSummary();
  }

  // Negative 1: when `dead_s` is NOT in a `(return)` delay slot, `(REG_DEAD v0)`
  // on the intervening `USE` still invalidates Rule B (`(mem:SI (reg:SI 2 v0))`).
  {
    const RtlControlFlowGraph neg_non_slot =
        run_case(/*store_in_return_delay_slot=*/false, /*clobber_base_before_return=*/false);
    EXPECT_EQ(neg_non_slot.rpo_blocks[0].instructions[1].find("REG_EQUIV (mem:SI (reg:SI 2 v0))"),
              std::string::npos)
        << neg_non_slot.FormatSummary();
  }

  // Negative 2: an intervening real overwrite of `$v0` before the `(return)`
  // delay slot still invalidates Rule B.
  {
    const RtlControlFlowGraph neg_clobber =
        run_case(/*store_in_return_delay_slot=*/true, /*clobber_base_before_return=*/true);
    EXPECT_EQ(neg_clobber.rpo_blocks[0].instructions[1].find("REG_EQUIV (mem:SI (reg:SI 2 v0))"),
              std::string::npos)
        << neg_clobber.FormatSummary();
  }
}

TEST(SchedStage0AttributionTest,
     ReconstructStage0SpilledNoConflictDiRetvalNotesPositiveAndNegative) {
  // Mirrors `optabs.c:2429-2526` + `reload1.c:5641-6679` + `flow.c:957-969`:
  // a spilled `!gp64` `DImode` `no_conflict` sign-extend pair whose `REG_RETVAL`
  // self-move was reloaded into load-then-store of `[sp+off]` receives
  // `(insn_list:REG_RETVAL (expr_list:REG_EQUAL (sign_extend:DI src) (nil)))`
  // on the load (positive), and omits those notes when there is no matching
  // store-back (negative 1) or when `word0` is neither zero-fill nor sign-fill
  // (negative 2).
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  auto run_case = [&](bool include_store_back, bool sign_extend_word0) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = false;
    cfg.sideband.frame_size_bytes = 96;
    cfg.sideband.outgoing_args_size = 16;
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -96)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 92))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 88))) (reg:SI 30 $fp))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 84))) (reg:SI 23 s7))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80))) (reg:SI 22 s6))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))) (reg:SI 21 s5))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))) (reg:SI 20 s4))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))) (reg:SI 19 s3))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))) (reg:SI 18 s2))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 17 s1))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 4 a0))");
    if (sign_extend_word0) {
      b0.AddPatternOnly(
          "(set (reg:SI 10 t2) (ashiftrt:SI (reg:SI 4 a0) (const_int 31))) "
          "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
      b0.AddPatternOnly(
          "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:SI 10 t2)) "
          "(expr_list:REG_DEAD (reg:SI 10 t2) (nil))");
    } else {
      b0.AddPatternOnly("(set (reg:SI 10 t2) (const_int 7))");
      b0.AddPatternOnly(
          "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:SI 10 t2)) "
          "(expr_list:REG_DEAD (reg:SI 10 t2) (nil))");
    }
    b0.AddPatternOnly("(set (reg:DI 8 t0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 40))))");
    if (include_store_back) {
      b0.AddPatternOnly(
          "(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:DI 8 t0)) "
          "(expr_list:REG_DEAD (reg:DI 8 t0) (nil))");
    }
    b0.AddPatternOnly("(set (reg:DI 2 v0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 40))))");
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b0.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 92))))");
    b0.AddPatternOnly("(set (reg:SI 30 $fp) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 88))))");
    b0.AddPatternOnly("(set (reg:SI 23 s7) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 84))))");
    b0.AddPatternOnly("(set (reg:SI 22 s6) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80))))");
    b0.AddPatternOnly("(set (reg:SI 21 s5) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))))");
    b0.AddPatternOnly("(set (reg:SI 20 s4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))))");
    b0.AddPatternOnly("(set (reg:SI 19 s3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))))");
    b0.AddPatternOnly("(set (reg:SI 18 s2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))))");
    b0.AddPatternOnly("(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))))");
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 96)))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    ReconstructStage0ReloadSubregSpillMemUses(&cfg, o2_prof);
    return cfg.FormatSummary();
  };

  {
    const std::string pos = run_case(/*include_store_back=*/true, /*sign_extend_word0=*/true);
    EXPECT_NE(pos.find("(set (reg:DI 8 t0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 40)))) "
                       "(insn_list:REG_RETVAL (expr_list:REG_EQUAL (sign_extend:DI (reg:SI 4 a0)) "
                       "(nil)))"),
              std::string::npos)
        << pos;
  }
  {
    const std::string neg_no_store =
        run_case(/*include_store_back=*/false, /*sign_extend_word0=*/true);
    EXPECT_EQ(neg_no_store.find("REG_RETVAL"), std::string::npos) << neg_no_store;
  }
  {
    const std::string neg_non_ext =
        run_case(/*include_store_back=*/true, /*sign_extend_word0=*/false);
    EXPECT_EQ(neg_non_ext.find("REG_RETVAL"), std::string::npos) << neg_non_ext;
  }
}

TEST(SchedStage0AttributionTest, CrossBlockSingleDefSymbolAndConstIntRegEquivPositiveAndNegative) {
  // Mirrors `cse.c:6497-6505, 6923-6935` + `local-alloc.c:1019-1082`: a
  // cross-block single-def GPR `symbol_ref` or `const_int` load with
  // `total_reads >= 2` (`reg_n_refs >= 3`, so `local-alloc` doubles
  // `reg_live_length` without substituting/deleting the init insn) receives
  // `REG_EQUIV` (positive), whereas `total_reads == 1` or multi-def does NOT
  // (negative).
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  auto run_const_case = [&](const std::string& rhs_expr, bool two_reads, bool multi_def) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 31};
    cfg.rpo_blocks.resize(3);

    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1, 2};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) " + rhs_expr + ")");
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L2) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b0.SyncRtlInsnsFromInstructions();

    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.predecessors = {0};
    b1.successors = {2};
    if (two_reads) {
      b1.AddPatternOnly("(set (reg:SI 4 a0) (reg:SI 16 s0))");
    }
    if (multi_def) {
      b1.AddPatternOnly("(set (reg:SI 16 s0) (const_int 0))");
    }
    b1.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    b1.SyncRtlInsnsFromInstructions();

    auto& b2 = cfg.rpo_blocks[2];
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0, 1};
    b2.AddPatternOnly(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 16 s0) (const_int 4))) "
        "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    b2.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))");
    b2.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 32)))");
    b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b2.SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    SynthesizeStage0PostReloadMemRegEquivNotes(&cfg, df, o2_prof);
    return cfg.rpo_blocks[0].instructions[3];
  };

  // Positive 1: `symbol_ref` with 2 cross-block reads receives `REG_EQUIV`.
  {
    const std::string pos_sym =
        run_const_case("(symbol_ref:SI (\"g_sym\"))", /*two_reads=*/true, /*multi_def=*/false);
    EXPECT_NE(pos_sym.find("REG_EQUIV (symbol_ref:SI (\"g_sym\"))"), std::string::npos) << pos_sym;
  }
  // Positive 2: `const_int` with 2 cross-block reads receives `REG_EQUIV`.
  {
    const std::string pos_ci =
        run_const_case("(const_int 100000)", /*two_reads=*/true, /*multi_def=*/false);
    EXPECT_NE(pos_ci.find("REG_EQUIV (const_int 100000)"), std::string::npos) << pos_ci;
  }
  // Negative 1: single read (`total_reads == 1`) does NOT attach `REG_EQUIV`.
  {
    const std::string neg_one_read =
        run_const_case("(symbol_ref:SI (\"g_sym\"))", /*two_reads=*/false, /*multi_def=*/false);
    EXPECT_EQ(neg_one_read.find("REG_EQUIV"), std::string::npos) << neg_one_read;
  }
  // Negative 2: multi-def (`s0` redefined in B1) does NOT attach `REG_EQUIV`.
  {
    const std::string neg_multi_def =
        run_const_case("(symbol_ref:SI (\"g_sym\"))", /*two_reads=*/true, /*multi_def=*/true);
    EXPECT_EQ(neg_multi_def.find("REG_EQUIV"), std::string::npos) << neg_multi_def;
  }
}

TEST(SchedStage0AttributionTest, ApplyStage0SpeculativeCallArgsChoicePositiveAndNegative) {
  // Mirrors `jump.c:434-465` + `sched.c`: trailing unmodified O32 args saved
  // into callee-saved regs hoisted ahead of `sw $ra` emit a `K + 1`-alternative
  // Stage-0 ChoicePoint keyed by `scope.hard_regs` (`alt = 0` preserves all `K`,
  // `alt = 1..K` strips trailing args from `call_fusage`, removes call
  // `REG_DEAD`, and restores `REG_DEAD` on copy insns unless consumed by a
  // subsequent same-run move). `-O1`, non-hoisted saves, and `higher_arg_written`
  // emit no ChoicePoint (negatives).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000"}};
  auto make_cfg = [](bool hoist_saves, bool write_a2_after_a1, bool post_call_move_a1) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 31};
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))");
    if (!hoist_saves) {
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 31 ra))");
    }
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 5 a1))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 17 s1))");
    b0.AddPatternOnly("(set (reg:SI 17 s1) (reg:SI 6 a2))");
    b0.AddPatternOnly("(set (reg:SI 4 a0) (const_int 1))");
    if (write_a2_after_a1) {
      b0.AddPatternOnly("(set (reg:SI 6 a2) (const_int 2))");
    }
    if (hoist_saves) {
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 31 ra))");
    }
    const size_t call_idx = b0.instructions.size();
    b0.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] ) (expr_list:REG_DEAD (reg:SI 6 a2) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil)))");
    if (post_call_move_a1) {
      b0.AddPatternOnly("(set (reg:SI 5 a1) (reg:SI 16 s0))");
    }
    b0.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 32)))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    b0.rtl_insns[call_idx].has_explicit_call_fusage = true;
    b0.rtl_insns[call_idx].call_fusage = {
        RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 6)),
        RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 5)),
        RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4)),
    };
    return std::make_pair(std::move(cfg), call_idx);
  };

  // Positive 1: 2 speculative trailing args (`a1, a2`) emit 3-alt ChoicePoint
  // with `hard_regs = {5, 6}`; `alt = 0` keeps both, `alt = 2` strips both from
  // `call_fusage` and call `REG_DEAD` and restores `REG_DEAD` onto copies.
  {
    auto [cfg0, call_idx] = make_cfg(/*hoist_saves=*/true, /*write_a2=*/false, /*post_a1=*/false);
    std::vector<ChoicePoint> choices;
    ApplyStage0FinalNoteChoices(&cfg0, o2_prof, /*assignments=*/{}, &choices);
    ASSERT_EQ(choices.size(), 1u);
    EXPECT_EQ(choices[0].num_alternatives, 3u);
    EXPECT_EQ(choices[0].scope.hard_regs, (absl::btree_set<int>{5, 6}));
    EXPECT_EQ(cfg0.rpo_blocks[0].rtl_insns[call_idx].call_fusage.size(), 3u);

    auto [cfg2, call_idx2] = make_cfg(/*hoist_saves=*/true, /*write_a2=*/false, /*post_a1=*/false);
    StageAssignments alt2;
    alt2[choices[0].choice_id] = 2;
    ApplyStage0FinalNoteChoices(&cfg2, o2_prof, alt2, /*out_choices=*/nullptr);
    ASSERT_EQ(cfg2.rpo_blocks[0].rtl_insns[call_idx2].call_fusage.size(), 1u);
    EXPECT_EQ(cfg2.rpo_blocks[0].instructions[call_idx2].find("REG_DEAD"), std::string::npos);
    EXPECT_NE(cfg2.rpo_blocks[0].instructions[2].find("REG_DEAD (reg:SI 5 a1)"), std::string::npos);
    EXPECT_NE(cfg2.rpo_blocks[0].instructions[4].find("REG_DEAD (reg:SI 6 a2)"), std::string::npos);
  }

  // Positive 2 (`jump.c:452-463` guard): when a post-call same-run move
  // `(set a1 s0)` follows the call, `alt = 2` does NOT re-attach `REG_DEAD(a1)`
  // on `(set s0 a1)` (still attaches `REG_DEAD(a2)` on `(set s1 a2)`).
  {
    auto [cfg_probe, _] = make_cfg(/*hoist_saves=*/true, /*write_a2=*/false, /*post_a1=*/true);
    std::vector<ChoicePoint> choices;
    ApplyStage0FinalNoteChoices(&cfg_probe, o2_prof, {}, &choices);
    ASSERT_EQ(choices.size(), 1u);
    auto [cfg2, _2] = make_cfg(/*hoist_saves=*/true, /*write_a2=*/false, /*post_a1=*/true);
    StageAssignments alt2;
    alt2[choices[0].choice_id] = 2;
    ApplyStage0FinalNoteChoices(&cfg2, o2_prof, alt2, nullptr);
    EXPECT_EQ(cfg2.rpo_blocks[0].instructions[2].find("REG_DEAD"), std::string::npos);
    EXPECT_NE(cfg2.rpo_blocks[0].instructions[4].find("REG_DEAD (reg:SI 6 a2)"), std::string::npos);
  }

  // Negatives: `-O1` (`!RunsSched2()`), saves after `sw $ra`, and
  // `higher_arg_written` (`a2` explicitly written) emit NO ChoicePoint.
  {
    auto [cfg_o1, _1] = make_cfg(/*hoist_saves=*/true, /*write_a2=*/false, /*post_a1=*/false);
    std::vector<ChoicePoint> c1;
    ApplyStage0FinalNoteChoices(&cfg_o1, o1_prof, {}, &c1);
    EXPECT_TRUE(c1.empty());

    auto [cfg_no_hoist, _2] =
        make_cfg(/*hoist_saves=*/false, /*write_a2=*/false, /*post_a1=*/false);
    std::vector<ChoicePoint> c2;
    ApplyStage0FinalNoteChoices(&cfg_no_hoist, o2_prof, {}, &c2);
    EXPECT_TRUE(c2.empty());

    auto [cfg_hi, _3] = make_cfg(/*hoist_saves=*/true, /*write_a2=*/true, /*post_a1=*/false);
    std::vector<ChoicePoint> c3;
    ApplyStage0FinalNoteChoices(&cfg_hi, o2_prof, {}, &c3);
    EXPECT_TRUE(c3.empty());

    // Outgoing stack arguments (`call_arg_bytes > 16`) occupy all register arg
    // slots under O32 ABI, so trailing `$a0-$a3` in `call_fusage` are real.
    auto [cfg_stack_args, call_i_stack] =
        make_cfg(/*hoist_saves=*/true, /*write_a2=*/false, /*post_a1=*/false);
    cfg_stack_args.rpo_blocks[0].instructions[call_i_stack] =
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 24)) "
        "(clobber (reg:SI 31 ra)) ] )";
    cfg_stack_args.rpo_blocks[0].rtl_insns[call_i_stack].canonical_pattern =
        cfg_stack_args.rpo_blocks[0].instructions[call_i_stack];
    std::vector<ChoicePoint> c4;
    ApplyStage0FinalNoteChoices(&cfg_stack_args, o2_prof, {}, &c4);
    EXPECT_TRUE(c4.empty());
  }
}

TEST(SchedStage0AttributionTest, SynthesizeStage0ConstRegEquivCycleAnnulledSlotAndSingleBlock) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  // Positive 1 vs Negative 1: cross-block constant (`label_ref`) on a directed
  // loop cycle without explicit `REG_DEAD` gets `REG_EQUIV` (positive), whereas
  // an acyclic diamond DAG without `REG_DEAD` does NOT (negative).
  {
    RtlControlFlowGraph loop_cfg;
    loop_cfg.pass = RtlPassKind::kDbr;
    loop_cfg.rpo_blocks.resize(3);
    loop_cfg.rpo_blocks[0].id = 0;
    loop_cfg.rpo_blocks[0].successors = {1};
    loop_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 8 t0) (label_ref L1))");
    loop_cfg.rpo_blocks[1].id = 1;
    loop_cfg.rpo_blocks[1].has_label = true;
    loop_cfg.rpo_blocks[1].predecessors = {0, 1};
    loop_cfg.rpo_blocks[1].successors = {1, 2};
    loop_cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 9 t1) (plus:SI (reg:SI 8 t0) (reg:SI 4 a0)))");
    loop_cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int -1)))");
    loop_cfg.rpo_blocks[1].AddPatternOnly(
        "(set (pc) (if_then_else (ne:SI (reg:SI 4 a0) (const_int 0)) (label_ref L1) (pc)))");
    loop_cfg.rpo_blocks[2].id = 2;
    loop_cfg.rpo_blocks[2].predecessors = {1};
    loop_cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 9 t1))");
    loop_cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
    loop_cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    const HardRegDataflowResult df_loop = RunHardRegDataflow(loop_cfg, &o2_prof);
    SynthesizeStage0PostReloadMemRegEquivNotes(&loop_cfg, df_loop, o2_prof);
    EXPECT_NE(loop_cfg.rpo_blocks[0].instructions[0].find("REG_EQUIV (label_ref L1)"),
              std::string::npos)
        << loop_cfg.FormatSummary();

    RtlControlFlowGraph dag_cfg;
    dag_cfg.pass = RtlPassKind::kDbr;
    dag_cfg.rpo_blocks.resize(4);
    dag_cfg.rpo_blocks[0].id = 0;
    dag_cfg.rpo_blocks[0].successors = {2, 1};
    dag_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 8 t0) (const_int 42))");
    dag_cfg.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L2) (pc)))");
    dag_cfg.rpo_blocks[1].id = 1;
    dag_cfg.rpo_blocks[1].predecessors = {0};
    dag_cfg.rpo_blocks[1].successors = {3};
    dag_cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 5 a1) (reg:SI 8 t0)))");
    dag_cfg.rpo_blocks[1].AddPatternOnly("(set (pc) (label_ref L3))");
    dag_cfg.rpo_blocks[2].id = 2;
    dag_cfg.rpo_blocks[2].has_label = true;
    dag_cfg.rpo_blocks[2].predecessors = {0};
    dag_cfg.rpo_blocks[2].successors = {3};
    dag_cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    dag_cfg.rpo_blocks[3].id = 3;
    dag_cfg.rpo_blocks[3].has_label = true;
    dag_cfg.rpo_blocks[3].predecessors = {1, 2};
    dag_cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:SI 2 v0))");
    dag_cfg.rpo_blocks[3].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    const HardRegDataflowResult df_dag = RunHardRegDataflow(dag_cfg, &o2_prof);
    SynthesizeStage0PostReloadMemRegEquivNotes(&dag_cfg, df_dag, o2_prof);
    EXPECT_EQ(dag_cfg.rpo_blocks[0].instructions[0].find("REG_EQUIV"), std::string::npos)
        << dag_cfg.FormatSummary();
  }

  // Positive 2 vs Negative 2 (`reorg.c:1178, 1209, 1522`): loop-hoisted
  // constant whose sole cycle read lives inside an annulled branch-likely delay
  // slot (`jump_insn/u` + `insn/s`) receives `REG_EQUIV` (positive), whereas a
  // loop accumulator whose update lives in that annulled delay slot
  // (`(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) ...))`) is multi-def and MUST
  // NOT receive `REG_EQUIV` (negative).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(3);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 8 t0) (const_int 99))");
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].has_label = true;
    cfg.rpo_blocks[1].predecessors = {0, 1};
    cfg.rpo_blocks[1].successors = {1, 2};
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int -1)))");
    cfg.rpo_blocks[1].AddPatternOnly(
        "(sequence[ (jump_insn/u (set (pc) (if_then_else (ne:SI (reg:SI 4 a0) (const_int 0)) "
        "(label_ref L1) (pc)))) "
        "(insn/s (set (reg:SI 9 t1) (plus:SI (reg:SI 9 t1) (reg:SI 8 t0)))) ] )");
    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].predecessors = {1};
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 9 t1))");
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    SynthesizeStage0PostReloadMemRegEquivNotes(&cfg, df, o2_prof);
    EXPECT_NE(cfg.rpo_blocks[0].instructions[0].find("REG_EQUIV (const_int 99)"), std::string::npos)
        << cfg.FormatSummary();

    RtlControlFlowGraph accum_cfg;
    accum_cfg.pass = RtlPassKind::kDbr;
    accum_cfg.rpo_blocks.resize(3);
    accum_cfg.rpo_blocks[0].id = 0;
    accum_cfg.rpo_blocks[0].successors = {1};
    accum_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 8 t0) (const_int 0))");
    accum_cfg.rpo_blocks[1].id = 1;
    accum_cfg.rpo_blocks[1].has_label = true;
    accum_cfg.rpo_blocks[1].predecessors = {0, 1};
    accum_cfg.rpo_blocks[1].successors = {1, 2};
    accum_cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int -1)))");
    accum_cfg.rpo_blocks[1].AddPatternOnly(
        "(sequence[ (jump_insn/u (set (pc) (if_then_else (ne:SI (reg:SI 4 a0) (const_int 0)) "
        "(label_ref L1) (pc)))) "
        "(insn/s (set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (reg:SI 5 a1)))) ] )");
    accum_cfg.rpo_blocks[2].id = 2;
    accum_cfg.rpo_blocks[2].predecessors = {1};
    accum_cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 8 t0))");
    accum_cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
    accum_cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    const HardRegDataflowResult df_acc = RunHardRegDataflow(accum_cfg, &o2_prof);
    SynthesizeStage0PostReloadMemRegEquivNotes(&accum_cfg, df_acc, o2_prof);
    EXPECT_EQ(accum_cfg.rpo_blocks[0].instructions[0].find("REG_EQUIV"), std::string::npos)
        << accum_cfg.FormatSummary();
  }

  // Positive 3 vs Negative 3 (`toplev.c:2956` `RunsCse2()` + `loop.c:1673-1725`):
  // at `-O1` (where post-loop `cse2` does not run), a single cycle read of a
  // loop-hoisted constant without explicit `REG_DEAD` does NOT receive
  // `REG_EQUIV` (negative), whereas `>= 2` cycle reads sharing the hoisted
  // constant DO receive `REG_EQUIV` (positive).
  {
    const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};
    auto build_o1_loop = [](bool two_reads) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kDbr;
      cfg.rpo_blocks.resize(3);
      cfg.rpo_blocks[0].id = 0;
      cfg.rpo_blocks[0].successors = {1};
      cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 8 t0) (const_int 305419896))");
      cfg.rpo_blocks[1].id = 1;
      cfg.rpo_blocks[1].has_label = true;
      cfg.rpo_blocks[1].predecessors = {0, 1};
      cfg.rpo_blocks[1].successors = {1, 2};
      cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 9 t1) (xor:SI (reg:SI 9 t1) (reg:SI 8 t0)))");
      if (two_reads) {
        cfg.rpo_blocks[1].AddPatternOnly(
            "(set (reg:SI 9 t1) (plus:SI (reg:SI 9 t1) (reg:SI 8 t0)))");
      }
      cfg.rpo_blocks[1].AddPatternOnly(
          "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int -1)))");
      cfg.rpo_blocks[1].AddPatternOnly(
          "(set (pc) (if_then_else (ne:SI (reg:SI 4 a0) (const_int 0)) (label_ref L1) (pc)))");
      cfg.rpo_blocks[2].id = 2;
      cfg.rpo_blocks[2].predecessors = {1};
      cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 9 t1))");
      cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
      cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
      return cfg;
    };

    // Mirrors `toplev.c:2857-2905` + `cse.c:6497-6505, 6923-6935` +
    // `loop.c:1708-1713` + `local-alloc.c:1031-1105`: under `-O1`, a single-def
    // loop-hoisted constant read once in the loop cycle carries `REG_EQUIV`.
    RtlControlFlowGraph pos_o1_one = build_o1_loop(/*two_reads=*/false);
    const HardRegDataflowResult df_pos_one = RunHardRegDataflow(pos_o1_one, &o1_prof);
    SynthesizeStage0PostReloadMemRegEquivNotes(&pos_o1_one, df_pos_one, o1_prof);
    EXPECT_NE(pos_o1_one.rpo_blocks[0].instructions[0].find("REG_EQUIV (const_int 305419896)"),
              std::string::npos)
        << pos_o1_one.FormatSummary();

    RtlControlFlowGraph pos_o1 = build_o1_loop(/*two_reads=*/true);
    const HardRegDataflowResult df_pos = RunHardRegDataflow(pos_o1, &o1_prof);
    SynthesizeStage0PostReloadMemRegEquivNotes(&pos_o1, df_pos, o1_prof);
    EXPECT_NE(pos_o1.rpo_blocks[0].instructions[0].find("REG_EQUIV (const_int 305419896)"),
              std::string::npos)
        << pos_o1.FormatSummary();

    // Negative check: when `t0` is redefined inside the loop (multi-def),
    // `local-alloc.c:1031` (`reg_n_sets != 1`) never attaches `REG_EQUIV`.
    RtlControlFlowGraph neg_o1_multidef = build_o1_loop(/*two_reads=*/false);
    neg_o1_multidef.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (const_int 1)))");
    const HardRegDataflowResult df_neg = RunHardRegDataflow(neg_o1_multidef, &o1_prof);
    SynthesizeStage0PostReloadMemRegEquivNotes(&neg_o1_multidef, df_neg, o1_prof);
    EXPECT_EQ(neg_o1_multidef.rpo_blocks[0].instructions[0].find("REG_EQUIV"), std::string::npos)
        << neg_o1_multidef.FormatSummary();
  }
}

TEST(SchedStage0AttributionTest, ApplyStage0FinalNoteChoicesCombineUseAnchorPositiveAndNegative) {
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const CompilationProfile o0_prof{.optimize_level = 0, .c_flags = {"-O0", "-mips2"}};

  auto build_cfg = [](bool access_slot1, bool reload_cmp_before_branch, bool pre_has_use_mem) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 16;  // 2 8-byte slots at sp+4 and sp+12.
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 29, 31}}, {1, {4, 29, 31}}, {2, {3, 29, 31}}};
    cfg.rpo_blocks.resize(3);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))) (reg:SI 4 a0))");
    if (access_slot1) {
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12))) (reg:SI 5 a1))");
    }
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].has_label = true;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].successors = {2};
    if (pre_has_use_mem) {
      cfg.rpo_blocks[1].AddPatternOnly(
          "(use (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12)))) "
          "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12))) (nil))");
    }
    if (reload_cmp_before_branch) {
      cfg.rpo_blocks[1].AddPatternOnly(
          "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))))");
      cfg.rpo_blocks[1].AddPatternOnly(
          "(sequence [(jump_insn (set (pc) (if_then_else (le:SI (reg:SI 8 t0) (const_int 0)) "
          "(label_ref L2) (pc)))) (insn (set (reg:SI 3 v1) (const_int 0)))])");
    } else {
      cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 3 v1) (const_int 0))");
      cfg.rpo_blocks[1].AddPatternOnly(
          "(set (pc) (if_then_else (le:SI (reg:SI 4 a0) (const_int 0)) (label_ref L2) (pc)))");
    }
    cfg.rpo_blocks[1].SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].predecessors = {1};
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 3 v1))");
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[2].SyncRtlInsnsFromInstructions();
    return cfg;
  };

  // Positive 1 (-O1): unaccessed slot sp+12 inserts `(use (mem sp+12))` at B1[0],
  // and `alt == 1` omits it for 1-step CBJ.
  {
    RtlControlFlowGraph cfg0 = build_cfg(/*access_slot1=*/false, /*reload_cmp=*/false, false);
    std::vector<ChoicePoint> choices;
    ApplyStage0FinalNoteChoices(&cfg0, o1_prof, /*assignments=*/{}, &choices);
    auto it = std::find_if(choices.begin(), choices.end(), [](const ChoicePoint& cp) {
      return cp.debug_label == "s0_combine_use_anchors";
    });
    ASSERT_NE(it, choices.end());
    EXPECT_EQ(it->num_alternatives, 2u);
    ASSERT_EQ(cfg0.rpo_blocks[1].instructions.size(), 3u);
    EXPECT_EQ(cfg0.rpo_blocks[1].instructions[0],
              "(use (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12)))) "
              "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12))) (nil))");

    RtlControlFlowGraph cfg1 = build_cfg(/*access_slot1=*/false, /*reload_cmp=*/false, false);
    StageAssignments alt1 = {{it->choice_id, 1}};
    ApplyStage0FinalNoteChoices(&cfg1, o1_prof, alt1, nullptr);
    EXPECT_EQ(cfg1.rpo_blocks[1].instructions.size(), 2u);
  }

  // Positive 2 (-O2): spilled `cmp_r` load before delay-slot branch aligns
  // `(use (mem sp+12))` after the latency-2 load at B1[1] via `kSched2`.
  {
    RtlControlFlowGraph cfg2 = build_cfg(/*access_slot1=*/false, /*reload_cmp=*/true, false);
    std::vector<ChoicePoint> choices;
    ApplyStage0FinalNoteChoices(&cfg2, o2_prof, /*assignments=*/{}, &choices);
    ASSERT_EQ(cfg2.rpo_blocks[1].instructions.size(), 3u);
    EXPECT_NE(cfg2.rpo_blocks[1].instructions[1].find(
                  "(use (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12))))"),
              std::string::npos)
        << cfg2.FormatSummary();
  }

  // Negatives: -O0, all spill slots accessed, or preexisting `(use (mem ...))`.
  for (int mode = 0; mode < 3; ++mode) {
    RtlControlFlowGraph neg = build_cfg(/*access_slot1=*/(mode == 1), false,
                                        /*pre_has_use_mem=*/(mode == 2));
    std::vector<ChoicePoint> choices;
    ApplyStage0FinalNoteChoices(&neg, mode == 0 ? o0_prof : o2_prof, {}, &choices);
    const bool has_cp = std::any_of(choices.begin(), choices.end(), [](const ChoicePoint& cp) {
      return cp.debug_label == "s0_combine_use_anchors";
    });
    EXPECT_FALSE(has_cp) << "mode=" << mode;
  }
}

TEST(SchedStage0AttributionTest,
     ApplyStage0FinalNoteChoicesSpeculativeArgsAndCombineUseAnchorDistinctIds) {
  // Both `ApplyStage0SpeculativeCallArgsChoice` (`0x53306200 << 32`) and
  // `ApplyStage0CombineUseAnchorChoices` (`0x53306300 << 32`) trigger on the
  // same CFG: verify distinct `choice_id`s and independent toggling.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto make_both_cfg = []() {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 32;  // 4 8-byte slots starting at sp+16: 16, 24, 32, 40.
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 31};
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 6, 29, 31}}, {1, {16, 29, 31}}, {2, {2, 29, 31}}};
    cfg.rpo_blocks.resize(3);

    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -48)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 5 a1))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:SI 17 s1))");
    b0.AddPatternOnly("(set (reg:SI 17 s1) (reg:SI 6 a2))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 4 a0))");
    b0.AddPatternOnly("(set (reg:SI 4 a0) (const_int 1))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 31 ra))");
    const size_t call_idx = b0.instructions.size();
    b0.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] ) (expr_list:REG_DEAD (reg:SI 6 a2) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil)))");
    b0.SyncRtlInsnsFromInstructions();
    b0.rtl_insns[call_idx].has_explicit_call_fusage = true;
    b0.rtl_insns[call_idx].call_fusage = {
        RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 6)),
        RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 5)),
        RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4)),
    };

    // Unaccessed 8-byte slot at sp+24 triggers `s0_combine_use_anchors` in B1.
    RtlBasicBlock& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.AddPatternOnly("(set (reg:SI 3 v1) (const_int 0))");
    b1.AddPatternOnly(
        "(set (pc) (if_then_else (le:SI (reg:SI 16 s0) (const_int 0)) (label_ref L2) (pc)))");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock& b2 = cfg.rpo_blocks[2];
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {1};
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 3 v1))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))");
    b2.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 48)))");
    b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b2.SyncRtlInsnsFromInstructions();
    return std::make_pair(std::move(cfg), call_idx);
  };

  auto [cfg_default, call_idx] = make_both_cfg();
  std::vector<ChoicePoint> choices;
  ApplyStage0FinalNoteChoices(&cfg_default, o2_prof, /*assignments=*/{}, &choices);
  auto spec_it = std::find_if(choices.begin(), choices.end(), [](const ChoicePoint& cp) {
    return cp.debug_label.find("s0_spec_call_args") != std::string::npos;
  });
  auto comb_it = std::find_if(choices.begin(), choices.end(), [](const ChoicePoint& cp) {
    return cp.debug_label == "s0_combine_use_anchors";
  });
  ASSERT_NE(spec_it, choices.end());
  ASSERT_NE(comb_it, choices.end());
  EXPECT_NE(spec_it->choice_id, comb_it->choice_id);
  EXPECT_EQ(cfg_default.rpo_blocks[0].rtl_insns[call_idx].call_fusage.size(), 3u);
  EXPECT_EQ(cfg_default.rpo_blocks[1].instructions.size(), 3u);

  // Toggle only `s0_spec_call_args` -> call_fusage shrinks to 1, combine anchor stays!
  {
    auto [cfg_spec_alt, cidx] = make_both_cfg();
    StageAssignments assign = {{spec_it->choice_id, 2}};
    ApplyStage0FinalNoteChoices(&cfg_spec_alt, o2_prof, assign, nullptr);
    EXPECT_EQ(cfg_spec_alt.rpo_blocks[0].rtl_insns[cidx].call_fusage.size(), 1u);
    EXPECT_EQ(cfg_spec_alt.rpo_blocks[1].instructions.size(), 3u);
  }

  // Toggle only `s0_combine_use_anchors` -> combine anchor omitted, call_fusage stays 3!
  {
    auto [cfg_comb_alt, cidx] = make_both_cfg();
    StageAssignments assign = {{comb_it->choice_id, 1}};
    ApplyStage0FinalNoteChoices(&cfg_comb_alt, o2_prof, assign, nullptr);
    EXPECT_EQ(cfg_comb_alt.rpo_blocks[0].rtl_insns[cidx].call_fusage.size(), 3u);
    EXPECT_EQ(cfg_comb_alt.rpo_blocks[1].instructions.size(), 2u);
  }
}

TEST(SchedStage0AttributionTest, ApplyStage0CombineUseAnchorEscapeHardeningAndLeadingLoopNote) {
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};
  auto build_escape_cfg = [](int escape_mode, bool leading_loop_note) {
    // escape_mode: 0 = un-escaped (positive), 1 = address passed to call in $a0,
    //              2 = address stored to memory via (set (mem ...) $t0).
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 16;  // Slots: sp+0 (slot 0), sp+8 (slot 1).
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 29, 31}}, {1, {4, 29, 31}}, {2, {3, 29, 31}}};
    cfg.rpo_blocks.resize(3);

    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))) (reg:SI 4 a0))");
    if (escape_mode == 1) {
      b0.AddPatternOnly("(set (reg:SI 4 a0) (plus:SI (reg:SI 29 sp) (const_int 8)))");
      b0.AddPatternOnly(
          "(parallel[ (call (mem:SI (symbol_ref:SI (\"escape_fn\"))) (const_int 16)) "
          "(clobber (reg:SI 31 ra)) ] )");
    } else if (escape_mode == 2) {
      b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 29 sp) (const_int 8)))");
      b0.AddPatternOnly("(set (mem:SI (reg:SI 5 a1)) (reg:SI 8 t0))");
    }
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.successors = {2};
    if (leading_loop_note) {
      b1.AddPatternOnly("(note NOTE_INSN_LOOP_END)");
    }
    b1.AddPatternOnly("(set (reg:SI 3 v1) (const_int 0))");
    b1.AddPatternOnly(
        "(set (pc) (if_then_else (le:SI (reg:SI 4 a0) (const_int 0)) (label_ref L2) (pc)))");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock& b2 = cfg.rpo_blocks[2];
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {1};
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 3 v1))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.SyncRtlInsnsFromInstructions();
    return cfg;
  };

  // Positive: un-escaped slot 1 emits anchor AFTER leading `(note NOTE_INSN_LOOP_END)`.
  {
    RtlControlFlowGraph pos = build_escape_cfg(/*escape_mode=*/0, /*leading_loop_note=*/true);
    std::vector<ChoicePoint> choices;
    ApplyStage0FinalNoteChoices(&pos, o1_prof, /*assignments=*/{}, &choices);
    EXPECT_TRUE(std::any_of(choices.begin(), choices.end(), [](const ChoicePoint& cp) {
      return cp.debug_label == "s0_combine_use_anchors";
    }));
    ASSERT_EQ(pos.rpo_blocks[1].instructions.size(), 4u) << pos.FormatSummary();
    EXPECT_EQ(pos.rpo_blocks[1].instructions[0], "(note NOTE_INSN_LOOP_END)");
    EXPECT_NE(pos.rpo_blocks[1].instructions[1].find(
                  "(use (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12))))"),
              std::string::npos)
        << pos.FormatSummary();
  }

  // Negative 1 (call escape) & Negative 2 (memory store escape): slot 1 marked accessed.
  for (int mode : {1, 2}) {
    RtlControlFlowGraph neg = build_escape_cfg(mode, /*leading_loop_note=*/false);
    std::vector<ChoicePoint> choices;
    ApplyStage0FinalNoteChoices(&neg, o1_prof, /*assignments=*/{}, &choices);
    EXPECT_FALSE(std::any_of(
        choices.begin(), choices.end(),
        [](const ChoicePoint& cp) { return cp.debug_label == "s0_combine_use_anchors"; }))
        << "escape_mode=" << mode;
    EXPECT_EQ(neg.rpo_blocks[1].instructions.size(), 2u);
  }
}

TEST(SchedStage0AttributionTest, Stage2MemAliasAllEditedNoopAndReloadSpillRmwGuard) {
  const CompilationProfile o2_mips1{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips1", "-G", "0", "-Wa,-O2"}};

  // Part 1 (`CanMemAliasGroupAffectSchedDeps`, `sched.c:834-882`): when every
  // memory access in a block belongs to the same `kLocalStackArray` edit group
  // (`sp+16`, `sp+24`), setting `in_struct = true` on all of them cannot change
  // any dependence edge (negative). Adding an opposing unedited pointer access
  // `(mem:DF (reg:SI 4 a0))` in the same block DOES allow `mem/s` (positive).
  auto has_mem_s_choice = [&](bool with_opposing_ptr_access) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 31};
    cfg.sideband.basic_block_live_at_start[0] = {4, 29, 31, 32, 33};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:DF 34 $f2) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 16))))");
    b0.AddPatternOnly("(set (reg:DF 36 $f4) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24))))");
    b0.AddPatternOnly("(set (reg:DF 34 $f2) (plus:DF (reg:DF 34 $f2) (reg:DF 32 $f0)))");
    b0.AddPatternOnly("(set (reg:DF 36 $f4) (plus:DF (reg:DF 36 $f4) (reg:DF 32 $f0)))");
    b0.AddPatternOnly("(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:DF 34 $f2))");
    b0.AddPatternOnly("(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:DF 36 $f4))");
    if (with_opposing_ptr_access) {
      b0.AddPatternOnly("(set (reg:DF 38 $f6) (mem:DF (reg:SI 4 a0)))");
      b0.AddPatternOnly("(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 32 $f0) (reg:DF 38 $f6)))");
    }
    b0.AddPatternOnly("(use (reg/i:DF 32 $f0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};

    std::vector<ChoicePoint> choices;
    ApplyStage2MemAliasChoices(&cfg, o2_mips1, {}, &choices);
    for (const ChoicePoint& cp : choices) {
      for (size_t alt = 1; alt < cp.num_alternatives; ++alt) {
        RtlControlFlowGraph trial = cfg;
        StageAssignments asgn{{cp.choice_id, alt}};
        ApplyStage2MemAliasChoices(&trial, o2_mips1, asgn, nullptr);
        if (trial.FormatSummary().find("mem/s:DF") != std::string::npos) {
          return true;
        }
      }
    }
    return false;
  };
  EXPECT_FALSE(has_mem_s_choice(/*with_opposing_ptr_access=*/false));
  EXPECT_TRUE(has_mem_s_choice(/*with_opposing_ptr_access=*/true));

  // Part 2 (`IsGeneralCombineRegsRmwSplitCandidate`, `reload1.c:5641, 6490`):
  // an in-place reload spill RMW (`l.d $f2, 16(sp); add.d $f2, $f2, $f0; s.d
  // $f2, 16(sp)` without `REG_DEAD $f2` on the store) must NOT emit a `S2RM`
  // split candidate (negative), whereas adding `(REG_DEAD (reg:DF 34 $f2))` on
  // the store (normal pseudo, not a reload output store) DOES allow `S2RM` (positive).
  auto has_spill_rmw_split = [&](bool store_has_dead) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 31};
    cfg.sideband.basic_block_live_at_start[0] = {29, 31, 32, 33};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:DF 34 $f2) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 16))))");
    b0.AddPatternOnly("(set (reg:DF 34 $f2) (plus:DF (reg:DF 34 $f2) (reg:DF 32 $f0)))");
    b0.AddPatternOnly(store_has_dead ? "(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 16))) "
                                       "(reg:DF 34 $f2)) (expr_list:REG_DEAD (reg:DF 34 $f2) (nil))"
                                     : "(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 16))) "
                                       "(reg:DF 34 $f2))");
    b0.AddPatternOnly("(use (reg/i:DF 32 $f0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};

    std::vector<ChoicePoint> choices;
    ApplyStage2CombineRmwChoices(&cfg, o2_mips1, {}, &choices);
    for (const ChoicePoint& cp : choices) {
      for (size_t alt = 1; alt < cp.num_alternatives; ++alt) {
        RtlControlFlowGraph trial = cfg;
        StageAssignments asgn{{cp.choice_id, alt}};
        ApplyStage2CombineRmwChoices(&trial, o2_mips1, asgn, nullptr);
        if (trial.rpo_blocks[0].instructions[1].find("REG_DEAD (reg:DF 34 $f2)") !=
            std::string::npos) {
          return true;
        }
      }
    }
    return false;
  };
  EXPECT_FALSE(has_spill_rmw_split(/*store_has_dead=*/false));
  EXPECT_TRUE(has_spill_rmw_split(/*store_has_dead=*/true));
}

TEST(SchedStage0AttributionTest, DelaySlotMemRegEquivStolenPastFallthroughPrefix) {
  const CompilationProfile o2_mips2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_stolen_past_prefix = [&](bool eq_branch, bool ft_has_label) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 31};
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    cfg.rpo_blocks.resize(3);

    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {2, 1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    b0.AddPatternOnly(absl::StrCat(
        "(sequence[ (jump_insn (set (pc) (if_then_else (", eq_branch ? "eq" : "ne",
        ":SI (reg:SI 4 a0) (const_int 0)) (label_ref L2) (pc)))) "
        "(insn (set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))))) ] )"));
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = ft_has_label;
    b1.predecessors = {0};
    b1.successors = {2};
    // Prefix load reading/clobbering branch reg `$a0` prevents `reorg` from
    // picking it, so `reorg` stole the subsequent incoming-arg load `(set $s0 [sp+40])`.
    b1.AddPatternOnly("(set (reg:SI 4 a0) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 4))))");
    b1.instructions.push_back(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 4 a0))) "
        "(expr_list:REG_DEAD (reg:SI 16 s0) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock& b2 = cfg.rpo_blocks[2];
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0, 1};
    b2.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    b2.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.AddPatternOnly(
        "(sequence[ (jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
        "(insn (set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 32)))) ] )");
    b2.SyncRtlInsnsFromInstructions();

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_mips2);
    SynthesizeStage0PostReloadMemRegEquivNotes(&cfg, df, o2_mips2);
    return cfg.rpo_blocks[0].instructions.back().find(
               "REG_EQUIV (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40)))") != std::string::npos;
  };
  EXPECT_TRUE(run_stolen_past_prefix(/*eq_branch=*/true, /*ft_has_label=*/false));
  EXPECT_FALSE(run_stolen_past_prefix(/*eq_branch=*/false, /*ft_has_label=*/false));
  EXPECT_FALSE(run_stolen_past_prefix(/*eq_branch=*/true, /*ft_has_label=*/true));
}

TEST(SchedStage0AttributionTest,
     CalleeSavedLocalOutTailSuppressesRegDeadWhenLowerCalleeSavedFreeOrLowerPriority) {
  // Mirrors `local-alloc.c:1598-1623, 2106-2182` + `config/mips/mips.h:1186-1210`:
  // a global callee-saved `$s1 (17)` RMW in `B1` whose call-crossing tail dies
  // inside `B1` MUST NOT receive a spurious `(REG_DEAD s1)` split when lower
  // callee-saved `$s0 (16)` is either:
  //   (1) free across `$s1`'s tail (Positive 1), or
  //   (2) occupied by a strictly lower-priority single-block call-crossing local
  //       (`c_refs = 3` vs `t_refs = 5`, Positive 2).
  // Conversely, when `$s0 (16)` is occupied by a strictly higher-priority
  // single-block call-crossing local overlapping `$s1`'s tail, `(REG_DEAD s1)`
  // is still allowed (Negative).
  const CompilationProfile o2_mips2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  enum class S0Mode { kFree, kLowerPriorityLocal, kHigherPriorityLocal };
  auto run_case = [&](S0Mode s0_mode) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 48;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 31};
    cfg.rpo_blocks.resize(2);

    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 17 s1) (reg:SI 4 a0))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    if (s0_mode != S0Mode::kFree) {
      b1.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 5 a1) (const_int 64)))");
      b1.AddPatternOnly("(set (reg:SI 5 a1) (reg:SI 16 s0))");
    }
    const size_t call1_idx = b1.instructions.size();
    b1.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Helper\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    const size_t rmw_idx = b1.instructions.size();
    b1.AddPatternOnly("(set (reg:SI 17 s1) (plus:SI (reg:SI 17 s1) (reg:SI 2 v0)))");
    b1.AddPatternOnly("(set (reg:SI 8 t0) (and:SI (reg:SI 17 s1) (const_int 63)))");
    b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 8 t0))");
    if (s0_mode == S0Mode::kLowerPriorityLocal) {
      b1.AddPatternOnly("(set (reg:SI 5 a1) (reg:SI 16 s0))");
    } else if (s0_mode == S0Mode::kHigherPriorityLocal) {
      b1.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 16 s0) (const_int 1)))");
      b1.AddPatternOnly("(set (reg:SI 10 t2) (plus:SI (reg:SI 16 s0) (const_int 2)))");
      b1.AddPatternOnly("(set (reg:SI 11 t3) (plus:SI (reg:SI 16 s0) (const_int 3)))");
      b1.AddPatternOnly("(set (reg:SI 12 t4) (plus:SI (reg:SI 16 s0) (const_int 4)))");
      b1.AddPatternOnly("(set (reg:SI 5 a1) (plus:SI (reg:SI 16 s0) (reg:SI 9 t1)))");
      b1.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 10 t2) (reg:SI 11 t3)))");
      b1.AddPatternOnly("(set (reg:SI 7 a3) (reg:SI 12 t4))");
    }
    const size_t call2_idx = b1.instructions.size();
    b1.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Helper\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    b1.AddPatternOnly("(set (reg:SI 17 s1) (plus:SI (reg:SI 17 s1) (reg:SI 2 v0)))");
    b1.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 17 s1) (const_int 5)))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b1.SyncRtlInsnsFromInstructions();
    b1.rtl_insns[call1_idx].has_explicit_call_fusage = true;
    b1.rtl_insns[call1_idx].call_fusage = {
        RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 5))};
    b1.rtl_insns[call2_idx].has_explicit_call_fusage = true;
    b1.rtl_insns[call2_idx].call_fusage = {
        RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 5))};

    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_mips2);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_mips2, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[1].instructions[rmw_idx];
  };

  EXPECT_EQ(run_case(S0Mode::kFree).find("REG_DEAD (reg:SI 17 s1)"), std::string::npos);
  EXPECT_EQ(run_case(S0Mode::kLowerPriorityLocal).find("REG_DEAD (reg:SI 17 s1)"),
            std::string::npos);
  EXPECT_NE(run_case(S0Mode::kHigherPriorityLocal).find("REG_DEAD (reg:SI 17 s1)"),
            std::string::npos);
}

TEST(SchedStage0AttributionTest,
     ApplyStage0CombineUseAnchorSignExtendSubwordCopyPriorityPositiveAndNegative) {
  // Mirrors `combine.c:1898-1987, 10839` + `reload1.c:2352-2358`: with a single
  // unaccessed 8-byte frame slot (`last_accessed < 0`), a deterministic
  // `SIGN_EXTEND` `PARALLEL` (`added_sets_1 == 1`) witness in `B2` takes
  // priority over an incidental `branch_zero` candidate in `B1` (positive),
  // whereas a volatile `MEM` or `r_sub == r_ext` disqualifies `B2` (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto make_cfg = [](bool volatile_mem, bool same_reg) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 6, 29, 31}}, {1, {4, 5, 6, 29, 31}}, {2, {4, 5, 29, 31}}, {3, {2, 29, 31}}};
    cfg.rpo_blocks.resize(4);

    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -8)))");
    b0.SyncRtlInsnsFromInstructions();

    // B1: incidental `(set r 0)` + branch_zero candidate.
    RtlBasicBlock& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.successors = {2, 3};
    b1.AddPatternOnly("(set (reg:SI 2 v0) (const_int 0))");
    b1.AddPatternOnly(
        "(set (pc) (if_then_else (le:SI (reg:SI 6 a2) (const_int 0)) (label_ref L3) (pc)))");
    b1.SyncRtlInsnsFromInstructions();

    // B2: `SIGN_EXTEND` `PARALLEL` (`added_sets_1 == 1`) witness.
    RtlBasicBlock& b2 = cfg.rpo_blocks[2];
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {1};
    b2.successors = {3};
    b2.AddPatternOnly(volatile_mem ? "(set (reg:SI 3 v1) (sign_extend:SI (mem/v:QI (reg:SI 4 a0))))"
                                   : "(set (reg:SI 3 v1) (sign_extend:SI (mem:QI (reg:SI 4 a0))))");
    b2.AddPatternOnly(same_reg ? "(set (reg:QI 3 v1) (subreg:QI (reg:SI 3 v1) 0))"
                               : "(set (reg:QI 6 a2) (subreg:QI (reg:SI 3 v1) 0))");
    b2.AddPatternOnly("(set (mem:QI (reg:SI 5 a1)) (reg:QI 6 a2))");
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 3 v1))");
    b2.SyncRtlInsnsFromInstructions();

    RtlBasicBlock& b3 = cfg.rpo_blocks[3];
    b3.id = 3;
    b3.has_label = true;
    b3.predecessors = {1, 2};
    b3.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b3.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 8)))");
    b3.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b3.SyncRtlInsnsFromInstructions();
    return cfg;
  };

  // Positive: single unaccessed slot goes to `B2` ahead of `B1`, and alt=1 omits it.
  {
    RtlControlFlowGraph pos = make_cfg(/*volatile_mem=*/false, /*same_reg=*/false);
    std::vector<ChoicePoint> choices;
    ApplyStage0FinalNoteChoices(&pos, o2_prof, /*assignments=*/{}, &choices);
    auto comb_it = std::find_if(choices.begin(), choices.end(), [](const ChoicePoint& cp) {
      return cp.debug_label == "s0_combine_use_anchors";
    });
    ASSERT_NE(comb_it, choices.end());
    EXPECT_EQ(pos.rpo_blocks[1].instructions.size(), 2u);
    ASSERT_EQ(pos.rpo_blocks[2].instructions.size(), 5u);
    EXPECT_NE(pos.rpo_blocks[2].instructions[0].find("(use (mem:SI"), std::string::npos);

    RtlControlFlowGraph alt1 = make_cfg(/*volatile_mem=*/false, /*same_reg=*/false);
    ApplyStage0FinalNoteChoices(&alt1, o2_prof, {{comb_it->choice_id, 1}}, nullptr);
    EXPECT_EQ(alt1.rpo_blocks[2].instructions.size(), 4u);
  }

  // Negative: volatile `MEM` or `r_sub == r_ext` disqualifies `B2`, and with
  // `last_accessed < 0` incidental `branch_zero` in `B1` must NOT claim the slot.
  for (const auto& [vol, same] : std::vector<std::pair<bool, bool>>{{true, false}, {false, true}}) {
    RtlControlFlowGraph neg = make_cfg(vol, same);
    ApplyStage0FinalNoteChoices(&neg, o2_prof, /*assignments=*/{}, nullptr);
    EXPECT_EQ(neg.rpo_blocks[1].instructions.size(), 2u) << "vol=" << vol << " same=" << same;
    EXPECT_EQ(neg.rpo_blocks[2].instructions.size(), 4u) << "vol=" << vol << " same=" << same;
  }
}

TEST(SchedStage0AttributionTest, SynthesizeStage0LargeConstIntRegEquivPositiveAndNegative) {
  // Mirrors `cse.c:6923-6935` + `local-alloc.c:1024-1105` +
  // `config/mips/mips.c:696-740`:
  // 1) Single-block non-16-bit `const_int` (`< -32768 || > 65535`) consumed
  //    with explicit `REG_DEAD` in a non-frame ALU insn gets `REG_EQUIV`
  //    (positive), whereas a 16-bit `const_int` does not (negative).
  // 2) Cross-block non-16-bit `const_int` with a single non-move/non-call
  //    consumer (`total_reads == 1`, unreplaceable by `validate_replace_rtx`)
  //    gets `REG_EQUIV` (positive), whereas a plain register move or call
  //    consumer does not (negatives).
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  // 1. Single-block `-O1` `large_int` (positive) vs 16-bit `const_int`,
  //    `lui`-only `0x10000` (`(val & 0xffff) == 0`), and `-O2` (negatives).
  auto run_single_block = [&](int64_t val, const CompilationProfile& prof) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = true;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly(absl::StrCat("(set (reg:SI 8 t0) (const_int ", val, "))"));
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 8 t0))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[0].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &prof);
    SynthesizeStage0PostReloadMemRegEquivNotes(&cfg, df, prof);
    return cfg.rpo_blocks[0].instructions[0];
  };
  EXPECT_NE(run_single_block(305419896, o1_prof).find("REG_EQUIV (const_int 305419896)"),
            std::string::npos);
  EXPECT_EQ(run_single_block(100, o1_prof).find("REG_EQUIV"), std::string::npos);
  EXPECT_EQ(run_single_block(65536, o1_prof).find("REG_EQUIV"), std::string::npos);
  EXPECT_EQ(run_single_block(305419896, o2_prof).find("REG_EQUIV"), std::string::npos);

  // 2. Cross-block single-read large `const_int`: non-move ALU consumer
  //    (positive) vs plain move consumer / call consumer (negatives).
  enum class CrossConsumer { kAlu, kPlainMove, kCall };
  auto run_cross_block = [&](CrossConsumer consumer) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = (consumer != CrossConsumer::kCall);
    cfg.sideband.outgoing_args_size = (consumer == CrossConsumer::kCall) ? 16 : 0;
    cfg.rpo_blocks.resize(2);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    const int regno = (consumer == CrossConsumer::kCall) ? 4 : 8;
    const std::string reg_str =
        (consumer == CrossConsumer::kCall) ? "(reg:SI 4 a0)" : "(reg:SI 8 t0)";
    cfg.rpo_blocks[0].AddPatternOnly(absl::StrCat("(set ", reg_str, " (const_int 305419896))"));
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].has_label = true;
    cfg.rpo_blocks[1].predecessors = {0};
    if (consumer == CrossConsumer::kAlu) {
      cfg.rpo_blocks[1].AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 8 t0))) "
          "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    } else if (consumer == CrossConsumer::kPlainMove) {
      cfg.rpo_blocks[1].AddPatternOnly(
          "(set (reg/i:SI 2 v0) (reg:SI 8 t0)) (expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    } else {
      cfg.rpo_blocks[1].AddPatternOnly(
          "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
          "(const_int 16))) (clobber (reg:SI 31 ra)) ] ) "
          "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    }
    cfg.rpo_blocks[1].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[1].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    cfg.rpo_blocks[1].SyncRtlInsnsFromInstructions();
    if (consumer == CrossConsumer::kCall) {
      cfg.rpo_blocks[1].rtl_insns[0].has_explicit_call_fusage = true;
      cfg.rpo_blocks[1].rtl_insns[0].call_fusage = {
          RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, regno))};
    }
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o1_prof);
    SynthesizeStage0PostReloadMemRegEquivNotes(&cfg, df, o1_prof);
    return cfg.rpo_blocks[0].instructions[0];
  };
  EXPECT_NE(run_cross_block(CrossConsumer::kAlu).find("REG_EQUIV (const_int 305419896)"),
            std::string::npos);
  EXPECT_EQ(run_cross_block(CrossConsumer::kPlainMove).find("REG_EQUIV"), std::string::npos);
  EXPECT_EQ(run_cross_block(CrossConsumer::kCall).find("REG_EQUIV"), std::string::npos);
}

}  // namespace
}  // namespace rom_nom_nom::lifter::sched_model
