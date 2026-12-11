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
#include "lifter/sched_post_reload_projection.h"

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

TEST(SchedStage0AttributionTest,
     AttributeSched2PureReaderRegDeadNotesTransfersStaleDeathUnderO2Only) {
  auto build_cfg = []() {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 4 a0) (ashift:SI (reg:SI 4 a0) (const_int 2))) "
                "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                "(set (reg/i:SI 2 v0) (mem/s:SI (plus:SI (reg:SI 4 a0) "
                "(symbol_ref:SI (\"g_slot_ids\")))))",
                "(set (mem/s:SI (plus:SI (reg:SI 4 a0) (symbol_ref:SI (\"g_slot_states\")))) "
                "(reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
                "(set (mem/s:SI (plus:SI (reg:SI 4 a0) (symbol_ref:SI (\"g_slot_timers\")))) "
                "(const_int 0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                "(use (reg/i:SI 2 v0))",
                "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
            },
    });
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    return cfg;
  };

  // Under `-O2` (`RunsSched1 && RunsSched2`), `sched2` hoisted the load
  // `[a0+g_slot_ids]` ahead of both stores; `REG_DEAD a0` must transfer from
  // insn 3 (`g_slot_timers` store) onto insn 1 (`g_slot_ids` load).
  RtlControlFlowGraph o2_cfg = build_cfg();
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000"}, {}};
  AttributeSched2PureReaderRegDeadNotes(&o2_cfg, o2_prof);
  EXPECT_NE(o2_cfg.rpo_blocks[0].instructions[1].find("REG_DEAD (reg:SI 4 a0)"), std::string::npos)
      << o2_cfg.FormatSummary();
  EXPECT_EQ(o2_cfg.rpo_blocks[0].instructions[3].find("REG_DEAD (reg:SI 4 a0)"), std::string::npos)
      << o2_cfg.FormatSummary();

  // Negative check: under `-O1` (neither `sched1` nor `sched2`), CFG is untouched.
  RtlControlFlowGraph o1_cfg = build_cfg();
  const CompilationProfile o1_prof{1, {"-O1", "-mips2", "-mcpu=r4000"}, {}};
  AttributeSched2PureReaderRegDeadNotes(&o1_cfg, o1_prof);
  EXPECT_EQ(o1_cfg.rpo_blocks[0].instructions[1].find("REG_DEAD"), std::string::npos);
  EXPECT_NE(o1_cfg.rpo_blocks[0].instructions[3].find("REG_DEAD (reg:SI 4 a0)"), std::string::npos);

  // Negative check (`flow.c:2504-2515`, `sched.c:3415-3611`, `function.c:5516`):
  // when an earlier pure reader (`i = 1`) ALREADY carries `REG_DEAD a0` ahead of
  // a later reader (`m = 3`, as from Stage 0 prologue-hoist liveness recovery),
  // a candidate that preserves `i` ahead of `m` must NOT transfer `REG_DEAD`
  // forward from `i` to `m` (`last_reader >= i`).
  RtlControlFlowGraph already_inv_cfg = o2_cfg;
  AttributeSched2PureReaderRegDeadNotes(&already_inv_cfg, o2_prof);
  EXPECT_NE(already_inv_cfg.rpo_blocks[0].instructions[1].find("REG_DEAD (reg:SI 4 a0)"),
            std::string::npos)
      << already_inv_cfg.FormatSummary();
  EXPECT_EQ(already_inv_cfg.rpo_blocks[0].instructions[3].find("REG_DEAD (reg:SI 4 a0)"),
            std::string::npos)
      << already_inv_cfg.FormatSummary();
}
TEST(SchedStage0AttributionTest,
     PreservesPostReloadOrderSafetyAllowsMatchingRegEquivRestorationAndCallSeqs) {
  const CompilationProfile prof{2, {"-O2", "-mips2", "-mcpu=r4000"}, {}};
  const MachineModel mm = MachineModel::FromProfile(prof);
  RegFacts empty_facts;
  empty_facts.max_reg_num = 72;

  // In `base_with_equiv`, insn 0 already has `REG_EQUIV (mem/u (reg a0))` from
  // `local-alloc.c:1049-1055`, but `sched2` hoisted insn 1 (`REG_DEAD a0`) ahead of
  // insn 2 (`REG_DEAD s4`), making `validate_equiv_mem(base) == false`. Moving insn 1
  // after insn 2 (`cand = {0, 2, 1, 3}`) restores `validate_equiv_mem == true`.
  auto build_equiv_block = [](bool attach_reg_equiv) {
    return std::vector<Insn>{
        MakeInsn(attach_reg_equiv ? "(set (reg:SI 20 s4) (mem/u:SI (reg:SI 4 a0))) "
                                    "(expr_list:REG_EQUIV (mem/u:SI (reg:SI 4 a0)) (nil))"
                                  : "(set (reg:SI 20 s4) (mem/u:SI (reg:SI 4 a0)))",
                 0),
        MakeInsn("(set (reg:SI 3 v1) (plus:SI (reg:SI 4 a0) (const_int 8))) "
                 "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                 1),
        MakeInsn("(set (reg:SI 2 v0) (plus:SI (reg:SI 20 s4) (const_int 1))) "
                 "(expr_list:REG_DEAD (reg:SI 20 s4) (nil))",
                 2),
        MakeInsn("(use (reg/i:SI 2 v0))", 3),
    };
  };
  EXPECT_TRUE(PreservesPostReloadOrderSafety(
      build_equiv_block(/*attach_reg_equiv=*/true), /*cand_in_base=*/{0, 2, 1, 3},
      /*prologue_end=*/0, /*epilogue_begin=*/4, /*live_at_end_s2=*/{}, /*cfg_copy_pairs=*/{},
      empty_facts, mm, /*allow_pure_reader_reg_dead_transfer=*/false));
  // Without an existing matching `REG_EQUIV` note, `0 -> 1` must remain rejected.
  EXPECT_FALSE(PreservesPostReloadOrderSafety(
      build_equiv_block(/*attach_reg_equiv=*/false), /*cand_in_base=*/{0, 2, 1, 3},
      /*prologue_end=*/0, /*epilogue_begin=*/4, /*live_at_end_s2=*/{}, /*cfg_copy_pairs=*/{},
      empty_facts, mm, /*allow_pure_reader_reg_dead_transfer=*/false));
  // Stage 0 discovery (`allow_pure_reader_reg_dead_transfer = true`) defers `mem_equiv_valid`
  // until after the pure-reader `REG_DEAD` transfer is applied.
  EXPECT_TRUE(PreservesPostReloadOrderSafety(
      build_equiv_block(/*attach_reg_equiv=*/false), /*cand_in_base=*/{0, 2, 1, 3},
      /*prologue_end=*/0, /*epilogue_begin=*/4, /*live_at_end_s2=*/{}, /*cfg_copy_pairs=*/{},
      empty_facts, mm, /*allow_pure_reader_reg_dead_transfer=*/true));

  // After Stage 1 (`InvertPass01DbrSchedule`) unpacks a `call_insn` delay-slot
  // `(sequence [(call_insn ...) (insn ...)])`, `AttributeSched2PureReaderRegDeadNotes`
  // transfers `(REG_DEAD s0)` from the later store onto the hoisted load (and leaves
  // un-unpacked `(sequence ...)` blocks untouched).
  RtlControlFlowGraph call_seq_cfg;
  call_seq_cfg.pass = RtlPassKind::kDbr;
  call_seq_cfg.rpo_blocks.push_back(RtlBasicBlock{
      .id = 0,
      .instructions =
          {
              "(sequence [(call_insn (parallel[ (call (mem:SI (symbol_ref:SI "
              "(\"callee\"))) (const_int 16)) (clobber (reg:SI 31 ra)) ] )) "
              "(insn (set (reg:SI 4 a0) (const_int 1)))])",
              "(set (reg:SI 16 s0) (ashift:SI (reg:SI 16 s0) (const_int 2))) "
              "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))",
              "(set (reg/i:SI 2 v0) (mem/s:SI (plus:SI (reg:SI 16 s0) "
              "(symbol_ref:SI (\"g_slot_ids\")))))",
              "(set (mem/s:SI (plus:SI (reg:SI 16 s0) (symbol_ref:SI (\"g_slot_states\")))) "
              "(reg:SI 17 s1)) (expr_list:REG_DEAD (reg:SI 17 s1) (nil))",
              "(set (mem/s:SI (plus:SI (reg:SI 16 s0) (symbol_ref:SI (\"g_slot_timers\")))) "
              "(const_int 0)) (expr_list:REG_DEAD (reg:SI 16 s0) (nil))",
              "(use (reg/i:SI 2 v0))",
              "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
          },
  });
  call_seq_cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
  RtlControlFlowGraph seq_untouched = call_seq_cfg;
  AttributeSched2PureReaderRegDeadNotes(&seq_untouched, prof);
  EXPECT_EQ(seq_untouched.rpo_blocks[0].instructions, call_seq_cfg.rpo_blocks[0].instructions);

  RtlControlFlowGraph unpacked_call_cfg = InvertPass01DbrSchedule(call_seq_cfg, prof);
  ASSERT_EQ(unpacked_call_cfg.rpo_blocks.size(), 1u);
  AttributeSched2PureReaderRegDeadNotes(&unpacked_call_cfg, prof);
  EXPECT_NE(unpacked_call_cfg.rpo_blocks[0].instructions[3].find("REG_DEAD (reg:SI 16 s0)"),
            std::string::npos)
      << unpacked_call_cfg.FormatSummary();
  EXPECT_EQ(unpacked_call_cfg.rpo_blocks[0].instructions[5].find("REG_DEAD (reg:SI 16 s0)"),
            std::string::npos)
      << unpacked_call_cfg.FormatSummary();
}
TEST(SchedStage0AttributionTest,
     AttributeSched2PureReaderRegDeadNotesRecoversSched2ObstructedStoreAndLoadMemEquiv) {
  const CompilationProfile prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  const MachineModel mm = MachineModel::FromProfile(prof);

  // Positive 1 (store-equiv `local-alloc.c:990-1000`): post-reload `sched2` hoisted
  // `v1 = v1 + 1; v1 = v1 & 15` ahead of `(set (mem (+ a1 buf)) a0)`, obstructing
  // `validate_equiv_mem` for `(set (mem idx) v1) (REG_DEAD v1)`. Stage 0 must
  // synthesize `(REG_EQUIV (mem:SI (symbol_ref:SI ("idx"))))` on `v1 = v1 & 15`
  // so Stage 3 Gate (b) accepts restoring the `sched1`-achievable pre-`sched2` order.
  RtlControlFlowGraph store_cfg;
  store_cfg.pass = RtlPassKind::kDbr;
  store_cfg.rpo_blocks.resize(1);
  RtlBasicBlock& sb = store_cfg.rpo_blocks[0];
  sb.id = 0;
  sb.AddPatternOnly(
      "(set (reg:SI 3 v1) (mem:SI (symbol_ref:SI (\"idx\")))) "
      "(expr_list:REG_EQUIV (mem:SI (symbol_ref:SI (\"idx\"))) (nil))");
  sb.AddPatternOnly(
      "(set (reg:SI 3 v1) (and:SI (reg:SI 3 v1) (const_int 15))) "
      "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
  sb.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 3 v1) (const_int -1)))");
  sb.AddPatternOnly(
      "(set (reg:SI 2 v0) (and:SI (reg:SI 2 v0) (const_int 15))) "
      "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
  sb.AddPatternOnly(
      "(set (reg:SI 2 v0) (ashift:SI (reg:SI 2 v0) (const_int 2))) "
      "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
  sb.AddPatternOnly(
      "(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 2 v0) (symbol_ref:SI (\"buf\"))))) "
      "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
  sb.AddPatternOnly("(set (reg:SI 5 a1) (ashift:SI (reg:SI 3 v1) (const_int 2)))");
  sb.AddPatternOnly(
      "(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (const_int 1))) "
      "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
  sb.AddPatternOnly(
      "(set (reg:SI 3 v1) (and:SI (reg:SI 3 v1) (const_int 15))) "
      "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
  sb.AddPatternOnly(
      "(set (mem:SI (plus:SI (reg:SI 5 a1) (symbol_ref:SI (\"buf\")))) (reg:SI 4 a0)) "
      "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
  sb.AddPatternOnly(
      "(set (mem:SI (symbol_ref:SI (\"idx\"))) (reg:SI 3 v1)) "
      "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
  sb.AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 2 v0))) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 2 v0) (nil)))");
  sb.AddPatternOnly("(use (reg/i:SI 2 v0))");

  AttributeSched2PureReaderRegDeadNotes(&store_cfg, prof);
  auto parsed_init = ParsePatternAndNotes(store_cfg.rpo_blocks[0].instructions[8]);
  ASSERT_TRUE(parsed_init.ok());
  ASSERT_FALSE(parsed_init->reg_notes.empty());
  EXPECT_EQ(parsed_init->reg_notes.front().kind, RtlMachineMode::kRegEquiv);
  auto expected_idx = ParsePatternAndNotes("(mem:SI (symbol_ref:SI (\"idx\")))");
  ASSERT_TRUE(expected_idx.ok());
  EXPECT_EQ(parsed_init->reg_notes.front().datum, expected_idx->pattern);

  // Gate (b) (`PreservesPostReloadOrderSafety(..., allow_transfer=false)`) now
  // accepts moving `(set (mem (+ a1 buf)) a0)` back before `v1 = v1 + 1; v1 = v1 & 15`.
  const ParsedSchedRegion reg = ParseBlockForSchedModel(store_cfg.rpo_blocks[0], 0, Phase::kSched2);
  const RegFacts facts_s2 = RegFacts::FromCfg(store_cfg, prof, Phase::kSched2);
  EXPECT_TRUE(PreservesPostReloadOrderSafety(
      reg.sched_block, /*cand_in_base=*/{0, 1, 2, 3, 4, 5, 6, 9, 7, 8, 10, 11, 12},
      /*prologue_end=*/0, /*epilogue_begin=*/13, /*live_at_end_s2=*/{}, /*cfg_copy_pairs=*/{},
      facts_s2, mm, /*allow_pure_reader_reg_dead_transfer=*/false));

  // Positive 2 (load-equiv `local-alloc.c:1049-1055` with later hard-reg reuse):
  // under `-mips1` (2-cycle loads), `sched2` hoisted `a0 = sext(mem:HI (a0+8))`
  // ahead of `v0 = t0 + v0 (REG_DEAD v0)`, obstructing `validate_equiv_mem` on
  // `v0 = mem(a0)` even though `v0` is later redefined as the live-out return value.
  const CompilationProfile mips1_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  RtlControlFlowGraph load_cfg;
  load_cfg.pass = RtlPassKind::kDbr;
  load_cfg.rpo_blocks.resize(1);
  RtlBasicBlock& lb = load_cfg.rpo_blocks[0];
  lb.id = 0;
  lb.AddPatternOnly("(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0)))");
  lb.AddPatternOnly("(set (reg:SI 3 v1) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 4))))");
  lb.AddPatternOnly(
      "(set (reg:SI 4 a0) (sign_extend:SI (mem:HI (plus:SI (reg:SI 4 a0) (const_int 8))))) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  lb.AddPatternOnly(
      "(set (reg:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 2 v0))) "
      "(expr_list:REG_DEAD (reg:SI 8 t0) (expr_list:REG_DEAD (reg:SI 2 v0) (nil)))");
  lb.AddPatternOnly(
      "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1))) "
      "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 3 v1) (nil)))");
  lb.AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 4 a0))) "
      "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))");
  lb.AddPatternOnly("(use (reg/i:SI 2 v0))");

  AttributeSched2PureReaderRegDeadNotes(&load_cfg, mips1_prof);
  auto parsed_load = ParsePatternAndNotes(load_cfg.rpo_blocks[0].instructions[0]);
  ASSERT_TRUE(parsed_load.ok());
  ASSERT_FALSE(parsed_load->reg_notes.empty());
  EXPECT_EQ(parsed_load->reg_notes.front().kind, RtlMachineMode::kRegEquiv);
  auto expected_a0 = ParsePatternAndNotes("(mem:SI (reg:SI 4 a0))");
  ASSERT_TRUE(expected_a0.ok());
  EXPECT_EQ(parsed_load->reg_notes.front().datum, expected_a0->pattern);

  // Negative: matched local-frame spill slots (`reload1.c`/`caller-save.c`) must NOT
  // receive synthesized `REG_EQUIV` notes.
  RtlControlFlowGraph spill_cfg;
  spill_cfg.pass = RtlPassKind::kDbr;
  spill_cfg.rpo_blocks.resize(1);
  RtlBasicBlock& pb = spill_cfg.rpo_blocks[0];
  pb.id = 0;
  pb.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -64)))");
  pb.AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 4 a0) (const_int 1)))");
  pb.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))))");
  pb.AddPatternOnly(
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:SI 3 v1)) "
      "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
  pb.AddPatternOnly("(set (reg:SI 3 v1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))))");
  pb.AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 3 v1) (reg:SI 8 t0))) "
      "(expr_list:REG_DEAD (reg:SI 3 v1) (expr_list:REG_DEAD (reg:SI 8 t0) (nil)))");
  pb.AddPatternOnly("(use (reg/i:SI 2 v0))");

  AttributeSched2PureReaderRegDeadNotes(&spill_cfg, prof);
  auto parsed_spill_init = ParsePatternAndNotes(spill_cfg.rpo_blocks[0].instructions[1]);
  ASSERT_TRUE(parsed_spill_init.ok());
  EXPECT_TRUE(parsed_spill_init->reg_notes.empty());
}
TEST(SchedStage0AttributionTest,
     AttributeSched2PureReaderRegDeadNotesRestoresPostCallCombineRegsRmwDeadNote) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000"}};

  auto make_cfg = [](bool read_call_ret) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& blk = cfg.rpo_blocks[0];
    blk.id = 0;
    blk.AddPatternOnly(
        "(set (reg:SI 16 s0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    blk.AddPatternOnly("(set (reg:SF 54 $f22) (mem:SF (reg:SI 16 s0)))");
    blk.AddPatternOnly("(set (reg:SF 52 $f20) (mem:SF (plus:SI (reg:SI 16 s0) (const_int 4))))");
    blk.AddPatternOnly("(set (reg:SF 44 $f12) (reg:SF 54 $f22))");
    blk.AddPatternOnly(
        "(parallel[ (set (reg:SF 32 $f0) (call (mem:SI (symbol_ref:SI (\"step\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    if (read_call_ret) {
      blk.AddPatternOnly("(set (reg:SF 52 $f20) (plus:SF (reg:SF 52 $f20) (reg:SF 32 $f0)))");
    } else {
      blk.AddPatternOnly(
          "(set (reg:SF 52 $f20) (plus:SF (reg:SF 52 $f20) (reg:SF 54 $f22))) "
          "(expr_list:REG_DEAD (reg:SF 54 $f22) (nil))");
    }
    blk.AddPatternOnly(
        "(set (mem:SF (plus:SI (reg:SI 16 s0) (const_int 8))) (reg:SF 52 $f20)) "
        "(expr_list:REG_DEAD (reg:SI 16 s0) (expr_list:REG_DEAD (reg:SF 52 $f20) (nil)))");
    blk.AddPatternOnly("(use (reg/i:SF 32 $f0))");
    blk.rtl_insns[4].has_explicit_call_fusage = true;
    blk.rtl_insns[4].call_fusage = {
        RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSf, 44)),
    };
    return cfg;
  };

  // Positive (`local-alloc.c:1266-1300, 1851-1886, 990-1000`, `sched.c:1732`):
  // at `-O2`, post-call `(set $f20 (plus:SF $f20 $f22))` needs the erased
  // `(REG_DEAD (reg:SF 52 $f20))` note to restore `kSched1` achievability, and
  // also recovers its store-equiv `(REG_EQUIV (mem:SF (plus:SI (reg:SI 16 s0) (const_int 8))))`.
  RtlControlFlowGraph pos_cfg = make_cfg(/*read_call_ret=*/false);
  AttributeSched2PureReaderRegDeadNotes(&pos_cfg, o2_prof);
  EXPECT_NE(pos_cfg.rpo_blocks[0].instructions[5].find("REG_DEAD (reg:SF 52 $f20)"),
            std::string::npos)
      << pos_cfg.rpo_blocks[0].instructions[5];
  EXPECT_NE(pos_cfg.rpo_blocks[0].instructions[5].find(
                "REG_EQUIV (mem:SF (plus:SI (reg:SI 16 s0) (const_int 8)))"),
            std::string::npos)
      << pos_cfg.rpo_blocks[0].instructions[5];

  // Negative 1: when the RMW reads call return `$f0`, the block is already
  // `kSched1`-achievable without splitting, so no `(REG_DEAD $f20)` is added.
  RtlControlFlowGraph neg_ach_cfg = make_cfg(/*read_call_ret=*/true);
  AttributeSched2PureReaderRegDeadNotes(&neg_ach_cfg, o2_prof);
  EXPECT_EQ(neg_ach_cfg.rpo_blocks[0].instructions[5].find("REG_DEAD (reg:SF 52 $f20)"),
            std::string::npos)
      << neg_ach_cfg.rpo_blocks[0].instructions[5];

  // Negative 2: at `-O1` (`!RunsSched1`), Stage 0 attribution is a no-op.
  RtlControlFlowGraph neg_o1_cfg = make_cfg(/*read_call_ret=*/false);
  AttributeSched2PureReaderRegDeadNotes(&neg_o1_cfg, o1_prof);
  EXPECT_EQ(neg_o1_cfg.rpo_blocks[0].instructions[5].find("REG_DEAD (reg:SF 52 $f20)"),
            std::string::npos)
      << neg_o1_cfg.rpo_blocks[0].instructions[5];
}
TEST(SchedStage0AttributionTest,
     AttributeSched2SkipsRaSaveForCallDelaySlotAndNeverTransfersPlaceholderDead) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};

  // Positive (`reorg.c:2901-2955`): when a `CALL_INSN` delay slot `(set s0 a0)`
  // with placeholder `(REG_DEAD (const_int 0))` was pulled past a prologue
  // `$ra` save `(set (mem sp+20) ra)`, Stage 0 unpacks the delay slot before
  // `sw $ra`, restores `(REG_DEAD a0)` in its read-only view, and recovers the
  // post-call `combine_regs` RMW `(REG_DEAD $f20)` note without mutating the
  // call delay slot's placeholder note.
  RtlControlFlowGraph pos_cfg;
  pos_cfg.pass = RtlPassKind::kDbr;
  pos_cfg.rpo_blocks.resize(1);
  RtlBasicBlock& pblk = pos_cfg.rpo_blocks[0];
  pblk.id = 0;
  pblk.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))");
  pblk.AddPatternOnly(
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 16 s0)) "
      "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))");
  pblk.AddPatternOnly(
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 31 ra)) "
      "(expr_list:REG_DEAD (reg:SI 31 ra) (nil))");
  pblk.AddPatternOnly(
      "(sequence [(call_insn (parallel[ (set (reg:SF 32 $f0) (call (mem:SI (symbol_ref:SI "
      "(\"step\"))) (const_int 16))) (clobber (reg:SI 31 ra)) ] )) "
      "(insn (set (reg:SI 16 s0) (reg:SI 4 a0)) (expr_list:REG_DEAD (const_int 0) (nil)))])");
  pblk.AddPatternOnly("(set (reg:SF 54 $f22) (mem:SF (reg:SI 16 s0)))");
  pblk.AddPatternOnly("(set (reg:SF 52 $f20) (mem:SF (plus:SI (reg:SI 16 s0) (const_int 4))))");
  pblk.AddPatternOnly("(set (reg:SF 44 $f12) (reg:SF 54 $f22))");
  pblk.AddPatternOnly(
      "(parallel[ (set (reg:SF 32 $f0) (call (mem:SI (symbol_ref:SI (\"step\"))) "
      "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
  pblk.AddPatternOnly(
      "(set (reg:SF 52 $f20) (plus:SF (reg:SF 52 $f20) (reg:SF 54 $f22))) "
      "(expr_list:REG_DEAD (reg:SF 54 $f22) (nil))");
  pblk.AddPatternOnly(
      "(set (mem:SF (plus:SI (reg:SI 16 s0) (const_int 8))) (reg:SF 52 $f20)) "
      "(expr_list:REG_DEAD (reg:SI 16 s0) (expr_list:REG_DEAD (reg:SF 52 $f20) (nil)))");
  pblk.AddPatternOnly("(use (reg/i:SF 32 $f0))");
  pblk.rtl_insns[3].has_explicit_call_fusage = true;
  pblk.rtl_insns[3].call_fusage = {};
  pblk.rtl_insns[7].has_explicit_call_fusage = true;
  pblk.rtl_insns[7].call_fusage = {
      RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSf, 44)),
  };
  RtlControlFlowGraph pos_lifted = InvertPass01DbrSchedule(pos_cfg, o2_prof);
  ASSERT_EQ(pos_lifted.rpo_blocks.size(), 1u);
  AttributeSched2PureReaderRegDeadNotes(&pos_lifted, o2_prof);
  bool found_f20_rmw_dead = false;
  for (const std::string& insn : pos_lifted.rpo_blocks[0].instructions) {
    if (insn.find("(plus:SF (reg:SF 52 $f20) (reg:SF 54 $f22))") != std::string::npos &&
        insn.find("REG_DEAD (reg:SF 52 $f20)") != std::string::npos) {
      found_f20_rmw_dead = true;
    }
    EXPECT_EQ(insn.find("REG_DEAD (const_int 0)"), std::string::npos) << insn;
  }
  EXPECT_TRUE(found_f20_rmw_dead) << pos_lifted.FormatSummary();

  // Negative: a return/jump delay slot carrying a `reorg.c` placeholder
  // `(REG_DEAD (const_int 0))` must never have a provisionally reconstructed
  // `REG_DEAD` transferred onto an earlier store when `a0` is still read in the slot.
  RtlControlFlowGraph neg_cfg;
  neg_cfg.pass = RtlPassKind::kDbr;
  neg_cfg.rpo_blocks.resize(1);
  RtlBasicBlock& nblk = neg_cfg.rpo_blocks[0];
  nblk.id = 0;
  nblk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 16 s0) (const_int 12))) (reg:SI 4 a0))");
  nblk.AddPatternOnly(
      "(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
      "(insn (set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 2 v0))) "
      "(expr_list:REG_DEAD (const_int 0) (nil)))])");
  RtlControlFlowGraph neg_lifted = InvertPass01DbrSchedule(neg_cfg, o2_prof);
  ASSERT_EQ(neg_lifted.rpo_blocks.size(), 1u);
  AttributeSched2PureReaderRegDeadNotes(&neg_lifted, o2_prof);
  EXPECT_EQ(neg_lifted.rpo_blocks[0].instructions[0].find("REG_DEAD (reg:SI 4 a0)"),
            std::string::npos)
      << neg_lifted.FormatSummary();

  // Negative 2 (`local-alloc.c:990` `update_equiv_regs`): a narrower-mode
  // store `(set (mem:HI a3) (reg:HI v0))` (pre-reload `(subreg:HI (reg:SI P) 0)`)
  // in an unpacked call delay slot must NEVER attach `REG_EQUIV (mem:HI ...)`
  // onto `(set (reg:SI v0) (const_int 1))`.
  RtlControlFlowGraph subreg_cfg;
  subreg_cfg.pass = RtlPassKind::kDbr;
  subreg_cfg.rpo_blocks.resize(1);
  RtlBasicBlock& sblk = subreg_cfg.rpo_blocks[0];
  sblk.id = 0;
  sblk.AddPatternOnly("(set (reg:SI 4 a0) (reg:SI 16 s0))");
  sblk.AddPatternOnly("(set (reg:SI 2 v0) (const_int 1))");
  sblk.AddPatternOnly("(set (mem:SI (reg:SI 17 s1)) (reg:SI 5 a1))");
  sblk.AddPatternOnly(
      "(sequence [(call_insn (parallel[ (call (mem:SI (symbol_ref:SI (\"init_slot\"))) "
      "(const_int 16)) (clobber (reg:SI 31 ra)) ] )) "
      "(insn (set (mem:HI (reg:SI 7 a3)) (reg:HI 2 v0)) "
      "(expr_list:REG_DEAD (const_int 0) (nil)))])");
  sblk.rtl_insns[3].has_explicit_call_fusage = true;
  sblk.rtl_insns[3].call_fusage = {
      RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4)),
      RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 5)),
  };
  RtlControlFlowGraph subreg_lifted = InvertPass01DbrSchedule(subreg_cfg, o2_prof);
  ASSERT_EQ(subreg_lifted.rpo_blocks.size(), 1u);
  AttributeSched2PureReaderRegDeadNotes(&subreg_lifted, o2_prof);
  for (const std::string& insn : subreg_lifted.rpo_blocks[0].instructions) {
    if (insn.find("(set (reg:SI 2 v0) (const_int 1))") != std::string::npos) {
      EXPECT_EQ(insn.find("REG_EQUIV"), std::string::npos) << insn;
    }
  }
}
TEST(SchedStage0AttributionTest, CollapseSched1UnsplitConstDoubleLoadsSiRecoveryAndGuards) {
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
  // bit-31-set `SI` `lui; ori` in an `-O2` block collapses to
  // `(const_double (cc0) -2139062143 0)`.
  RtlControlFlowGraph pos_cfg =
      InvertPass01DbrSchedule(make_unhoisted_si_cfg(/*bit31_set=*/true, /*hoist=*/false), o2_prof);
  CollapseSched1UnsplitConstDoubleLoads(&pos_cfg, o2_prof);
  EXPECT_EQ(pos_cfg.rpo_blocks[0].instructions[3],
            "(set (reg:SI 3 v1) (const_double (cc0) -2139062143 0))");

  // Negative 1: positive `SI` `lui; ori` (`HI > 0`) is never `const_double` in
  // GCC 2.7.2 (`varasm.c:1857-1895`) and must remain uncollapsed.
  RtlControlFlowGraph neg_pos_val =
      InvertPass01DbrSchedule(make_unhoisted_si_cfg(/*bit31_set=*/false, /*hoist=*/false), o2_prof);
  const std::vector<std::string> orig_pos_insns = neg_pos_val.rpo_blocks[0].instructions;
  CollapseSched1UnsplitConstDoubleLoads(&neg_pos_val, o2_prof);
  EXPECT_EQ(neg_pos_val.rpo_blocks[0].instructions, orig_pos_insns);

  // Negative 2: already `kSched1`-achievable block (hoisted `lui; ori`) is untouched.
  RtlControlFlowGraph neg_hoisted =
      InvertPass01DbrSchedule(make_unhoisted_si_cfg(/*bit31_set=*/true, /*hoist=*/true), o2_prof);
  const std::vector<std::string> orig_hoisted_insns = neg_hoisted.rpo_blocks[0].instructions;
  CollapseSched1UnsplitConstDoubleLoads(&neg_hoisted, o2_prof);
  EXPECT_EQ(neg_hoisted.rpo_blocks[0].instructions, orig_hoisted_insns);

  // Negative 3: `-O1` (`!RunsSched1`) is a no-op.
  RtlControlFlowGraph neg_o1 =
      InvertPass01DbrSchedule(make_unhoisted_si_cfg(/*bit31_set=*/true, /*hoist=*/false), o1_prof);
  const std::vector<std::string> orig_o1_insns = neg_o1.rpo_blocks[0].instructions;
  CollapseSched1UnsplitConstDoubleLoads(&neg_o1, o1_prof);
  EXPECT_EQ(neg_o1.rpo_blocks[0].instructions, orig_o1_insns);
}
TEST(SchedStage0AttributionTest, AttributeSched2PureReaderRegDeadNotesAlignsMovedReturnDelaySlot) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2"}};

  // Build a block where `sched2` schedules `(set (mem g_out) v1)` BEFORE
  // `(set v0 (plus v1 t0))` (because `t0` comes from a 2-cycle load), and
  // `reorg.c:fill_simple_delay_slots` moved `(set (mem g_out) v1)` into the
  // `return` delay slot (moving `(REG_DEAD v1)` onto the store).
  auto make_delay_cfg = [](bool moved_to_delay_slot) {
    RtlControlFlowGraph cfg;
    cfg.pass = moved_to_delay_slot ? RtlPassKind::kDbr : RtlPassKind::kJump2;
    RtlBasicBlock b0;
    if (moved_to_delay_slot) {
      b0.instructions = {
          "(set (reg:SI 8 t0) (mem:SI (reg:SI 4 a0))) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
          "(set (reg:SI 3 v1) (plus:SI (reg:SI 5 a1) (const_int 7))) "
          "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
          "(set (mem:SI (symbol_ref:SI (\"g_out\"))) (reg:SI 3 v1))",
          "(use (reg/i:SI 2 v0))",
          "(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
          "(insn (set (reg/i:SI 2 v0) (plus:SI (reg:SI 3 v1) (reg:SI 8 t0))) "
          "(expr_list:REG_DEAD (reg:SI 3 v1) (expr_list:REG_DEAD (reg:SI 8 t0) (nil))))])",
      };
    } else {
      b0.instructions = {
          "(set (reg:SI 8 t0) (mem:SI (reg:SI 4 a0))) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
          "(set (reg:SI 3 v1) (plus:SI (reg:SI 5 a1) (const_int 7))) "
          "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
          "(set (mem:SI (symbol_ref:SI (\"g_out\"))) (reg:SI 3 v1))",
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 3 v1) (reg:SI 8 t0))) "
          "(expr_list:REG_DEAD (reg:SI 3 v1) (expr_list:REG_DEAD (reg:SI 8 t0) (nil)))",
          "(use (reg/i:SI 2 v0))",
          "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
      };
    }
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return cfg;
  };

  // Positive: Stage 1 (`InvertPass01DbrScheduleWithChoices`) exposes an
  // alternative relocating the unpacked return delay slot (`addu v0, v1, t0`)
  // ahead of the 2-word delay-slot-ineligible symbolic store `sw g_out, v1`
  // with `(REG_DEAD (reg:SI 3 v1))` transferred onto the store, and
  // post-Stage-2 attribution preserves it cleanly.
  const RtlControlFlowGraph moved_cfg = make_delay_cfg(/*moved_to_delay_slot=*/true);
  const StageStepOutput base_step = InvertPass01DbrScheduleWithChoices(moved_cfg, o2_prof, {});
  ASSERT_TRUE(base_step.ok);
  ASSERT_FALSE(base_step.choice_points.empty());
  bool found_relocated_transfer = false;
  for (size_t alt = 0; alt < base_step.choice_points[0].num_alternatives; ++alt) {
    StageAssignments asgn;
    asgn[base_step.choice_points[0].choice_id] = alt;
    StageStepOutput s = InvertPass01DbrScheduleWithChoices(moved_cfg, o2_prof, asgn);
    if (!s.ok) continue;
    AttributeSched2PureReaderRegDeadNotes(&s.cfg, o2_prof);
    bool addu_dead = false;
    bool store_dead = false;
    for (const std::string& insn : s.cfg.rpo_blocks[0].instructions) {
      if (insn.find("(plus:SI (reg:SI 3 v1) (reg:SI 8 t0))") != std::string::npos &&
          insn.find("REG_DEAD (reg:SI 3 v1)") != std::string::npos) {
        addu_dead = true;
      }
      if (insn.find("(mem:SI (symbol_ref:SI (\"g_out\")))") != std::string::npos &&
          insn.find("REG_DEAD (reg:SI 3 v1)") != std::string::npos) {
        store_dead = true;
      }
    }
    if (store_dead && !addu_dead) {
      found_relocated_transfer = true;
      break;
    }
  }
  EXPECT_TRUE(found_relocated_transfer);

  // Negative: an already-`Im(F_sched2)` and `kSched1`-achievable block is untouched.
  RtlControlFlowGraph neg_cfg = make_delay_cfg(/*moved_to_delay_slot=*/false);
  const std::vector<std::string> orig_neg = neg_cfg.rpo_blocks[0].instructions;
  AttributeSched2PureReaderRegDeadNotes(&neg_cfg, o2_prof);
  EXPECT_EQ(neg_cfg.rpo_blocks[0].instructions, orig_neg);
}
TEST(SchedStage0AttributionTest,
     AttributeStage0RetractsSpeculativeSelfSetRmwRegDeadWhenSched1Requires) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  // Positive (`flow.c:2506-2515`, `sched.c:2490`, `toplev.c:3028-3053`):
  // when block 1 has `[0] sll $2,$6,5; [1] subu $2,$2,$6 (REG_DEAD $2) (REG_DEAD $6);
  // [2] andi $3,$3,255; [3] addu $6,$2,$3 (REG_DEAD $2); [4] addu $5,$5,1` with
  // `$3` live-out around the loop (`reg_n_sets[$3] >= 2`), the speculative
  // `(REG_DEAD (reg:SI 2 v0))` on `[1]` makes `[0]` a birthing insn (`prio 3 >> 1 = 1`)
  // losing to `[2]` (`prio 2`), rendering the block `kSched1`-unachievable.
  // Pass 4 retracts `(REG_DEAD (reg:SI 2 v0))` from `[1]`, restoring `kSched1`
  // achievability while preserving `kSched2` replay.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(3);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 3 v1) (sign_extend:SI (mem:QI (reg:SI 5 a1))))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 6 a2) (const_int 0))");

    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].successors = {1, 2};
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 2 v0) (ashift:SI (reg:SI 6 a2) (const_int 5)))");
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 2 v0) (minus:SI (reg:SI 2 v0) (reg:SI 6 a2))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 6 a2) (nil)))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 3 v1) (and:SI (reg:SI 3 v1) (const_int 255)))");
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 6 a2) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 5 a1) (plus:SI (reg:SI 5 a1) (const_int 1)))");
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (pc) (if_then_else (ne:SI (reg:SI 5 a1) (const_int 0)) (label_ref L1) (pc)))");

    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (reg:SI 6 a2)) (expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");

    AttributeSched2PureReaderRegDeadNotes(&cfg, o2_prof);
    EXPECT_EQ(cfg.rpo_blocks[1].instructions[1].find("REG_DEAD (reg:SI 2 v0)"), std::string::npos)
        << cfg.FormatSummary();
    EXPECT_NE(cfg.rpo_blocks[1].instructions[1].find("REG_DEAD (reg:SI 6 a2)"), std::string::npos)
        << cfg.FormatSummary();
  }

  // Negative contrast: when the block is ALREADY `kSched1`-achievable (`[2]` is
  // placed first so birthing `[0]` does not conflict with `[2]`), Pass 4 does
  // NOT retract `(REG_DEAD (reg:SI 2 v0))` on `[1]`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(3);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 3 v1) (sign_extend:SI (mem:QI (reg:SI 5 a1))))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 6 a2) (const_int 0))");

    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].successors = {1, 2};
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 3 v1) (and:SI (reg:SI 3 v1) (const_int 255)))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 2 v0) (ashift:SI (reg:SI 6 a2) (const_int 5)))");
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 2 v0) (minus:SI (reg:SI 2 v0) (reg:SI 6 a2))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 6 a2) (nil)))");
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 6 a2) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 5 a1) (plus:SI (reg:SI 5 a1) (const_int 1)))");
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (pc) (if_then_else (ne:SI (reg:SI 5 a1) (const_int 0)) (label_ref L1) (pc)))");

    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (reg:SI 6 a2)) (expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");

    AttributeSched2PureReaderRegDeadNotes(&cfg, o2_prof);
    EXPECT_NE(cfg.rpo_blocks[1].instructions[2].find("REG_DEAD (reg:SI 2 v0)"), std::string::npos)
        << cfg.FormatSummary();
  }
}
TEST(SchedStage0AttributionTest,
     AttributeSched2PureReaderRegDeadNotesStripsSpuriousStoreEquivOnDelaySlotConstZero) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  auto make_cfg = [](const std::string& equiv_sym) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 3 v1) (mem:SI (symbol_ref:SI (\"g\"))))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 2 v0) (mem:SI (symbol_ref:SI (\"h\"))))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (reg:SI 4 a0))) "
        "(expr_list:REG_DEAD (reg:SI 3 v1) (expr_list:REG_DEAD (reg:SI 4 a0) "
        "(expr_list:REG_EQUIV (mem:SI (symbol_ref:SI (\"" +
        equiv_sym + "\"))) (nil))))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 2))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"h\"))) (reg:SI 2 v0))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 2 v0) (ashift:SI (reg:SI 2 v0) (const_int 16))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 2 v0) (ashiftrt:SI (reg:SI 2 v0) (const_int 16))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"g\"))) (reg:SI 3 v1))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(sequence[ (jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
        "(insn (set (reg/i:SI 2 v0) (plus:SI (reg:SI 3 v1) (reg:SI 2 v0))) "
        "(expr_list:REG_DEAD (const_int 0) (expr_list:REG_DEAD (const_int 0) (nil)))) ] )");
    return cfg;
  };

  // Positive (`reorg.c:918-920`, `local-alloc.c:540-603, 990-1000`, `sched.c:3415-3611`):
  // `sched2` sank store `[7]` `(mem "g") = $3` after the unpacked return delay
  // slot death of `$3` (carrying `(REG_DEAD (const_int 0))`). After Stage 1
  // unpacks the delay slot and resolves `(const_int 0)` onto `$3`, post-Stage-2
  // attribution must strip the invalidated store-`REG_EQUIV (mem "g")` from `[2]`.
  {
    RtlControlFlowGraph cfg = InvertPass01DbrSchedule(make_cfg("g"), o2_prof);
    AttributeSched2PureReaderRegDeadNotes(&cfg, o2_prof);
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[2].find("REG_EQUIV"), std::string::npos)
        << cfg.FormatSummary();
    bool found_plus_dead_v1 = false;
    for (const std::string& insn : cfg.rpo_blocks[0].instructions) {
      if (insn.find("(plus:SI (reg:SI 3 v1) (reg:SI 2 v0))") != std::string::npos &&
          insn.find("REG_DEAD (reg:SI 3 v1)") != std::string::npos) {
        found_plus_dead_v1 = true;
      }
    }
    EXPECT_TRUE(found_plus_dead_v1) << cfg.FormatSummary();
  }

  // Negative contrast: when `[2]` carries a `REG_EQUIV` for a distinct symbol
  // `"other"` unrelated to the moved store `[7]` to `"g"`, post-Stage-2
  // attribution preserves `(REG_EQUIV (mem:SI (symbol_ref:SI ("other"))))` on `[2]`.
  {
    RtlControlFlowGraph cfg = InvertPass01DbrSchedule(make_cfg("other"), o2_prof);
    AttributeSched2PureReaderRegDeadNotes(&cfg, o2_prof);
    EXPECT_NE(cfg.rpo_blocks[0].instructions[2].find("REG_EQUIV"), std::string::npos)
        << cfg.FormatSummary();
  }
}
TEST(SchedStage0AttributionTest,
     AttributeSched2PureReaderRegDeadNotesStripsValidateEquivMemOnDeadTransfer) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};

  // `local-alloc.c:575-600, 1049-1055` (`validate_equiv_mem`): when `sched2`
  // hoists load `[1]` (`[a0+g_slot_ids]`) ahead of stores `[2]` and `[3]`,
  // transferring `(REG_DEAD a0)` from `[3]` onto `[1]` invalidates any
  // speculative `(REG_EQUIV (mem ...))` on `[1]` whose address mentions `a0`,
  // while preserving an unrelated `(REG_EQUIV (mem ...))` mentioning `a1`.
  auto make_cfg = [](const std::string& equiv_base_reg) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 4 a0) (ashift:SI (reg:SI 4 a0) (const_int 2))) "
                "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                "(set (reg/i:SI 2 v0) (mem/s:SI (plus:SI (reg:SI 4 a0) "
                "(symbol_ref:SI (\"g_slot_ids\"))))) "
                "(expr_list:REG_EQUIV (mem/s:SI (plus:SI " +
                    equiv_base_reg + " (symbol_ref:SI (\"g_slot_ids\")))) (nil))",
                "(set (mem/s:SI (plus:SI (reg:SI 4 a0) (symbol_ref:SI (\"g_slot_states\")))) "
                "(reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
                "(set (mem/s:SI (plus:SI (reg:SI 4 a0) (symbol_ref:SI (\"g_slot_timers\")))) "
                "(const_int 0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                "(use (reg/i:SI 2 v0))",
                "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
            },
    });
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    return cfg;
  };

  // Positive: transferring `(REG_DEAD a0)` from `[3]` onto `[1]` must strip
  // the now-invalid `(REG_EQUIV (mem/s:SI (plus:SI (reg:SI 4 a0) ...)))` on `[1]`.
  {
    RtlControlFlowGraph cfg = make_cfg("(reg:SI 4 a0)");
    AttributeSched2PureReaderRegDeadNotes(&cfg, o2_prof);
    EXPECT_NE(cfg.rpo_blocks[0].instructions[1].find("REG_DEAD (reg:SI 4 a0)"), std::string::npos)
        << cfg.FormatSummary();
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[1].find("REG_EQUIV"), std::string::npos)
        << cfg.FormatSummary();
  }

  // Negative contrast: when `[1]`'s `REG_EQUIV` mentions `a1` instead of `a0`,
  // transferring `(REG_DEAD a0)` onto `[1]` preserves the unrelated `REG_EQUIV`.
  {
    RtlControlFlowGraph cfg = make_cfg("(reg:SI 5 a1)");
    AttributeSched2PureReaderRegDeadNotes(&cfg, o2_prof);
    EXPECT_NE(cfg.rpo_blocks[0].instructions[1].find("REG_DEAD (reg:SI 4 a0)"), std::string::npos)
        << cfg.FormatSummary();
    EXPECT_NE(cfg.rpo_blocks[0].instructions[1].find("REG_EQUIV"), std::string::npos)
        << cfg.FormatSummary();
  }
}
TEST(SchedStage0AttributionTest,
     AttributeSched2PureReaderRegDeadNotesRetractsSelfSetDeadViaSched2Preimage) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};

  // `flow.c:2506-2515`, `sched.c:2490` (`birthing_insn_p`): when a block has
  // BOTH a speculative self-set `(REG_DEAD a1)` on an RMW AND a `sched2`
  // reorder so direct `IsAchievable(kSched1)` fails, Stage 0's
  // `TryRetractSpeculativeSelfSetRmwRegDeadNotes` second pass checks
  // `HasSched1AchievablePreimageForSched2Block(..., allow_tie_flips=false)`
  // and retracts `(REG_DEAD a1)` iff retraction unlocks a `kSched1`-achievable
  // `kSched2` preimage.
  auto make_cfg = [](bool include_self_dead_a1, bool swap_load_order) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 5 a1) (mem:SI (reg:SI 4 a0)))");
    if (swap_load_order) {
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg:SI 6 a2) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 4)))) "
          "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
      cfg.rpo_blocks[0].AddPatternOnly(
          include_self_dead_a1 ? "(set (reg:SI 5 a1) (ashiftrt:SI (reg:SI 5 a1) (const_int 31))) "
                                 "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))"
                               : "(set (reg:SI 5 a1) (ashiftrt:SI (reg:SI 5 a1) (const_int 31)))");
    } else {
      cfg.rpo_blocks[0].AddPatternOnly(
          include_self_dead_a1 ? "(set (reg:SI 5 a1) (ashiftrt:SI (reg:SI 5 a1) (const_int 31))) "
                                 "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))"
                               : "(set (reg:SI 5 a1) (ashiftrt:SI (reg:SI 5 a1) (const_int 31)))");
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg:SI 6 a2) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 4)))) "
          "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    }
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 6 a2) (const_int 7)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (ior:SI (reg:SI 5 a1) (reg:SI 6 a2))) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (expr_list:REG_DEAD (reg:SI 6 a2) (nil)))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[0].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    return cfg;
  };

  // Positive: `HasSched1AchievablePreimageForSched2Block(..., allow_tie_flips=false)`
  // accepts a retracted block that admits a `kSched2`-replayable `kSched1`
  // preimage (used by `TryRetractSpeculativeSelfSetRmwRegDeadNotes`'s second pass).
  const RtlControlFlowGraph clean_cfg = make_cfg(/*include_self_dead_a1=*/false,
                                                 /*swap_load_order=*/true);
  const MachineModel mm = MachineModel::FromProfile(o2_prof);
  RtlControlFlowGraph live_cfg = clean_cfg;
  ReconstructRtlLiveness(&live_cfg, o2_prof, {.reload_completed = true, .update_reg_notes = false});
  const CfgSched1Context cfg_ctx = ComputeCfgSched1Context(clean_cfg, live_cfg, mm);
  const ParsedSchedRegion region =
      ParseBlockForSchedModel(clean_cfg.rpo_blocks[0], 0, Phase::kSched2);
  const PostReloadBodyBounds bounds = FindPostReloadBodyBounds(region.sched_block, 0);
  const Sched1ProjectionContext proj_ctx = BuildSched1ProjectionContextForBlock(0, cfg_ctx);
  std::vector<Insn> body(region.sched_block.begin() + bounds.prologue_end,
                         region.sched_block.begin() + bounds.epilogue_begin);
  const Sched1ProjectionView view =
      ProjectPostReloadBlockToSched1View(body, mm, /*live_at_end_s2=*/{}, proj_ctx);
  const RegFacts facts_s2 = RegFacts::FromCfg(clean_cfg, o2_prof, Phase::kSched2);
  EXPECT_TRUE(HasSched1AchievablePreimageForSched2Block(
      region.sched_block, 0, bounds, view, proj_ctx, cfg_ctx, facts_s2, mm,
      /*live_at_end_s2=*/{}, /*allow_pure_reader_reg_dead_transfer=*/false,
      /*allow_tie_flips=*/false));

  // Negative contrast: when the block already satisfies `kSched1` WITH its
  // self-set `(REG_DEAD a1)` intact, `AttributeSched2PureReaderRegDeadNotes`
  // must NOT gratuitously retract `(REG_DEAD a1)`.
  RtlControlFlowGraph keep_cfg = make_cfg(/*include_self_dead_a1=*/true,
                                          /*swap_load_order=*/false);
  AttributeSched2PureReaderRegDeadNotes(&keep_cfg, o2_prof);
  EXPECT_NE(keep_cfg.rpo_blocks[0].instructions[1].find("REG_DEAD (reg:SI 5 a1)"),
            std::string::npos)
      << keep_cfg.FormatSummary();
}
TEST(SchedStage0AttributionTest,
     AttributeSched2PureReaderRegDeadNotesResolvesIntegratedReturnDelaySlotZero) {
  // `flow.c:2506-2515` + `reorg.c:918-920` (`emit_delay_sequence`): when a
  // delay-slot return-value `SET` `(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) ...))`
  // carries a zeroed `(REG_DEAD (const_int 0))` placeholder in a block whose
  // `sched2` order triggers `AttributeSched2PureReaderRegDeadNotes`, it resolves
  // `(const_int 0)` in-place onto the integrated return-dest insn as
  // `(REG_DEAD (reg:SI 2 v0))`, whereas a non-integrated RMW
  // `(set (reg:SI 2 v0) ...)` must NOT be falsely resolved.
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  RoundTripTestCase tc;
  tc.test_name = "SyntheticIntegratedReturnDelaySlot";
  tc.function_name = "harness_func";
  tc.original_c = R"(
int compute_step(int a, int b);
int harness_func(int* p, int k) {
  int r = compute_step(p[0], k + 1);
  if (r < 0) return -1;
  p[1] = r + p[2];
  p[3] = p[1] ^ k;
  return p[3] + p[4];
}
)";
  tc.options.c_flags = {"-O2", "-mips1", "-funsigned-char"};
  const FunctionCompilationTrace trace = hooks.TraceForwardCompilation(tc);
  const CompilationProfile& prof = trace.stage0_input.profile;
  ASSERT_TRUE(trace.pass_snapshots.contains(RtlPassKind::kDbr));
  const RtlControlFlowGraph& dbr_cfg = trace.pass_snapshots.at(RtlPassKind::kDbr);

  // Locate the block and delay-slot instruction containing
  // `(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 2 v0)))` with a zeroed
  // `(REG_DEAD (const_int 0))` placeholder.
  size_t target_blk = dbr_cfg.rpo_blocks.size();
  size_t target_idx = 0;
  for (size_t b = 0; b < dbr_cfg.rpo_blocks.size(); ++b) {
    const auto& insns = dbr_cfg.rpo_blocks[b].instructions;
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find("(sequence [") != std::string::npos &&
          insns[i].find("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 2 v0)))") !=
              std::string::npos &&
          insns[i].find("REG_DEAD (const_int 0)") != std::string::npos) {
        target_blk = b;
        target_idx = i;
        break;
      }
    }
    if (target_blk < dbr_cfg.rpo_blocks.size()) {
      break;
    }
  }
  ASSERT_LT(target_blk, dbr_cfg.rpo_blocks.size()) << dbr_cfg.FormatSummary();

  // Strip `REG_EQUIV` from the target block to match raw Stage 0 `.11.dbr` input
  // (where `AttributeSched2PureReaderRegDeadNotes` must resolve `(const_int 0)`
  // in-place onto `reg/i:SI 2 v0` before `CollectSched2ObstructedMemRegEquivAdditions`).
  RtlControlFlowGraph stage0_like = dbr_cfg;
  for (std::string& insn_str : stage0_like.rpo_blocks[target_blk].instructions) {
    const size_t eq_pos = insn_str.find("(expr_list:REG_EQUIV ");
    if (eq_pos != std::string::npos) {
      // Remove `(expr_list:REG_EQUIV <datum> <tail>)` wrapper, keeping `<tail>` if non-nil.
      int depth = 0;
      size_t datum_start = eq_pos + std::string("(expr_list:REG_EQUIV ").size();
      size_t p = datum_start;
      for (; p < insn_str.size(); ++p) {
        if (insn_str[p] == '(') {
          ++depth;
        } else if (insn_str[p] == ')') {
          --depth;
          if (depth == 0) {
            ++p;
            break;
          }
        }
      }
      while (p < insn_str.size() && insn_str[p] == ' ') {
        ++p;
      }
      const std::string tail = insn_str.substr(p);
      // Drop the single matching ')' at the end of `tail`.
      if (tail == "(nil))") {
        insn_str.erase(eq_pos > 0 && insn_str[eq_pos - 1] == ' ' ? eq_pos - 1 : eq_pos);
      } else if (!tail.empty() && tail.back() == ')') {
        insn_str.replace(eq_pos, std::string::npos, tail.substr(0, tail.size() - 1));
      }
    }
  }
  stage0_like.rpo_blocks[target_blk].SyncRtlInsnsFromInstructions();

  // Positive: after Stage 1 unpacks the delay slot, integrated return-dest
  // `(reg/i:SI 2 v0)` resolves `(const_int 0)` -> `(REG_DEAD (reg:SI 2 v0))`.
  {
    RtlControlFlowGraph pos_cfg = InvertPass01DbrSchedule(stage0_like, prof);
    AttributeSched2PureReaderRegDeadNotes(&pos_cfg, prof);
    bool found_dead_v0 = false;
    for (const std::string& insn : pos_cfg.rpo_blocks[target_blk].instructions) {
      if (insn.find("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 2 v0)))") !=
              std::string::npos &&
          insn.find("REG_DEAD (reg:SI 2 v0)") != std::string::npos) {
        found_dead_v0 = true;
      }
    }
    EXPECT_TRUE(found_dead_v0) << pos_cfg.FormatSummary();
  }

  // Negative: on a non-integrated RMW `(set (reg:SI 2 v0) (plus a0 v0))` with
  // no `(REG_DEAD (const_int 0))` placeholder, post-Stage-2 attribution must
  // NOT spuriously attach `(REG_DEAD (reg:SI 2 v0))`.
  {
    RtlControlFlowGraph neg_cfg = stage0_like;
    std::string& insn_str = neg_cfg.rpo_blocks[target_blk].instructions[target_idx];
    const size_t pos = insn_str.find("(set (reg/i:SI 2 v0)");
    ASSERT_NE(pos, std::string::npos);
    insn_str.replace(pos, std::string("(set (reg/i:SI 2 v0)").size(), "(set (reg:SI 2 v0)");
    const std::string one_zero = " (expr_list:REG_DEAD (const_int 0) (nil))";
    if (const size_t zpos = insn_str.find(one_zero); zpos != std::string::npos) {
      insn_str.erase(zpos, one_zero.size());
    }
    neg_cfg.rpo_blocks[target_blk].SyncRtlInsnsFromInstructions();
    neg_cfg = InvertPass01DbrSchedule(neg_cfg, prof);
    AttributeSched2PureReaderRegDeadNotes(&neg_cfg, prof);
    for (const std::string& insn : neg_cfg.rpo_blocks[target_blk].instructions) {
      if (insn.find("(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 2 v0)))") !=
          std::string::npos) {
        EXPECT_EQ(insn.find("REG_DEAD (reg:SI 2 v0)"), std::string::npos) << insn;
      }
    }
  }
}
TEST(SchedStage0AttributionTest,
     AttributeSched2PureReaderRegDeadNotesRepairsCombineRegsPureReaderConflict) {
  const CompilationProfile o2_prof{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"},
  };
  const MachineModel mm = MachineModel::FromProfile(o2_prof);

  // Build a genuine `kSched1`-achievable pre-`sched2` block where `xor`
  // (`$s2 = $s0 ^ 7`, backward `kSched1` priority `2`) precedes the `$s1` RMW
  // (`$s1 = $s1 + $s0`, backward `kSched1` priority `3`, carrying the true
  // `(REG_DEAD $s0)`). In `kSched2` (which schedules backwards from tail to
  // head, `sched.c:3293-3611`), earlier reuse of hard reg `$s2` (`0 -> 1`)
  // adds a `1 -> xor` WAR dependence that raises `xor`'s backward `kSched2`
  // priority above the `$s1` RMW, so `Schedule(..., kSched2)` picks `xor`
  // earlier in reverse (placing it LATER and hoisting the `$s1` RMW ahead of
  // `xor`). Re-annotating `(REG_DEAD $s0)` on the later post-`sched2` reader
  // (`xor`) creates a provable `local-alloc.c:1266-1300, 1855-1860`
  // (`combine_regs`) contradiction (`dst $s2 != dying src $s0`), which Stage 0
  // repairs by moving `(REG_DEAD $s0)` back to the hoisted `$s1` RMW.
  const std::vector<std::string> pre_sched2_texts = {
      "(parallel[ (set (reg:SI 18 s2) (mult:SI (reg:SI 7 a3) (reg:SI 7 a3))) "
      "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] ) "
      "(expr_list:REG_DEAD (reg:SI 7 a3) (nil))",
      "(set (mem:SI (reg:SI 6 a2)) (reg:SI 18 s2)) "
      "(expr_list:REG_DEAD (reg:SI 18 s2) (expr_list:REG_DEAD (reg:SI 6 a2) (nil)))",
      "(set (reg:SI 16 s0) (plus:SI (reg:SI 4 a0) (const_int 1))) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
      "(set (reg:SI 17 s1) (plus:SI (reg:SI 5 a1) (const_int 5))) "
      "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
      "(set (reg:SI 17 s1) (xor:SI (reg:SI 17 s1) (const_int 3))) "
      "(expr_list:REG_DEAD (reg:SI 17 s1) (nil))",
      "(set (reg:SI 18 s2) (xor:SI (reg:SI 16 s0) (const_int 7)))",
      "(set (reg:SI 17 s1) (plus:SI (reg:SI 17 s1) (reg:SI 16 s0))) "
      "(expr_list:REG_DEAD (reg:SI 17 s1) (expr_list:REG_DEAD (reg:SI 16 s0) (nil)))",
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 17 s1) (reg:SI 18 s2))) "
      "(expr_list:REG_DEAD (reg:SI 17 s1) (expr_list:REG_DEAD (reg:SI 18 s2) (nil)))",
      "(use (reg/i:SI 2 v0))",
  };
  std::vector<std::string> sched1_texts = pre_sched2_texts;
  std::vector<Insn> pre_sched2_insns;
  int xor_s1_idx = 5;
  int rmw_s1_idx = 6;
  for (int round = 0; round < 4; ++round) {
    pre_sched2_insns.clear();
    for (size_t i = 0; i < sched1_texts.size(); ++i) {
      pre_sched2_insns.push_back(MakeInsn(sched1_texts[i], static_cast<int>(i)));
    }
    const Sched1ProjectionView v =
        ProjectPostReloadBlockToSched1View(pre_sched2_insns, mm, {}, Sched1ProjectionContext{});
    if (IsAchievable(v.core_insns, v.facts_s1, mm, Phase::kSched1, v.live_at_end_s1)) {
      break;
    }
    const std::vector<int> s1_ord = ScheduleSched1ViewCoreOrder(v, mm);
    ASSERT_EQ(s1_ord.size(), sched1_texts.size());
    std::vector<std::string> next_texts;
    next_texts.reserve(s1_ord.size());
    int next_xor = -1;
    int next_rmw = -1;
    for (size_t p = 0; p < s1_ord.size(); ++p) {
      const int orig = v.core_to_orig_index[static_cast<size_t>(s1_ord[p])];
      if (orig == xor_s1_idx) next_xor = static_cast<int>(p);
      if (orig == rmw_s1_idx) next_rmw = static_cast<int>(p);
      next_texts.push_back(sched1_texts[static_cast<size_t>(orig)]);
    }
    sched1_texts = std::move(next_texts);
    xor_s1_idx = next_xor;
    rmw_s1_idx = next_rmw;
  }
  ASSERT_GE(xor_s1_idx, 0);
  ASSERT_GT(rmw_s1_idx, xor_s1_idx);
  const Sched1ProjectionView pre_s1_view =
      ProjectPostReloadBlockToSched1View(pre_sched2_insns, mm, {}, Sched1ProjectionContext{});
  ASSERT_TRUE(IsAchievable(pre_s1_view.core_insns, pre_s1_view.facts_s1, mm, Phase::kSched1,
                           pre_s1_view.live_at_end_s1));

  RegFacts facts_s2;
  facts_s2.max_reg_num = 72;
  const DepGraph g_s2 = Analyze(pre_sched2_insns, facts_s2, mm, Phase::kSched2);
  const ScheduleResult s2_res = Schedule(pre_sched2_insns, g_s2, facts_s2, mm, Phase::kSched2, {});
  ASSERT_EQ(s2_res.order.size(), sched1_texts.size());

  // Verify `sched2` genuinely hoisted the `$s1` RMW ahead of `xor`, then
  // re-annotate `(REG_DEAD $s0)` on the later reader (`xor`) as Stage 0 raw
  // liveness produces.
  int rmw_post_idx = -1;
  int xor_post_idx = -1;
  std::vector<std::string> post_sched2_texts;
  post_sched2_texts.reserve(sched1_texts.size() + 1);
  for (size_t p = 0; p < s2_res.order.size(); ++p) {
    const int orig = s2_res.order[p];
    if (orig == rmw_s1_idx) {
      rmw_post_idx = static_cast<int>(p);
      post_sched2_texts.push_back(
          "(set (reg:SI 17 s1) (plus:SI (reg:SI 17 s1) (reg:SI 16 s0))) "
          "(expr_list:REG_DEAD (reg:SI 17 s1) (nil))");
    } else if (orig == xor_s1_idx) {
      xor_post_idx = static_cast<int>(p);
      post_sched2_texts.push_back(
          "(set (reg:SI 18 s2) (xor:SI (reg:SI 16 s0) (const_int 7))) "
          "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))");
    } else {
      post_sched2_texts.push_back(sched1_texts[static_cast<size_t>(orig)]);
    }
  }
  post_sched2_texts.push_back("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
  ASSERT_GE(rmw_post_idx, 0);
  ASSERT_GT(xor_post_idx, rmw_post_idx);

  // Positive: Stage 0 repairs the `combine_regs` conflict (`dst $s2 != $s0`)
  // and transfers `(REG_DEAD (reg:SI 16 s0))` from `xor` back to the `$s1` RMW.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    RtlBasicBlock blk;
    blk.id = 0;
    blk.instructions = post_sched2_texts;
    blk.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks.push_back(std::move(blk));
    AttributeSched2PureReaderRegDeadNotes(&cfg, o2_prof);
    EXPECT_NE(cfg.rpo_blocks[0].instructions[static_cast<size_t>(rmw_post_idx)].find(
                  "REG_DEAD (reg:SI 16 s0)"),
              std::string::npos)
        << cfg.rpo_blocks[0].instructions[static_cast<size_t>(rmw_post_idx)];
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[static_cast<size_t>(xor_post_idx)].find(
                  "REG_DEAD (reg:SI 16 s0)"),
              std::string::npos)
        << cfg.rpo_blocks[0].instructions[static_cast<size_t>(xor_post_idx)];
  }

  // Negative contrast: when the later reader writes `$s0` itself (`$s0 = $s0 ^ 7`,
  // no `combine_regs` contradiction and WAR-pinned after the `$s1` RMW),
  // `(REG_DEAD (reg:SI 16 s0))` stays on the later reader.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    RtlBasicBlock blk;
    blk.id = 0;
    blk.instructions = post_sched2_texts;
    blk.instructions[static_cast<size_t>(xor_post_idx)] =
        "(set (reg:SI 16 s0) (xor:SI (reg:SI 16 s0) (const_int 7))) "
        "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))";
    for (size_t idx = static_cast<size_t>(xor_post_idx) + 1; idx < blk.instructions.size(); ++idx) {
      if (blk.instructions[idx].find("(reg:SI 18 s2)") != std::string::npos) {
        blk.instructions[idx] =
            "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 17 s1) (reg:SI 16 s0))) "
            "(expr_list:REG_DEAD (reg:SI 17 s1) (expr_list:REG_DEAD (reg:SI 16 s0) (nil)))";
      }
    }
    blk.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks.push_back(std::move(blk));
    AttributeSched2PureReaderRegDeadNotes(&cfg, o2_prof);
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[static_cast<size_t>(rmw_post_idx)].find(
                  "REG_DEAD (reg:SI 16 s0)"),
              std::string::npos)
        << cfg.rpo_blocks[0].instructions[static_cast<size_t>(rmw_post_idx)];
    EXPECT_NE(cfg.rpo_blocks[0].instructions[static_cast<size_t>(xor_post_idx)].find(
                  "REG_DEAD (reg:SI 16 s0)"),
              std::string::npos)
        << cfg.rpo_blocks[0].instructions[static_cast<size_t>(xor_post_idx)];
  }
}
TEST(SchedStage0AttributionTest,
     PreservesPostReloadOrderSafetyIncomingStackParamAndBaseRegDeathEquivWindow) {
  const CompilationProfile mips1_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const MachineModel mm = MachineModel::FromProfile(mips1_o2);
  const RegFacts facts;

  // 1. Positive + negative (`function.c:3832-3834`, `local-alloc.c:1049-1055`):
  //    an incoming stack-parameter load `[sp + frame_size + 16]` carrying
  //    `REG_EQUIV (mem ...)` was attached by `assign_parms` (bypassing
  //    `validate_equiv_mem`), so moving an unrelated memory store `[2]` into
  //    `[0, 1]` keeps `mem_equiv_valid` unaffected when `stack_layout.valid` is
  //    true (positive), while rejecting the same move when `stack_layout.valid`
  //    is false (negative contrast).
  {
    PostReloadStackLayout layout;
    layout.valid = true;
    layout.frame_size = 32;
    layout.starting_frame_offset = 16;
    const std::vector<Insn> base_block = {
        MakeInsn("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48)))) "
                 "(expr_list:REG_EQUIV (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (nil))",
                 0),
        MakeInsn("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (const_int 1))) "
                 "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))",
                 1),
        MakeInsn("(set (mem:SI (reg:SI 4 a0)) (reg:SI 5 a1))", 2),
        MakeInsn("(use (reg/i:SI 2 v0))", 3),
    };
    EXPECT_TRUE(PreservesPostReloadOrderSafety(
        base_block, /*cand_in_base=*/{0, 2, 1, 3}, /*prologue_end=*/0, /*epilogue_begin=*/3,
        /*live_at_end_s2=*/{}, /*cfg_copy_pairs=*/{}, facts, mm,
        /*allow_pure_reader_reg_dead_transfer=*/false, layout));
    EXPECT_FALSE(PreservesPostReloadOrderSafety(
        base_block, /*cand_in_base=*/{0, 2, 1, 3}, /*prologue_end=*/0, /*epilogue_begin=*/3,
        /*live_at_end_s2=*/{}, /*cfg_copy_pairs=*/{}, facts, mm,
        /*allow_pure_reader_reg_dead_transfer=*/false, PostReloadStackLayout{}));
  }

  // 2. Positive (`local-alloc.c:575, 580, 589-599, 1051-1055`): `sched2` hoisted
  //    `REG_DEAD $s0` (`[1]`) ahead of `REG_DEAD $a0` (`[2]`, base of `[0]`'s
  //    load `(set $s0 (mem $a0))` without `REG_EQUIV`). Restoring `[2]` into
  //    `[load_pos, cand_dst_death_pos)` (`cand = {0, 2, 1, 3}`) moves base
  //    death `d = 2` into `validate_equiv_mem`'s scan window (`bv = 1 -> cv = 0`)
  //    and passes `PreservesPostReloadOrderSafety`.
  {
    const std::vector<Insn> base_block = {
        MakeInsn("(set (reg:SI 16 s0) (mem:SI (reg:SI 4 a0)))", 0),
        MakeInsn("(set (reg:SI 3 v1) (plus:SI (reg:SI 16 s0) (const_int 5))) "
                 "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))",
                 1),
        MakeInsn("(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 4))) "
                 "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                 2),
        MakeInsn("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 3 v1) (reg:SI 8 t0))) "
                 "(expr_list:REG_DEAD (reg:SI 3 v1) (expr_list:REG_DEAD (reg:SI 8 t0) (nil)))",
                 3),
        MakeInsn("(use (reg/i:SI 2 v0))", 4),
    };
    EXPECT_TRUE(PreservesPostReloadOrderSafety(
        base_block, /*cand_in_base=*/{0, 2, 1, 3, 4}, /*prologue_end=*/0, /*epilogue_begin=*/4,
        /*live_at_end_s2=*/{}, /*cfg_copy_pairs=*/{}, facts, mm));

    // Negative: when `[0]` actually carries `(REG_EQUIV (mem:SI (reg:SI 4 a0)))`,
    // moving `REG_DEAD $a0` (`[2]`) into `[0, 1]` invalidates the present
    // `REG_EQUIV` and must be rejected.
    std::vector<Insn> with_equiv = base_block;
    with_equiv[0] = MakeInsn(
        "(set (reg:SI 16 s0) (mem:SI (reg:SI 4 a0))) "
        "(expr_list:REG_EQUIV (mem:SI (reg:SI 4 a0)) (nil))",
        0);
    EXPECT_FALSE(PreservesPostReloadOrderSafety(
        with_equiv, /*cand_in_base=*/{0, 2, 1, 3, 4}, /*prologue_end=*/0, /*epilogue_begin=*/4,
        /*live_at_end_s2=*/{}, /*cfg_copy_pairs=*/{}, facts, mm));
  }

  // 3. Negative (Inc 34 tightening): `bv = 1 -> cv = 0` caused by a memory store
  //    moving into `[load_pos, cand_dst_death_pos)` while `REG_DEAD $a0` stays
  //    OUTSIDE `[load_pos, cand_dst_death_pos)` (`d_pos >= cand_dst_death_pos`)
  //    must NOT be exempted by `HasBaseRegDeathMovedIntoValidateEquivWindow`.
  {
    const std::vector<Insn> base_block = {
        MakeInsn("(set (reg:SI 16 s0) (mem:SI (reg:SI 4 a0)))", 0),
        MakeInsn("(set (reg:SI 3 v1) (plus:SI (reg:SI 16 s0) (const_int 5))) "
                 "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))",
                 1),
        MakeInsn("(set (mem:SI (reg:SI 5 a1)) (reg:SI 6 a2))", 2),
        MakeInsn("(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 4))) "
                 "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                 3),
        MakeInsn("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 3 v1) (reg:SI 8 t0))) "
                 "(expr_list:REG_DEAD (reg:SI 3 v1) (expr_list:REG_DEAD (reg:SI 8 t0) (nil)))",
                 4),
        MakeInsn("(use (reg/i:SI 2 v0))", 5),
    };
    EXPECT_FALSE(PreservesPostReloadOrderSafety(
        base_block, /*cand_in_base=*/{0, 2, 1, 3, 4, 5}, /*prologue_end=*/0, /*epilogue_begin=*/5,
        /*live_at_end_s2=*/{}, /*cfg_copy_pairs=*/{}, facts, mm));
  }

  // 4. Positive + negative Stage 0 (`StripSched2SpuriousLoadMemRegEquivNotes`):
  //    trace a `-O2 -mips1` high-pressure FP leaf function where `sched2` hoists
  //    `REG_DEAD` of a loaded value ahead of `REG_DEAD $a0` (the load's base).
  //    Attaching a spurious Stage-0 `REG_EQUIV` onto that load causes
  //    `AttributeSched2PureReaderRegDeadNotes` to strip it when recovering the
  //    `kSched1`-achievable preimage (positive), while preserving a valid
  //    `REG_EQUIV` on an earlier load whose `REG_DEAD` precedes `REG_DEAD $a0`
  //    even in the `kSched1` preimage (negative contrast).
  {
    const std::string src = R"(
float SpuriousLoadEquivLeaf(const float* f, float* out) {
  float x0 = f[0] * 1.25f + 0.5f;
  float x1 = f[1] * 1.5f - 0.25f;
  float x2 = f[2] * 0.75f + 1.0f;
  float x3 = f[3] * 2.0f - 1.5f;
  float x4 = f[4] + x0 * 0.125f;
  float x5 = f[5] - x1 * 0.125f;
  float x6 = f[6] + x2 * 0.25f;
  float x7 = f[7] - x3 * 0.25f;
  float x8 = f[8] * x4 + x5;
  float x9 = f[9] * x6 - x7;
  float cross = (x0 * x9) + (x1 * x8) + (x2 * x7) + (x3 * x6) + (x4 * x5);
  out[0] = (x0 + x5) * (x1 + x6) + (x2 + x7) * (x3 + x8);
  out[1] = (x4 - x9) + (x0 - x8) + (x1 - x7);
  return cross + x0 + x9;
}
)";
    GccContext ctx;
    FunctionHooks hooks(&ctx);
    const CompilationProfile prof{.optimize_level = 2,
                                  .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"}};
    const FunctionCompilationTrace trace =
        hooks.TraceForwardCompilation(src, "SpuriousLoadEquivLeaf", prof.c_flags, "spurious_equiv");
    bool checked = false;
    for (const SubfunctionBoundarySnapshot& snap : trace.subfunction_snapshots) {
      if (snap.subfunction_id != SubfunctionId::kScheduleBlockSched2) {
        continue;
      }
      checked = true;
      RtlControlFlowGraph cfg = snap.post_state;
      ASSERT_FALSE(cfg.rpo_blocks.empty());
      int dead_a0_orig_idx = -1;
      int spurious_idx = -1;
      int last_a0_idx = -1;
      int valid_idx = -1;
      for (size_t i = 0; i < cfg.rpo_blocks[0].instructions.size(); ++i) {
        const std::string& s = cfg.rpo_blocks[0].instructions[i];
        if (s.find("(mem/s/u:SF (plus:SI (reg/v:SI 4 a0) (const_int 32)))") != std::string::npos) {
          dead_a0_orig_idx = static_cast<int>(i);
        } else if (s.find("(mem/s/u:SF (plus:SI (reg/v:SI 4 a0) (const_int 28)))") !=
                   std::string::npos) {
          spurious_idx = static_cast<int>(i);
        } else if (s.find("(mem/s/u:SF (plus:SI (reg/v:SI 4 a0) (const_int 20)))") !=
                   std::string::npos) {
          last_a0_idx = static_cast<int>(i);
        } else if (s.find("REG_EQUIV (mem/u:SF (reg/v:SI 4 a0))") != std::string::npos) {
          valid_idx = static_cast<int>(i);
        }
      }
      ASSERT_GE(dead_a0_orig_idx, 0) << cfg.FormatSummary();
      ASSERT_GE(spurious_idx, 0) << cfg.FormatSummary();
      ASSERT_GE(last_a0_idx, 0) << cfg.FormatSummary();
      // Mirror binary-lifted Stage 0 input: `(REG_DEAD a0)` sits on the
      // post-`sched2` last reader (`const_int 20`, sunk past `const_int 32`)
      // and `const_int 28` carries a spurious Stage-0 `REG_EQUIV`.
      {
        auto pn32 = ParsePatternAndNotes(cfg.rpo_blocks[0].instructions[dead_a0_orig_idx]);
        auto pn28 = ParsePatternAndNotes(cfg.rpo_blocks[0].instructions[spurious_idx]);
        auto pn20 = ParsePatternAndNotes(cfg.rpo_blocks[0].instructions[last_a0_idx]);
        ASSERT_TRUE(pn32.ok() && pn28.ok() && pn20.ok());
        std::vector<RtlRegNote> kept32;
        for (const RtlRegNote& n : pn32->reg_notes) {
          if (n.kind == RtlMachineMode::kRegDead && n.datum.IsReg() && n.datum.RegNo() == 4) {
            pn20->reg_notes.push_back(n);
          } else {
            kept32.push_back(n);
          }
        }
        pn28->reg_notes.push_back(RtlRegNote{
            .kind = RtlMachineMode::kRegEquiv,
            .list_op = RtlOp::kExprList,
            .datum = pn28->pattern.SetSrc(),
        });
        cfg.rpo_blocks[0].instructions[dead_a0_orig_idx] =
            FormatPatternAndNotes(pn32->pattern, kept32);
        cfg.rpo_blocks[0].instructions[spurious_idx] =
            FormatPatternAndNotes(pn28->pattern, pn28->reg_notes);
        cfg.rpo_blocks[0].instructions[last_a0_idx] =
            FormatPatternAndNotes(pn20->pattern, pn20->reg_notes);
      }
      cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
      AttributeSched2PureReaderRegDeadNotes(&cfg, prof);
      EXPECT_EQ(cfg.rpo_blocks[0].instructions[static_cast<size_t>(spurious_idx)].find("REG_EQUIV"),
                std::string::npos)
          << cfg.rpo_blocks[0].instructions[static_cast<size_t>(spurious_idx)];
      if (valid_idx >= 0) {
        EXPECT_NE(cfg.rpo_blocks[0].instructions[static_cast<size_t>(valid_idx)].find("REG_EQUIV"),
                  std::string::npos)
            << cfg.rpo_blocks[0].instructions[static_cast<size_t>(valid_idx)];
      }
    }
    EXPECT_TRUE(checked);
  }
}
TEST(SchedStage0AttributionTest, AttributeSched2SplitRmwLoadRegEquivRecoveryPositiveAndNegative) {
  // `local-alloc.c:1021, 1049-1055`: when `SelectMinimalCombineRegsRmwSplits`
  // attaches `(REG_DEAD r)` to a self-RMW whose producer is a `MEM` load
  // `(set (reg r) (mem/u ...))` without an existing `REG_EQUIV` note (skipped
  // by `SynthesizePostReloadMemRegEquivNotes` as multi-set even though `r`
  // dies later in `base_block`), `AttributeSched2PureReaderRegDeadNotes` must
  // recover the load `REG_EQUIV` note when the RMW is split (positive) and must
  // NOT attach `REG_EQUIV` when no RMW split occurs (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"}};
  const CompilationProfile no_s1_prof{
      .optimize_level = 2,
      .c_flags = {"-O2", "-fno-schedule-insns", "-mips1", "-funsigned-char", "-Wa,-O2"}};

  auto make_cfg = []() {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29};
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    // Two independent chains: `v1 = mem/u[a0]; v1 = v1 + 1` (unsplit self-RMW
    // without `REG_DEAD v1`, so `v1` is multi-set until split) interleaved with
    // `t0 = mem/u[a1]; t0 = t0 + 2` (single-set with `REG_DEAD t0`).
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 8 t0) (mem/u:SI (reg:SI 5 a1)))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 3 v1) (mem/u:SI (reg:SI 4 a0)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (const_int 2))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (const_int 1)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 3 v1))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (expr_list:REG_DEAD (reg:SI 3 v1) (nil)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");
    return cfg;
  };

  // Positive (`-O2`): splitting the self-RMW on `v1` restores both
  // `(REG_DEAD v1)` on `v1 = v1 + 1` and `(REG_EQUIV (mem/u:SI (reg:SI 4 a0)))`
  // on the `v1` load.
  {
    RtlControlFlowGraph cfg = make_cfg();
    AttributeSched2PureReaderRegDeadNotes(&cfg, o2_prof);
    EXPECT_NE(cfg.rpo_blocks[0].instructions[1].find("REG_EQUIV (mem/u:SI (reg:SI 4 a0))"),
              std::string::npos)
        << cfg.FormatSummary();
    EXPECT_NE(cfg.rpo_blocks[0].instructions[3].find("REG_DEAD (reg:SI 3 v1)"), std::string::npos)
        << cfg.FormatSummary();
  }

  // Negative (`-fno-schedule-insns`): `AttributeSched2PureReaderRegDeadNotes`
  // does not run and neither `REG_DEAD` nor `REG_EQUIV` is attached.
  {
    RtlControlFlowGraph cfg = make_cfg();
    AttributeSched2PureReaderRegDeadNotes(&cfg, no_s1_prof);
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[1].find("REG_EQUIV"), std::string::npos)
        << cfg.FormatSummary();
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[3].find("REG_DEAD"), std::string::npos)
        << cfg.FormatSummary();
  }
}
TEST(SchedStage0AttributionTest,
     AttributeSched2PureReaderRegDeadNotesSkipsCrossBankFprReloadDeadOnCallDelaySlot) {
  // `reload1.c:5641, 6102-6130` (`emit_reload_insns`; MIPS does not define
  // `PRESERVE_DEATH_INFO_REGNO_P`): when `BuildStage0UnpackedDelayViewCfg`
  // restores `REG_DEAD` notes from `ReconstructRtlLiveness` onto an unpacked
  // call delay slot that carried a `(REG_DEAD (const_int 0))` placeholder, it
  // must NOT attach `(REG_DEAD fpr)` for a cross-bank `"f"` GPR->FPR (`mtc1`)
  // input reload scratch register (positive), whereas a direct memory load into
  // the same FPR DOES retain `(REG_DEAD fpr)` (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"}};
  auto make_cfg = [](bool use_cross_bank_mtc1_reload) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 29, 44};
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    // Symmetric pair of FP chains (`$f20` already split with `REG_DEAD $f20` vs
    // `$f30` unsplit self-RMW in the call delay slot) so `sched1` achievability
    // requires splitting `$f30` at the delay slot and committing `updated_base`
    // notes back into the `(sequence [(call_insn ...) (insn ...)])`.
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SF 52 $f20) (mem/u:SF (reg:SI 6 a2)))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SF 62 $f30) (mem/u:SF (reg:SI 4 a0)))");
    if (use_cross_bank_mtc1_reload) {
      cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SF 40 $f8) (reg:SF 5 a1))");
    } else {
      cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SF 40 $f8) (mem/u:SF (reg:SI 5 a1)))");
    }
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SF 52 $f20) (plus:SF (reg:SF 52 $f20) (reg:SF 44 $f12))) "
        "(expr_list:REG_DEAD (reg:SF 52 $f20) (expr_list:REG_DEAD (reg:SF 44 $f12) (nil)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(sequence [(call_insn (parallel[ "
        "(call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] ) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))) "
        "(insn (set (reg:SF 62 $f30) (plus:SF (reg:SF 62 $f30) (reg:SF 40 $f8))) "
        "(expr_list:REG_DEAD (const_int 0) (nil)))])");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 52 $f20) (reg:SF 62 $f30))) "
        "(expr_list:REG_DEAD (reg:SF 52 $f20) (expr_list:REG_DEAD (reg:SF 62 $f30) (nil)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(use (reg/i:SF 32 $f0)) (expr_list:REG_DEAD (reg/i:SF 32 $f0) (nil))");
    cfg.rpo_blocks[0].rtl_insns[4].has_explicit_call_fusage = true;
    auto fusage_pn = ParsePatternAndNotes("(use (reg:SI 5 a1))");
    if (fusage_pn.ok()) {
      cfg.rpo_blocks[0].rtl_insns[4].call_fusage = {fusage_pn->pattern};
    }
    return cfg;
  };

  // Positive: cross-bank `mtc1` input reload `(set (reg:SF 40 $f8) (reg:SF 5 a1))`
  // commits `(REG_DEAD (reg:SF 62 $f30))` onto the unpacked delay slot WITHOUT
  // injecting a spurious `(REG_DEAD (reg:SF 40 $f8))`.
  {
    RtlControlFlowGraph cfg =
        InvertPass01DbrSchedule(make_cfg(/*use_cross_bank_mtc1_reload=*/true), o2_prof);
    AttributeSched2PureReaderRegDeadNotes(&cfg, o2_prof);
    bool found_f30_plus = false;
    for (const std::string& insn : cfg.rpo_blocks[0].instructions) {
      if (insn.find("(plus:SF (reg:SF 62 $f30) (reg:SF 40 $f8))") != std::string::npos) {
        found_f30_plus = true;
        EXPECT_NE(insn.find("REG_DEAD (reg:SF 62 $f30)"), std::string::npos) << insn;
        EXPECT_EQ(insn.find("REG_DEAD (reg:SF 40 $f8)"), std::string::npos) << insn;
      }
    }
    EXPECT_TRUE(found_f30_plus) << cfg.FormatSummary();
  }

  // Negative: a direct memory load `(set (reg:SF 40 $f8) (mem/u:SF (reg:SI 5 a1)))`
  // is NOT a cross-bank `mtc1` input reload, so `(REG_DEAD (reg:SF 40 $f8))`
  // MUST be restored onto the unpacked delay slot alongside `(REG_DEAD (reg:SF 62 $f30))`.
  {
    RtlControlFlowGraph cfg =
        InvertPass01DbrSchedule(make_cfg(/*use_cross_bank_mtc1_reload=*/false), o2_prof);
    AttributeSched2PureReaderRegDeadNotes(&cfg, o2_prof);
    bool found_f30_plus = false;
    for (const std::string& insn : cfg.rpo_blocks[0].instructions) {
      if (insn.find("(plus:SF (reg:SF 62 $f30) (reg:SF 40 $f8))") != std::string::npos) {
        found_f30_plus = true;
        EXPECT_NE(insn.find("REG_DEAD (reg:SF 62 $f30)"), std::string::npos) << insn;
        EXPECT_NE(insn.find("REG_DEAD (reg:SF 40 $f8)"), std::string::npos) << insn;
      }
    }
    EXPECT_TRUE(found_f30_plus) << cfg.FormatSummary();
  }
}
TEST(SchedStage0AttributionTest,
     AttributeSched2PureReaderRegDeadNotesSynthesizesB0Jump2DeletedPreCallArgCopy) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};

  auto make_cfg = [](bool clobber_a0_before_call) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& blk = cfg.rpo_blocks[0];
    blk.id = 0;
    blk.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 4 a0))");
    blk.AddPatternOnly("(set (reg:SF 54 $f22) (mem:SF (reg:SI 16 s0)))");
    blk.AddPatternOnly("(set (reg:SF 52 $f20) (mem:SF (plus:SI (reg:SI 16 s0) (const_int 4))))");
    if (clobber_a0_before_call) {
      blk.AddPatternOnly("(set (reg:SI 4 a0) (const_int 99))");
    }
    blk.AddPatternOnly(
        "(parallel[ (set (reg:SF 32 $f0) (call (mem:SI (symbol_ref:SI (\"step\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    blk.AddPatternOnly(
        "(set (reg:SF 52 $f20) (plus:SF (reg:SF 52 $f20) (reg:SF 54 $f22))) "
        "(expr_list:REG_DEAD (reg:SF 54 $f22) (nil))");
    blk.AddPatternOnly(
        "(set (mem:SF (plus:SI (reg:SI 16 s0) (const_int 8))) (reg:SF 52 $f20)) "
        "(expr_list:REG_DEAD (reg:SI 16 s0) (expr_list:REG_DEAD (reg:SF 52 $f20) (nil)))");
    blk.AddPatternOnly("(use (reg/i:SF 32 $f0))");
    const size_t call_idx = clobber_a0_before_call ? 4u : 3u;
    blk.rtl_insns[call_idx].has_explicit_call_fusage = true;
    blk.rtl_insns[call_idx].call_fusage = {
        RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4)),
    };
    return cfg;
  };

  // Positive (`jump.c:434-465` + `sched.c:1730-1733`): Stage 2
  // (`InvertPass02Jump2CrossJump`) restores the `jump2`-deleted pre-call
  // `(set a0 s0)` copy, enabling post-Stage-2 `AttributeSched2PureReaderRegDeadNotes`
  // to attribute post-call RMW `(REG_DEAD $f20)` on `plus:SF`.
  {
    RtlControlFlowGraph pos_cfg =
        InvertPass02Jump2CrossJump(make_cfg(/*clobber_a0_before_call=*/false), o2_prof);
    AttributeSched2PureReaderRegDeadNotes(&pos_cfg, o2_prof);
    bool found_f20_dead = false;
    for (const std::string& insn : pos_cfg.rpo_blocks[0].instructions) {
      if (insn.find("(plus:SF (reg:SF 52 $f20) (reg:SF 54 $f22))") != std::string::npos &&
          insn.find("REG_DEAD (reg:SF 52 $f20)") != std::string::npos) {
        found_f20_dead = true;
      }
    }
    EXPECT_TRUE(found_f20_dead) << pos_cfg.FormatSummary();
  }

  // Negative: when `$a0` is overwritten by `(set a0 99)` before the call,
  // Stage 2 does not restore a redundant `(set a0 s0)` copy and post-Stage-2
  // attribution preserves instruction count.
  {
    RtlControlFlowGraph neg_cfg =
        InvertPass02Jump2CrossJump(make_cfg(/*clobber_a0_before_call=*/true), o2_prof);
    const size_t orig_len = neg_cfg.rpo_blocks[0].instructions.size();
    AttributeSched2PureReaderRegDeadNotes(&neg_cfg, o2_prof);
    EXPECT_EQ(neg_cfg.rpo_blocks[0].instructions.size(), orig_len);
  }

  // Positive 2 (delay-slot lower-arg ordering): after Stage 1 unpacks the
  // call/branch delay slots and Stage 2 restores the `jump2`-deleted pre-call
  // arg copies (`$a1`, `$a2`), post-Stage-2 `AttributeSched2PureReaderRegDeadNotes`
  // attributes `(REG_DEAD s0)` on the post-call `and` RMW.
  {
    const CompilationProfile mips2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 32;
    cfg.rpo_blocks.resize(2);
    RtlBasicBlock& blk = cfg.rpo_blocks[0];
    blk.id = 0;
    blk.successors = {1};
    blk.AddPatternOnly("(set (reg/f:SI 29 sp) (plus:SI (reg/f:SI 29 sp) (const_int -32)))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg/f:SI 29 sp) (const_int 20))) (reg:SI 17 s1))");
    blk.AddPatternOnly(
        "(set (reg:SI 17 s1) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg/f:SI 29 sp) (const_int 24))) (reg:SI 18 s2))");
    blk.AddPatternOnly("(set (reg:SI 18 s2) (reg:SI 5 a1))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg/f:SI 29 sp) (const_int 16))) (reg:SI 16 s0))");
    blk.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 6 a2))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg/f:SI 29 sp) (const_int 28))) (reg:SI 31 ra))");
    blk.AddPatternOnly(
        "(sequence[ (call_insn (parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI "
        "(\"step\"))) (const_int 16))) (clobber (reg:SI 31 ra)) ] )) "
        "(insn (set (reg:SI 4 a0) (const_int 1))) ] )");
    blk.AddPatternOnly("(set (reg:SI 16 s0) (and:SI (reg:SI 16 s0) (const_int 2)))");
    blk.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 17 s1) (const_int 4))) (reg:SI 18 s2))");
    blk.AddPatternOnly(
        "(set (mem:HI (plus:SI (reg:SI 17 s1) (const_int 8))) (subreg:HI (reg:SI 2 v0) 0))");
    blk.AddPatternOnly(
        "(sequence[ (jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 16 s0) (const_int 0)) "
        "(label_ref L1) (pc))) (expr_list:REG_DEAD (reg:SI 16 s0) (nil))) "
        "(insn (set (mem:SI (reg:SI 17 s1)) (reg:SI 2 v0)) "
        "(expr_list:REG_DEAD (reg:SI 17 s1) (nil))) ] )");
    RtlBasicBlock& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.AddPatternOnly("(set (reg:SI 4 a0) (reg:SI 18 s2))");
    b1.AddPatternOnly("(set (reg:SI 5 a1) (reg:SI 2 v0))");
    b1.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"notify\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    b1.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg/f:SI 29 sp) (const_int 28))))");
    b1.AddPatternOnly("(set (reg:SI 18 s2) (mem:SI (plus:SI (reg/f:SI 29 sp) (const_int 24))))");
    b1.AddPatternOnly("(set (reg:SI 17 s1) (mem:SI (plus:SI (reg/f:SI 29 sp) (const_int 20))))");
    b1.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg/f:SI 29 sp) (const_int 16))))");
    b1.AddPatternOnly("(set (reg/f:SI 29 sp) (plus:SI (reg/f:SI 29 sp) (const_int 32)))");
    b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    RtlControlFlowGraph lifted =
        InvertPass02Jump2CrossJump(InvertPass01DbrSchedule(cfg, mips2_prof), mips2_prof);
    AttributeSched2PureReaderRegDeadNotes(&lifted, mips2_prof);
    bool found_and_dead_s0 = false;
    for (const std::string& insn : lifted.rpo_blocks[0].instructions) {
      if (insn.find("(and:SI (reg:SI 16 s0) (const_int 2))") != std::string::npos &&
          insn.find("REG_DEAD (reg:SI 16 s0)") != std::string::npos) {
        found_and_dead_s0 = true;
      }
    }
    EXPECT_TRUE(found_and_dead_s0) << lifted.FormatSummary();
  }
}
TEST(SchedStage0AttributionTest, AttributeSched2ErasedMemAliasFlagsPositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  // Positive (`varasm.c:601-604`, `expr.c:4534, 4571-4586, 4889`, `sched.c:817-882`):
  // Compile a small synthetic function combining a read-only static table
  // (`k_ro_tbl`), a read-only struct pointer (`r`), and a writable pointer
  // (`out`) modified both directly (`*out`) and through a derived index
  // (`out[sel & 3]`). Erase `/s`/`/u` from its `.dbr` CFG (mirroring `final.c`),
  // and verify:
  //   - Negative 1: `-O1` is a complete no-op.
  //   - Positive: `-O2` recovers minimal `/u`/`/s` flags, preserves `kSched2`
  //     achievability, and never marks derived-written `out` (`a1`) as `/u`.
  //   - Negative 2: running a second time on the attributed CFG is a no-op.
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

    // Negative 1: `-O1` is a complete no-op.
    RtlControlFlowGraph o1_cfg = cfg;
    EXPECT_FALSE(AttributeSched2ErasedMemAliasFlags(&o1_cfg, o1_prof));
    EXPECT_EQ(o1_cfg.rpo_blocks[0].instructions, cfg.rpo_blocks[0].instructions);

    // Positive: `-O2` recovers erased `/u` / `/s` alias flags.
    EXPECT_TRUE(AttributeSched2ErasedMemAliasFlags(&cfg, prof));
    bool saw_recovered_flag = false;
    for (const std::string& line : cfg.rpo_blocks[0].instructions) {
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
    EXPECT_TRUE(saw_recovered_flag);

    // Negative 3: running a second time on the attributed CFG is a strict no-op.
    const std::vector<std::string> after_first = cfg.rpo_blocks[0].instructions;
    EXPECT_FALSE(AttributeSched2ErasedMemAliasFlags(&cfg, prof));
    EXPECT_EQ(cfg.rpo_blocks[0].instructions, after_first);
  }
}
TEST(SchedStage0AttributionTest,
     AttributeSched2PureReaderRegDeadNotesStripsStaleSunkStoreRegEquiv) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  // Positive (`local-alloc.c:540-603, 990-1000`, `sched.c:3764-3830`):
  // Compile a small synthetic function with a local stack array where `sched2`
  // sinks a store `buf[5] = v` past an earlier pure reader of `v`. Simulate
  // Stage 0 liveness placing `(REG_DEAD v)` on the sunk store and synthesizing
  // a spurious Rule-A `REG_EQUIV (mem/s:SI (plus:SI (reg:SI 30 $fp) (const_int ...)))`
  // on `v`'s def, then verify `AttributeSched2PureReaderRegDeadNotes` transfers
  // `(REG_DEAD v)` back to the pure reader AND strips the stale `"$fp"` `REG_EQUIV`.
  {
    constexpr std::string_view kSrc = R"c(
static int g_acc = 7;
int SynthSunkLocalStore(const int* in, int* out, int idx) {
  int buf[6];
  int x0 = in[0];
  int x1 = in[1];
  int x2 = in[2];
  int x3 = in[3];
  buf[0] = x0 * 3 + g_acc;
  buf[1] = x1 ^ (buf[0] + idx);
  buf[2] = x2 + buf[1];
  buf[3] = x3 - buf[0];
  out[idx & 3] = buf[2] ^ buf[3];
  buf[4] = out[0] + buf[1];
  buf[5] = buf[4] + buf[3];
  g_acc = buf[5] ^ x0;
  return buf[0] - buf[5] + buf[2];
}
)c";
    GccContext ctx;
    FunctionHooks hooks(&ctx);
    const FunctionCompilationTrace trace =
        hooks.TraceForwardCompilation(kSrc, "SynthSunkLocalStore", o2_prof.c_flags);
    const auto dbr_it = trace.pass_snapshots.find(RtlPassKind::kDbr);
    ASSERT_NE(dbr_it, trace.pass_snapshots.end());
    ASSERT_FALSE(dbr_it->second.rpo_blocks.empty());

    // Find a local stack store `(set (mem/s:SI (plus (reg 29 sp) off)) (reg r))`
    // that was sunk after a pure reader of `r` (so `r` carries `REG_DEAD` on
    // the earlier reader in `.dbr`, NOT on the store).
    RtlControlFlowGraph cfg = dbr_it->second;
    RtlBasicBlock& blk = cfg.rpo_blocks[0];
    std::vector<RtlPatternAndNotes> pns;
    pns.reserve(blk.instructions.size());
    for (const std::string& line : blk.instructions) {
      auto parsed = ParsePatternAndNotes(line);
      ASSERT_TRUE(parsed.ok()) << line;
      pns.push_back(std::move(*parsed));
    }
    int def_idx = -1;
    int reader_idx = -1;
    int store_idx = -1;
    int target_reg = -1;
    int64_t stack_off = -1;
    for (int j = static_cast<int>(pns.size()) - 1; j >= 1; --j) {
      const RtlExpr& pat = pns[static_cast<size_t>(j)].pattern;
      if (pat.op != RtlOp::kSet || pat.children.size() != 2 || pat.SetDest().op != RtlOp::kMem ||
          pat.SetSrc().op != RtlOp::kReg || pat.SetSrc().IsArgPointerReg()) {
        continue;
      }
      const RtlExpr& addr = pat.SetDest().children[0];
      if (addr.op != RtlOp::kPlus || addr.children.size() != 2 ||
          addr.children[0].op != RtlOp::kReg || addr.children[0].RegNo() != 29 ||
          addr.children[1].op != RtlOp::kConstInt) {
        continue;
      }
      const int r = pat.SetSrc().RegNo();
      int found_reader = -1;
      int found_def = -1;
      for (int i = j - 1; i >= 0; --i) {
        const auto& pn = pns[static_cast<size_t>(i)];
        if (pn.pattern.op == RtlOp::kSet && pn.pattern.SetDest().op == RtlOp::kReg &&
            pn.pattern.SetDest().RegNo() == r) {
          found_def = i;
          break;
        }
        for (const RtlRegNote& note : pn.reg_notes) {
          if (note.kind == RtlMachineMode::kRegDead && note.datum.op == RtlOp::kReg &&
              note.datum.RegNo() == r) {
            found_reader = i;
          }
        }
      }
      if (found_reader >= 0 && found_def >= 0) {
        def_idx = found_def;
        reader_idx = found_reader;
        store_idx = j;
        target_reg = r;
        stack_off = addr.children[1].int_val;
        break;
      }
    }
    ASSERT_GE(store_idx, 0);
    ASSERT_GE(reader_idx, 0);
    ASSERT_GE(def_idx, 0);

    // Move `(REG_DEAD r)` from `reader_idx` to `store_idx` and attach the stale
    // Stage-0 Rule-A `REG_EQUIV (mem/s:SI (plus:SI (reg:SI 30 $fp) (const_int off)))`
    // onto `def_idx` (spelling hard reg 30 as `"$fp"`).
    auto& reader_notes = pns[static_cast<size_t>(reader_idx)].reg_notes;
    RtlRegNote moved_dead;
    for (auto it = reader_notes.begin(); it != reader_notes.end(); ++it) {
      if (it->kind == RtlMachineMode::kRegDead && it->datum.op == RtlOp::kReg &&
          it->datum.RegNo() == target_reg) {
        moved_dead = *it;
        reader_notes.erase(it);
        break;
      }
    }
    pns[static_cast<size_t>(store_idx)].reg_notes.push_back(moved_dead);
    RtlRegNote stale_equiv;
    stale_equiv.kind = RtlMachineMode::kRegEquiv;
    stale_equiv.list_op = RtlOp::kExprList;
    RtlExpr fp_reg = RtlExpr::MakeReg(RtlMachineMode::kSi, 30);
    fp_reg.str_val = "$fp";
    RtlExpr eq_mem =
        RtlExpr::MakeMem(RtlMachineMode::kSi,
                         RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi, std::move(fp_reg),
                                             RtlExpr::MakeConstInt(stack_off)));
    eq_mem.flags.in_struct = true;
    stale_equiv.datum = std::move(eq_mem);
    pns[static_cast<size_t>(def_idx)].reg_notes.push_back(std::move(stale_equiv));
    for (int idx : {def_idx, reader_idx, store_idx}) {
      blk.instructions[static_cast<size_t>(idx)] =
          pns[static_cast<size_t>(idx)].ToGccPrintRtlString();
    }
    blk.SyncRtlInsnsFromInstructions();

    AttributeSched2PureReaderRegDeadNotes(&cfg, o2_prof);
    const std::string& def_line = cfg.rpo_blocks[0].instructions[static_cast<size_t>(def_idx)];
    const std::string& rdr_line = cfg.rpo_blocks[0].instructions[static_cast<size_t>(reader_idx)];
    const std::string& st_line = cfg.rpo_blocks[0].instructions[static_cast<size_t>(store_idx)];
    const std::string dead_needle = absl::StrCat("REG_DEAD (reg:SI ", target_reg, " ");
    EXPECT_NE(rdr_line.find(dead_needle), std::string::npos) << rdr_line;
    EXPECT_EQ(st_line.find(dead_needle), std::string::npos) << st_line;
    EXPECT_EQ(def_line.find("REG_EQUIV"), std::string::npos) << def_line;
  }

  // Negative: when the store precedes the pure reader (no `sched2` sunk-store
  // `REG_DEAD` transfer), a valid Rule-A `REG_EQUIV` note must be preserved.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 32;
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& blk = cfg.rpo_blocks[0];
    blk.id = 0;
    blk.AddPatternOnly("(set (reg/f:SI 29 sp) (plus:SI (reg/f:SI 29 sp) (const_int -32)))");
    blk.AddPatternOnly(
        "(set (reg:SI 3 v1) (plus:SI (reg:SI 4 a0) (const_int 7))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) "
        "(expr_list:REG_EQUIV (mem/s:SI (plus:SI (reg:SI 30 $fp) (const_int 20))) (nil)))");
    blk.AddPatternOnly("(set (mem/s:SI (plus:SI (reg/f:SI 29 sp) (const_int 20))) (reg:SI 3 v1))");
    blk.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (minus:SI (reg:SI 5 a1) (reg:SI 3 v1))) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (expr_list:REG_DEAD (reg:SI 3 v1) (nil)))");
    blk.AddPatternOnly("(set (reg/f:SI 29 sp) (plus:SI (reg/f:SI 29 sp) (const_int 32)))");
    blk.AddPatternOnly("(use (reg/i:SI 2 v0))");
    blk.AddPatternOnly("(return)");

    AttributeSched2PureReaderRegDeadNotes(&cfg, o2_prof);
    EXPECT_NE(cfg.rpo_blocks[0].instructions[1].find("REG_EQUIV"), std::string::npos)
        << cfg.rpo_blocks[0].instructions[1];
  }
}
TEST(SchedStage0AttributionTest,
     AttributeSched2ErasedMemAliasFlagsSuppressesDerivedPtrFromWrittenBase) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  // Negative (`sched.c:817-882`): reading via a pointer `q` derived from a
  // written base `a0` (`q = a0 + idx` or `q = a0 - idx`) must NEVER mark
  // loads through `q` as `/u`, whether the base write occurs before OR after
  // the derived read.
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

  // Positive control: with `a0` unwritten, `AttributeSched2ErasedMemAliasFlags`
  // attributes `/u` on `q_reg` (`q->a` at offset 0).
  const std::string q_needle = absl::StrCat(":SI ", q_reg, " ");
  {
    RtlControlFlowGraph pos_cfg = base_cfg;
    EXPECT_TRUE(AttributeSched2ErasedMemAliasFlags(&pos_cfg, prof));
    bool saw_u_on_q = false;
    for (const std::string& line : pos_cfg.rpo_blocks[0].instructions) {
      if (line.find(q_needle) != std::string::npos &&
          (line.find("mem/u:") != std::string::npos ||
           line.find("mem/s/u:") != std::string::npos)) {
        saw_u_on_q = true;
      }
    }
    EXPECT_TRUE(saw_u_on_q);
  }

  auto assert_no_u_on_q = [&](const RtlControlFlowGraph& cfg) {
    for (const std::string& line : cfg.rpo_blocks[0].instructions) {
      if (line.find(q_needle) != std::string::npos && line.find("(mem") != std::string::npos) {
        EXPECT_EQ(line.find("mem/u:"), std::string::npos) << line;
        EXPECT_EQ(line.find("mem/s/u:"), std::string::npos) << line;
      }
    }
  };

  // Negative 1 (write to base `a0` BEFORE derived read, `kPlus`):
  // Insert a store `(set (mem:SI (reg:SI 4 a0)) (reg:SI 7 a3))` before
  // `derive_idx` so `a0` is written before `q_reg` is derived and read;
  // `q_reg` must NEVER get `/u`.
  {
    RtlControlFlowGraph cfg = base_cfg;
    auto& insns = cfg.rpo_blocks[0].instructions;
    insns.insert(insns.begin() + static_cast<ptrdiff_t>(derive_idx),
                 "(set (mem:SI (reg:SI 4 a0)) (reg:SI 7 a3))");
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    AttributeSched2ErasedMemAliasFlags(&cfg, prof);
    assert_no_u_on_q(cfg);
  }

  // Negative 2 (write to base `a0` AFTER derived read `q->a`, `kPlus`):
  // Insert a store `(set (mem:SI (reg:SI 4 a0)) (reg:SI 7 a3))` right after the
  // `q_reg` read (while `a0` still holds `r`, before `(r != 0)` clobbers `a0`);
  // `q_reg` must NEVER get `/u`.
  {
    RtlControlFlowGraph cfg = base_cfg;
    auto& insns = cfg.rpo_blocks[0].instructions;
    ASSERT_GT(insns.size(), derive_idx + 2);
    insns.insert(insns.begin() + static_cast<ptrdiff_t>(derive_idx + 2),
                 "(set (mem:SI (reg:SI 4 a0)) (reg:SI 7 a3))");
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    AttributeSched2ErasedMemAliasFlags(&cfg, prof);
    assert_no_u_on_q(cfg);
  }

  // Negative 3 (`kMinus` derivation `q = a0 - idx` with write to `a0` after read):
  // Rewrite `derive_idx` to `(minus:SI (reg:SI 4 a0) <idx>)` + post-read write to `a0`.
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
    AttributeSched2ErasedMemAliasFlags(&cfg, prof);
    assert_no_u_on_q(cfg);
  }
}
TEST(SchedStage0AttributionTest,
     AttributeSched2ErasedMemAliasFlagsSuppressesCrossBlockWrittenOrEscapedSymbol) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  // Negative (`varasm.c:601-604`): a static symbol `k_ro_tbl` whose address is
  // hoisted into a register in B0 and written (or returned via `(use (reg v0))`)
  // in successor B1 must NEVER receive `/u` in B0.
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

  // Positive control: with `k_ro_tbl` only read across blocks, B0 recovers `/u`
  // on `k_ro_tbl` accesses.
  auto has_u_on_sym = [&](const RtlControlFlowGraph& cfg) {
    const std::string reg_needle = absl::StrCat("(reg:SI ", sym_reg, " ");
    for (const std::string& line : cfg.rpo_blocks[0].instructions) {
      if ((line.find("k_ro_tbl") != std::string::npos ||
           line.find(reg_needle) != std::string::npos) &&
          (line.find("mem/u:") != std::string::npos ||
           line.find("mem/s/u:") != std::string::npos)) {
        return true;
      }
    }
    return false;
  };
  {
    RtlControlFlowGraph pos_cfg = base_cfg;
    EXPECT_TRUE(AttributeSched2ErasedMemAliasFlags(&pos_cfg, prof));
    EXPECT_TRUE(has_u_on_sym(pos_cfg));
  }

  // Find a successor block reachable from B0 where `sym_reg` is used (or any
  // non-entry successor block of B0).
  ASSERT_FALSE(base_cfg.rpo_blocks[0].successors.empty());
  const size_t succ_b = static_cast<size_t>(base_cfg.rpo_blocks[0].successors[0]);
  ASSERT_LT(succ_b, base_cfg.rpo_blocks.size());

  // Negative 1: cross-block write via hoisted `sym_reg` in successor B1
  // suppresses `/u` on `k_ro_tbl` in B0.
  {
    RtlControlFlowGraph write_cfg = base_cfg;
    write_cfg.rpo_blocks[succ_b].instructions.insert(
        write_cfg.rpo_blocks[succ_b].instructions.begin(),
        absl::StrCat("(set (mem:SI (reg:SI ", sym_reg, " t0)) (reg:SI 2 v0))"));
    write_cfg.rpo_blocks[succ_b].SyncRtlInsnsFromInstructions();
    AttributeSched2ErasedMemAliasFlags(&write_cfg, prof);
    EXPECT_FALSE(has_u_on_sym(write_cfg));
  }

  // Negative 2: cross-block address escape via `(use (reg/i:SI 2 v0))` in B1
  // suppresses `/u` on `k_ro_tbl` in B0.
  {
    RtlControlFlowGraph esc_cfg = base_cfg;
    auto& sinsns = esc_cfg.rpo_blocks[succ_b].instructions;
    sinsns.insert(sinsns.begin(), absl::StrCat("(set (reg/i:SI 2 v0) (reg:SI ", sym_reg, " t0))"));
    sinsns.insert(sinsns.begin() + 1, "(use (reg/i:SI 2 v0))");
    esc_cfg.rpo_blocks[succ_b].SyncRtlInsnsFromInstructions();
    AttributeSched2ErasedMemAliasFlags(&esc_cfg, prof);
    EXPECT_FALSE(has_u_on_sym(esc_cfg));
  }
}
TEST(SchedStage0AttributionTest,
     AttributeSched2PureReaderRegDeadNotesRepairsRegEquivFreshDestCombineConflict) {
  const CompilationProfile o2_prof{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"},
  };
  const MachineModel mm = MachineModel::FromProfile(o2_prof);

  // Build a genuine `kSched1`-achievable pre-`sched2` block with a cross-call
  // reload spill slot `[sp+28]` (`reload1.c:2309-2400`) where post-call
  // `$t0 = $a2 + $t0` precedes `$s0 = $s0 + $a2 (REG_DEAD $a2)`. At `kSched2`,
  // the reload load `$t0 = mem[sp+28]` (load latency > 1) raises `$t0 = $a2 + $t0`'s
  // backward `kSched2` priority above `$s0 = $s0 + $a2`, hoisting `$s0 = $s0 + $a2`
  // ahead of `$t0 = $a2 + $t0`. At `kSched1` (where the spill load folds away),
  // BOTH orders tie in priority and are `kSched1`-achievable, so Stage 0 enters
  // `TryRepairCombineRegsPureReaderRegDeadConflicts` directly and repairs the
  // inverted `(REG_DEAD $a2)` iff `REG_EQUIV` proves `$t0` is a fresh single-set
  // pseudo (`flow.c:2506-2515`, `local-alloc.c:1021, 1266-1300, 1851`).
  auto build_post_sched2_cfg = [&](bool attach_reg_equiv_on_t0_add) {
    const std::string t0_add_pre =
        attach_reg_equiv_on_t0_add ? "(set (reg:SI 8 t0) (plus:SI (reg:SI 6 a2) (reg:SI 8 t0))) "
                                     "(expr_list:REG_EQUIV (mem/u:SI (reg:SI 18 s2)) (nil))"
                                   : "(set (reg:SI 8 t0) (plus:SI (reg:SI 6 a2) (reg:SI 8 t0)))";
    const std::string t0_add_post =
        attach_reg_equiv_on_t0_add ? "(set (reg:SI 8 t0) (plus:SI (reg:SI 6 a2) (reg:SI 8 t0))) "
                                     "(expr_list:REG_EQUIV (mem/u:SI (reg:SI 18 s2)) "
                                     "(expr_list:REG_DEAD (reg:SI 6 a2) (nil)))"
                                   : "(set (reg:SI 8 t0) (plus:SI (reg:SI 6 a2) (reg:SI 8 t0))) "
                                     "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))";
    const std::vector<std::string> pre_body_texts = {
        "(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (const_int 32)))",
        "(set (reg:SI 10 t2) (xor:SI (reg:SI 4 a0) (const_int 7))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 10 t2)) "
        "(expr_list:REG_DEAD (reg:SI 10 t2) (nil))",
        "(call (mem:SI (symbol_ref:SI (\"helper_fn\"))) (const_int 16))",
        "(set (reg:SI 6 a2) (plus:SI (reg:SI 17 s1) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 17 s1) (nil))",
        "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))",
        t0_add_pre,
        "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 6 a2))) "
        "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))",
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 8 t0))) "
        "(expr_list:REG_DEAD (reg:SI 16 s0) (expr_list:REG_DEAD (reg:SI 8 t0) (nil)))",
        "(use (reg/i:SI 2 v0))",
    };
    std::vector<Insn> pre_sched2_insns;
    pre_sched2_insns.reserve(pre_body_texts.size());
    for (size_t i = 0; i < pre_body_texts.size(); ++i) {
      pre_sched2_insns.push_back(MakeInsn(pre_body_texts[i], static_cast<int>(i),
                                          (i == 3) ? Insn::Kind::kCall : Insn::Kind::kInsn));
    }

    RegFacts facts_s2;
    facts_s2.max_reg_num = 72;
    const DepGraph g_s2 = Analyze(pre_sched2_insns, facts_s2, mm, Phase::kSched2);
    const ScheduleResult s2_res =
        Schedule(pre_sched2_insns, g_s2, facts_s2, mm, Phase::kSched2, {});
    EXPECT_EQ(s2_res.order.size(), pre_body_texts.size());

    int rmw_post_idx = -1;
    int t0_add_post_idx = -1;
    std::vector<std::string> post_sched2_texts;
    post_sched2_texts.reserve(pre_body_texts.size() + 1);
    for (size_t p = 0; p < s2_res.order.size(); ++p) {
      const int orig = s2_res.order[p];
      if (orig == 7) {
        rmw_post_idx = static_cast<int>(post_sched2_texts.size());
        post_sched2_texts.push_back("(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 6 a2)))");
      } else if (orig == 6) {
        t0_add_post_idx = static_cast<int>(post_sched2_texts.size());
        post_sched2_texts.push_back(t0_add_post);
      } else {
        post_sched2_texts.push_back(pre_body_texts[static_cast<size_t>(orig)]);
      }
    }
    post_sched2_texts.push_back("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    EXPECT_GE(rmw_post_idx, 0);
    EXPECT_GT(t0_add_post_idx, rmw_post_idx);

    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_size_bytes = 32;
    RtlBasicBlock blk;
    blk.id = 0;
    blk.instructions = std::move(post_sched2_texts);
    blk.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks.push_back(std::move(blk));
    return std::tuple<RtlControlFlowGraph, int, int>{std::move(cfg), rmw_post_idx, t0_add_post_idx};
  };

  // Positive (`flow.c:2506-2515`, `local-alloc.c:1021, 1266-1300, 1851`): when
  // `(set t0 (plus a2 t0))` carries `REG_EQUIV`, `t0` is a fresh single-set
  // pseudo whose dying input `t0` had its `REG_DEAD` erased, so `(REG_DEAD a2)`
  // on operand 0 causes a Conflict Kind 1 false `combine_regs` merge. Stage 0
  // repairs the conflict by transferring `(REG_DEAD a2)` back to `rmw_post_idx`.
  {
    auto [cfg, rmw_post_idx, t0_add_post_idx] =
        build_post_sched2_cfg(/*attach_reg_equiv_on_t0_add=*/true);
    ASSERT_GE(rmw_post_idx, 0);
    ASSERT_GE(t0_add_post_idx, 0);
    AttributeSched2PureReaderRegDeadNotes(&cfg, o2_prof);
    EXPECT_NE(cfg.rpo_blocks[0].instructions[static_cast<size_t>(rmw_post_idx)].find(
                  "REG_DEAD (reg:SI 6 a2)"),
              std::string::npos)
        << cfg.FormatSummary();
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[static_cast<size_t>(t0_add_post_idx)].find(
                  "REG_DEAD (reg:SI 6 a2)"),
              std::string::npos)
        << cfg.FormatSummary();
  }

  // Negative: without `REG_EQUIV`, `(set t0 (plus a2 t0))` without `(REG_DEAD t0)`
  // is a multi-set RMW (`reg_qty != -1`, skipping `combine_regs`), so Stage 0
  // leaves `(REG_DEAD a2)` on `t0_add_post_idx`.
  {
    auto [cfg, rmw_post_idx, t0_add_post_idx] =
        build_post_sched2_cfg(/*attach_reg_equiv_on_t0_add=*/false);
    ASSERT_GE(rmw_post_idx, 0);
    ASSERT_GE(t0_add_post_idx, 0);
    AttributeSched2PureReaderRegDeadNotes(&cfg, o2_prof);
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[static_cast<size_t>(rmw_post_idx)].find(
                  "REG_DEAD (reg:SI 6 a2)"),
              std::string::npos)
        << cfg.FormatSummary();
    EXPECT_NE(cfg.rpo_blocks[0].instructions[static_cast<size_t>(t0_add_post_idx)].find(
                  "REG_DEAD (reg:SI 6 a2)"),
              std::string::npos)
        << cfg.FormatSummary();
  }
}

TEST(SchedStage0AttributionTest,
     AttributeSched2ErasedMemAliasFlagsSunkStackSpillStoreAndFramePointerGuard) {
  // Migrated from retired Stage 4 `MarkVaryingMemsCrossedBy*` coverage:
  // Stage 0 `AttributeSched2ErasedMemAliasFlags` (`sched.c:817-840`,
  // `rtlanal.c:96-102`) owns restoring erased `/u` & `/s` alias flags when
  // `sched2` hoists a varying read-only load past a sunk `$sp` stack spill
  // store (`!frame_pointer_needed`), while suppressing `/u` when the base
  // pointer is written or when `$fp`-anchored stack stores (`frame_pointer_needed`)
  // already separate without `/u`.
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
  // `/s`/`/u` on `SynthSunkSpillAlias`'s `.dbr` CFG and running
  // `AttributeSched2ErasedMemAliasFlags` recovers `/u` on read-only `p` (`a0`)
  // while never marking written `dst` (`a1`) as `/u`; inserting a varying write
  // through `p` (`a0`) suppresses `/u` on `p`.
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

    RtlControlFlowGraph pos_cfg = base_cfg;
    EXPECT_TRUE(AttributeSched2ErasedMemAliasFlags(&pos_cfg, trace.stage0_input.profile));
    EXPECT_TRUE(has_u_on_a0(pos_cfg)) << pos_cfg.FormatSummary();
    for (const std::string& line : pos_cfg.rpo_blocks[0].instructions) {
      if (line.find(" 5 a1)") != std::string::npos && line.find("(mem") != std::string::npos) {
        EXPECT_EQ(line.find("mem/u:"), std::string::npos) << line;
        EXPECT_EQ(line.find("mem/s/u:"), std::string::npos) << line;
      }
    }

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
    AttributeSched2ErasedMemAliasFlags(&written_a0_cfg, trace.stage0_input.profile);
    EXPECT_FALSE(has_u_on_a0(written_a0_cfg)) << written_a0_cfg.FormatSummary();
  }

  // Negative 2 (`frame_pointer_needed == true`, `rtlanal.c:96-102`,
  // `sched.c:817-839`): with `-fno-omit-frame-pointer`, `$fp` is fixed-address
  // (`!rtx_addr_varies_p`), so a pure local `$fp` stack store crossing a
  // varying load does not require `/u` when no non-stack varying store conflicts.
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
    AttributeSched2ErasedMemAliasFlags(&fp_cfg, trace.stage0_input.profile);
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

  // Positive: after Stage 1 unpacks the annulled `beql` `kSequence`, post-Stage-2
  // `AttributeSched2ErasedMemAliasFlags` attributes `/u` onto the hoisted load
  // `l.d $f12, 16($4)` ahead of `subu $sp; addu $13; s.d $f22, -40($13)`.
  {
    RtlControlFlowGraph pos =
        InvertPass01DbrSchedule(build_cfg(/*hoist_load_before_save=*/true), o2_prof);
    const bool changed = AttributeSched2ErasedMemAliasFlags(&pos, o2_prof);
    EXPECT_TRUE(changed);
    EXPECT_NE(pos.rpo_blocks[0].instructions[1].find("/u:DF"), std::string::npos)
        << pos.rpo_blocks[0].instructions[1];
  }

  // Negative: when `l.d $f12, 16($4)` remains after the prologue save (no `/u`
  // needed to achieve `kSched2`), post-Stage-2 attribution must NOT attach `/u`.
  {
    RtlControlFlowGraph neg =
        InvertPass01DbrSchedule(build_cfg(/*hoist_load_before_save=*/false), o2_prof);
    AttributeSched2ErasedMemAliasFlags(&neg, o2_prof);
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

TEST(SchedStage0AttributionTest, AttributeSched2SubwordZeroExtendAndiPositiveAndNegative) {
  // Mirrors `config/mips/mips.md:1846-1856, 2190-2248`, `final.c:1933, 2095`,
  // and `sched.c:2469-2549`: when `P_hi` (`t5 = t0 + 2`, prio 2) precedes `A1`
  // (`t3 = zero_extend(t1)`, prio 2) in forward order, `A1` fires before `P_hi`
  // in backward scheduling so `P_hi` is in `ready` (`max_pri = 2`) when `A1`
  // unlocks `A0` (`t1 = xor(s0, 7)`, prio 1). Without narrowing (`birthing_insn_p
  // == 1`), `adjust_priority` promotes `A0` to 2, beating the store `P_mid`
  // (prio 1, `birthing_insn_p == 0`) so no preimage can place `A0` before `P_mid`.
  // `TryAttributeSubwordZeroExtendAndiPairs` disambiguates `(A0, andi 65535|255)`
  // into `(subreg:SI (reg:HI|QI 9 t1) 0)` (`birthing_insn_p == 0`) plus
  // `(zero_extend:SI (reg:HI|QI 9 t1)) (REG_DEAD (reg:HI|QI 9 t1))`.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000"}};
  const sched_model::MachineModel mm = sched_model::MachineModel::FromProfile(o2_prof);
  sched_model::RegFacts facts;
  facts.max_reg_num = 96;

  auto build_scheduled_body = [&](bool narrowed_source, bool byte_mode) {
    const std::string nmode = byte_mode ? "QI" : "HI";
    const std::string mask = byte_mode ? "255" : "65535";
    RtlBasicBlock pre_bb;
    pre_bb.id = 0;
    pre_bb.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 18 s2) (const_int 1)))");
    pre_bb.AddPatternOnly(narrowed_source
                              ? absl::StrCat("(set (subreg:SI (reg:", nmode,
                                             " 9 t1) 0) (xor:SI (reg:SI 16 s0) (const_int 7)))")
                              : "(set (reg:SI 9 t1) (xor:SI (reg:SI 16 s0) (const_int 7)))");
    pre_bb.AddPatternOnly("(set (mem:SI (reg:SI 17 s1)) (reg:SI 19 s3))");
    pre_bb.AddPatternOnly(
        "(set (reg:SI 13 t5) (plus:SI (reg:SI 8 t0) (const_int 2))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    pre_bb.AddPatternOnly(
        narrowed_source ? absl::StrCat("(set (reg:SI 11 t3) (zero_extend:SI (reg:", nmode,
                                       " 9 t1))) (expr_list:REG_DEAD (reg:", nmode, " 9 t1) (nil))")
                        : absl::StrCat("(set (reg:SI 11 t3) (and:SI (reg:SI 9 t1) (const_int ",
                                       mask, "))) (expr_list:REG_DEAD (reg:SI 9 t1) (nil))"));
    pre_bb.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 11 t3) (reg:SI 13 t5))) "
        "(expr_list:REG_DEAD (reg:SI 11 t3) (expr_list:REG_DEAD (reg:SI 13 t5) (nil)))");
    pre_bb.AddPatternOnly("(use (reg/i:SI 2 v0))");
    pre_bb.SyncRtlInsnsFromInstructions();

    const sched_model::ParsedSchedRegion pre =
        sched_model::ParseBlockForSchedModel(pre_bb, 0, sched_model::Phase::kSched2);
    sched_model::Sched1ProjectionContext ctx;
    const sched_model::Sched1ProjectionView s1_view =
        sched_model::ProjectPostReloadBlockToSched1View(pre.sched_block, mm,
                                                        /*live_at_end_s2=*/{2}, ctx);
    const sched_model::DepGraph g1 =
        sched_model::Analyze(s1_view.core_insns, s1_view.facts_s1, mm, sched_model::Phase::kSched1);
    const sched_model::ScheduleResult r1 =
        sched_model::Schedule(s1_view.core_insns, g1, s1_view.facts_s1, mm,
                              sched_model::Phase::kSched1, s1_view.live_at_end_s1);

    std::vector<sched_model::Insn> post_s1;
    for (int idx : r1.order) {
      sched_model::Insn cp = pre.sched_block[static_cast<size_t>(
          s1_view.core_to_orig_index[static_cast<size_t>(idx)])];
      cp.luid = static_cast<int>(post_s1.size());
      post_s1.push_back(std::move(cp));
    }
    const sched_model::DepGraph g2 =
        sched_model::Analyze(post_s1, facts, mm, sched_model::Phase::kSched2);
    const sched_model::ScheduleResult r2 =
        sched_model::Schedule(post_s1, g2, facts, mm, sched_model::Phase::kSched2, {2});

    // Render post-`sched2` instructions as lifted assembly (always `SImode` + `andi 255|65535`).
    std::vector<std::string> out;
    for (int idx : r2.order) {
      const sched_model::Insn& ins = post_s1[static_cast<size_t>(idx)];
      std::string text = ins.pn.pattern.ToGccPrintRtlString();
      if (text.find("(subreg:SI (reg:") != std::string::npos) {
        text = "(set (reg:SI 9 t1) (xor:SI (reg:SI 16 s0) (const_int 7)))";
      } else if (text.find("(zero_extend:SI (reg:") != std::string::npos) {
        text = absl::StrCat("(set (reg:SI 11 t3) (and:SI (reg:SI 9 t1) (const_int ", mask,
                            "))) (expr_list:REG_DEAD (reg:SI 9 t1) (nil))");
      } else if (!ins.pn.reg_notes.empty()) {
        std::string notes = "(nil)";
        for (auto it = ins.pn.reg_notes.rbegin(); it != ins.pn.reg_notes.rend(); ++it) {
          notes = absl::StrCat("(expr_list:REG_DEAD ", it->datum.ToGccPrintRtlString(), " ", notes,
                               ")");
        }
        text = absl::StrCat(text, " ", notes);
      }
      out.push_back(std::move(text));
    }
    return out;
  };

  auto run_case = [&](bool narrowed_source, bool byte_mode, bool with_call_seq,
                      const CompilationProfile& prof) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {31};

    RtlBasicBlock b0;
    b0.id = 0;
    if (with_call_seq) {
      b0.AddPatternOnly(
          "(sequence [(call_insn (parallel[ (call (mem:SI (symbol_ref:SI (\"fn\"))) (const_int "
          "16)) "
          "(clobber (reg:SI 31 ra)) ] )) (insn (set (reg:SI 4 a0) (const_int 1)))])");
    }
    for (const std::string& pat : build_scheduled_body(narrowed_source, byte_mode)) {
      b0.AddPatternOnly(pat);
    }
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0)};
    if (with_call_seq) {
      cfg = InvertPass01DbrSchedule(cfg, prof);
    }
    AttributeSched2PureReaderRegDeadNotes(&cfg, prof);
    return cfg.FormatSummary();
  };

  // Positive 1 (`HImode` / `andi 65535`): obstructed schedule narrows into
  // `(subreg:SI (reg:HI 9 t1) 0)` + `(zero_extend:SI (reg:HI 9 t1))`.
  const std::string pos_hi =
      run_case(/*narrowed_source=*/true, /*byte_mode=*/false, /*with_call_seq=*/false, o2_prof);
  EXPECT_NE(pos_hi.find("(set (subreg:SI (reg:HI 9 t1) 0)"), std::string::npos) << pos_hi;
  EXPECT_NE(pos_hi.find("(set (reg:SI 11 t3) (zero_extend:SI (reg:HI 9 t1)))"), std::string::npos)
      << pos_hi;
  EXPECT_NE(pos_hi.find("REG_DEAD (reg:HI 9 t1)"), std::string::npos) << pos_hi;

  // Positive 2 (`QImode` / `andi 255` inside a `.12.dbr` `(sequence ...)` block):
  // Pass 3b narrows into `(subreg:SI (reg:QI 9 t1) 0)` + `(zero_extend:SI (reg:QI 9 t1))`.
  const std::string pos_qi_seq =
      run_case(/*narrowed_source=*/true, /*byte_mode=*/true, /*with_call_seq=*/true, o2_prof);
  EXPECT_NE(pos_qi_seq.find("(set (subreg:SI (reg:QI 9 t1) 0)"), std::string::npos) << pos_qi_seq;
  EXPECT_NE(pos_qi_seq.find("(set (reg:SI 11 t3) (zero_extend:SI (reg:QI 9 t1)))"),
            std::string::npos)
      << pos_qi_seq;
  EXPECT_NE(pos_qi_seq.find("REG_DEAD (reg:QI 9 t1)"), std::string::npos) << pos_qi_seq;

  // Negative 1: when the `kSched1` schedule originated from un-narrowed `SImode`
  // `andi 65535`, `kSched1` is already achievable and `andi 65535` stays untouched.
  const std::string neg_ach =
      run_case(/*narrowed_source=*/false, /*byte_mode=*/false, /*with_call_seq=*/false, o2_prof);
  EXPECT_EQ(neg_ach.find("(zero_extend:SI (reg:HI 9 t1))"), std::string::npos) << neg_ach;
  EXPECT_NE(neg_ach.find("(and:SI (reg:SI 9 t1) (const_int 65535))"), std::string::npos) << neg_ach;

  // Negative 2: under `-O1` (no `sched2`), Stage 0 attribution is a no-op.
  const std::string neg_o1 =
      run_case(/*narrowed_source=*/true, /*byte_mode=*/true, /*with_call_seq=*/true, o1_prof);
  EXPECT_EQ(neg_o1.find("(zero_extend:SI (reg:QI 9 t1))"), std::string::npos) << neg_o1;
}

// Mirrors `combine.c` + `local-alloc.c:1266-1300, 1851-1886`: verifies Stage 0
// Pass 1d (`TryAttributeSubwordZeroExtendAndiPairs` with
// `allow_general_rmw_splits = false`) narrows a subword `andi 65535` pair
// AHEAD of Pass 2/3 general RMW splits, preventing spurious `(REG_DEAD r)`
// notes on an unrelated multi-set RMW accumulator (`$t8`) in the same block
// (positive), while leaving an already `SImode`-achievable block untouched
// (negative).
TEST(SchedStage0AttributionTest,
     Pass1dSubwordZeroExtendPreemptsSpuriousGeneralRmwSplitPositiveAndNegative) {
  CompilationProfile o2_prof;
  o2_prof.optimize_level = 2;
  o2_prof.c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"};
  const MachineModel mm = MachineModel::FromProfile(o2_prof);

  auto run_case = [&](bool narrowed_source) {
    RtlBasicBlock pre_bb;
    pre_bb.id = 0;
    pre_bb.AddPatternOnly(narrowed_source
                              ? "(set (subreg:SI (reg:HI 9 t1) 0) (xor:SI (reg:SI 16 s0) "
                                "(const_int 7)))"
                              : "(set (reg:SI 9 t1) (xor:SI (reg:SI 16 s0) (const_int 7)))");
    pre_bb.AddPatternOnly("(set (reg:SI 10 t2) (mem:SI (reg:SI 4 a0)))");
    pre_bb.AddPatternOnly(
        "(set (reg:SI 12 t4) (plus:SI (reg:SI 10 t2) (const_int 3))) "
        "(expr_list:REG_DEAD (reg:SI 10 t2) (nil))");
    pre_bb.AddPatternOnly(
        "(set (reg:SI 13 t5) (plus:SI (reg:SI 12 t4) (const_int 5))) "
        "(expr_list:REG_DEAD (reg:SI 12 t4) (nil))");
    pre_bb.AddPatternOnly(narrowed_source
                              ? "(set (reg:SI 11 t3) (zero_extend:SI (reg:HI 9 t1))) "
                                "(expr_list:REG_DEAD (reg:HI 9 t1) (nil))"
                              : "(set (reg:SI 11 t3) (and:SI (reg:SI 9 t1) (const_int 65535))) "
                                "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))");
    pre_bb.AddPatternOnly("(set (reg:SI 24 t8) (plus:SI (reg:SI 5 a1) (const_int 1)))");
    pre_bb.AddPatternOnly("(set (reg:SI 24 t8) (xor:SI (reg:SI 24 t8) (reg:SI 6 a2)))");
    pre_bb.AddPatternOnly(
        "(set (reg:SI 14 t6) (plus:SI (reg:SI 11 t3) (reg:SI 13 t5))) "
        "(expr_list:REG_DEAD (reg:SI 11 t3) (expr_list:REG_DEAD (reg:SI 13 t5) (nil)))");
    pre_bb.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 14 t6) (reg:SI 24 t8))) "
        "(expr_list:REG_DEAD (reg:SI 14 t6) (expr_list:REG_DEAD (reg:SI 24 t8) (nil)))");
    pre_bb.AddPatternOnly("(use (reg/i:SI 2 v0))");
    pre_bb.SyncRtlInsnsFromInstructions();

    const ParsedSchedRegion pre = ParseBlockForSchedModel(pre_bb, 0, Phase::kSched2);
    Sched1ProjectionContext ctx;
    const Sched1ProjectionView s1_view =
        ProjectPostReloadBlockToSched1View(pre.sched_block, mm, /*live_at_end_s2=*/{2}, ctx);
    const DepGraph g1 = Analyze(s1_view.core_insns, s1_view.facts_s1, mm, Phase::kSched1);
    const ScheduleResult r1 = Schedule(s1_view.core_insns, g1, s1_view.facts_s1, mm, Phase::kSched1,
                                       s1_view.live_at_end_s1);

    std::vector<Insn> post_s1;
    for (int idx : r1.order) {
      Insn cp = pre.sched_block[static_cast<size_t>(
          s1_view.core_to_orig_index[static_cast<size_t>(idx)])];
      cp.luid = static_cast<int>(post_s1.size());
      post_s1.push_back(std::move(cp));
    }
    RegFacts facts_s2;
    const DepGraph g2 = Analyze(post_s1, facts_s2, mm, Phase::kSched2);
    const ScheduleResult r2 = Schedule(post_s1, g2, facts_s2, mm, Phase::kSched2, {2});

    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {31};
    RtlBasicBlock b0;
    b0.id = 0;
    for (int idx : r2.order) {
      const Insn& ins = post_s1[static_cast<size_t>(idx)];
      std::string text = ins.pn.pattern.ToGccPrintRtlString();
      if (text.find("(subreg:SI (reg:") != std::string::npos) {
        text = "(set (reg:SI 9 t1) (xor:SI (reg:SI 16 s0) (const_int 7)))";
      } else if (text.find("(zero_extend:SI (reg:") != std::string::npos) {
        text =
            "(set (reg:SI 11 t3) (and:SI (reg:SI 9 t1) (const_int 65535))) "
            "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))";
      } else if (!ins.pn.reg_notes.empty()) {
        std::string notes = "(nil)";
        for (auto it = ins.pn.reg_notes.rbegin(); it != ins.pn.reg_notes.rend(); ++it) {
          notes = absl::StrCat("(expr_list:REG_DEAD ", it->datum.ToGccPrintRtlString(), " ", notes,
                               ")");
        }
        text = absl::StrCat(text, " ", notes);
      }
      b0.AddPatternOnly(text);
    }
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    AttributeSched2PureReaderRegDeadNotes(&cfg, o2_prof);
    return cfg.FormatSummary();
  };

  // Positive: Pass 1d narrows `$t1` (`andi 65535`) ahead of Pass 2/3, so the
  // unrelated `$t8` (`24`) RMW accumulator receives NO spurious `REG_DEAD` split.
  const std::string pos = run_case(/*narrowed_source=*/true);
  EXPECT_NE(pos.find("(zero_extend:SI (reg:HI 9 t1))"), std::string::npos) << pos;
  EXPECT_EQ(pos.find("xor:SI (reg:SI 24 t8) (reg:SI 6 a2))) (expr_list:REG_DEAD (reg:SI 24 t8)"),
            std::string::npos)
      << pos;

  // Negative: when the input schedule originated from un-narrowed `SImode`
  // `andi 65535`, neither `$t1` narrowing nor `$t8` RMW splitting fires.
  const std::string neg = run_case(/*narrowed_source=*/false);
  EXPECT_EQ(neg.find("(zero_extend:SI (reg:HI 9 t1))"), std::string::npos) << neg;
  EXPECT_EQ(neg.find("xor:SI (reg:SI 24 t8) (reg:SI 6 a2))) (expr_list:REG_DEAD (reg:SI 24 t8)"),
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

TEST(SchedStage0AttributionTest, InPlaceSubwordZeroExtendAndiAttachesRegDeadPositiveAndNegative) {
  // Mirrors `flow.c:2504-2529` (`mark_used_regs`): when Pass 1d
  // (`TryAttributeSubwordZeroExtendAndiPairs`) synthesizes an in-place
  // `(set (reg:SI r) (and:SI (reg:SI r) (const_int 255)))` (initially lacking a
  // `REG_DEAD` note) into `(set (reg:SI r) (zero_extend:SI (reg:QI r)))`, the
  // narrow `QImode` input pseudo and `SImode` output pseudo have distinct modes,
  // so `(expr_list:REG_DEAD (reg:QI r) (nil))` must be attached (positive).
  // When the source schedule originated from an un-narrowed `SImode` `andi 255`,
  // neither `zero_extend` nor `(REG_DEAD (reg:QI r))` is synthesized (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  const MachineModel mm = MachineModel::FromProfile(o2_prof);

  auto run_case = [&](bool narrowed_source) {
    RtlBasicBlock pre_bb;
    pre_bb.id = 0;
    pre_bb.AddPatternOnly(
        narrowed_source ? "(set (subreg:SI (reg:QI 9 t1) 0) (xor:SI (reg:SI 16 s0) (const_int 7)))"
                        : "(set (reg:SI 9 t1) (xor:SI (reg:SI 16 s0) (const_int 7)))");
    pre_bb.AddPatternOnly("(set (reg:SI 10 t2) (mem:SI (reg:SI 4 a0)))");
    pre_bb.AddPatternOnly(
        "(set (reg:SI 12 t4) (plus:SI (reg:SI 10 t2) (const_int 3))) "
        "(expr_list:REG_DEAD (reg:SI 10 t2) (nil))");
    pre_bb.AddPatternOnly(
        "(set (reg:SI 13 t5) (plus:SI (reg:SI 12 t4) (const_int 5))) "
        "(expr_list:REG_DEAD (reg:SI 12 t4) (nil))");
    pre_bb.AddPatternOnly(narrowed_source
                              ? "(set (reg:SI 9 t1) (zero_extend:SI (reg:QI 9 t1))) "
                                "(expr_list:REG_DEAD (reg:QI 9 t1) (nil))"
                              : "(set (reg:SI 9 t1) (and:SI (reg:SI 9 t1) (const_int 255)))");
    pre_bb.AddPatternOnly("(set (reg:SI 24 t8) (plus:SI (reg:SI 5 a1) (const_int 1)))");
    pre_bb.AddPatternOnly("(set (reg:SI 24 t8) (xor:SI (reg:SI 24 t8) (reg:SI 6 a2)))");
    pre_bb.AddPatternOnly(
        "(set (reg:SI 14 t6) (plus:SI (reg:SI 9 t1) (reg:SI 13 t5))) "
        "(expr_list:REG_DEAD (reg:SI 9 t1) (expr_list:REG_DEAD (reg:SI 13 t5) (nil)))");
    pre_bb.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 14 t6) (reg:SI 24 t8))) "
        "(expr_list:REG_DEAD (reg:SI 14 t6) (expr_list:REG_DEAD (reg:SI 24 t8) (nil)))");
    pre_bb.AddPatternOnly("(use (reg/i:SI 2 v0))");
    pre_bb.SyncRtlInsnsFromInstructions();

    const ParsedSchedRegion pre = ParseBlockForSchedModel(pre_bb, 0, Phase::kSched2);
    Sched1ProjectionContext ctx;
    const Sched1ProjectionView s1_view =
        ProjectPostReloadBlockToSched1View(pre.sched_block, mm, /*live_at_end_s2=*/{2}, ctx);
    const DepGraph g1 = Analyze(s1_view.core_insns, s1_view.facts_s1, mm, Phase::kSched1);
    const ScheduleResult r1 = Schedule(s1_view.core_insns, g1, s1_view.facts_s1, mm, Phase::kSched1,
                                       s1_view.live_at_end_s1);

    std::vector<Insn> post_s1;
    for (int idx : r1.order) {
      Insn cp = pre.sched_block[static_cast<size_t>(
          s1_view.core_to_orig_index[static_cast<size_t>(idx)])];
      cp.luid = static_cast<int>(post_s1.size());
      post_s1.push_back(std::move(cp));
    }
    RegFacts facts_s2;
    const DepGraph g2 = Analyze(post_s1, facts_s2, mm, Phase::kSched2);
    const ScheduleResult r2 = Schedule(post_s1, g2, facts_s2, mm, Phase::kSched2, {2});

    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {31};
    RtlBasicBlock b0;
    b0.id = 0;
    for (int idx : r2.order) {
      const Insn& ins = post_s1[static_cast<size_t>(idx)];
      std::string text = ins.pn.pattern.ToGccPrintRtlString();
      if (text.find("(subreg:SI (reg:") != std::string::npos) {
        text = "(set (reg:SI 9 t1) (xor:SI (reg:SI 16 s0) (const_int 7)))";
      } else if (text.find("(zero_extend:SI (reg:") != std::string::npos) {
        // Post-final assembly `andi $t1, $t1, 255` has no `REG_DEAD` note yet.
        text = "(set (reg:SI 9 t1) (and:SI (reg:SI 9 t1) (const_int 255)))";
      } else if (!ins.pn.reg_notes.empty()) {
        std::string notes = "(nil)";
        for (auto it = ins.pn.reg_notes.rbegin(); it != ins.pn.reg_notes.rend(); ++it) {
          notes = absl::StrCat("(expr_list:REG_DEAD ", it->datum.ToGccPrintRtlString(), " ", notes,
                               ")");
        }
        text = absl::StrCat(text, " ", notes);
      }
      b0.AddPatternOnly(text);
    }
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    AttributeSched2PureReaderRegDeadNotes(&cfg, o2_prof);
    return cfg.FormatSummary();
  };

  const std::string pos = run_case(/*narrowed_source=*/true);
  EXPECT_NE(pos.find("(set (reg:SI 9 t1) (zero_extend:SI (reg:QI 9 t1))) "
                     "(expr_list:REG_DEAD (reg:QI 9 t1) (nil))"),
            std::string::npos)
      << pos;

  const std::string neg = run_case(/*narrowed_source=*/false);
  EXPECT_EQ(neg.find("(zero_extend:SI (reg:QI 9 t1))"), std::string::npos) << neg;
  EXPECT_EQ(neg.find("REG_DEAD (reg:QI 9 t1)"), std::string::npos) << neg;
}

TEST(SchedStage0AttributionTest,
     SubwordZeroExtendAndiAttachesRegDeadOnProducerSiInputPositiveAndNegative) {
  // Mirrors `emit-rtl.c:515-516` (`regno_reg_rtx` unique mode per pseudo) and
  // `flow.c:2504-2534` (`mark_used_regs`): when `TryAttributeSubwordZeroExtendAndiPairs`
  // rewrites `prod` from `(set (reg:SI r) (op ... (reg:SI r)))` to
  // `(set (subreg:SI (reg:QI r) 0) (op ... (reg:SI r)))`, the `SImode` input
  // and `QImode` output are distinct pseudos so `(REG_DEAD (reg:SI r))` must be
  // attached on `prod` (positive). Neither an un-narrowed `SImode` `andi 255`
  // (negative 1) nor a `prod` whose RHS does not read `(reg:SI r)` (negative 2)
  // attaches `(REG_DEAD (reg:SI r))` on `prod`.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  const MachineModel mm = MachineModel::FromProfile(o2_prof);

  auto run_case = [&](bool narrowed_source, bool prod_reads_si_r) {
    RtlBasicBlock pre_bb;
    pre_bb.id = 0;
    if (prod_reads_si_r) {
      pre_bb.AddPatternOnly("(set (reg:SI 9 t1) (xor:SI (reg:SI 17 s1) (const_int 3)))");
    }
    const std::string prod_rhs = prod_reads_si_r ? "(xor:SI (reg:SI 16 s0) (reg:SI 9 t1))"
                                                 : "(xor:SI (reg:SI 16 s0) (const_int 7))";
    pre_bb.AddPatternOnly(
        narrowed_source
            ? absl::StrCat("(set (subreg:SI (reg:QI 9 t1) 0) ", prod_rhs, ")",
                           prod_reads_si_r ? " (expr_list:REG_DEAD (reg:SI 9 t1) (nil))" : "")
            : absl::StrCat("(set (reg:SI 9 t1) ", prod_rhs, ")"));
    pre_bb.AddPatternOnly("(set (reg:SI 10 t2) (mem:SI (reg:SI 4 a0)))");
    pre_bb.AddPatternOnly(
        "(set (reg:SI 12 t4) (plus:SI (reg:SI 10 t2) (const_int 3))) "
        "(expr_list:REG_DEAD (reg:SI 10 t2) (nil))");
    pre_bb.AddPatternOnly(
        "(set (reg:SI 13 t5) (plus:SI (reg:SI 12 t4) (const_int 5))) "
        "(expr_list:REG_DEAD (reg:SI 12 t4) (nil))");
    pre_bb.AddPatternOnly(narrowed_source
                              ? "(set (reg:SI 9 t1) (zero_extend:SI (reg:QI 9 t1))) "
                                "(expr_list:REG_DEAD (reg:QI 9 t1) (nil))"
                              : "(set (reg:SI 9 t1) (and:SI (reg:SI 9 t1) (const_int 255)))");
    pre_bb.AddPatternOnly("(set (reg:SI 24 t8) (plus:SI (reg:SI 5 a1) (const_int 1)))");
    pre_bb.AddPatternOnly("(set (reg:SI 24 t8) (xor:SI (reg:SI 24 t8) (reg:SI 6 a2)))");
    pre_bb.AddPatternOnly(
        "(set (reg:SI 14 t6) (plus:SI (reg:SI 9 t1) (reg:SI 13 t5))) "
        "(expr_list:REG_DEAD (reg:SI 9 t1) (expr_list:REG_DEAD (reg:SI 13 t5) (nil)))");
    pre_bb.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 14 t6) (reg:SI 24 t8))) "
        "(expr_list:REG_DEAD (reg:SI 14 t6) (expr_list:REG_DEAD (reg:SI 24 t8) (nil)))");
    pre_bb.AddPatternOnly("(use (reg/i:SI 2 v0))");
    pre_bb.SyncRtlInsnsFromInstructions();

    const ParsedSchedRegion pre = ParseBlockForSchedModel(pre_bb, 0, Phase::kSched2);
    Sched1ProjectionContext ctx;
    const Sched1ProjectionView s1_view =
        ProjectPostReloadBlockToSched1View(pre.sched_block, mm, /*live_at_end_s2=*/{2}, ctx);
    const DepGraph g1 = Analyze(s1_view.core_insns, s1_view.facts_s1, mm, Phase::kSched1);
    const ScheduleResult r1 = Schedule(s1_view.core_insns, g1, s1_view.facts_s1, mm, Phase::kSched1,
                                       s1_view.live_at_end_s1);

    std::vector<Insn> post_s1;
    for (int idx : r1.order) {
      Insn cp = pre.sched_block[static_cast<size_t>(
          s1_view.core_to_orig_index[static_cast<size_t>(idx)])];
      cp.luid = static_cast<int>(post_s1.size());
      post_s1.push_back(std::move(cp));
    }
    RegFacts facts_s2;
    const DepGraph g2 = Analyze(post_s1, facts_s2, mm, Phase::kSched2);
    const ScheduleResult r2 = Schedule(post_s1, g2, facts_s2, mm, Phase::kSched2, {2});

    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {31};
    RtlBasicBlock b0;
    b0.id = 0;
    for (int idx : r2.order) {
      const Insn& ins = post_s1[static_cast<size_t>(idx)];
      std::string text = ins.pn.pattern.ToGccPrintRtlString();
      if (text.find("(subreg:SI (reg:") != std::string::npos) {
        // Post-final assembly has un-narrowed `(set (reg:SI 9 t1) ...)` without `REG_DEAD`.
        text = absl::StrCat("(set (reg:SI 9 t1) ", prod_rhs, ")");
      } else if (text.find("(zero_extend:SI (reg:") != std::string::npos) {
        text = "(set (reg:SI 9 t1) (and:SI (reg:SI 9 t1) (const_int 255)))";
      } else if (!ins.pn.reg_notes.empty()) {
        std::string notes = "(nil)";
        for (auto it = ins.pn.reg_notes.rbegin(); it != ins.pn.reg_notes.rend(); ++it) {
          notes = absl::StrCat("(expr_list:REG_DEAD ", it->datum.ToGccPrintRtlString(), " ", notes,
                               ")");
        }
        text = absl::StrCat(text, " ", notes);
      }
      b0.AddPatternOnly(text);
    }
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    AttributeSched2PureReaderRegDeadNotes(&cfg, o2_prof);
    return cfg.FormatSummary();
  };

  const std::string pos = run_case(/*narrowed_source=*/true, /*prod_reads_si_r=*/true);
  EXPECT_NE(pos.find("(set (subreg:SI (reg:QI 9 t1) 0) (xor:SI (reg:SI 16 s0) (reg:SI 9 t1))) "
                     "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))"),
            std::string::npos)
      << pos;
  EXPECT_NE(pos.find("(set (reg:SI 9 t1) (zero_extend:SI (reg:QI 9 t1))) "
                     "(expr_list:REG_DEAD (reg:QI 9 t1) (nil))"),
            std::string::npos)
      << pos;

  const std::string neg1 = run_case(/*narrowed_source=*/false, /*prod_reads_si_r=*/true);
  EXPECT_EQ(neg1.find("(subreg:SI (reg:QI 9 t1) 0)"), std::string::npos) << neg1;
  EXPECT_EQ(neg1.find("(xor:SI (reg:SI 16 s0) (reg:SI 9 t1)) (expr_list:REG_DEAD (reg:SI 9 t1)"),
            std::string::npos)
      << neg1;

  const std::string neg2 = run_case(/*narrowed_source=*/true, /*prod_reads_si_r=*/false);
  EXPECT_NE(neg2.find("(set (subreg:SI (reg:QI 9 t1) 0) (xor:SI (reg:SI 16 s0) (const_int 7)))"),
            std::string::npos)
      << neg2;
  EXPECT_EQ(neg2.find("(xor:SI (reg:SI 16 s0) (const_int 7))) (expr_list:REG_DEAD (reg:SI 9 t1)"),
            std::string::npos)
      << neg2;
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
    cfg.sideband.saved_gpr_regnos = {16, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (ashift:SI (reg:SI 4 a0) (const_int 2)))");
    if (hoist_before_save) {
      b0.AddPatternOnly(
          "(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 8 t0) (symbol_ref:SI (\"g_table\")))))");
    }
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 31 ra))");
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
  EXPECT_FALSE(AttributeSched2ErasedMemAliasFlags(&pos_base, o2_prof)) << pos_base.FormatSummary();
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
  EXPECT_FALSE(AttributeSched2ErasedMemAliasFlags(&neg, o2_prof)) << neg.FormatSummary();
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
  EXPECT_FALSE(AttributeSched2ErasedMemAliasFlags(&pos, o2_prof)) << pos.FormatSummary();
  std::vector<ChoicePoint> pos_choices;
  ApplyStage0VolatileBaseChoices(&pos, o2_prof, {}, &pos_choices);
  ASSERT_EQ(pos_choices.size(), 1u);
  StageAssignments pos_asgn;
  pos_asgn[pos_choices[0].choice_id] = 1;
  ApplyStage0VolatileBaseChoices(&pos, o2_prof, pos_asgn, nullptr);
  EXPECT_NE(pos.FormatSummary().find("mem/v:SI"), std::string::npos) << pos.FormatSummary();
  const RtlControlFlowGraph pos_replayed = RunScheduleInsns(pos, o2_prof, Phase::kSched2);
  EXPECT_EQ(pos_replayed.rpo_blocks[0].instructions, pos.rpo_blocks[0].instructions);

  // Non-volatile `/u` solves `non_vol_solves_s2 = true` at `alt = 0` without
  // needing `mem/v`.
  RtlControlFlowGraph neg = build_cfg(/*non_vol_solves_s2=*/true);
  AttributeSched2ErasedMemAliasFlags(&neg, o2_prof);
  EXPECT_EQ(neg.FormatSummary().find("mem/v:SI"), std::string::npos) << neg.FormatSummary();
  const RtlControlFlowGraph neg_replayed = RunScheduleInsns(neg, o2_prof, Phase::kSched2);
  EXPECT_EQ(neg_replayed.rpo_blocks[0].instructions, neg.rpo_blocks[0].instructions);

  // Multi-group non-monotonic negative (`sched.c:807-882`): `non_vol_all`
  // (`/s` on `$a1` + `/u` on `$a0`) FAILS `kSched2` because `/s` decouples
  // `sw 4($a1)` from scalar `lw 0($a2)`, while `u_only` (`/u` on `$a0` alone,
  // inside `nv_masks`) PASSES `kSched2`. Even with a disjoint `$a3` volatile
  // group present, `mem/v` must NOT be attributed.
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
    AttributeSched2ErasedMemAliasFlags(&non_mono, o2_prof);
    EXPECT_EQ(non_mono.FormatSummary().find("mem/v:"), std::string::npos)
        << non_mono.FormatSummary();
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
     Stage0PredictsRestoredB0EntryArgSelfMovesForLoopInductionRegNSets) {
  // Mirrors `function.c:3680` (`assign_parms`) + `sched.c:2469-2493, 4803-4821`
  // (`birthing_insn_p`, post-reload noop self-move deletion): when incoming ABI
  // parameter `$a0` (`4`) has its block-0 self-move deleted and is incremented
  // in a loop block `B1`, predicting the deleted block-0 def gives
  // `reg_n_sets[4] >= 2` so `birthing_insn_p(addu $a0)` is false in Stage 0's
  // `kSched1` view, enabling Stage 0 to recover a `sched2`-obstructed
  // `(REG_EQUIV (mem:DF (reg:SI 4 a0)))` (positive). When an aliasing store
  // truly lies inside `[load, last_use)` in `kSched1` order, no spurious
  // `REG_EQUIV` is attached (negative).
  const CompilationProfile mips1_o2_prof{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"},
  };
  const MachineModel mm = MachineModel::FromProfile(mips1_o2_prof);

  auto run_case = [&](bool obstruct_with_aliasing_store) {
    // Construct the pre-`sched2` (`kSched1`-achievable) loop body `B1` where
    // `addu $a0, 8` follows `mul.d $f0` (last use of `l.d $f0, 0($a0)`), then
    // forward-schedule `B1` through `Phase::kSched2` so `sched2` hoists
    // `addu $a0, 8` ahead of `mul.d $f0` and ahead of `addu $v1, 1`.
    RtlBasicBlock pre_b1;
    pre_b1.id = 1;
    pre_b1.has_label = true;
    pre_b1.predecessors = {0, 1};
    pre_b1.successors = {1, 2};
    pre_b1.AddPatternOnly("(set (reg:DF 32 $f0) (mem:DF (reg:SI 4 a0)))");
    pre_b1.AddPatternOnly("(set (reg:DF 34 $f2) (mult:DF (reg:DF 32 $f0) (reg:DF 44 $f12)))");
    pre_b1.AddPatternOnly("(set (reg:DF 36 $f4) (mult:DF (reg:DF 32 $f0) (reg:DF 46 $f14)))");
    pre_b1.AddPatternOnly("(set (reg:DF 38 $f6) (mult:DF (reg:DF 32 $f0) (reg:DF 62 $f30)))");
    pre_b1.AddPatternOnly("(set (reg:DF 40 $f8) (mult:DF (reg:DF 32 $f0) (reg:DF 60 $f28)))");
    pre_b1.AddPatternOnly(
        "(set (reg:DF 48 $f16) (plus:DF (reg:DF 48 $f16) (reg:DF 34 $f2))) "
        "(expr_list:REG_DEAD (reg:DF 34 $f2) (nil))");
    if (obstruct_with_aliasing_store) {
      // Aliasing store depending on `$f16` followed by a load feeding `mul.d $f0`
      // locks the store strictly inside `[l.d $f0, mul.d $f0)` in every legal
      // `kSched1` order.
      pre_b1.AddPatternOnly("(set (mem:DF (reg:SI 4 a0)) (reg:DF 48 $f16))");
      pre_b1.AddPatternOnly("(set (reg:DF 58 $f26) (mem:DF (reg:SI 6 a2)))");
    }
    pre_b1.AddPatternOnly(
        "(set (reg:DF 50 $f18) (plus:DF (reg:DF 50 $f18) (reg:DF 36 $f4))) "
        "(expr_list:REG_DEAD (reg:DF 36 $f4) (nil))");
    pre_b1.AddPatternOnly(
        "(set (reg:DF 52 $f20) (plus:DF (reg:DF 52 $f20) (reg:DF 38 $f6))) "
        "(expr_list:REG_DEAD (reg:DF 38 $f6) (nil))");
    pre_b1.AddPatternOnly(
        "(set (reg:DF 54 $f22) (plus:DF (reg:DF 54 $f22) (reg:DF 40 $f8))) "
        "(expr_list:REG_DEAD (reg:DF 40 $f8) (nil))");
    pre_b1.AddPatternOnly(
        "(set (reg:DF 32 $f0) (mult:DF (reg:DF 32 $f0) (reg:DF 58 $f26))) "
        "(expr_list:REG_DEAD (reg:DF 32 $f0) (nil))");
    pre_b1.AddPatternOnly("(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 8)))");
    pre_b1.AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (const_int 1)))");
    pre_b1.AddPatternOnly(
        "(set (reg:DF 56 $f24) (plus:DF (reg:DF 56 $f24) (reg:DF 32 $f0))) "
        "(expr_list:REG_DEAD (reg:DF 32 $f0) (nil))");
    pre_b1.AddPatternOnly("(set (reg:SI 2 v0) (lt:SI (reg:SI 3 v1) (reg:SI 5 a1)))");
    pre_b1.AddPatternOnly(
        "(set (pc) (if_then_else (ne:SI (reg:SI 2 v0) (const_int 0)) (label_ref L1) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    pre_b1.SyncRtlInsnsFromInstructions();

    const absl::btree_set<int> live_end_b1 = {3,  4,  5,  6,  29, 31, 44, 45, 46, 47, 48, 49, 50,
                                              51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63};
    const ParsedSchedRegion pre_reg = ParseBlockForSchedModel(pre_b1, 1, Phase::kSched2);
    RegFacts facts_s2;
    const DepGraph g2 = Analyze(pre_reg.sched_block, facts_s2, mm, Phase::kSched2);
    const ScheduleResult r2 =
        Schedule(pre_reg.sched_block, g2, facts_s2, mm, Phase::kSched2, live_end_b1);

    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 0;
    cfg.sideband.outgoing_args_size = 0;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 3 v1) (const_int 0))");
    b0.AddPatternOnly("(set (reg:DF 48 $f16) (reg:DF 44 $f12))");
    b0.AddPatternOnly("(set (reg:DF 50 $f18) (reg:DF 46 $f14))");
    b0.AddPatternOnly("(set (reg:DF 52 $f20) (reg:DF 44 $f12))");
    b0.AddPatternOnly("(set (reg:DF 54 $f22) (reg:DF 46 $f14))");
    b0.AddPatternOnly("(set (reg:DF 56 $f24) (reg:DF 44 $f12))");
    b0.AddPatternOnly("(set (reg:DF 58 $f26) (reg:DF 46 $f14))");
    b0.AddPatternOnly("(set (reg:DF 60 $f28) (reg:DF 44 $f12))");
    b0.AddPatternOnly("(set (reg:DF 62 $f30) (reg:DF 46 $f14))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0, 1};
    b1.successors = {1, 2};
    for (int idx : r2.order) {
      const Insn& ins = pre_reg.sched_block[static_cast<size_t>(idx)];
      b1.AddPatternOnly(FormatGccPrintRtlPatternAndNotes(ins.pn.pattern, ins.pn.reg_notes,
                                                         ins.pn.bracketed_notes, {}));
    }
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {1};
    b2.AddPatternOnly("(set (reg:DF 32 $f0) (plus:DF (reg:DF 48 $f16) (reg:DF 50 $f18)))");
    b2.AddPatternOnly("(set (reg:DF 32 $f0) (plus:DF (reg:DF 32 $f0) (reg:DF 52 $f20)))");
    b2.AddPatternOnly("(set (reg:DF 32 $f0) (plus:DF (reg:DF 32 $f0) (reg:DF 54 $f22)))");
    b2.AddPatternOnly("(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 32 $f0) (reg:DF 56 $f24)))");
    b2.AddPatternOnly("(use (reg/i:DF 32 $f0))");
    b2.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    AttributeSched2PureReaderRegDeadNotes(&cfg, mips1_o2_prof);
    return cfg.rpo_blocks[1].instructions[0];
  };

  const std::string pos = run_case(/*obstruct_with_aliasing_store=*/false);
  EXPECT_NE(pos.find("REG_EQUIV (mem:DF (reg:SI 4 a0))"), std::string::npos) << pos;

  const std::string neg = run_case(/*obstruct_with_aliasing_store=*/true);
  EXPECT_EQ(neg.find("REG_EQUIV (mem:DF (reg:SI 4 a0))"), std::string::npos) << neg;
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

TEST(SchedStage0AttributionTest, ZeroMutationDelaySlotAlignmentPreservesValidRmwRegDeadNote) {
  // Mirrors `reorg.c:2800-3240` (`fill_simple_delay_slots`) and
  // `reorg.c:3258-3630` (`fill_slots_from_thread`):
  // when a valid self-RMW `(REG_DEAD v0)` on `B2[0]` (`v0 = v0 & v1`) is
  // followed by a branch delay slot `(set a0 (subreg:SI (reg:DI 20 s4) 0))`
  // that `BuildStage0UnpackedDelayViewCfg` unpacks after `and`, sliding the
  // independent delay slot ahead of `and` already achieves both `kSched2` and
  // `kSched1` with zero note mutations, so `AttributeSched2PureReaderRegDeadNotes`
  // must preserve `(REG_DEAD (reg:SI 2 v0))` (positive). Contrast: when the
  // exact same `a0` move is an ordinary non-delay-slot instruction after `and`,
  // no delay slot can slide ahead of `and`, so Pass 4 retracts the speculative
  // `(REG_DEAD (reg:SI 2 v0))` (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto run_case = [&](bool packed_in_delay_slot) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = true;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1, 2};
    b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 5 a1) (const_int 3)))");
    b0.AddPatternOnly("(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 5)))");
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 6 a2) (const_int 0)) (label_ref L2) (pc)))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 7)))");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0, 1};
    b2.successors = {3, 4};
    b2.AddPatternOnly(
        "(set (reg:SI 2 v0) (and:SI (reg:SI 2 v0) (reg:SI 3 v1))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    if (packed_in_delay_slot) {
      b2.AddPatternOnly(
          "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 2 v0) (const_int 0)) "
          "(label_ref L4) (pc))) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))) "
          "(insn (set (reg:SI 4 a0) (subreg:SI (reg:DI 20 s4) 0)))])");
    } else {
      b2.AddPatternOnly("(set (reg:SI 4 a0) (subreg:SI (reg:DI 20 s4) 0))");
      b2.AddPatternOnly(
          "(set (pc) (if_then_else (eq:SI (reg:SI 2 v0) (const_int 0)) (label_ref L4) (pc))) "
          "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    }
    b2.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b3;
    b3.id = 3;
    b3.predecessors = {2};
    b3.successors = {4};
    b3.AddPatternOnly("(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (reg:SI 3 v1)))");
    b3.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b4;
    b4.id = 4;
    b4.has_label = true;
    b4.predecessors = {2, 3};
    b4.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 3 v1)))");
    b4.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b4.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b4.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2), std::move(b3), std::move(b4)};
    AttributeSched2PureReaderRegDeadNotes(&cfg, o2_prof);
    return cfg.rpo_blocks[2].instructions[0];
  };

  // Positive: packed delay slot aligns cleanly -> preserves `(REG_DEAD (reg:SI 2 v0))`.
  const std::string pos = run_case(/*packed_in_delay_slot=*/true);
  EXPECT_NE(pos.find("REG_DEAD (reg:SI 2 v0)"), std::string::npos) << pos;

  // Negative: non-delay-slot `a0` move cannot slide -> Pass 4 retracts `(REG_DEAD (reg:SI 2 v0))`.
  const std::string neg = run_case(/*packed_in_delay_slot=*/false);
  EXPECT_EQ(neg.find("REG_DEAD (reg:SI 2 v0)"), std::string::npos) << neg;
}

TEST(SchedStage0AttributionTest,
     AttributeSched2ErasedMemAliasFlagsUnitesSunkSpillStoreAndAlignsDelaySlotPastClobber) {
  // Part 1 (`reload1.c:6389-6400, 6490`, `sched.c:817-840`): under
  // `!frame_pointer_needed`, `AttributeSched2ErasedMemAliasFlags` rejects
  // preimages that leave an output-reload `$sp` spill store separated from its
  // owning producer by an aliasing load, recovering `/u` on `mem/u:SI (reg:SI 16 s0)`
  // (positive), while writing through `s0` or `frame_pointer_needed = true`
  // suppresses `/u` (negatives).
  const CompilationProfile o2_mips1{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"},
  };

  auto run_spill_case = [&](bool write_through_s0, bool fp_needed) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.frame_size_bytes = 72;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.frame_pointer_needed = fp_needed;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -72)))");
    for (int r = 16; r <= 23; ++r) {
      b0.AddPatternOnly(
          absl::StrFormat("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int %d))) (reg:SI %d))",
                          32 + 4 * (r - 16), r));
    }
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))) (reg:SI 30 $fp))");
    if (fp_needed) {
      b0.AddPatternOnly("(set (reg:SI 30 $fp) (reg:SI 29 sp))");
    }
    b0.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 4 a0))");
    b0.AddPatternOnly("(set (reg:SI 17 s1) (reg:SI 5 a1))");
    b0.AddPatternOnly("(set (reg:SI 18 s2) (reg:SI 6 a2))");
    b0.SyncRtlInsnsFromInstructions();

    const std::string slot_base = fp_needed ? "(reg:SI 30 $fp)" : "(reg:SI 29 sp)";
    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.successors = {2, 3};
    b1.AddPatternOnly("(set (reg:SI 19 s3) (mem/u:SI (reg:SI 17 s1)))");
    const size_t ro_load_idx = b1.instructions.size();
    b1.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (reg:SI 16 s0)))");
    b1.AddPatternOnly("(set (mem:SI (plus:SI " + slot_base + " (const_int 24))) (reg:SI 19 s3))");
    if (write_through_s0) {
      b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 16 s0) (const_int 4))) (reg:SI 18 s2))");
    }
    b1.AddPatternOnly(
        "(set (pc) (if_then_else (ne:SI (reg:SI 19 s3) (const_int 0)) (label_ref L2) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 19 s3) (nil))");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {1};
    b2.AddPatternOnly("(set (reg:SI 9 t1) (mem:SI (plus:SI " + slot_base + " (const_int 24))))");
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 9 t1)))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    if (fp_needed) {
      b2.AddPatternOnly("(set (reg:SI 29 sp) (reg:SI 30 $fp))");
    }
    b2.AddPatternOnly("(set (reg:SI 30 $fp) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))))");
    for (int r = 16; r <= 23; ++r) {
      b2.AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (mem:SI (plus:SI (reg:SI 29 sp) (const_int %d))))", r,
                          32 + 4 * (r - 16)));
    }
    b2.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 72)))");
    b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b2.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b3 = b2;
    b3.id = 3;
    b3.has_label = false;
    b3.predecessors = {1};

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2), std::move(b3)};
    AttributeSched2ErasedMemAliasFlags(&cfg, o2_mips1);
    return cfg.rpo_blocks[1].instructions[ro_load_idx];
  };

  {
    const std::string pos = run_spill_case(/*write_through_s0=*/false, /*fp_needed=*/false);
    EXPECT_NE(pos.find("mem/u:SI (reg:SI 16 s0)"), std::string::npos) << pos;
  }
  {
    const std::string neg_written = run_spill_case(/*write_through_s0=*/true, /*fp_needed=*/false);
    EXPECT_EQ(neg_written.find("mem/u:"), std::string::npos) << neg_written;
  }
  {
    const std::string neg_fp = run_spill_case(/*write_through_s0=*/false, /*fp_needed=*/true);
    EXPECT_EQ(neg_fp.find("mem/u:"), std::string::npos) << neg_fp;
  }

  // Part 2 (`reorg.c:2800-2960`, `optabs.c:2487-2523`): a return delay slot
  // (`addu v0, v1, t0`) disjoint from an invisible `(clobber (reg:DI 10 t2))
  // (REG_LIBCALL)` commutes past it and the 2-word symbolic store in Stage 1
  // (`InvertPass01DbrScheduleWithChoices`), exposing an alternative
  // transferring `(REG_DEAD (reg:SI 3 v1))` onto `sw g_out, v1` (positive);
  // a clobber overlapping `v0:v1` (`(clobber (reg:DI 2 v0))`) blocks commuting
  // past the clobber across all alternatives (negative).
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2"}};
  auto can_commute_and_transfer_v1 = [&](bool clobber_overlaps_slot_reg) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    RtlBasicBlock b0;
    const std::string clob = clobber_overlaps_slot_reg
                                 ? "(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))"
                                 : "(clobber (reg:DI 10 t2)) (insn_list:REG_LIBCALL (nil))";
    b0.instructions = {
        "(set (reg:SI 8 t0) (mem:SI (reg:SI 4 a0))) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(set (reg:SI 3 v1) (plus:SI (reg:SI 5 a1) (const_int 7))) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
        "(set (mem:SI (symbol_ref:SI (\"g_out\"))) (reg:SI 3 v1))",
        clob,
        "(set (mem:SI (symbol_ref:SI (\"g_out2\"))) (reg:SI 6 a2)) "
        "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))",
        "(use (reg/i:SI 2 v0))",
        "(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
        "(insn (set (reg/i:SI 2 v0) (plus:SI (reg:SI 3 v1) (reg:SI 8 t0))) "
        "(expr_list:REG_DEAD (reg:SI 3 v1) (expr_list:REG_DEAD (reg:SI 8 t0) (nil))))])",
    };
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    const StageStepOutput base = InvertPass01DbrScheduleWithChoices(cfg, o2_prof, {});
    const size_t num_alts =
        base.choice_points.empty() ? 1u : base.choice_points[0].num_alternatives;
    for (size_t alt = 0; alt < num_alts; ++alt) {
      StageAssignments asgn;
      if (!base.choice_points.empty()) asgn[base.choice_points[0].choice_id] = alt;
      StageStepOutput s = InvertPass01DbrScheduleWithChoices(cfg, o2_prof, asgn);
      if (!s.ok) continue;
      AttributeSched2PureReaderRegDeadNotes(&s.cfg, o2_prof);
      for (const std::string& insn : s.cfg.rpo_blocks[0].instructions) {
        if (insn.find("(mem:SI (symbol_ref:SI (\"g_out\")))") != std::string::npos &&
            insn.find("REG_DEAD (reg:SI 3 v1)") != std::string::npos) {
          return true;
        }
      }
    }
    return false;
  };

  EXPECT_TRUE(can_commute_and_transfer_v1(/*clobber_overlaps_slot_reg=*/false));
  EXPECT_FALSE(can_commute_and_transfer_v1(/*clobber_overlaps_slot_reg=*/true));
}

TEST(SchedStage0AttributionTest,
     AlignStage0DelaySlotsTransfersConstZeroPlaceholderAndRecoversStoreRegEquiv) {
  // Mirrors `reorg.c:918-920, 2283-2306, 2800-2960` +
  // `local-alloc.c:559-603, 990-1000`: when `reorg` moves a pure-reader delay
  // slot past `(set (mem [sp+8]) (reg v0))`, stripping `(REG_DEAD v0)` from the
  // store and placing `(REG_DEAD (const_int 0))` on the delay slot,
  // `AlignStage0DelaySlotsToSched2View` must transfer the placeholder death onto
  // the store in `view_cfg` only so `CollectSched2ObstructedMemRegEquivAdditions`
  // recovers `(REG_EQUIV (mem:SI [fp+8]))` on `v0`'s initializer while preserving
  // `.12.dbr`'s `(REG_DEAD (const_int 0))` on the delay slot and `(nil)` on the
  // store.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto run_case = [&](bool init_already_has_equiv, bool f0_live_in_succ,
                      bool slot_also_transfers_concrete_dead) {
    RtlControlFlowGraph cfg;
    cfg.sideband.frame_size_bytes = 40;
    cfg.sideband.frame_pointer_needed = false;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.instructions = {
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -40)))",
        "(set (reg:DF 36 $f4) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 56))))",
        "(set (reg:DI 10 t2) (const_int 0))",
        "(set (reg:SI 17 s1) (const_int -2147483648))",
        "(set (reg:DF 38 $f6) (const_double:DF (cc0) 0 1071644672))",
        "(parallel[ (set (mem:BLK (reg:SI 29 sp)) (mem:BLK (reg:SI 4 a0))) "
        "(clobber (reg:SI 2 v0)) (clobber (reg:SI 3 v1)) (clobber (reg:SI 4 a0)) "
        "(clobber (reg:SI 5 a1)) (use (const_int 16)) (use (const_int 4)) (use (const_int 0)) ] ) "
        "(expr_list:REG_UNUSED (reg:SI 2 v0) (expr_list:REG_UNUSED (reg:SI 3 v1) "
        "(expr_list:REG_UNUSED (reg:SI 4 a0) (expr_list:REG_UNUSED (reg:SI 5 a1) (nil)))))",
    };
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.instructions = {
        "(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 8))))",
        "(set (reg:SI 2 v0) (xor:SI (reg:SI 2 v0) (reg:SI 17 s1))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 8))) (reg:SI 2 v0)) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
        "(set (reg:DF 32 $f0) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 8))))",
        "(set (reg:DF 32 $f0) (mult:DF (reg:DF 32 $f0) (reg:DF 38 $f6))) "
        "(expr_list:REG_DEAD (reg:DF 32 $f0) (nil))",
        "(set (reg:SI 4 a0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12))))",
        "(set (reg:SI 4 a0) (and:SI (reg:SI 4 a0) (const_int 65535))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        init_already_has_equiv
            ? "(set (reg:DF 32 $f0) (plus:DF (reg:DF 32 $f0) (reg:DF 36 $f4))) "
              "(expr_list:REG_EQUIV (mem:DF (plus:SI (reg:SI 30 $fp) (const_int 8))) "
              "(expr_list:REG_DEAD (reg:DF 32 $f0) (nil)))"
            : "(set (reg:DF 32 $f0) (plus:DF (reg:DF 32 $f0) (reg:DF 36 $f4))) "
              "(expr_list:REG_DEAD (reg:DF 32 $f0) (nil))",
    };
    b1.instructions.push_back("(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))");
    b1.instructions.push_back(
        "(set (subreg:SI (reg:DI 2 v0) 1) (reg:SI 4 a0)) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b1.instructions.push_back("(set (subreg:SI (reg:DI 2 v0) 0) (const_int 0))");
    b1.instructions.push_back(
        "(parallel[ (set (reg:DI 10 t2) (plus:DI (reg:DI 10 t2) (reg:DI 2 v0))) "
        "(clobber (reg:SI 4 a0)) ] ) "
        "(expr_list:REG_DEAD (reg:DI 2 v0) (expr_list:REG_UNUSED (reg:SI 4 a0) (nil)))");
    b1.instructions.push_back(
        "(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 8))) (reg:DF 32 $f0))");
    if (slot_also_transfers_concrete_dead) {
      b1.instructions.push_back("(set (mem:DF (symbol_ref:SI (\"g_s1\"))) (reg:DF 38 $f6))");
      b1.instructions.push_back(
          "(sequence[(jump_insn (set (pc) (label_ref L2)))"
          "(insn (set (reg:DF 36 $f4) (plus:DF (reg:DF 38 $f6) (reg:DF 32 $f0))) "
          "(expr_list:REG_DEAD (reg:DF 38 $f6) (expr_list:REG_DEAD (const_int 0) (nil))))])");
    } else {
      b1.instructions.push_back(
          "(sequence[(jump_insn (set (pc) (label_ref L2)))"
          "(insn (set (reg:DF 36 $f4) (plus:DF (reg:DF 36 $f4) (reg:DF 32 $f0))) "
          "(expr_list:REG_DEAD (const_int 0) (nil)))])");
    }
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {1};
    b2.instructions = {
        f0_live_in_succ ? "(set (reg:DF 36 $f4) (plus:DF (reg:DF 36 $f4) (reg:DF 32 $f0))) "
                          "(expr_list:REG_DEAD (reg:DF 32 $f0) (nil))"
                        : "(set (reg:SI 4 a0) (fix:SI (reg:DF 36 $f4))) "
                          "(expr_list:REG_DEAD (reg:DF 36 $f4) (nil))",
        "(set (reg/i:DI 2 v0) (reg:DI 10 t2)) (expr_list:REG_DEAD (reg:DI 10 t2) (nil))",
        "(use (reg/i:DI 2 v0))",
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 40)))",
        "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
    };
    b2.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    // Select the Stage 1 alternative that relocates the unpacked delay slot
    // before `(set (mem:DF [sp+8]) $f0)` and transfers `REG_DEAD` onto the store
    // (the exact placement selected via `PipelineSolver` backtracking).
    const StageStepOutput base = InvertPass01DbrScheduleWithChoices(cfg, o2_prof, {});
    RtlControlFlowGraph chosen = base.cfg;
    for (const ChoicePoint& cp : base.choice_points) {
      for (size_t alt = 0; alt < cp.num_alternatives; ++alt) {
        StageAssignments asgn;
        asgn[cp.choice_id] = alt;
        const StageStepOutput s = InvertPass01DbrScheduleWithChoices(cfg, o2_prof, asgn);
        if (!s.ok || s.cfg.rpo_blocks.size() <= 1) continue;
        bool store_has_f0_dead = false;
        bool s1_has_f6_dead = !slot_also_transfers_concrete_dead;
        for (const std::string& insn : s.cfg.rpo_blocks[1].instructions) {
          if (insn.find("(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 8))) (reg:DF 32 $f0))") !=
                  std::string::npos &&
              insn.find("REG_DEAD (reg:DF 32 $f0)") != std::string::npos) {
            store_has_f0_dead = true;
          }
          if (slot_also_transfers_concrete_dead &&
              insn.find("(mem:DF (symbol_ref:SI (\"g_s1\")))") != std::string::npos &&
              insn.find("REG_DEAD (reg:DF 38 $f6)") != std::string::npos) {
            s1_has_f6_dead = true;
          }
        }
        if ((store_has_f0_dead || f0_live_in_succ) && s1_has_f6_dead) {
          chosen = s.cfg;
          if (store_has_f0_dead) break;
        }
      }
    }
    AttributeSched2PureReaderRegDeadNotes(&chosen, o2_prof);
    return chosen.rpo_blocks[1];
  };

  auto find_insn = [](const RtlBasicBlock& blk, std::string_view needle) -> std::string {
    for (const std::string& insn : blk.instructions) {
      if (insn.find(needle) != std::string::npos) return insn;
    }
    return {};
  };

  // Positive 1: after Stage 1 unpacks the delay slot and resolves `(const_int 0)`
  // onto `$f0`, post-Stage-2 attribution recovers `(REG_EQUIV (mem:DF [fp+8]))`
  // on `init` (`$f0 = $f0 + $f4`).
  {
    const RtlBasicBlock pos = run_case(/*init_already_has_equiv=*/false, /*f0_live_in_succ=*/false,
                                       /*slot_also_transfers_concrete_dead=*/false);
    const std::string init = find_insn(pos, "(plus:DF (reg:DF 32 $f0) (reg:DF 36 $f4))");
    EXPECT_NE(init.find("REG_EQUIV (mem:DF (plus:SI (reg:SI 30 $fp) (const_int 8)))"),
              std::string::npos)
        << init;
  }
  // Positive 2: when the delay slot also transfers a concrete `(REG_DEAD $f6)`,
  // Stage 1 + post-Stage-2 transfers `(REG_DEAD $f6)` onto `(mem:DF s1)` and
  // recovers `(REG_EQUIV [fp+8])` on `init`.
  {
    const RtlBasicBlock pos_commit =
        run_case(/*init_already_has_equiv=*/false, /*f0_live_in_succ=*/false,
                 /*slot_also_transfers_concrete_dead=*/true);
    const std::string init = find_insn(pos_commit, "(plus:DF (reg:DF 32 $f0) (reg:DF 36 $f4))");
    const std::string s1_store = find_insn(pos_commit, "(mem:DF (symbol_ref:SI (\"g_s1\")))");
    const std::string f4_plus = find_insn(pos_commit, "(plus:DF (reg:DF 38 $f6) (reg:DF 32 $f0))");
    EXPECT_NE(init.find("REG_EQUIV (mem:DF (plus:SI (reg:SI 30 $fp) (const_int 8)))"),
              std::string::npos)
        << init;
    EXPECT_NE(s1_store.find("REG_DEAD (reg:DF 38 $f6)"), std::string::npos) << s1_store;
    EXPECT_EQ(f4_plus.find("REG_DEAD (reg:DF 38 $f6)"), std::string::npos) << f4_plus;
  }
  // Negative 1 (idempotency): existing `REG_EQUIV` on `init` is not duplicated.
  {
    const RtlBasicBlock idem = run_case(/*init_already_has_equiv=*/true, /*f0_live_in_succ=*/false,
                                        /*slot_also_transfers_concrete_dead=*/false);
    const std::string init = find_insn(idem, "(plus:DF (reg:DF 32 $f0) (reg:DF 36 $f4))");
    const size_t first = init.find("REG_EQUIV");
    ASSERT_NE(first, std::string::npos) << init;
    EXPECT_EQ(init.find("REG_EQUIV", first + 1), std::string::npos) << init;
  }
  // Negative 2: when `$f0` is live into successor `L2`, `$f0` does not die on
  // the store, so no `REG_EQUIV` is synthesized on `init`.
  {
    const RtlBasicBlock neg = run_case(/*init_already_has_equiv=*/false, /*f0_live_in_succ=*/true,
                                       /*slot_also_transfers_concrete_dead=*/false);
    const std::string init = find_insn(neg, "(plus:DF (reg:DF 32 $f0) (reg:DF 36 $f4))");
    EXPECT_EQ(init.find("REG_EQUIV"), std::string::npos) << init;
  }
}

TEST(SchedStage0AttributionTest,
     FurtherDelaySlotSlidesBeyondTwelveAndFallthroughStolenPrefixPositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};

  // Part 1 (`reorg.c:2908-2954` `fill_simple_delay_slots` unbounded backward
  // scan): `B0` has a 14-insn dependency chain (`[0..13]`) feeding the 4-insn
  // pure-reader `(REG_DEAD a0)` core (`[14..17]`: `a0 = a0 + s0`,
  // `v0 = mem/s(a0 + g_slot_ids)`, `mem/s = a1`, `mem/s = 0 (REG_DEAD a0)`),
  // followed by `(use (reg/i:DI 2 v0))` and a `return` delay slot
  // `v1 = s2 + 1` (zero predecessors -> lowest bottom-up `sched2` priority,
  // so it MUST sit at index 0, `18` slides past `[0..17]`, strictly
  // `> AlignStage0DelaySlotsToSched2View`'s `kMaxSlidesPerSlot = 12`).
  // - Positive (`block_slide_past_12 = false`): Pass 3c
  //   (`TryAttributeBlockViaFurtherDelaySlotSlides`) slides `v1 = s2 + 1`
  //   18 positions to index 0, restores `Im(F_sched2)`, and commits the
  //   observable `(REG_DEAD (reg:SI 4 a0))` transfer from `[17]` onto `[15]`.
  // - Negative contrast (`block_slide_past_12 = true`): writing `$s2` at `[2]`
  //   blocks commuting `v1 = s2 + 1` past index 2 (> 12 slides), so
  //   `Im(F_sched2)` is not restored and `(REG_DEAD a0)` stays on `[17]`.
  {
    auto run_further_slide = [&](bool block_slide_past_12) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kDbr;
      RtlBasicBlock b0;
      b0.id = 0;
      for (int i = 0; i < 14; ++i) {
        if (block_slide_past_12 && i == 2) {
          b0.instructions.push_back("(set (reg:SI 18 s2) (plus:SI (reg:SI 18 s2) (const_int 1)))");
        } else {
          b0.instructions.push_back("(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (const_int " +
                                    std::to_string(i + 1) + ")))");
        }
      }
      b0.instructions.push_back(
          "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (reg:SI 16 s0))) "
          "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 16 s0) (nil)))");
      b0.instructions.push_back(
          "(set (reg/i:SI 2 v0) (mem/s:SI (plus:SI (reg:SI 4 a0) "
          "(symbol_ref:SI (\"g_slot_ids\")))))");
      b0.instructions.push_back(
          "(set (mem/s:SI (plus:SI (reg:SI 4 a0) (symbol_ref:SI (\"g_slot_states\")))) "
          "(reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
      b0.instructions.push_back(
          "(set (mem/s:SI (plus:SI (reg:SI 4 a0) (symbol_ref:SI (\"g_slot_timers\")))) "
          "(const_int 0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
      b0.instructions.push_back("(use (reg/i:DI 2 v0))");
      b0.instructions.push_back(
          "(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
          "(insn (set (reg:SI 3 v1) (plus:SI (reg:SI 18 s2) (const_int 1))))])");
      b0.SyncRtlInsnsFromInstructions();

      cfg.rpo_blocks = {std::move(b0)};
      cfg = InvertPass01DbrSchedule(cfg, o2_prof);
      AttributeSched2PureReaderRegDeadNotes(&cfg, o2_prof);
      return cfg.rpo_blocks[0];
    };

    auto find_insn = [](const RtlBasicBlock& blk, std::string_view needle) -> std::string {
      for (const std::string& insn : blk.instructions) {
        if (insn.find(needle) != std::string::npos) return insn;
      }
      return {};
    };

    const RtlBasicBlock pos = run_further_slide(/*block_slide_past_12=*/false);
    ASSERT_EQ(pos.instructions.size(), 21u);
    EXPECT_NE(find_insn(pos, "g_slot_ids").find("REG_DEAD (reg:SI 4 a0)"), std::string::npos)
        << find_insn(pos, "g_slot_ids");
    EXPECT_EQ(find_insn(pos, "g_slot_timers").find("REG_DEAD (reg:SI 4 a0)"), std::string::npos)
        << find_insn(pos, "g_slot_timers");

    const RtlBasicBlock neg = run_further_slide(/*block_slide_past_12=*/true);
    ASSERT_EQ(neg.instructions.size(), 21u);
    EXPECT_EQ(find_insn(neg, "g_slot_ids").find("REG_DEAD (reg:SI 4 a0)"), std::string::npos)
        << find_insn(neg, "g_slot_ids");
    EXPECT_NE(find_insn(neg, "g_slot_timers").find("REG_DEAD (reg:SI 4 a0)"), std::string::npos)
        << find_insn(neg, "g_slot_timers");
  }

  // Part 2 (`reorg.c:3258-3470` `fill_slots_from_thread`): unique predecessor
  // `B0` ends with a conditional branch whose delay slot computes
  // `$f4 = div:SF($f20, $f22)` (23-cycle R4000 FP divide latency). When stolen
  // via an annulled target branch (`jump_insn/u` + `insn/s`, MIPS2 `beql`)
  // targeting `B1`, Stage 1 (`InvertPass01DbrSchedule`) restores the stolen
  // divide into `B1`, enabling post-Stage-2 `AttributeSched2PureReaderRegDeadNotes`
  // to transfer `(REG_DEAD (reg:SI 4 a0))` from `g_slot_timers` onto
  // `g_slot_ids` (positive); when `$f4` is live on the taken edge `B2` of an
  // unannulled branch, Stage 1 does not restore it to `B1` (negative).
  {
    auto run_stolen_prefix = [&](bool f4_live_on_taken) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kDbr;

      RtlBasicBlock b0;
      b0.id = 0;
      b0.successors = f4_live_on_taken ? std::vector<size_t>{2, 1} : std::vector<size_t>{1, 2};
      b0.instructions = {
          "(set (reg:SI 18 s2) (reg:SI 6 a2)) (expr_list:REG_DEAD (reg:SI 6 a2) (nil))",
          f4_live_on_taken
              ? "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 18 s2) "
                "(const_int 0)) (label_ref L2) (pc)))) "
                "(insn (set (reg:SF 36 $f4) (div:SF (reg:SF 52 $f20) (reg:SF 54 $f22))))])"
              : "(sequence [(jump_insn/u (set (pc) (if_then_else (ne:SI (reg:SI 18 s2) "
                "(const_int 0)) (label_ref L1) (pc)))) "
                "(insn/s (set (reg:SF 36 $f4) (div:SF (reg:SF 52 $f20) (reg:SF 54 $f22))))])",
      };
      b0.SyncRtlInsnsFromInstructions();

      RtlBasicBlock b1;
      b1.id = 1;
      b1.has_label = !f4_live_on_taken;
      b1.predecessors = {0};
      b1.successors = {3};
      b1.instructions = {
          "(set (reg:SI 4 a0) (ashift:SI (reg:SI 4 a0) (const_int 2))) "
          "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
          "(set (reg/i:SI 2 v0) (mem/s:SI (plus:SI (reg:SI 4 a0) "
          "(symbol_ref:SI (\"g_slot_ids\")))))",
          "(set (mem/s:SI (plus:SI (reg:SI 4 a0) (symbol_ref:SI (\"g_slot_states\")))) "
          "(reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
          "(set (mem/s:SI (plus:SI (reg:SI 4 a0) (symbol_ref:SI (\"g_slot_timers\")))) "
          "(const_int 0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
          "(set (reg:SF 32 $f0) (plus:SF (reg:SF 36 $f4) (reg:SF 54 $f22))) "
          "(expr_list:REG_DEAD (reg:SF 36 $f4) (nil))",
          "(use (reg/i:SI 2 v0))",
      };
      b1.SyncRtlInsnsFromInstructions();

      RtlBasicBlock b2;
      b2.id = 2;
      b2.has_label = f4_live_on_taken;
      b2.predecessors = {0};
      b2.instructions = {
          f4_live_on_taken ? "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 36 $f4))) "
                             "(expr_list:REG_DEAD (reg:SF 36 $f4) (nil))"
                           : "(set (reg/i:SF 32 $f0) (reg:SF 32 $f0))",
          "(use (reg/i:SF 32 $f0))",
          "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
      };
      b2.SyncRtlInsnsFromInstructions();

      RtlBasicBlock b3;
      b3.id = 3;
      b3.predecessors = {1};
      b3.instructions = {
          "(set (mem/s:SF (symbol_ref:SI (\"g_f0_out\"))) (reg:SF 32 $f0)) "
          "(expr_list:REG_DEAD (reg:SF 32 $f0) (nil))",
          "(use (reg/i:SI 2 v0))",
          "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
      };
      b3.SyncRtlInsnsFromInstructions();

      if (f4_live_on_taken) {
        cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2), std::move(b3)};
      } else {
        // Put fallthrough `B2` at index 1 and taken target `B1` at index 2 so
        // `b0` falls through to `1` (`B2`) and branches with `beql` to `2` (`B1`).
        b0.successors = {2, 1};
        b0.instructions[1] =
            "(sequence [(jump_insn/u (set (pc) (if_then_else (ne:SI (reg:SI 18 s2) "
            "(const_int 0)) (label_ref L2) (pc)))) "
            "(insn/s (set (reg:SF 36 $f4) (div:SF (reg:SF 52 $f20) (reg:SF 54 $f22))))])";
        b0.SyncRtlInsnsFromInstructions();
        b2.id = 1;
        b2.has_label = false;
        b1.id = 2;
        b1.has_label = true;
        b3.predecessors = {2};
        cfg.rpo_blocks = {std::move(b0), std::move(b2), std::move(b1), std::move(b3)};
      }
      cfg = InvertPass01DbrSchedule(cfg, o2_prof);
      AttributeSched2PureReaderRegDeadNotes(&cfg, o2_prof);
      for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
        for (const std::string& insn : blk.instructions) {
          if (insn.find("g_slot_ids") != std::string::npos) return blk;
        }
      }
      return RtlBasicBlock{};
    };

    auto find_insn = [](const RtlBasicBlock& blk, std::string_view needle) -> std::string {
      for (const std::string& insn : blk.instructions) {
        if (insn.find(needle) != std::string::npos) return insn;
      }
      return {};
    };

    const RtlBasicBlock pos = run_stolen_prefix(/*f4_live_on_taken=*/false);
    EXPECT_NE(find_insn(pos, "g_slot_ids").find("REG_DEAD (reg:SI 4 a0)"), std::string::npos)
        << find_insn(pos, "g_slot_ids");
    EXPECT_EQ(find_insn(pos, "g_slot_timers").find("REG_DEAD (reg:SI 4 a0)"), std::string::npos)
        << find_insn(pos, "g_slot_timers");

    const RtlBasicBlock neg = run_stolen_prefix(/*f4_live_on_taken=*/true);
    EXPECT_EQ(find_insn(neg, "g_slot_ids").find("REG_DEAD (reg:SI 4 a0)"), std::string::npos)
        << find_insn(neg, "g_slot_ids");
    EXPECT_NE(find_insn(neg, "g_slot_timers").find("REG_DEAD (reg:SI 4 a0)"), std::string::npos)
        << find_insn(neg, "g_slot_timers");
  }

  // Part 3: after Stage 1 restores `B0`'s annulled target-stolen 1-word load
  // `s3 = mem/u:SI (plus:SI (reg:SI 4 a0) (const_int 16))` into `B2`,
  // post-Stage-2 `AttributeSched2PureReaderRegDeadNotes` transfers BOTH
  // `(REG_DEAD (reg:SI 7 a3))` onto `g_p3_ids` AND `(REG_DEAD (reg:SI 4 a0))`
  // onto the restored `s3` load.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {2, 1};  // [taken=2, fallthrough=1]
    b0.instructions = {
        "(set (reg:SI 18 s2) (reg:SI 6 a2))",
        "(sequence [(jump_insn/u (set (pc) (if_then_else (ne:SI (reg:SI 18 s2) (const_int 0)) "
        "(label_ref L2) (pc)))) "
        "(insn/s (set (reg:SI 19 s3) (mem/u:SI (plus:SI (reg:SI 4 a0) (const_int 16)))))])",
    };
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    b1.instructions = {
        "(set (reg/i:SI 2 v0) (const_int 0))",
        "(use (reg/i:SI 2 v0))",
        "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
    };
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0};
    b2.successors = {3};
    b2.instructions = {
        "(set (reg/i:SI 3 v1) (mem/u:SI (plus:SI (reg:SI 7 a3) (symbol_ref:SI (\"g_p3_ids\")))))",
        "(set (mem/s:SI (plus:SI (reg:SI 4 a0) (symbol_ref:SI (\"g_slot_states\")))) "
        "(reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
        "(set (mem/s:SI (plus:SI (reg:SI 4 a0) (symbol_ref:SI (\"g_slot_timers\")))) "
        "(const_int 0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(set (mem/s:SI (plus:SI (reg:SI 7 a3) (symbol_ref:SI (\"g_p3_states\")))) "
        "(reg:SI 6 a2)) (expr_list:REG_DEAD (reg:SI 6 a2) (nil))",
        "(set (mem/s:SI (plus:SI (reg:SI 7 a3) (symbol_ref:SI (\"g_p3_timers\")))) "
        "(const_int 0)) (expr_list:REG_DEAD (reg:SI 7 a3) (nil))",
        "(set (mem/s:SI (symbol_ref:SI (\"g_pad1\"))) (const_int 0))",
        "(set (mem/s:SI (symbol_ref:SI (\"g_pad2\"))) (const_int 0))",
        "(use (reg/i:SI 3 v1))",
    };
    b2.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b3;
    b3.id = 3;
    b3.predecessors = {2};
    b3.instructions = {
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 19 s3) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 19 s3) (nil))",
        "(set (mem/s:SI (symbol_ref:SI (\"g_v0_out\"))) (reg:SI 2 v0)) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
        "(use (reg/i:SI 3 v1))",
        "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
    };
    b3.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2), std::move(b3)};
    cfg = InvertPass01DbrSchedule(cfg, o2_prof);
    AttributeSched2PureReaderRegDeadNotes(&cfg, o2_prof);

    auto find_insn = [](const RtlBasicBlock& blk, std::string_view needle) -> std::string {
      for (const std::string& insn : blk.instructions) {
        if (insn.find(needle) != std::string::npos) return insn;
      }
      return {};
    };
    RtlBasicBlock out_b2;
    for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
      if (!find_insn(blk, "g_p3_ids").empty()) {
        out_b2 = blk;
        break;
      }
    }
    EXPECT_NE(find_insn(out_b2, "g_p3_ids").find("REG_DEAD (reg:SI 7 a3)"), std::string::npos)
        << find_insn(out_b2, "g_p3_ids");
    EXPECT_EQ(find_insn(out_b2, "g_p3_timers").find("REG_DEAD (reg:SI 7 a3)"), std::string::npos)
        << find_insn(out_b2, "g_p3_timers");
    EXPECT_NE(find_insn(out_b2, "(reg:SI 19 s3)").find("REG_DEAD (reg:SI 4 a0)"), std::string::npos)
        << find_insn(out_b2, "(reg:SI 19 s3)");
  }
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
  // `RequiresStage0Sched1BirthingSplitOnInWeb` attaches `(REG_DEAD (reg:SI 8 t0))`
  // on an acyclic global diamond RMW under `-O2` ONLY when `B0`'s unique `in_web`
  // def order `[t1, t0, branch]` is provably `kSched1`-unachievable while `t0`
  // stays merged (`birthing(t1)=1 > birthing(t0)=0`) and becomes
  // `kSched1`-achievable once `t0` is split (`birthing(t0)=1`) (positive); the
  // reversed standard merged diamond order `[t0, t1, branch]` under `-O2`
  // (negative 1) and the positive order under `-O1` (negative 2) attach no note.
  auto run_sched1_birthing_diamond_case = [&](bool t0_after_t1, const CompilationProfile& prof) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(4);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1, 2};
    const std::string def_t1 = "(set (reg:SI 9 t1) (plus:SI (reg:SI 4 a0) (const_int 3)))";
    const std::string def_t0 = "(set (reg:SI 8 t0) (xor:SI (reg:SI 4 a0) (reg:SI 5 a1)))";
    cfg.rpo_blocks[0].AddPatternOnly(t0_after_t1 ? def_t1 : def_t0);
    cfg.rpo_blocks[0].AddPatternOnly(t0_after_t1 ? def_t0 : def_t1);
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
    return cfg.rpo_blocks[1].instructions[0];
  };
  {
    const CompilationProfile o1_mips1{.optimize_level = 1, .c_flags = {"-O1", "-mips1"}};
    const std::string pos = run_sched1_birthing_diamond_case(/*t0_after_t1=*/true, o2_mips1);
    EXPECT_NE(pos.find("REG_DEAD (reg:SI 8 t0)"), std::string::npos) << pos;
    const std::string neg_merged_ok =
        run_sched1_birthing_diamond_case(/*t0_after_t1=*/false, o2_mips1);
    EXPECT_EQ(neg_merged_ok.find("REG_DEAD (reg:SI 8 t0)"), std::string::npos) << neg_merged_ok;
    const std::string neg_o1 = run_sched1_birthing_diamond_case(/*t0_after_t1=*/true, o1_mips1);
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

TEST(SchedStage0AttributionTest,
     DeferredSched1BirthingSplitHandlesFprOrderAndEagerStolenPlusCallSlotSlide) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-O2"}};

  // Part 1 (`sched.c:2469-2549` `birthing_insn_p` / `adjust_priority`):
  // In an acyclic non-diamond CFG `B0 -> {B1, B2}, B1 -> B3`, B1's
  // global-to-global FP RMW on `$f8` appears BEFORE B1's global-to-local FP
  // RMW on `$f2`. Deferring `RequiresStage0Sched1BirthingSplitOnInWeb` until
  // after `$f2` receives its `(REG_DEAD $f2)` note lets B0 promote `def $f2`
  // via `birthing_insn_p` to `max_priority` (from `mul.s` -> `s.s` chain), so
  // `[def $f2, def $f8]` is `kSched1`-unachievable merged and achievable split
  // -> attaches `(REG_DEAD (reg:SF 40 $f8))` (positive); reversing B0 to
  // `[def $f8, def $f2]` is already achievable merged -> no note (negative).
  auto run_deferred_fpr_case = [&](bool f8_after_f2) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(4);

    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1, 2};
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SF 36 $f4) (mult:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))");
    const std::string def_f2 = "(set (reg:SF 34 $f2) (plus:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))";
    const std::string def_f8 = "(set (reg:SF 40 $f8) (minus:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))";
    cfg.rpo_blocks[0].AddPatternOnly(f8_after_f2 ? def_f2 : def_f8);
    cfg.rpo_blocks[0].AddPatternOnly(f8_after_f2 ? def_f8 : def_f2);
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
    return std::make_pair(cfg.rpo_blocks[1].instructions[0], cfg.rpo_blocks[1].instructions[1]);
  };
  {
    const auto [pos_f8, pos_f2] = run_deferred_fpr_case(/*f8_after_f2=*/true);
    EXPECT_NE(pos_f2.find("REG_DEAD (reg:SF 34 $f2)"), std::string::npos) << pos_f2;
    EXPECT_NE(pos_f8.find("REG_DEAD (reg:SF 40 $f8)"), std::string::npos) << pos_f8;

    const auto [neg_f8, neg_f2] = run_deferred_fpr_case(/*f8_after_f2=*/false);
    EXPECT_NE(neg_f2.find("REG_DEAD (reg:SF 34 $f2)"), std::string::npos) << neg_f2;
    EXPECT_EQ(neg_f8.find("REG_DEAD (reg:SF 40 $f8)"), std::string::npos) << neg_f8;
  }

  // Part 2 (`reorg.c:2889-2955, 3258-3620, 3633-3744` + `sched.c:2469-2549`):
  // In an acyclic non-diamond CFG `B0 -> {B1, B2}, B1 -> B3`, B0 has a call
  // whose delay slot `(set a0 (mem t2))` (r4000 load latency 3) was pulled
  // forward past `[def s1, def s2]` (requiring
  // `TrySlideUnpackedDelaySlotsToSched2Achievable` to slide it back across
  // `s1, s2` so `kSched2` achieves `[t2, lw a0, s1, s2, call, a3, jump]`), plus
  // a trailing conditional jump whose non-annulled delay slot
  // `(set t0 (ashift s5 2)) (REG_DEAD 0)` was eager-stolen from `B1` (`t0`
  // live-in only to `B1`, `s5` live-in to `B2`, requiring
  // `FindProvenEagerStolenJumpSlotSucc`).
  // B1's callee-saved RMW on `s2` splits iff B0 ordered `[s1, s2]` (positive)
  // and stays merged when B0 ordered `[s2, s1]` (negative).
  auto run_eager_and_call_slide_case = [&](bool s2_after_s1) {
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
    // Leading `(note ...)` stripped by `ParseBlockForSchedModel` exercises
    // `region.sched_orig_indices` remapping of `b_def_unpacked_slot_indices`.
    b0.AddPatternOnly("(note NOTE_INSN_LOOP_BEG)");
    const std::string def_t2 = "(set (reg:SI 10 t2) (plus:SI (reg:SI 4 a0) (const_int 4)))";
    const std::string def_s1 = "(set (reg:SI 17 s1) (plus:SI (reg:SI 6 a2) (const_int 3)))";
    const std::string def_s2 = "(set (reg:SI 18 s2) (xor:SI (reg:SI 5 a1) (const_int 5)))";
    b0.AddPatternOnly(def_t2);
    b0.AddPatternOnly(s2_after_s1 ? def_s1 : def_s2);
    b0.AddPatternOnly(s2_after_s1 ? def_s2 : def_s1);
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
    if (s2_after_s1) {
      // Verify the unpacked call delay slot is NOT `kSched2`-achievable before
      // sliding and IS `kSched2`-achievable once slid before `s1, s2`.
      const MachineModel mm = MachineModel::FromProfile(o2_prof);
      RegFacts facts_s2;
      facts_s2.max_reg_num = 72;
      auto make_call_block = [&](bool slid) {
        std::vector<Insn> seq;
        int id = 0;
        seq.push_back(MakeInsn(def_t2, id++));
        if (slid) {
          seq.push_back(MakeInsn("(set (reg:SI 4 a0) (mem:SI (reg:SI 10 t2)))", id++));
        }
        seq.push_back(MakeInsn(def_s1, id++));
        seq.push_back(MakeInsn(def_s2, id++));
        if (!slid) {
          seq.push_back(MakeInsn("(set (reg:SI 4 a0) (mem:SI (reg:SI 10 t2)))", id++));
        }
        Insn call_in = MakeInsn(
            "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
            "(const_int 16))) (clobber (reg:SI 31 ra)) ] )",
            id++, Insn::Kind::kCall);
        call_in.pn.has_explicit_call_fusage = true;
        call_in.pn.call_fusage = {RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4))};
        seq.push_back(std::move(call_in));
        seq.push_back(MakeInsn("(set (reg:SI 7 a3) (plus:SI (reg:SI 2 v0) (const_int 1)))", id++));
        seq.push_back(MakeInsn(
            "(set (pc) (if_then_else (eq:SI (reg:SI 7 a3) (const_int 0)) (label_ref L2) (pc)))",
            id++, Insn::Kind::kJump));
        return seq;
      };
      const absl::btree_set<int> live_end = {17, 18, 21};
      EXPECT_FALSE(
          IsAchievable(make_call_block(/*slid=*/false), facts_s2, mm, Phase::kSched2, live_end));
      EXPECT_TRUE(
          IsAchievable(make_call_block(/*slid=*/true), facts_s2, mm, Phase::kSched2, live_end));
    }
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_prof);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_prof, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[1].instructions[0];
  };
  {
    const std::string pos = run_eager_and_call_slide_case(/*s2_after_s1=*/true);
    EXPECT_NE(pos.find("REG_DEAD (reg:SI 18 s2)"), std::string::npos) << pos;
    const std::string neg = run_eager_and_call_slide_case(/*s2_after_s1=*/false);
    EXPECT_EQ(neg.find("REG_DEAD (reg:SI 18 s2)"), std::string::npos) << neg;
  }

  // Part 3 (`reload1.c:2362-2371`, `reorg.c:2941, 3633-3744`):
  // A `bi`-local stack spill load `(set (reg:SI 8 t0) (mem:SI (+ sp 44)))`
  // carrying `(REG_DEAD (const_int 0))` in a conditional jump's delay slot must
  // NOT be treated as eager-stolen from `B1` by `FindProvenEagerStolenJumpSlotSucc`
  // (leaving it in `B0` so `B1` does not get a spurious `(REG_DEAD s2)` split),
  // whereas an identical non-mem register slot `(set t0 (ashift s5 2)) (REG_DEAD 0)`
  // in the same CFG IS recognized as eager-stolen and splits `s2`.
  const CompilationProfile o2_mips1{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"},
  };
  auto run_jump_slot_mem_guard_case = [&](bool spill_load_slot) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 64;
    cfg.rpo_blocks.resize(4);

    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1, 2};
    b0.AddPatternOnly("(set (reg:SI 17 s1) (plus:SI (reg:SI 6 a2) (const_int 3)))");
    b0.AddPatternOnly("(set (reg:SI 18 s2) (xor:SI (reg:SI 5 a1) (const_int 5)))");
    b0.AddPatternOnly("(set (reg:SI 7 a3) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    const std::string slot_pat =
        spill_load_slot ? "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))"
                        : "(set (reg:SI 8 t0) (ashift:SI (reg:SI 21 s5) (const_int 2)))";
    b0.AddPatternOnly(absl::StrCat(
        "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 7 a3) (const_int 0)) "
        "(label_ref L2) (pc)))) (insn ",
        slot_pat, " (expr_list:REG_DEAD (const_int 0) (nil)))])"));

    RtlBasicBlock& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.predecessors = {0};
    b1.successors = {3};
    b1.AddPatternOnly("(set (reg:SI 18 s2) (plus:SI (reg:SI 18 s2) (reg:SI 8 t0)))");
    b1.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (const_int 1)))");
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
    b3.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 17 s1) (reg:SI 18 s2)))");
    b3.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 8 t0)))");
    b3.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b3.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    for (RtlBasicBlock& b : cfg.rpo_blocks) b.SyncRtlInsnsFromInstructions();
    const HardRegDataflowResult df = RunHardRegDataflow(cfg, &o2_mips1);
    NormalizeStage0PostReloadRegNotes(&cfg, df, o2_mips1, /*strip_jump2_consumed_deaths=*/false);
    return cfg.rpo_blocks[1].instructions[0];
  };
  {
    const std::string pos = run_jump_slot_mem_guard_case(/*spill_load_slot=*/false);
    EXPECT_NE(pos.find("REG_DEAD (reg:SI 18 s2)"), std::string::npos) << pos;
    const std::string neg = run_jump_slot_mem_guard_case(/*spill_load_slot=*/true);
    EXPECT_EQ(neg.find("REG_DEAD (reg:SI 18 s2)"), std::string::npos) << neg;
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

TEST(SchedStage0AttributionTest, RetractSpeculativeRmwChainDeadNotesPositiveAndNegative) {
  // Mirrors `sched.c:2469-2549` (`birthing_insn_p`: `reg_n_sets[i] == 1`) +
  // `flow.c:2506-2515`: when a straight-line entry block contains a multi-step
  // intra-block accumulator chain on `$v0` (`2`) interleaved with independent
  // volatile stores, speculative `(REG_DEAD (reg:SI 2 v0))` notes attached to
  // each chain step flip `birthing_insn_p` from 0 to 1 and make the post-`sched2`
  // order `kSched1`-unachievable. Pass 4 (`TryRetractSpeculativeRmwChainDeadNotes`)
  // retracts the spurious middle chain `(REG_DEAD v0)` notes while preserving
  // the incoming entry-arg split `(REG_DEAD a3)` (positive). When the ground-truth
  // schedule already had `(REG_DEAD v0)` on every step, all `(REG_DEAD v0)` notes
  // stay intact (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-O2"}};
  const MachineModel mm = MachineModel::FromProfile(o2_prof);

  auto run_case = [&](bool unified_acc_truth) {
    RtlBasicBlock pre_bb;
    pre_bb.id = 0;
    // Shared load `t1 = [a0+4]` (`cost = 3` on `-mcpu=r4000`) roots:
    //  1) Entry-arg `$a3` update (`a3 = a3 ^ t1`, must keep entry `REG_DEAD a3`)
    //     feeding 7 intra-block `$v0` (`reg 2`, lowest MIPS alloc-order GPR so
    //     `HasLocalLowerAllocOrderFreeRegConflict` never unrenames individual
    //     splits) RMW steps (`prio = 3`, `ch.steps.size() == 7 > 6`). Two
    //     `prio = 5` readers (`t6` after step 3 and `t4` after step 7, both
    //     promoted by `v0 = t4 + t3`) ensure no 1-note retraction suffices, so
    //     only Pass 4 `TryRetractSpeculativeRmwChainDeadNotes` can retract it.
    //  2) 6 non-RMW volatile stores `S1..S6` (`prio = 3`, higher LUID than
    //     `$v0`). In the unified case (`unified_acc_truth == true`), `S1`
    //     reuses `$v1` immediately after step 6's `(REG_DEAD v1)`, creating a
    //     post-reload `kSched2` anti-dependence (`step6 -> S1`) that locks
    //     steps 1..6 strictly ahead of `S1..S6` with zero `kSched2` preimages
    //     under spurious `(REG_DEAD v0)`.
    pre_bb.AddPatternOnly("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 4))))");
    // Entry-arg `$a3` RMW (must always keep its entry-arg `REG_DEAD a3`).
    pre_bb.AddPatternOnly(
        "(set (reg:SI 7 a3) (xor:SI (reg:SI 7 a3) (reg:SI 9 t1))) "
        "(expr_list:REG_DEAD (reg:SI 7 a3) (nil))");
    pre_bb.AddPatternOnly(
        "(set (reg:SI 2 v0) (xor:SI (reg:SI 7 a3) (const_int 11))) "
        "(expr_list:REG_DEAD (reg:SI 7 a3) (nil))");
    // Defined while `$v0` (`2`) is live so `$v1` (`3`) has no free lower
    // alloc-order GPR and renames cleanly to two independent pseudos in
    // `kSched1` while keeping a hard-reg anti-dep `step6 -> S1` in `kSched2`.
    pre_bb.AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 9 t1) (const_int 5)))");
    const std::string dead_v0 =
        unified_acc_truth ? "" : " (expr_list:REG_DEAD (reg:SI 2 v0) (nil))";
    pre_bb.AddPatternOnly(
        absl::StrCat("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 4 a0)))", dead_v0));
    pre_bb.AddPatternOnly(
        absl::StrCat("(set (reg:SI 2 v0) (xor:SI (reg:SI 2 v0) (reg:SI 5 a1)))", dead_v0));
    pre_bb.AddPatternOnly(
        absl::StrCat("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 6 a2)))", dead_v0));
    pre_bb.AddPatternOnly("(set (reg:SI 14 t6) (plus:SI (reg:SI 2 v0) (reg:SI 5 a1)))");
    pre_bb.AddPatternOnly(
        absl::StrCat("(set (reg:SI 2 v0) (xor:SI (reg:SI 2 v0) (const_int 17)))", dead_v0));
    pre_bb.AddPatternOnly(
        absl::StrCat("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 4 a0)))", dead_v0));
    const std::string step6_notes =
        unified_acc_truth
            ? " (expr_list:REG_DEAD (reg:SI 3 v1) (nil))"
            : " (expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 3 v1) (nil)))";
    pre_bb.AddPatternOnly(
        absl::StrCat("(set (reg:SI 2 v0) (xor:SI (reg:SI 2 v0) (reg:SI 3 v1)))", step6_notes));
    pre_bb.AddPatternOnly(
        absl::StrCat("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 23)))", dead_v0));
    const std::string s1_reg = unified_acc_truth ? "(reg:SI 3 v1)" : "(reg:SI 8 t0)";
    pre_bb.AddPatternOnly(
        absl::StrCat("(set ", s1_reg, " (plus:SI (reg:SI 9 t1) (const_int 19)))"));
    for (int k = 4; k <= 8; ++k) {
      const std::string dead_s1 =
          (k == 8) ? absl::StrCat(" (expr_list:REG_DEAD ", s1_reg, " (nil))") : "";
      pre_bb.AddPatternOnly(absl::StrCat("(set (mem/v:SI (plus:SI (reg:SI 4 a0) (const_int ", k * 4,
                                         "))) ", s1_reg, ")", dead_s1));
    }
    pre_bb.AddPatternOnly(
        "(set (reg:SI 11 t3) (mem:SI (plus:SI (reg:SI 9 t1) (const_int 4)))) "
        "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))");
    pre_bb.AddPatternOnly(
        "(set (reg:SI 12 t4) (plus:SI (reg:SI 2 v0) (reg:SI 14 t6))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 14 t6) (nil)))");
    pre_bb.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 12 t4) (reg:SI 11 t3))) "
        "(expr_list:REG_DEAD (reg:SI 12 t4) (expr_list:REG_DEAD (reg:SI 11 t3) (nil)))");
    pre_bb.AddPatternOnly("(use (reg/i:SI 2 v0))");
    pre_bb.SyncRtlInsnsFromInstructions();

    const ParsedSchedRegion pre = ParseBlockForSchedModel(pre_bb, 0, Phase::kSched2);
    Sched1ProjectionContext ctx;
    ctx.is_entry_block = true;
    const Sched1ProjectionView s1_view =
        ProjectPostReloadBlockToSched1View(pre.sched_block, mm, /*live_at_end_s2=*/{2}, ctx);
    EXPECT_EQ(s1_view.core_insns.size(), pre.sched_block.size());
    const DepGraph g1 = Analyze(s1_view.core_insns, s1_view.facts_s1, mm, Phase::kSched1);
    const ScheduleResult r1 = Schedule(s1_view.core_insns, g1, s1_view.facts_s1, mm, Phase::kSched1,
                                       s1_view.live_at_end_s1);
    std::vector<Insn> post_s1;
    for (int idx : r1.order) {
      Insn cp = pre.sched_block[static_cast<size_t>(
          s1_view.core_to_orig_index[static_cast<size_t>(idx)])];
      cp.luid = static_cast<int>(post_s1.size());
      post_s1.push_back(std::move(cp));
    }
    RegFacts facts_s2;
    const DepGraph g2 = Analyze(post_s1, facts_s2, mm, Phase::kSched2);
    const ScheduleResult r2 = Schedule(post_s1, g2, facts_s2, mm, Phase::kSched2, {2});

    // Inject speculative `(REG_DEAD (reg:SI 2 v0))` on every `$v0` RMW step
    // (simulating Stage 0 local-scratch RMW over-attribution before Pass 4).
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = true;
    RtlBasicBlock b0;
    b0.id = 0;
    for (int idx : r2.order) {
      Insn ins = post_s1[static_cast<size_t>(idx)];
      const RtlExpr* s = detail::SingleSetOf(ins.pn.pattern);
      const bool is_v0_rmw = s != nullptr && s->SetDest().IsHardReg() &&
                             s->SetDest().RegNo() == 2 && !s->SetDest().flags.integrated &&
                             s->SetSrc().ContainsReg(2);
      const bool has_v0_dead =
          std::any_of(ins.pn.reg_notes.begin(), ins.pn.reg_notes.end(), [](const RtlRegNote& n) {
            return n.kind == RtlMachineMode::kRegDead && n.datum.IsHardReg() &&
                   n.datum.RegNo() == 2;
          });
      if (is_v0_rmw && !has_v0_dead) {
        ins.pn.reg_notes.push_back(RtlRegNote{.kind = RtlMachineMode::kRegDead,
                                              .list_op = RtlOp::kExprList,
                                              .datum = RtlExpr::MakeReg(RtlMachineMode::kSi, 2)});
      }
      b0.AddPatternOnly(FormatPatternAndNotes(ins.pn.pattern, ins.pn.reg_notes));
    }
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    AttributeSched2PureReaderRegDeadNotes(&cfg, o2_prof);
    return cfg.rpo_blocks[0].instructions;
  };

  auto count_rmw_dead = [](const std::vector<std::string>& insns, bool* entry_kept) {
    int middle_dead = 0;
    *entry_kept = false;
    for (const std::string& s : insns) {
      if (s.find("(set (reg:SI 7 a3) (xor:SI (reg:SI 7 a3) (reg:SI 9 t1)))") != std::string::npos) {
        *entry_kept = (s.find("REG_DEAD (reg:SI 7 a3)") != std::string::npos);
      } else if (s.find("(set (reg:SI 2 v0) ") != std::string::npos &&
                 s.find("REG_DEAD (reg:SI 2 v0)") != std::string::npos) {
        ++middle_dead;
      }
    }
    return middle_dead;
  };

  // Positive: unified-accumulator ground truth retracts all 7 spurious
  // `(REG_DEAD v0)` notes while preserving the entry-arg `(REG_DEAD a3)`.
  bool pos_entry_kept = false;
  const std::vector<std::string> pos_insns = run_case(/*unified_acc_truth=*/true);
  const int pos_mid = count_rmw_dead(pos_insns, &pos_entry_kept);
  EXPECT_TRUE(pos_entry_kept);
  EXPECT_EQ(pos_mid, 0);

  // Negative: already-split ground truth keeps every `(REG_DEAD v0)` intact.
  bool neg_entry_kept = false;
  const std::vector<std::string> neg_insns = run_case(/*unified_acc_truth=*/false);
  const int neg_mid = count_rmw_dead(neg_insns, &neg_entry_kept);
  EXPECT_TRUE(neg_entry_kept);
  EXPECT_EQ(neg_mid, 7);
}

TEST(SchedStage0AttributionTest,
     SubwordZeroExtendAndiAllowsInterveningNarrowStorePositiveAndNegative) {
  // Mirrors `config/mips/mips.md` (`movqi_internal2`/`movhi_internal2`) +
  // `TryAttributeSubwordZeroExtendAndiPairs`: an intervening narrow `sb` store
  // `(set (mem:QI addr) (subreg:QI (reg:SI r) 0))` between an ALU def of `r`
  // and `andi r, r, 255` permits narrowing `prod`, narrowing the store RHS to
  // `(reg:QI r)`, and rewriting `andi` to `(zero_extend:SI (reg:QI r))`
  // (positive). An intervening full-width `SImode` store of `r` blocks
  // narrowing (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  const MachineModel mm = MachineModel::FromProfile(o2_prof);

  auto run_case = [&](bool narrow_store) {
    RtlBasicBlock pre_bb;
    pre_bb.id = 0;
    pre_bb.AddPatternOnly(
        narrow_store ? "(set (subreg:SI (reg:QI 9 t1) 0) (xor:SI (reg:SI 16 s0) (const_int 7)))"
                     : "(set (reg:SI 9 t1) (xor:SI (reg:SI 16 s0) (const_int 7)))");
    pre_bb.AddPatternOnly(narrow_store ? "(set (mem:QI (reg:SI 5 a1)) (reg:QI 9 t1))"
                                       : "(set (mem:SI (reg:SI 5 a1)) (reg:SI 9 t1))");
    pre_bb.AddPatternOnly("(set (reg:SI 10 t2) (mem:SI (reg:SI 4 a0)))");
    pre_bb.AddPatternOnly(
        "(set (reg:SI 12 t4) (plus:SI (reg:SI 10 t2) (const_int 3))) "
        "(expr_list:REG_DEAD (reg:SI 10 t2) (nil))");
    pre_bb.AddPatternOnly(
        "(set (reg:SI 13 t5) (plus:SI (reg:SI 12 t4) (const_int 5))) "
        "(expr_list:REG_DEAD (reg:SI 12 t4) (nil))");
    pre_bb.AddPatternOnly(narrow_store
                              ? "(set (reg:SI 9 t1) (zero_extend:SI (reg:QI 9 t1))) "
                                "(expr_list:REG_DEAD (reg:QI 9 t1) (nil))"
                              : "(set (reg:SI 9 t1) (and:SI (reg:SI 9 t1) (const_int 255)))");
    pre_bb.AddPatternOnly("(set (reg:SI 24 t8) (plus:SI (reg:SI 6 a2) (const_int 1)))");
    pre_bb.AddPatternOnly("(set (reg:SI 24 t8) (xor:SI (reg:SI 24 t8) (reg:SI 7 a3)))");
    pre_bb.AddPatternOnly(
        "(set (reg:SI 14 t6) (plus:SI (reg:SI 9 t1) (reg:SI 13 t5))) "
        "(expr_list:REG_DEAD (reg:SI 9 t1) (expr_list:REG_DEAD (reg:SI 13 t5) (nil)))");
    pre_bb.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 14 t6) (reg:SI 24 t8))) "
        "(expr_list:REG_DEAD (reg:SI 14 t6) (expr_list:REG_DEAD (reg:SI 24 t8) (nil)))");
    pre_bb.AddPatternOnly("(use (reg/i:SI 2 v0))");
    pre_bb.SyncRtlInsnsFromInstructions();

    const ParsedSchedRegion pre = ParseBlockForSchedModel(pre_bb, 0, Phase::kSched2);
    Sched1ProjectionContext ctx;
    const Sched1ProjectionView s1_view =
        ProjectPostReloadBlockToSched1View(pre.sched_block, mm, /*live_at_end_s2=*/{2}, ctx);
    const DepGraph g1 = Analyze(s1_view.core_insns, s1_view.facts_s1, mm, Phase::kSched1);
    const ScheduleResult r1 = Schedule(s1_view.core_insns, g1, s1_view.facts_s1, mm, Phase::kSched1,
                                       s1_view.live_at_end_s1);
    std::vector<Insn> post_s1;
    for (int idx : r1.order) {
      Insn cp = pre.sched_block[static_cast<size_t>(
          s1_view.core_to_orig_index[static_cast<size_t>(idx)])];
      cp.luid = static_cast<int>(post_s1.size());
      post_s1.push_back(std::move(cp));
    }
    RegFacts facts_s2;
    const DepGraph g2 = Analyze(post_s1, facts_s2, mm, Phase::kSched2);
    const ScheduleResult r2 = Schedule(post_s1, g2, facts_s2, mm, Phase::kSched2, {2});

    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {31};
    RtlBasicBlock b0;
    b0.id = 0;
    for (int idx : r2.order) {
      const Insn& ins = post_s1[static_cast<size_t>(idx)];
      std::string text = ins.pn.pattern.ToGccPrintRtlString();
      if (text.find("(subreg:SI (reg:") != std::string::npos) {
        text = "(set (reg:SI 9 t1) (xor:SI (reg:SI 16 s0) (const_int 7)))";
      } else if (text.find("(mem:QI (reg:SI 5 a1))") != std::string::npos) {
        text = "(set (mem:QI (reg:SI 5 a1)) (subreg:QI (reg:SI 9 t1) 0))";
      } else if (text.find("(zero_extend:SI (reg:") != std::string::npos) {
        text = "(set (reg:SI 9 t1) (and:SI (reg:SI 9 t1) (const_int 255)))";
      } else if (!ins.pn.reg_notes.empty()) {
        text = FormatPatternAndNotes(ins.pn.pattern, ins.pn.reg_notes);
      }
      b0.AddPatternOnly(text);
    }
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    AttributeSched2PureReaderRegDeadNotes(&cfg, o2_prof);
    return cfg.FormatSummary();
  };

  const std::string pos = run_case(/*narrow_store=*/true);
  EXPECT_NE(pos.find("(set (subreg:SI (reg:QI 9 t1) 0) (xor:SI (reg:SI 16 s0) (const_int 7)))"),
            std::string::npos)
      << pos;
  EXPECT_NE(pos.find("(set (mem:QI (reg:SI 5 a1)) (reg:QI 9 t1))"), std::string::npos) << pos;
  EXPECT_NE(pos.find("(set (reg:SI 9 t1) (zero_extend:SI (reg:QI 9 t1))) "
                     "(expr_list:REG_DEAD (reg:QI 9 t1) (nil))"),
            std::string::npos)
      << pos;

  const std::string neg = run_case(/*narrow_store=*/false);
  EXPECT_EQ(neg.find("(subreg:SI (reg:QI 9 t1) 0)"), std::string::npos) << neg;
  EXPECT_EQ(neg.find("(zero_extend:SI (reg:QI 9 t1))"), std::string::npos) << neg;
}

TEST(SchedStage0AttributionTest, AttributeSched2PureReaderWithAliasRetryPositiveAndNegative) {
  // Mirrors `flow.c:2506-2515` + `sched.c:817-882, 2490` +
  // `AttributeSched2PureReaderWithAliasRetry`:
  // A block with BOTH (1) a 7-step unified `$v0` RMW accumulator over-annotated
  // with speculative `(REG_DEAD v0)` notes AND (2) an erased `mem/u` load
  // `(set t2 (mem:SI (reg:SI 18 s2)))` scheduled after a `$t2`-killing reader `Y`
  // and before an aliased store `S` fed by a high-latency `mult` `X`:
  // - Without `/u`, anti-dep `load -> S` inflates `prio(load) > prio(Y)` so
  //   `kSched1` fails (while hard-reg anti-dep `Y -> load` on `$t2` keeps
  //   `kSched2` achievable).
  // - Positive (read-only `$s2`): `AttributeSched2ErasedMemAliasFlags` alone
  //   cannot solve the block; `AttributeSched2PureReaderWithAliasRetry` takes
  //   Pass 4's `kSched2`-only fallback, retries alias attribution which attaches
  //   `mem/u` and verifies `kSched1`+`kSched2`, invokes `on_alias_update`, and
  //   commits BOTH the retracted `(REG_DEAD v0)` notes and `mem/u`.
  // - Negative (non-read-only `$s2`, i.e., a store to `$s2` blocks `/u`):
  //   Pass 4 takes the speculative fallback, alias retry finds no solving flag,
  //   `AttributeSched2PureReaderWithAliasRetry` rolls back block 0 byte-for-byte
  //   with all 7 `(REG_DEAD v0)` notes intact and does not invoke `on_alias_update`.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  const MachineModel mm = MachineModel::FromProfile(o2_prof);

  auto build_cfg = [&](bool s2_is_readonly) {
    RtlBasicBlock pre_bb;
    pre_bb.id = 0;
    // Unified `$v0` 7-step RMW chain + `$v1` anti-dep + volatile stores.
    pre_bb.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    pre_bb.AddPatternOnly(
        "(set (reg:SI 7 a3) (xor:SI (reg:SI 7 a3) (reg:SI 9 t1))) "
        "(expr_list:REG_DEAD (reg:SI 7 a3) (nil))");
    pre_bb.AddPatternOnly(
        "(set (reg:SI 2 v0) (xor:SI (reg:SI 7 a3) (const_int 11))) "
        "(expr_list:REG_DEAD (reg:SI 7 a3) (nil))");
    pre_bb.AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 9 t1) (const_int 5)))");
    pre_bb.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 4 a0)))");
    pre_bb.AddPatternOnly("(set (reg:SI 2 v0) (xor:SI (reg:SI 2 v0) (reg:SI 5 a1)))");
    pre_bb.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 6 a2)))");
    pre_bb.AddPatternOnly("(set (reg:SI 14 t6) (plus:SI (reg:SI 2 v0) (reg:SI 5 a1)))");
    pre_bb.AddPatternOnly("(set (reg:SI 2 v0) (xor:SI (reg:SI 2 v0) (const_int 17)))");
    pre_bb.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 4 a0)))");
    pre_bb.AddPatternOnly(
        "(set (reg:SI 2 v0) (xor:SI (reg:SI 2 v0) (reg:SI 3 v1))) "
        "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
    pre_bb.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 23)))");
    pre_bb.AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 9 t1) (const_int 19)))");
    for (int k = 4; k <= 8; ++k) {
      const std::string dead_v1 = (k == 8) ? " (expr_list:REG_DEAD (reg:SI 3 v1) (nil))" : "";
      pre_bb.AddPatternOnly(absl::StrCat("(set (mem/v:SI (plus:SI (reg:SI 4 a0) (const_int ", k * 4,
                                         "))) (reg:SI 3 v1))", dead_v1));
    }
    // Alias gadget on lowest FP reg `$f0` (`32`, so it can never hit
    // `HasLocalLowerAllocOrderFreeRegConflict` and always splits into two
    // independent pseudos in `kSched1` while keeping hard-reg anti-dep `Y -> load`
    // in `kSched2`): `X` (div latency 35) -> `S` (store to `$s0`, high prio via
    // aliased load from `$s3` + 6-step chain); `g0 -> Y` kills `$f0` (`prio 13`);
    // `load` writes `$f0` from `(mem/u:SF (symbol_ref:SI ("kConst")))` (`prio 6`
    // with `/u`, inflated to `>= 14` without `/u`, jumping ahead of `g0`/`Y`).
    pre_bb.AddPatternOnly("(set (reg:SI 13 t5) (div:SI (reg:SI 16 s0) (reg:SI 17 s1)))");
    pre_bb.AddPatternOnly("(set (reg:SF 32 $f0) (plus:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))");
    pre_bb.AddPatternOnly(
        "(set (reg:SF 34 $f2) (plus:SF (reg:SF 32 $f0) (reg:SF 44 $f12))) "
        "(expr_list:REG_DEAD (reg:SF 32 $f0) (nil))");
    pre_bb.AddPatternOnly("(set (reg:SF 34 $f2) (plus:SF (reg:SF 34 $f2) (reg:SF 46 $f14)))");
    pre_bb.AddPatternOnly("(set (reg:SF 34 $f2) (plus:SF (reg:SF 34 $f2) (reg:SF 44 $f12)))");
    pre_bb.AddPatternOnly("(set (reg:SF 32 $f0) (mem/u:SF (symbol_ref:SI (\"kConst\"))))");
    pre_bb.AddPatternOnly(
        "(set (mem:SI (reg:SI 16 s0)) (reg:SI 13 t5)) "
        "(expr_list:REG_DEAD (reg:SI 13 t5) (nil))");
    pre_bb.AddPatternOnly("(set (reg:SI 15 t7) (mem:SI (reg:SI 19 s3)))");
    for (int step = 1; step <= 10; ++step) {
      pre_bb.AddPatternOnly(
          absl::StrCat("(set (reg:SI 15 t7) (plus:SI (reg:SI 15 t7) (const_int ", step, ")))"));
    }
    pre_bb.AddPatternOnly(
        "(set (reg:SF 34 $f2) (plus:SF (reg:SF 34 $f2) (reg:SF 32 $f0))) "
        "(expr_list:REG_DEAD (reg:SF 32 $f0) (nil))");
    pre_bb.AddPatternOnly(
        "(set (mem:SF (reg:SI 20 s4)) (reg:SF 34 $f2)) "
        "(expr_list:REG_DEAD (reg:SF 34 $f2) (nil))");
    pre_bb.AddPatternOnly(
        "(set (reg:SI 12 t4) (plus:SI (reg:SI 2 v0) (reg:SI 14 t6))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 14 t6) (nil)))");
    pre_bb.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 12 t4) (reg:SI 15 t7))) "
        "(expr_list:REG_DEAD (reg:SI 12 t4) (expr_list:REG_DEAD (reg:SI 15 t7) (nil)))");
    pre_bb.AddPatternOnly("(use (reg/i:SI 2 v0))");
    pre_bb.SyncRtlInsnsFromInstructions();

    const ParsedSchedRegion pre = ParseBlockForSchedModel(pre_bb, 0, Phase::kSched2);
    Sched1ProjectionContext ctx;
    ctx.is_entry_block = true;
    const Sched1ProjectionView s1_view =
        ProjectPostReloadBlockToSched1View(pre.sched_block, mm, /*live_at_end_s2=*/{2}, ctx);
    EXPECT_EQ(s1_view.core_insns.size(), pre.sched_block.size());
    const DepGraph g1 = Analyze(s1_view.core_insns, s1_view.facts_s1, mm, Phase::kSched1);
    const ScheduleResult r1 = Schedule(s1_view.core_insns, g1, s1_view.facts_s1, mm, Phase::kSched1,
                                       s1_view.live_at_end_s1);
    std::vector<Insn> post_s1;
    for (int idx : r1.order) {
      Insn cp = pre.sched_block[static_cast<size_t>(
          s1_view.core_to_orig_index[static_cast<size_t>(idx)])];
      cp.luid = static_cast<int>(post_s1.size());
      post_s1.push_back(std::move(cp));
    }
    RegFacts facts_s2;
    const DepGraph g2 = Analyze(post_s1, facts_s2, mm, Phase::kSched2);
    const ScheduleResult r2 = Schedule(post_s1, g2, facts_s2, mm, Phase::kSched2, {2});

    // Erase `/u` from `(mem/u:SI (reg:SI 18 s2))` AND inject speculative
    // `(REG_DEAD (reg:SI 2 v0))` on all 7 `$v0` RMW steps.
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = true;
    RtlBasicBlock b0;
    b0.id = 0;
    for (int idx : r2.order) {
      Insn ins = post_s1[static_cast<size_t>(idx)];
      const RtlExpr* s = detail::SingleSetOf(ins.pn.pattern);
      if (s != nullptr && s->SetSrc().op == RtlOp::kMem && s->SetSrc().flags.unchanging) {
        ins.pn.pattern.MutableSetSrc().flags.unchanging = false;
      }
      const bool is_v0_rmw = s != nullptr && s->SetDest().IsHardReg() &&
                             s->SetDest().RegNo() == 2 && !s->SetDest().flags.integrated &&
                             s->SetSrc().ContainsReg(2);
      const bool has_v0_dead =
          std::any_of(ins.pn.reg_notes.begin(), ins.pn.reg_notes.end(), [](const RtlRegNote& n) {
            return n.kind == RtlMachineMode::kRegDead && n.datum.IsHardReg() &&
                   n.datum.RegNo() == 2;
          });
      if (is_v0_rmw && !has_v0_dead) {
        ins.pn.reg_notes.push_back(RtlRegNote{.kind = RtlMachineMode::kRegDead,
                                              .list_op = RtlOp::kExprList,
                                              .datum = RtlExpr::MakeReg(RtlMachineMode::kSi, 2)});
      }
      b0.AddPatternOnly(FormatPatternAndNotes(ins.pn.pattern, ins.pn.reg_notes));
    }
    if (s2_is_readonly) {
      b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
      b0.SyncRtlInsnsFromInstructions();
      cfg.rpo_blocks = {std::move(b0)};
    } else {
      // A store to `$s2` in successor `B1` keeps `B0` identical while excluding
      // `$s2` from CFG-wide read-only pointer bases (`CollectCfgUnmodifiedPointerBases`).
      b0.successors = {1};
      b0.SyncRtlInsnsFromInstructions();
      RtlBasicBlock b1;
      b1.id = 1;
      b1.predecessors = {0};
      b1.AddPatternOnly("(set (mem:SF (symbol_ref:SI (\"kConst\"))) (reg:SF 44 $f12))");
      b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
      b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
      b1.SyncRtlInsnsFromInstructions();
      cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    }
    return cfg;
  };

  auto count_v0_rmw_dead = [](const std::vector<std::string>& insns) {
    int count = 0;
    for (const std::string& s : insns) {
      if (s.find("(set (reg:SI 2 v0) ") != std::string::npos &&
          s.find("REG_DEAD (reg:SI 2 v0)") != std::string::npos) {
        ++count;
      }
    }
    return count;
  };

  // Positive: `AttributeSched2ErasedMemAliasFlags` alone cannot solve before RMW
  // retraction, and `AttributeSched2PureReaderRegDeadNotes` alone (without alias
  // retry) cannot commit an unverified fallback; `AttributeSched2PureReaderWithAliasRetry`
  // commits BOTH the retracted `(REG_DEAD v0)` notes AND recovered `mem/u`.
  {
    RtlControlFlowGraph pos_cfg = build_cfg(/*s2_is_readonly=*/true);
    const std::vector<std::string> orig_insns = pos_cfg.rpo_blocks[0].instructions;
    ASSERT_EQ(count_v0_rmw_dead(orig_insns), 7);
    EXPECT_FALSE(AttributeSched2ErasedMemAliasFlags(&pos_cfg, o2_prof));
    EXPECT_EQ(pos_cfg.rpo_blocks[0].instructions, orig_insns);

    RtlControlFlowGraph no_retry_cfg = pos_cfg;
    AttributeSched2PureReaderRegDeadNotes(&no_retry_cfg, o2_prof);
    EXPECT_EQ(count_v0_rmw_dead(no_retry_cfg.rpo_blocks[0].instructions), 7);

    int alias_cb_count = 0;
    AttributeSched2PureReaderWithAliasRetry(&pos_cfg, o2_prof, [&]() { ++alias_cb_count; });
    EXPECT_EQ(alias_cb_count, 1);
    EXPECT_EQ(count_v0_rmw_dead(pos_cfg.rpo_blocks[0].instructions), 0) << pos_cfg.FormatSummary();
    EXPECT_NE(pos_cfg.FormatSummary().find("(mem/u:SF (symbol_ref:SI (\"kConst\")))"),
              std::string::npos)
        << pos_cfg.FormatSummary();
  }

  // Negative: when `$s2` is written in the block so alias retry finds no solving
  // flag, `AttributeSched2PureReaderWithAliasRetry` rolls back block 0
  // byte-for-byte with all 7 `(REG_DEAD v0)` notes intact.
  {
    RtlControlFlowGraph neg_cfg = build_cfg(/*s2_is_readonly=*/false);
    const std::vector<std::string> orig_insns = neg_cfg.rpo_blocks[0].instructions;
    ASSERT_EQ(count_v0_rmw_dead(orig_insns), 7);
    int alias_cb_count = 0;
    AttributeSched2PureReaderWithAliasRetry(&neg_cfg, o2_prof, [&]() { ++alias_cb_count; });
    EXPECT_EQ(alias_cb_count, 0);
    EXPECT_EQ(neg_cfg.rpo_blocks[0].instructions, orig_insns) << neg_cfg.FormatSummary();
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

}  // namespace
}  // namespace rom_nom_nom::lifter::sched_model
