#include "core/rtl_cfg.h"

#include <algorithm>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/container/flat_hash_map.h"
#include "absl/strings/str_format.h"
#include "core/mips.h"
#include "core/rtl_expr.h"
#include "gtest/gtest.h"

namespace rom_nom_nom {
namespace {

TEST(RtlCfgTest, AllRtlPassesAndExtensionsAreCompleteAndOrdered) {
  const auto passes = AllRtlPasses();
  ASSERT_EQ(passes.size(), 13u);
  EXPECT_EQ(passes.front(), RtlPassKind::kRtl);
  EXPECT_EQ(passes.back(), RtlPassKind::kDbr);

  EXPECT_EQ(RtlPassExtension(RtlPassKind::kRtl), ".rtl");
  EXPECT_EQ(RtlPassExtension(RtlPassKind::kJump), ".jump");
  EXPECT_EQ(RtlPassExtension(RtlPassKind::kCse), ".cse");
  EXPECT_EQ(RtlPassExtension(RtlPassKind::kLoop), ".loop");
  EXPECT_EQ(RtlPassExtension(RtlPassKind::kCse2), ".cse2");
  EXPECT_EQ(RtlPassExtension(RtlPassKind::kFlow), ".flow");
  EXPECT_EQ(RtlPassExtension(RtlPassKind::kCombine), ".combine");
  EXPECT_EQ(RtlPassExtension(RtlPassKind::kSched), ".sched");
  EXPECT_EQ(RtlPassExtension(RtlPassKind::kLreg), ".lreg");
  EXPECT_EQ(RtlPassExtension(RtlPassKind::kGreg), ".greg");
  EXPECT_EQ(RtlPassExtension(RtlPassKind::kSched2), ".sched2");
  EXPECT_EQ(RtlPassExtension(RtlPassKind::kJump2), ".jump2");
  EXPECT_EQ(RtlPassExtension(RtlPassKind::kDbr), ".dbr");
}

TEST(RtlCfgTest, CanonicalizeRtlPatternCollapsesWhitespace) {
  EXPECT_EQ(CanonicalizeRtlPattern("(set\n  (reg:SI 2 v0)\t\t(const_int 42))"),
            "(set (reg:SI 2 v0) (const_int 42))");
}

TEST(RtlCfgTest, SyncRtlInsnsPreservesMachineInstructionsAcrossPatternRewrites) {
  RtlBasicBlock blk;
  Instruction inst;
  inst.vram = 0x80001000u;
  inst.opcode = Opcode::kAddiu;
  inst.rt = Register::kV0;
  inst.rs = Register::kA0;
  inst.immediate = 5;

  RtlInsn rinsn;
  rinsn.canonical_pattern = "(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 5)))";
  rinsn.vram = inst.vram;
  rinsn.machine_instructions = {inst};
  blk.AddInsn(rinsn);

  blk.instructions[0] = "(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 5)))";
  blk.SyncRtlInsnsFromInstructions();

  ASSERT_EQ(blk.rtl_insns.size(), 1u);
  ASSERT_EQ(blk.rtl_insns[0].machine_instructions.size(), 1u);
  EXPECT_EQ(blk.rtl_insns[0].machine_instructions[0].vram, 0x80001000u);
  EXPECT_FALSE(blk.rtl_insns[0].is_synthetic_rtl_expansion);
}

TEST(RtlCfgTest, SyncAllBlocksPreservingMachineInsnsRecoversSplitBlocks) {
  RtlBasicBlock orig_blk;
  Instruction inst0;
  inst0.vram = 0x80001000u;
  Instruction inst1;
  inst1.vram = 0x80001004u;

  RtlInsn r0;
  r0.canonical_pattern = "(set (reg:SI 2 v0) (const_int 1))";
  r0.vram = inst0.vram;
  r0.machine_instructions = {inst0};
  orig_blk.AddInsn(r0);

  RtlInsn r1;
  r1.canonical_pattern = "(return)";
  r1.vram = inst1.vram;
  r1.machine_instructions = {inst1};
  orig_blk.AddInsn(r1);

  RtlControlFlowGraph split_cfg;
  split_cfg.rpo_blocks.resize(2);
  split_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (const_int 1))");
  split_cfg.rpo_blocks[1].AddPatternOnly("(return)");

  split_cfg.SyncAllBlocksPreservingMachineInsns({orig_blk});
  EXPECT_EQ(split_cfg.TotalMachineInsnCount(), 2u);
  EXPECT_EQ(split_cfg.rpo_blocks[0].id, 0u);
  EXPECT_EQ(split_cfg.rpo_blocks[1].id, 1u);
}

TEST(RtlCfgTest, CompareAgainstAndFormatSummaryVerifyTopologyAndPatterns) {
  RtlControlFlowGraph cfg_a;
  cfg_a.rpo_blocks.resize(2);
  cfg_a.rpo_blocks[0].AddPatternOnly("(set (reg:SI 2 v0) (const_int 1))");
  cfg_a.rpo_blocks[0].successors = {1};
  cfg_a.rpo_blocks[1].AddPatternOnly("(return)");

  EXPECT_EQ(cfg_a.FormatSummary(),
            "B0 (-> [1]): (set (reg:SI 2 v0) (const_int 1))\n"
            "B1 (-> []): (return)");

  RtlControlFlowGraph cfg_b = cfg_a;
  const RtlCfgPassComparison exact_cmp = cfg_a.CompareAgainst(cfg_b);
  EXPECT_TRUE(exact_cmp.MatchesExactly());
  EXPECT_TRUE(exact_cmp.MatchesTopologyAndInsnCounts());

  cfg_b.rpo_blocks[0].instructions[0] = "(set (reg:SI 2 v0) (const_int 2))";
  const RtlCfgPassComparison pat_mismatch = cfg_a.CompareAgainst(cfg_b);
  EXPECT_TRUE(pat_mismatch.MatchesTopologyAndInsnCounts());
  EXPECT_FALSE(pat_mismatch.MatchesExactly());
  EXPECT_FALSE(pat_mismatch.mismatch_detail.empty());

  cfg_b.rpo_blocks[0].successors = {};
  const RtlCfgPassComparison edge_mismatch = cfg_a.CompareAgainst(cfg_b);
  EXPECT_FALSE(edge_mismatch.MatchesTopologyAndInsnCounts());
  EXPECT_FALSE(edge_mismatch.successors_match);
}

TEST(RtlCfgTest, RecomputeRtlCfgRpoReordersBlocksAndPrunesUnreachable) {
  RtlControlFlowGraph cfg;
  cfg.rpo_blocks.resize(5);
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 8 t0) (const_int 0))");
  cfg.rpo_blocks[0].successors = {2, 1};

  cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 2 v0) (const_int 1))");
  cfg.rpo_blocks[1].successors = {4};

  cfg.rpo_blocks[2].AddPatternOnly("(set (reg:SI 2 v0) (const_int 2))");
  cfg.rpo_blocks[2].successors = {4};

  cfg.rpo_blocks[3].AddPatternOnly("(set (reg:SI 2 v0) (const_int 99))");
  cfg.rpo_blocks[3].successors = {4};

  cfg.rpo_blocks[4].AddPatternOnly("(return)");

  RecomputeRtlCfgRpo(&cfg);

  ASSERT_EQ(cfg.rpo_blocks.size(), 4u);
  EXPECT_EQ(cfg.rpo_blocks[0].id, 0u);
  EXPECT_EQ(cfg.rpo_blocks[0].predecessors, std::vector<size_t>{});
  EXPECT_EQ(cfg.rpo_blocks[0].successors, (std::vector<size_t>{2, 1}));
  EXPECT_EQ(cfg.rpo_blocks[1].id, 1u);
  EXPECT_EQ(cfg.rpo_blocks[1].predecessors, std::vector<size_t>{0});
  EXPECT_EQ(cfg.rpo_blocks[1].successors, std::vector<size_t>{3});
  EXPECT_EQ(cfg.rpo_blocks[2].id, 2u);
  EXPECT_EQ(cfg.rpo_blocks[2].predecessors, std::vector<size_t>{0});
  EXPECT_EQ(cfg.rpo_blocks[2].successors, std::vector<size_t>{3});
  EXPECT_EQ(cfg.rpo_blocks[3].id, 3u);
  EXPECT_EQ(cfg.rpo_blocks[3].predecessors, (std::vector<size_t>{1, 2}));
}

TEST(RtlCfgTest, RtlInsnStructuredExprHelpersRoundTripAndMutate) {
  RtlInsn insn;
  insn.canonical_pattern =
      "(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 10))) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))";

  auto expr_or = insn.ParseExpr();
  ASSERT_TRUE(expr_or.ok()) << expr_or.status().message();
  EXPECT_TRUE(expr_or->IsSet());
  EXPECT_EQ(expr_or->SetDest().RegNo(), 2);

  auto both_or = insn.ParseExprAndNotes();
  ASSERT_TRUE(both_or.ok()) << both_or.status().message();
  ASSERT_EQ(both_or->reg_notes.size(), 1u);
  EXPECT_EQ(both_or->reg_notes[0].kind, RtlMachineMode::kRegDead);

  both_or->ReplaceRegNo(2, 72);
  insn.SetFromExprAndNotes(*both_or);
  EXPECT_EQ(insn.canonical_pattern,
            "(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 10))) "
            "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
}

TEST(RtlCfgTest, RtlSidebandStateStoresRegisterAndLoopMetadata) {
  RtlControlFlowGraph cfg;
  cfg.sideband.max_regno = 75;
  cfg.sideband.reg_renumber[72] = 2;
  cfg.sideband.reg_n_sets[72] = 1;
  cfg.sideband.reg_n_deaths[72] = 1;
  cfg.sideband.reg_live_length[72] = 3;
  cfg.sideband.reg_n_calls_crossed[72] = 0;
  cfg.sideband.basic_block_live_at_start[0].insert(4);
  cfg.sideband.frame_size_bytes = 24;
  cfg.sideband.is_leaf_function = true;
  cfg.sideband.saved_gpr_regnos = {16, 31};
  cfg.sideband.epilogue_delay_pattern = "(set (reg:SI 2 v0) (const_int 0))";
  cfg.sideband.spill_slots.push_back(RtlSpillSlotInfo{
      .frame_offset = 16,
      .byte_size = 4,
      .recovered_pseudo_regno = 74,
      .mode = RtlMachineMode::kSI,
  });
  cfg.sideband.loops.push_back(RtlLoopInfo{
      .header_label_id = 0,
      .latch_block_id = 1,
      .preheader_block_id = 0,
      .body_block_ids = {1},
      .hoisted_invariant_regnos = {73},
  });

  RtlControlFlowGraph copy = cfg;
  EXPECT_EQ(copy.sideband, cfg.sideband);
  copy.sideband.reg_renumber[72] = 3;
  EXPECT_NE(copy.sideband, cfg.sideband);
}

TEST(RtlCfgTest, MipsFirstPseudoRegisterBoundaryAndFcr31HardReg) {
  RtlControlFlowGraph default_cfg;
  EXPECT_EQ(default_cfg.sideband.max_regno, kMipsFirstPseudoRegister);
  EXPECT_EQ(kMipsStatusRegnum, 67);
  EXPECT_EQ(kMipsFirstPseudoRegister, 68);

  const RtlExpr fcr31 = RtlExpr::MakeReg(RtlMachineMode::kCc, 67);
  EXPECT_TRUE(fcr31.IsHardReg());
  EXPECT_FALSE(fcr31.IsPseudoReg());
  EXPECT_EQ(RtlExpr::HardRegName(67), "$fcr31");
  EXPECT_EQ(RtlExpr::ParseHardRegName("$fcr31"), 67);
  EXPECT_EQ(fcr31.ToSexprString(), "(reg:CC 67 $fcr31)");

  const RtlExpr virt_in = RtlExpr::MakeReg(RtlMachineMode::kSi, 68);
  EXPECT_FALSE(virt_in.IsHardReg());
  EXPECT_TRUE(virt_in.IsPseudoReg());
  EXPECT_EQ(virt_in.ToSexprString(), "(reg:SI 68)");
}

TEST(RtlCfgTest, Stage0FunctionInputEqualityAndMetadataFields) {
  Stage0FunctionInput input;
  input.machine_words = {0x0c000000u, 0x00000000u, 0x03e00008u, 0x00000000u};
  input.base_vram = 0x80246000u;
  input.relocations.push_back(Stage0Relocation{
      .word_index = 0,
      .kind = Stage0RelocKind::kMips26,
      .symbol_name = "callee_fn",
      .addend = 0,
  });
  input.jump_tables.push_back(Stage0JumpTable{
      .label_name = "$L8",
      .target_word_indices = {2, 3},
      .table_vram = 0x80250000u,
  });
  input.constant_pool.push_back(Stage0ConstantPoolEntry{
      .label_name = "$LC0",
      .section_name = ".lit4",
      .byte_size = 4,
      .words = {0x3fc00000u},
      .entry_vram = 0x80250020u,
  });
  input.vram_to_symbol[0x80246100u] = "helper_fn";
  input.vram_to_symbol[0x80260000u] = "g_actor_state";
  input.vram_to_symbol_size[0x80260000u] = 64u;
  input.gp_vram = 0x80268000u;
  input.profile.optimize_level = 2;
  input.profile.c_flags = {"-O2", "-G", "0"};

  Stage0FunctionInput copy = input;
  EXPECT_EQ(copy, input);
  copy.profile.optimize_level = 0;
  EXPECT_NE(copy, input);
  copy = input;
  copy.relocations[0].symbol_name = "other_fn";
  EXPECT_NE(copy, input);
  copy = input;
  copy.jump_tables[0].table_vram = 0x80250004u;
  EXPECT_NE(copy, input);
  copy = input;
  copy.constant_pool[0].entry_vram = 0x80250024u;
  EXPECT_NE(copy, input);
  copy = input;
  copy.vram_to_symbol_size[0x80260000u] = 128u;
  EXPECT_NE(copy, input);
  copy = input;
  copy.gp_vram = 0x80269000u;
  EXPECT_NE(copy, input);

  PrologueEpilogueFrameSpec frame_a{
      .var_size = 16, .saved_gpr_mask = 0x80010000u, .saved_fpr_mask = 0x00300000u};
  PrologueEpilogueFrameSpec frame_b = frame_a;
  EXPECT_EQ(frame_a, frame_b);
  frame_b.saved_fpr_mask = 0u;
  EXPECT_NE(frame_a, frame_b);
}

TEST(RtlCfgTest, LoopNotesAndPostBarrierLoopEndPreservedAcrossRecomputeRpo) {
  RtlControlFlowGraph cfg;
  cfg.rpo_blocks.resize(5);
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (const_int 0))");
  cfg.rpo_blocks[0].AddLoopNote(RtlLoopNoteKind::kLoopBeg);
  cfg.rpo_blocks[0].successors = {1};

  cfg.rpo_blocks[1].has_label = true;
  cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 72) (const_int 1)))");
  cfg.rpo_blocks[1].AddLoopNote(RtlLoopNoteKind::kLoopCont);
  cfg.rpo_blocks[1].AddLoopNote(RtlLoopNoteKind::kLoopVtop);
  cfg.rpo_blocks[1].AddPatternOnly(
      "(set (pc) (if_then_else (lt:SI (reg:SI 72) (const_int 10)) (label_ref L0) (pc)))");
  cfg.rpo_blocks[1].successors = {1, 2};

  cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 72))");
  cfg.rpo_blocks[2].AddPatternOnly("(set (pc) (label_ref L1))");
  cfg.rpo_blocks[2].has_trailing_barrier = true;
  cfg.rpo_blocks[2].successors = {4};

  // Block 3 is post-barrier unreachable in the CFG, containing a dead instruction
  // plus `NOTE_INSN_LOOP_END`. `RecomputeRtlCfgRpo` must strip the dead non-note
  // instruction while keeping `(note NOTE_INSN_LOOP_END)` anchored after block 2.
  cfg.rpo_blocks[3].AddPatternOnly("(set (reg:SI 73) (const_int 999))");
  cfg.rpo_blocks[3].AddLoopNote(RtlLoopNoteKind::kLoopEnd);
  cfg.rpo_blocks[3].successors = {4};

  cfg.rpo_blocks[4].has_label = true;
  cfg.rpo_blocks[4].AddPatternOnly("(return)");

  EXPECT_TRUE(cfg.rpo_blocks[0].HasLoopNotes());
  EXPECT_EQ(cfg.rpo_blocks[1].LoopNotes(),
            (std::vector<RtlLoopNoteKind>{RtlLoopNoteKind::kLoopCont, RtlLoopNoteKind::kLoopVtop}));

  RecomputeRtlCfgRpo(&cfg);

  ASSERT_EQ(cfg.rpo_blocks.size(), 5u);
  EXPECT_EQ(cfg.rpo_blocks[3].instructions,
            (std::vector<std::string>{"(note NOTE_INSN_LOOP_END)"}));
  EXPECT_EQ(cfg.rpo_blocks[3].LoopNotes(),
            (std::vector<RtlLoopNoteKind>{RtlLoopNoteKind::kLoopEnd}));
  EXPECT_EQ(cfg.rpo_blocks[3].successors, (std::vector<size_t>{4}));
}

TEST(RtlCfgTest, ExplicitCallFusagePreservedAcrossSyncRtlInsnsSequenceUnwrap) {
  RtlBasicBlock blk;
  RtlInsn seq_call;
  seq_call.canonical_pattern =
      "(sequence [(call_insn (parallel[ (call (mem:SI (symbol_ref:SI (\"zero_arg_fn\"))) "
      "(const_int 16)) (clobber (reg:SI 31 ra)) ] )) "
      "(insn (set (reg:SI 16 s0) (reg:SI 4 a0)))])";
  seq_call.has_explicit_call_fusage = true;
  seq_call.call_fusage = {};
  blk.AddInsn(std::move(seq_call));

  blk.instructions = {
      "(set (reg:SI 16 s0) (reg:SI 4 a0))",
      "(parallel[ (call (mem:SI (symbol_ref:SI (\"zero_arg_fn\"))) (const_int 16)) "
      "(clobber (reg:SI 31 ra)) ] )",
  };
  blk.SyncRtlInsnsFromInstructions();

  ASSERT_EQ(blk.rtl_insns.size(), 2u);
  EXPECT_FALSE(blk.rtl_insns[0].has_explicit_call_fusage);
  EXPECT_TRUE(blk.rtl_insns[1].has_explicit_call_fusage);
  EXPECT_TRUE(blk.rtl_insns[1].call_fusage.empty());
}

TEST(RtlCfgTest, RtlSidebandPointerRegnosAndCseJumpsAlteredEquality) {
  RtlControlFlowGraph a;
  RtlControlFlowGraph b;
  EXPECT_EQ(a.sideband, b.sideband);

  a.sideband.pointer_regnos.push_back(72);
  EXPECT_NE(a.sideband, b.sideband);
  b.sideband.pointer_regnos.push_back(72);
  EXPECT_EQ(a.sideband, b.sideband);

  a.sideband.cse_jumps_altered = true;
  EXPECT_NE(a.sideband, b.sideband);
  b.sideband.cse_jumps_altered = true;
  EXPECT_EQ(a.sideband, b.sideband);
}

TEST(RtlCfgTest, SyncRtlInsnsPreservesDistinctCallFusagesInOrderAcrossIdenticalCalleeUnwrap) {
  RtlBasicBlock blk;

  // Call 0: wrapped inside a delay-slot `SEQUENCE`, 1 argument (`a0`).
  RtlInsn seq_call;
  seq_call.canonical_pattern =
      "(sequence [(call_insn (parallel[ (call (mem:SI (symbol_ref:SI (\"same_fn\"))) "
      "(const_int 16)) (clobber (reg:SI 31 ra)) ] )) "
      "(insn (set (reg:SI 4 a0) (const_int 1)))])";
  seq_call.has_explicit_call_fusage = true;
  seq_call.call_fusage = {RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4))};
  blk.AddInsn(std::move(seq_call));

  // Call 1: bare `CALL_INSN` to the exact same symbol `"same_fn"`, 2 arguments (`a0`, `a1`).
  RtlInsn bare_call;
  bare_call.canonical_pattern =
      "(parallel[ (call (mem:SI (symbol_ref:SI (\"same_fn\"))) (const_int 16)) "
      "(clobber (reg:SI 31 ra)) ] )";
  bare_call.has_explicit_call_fusage = true;
  bare_call.call_fusage = {
      RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4)),
      RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 5)),
  };
  blk.AddInsn(std::move(bare_call));

  // Unwrap Call 0's `SEQUENCE` while leaving Call 1 untouched; both call patterns are now
  // byte-for-byte identical strings, so `SyncRtlInsnsFromInstructions` must preserve their
  // distinct `call_fusage` payloads in sequential call order rather than swapping them.
  blk.instructions = {
      "(set (reg:SI 4 a0) (const_int 1))",
      "(parallel[ (call (mem:SI (symbol_ref:SI (\"same_fn\"))) (const_int 16)) "
      "(clobber (reg:SI 31 ra)) ] )",
      "(parallel[ (call (mem:SI (symbol_ref:SI (\"same_fn\"))) (const_int 16)) "
      "(clobber (reg:SI 31 ra)) ] )",
  };
  blk.SyncRtlInsnsFromInstructions();

  ASSERT_EQ(blk.rtl_insns.size(), 3u);
  EXPECT_FALSE(blk.rtl_insns[0].has_explicit_call_fusage);
  EXPECT_TRUE(blk.rtl_insns[1].has_explicit_call_fusage);
  ASSERT_EQ(blk.rtl_insns[1].call_fusage.size(), 1u);
  EXPECT_EQ(blk.rtl_insns[1].call_fusage[0].ToGccPrintRtlString(), "(use (reg:SI 4 a0))");
  EXPECT_TRUE(blk.rtl_insns[2].has_explicit_call_fusage);
  ASSERT_EQ(blk.rtl_insns[2].call_fusage.size(), 2u);
  EXPECT_EQ(blk.rtl_insns[2].call_fusage[0].ToGccPrintRtlString(), "(use (reg:SI 4 a0))");
  EXPECT_EQ(blk.rtl_insns[2].call_fusage[1].ToGccPrintRtlString(), "(use (reg:SI 5 a1))");

  // Also verify non-call string literals containing `(call ` are ignored by AST call detection.
  RtlBasicBlock str_blk;
  RtlInsn orphan_call;
  orphan_call.canonical_pattern =
      "(parallel[ (call (mem:SI (symbol_ref:SI (\"fn\"))) (const_int 16)) "
      "(clobber (reg:SI 31 ra)) ] )";
  orphan_call.has_explicit_call_fusage = true;
  orphan_call.call_fusage = {RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4))};
  str_blk.AddInsn(std::move(orphan_call));
  str_blk.instructions = {"(set (reg:SI 2 v0) (symbol_ref:SI (\"str_with_(call foo)\")))"};
  str_blk.SyncRtlInsnsFromInstructions();
  ASSERT_EQ(str_blk.rtl_insns.size(), 1u);
  EXPECT_FALSE(str_blk.rtl_insns[0].has_explicit_call_fusage);
}

TEST(RtlCfgTest, CompareAgainstStrictlyEnforcesLoopNotesCallFusageAndPointerRegnos) {
  RtlControlFlowGraph expected;
  expected.rpo_blocks.resize(1);
  expected.rpo_blocks[0].AddLoopNote(RtlLoopNoteKind::kLoopBeg);
  RtlInsn call_insn;
  call_insn.canonical_pattern =
      "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 16)) "
      "(clobber (reg:SI 31 ra)) ] )";
  call_insn.has_explicit_call_fusage = true;
  call_insn.call_fusage = {RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4))};
  expected.rpo_blocks[0].AddInsn(std::move(call_insn));
  expected.rpo_blocks[0].AddLoopNote(RtlLoopNoteKind::kLoopEnd);
  expected.rpo_blocks[0].AddPatternOnly("(return)");
  expected.sideband.pointer_regnos = {72, 74};

  RtlControlFlowGraph identical = expected;
  const RtlCfgPassComparison ok_cmp = identical.CompareAgainst(expected);
  EXPECT_TRUE(ok_cmp.MatchesExactly()) << ok_cmp.mismatch_detail;
  EXPECT_TRUE(ok_cmp.loop_notes_match);
  EXPECT_TRUE(ok_cmp.call_fusage_match);
  EXPECT_TRUE(ok_cmp.pointer_regnos_match);

  // 1. Corrupt `loop_note_kind` metadata (or drop loop note).
  RtlControlFlowGraph bad_loop_meta = expected;
  bad_loop_meta.rpo_blocks[0].rtl_insns[0].loop_note_kind = RtlLoopNoteKind::kLoopCont;
  const RtlCfgPassComparison loop_meta_cmp = bad_loop_meta.CompareAgainst(expected);
  EXPECT_FALSE(loop_meta_cmp.loop_notes_match);
  EXPECT_FALSE(loop_meta_cmp.MatchesExactly());

  RtlControlFlowGraph dropped_loop = expected;
  dropped_loop.rpo_blocks[0].instructions.erase(dropped_loop.rpo_blocks[0].instructions.begin());
  dropped_loop.rpo_blocks[0].SyncRtlInsnsFromInstructions();
  const RtlCfgPassComparison dropped_loop_cmp = dropped_loop.CompareAgainst(expected);
  EXPECT_FALSE(dropped_loop_cmp.loop_notes_match);
  EXPECT_FALSE(dropped_loop_cmp.MatchesExactly());

  // 2. Corrupt or drop `call_fusage` / `has_explicit_call_fusage`.
  RtlControlFlowGraph bad_fusage_args = expected;
  bad_fusage_args.rpo_blocks[0].rtl_insns[1].call_fusage.clear();
  const RtlCfgPassComparison fusage_args_cmp = bad_fusage_args.CompareAgainst(expected);
  EXPECT_FALSE(fusage_args_cmp.call_fusage_match);
  EXPECT_FALSE(fusage_args_cmp.MatchesExactly());

  RtlControlFlowGraph dropped_fusage_flag = expected;
  dropped_fusage_flag.rpo_blocks[0].rtl_insns[1].has_explicit_call_fusage = false;
  dropped_fusage_flag.rpo_blocks[0].rtl_insns[1].call_fusage.clear();
  const RtlCfgPassComparison fusage_flag_cmp = dropped_fusage_flag.CompareAgainst(expected);
  EXPECT_FALSE(fusage_flag_cmp.call_fusage_match);
  EXPECT_FALSE(fusage_flag_cmp.MatchesExactly());

  // 3. Corrupt or drop `sideband.pointer_regnos` (and verify symmetry in both directions).
  RtlControlFlowGraph dropped_ptrs = expected;
  dropped_ptrs.sideband.pointer_regnos.pop_back();
  const RtlCfgPassComparison ptr_cmp_ab = dropped_ptrs.CompareAgainst(expected);
  const RtlCfgPassComparison ptr_cmp_ba = expected.CompareAgainst(dropped_ptrs);
  EXPECT_FALSE(ptr_cmp_ab.pointer_regnos_match);
  EXPECT_FALSE(ptr_cmp_ab.MatchesExactly());
  EXPECT_FALSE(ptr_cmp_ba.pointer_regnos_match);
  EXPECT_FALSE(ptr_cmp_ba.MatchesExactly());
}

RtlControlFlowGraph ApplyUserPseudoMapForTest(const RtlControlFlowGraph& cfg,
                                              const absl::btree_map<int, int>& reg_map) {
  RtlControlFlowGraph out = cfg;
  auto rewrite_reg = [&reg_map](RtlExpr& reg) {
    if (!reg.IsReg() || reg.IsArgPointerReg() || reg.RegNo() < kMipsFirstUserPseudoRegister) {
      return;
    }
    if (auto it = reg_map.find(reg.RegNo()); it != reg_map.end()) {
      reg.SetRegNo(it->second);
    }
  };
  for (RtlBasicBlock& blk : out.rpo_blocks) {
    for (size_t k = 0; k < blk.instructions.size(); ++k) {
      auto parsed = ParsePatternAndNotes(blk.instructions[k]);
      if (parsed.ok()) {
        parsed->RewriteRegs(rewrite_reg);
        std::string s = CanonicalizeRtlPattern(parsed->ToGccPrintRtlString());
        blk.instructions[k] = s;
        if (k < blk.rtl_insns.size()) {
          blk.rtl_insns[k].canonical_pattern = s;
        }
      }
      if (k < blk.rtl_insns.size() && blk.rtl_insns[k].has_explicit_call_fusage) {
        for (RtlExpr& item : blk.rtl_insns[k].call_fusage) {
          item.RewriteRegs(rewrite_reg);
        }
      }
    }
  }
  for (int& ptr_reg : out.sideband.pointer_regnos) {
    if (ptr_reg >= kMipsFirstUserPseudoRegister) {
      if (auto it = reg_map.find(ptr_reg); it != reg_map.end()) {
        ptr_reg = it->second;
      }
    }
  }
  return out;
}

TEST(RtlCfgTest, AlphaEquivPositiveShiftGapsAssignParmsAndDeadPointerRegnos) {
  // P1: Uniform shift `{72->80, 73->81}` + matching `pointer_regnos`.
  RtlControlFlowGraph base;
  base.pass = RtlPassKind::kRtl;
  base.rpo_blocks.resize(1);
  base.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
  base.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (mem:SI (reg:SI 72)))");
  base.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 73))");
  base.sideband.pointer_regnos = {72};

  const RtlControlFlowGraph shifted = ApplyUserPseudoMapForTest(base, {{72, 80}, {73, 81}});
  const RtlCfgPassComparison p1_cmp = shifted.CompareAgainstAlphaEquivalent(base);
  EXPECT_TRUE(p1_cmp.MatchesExactly()) << p1_cmp.mismatch_detail;
  EXPECT_TRUE(base.CompareAgainstAlphaEquivalent(shifted).MatchesExactly());

  absl::flat_hash_map<int, int> reg_map;
  const RtlControlFlowGraph canon = CanonicalizeUserPseudosOrderPreserving(shifted, &reg_map);
  EXPECT_EQ(reg_map.at(80), 72);
  EXPECT_EQ(reg_map.at(81), 73);
  EXPECT_EQ(canon.sideband.pointer_regnos, (std::vector<int>{72}));

  // P2-gap: Unused-pseudo gaps `{72, 74, 77} <-> {72, 73, 74}` are strictly monotonic.
  RtlControlFlowGraph gapped;
  gapped.pass = RtlPassKind::kRtl;
  gapped.rpo_blocks.resize(1);
  gapped.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
  gapped.rpo_blocks[0].AddPatternOnly("(set (reg:SI 74) (plus:SI (reg:SI 72) (const_int 4)))");
  gapped.rpo_blocks[0].AddPatternOnly("(set (reg:SI 77) (mem:SI (reg:SI 74)))");
  gapped.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 77))");
  gapped.sideband.pointer_regnos = {72, 74};

  const RtlControlFlowGraph dense =
      ApplyUserPseudoMapForTest(gapped, {{72, 72}, {74, 73}, {77, 74}});
  EXPECT_TRUE(gapped.CompareAgainstAlphaEquivalent(dense).MatchesExactly());
  EXPECT_TRUE(dense.CompareAgainstAlphaEquivalent(gapped).MatchesExactly());
  // Canonicalization is idempotent.
  const RtlControlFlowGraph canon_once = CanonicalizeUserPseudosOrderPreserving(gapped);
  const RtlControlFlowGraph canon_twice = CanonicalizeUserPseudosOrderPreserving(canon_once);
  EXPECT_TRUE(canon_once.CompareAgainst(canon_twice).MatchesExactly());

  // P3: `assign_parms` non-monotonic appearance order `[73, 74, 72]` vs `[81, 82, 80]`
  // (numerically strictly monotonic `72 < 73 < 74 <=> 80 < 81 < 82`), with `REG_NOTES`,
  // explicit `call_fusage`, virtual regs, `argp`, and dead unreferenced `pointer_regnos`.
  RtlControlFlowGraph assign_parms_a;
  assign_parms_a.pass = RtlPassKind::kRtl;
  assign_parms_a.rpo_blocks.resize(1);
  assign_parms_a.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 73) (mem:SI (reg:SI 68 virtual-incoming-args)))");
  assign_parms_a.rpo_blocks[0].AddPatternOnly("(set (reg:SI 74) (reg:SI 0 argp))");
  assign_parms_a.rpo_blocks[0].AddPatternOnly(
      "(set (reg:HI 72) (subreg:HI (reg:SI 73) 0)) "
      "(expr_list:REG_EQUAL (subreg:HI (reg:SI 73) 0) (nil))");
  RtlInsn call_a;
  call_a.canonical_pattern =
      "(parallel[ (call (mem:SI (symbol_ref:SI (\"sink\"))) (const_int 16)) "
      "(clobber (reg:SI 31 ra)) ] )";
  call_a.has_explicit_call_fusage = true;
  call_a.call_fusage = {
      RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4)),
      RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 74)),
  };
  assign_parms_a.rpo_blocks[0].AddInsn(std::move(call_a));
  assign_parms_a.sideband.pointer_regnos = {68, 74, 999};  // 999 is dead/unreferenced.

  RtlControlFlowGraph assign_parms_b =
      ApplyUserPseudoMapForTest(assign_parms_a, {{72, 80}, {73, 81}, {74, 82}});
  assign_parms_b.sideband.pointer_regnos = {68, 82};  // No dead 999 entry.
  const RtlCfgPassComparison p3_cmp = assign_parms_a.CompareAgainstAlphaEquivalent(assign_parms_b);
  EXPECT_TRUE(p3_cmp.MatchesExactly()) << p3_cmp.mismatch_detail;
  EXPECT_TRUE(assign_parms_b.CompareAgainstAlphaEquivalent(assign_parms_a).MatchesExactly());
}

TEST(RtlCfgTest, AlphaEquivRejectsAliasingSplittingSwapsAndNonMonotonicOrder) {
  // Base CFG with distinct pseudos 72, 73, 74, 75, 76.
  RtlControlFlowGraph base;
  base.pass = RtlPassKind::kRtl;
  base.rpo_blocks.resize(1);
  base.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
  base.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (reg:SI 5 a1))");
  base.rpo_blocks[0].AddPatternOnly("(set (reg:SI 75) (plus:SI (reg:SI 72) (const_int 1)))");
  base.rpo_blocks[0].AddPatternOnly("(set (reg:SI 74) (mult:SI (reg:SI 75) (reg:SI 73)))");
  base.rpo_blocks[0].AddPatternOnly("(set (reg:SI 76) (minus:SI (reg:SI 74) (reg:SI 72)))");
  base.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 76))");

  // N1: Aliasing collapse (`72, 73 -> 72, 72`) MUST reject.
  const RtlControlFlowGraph aliased = ApplyUserPseudoMapForTest(base, {{73, 72}});
  EXPECT_FALSE(aliased.CompareAgainstAlphaEquivalent(base).MatchesExactly());

  // N2: Splitting (`72` reused in insn 4 replaced by fresh `79`) MUST reject.
  RtlControlFlowGraph split = base;
  split.rpo_blocks[0].instructions[4] = "(set (reg:SI 76) (minus:SI (reg:SI 74) (reg:SI 79)))";
  split.rpo_blocks[0].SyncRtlInsnsFromInstructions();
  EXPECT_FALSE(split.CompareAgainstAlphaEquivalent(base).MatchesExactly());

  // N3: Swapped reuse (`(minus 74 72)` -> `(minus 72 74)`) MUST reject.
  RtlControlFlowGraph swapped_use = base;
  swapped_use.rpo_blocks[0].instructions[4] =
      "(set (reg:SI 76) (minus:SI (reg:SI 72) (reg:SI 74)))";
  swapped_use.rpo_blocks[0].SyncRtlInsnsFromInstructions();
  EXPECT_FALSE(swapped_use.CompareAgainstAlphaEquivalent(base).MatchesExactly());

  // N9: Stages 0..12 verbatim `CompareAgainst` MUST remain strict and reject P1 shifts!
  const RtlControlFlowGraph shifted =
      ApplyUserPseudoMapForTest(base, {{72, 80}, {73, 81}, {74, 82}, {75, 83}, {76, 84}});
  EXPECT_TRUE(shifted.CompareAgainstAlphaEquivalent(base).MatchesExactly());
  EXPECT_FALSE(shifted.CompareAgainst(base).MatchesExactly());

  // N10: Non-monotonic permutation (`75 <-> 76`, where `75 < 76` yet `sigma(75)=76 > 75=sigma(76)`)
  // MUST be rejected by strictly monotonic order-preserving alpha-equivalence!
  const RtlControlFlowGraph non_monotonic = ApplyUserPseudoMapForTest(base, {{75, 76}, {76, 75}});
  const RtlCfgPassComparison n10_cmp = non_monotonic.CompareAgainstAlphaEquivalent(base);
  EXPECT_FALSE(n10_cmp.MatchesExactly());
  EXPECT_FALSE(n10_cmp.instructions_match);
}

TEST(RtlCfgTest, AlphaEquivRejectsHardVirtualModeFlagNotePointerAndTopologyDiffs) {
  RtlControlFlowGraph base;
  base.pass = RtlPassKind::kRtl;
  base.rpo_blocks.resize(2);
  base.rpo_blocks[0].AddLoopNote(RtlLoopNoteKind::kLoopBeg);
  base.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
  base.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 73) (mem/v:SI (plus:SI (reg:SI 68 virtual-incoming-args) (const_int 4)))) "
      "(expr_list:REG_EQUAL (const_int 7) (nil))");
  base.rpo_blocks[0].AddPatternOnly("(set (reg:SI 74) (reg:SI 0 argp))");
  RtlInsn call_insn;
  call_insn.canonical_pattern =
      "(parallel[ (call (mem:SI (symbol_ref:SI (\"fn\"))) (const_int 16)) "
      "(clobber (reg:SI 31 ra)) ] )";
  call_insn.has_explicit_call_fusage = true;
  call_insn.call_fusage = {RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4))};
  base.rpo_blocks[0].AddInsn(std::move(call_insn));
  base.rpo_blocks[0].AddPatternOnly("(set (pc) (label_ref L0))");
  base.rpo_blocks[0].has_trailing_barrier = true;
  base.rpo_blocks[0].successors = {1};
  base.rpo_blocks[0].addr_vec_targets = {1};

  base.rpo_blocks[1].has_label = true;
  base.rpo_blocks[1].AddLoopNote(RtlLoopNoteKind::kLoopEnd);
  base.rpo_blocks[1].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 73))");
  base.sideband.pointer_regnos = {68, 72};

  // N4: Hard register differences (`a0` vs `a1`, `argp` vs `zero`) MUST reject.
  {
    RtlControlFlowGraph bad = base;
    bad.rpo_blocks[0].instructions[1] = "(set (reg:SI 72) (reg:SI 5 a1))";
    bad.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    EXPECT_FALSE(bad.CompareAgainstAlphaEquivalent(base).MatchesExactly());
  }
  {
    RtlControlFlowGraph bad = base;
    bad.rpo_blocks[0].instructions[3] = "(set (reg:SI 74) (reg:SI 0 zero))";
    bad.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    EXPECT_FALSE(bad.CompareAgainstAlphaEquivalent(base).MatchesExactly());
  }

  // N5: Virtual register differences (`68` vs `69`, `68` vs user pseudo `72`) MUST reject.
  {
    RtlControlFlowGraph bad = base;
    bad.rpo_blocks[0].instructions[2] =
        "(set (reg:SI 73) (mem/v:SI (plus:SI (reg:SI 69 virtual-stack-vars) (const_int 4)))) "
        "(expr_list:REG_EQUAL (const_int 7) (nil))";
    bad.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    EXPECT_FALSE(bad.CompareAgainstAlphaEquivalent(base).MatchesExactly());
  }
  {
    RtlControlFlowGraph bad = base;
    bad.rpo_blocks[0].instructions[2] =
        "(set (reg:SI 73) (mem/v:SI (plus:SI (reg:SI 72) (const_int 4)))) "
        "(expr_list:REG_EQUAL (const_int 7) (nil))";
    bad.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    EXPECT_FALSE(bad.CompareAgainstAlphaEquivalent(base).MatchesExactly());
  }

  // N6: Mode, `/v` flag, `REG_NOTE` kind, loop note, and `call_fusage` diffs MUST reject.
  {
    RtlControlFlowGraph bad_mode = base;
    bad_mode.rpo_blocks[0].instructions[1] = "(set (reg:HI 72) (reg:SI 4 a0))";
    bad_mode.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    EXPECT_FALSE(bad_mode.CompareAgainstAlphaEquivalent(base).MatchesExactly());

    RtlControlFlowGraph bad_flag = base;
    bad_flag.rpo_blocks[0].instructions[2] =
        "(set (reg:SI 73) (mem:SI (plus:SI (reg:SI 68 virtual-incoming-args) (const_int 4)))) "
        "(expr_list:REG_EQUAL (const_int 7) (nil))";
    bad_flag.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    EXPECT_FALSE(bad_flag.CompareAgainstAlphaEquivalent(base).MatchesExactly());

    RtlControlFlowGraph bad_note = base;
    bad_note.rpo_blocks[0].instructions[2] =
        "(set (reg:SI 73) (mem/v:SI (plus:SI (reg:SI 68 virtual-incoming-args) (const_int 4)))) "
        "(expr_list:REG_EQUIV (const_int 7) (nil))";
    bad_note.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    EXPECT_FALSE(bad_note.CompareAgainstAlphaEquivalent(base).MatchesExactly());

    RtlControlFlowGraph bad_loop = base;
    bad_loop.rpo_blocks[0].rtl_insns[0].loop_note_kind = RtlLoopNoteKind::kLoopCont;
    EXPECT_FALSE(bad_loop.CompareAgainstAlphaEquivalent(base).MatchesExactly());

    RtlControlFlowGraph bad_fusage = base;
    bad_fusage.rpo_blocks[0].rtl_insns[4].call_fusage = {
        RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 5))};
    EXPECT_FALSE(bad_fusage.CompareAgainstAlphaEquivalent(base).MatchesExactly());
  }

  // N7: `pointer_regnos` mismatch (referenced user pseudo or virtual reg) MUST reject.
  {
    RtlControlFlowGraph bad_user_ptr =
        ApplyUserPseudoMapForTest(base, {{72, 80}, {73, 81}, {74, 82}});
    bad_user_ptr.sideband.pointer_regnos = {68, 81};  // 81 corresponds to 73, not 72!
    const RtlCfgPassComparison cmp = bad_user_ptr.CompareAgainstAlphaEquivalent(base);
    EXPECT_FALSE(cmp.MatchesExactly());
    EXPECT_FALSE(cmp.pointer_regnos_match);

    RtlControlFlowGraph bad_virt_ptr = base;
    bad_virt_ptr.sideband.pointer_regnos = {69, 72};  // Virtual reg 68 != 69!
    EXPECT_FALSE(bad_virt_ptr.CompareAgainstAlphaEquivalent(base).MatchesExactly());
  }

  // N8: `has_label`, `has_trailing_barrier`, `addr_vec_targets`, and `(label_ref L<k>)` diffs.
  {
    RtlControlFlowGraph bad_label = base;
    bad_label.rpo_blocks[1].has_label = false;
    EXPECT_FALSE(bad_label.CompareAgainstAlphaEquivalent(base).MatchesExactly());

    RtlControlFlowGraph bad_barrier = base;
    bad_barrier.rpo_blocks[0].has_trailing_barrier = false;
    EXPECT_FALSE(bad_barrier.CompareAgainstAlphaEquivalent(base).MatchesExactly());

    RtlControlFlowGraph bad_addr_vec = base;
    bad_addr_vec.rpo_blocks[0].addr_vec_targets = {0, 1};
    EXPECT_FALSE(bad_addr_vec.CompareAgainstAlphaEquivalent(base).MatchesExactly());

    RtlControlFlowGraph bad_label_ref = base;
    bad_label_ref.rpo_blocks[0].instructions[5] = "(set (pc) (label_ref L1))";
    bad_label_ref.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    EXPECT_FALSE(bad_label_ref.CompareAgainstAlphaEquivalent(base).MatchesExactly());
  }

  // Unparseable instruction fallback enforces strict verbatim string equality.
  {
    RtlControlFlowGraph raw_a;
    raw_a.rpo_blocks.resize(1);
    raw_a.rpo_blocks[0].AddPatternOnly("(unparseable raw ((token 72");
    RtlControlFlowGraph raw_b = raw_a;
    EXPECT_TRUE(raw_a.CompareAgainstAlphaEquivalent(raw_b).MatchesExactly());
    raw_b.rpo_blocks[0].instructions[0] = "(unparseable raw ((token 73";
    EXPECT_FALSE(raw_a.CompareAgainstAlphaEquivalent(raw_b).MatchesExactly());
  }
}

TEST(RtlCfgTest, AlphaEquivF4FixedSeedFuzzEquivalenceAxiomsAndAdversarialMutations) {
  std::mt19937_64 rng(0x53A1FA00ULL);
  constexpr int kNumIterations = 250;

  for (int iter = 0; iter < kNumIterations; ++iter) {
    const int num_pseudos = 4 + static_cast<int>(rng() % 6);  // 4..9 distinct user pseudos.
    std::vector<int> pseudos;
    pseudos.reserve(num_pseudos);
    int cur = kMipsFirstUserPseudoRegister + static_cast<int>(rng() % 5);
    for (int i = 0; i < num_pseudos; ++i) {
      pseudos.push_back(cur);
      cur += 1 + static_cast<int>(rng() % 6);
    }

    // Build a multi-block `.00.rtl` CFG where every pseudo has a unique defining constant
    // (preventing accidental syntactic automorphisms) and >= 2 occurrences across blocks,
    // `REG_NOTES`, and `call_fusage`.
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kRtl;
    cfg.rpo_blocks.resize(3);
    cfg.rpo_blocks[0].AddLoopNote(RtlLoopNoteKind::kLoopBeg);
    for (int i = 0; i < num_pseudos; ++i) {
      const int hard_src = (i % 2 == 0) ? 4 : 5;
      cfg.rpo_blocks[0].AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d %s) (const_int %d)))", pseudos[i],
                          hard_src, hard_src == 4 ? "a0" : "a1", 100 + i));
    }
    const int vreg_idx = static_cast<int>(rng() % 4);
    const int vreg_num = kMipsFirstVirtualRegister + vreg_idx;
    static constexpr const char* kVregNames[4] = {
        "virtual-incoming-args",
        "virtual-stack-vars",
        "virtual-stack-dynamic",
        "virtual-outgoing-args",
    };
    cfg.rpo_blocks[0].AddPatternOnly(
        absl::StrFormat("(set (reg:SI %d) (mem/v:SI (plus:SI (reg:SI %d %s) (const_int 8)))) "
                        "(expr_list:REG_EQUAL (plus:SI (reg:SI %d) (const_int %d)) (nil))",
                        pseudos[0], vreg_num, kVregNames[vreg_idx], pseudos[1], 7 + (iter % 13)));
    cfg.rpo_blocks[0].AddPatternOnly(
        absl::StrFormat("(set (pc) (if_then_else (lt:SI (reg:SI %d) (reg:SI %d)) "
                        "(label_ref L0) (pc)))",
                        pseudos[0], pseudos[num_pseudos - 1]));
    cfg.rpo_blocks[0].successors = {1, 2};
    cfg.rpo_blocks[0].addr_vec_targets = {1, 2};

    cfg.rpo_blocks[1].has_label = true;
    for (int i = 1; i < num_pseudos; ++i) {
      cfg.rpo_blocks[1].AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (minus:SI (reg:SI %d) (reg:SI %d)))", pseudos[i],
                          pseudos[i - 1], pseudos[i]));
    }
    RtlInsn call_insn;
    call_insn.canonical_pattern =
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"fuzz_callee\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )";
    call_insn.has_explicit_call_fusage = true;
    call_insn.call_fusage = {
        RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4)),
        RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, pseudos[num_pseudos - 1])),
    };
    cfg.rpo_blocks[1].AddInsn(std::move(call_insn));
    cfg.rpo_blocks[1].AddPatternOnly("(set (pc) (label_ref L1))");
    cfg.rpo_blocks[1].has_trailing_barrier = true;
    cfg.rpo_blocks[1].successors = {2};

    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].AddLoopNote(RtlLoopNoteKind::kLoopEnd);
    cfg.rpo_blocks[2].AddPatternOnly(absl::StrFormat(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI %d) (reg:SI 0 argp)))", pseudos[num_pseudos - 1]));

    cfg.sideband.pointer_regnos.push_back(vreg_num);
    for (int i = 0; i < num_pseudos; ++i) {
      if ((rng() & 1u) != 0 || i == 0) {
        cfg.sideband.pointer_regnos.push_back(pseudos[i]);
      }
    }

    // 1. Reflexivity.
    ASSERT_TRUE(cfg.CompareAgainstAlphaEquivalent(cfg).MatchesExactly()) << "iter=" << iter;

    // 2. Strictly increasing bijections (with arbitrary gaps) satisfy invariance, symmetry,
    //    and transitivity, while verbatim `CompareAgainst` rejects non-identity shifts.
    auto make_strictly_increasing_map = [&](int min_shift) {
      absl::btree_map<int, int> m;
      int dst = kMipsFirstUserPseudoRegister + min_shift + static_cast<int>(rng() % 20);
      for (int p : pseudos) {
        if (dst == p) {
          dst += 1;
        }
        m.emplace(p, dst);
        dst += 1 + static_cast<int>(rng() % 11);
      }
      return m;
    };
    const absl::btree_map<int, int> tau1 = make_strictly_increasing_map(1);
    const absl::btree_map<int, int> tau2 = make_strictly_increasing_map(50);
    RtlControlFlowGraph g1 = ApplyUserPseudoMapForTest(cfg, tau1);
    g1.sideband.pointer_regnos.push_back(900 + iter);  // Dead unreferenced entry ignored.
    const RtlControlFlowGraph g2 = ApplyUserPseudoMapForTest(cfg, tau2);

    ASSERT_TRUE(g1.CompareAgainstAlphaEquivalent(cfg).MatchesExactly()) << "iter=" << iter;
    ASSERT_TRUE(cfg.CompareAgainstAlphaEquivalent(g1).MatchesExactly()) << "iter=" << iter;
    ASSERT_TRUE(g2.CompareAgainstAlphaEquivalent(g1).MatchesExactly()) << "iter=" << iter;
    ASSERT_TRUE(g2.CompareAgainstAlphaEquivalent(cfg).MatchesExactly()) << "iter=" << iter;
    ASSERT_FALSE(g1.CompareAgainst(cfg).MatchesExactly()) << "iter=" << iter;

    // 3a. Adversarial: random non-monotonic transposition of two distinct referenced pseudos.
    const int idx_a = static_cast<int>(rng() % (num_pseudos - 1));
    const int idx_b = idx_a + 1 + static_cast<int>(rng() % (num_pseudos - idx_a - 1));
    const RtlControlFlowGraph transposed = ApplyUserPseudoMapForTest(
        cfg, {{pseudos[idx_a], pseudos[idx_b]}, {pseudos[idx_b], pseudos[idx_a]}});
    ASSERT_FALSE(transposed.CompareAgainstAlphaEquivalent(cfg).MatchesExactly()) << "iter=" << iter;

    // 3b. Adversarial: aliasing collapse (`p_b -> p_a`).
    const RtlControlFlowGraph collapsed =
        ApplyUserPseudoMapForTest(cfg, {{pseudos[idx_b], pseudos[idx_a]}});
    ASSERT_FALSE(collapsed.CompareAgainstAlphaEquivalent(cfg).MatchesExactly()) << "iter=" << iter;

    // 3c. Adversarial: split a single occurrence of `pseudos[0]` into fresh `999`.
    {
      RtlControlFlowGraph split_cfg = cfg;
      const size_t branch_idx = split_cfg.rpo_blocks[0].instructions.size() - 1;
      auto parsed = ParsePatternAndNotes(split_cfg.rpo_blocks[0].instructions[branch_idx]);
      ASSERT_TRUE(parsed.ok());
      parsed->ReplaceRegNo(pseudos[0], 999);
      split_cfg.rpo_blocks[0].instructions[branch_idx] =
          CanonicalizeRtlPattern(parsed->ToGccPrintRtlString());
      split_cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
      ASSERT_FALSE(split_cfg.CompareAgainstAlphaEquivalent(cfg).MatchesExactly())
          << "iter=" << iter;
    }

    // 3d. Adversarial: single-site operand swap in branch condition.
    {
      RtlControlFlowGraph swap_site = cfg;
      const size_t branch_idx = swap_site.rpo_blocks[0].instructions.size() - 1;
      swap_site.rpo_blocks[0].instructions[branch_idx] = absl::StrFormat(
          "(set (pc) (if_then_else (lt:SI (reg:SI %d) (reg:SI %d)) "
          "(label_ref L0) (pc)))",
          pseudos[num_pseudos - 1], pseudos[0]);
      swap_site.rpo_blocks[0].SyncRtlInsnsFromInstructions();
      ASSERT_FALSE(swap_site.CompareAgainstAlphaEquivalent(cfg).MatchesExactly())
          << "iter=" << iter;
    }

    // 3e. Adversarial: hard register perturbation (`a0` -> `a2`) and virtual reg perturbation.
    {
      RtlControlFlowGraph hard_mut = cfg;
      hard_mut.rpo_blocks[0].instructions[1] =
          absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI 6 a2) (const_int 100)))", pseudos[0]);
      hard_mut.rpo_blocks[0].SyncRtlInsnsFromInstructions();
      ASSERT_FALSE(hard_mut.CompareAgainstAlphaEquivalent(cfg).MatchesExactly()) << "iter=" << iter;

      RtlControlFlowGraph virt_mut = cfg;
      const int other_vreg_idx = (vreg_idx + 1) % 4;
      const size_t mem_idx = 1 + num_pseudos;
      virt_mut.rpo_blocks[0].instructions[mem_idx] = absl::StrFormat(
          "(set (reg:SI %d) (mem/v:SI (plus:SI (reg:SI %d %s) (const_int 8)))) "
          "(expr_list:REG_EQUAL (plus:SI (reg:SI %d) (const_int %d)) (nil))",
          pseudos[0], kMipsFirstVirtualRegister + other_vreg_idx, kVregNames[other_vreg_idx],
          pseudos[1], 7 + (iter % 13));
      virt_mut.rpo_blocks[0].SyncRtlInsnsFromInstructions();
      ASSERT_FALSE(virt_mut.CompareAgainstAlphaEquivalent(cfg).MatchesExactly()) << "iter=" << iter;
    }

    // 3f. Adversarial: mode flip, `/v` flag flip, `REG_NOTE` kind flip, `call_fusage` flip,
    //     and referenced `pointer_regnos` membership flip.
    {
      RtlControlFlowGraph mode_mut = cfg;
      mode_mut.rpo_blocks[0].instructions[1] =
          absl::StrFormat("(set (reg:HI %d) (plus:SI (reg:SI 4 a0) (const_int 100)))", pseudos[0]);
      mode_mut.rpo_blocks[0].SyncRtlInsnsFromInstructions();
      ASSERT_FALSE(mode_mut.CompareAgainstAlphaEquivalent(cfg).MatchesExactly()) << "iter=" << iter;

      RtlControlFlowGraph flag_mut = cfg;
      const size_t mem_idx = 1 + num_pseudos;
      flag_mut.rpo_blocks[0].instructions[mem_idx] = absl::StrFormat(
          "(set (reg:SI %d) (mem:SI (plus:SI (reg:SI %d %s) (const_int 8)))) "
          "(expr_list:REG_EQUAL (plus:SI (reg:SI %d) (const_int %d)) (nil))",
          pseudos[0], vreg_num, kVregNames[vreg_idx], pseudos[1], 7 + (iter % 13));
      flag_mut.rpo_blocks[0].SyncRtlInsnsFromInstructions();
      ASSERT_FALSE(flag_mut.CompareAgainstAlphaEquivalent(cfg).MatchesExactly()) << "iter=" << iter;

      RtlControlFlowGraph note_mut = cfg;
      note_mut.rpo_blocks[0].instructions[mem_idx] = absl::StrFormat(
          "(set (reg:SI %d) (mem/v:SI (plus:SI (reg:SI %d %s) (const_int 8)))) "
          "(expr_list:REG_EQUIV (plus:SI (reg:SI %d) (const_int %d)) (nil))",
          pseudos[0], vreg_num, kVregNames[vreg_idx], pseudos[1], 7 + (iter % 13));
      note_mut.rpo_blocks[0].SyncRtlInsnsFromInstructions();
      ASSERT_FALSE(note_mut.CompareAgainstAlphaEquivalent(cfg).MatchesExactly()) << "iter=" << iter;

      RtlControlFlowGraph fusage_mut = cfg;
      const size_t call_idx = num_pseudos - 1;
      fusage_mut.rpo_blocks[1].rtl_insns[call_idx].call_fusage.back() =
          RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, pseudos[0]));
      ASSERT_FALSE(fusage_mut.CompareAgainstAlphaEquivalent(cfg).MatchesExactly())
          << "iter=" << iter;

      RtlControlFlowGraph ptr_mut = cfg;
      ptr_mut.sideband.pointer_regnos.erase(
          std::remove(ptr_mut.sideband.pointer_regnos.begin(),
                      ptr_mut.sideband.pointer_regnos.end(), pseudos[0]),
          ptr_mut.sideband.pointer_regnos.end());
      ASSERT_FALSE(ptr_mut.CompareAgainstAlphaEquivalent(cfg).MatchesExactly()) << "iter=" << iter;
    }
  }
}

}  // namespace
}  // namespace rom_nom_nom
