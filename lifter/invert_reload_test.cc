#include "lifter/invert_reload.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "core/round_trip_test_cases.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "gcc_harness/function_hooks.h"
#include "gcc_harness/gcc_context.h"
#include "gcc_harness/right_inverse_verifier.h"
#include "gcc_harness/shared_corpus_trace_loader.h"
#include "gcc_harness/subfunction_inverse_provider.h"
#include "gtest/gtest.h"
#include "lifter/cumulative_lift_chain.h"
#include "lifter/invert_alter_reg.h"
#include "lifter/pass00_final_and_gas.h"
#include "lifter/pass01_dbr_schedule.h"
#include "lifter/pass02_jump2_cross_jump.h"
#include "lifter/pass03_sched2_post_reload.h"

namespace rom_nom_nom::lifter {
namespace {

using ::rom_nom_nom::gcc_harness::FunctionCompilationTrace;
using ::rom_nom_nom::gcc_harness::FunctionHooks;
using ::rom_nom_nom::gcc_harness::GccContext;
using ::rom_nom_nom::gcc_harness::RightInverseResult;
using ::rom_nom_nom::gcc_harness::RightInverseVerifier;
using ::rom_nom_nom::gcc_harness::SubfunctionBoundarySnapshot;
using ::rom_nom_nom::gcc_harness::SubfunctionId;
using ::rom_nom_nom::gcc_harness::SubfunctionInverseProvider;

class ReloadOnlyInverseProvider : public SubfunctionInverseProvider {
 public:
  RtlControlFlowGraph InvertReload(const RtlControlFlowGraph& reload_cfg) const override {
    absl::StatusOr<RtlControlFlowGraph> res = ::rom_nom_nom::lifter::InvertReload(reload_cfg);
    return res.ok() ? *res : RtlControlFlowGraph{};
  }
  RtlControlFlowGraph InvertReload(const RtlControlFlowGraph& reload_cfg,
                                   const CompilationProfile& profile) const override {
    absl::StatusOr<RtlControlFlowGraph> res =
        ::rom_nom_nom::lifter::InvertReload(reload_cfg, profile);
    return res.ok() ? *res : RtlControlFlowGraph{};
  }
};

class CorruptedReloadInverseProvider : public SubfunctionInverseProvider {
 public:
  RtlControlFlowGraph InvertReload(const RtlControlFlowGraph& reload_cfg) const override {
    RtlControlFlowGraph corrupted = reload_cfg;
    if (!corrupted.rpo_blocks.empty()) {
      corrupted.rpo_blocks[0].instructions.clear();
      corrupted.rpo_blocks[0].instructions.push_back("(set (reg:SI 2 $2) (const_int 999999))");
      corrupted.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    }
    return corrupted;
  }
};

CompilationProfile EffectiveStage0Profile(const Stage0FunctionInput& input_x) {
  CompilationProfile effective_profile = input_x.profile;
  if (input_x.base_vram != 0 && input_x.relocations.empty()) {
    for (const auto& [vram, sym] : input_x.vram_to_symbol) {
      if (sym.empty()) {
        continue;
      }
      const auto sz_it = input_x.vram_to_symbol_size.find(vram);
      if (sz_it != input_x.vram_to_symbol_size.end() && sz_it->second > 0) {
        effective_profile.gp_symbol_sizes.try_emplace(sym, sz_it->second);
      }
    }
  }
  return effective_profile;
}

bool HasRawSpMemAboveOutgoingArgs(const RtlControlFlowGraph& cfg) {
  const int64_t out_args = std::max(0, cfg.sideband.outgoing_args_size);
  bool found_bad = false;
  for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
    for (const std::string& insn_s : blk.instructions) {
      absl::StatusOr<RtlPatternAndNotes> pn = ParsePatternAndNotes(insn_s);
      if (!pn.ok()) {
        continue;
      }
      pn->pattern.Visit([&](const RtlExpr& node) {
        if (!node.IsMem() || node.children.empty()) {
          return;
        }
        const RtlExpr& addr = node.children[0];
        if (addr.op == RtlOp::kReg && !addr.IsArgPointerReg() && addr.RegNo() == 29 &&
            out_args == 0 &&
            (cfg.sideband.frame_size_bytes > 0 || !cfg.sideband.saved_gpr_regnos.empty())) {
          found_bad = true;
        } else if (addr.op == RtlOp::kPlus && addr.children.size() == 2 &&
                   addr.children[0].op == RtlOp::kReg && !addr.children[0].IsArgPointerReg() &&
                   addr.children[0].RegNo() == 29 && addr.children[1].IsConstInt() &&
                   addr.children[1].int_val >= out_args) {
          found_bad = true;
        }
      });
    }
  }
  return found_bad;
}

std::string CompareStage0ReplayResult(const Stage0FunctionInput& expected,
                                      const Stage0FunctionInput& actual,
                                      const std::string& combined_asm) {
  if (actual.machine_words != expected.machine_words) {
    std::string word_diffs;
    const size_t min_len = std::min(actual.machine_words.size(), expected.machine_words.size());
    for (size_t i = 0; i < min_len; ++i) {
      if (actual.machine_words[i] != expected.machine_words[i]) {
        absl::StrAppendFormat(&word_diffs, "  word[%zu]: got 0x%08x != expected 0x%08x\n", i,
                              actual.machine_words[i], expected.machine_words[i]);
      }
    }
    return absl::StrFormat(
        "Machine words mismatch: got %zu words != expected %zu words\n%sasm:\n%s",
        actual.machine_words.size(), expected.machine_words.size(), word_diffs, combined_asm);
  }
  if (expected.base_vram != 0 && expected.relocations.empty()) {
    return "";
  }
  if (actual.jump_tables.size() != expected.jump_tables.size()) {
    return absl::StrFormat("Jump-table count got %zu != expected %zu\nasm:\n%s",
                           actual.jump_tables.size(), expected.jump_tables.size(), combined_asm);
  }
  for (size_t i = 0; i < expected.jump_tables.size(); ++i) {
    if (actual.jump_tables[i].target_word_indices != expected.jump_tables[i].target_word_indices) {
      return absl::StrFormat("Jump table %zu target_word_indices mismatch\nasm:\n%s", i,
                             combined_asm);
    }
  }
  if (actual.constant_pool.size() != expected.constant_pool.size()) {
    return absl::StrFormat("Constant-pool count got %zu != expected %zu\nasm:\n%s",
                           actual.constant_pool.size(), expected.constant_pool.size(),
                           combined_asm);
  }
  if (actual.relocations.size() != expected.relocations.size()) {
    return absl::StrFormat("Relocation count got %zu != expected %zu\nasm:\n%s",
                           actual.relocations.size(), expected.relocations.size(), combined_asm);
  }
  absl::flat_hash_map<std::string, size_t> expected_jt_by_label;
  for (size_t i = 0; i < expected.jump_tables.size(); ++i) {
    expected_jt_by_label[expected.jump_tables[i].label_name] = i;
  }
  absl::flat_hash_map<std::string, size_t> actual_jt_by_label;
  for (size_t i = 0; i < actual.jump_tables.size(); ++i) {
    actual_jt_by_label[actual.jump_tables[i].label_name] = i;
  }
  absl::flat_hash_map<std::string, const Stage0ConstantPoolEntry*> expected_cp_by_label;
  for (const auto& cp : expected.constant_pool) {
    expected_cp_by_label[cp.label_name] = &cp;
  }
  absl::flat_hash_map<std::string, const Stage0ConstantPoolEntry*> actual_cp_by_label;
  for (const auto& cp : actual.constant_pool) {
    actual_cp_by_label[cp.label_name] = &cp;
  }
  for (size_t i = 0; i < expected.relocations.size(); ++i) {
    const Stage0Relocation& exp_r = expected.relocations[i];
    const Stage0Relocation& act_r = actual.relocations[i];
    if (act_r.word_index != exp_r.word_index || act_r.kind != exp_r.kind ||
        act_r.addend != exp_r.addend) {
      return absl::StrFormat(
          "Relocation %zu mismatch: actual(word=%zu, kind=%d, sym=%s, add=%d) != "
          "expected(word=%zu, kind=%d, sym=%s, add=%d)\nasm:\n%s",
          i, act_r.word_index, static_cast<int>(act_r.kind), act_r.symbol_name,
          static_cast<int>(act_r.addend), exp_r.word_index, static_cast<int>(exp_r.kind),
          exp_r.symbol_name, static_cast<int>(exp_r.addend), combined_asm);
    }
    if (auto exp_jt = expected_jt_by_label.find(exp_r.symbol_name);
        exp_jt != expected_jt_by_label.end()) {
      auto act_jt = actual_jt_by_label.find(act_r.symbol_name);
      if (act_jt == actual_jt_by_label.end() ||
          actual.jump_tables[act_jt->second].target_word_indices !=
              expected.jump_tables[exp_jt->second].target_word_indices) {
        return absl::StrFormat("Relocation %zu jump-table target mismatch\nasm:\n%s", i,
                               combined_asm);
      }
    } else if (auto exp_cp = expected_cp_by_label.find(exp_r.symbol_name);
               exp_cp != expected_cp_by_label.end()) {
      auto act_cp = actual_cp_by_label.find(act_r.symbol_name);
      if (act_cp == actual_cp_by_label.end() ||
          act_cp->second->byte_size != exp_cp->second->byte_size ||
          act_cp->second->words != exp_cp->second->words) {
        return absl::StrFormat("Relocation %zu constant-pool mismatch\nasm:\n%s", i, combined_asm);
      }
    } else if (act_r.symbol_name != exp_r.symbol_name) {
      return absl::StrFormat("Relocation %zu symbol mismatch: got '%s' != expected '%s'\nasm:\n%s",
                             i, act_r.symbol_name, exp_r.symbol_name, combined_asm);
    }
  }
  return "";
}

class InvertReloadTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    ctx = new GccContext();
    hooks = new FunctionHooks(ctx);
  }

  static void TearDownTestSuite() {
    delete hooks;
    hooks = nullptr;
    delete ctx;
    ctx = nullptr;
  }

  static GccContext* ctx;
  static FunctionHooks* hooks;
};

GccContext* InvertReloadTest::ctx = nullptr;
FunctionHooks* InvertReloadTest::hooks = nullptr;

// Positive synthetic test 1: Frame-pointer elimination reversal (`$sp` -> `$fp`).
TEST_F(InvertReloadTest, ReversesFramePointerEliminationInStackAccesses) {
  RtlControlFlowGraph reload_cfg;
  reload_cfg.pass = RtlPassKind::kGreg;
  reload_cfg.sideband.frame_pointer_needed = false;
  reload_cfg.sideband.frame_size_bytes = 24;
  reload_cfg.sideband.max_regno = 74;
  reload_cfg.sideband.reg_renumber[72] = 4;
  reload_cfg.sideband.reg_renumber[73] = 3;

  RtlBasicBlock bb0;
  bb0.id = 0;
  bb0.instructions = {
      "(set (reg:SI 72) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 72)) "
      "(expr_list:REG_DEAD (reg:SI 72) (nil))",
      "(set (reg:SI 73) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))",
      "(set (reg/i:SI 2 v0) (reg:SI 73)) (expr_list:REG_DEAD (reg:SI 73) (nil))",
      "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))",
  };
  bb0.SyncRtlInsnsFromInstructions();
  reload_cfg.rpo_blocks.push_back(bb0);

  absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(reload_cfg);
  ASSERT_TRUE(lifted.ok()) << lifted.status();
  ASSERT_EQ(lifted->rpo_blocks.size(), 1u);
  EXPECT_EQ(lifted->rpo_blocks[0].instructions[1],
            "(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 16))) (reg:SI 72)) "
            "(expr_list:REG_DEAD (reg:SI 72) (nil))");
  EXPECT_EQ(lifted->rpo_blocks[0].instructions[2],
            "(set (reg:SI 73) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 16))))");

  ReloadOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);
  RightInverseResult vres = verifier.VerifyReloadRightInverse(reload_cfg);
  EXPECT_TRUE(vres.matches) << vres.diff_detail;
}

// Positive synthetic test 2: Preserves `$fp` when `frame_pointer_needed` is true.
TEST_F(InvertReloadTest, PreservesFramePointerWhenFramePointerNeeded) {
  RtlControlFlowGraph reload_cfg;
  reload_cfg.pass = RtlPassKind::kGreg;
  reload_cfg.sideband.frame_pointer_needed = true;
  reload_cfg.sideband.frame_size_bytes = 16;
  reload_cfg.sideband.max_regno = 74;
  reload_cfg.sideband.reg_renumber[72] = 4;
  reload_cfg.sideband.reg_renumber[73] = 3;

  RtlBasicBlock bb0;
  bb0.id = 0;
  bb0.instructions = {
      "(set (reg:SI 72) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
      "(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (reg:SI 72)))",
      "(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 8))) (reg:SI 72)) "
      "(expr_list:REG_DEAD (reg:SI 72) (nil))",
      "(set (reg:SI 73) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 8))))",
      "(set (reg/i:SI 2 v0) (reg:SI 73)) (expr_list:REG_DEAD (reg:SI 73) (nil))",
      "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))",
  };
  bb0.SyncRtlInsnsFromInstructions();
  reload_cfg.rpo_blocks.push_back(bb0);

  absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(reload_cfg);
  ASSERT_TRUE(lifted.ok()) << lifted.status();
  EXPECT_EQ(lifted->rpo_blocks[0].instructions[2],
            "(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 8))) (reg:SI 72)) "
            "(expr_list:REG_DEAD (reg:SI 72) (nil))");

  ReloadOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);
  RightInverseResult vres = verifier.VerifyReloadRightInverse(reload_cfg);
  EXPECT_TRUE(vres.matches) << vres.diff_detail;
}

// Positive synthetic test 3: Exact 3-Region MIPS Stack Address Un-Elimination
// (`[0, outgoing_args_size)` -> `$sp`, `[outgoing_args_size, post_reload_tsize)` -> `$fp`,
// `[post_reload_tsize, ...)` -> `(reg:SI 0 argp)`) for BOTH `!frame_pointer_needed`
// and `frame_pointer_needed`, plus large-frame `>= 32768` stack-offset address reloads.
TEST_F(InvertReloadTest, UneliminatesThreeStackRegionsAndLargeFrameOffsets) {
  const CompilationProfile prof{2, {"-O2", "-mips2", "-mcpu=r4000"}, {}};

  // Case A: `!frame_pointer_needed`:
  // - `outgoing_args_size = 24` -> `[0, 24)` stays `$sp`
  // - `frame_size_bytes = 16` -> local `[24, 40)` + saved `ra` (`8` bytes at `[40, 48)`) =>
  //   `post_reload_tsize = 48` -> `[24, 48)` rewrites to `$fp`
  // - `[48, ...)` incoming caller stack args rewrite to `(reg:SI 0 argp)` (`+0` and `+16`)
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.outgoing_args_size = 24;
    cfg.sideband.frame_size_bytes = 16;
    cfg.sideband.saved_gpr_regnos = {31};
    cfg.sideband.max_regno = 76;
    cfg.sideband.reg_renumber[72] = 8;
    cfg.sideband.reg_renumber[73] = 9;
    cfg.sideband.reg_renumber[74] = 10;

    RtlBasicBlock bb0;
    bb0.id = 0;
    // Incoming caller stack args at `post_reload_tsize + 0` (48) and `+ 16` (64).
    bb0.AddPatternOnly("(set (reg:SI 72) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))))");
    bb0.AddPatternOnly("(set (reg:SI 73) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))))");
    // Local frame variable at `starting_frame_offset` (24).
    bb0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 72)) "
        "(expr_list:REG_DEAD (reg:SI 72) (nil))");
    bb0.AddPatternOnly("(set (reg:SI 74) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))");
    // Outgoing 5th call argument at `sp + 16` (`< outgoing_args_size = 24`).
    bb0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 73)) "
        "(expr_list:REG_DEAD (reg:SI 73) (nil))");
    RtlInsn call_insn;
    call_insn.canonical_pattern =
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Callee6\"))) "
        "(const_int 24))) (clobber (reg:SI 31 ra)) ] )";
    call_insn.has_explicit_call_fusage = true;
    bb0.AddInsn(std::move(call_insn));
    bb0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 74))) "
        "(expr_list:REG_DEAD (reg:SI 74) (nil))");
    bb0.AddPatternOnly("(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");
    cfg.rpo_blocks.push_back(std::move(bb0));

    absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(cfg, prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_EQ(lifted->rpo_blocks[0].instructions[0], "(set (reg:SI 72) (mem:SI (reg:SI 0 argp)))");
    EXPECT_EQ(lifted->rpo_blocks[0].instructions[1],
              "(set (reg:SI 73) (mem:SI (plus:SI (reg:SI 0 argp) (const_int 16))))");
    EXPECT_EQ(lifted->rpo_blocks[0].instructions[2],
              "(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 24))) (reg:SI 72)) "
              "(expr_list:REG_DEAD (reg:SI 72) (nil))");
    EXPECT_EQ(lifted->rpo_blocks[0].instructions[4],
              "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 73)) "
              "(expr_list:REG_DEAD (reg:SI 73) (nil))");

    // Note: pseudo `74` crosses `Callee6` in callee-saved `$s0` (`16`) so `reload` won't spill it.
    cfg.sideband.saved_gpr_regnos = {16, 31};
    cfg.sideband.reg_renumber[74] = 16;
    // With `$s0` + `$ra` (`8` bytes, rounded to `8`), `post_reload_tsize` is still `24 + 16 + 8 =
    // 48`!
    cfg.sideband.basic_block_live_at_start[0] = {29};
    cfg.sideband.reg_n_deaths[72] = 1;
    cfg.sideband.reg_n_deaths[73] = 1;
    cfg.sideband.reg_n_deaths[74] = 1;
    cfg.sideband.reg_n_calls_crossed[74] = 1;
    ReloadOnlyInverseProvider provider;
    RightInverseVerifier verifier(ctx, hooks, &provider);
    RightInverseResult vres = verifier.VerifyReloadRightInverse(cfg);
    EXPECT_TRUE(vres.matches) << vres.diff_detail;
  }

  // Case B: `frame_pointer_needed = true` (`alloca`): `$fp`-based incoming args
  // at `>= post_reload_tsize` un-eliminate to `(reg:SI 0 argp)`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.saved_gpr_regnos = {30};
    cfg.sideband.max_regno = 75;
    cfg.sideband.reg_renumber[72] = 8;
    cfg.sideband.reg_renumber[73] = 9;

    // `var_size = 8`, `reg_save = 8` (`$fp`), `args_size = 16` => `tsize = 32`.
    cfg.sideband.basic_block_live_at_start[0] = {29, 30};
    cfg.sideband.reg_n_deaths[72] = 1;
    cfg.sideband.reg_n_deaths[73] = 1;
    RtlBasicBlock bb0;
    bb0.id = 0;
    bb0.instructions = {
        "(set (reg:SI 72) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 48))))",
        "(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 16))) (reg:SI 72)) "
        "(expr_list:REG_DEAD (reg:SI 72) (nil))",
        "(set (reg:SI 73) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 16))))",
        "(set (reg/i:SI 2 v0) (reg:SI 73)) (expr_list:REG_DEAD (reg:SI 73) (nil))",
        "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))",
    };
    bb0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks.push_back(bb0);

    absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(cfg, prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_EQ(lifted->rpo_blocks[0].instructions[0],
              "(set (reg:SI 72) (mem:SI (plus:SI (reg:SI 0 argp) (const_int 16))))");
    EXPECT_EQ(lifted->rpo_blocks[0].instructions[1],
              "(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 16))) (reg:SI 72)) "
              "(expr_list:REG_DEAD (reg:SI 72) (nil))");

    hooks->ApplyCompilationProfile(prof);
    ReloadOnlyInverseProvider provider;
    RightInverseVerifier verifier(ctx, hooks, &provider);
    RightInverseResult vres = verifier.VerifyReloadRightInverse(cfg);
    EXPECT_TRUE(vres.matches) << vres.diff_detail;
  }

  // Case C: Large stack frame (`>= 32768`) `gen_reload` address reload
  // (`(set r_const (const_int 70000))` + `(set r_addr (plus r_const $sp))`)
  // folds back into `(mem:SI (plus:SI (reg:SI 30 fp) (const_int 70000)))`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.frame_size_bytes = 70032;
    cfg.sideband.max_regno = 76;
    cfg.sideband.reg_renumber[72] = 4;
    cfg.sideband.reg_renumber[73] = 2;
    cfg.sideband.reg_renumber[74] = 8;  // `InvertAlterReg` scratch pseudo for `const_int 70000`
    cfg.sideband.reg_renumber[75] = 8;  // `InvertAlterReg` scratch pseudo for `r_const + $sp`

    RtlBasicBlock bb0;
    bb0.id = 0;
    bb0.instructions = {
        "(set (reg:SI 72) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(set (reg:SI 74) (const_int 70000))",
        "(set (reg:SI 75) (plus:SI (reg:SI 74) (reg:SI 29 sp))) "
        "(expr_list:REG_DEAD (reg:SI 74) (nil))",
        "(set (mem:SI (reg:SI 75)) (reg:SI 72)) "
        "(expr_list:REG_DEAD (reg:SI 75) (expr_list:REG_DEAD (reg:SI 72) (nil)))",
        "(set (reg/i:SI 2 v0) (const_int 0))",
        "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))",
    };
    bb0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks.push_back(bb0);

    absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(cfg, prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    ASSERT_EQ(lifted->rpo_blocks[0].instructions.size(), 4u);
    EXPECT_EQ(lifted->rpo_blocks[0].instructions[1],
              "(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 70000))) (reg:SI 72)) "
              "(expr_list:REG_DEAD (reg:SI 72) (nil))");
    EXPECT_FALSE(lifted->sideband.reg_renumber.contains(74));
    EXPECT_FALSE(lifted->sideband.reg_renumber.contains(75));

    // Also add a volatile read at `[fp + 70024]` so `[0, 70032)` has no phantom
    // unreferenced tail slots, materialize the real `kReload` snapshot via GCC,
    // and verify `VerifySubfunctionBoundaryRightInverse` + `VerifyReloadRightInverse`.
    RtlControlFlowGraph large_pre = *lifted;
    large_pre.rpo_blocks[0].instructions.insert(
        large_pre.rpo_blocks[0].instructions.begin() + 2,
        "(set (mem/v:SI (plus:SI (reg:SI 30 fp) (const_int 70024))) (const_int 0))");
    large_pre.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    hooks->ApplyCompilationProfile(prof);
    const SubfunctionBoundarySnapshot large_snap = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kReload, large_pre, {}, prof.optimize_level, prof.c_flags);
    ReloadOnlyInverseProvider provider;
    RightInverseVerifier verifier(ctx, hooks, &provider);
    EXPECT_TRUE(verifier.VerifySubfunctionBoundaryRightInverse(large_snap).matches)
        << verifier.VerifySubfunctionBoundaryRightInverse(large_snap).diff_detail;
    EXPECT_TRUE(verifier.VerifyReloadRightInverse(large_snap.post_state).matches)
        << verifier.VerifyReloadRightInverse(large_snap.post_state).diff_detail;
  }
}

// Positive synthetic test 4: Zero-Oracle `caller-save` Unification on
// `InvertAlterReg` Output (split `P_pre` and `P_post` across `CALL_INSN`
// with empty incoming `reg_n_calls_crossed`).
TEST_F(InvertReloadTest, ZeroOracleCallerSaveUnifiesSplitPseudosAcrossCall) {
  const CompilationProfile prof{2, {"-O2", "-mips2", "-mcpu=r4000"}, {}};

  // Build pre-reload CFG where pseudo `72` (`$t0 = 8`) crosses `Helper()` (`frame_size_bytes = 0`),
  // run real `kReload -> kAlterReg` to materialize `save_call_clobbered_regs`, then lift via
  // `InvertAlterReg` (which splits `72` into two pseudos with empty `reg_n_calls_crossed`)!
  RtlControlFlowGraph pre_reload;
  pre_reload.pass = RtlPassKind::kLreg;
  pre_reload.sideband.frame_pointer_needed = false;
  pre_reload.sideband.outgoing_args_size = 16;
  pre_reload.sideband.frame_size_bytes = 0;
  pre_reload.sideband.saved_gpr_regnos = {31};
  pre_reload.sideband.max_regno = 73;
  pre_reload.sideband.reg_renumber[72] = 8;
  pre_reload.sideband.reg_n_refs[72] = 2;
  pre_reload.sideband.reg_n_sets[72] = 1;
  pre_reload.sideband.reg_n_deaths[72] = 1;
  pre_reload.sideband.reg_n_calls_crossed[72] = 1;
  pre_reload.sideband.basic_block_live_at_start[0] = {4, 29};

  RtlBasicBlock bb0;
  bb0.id = 0;
  bb0.AddPatternOnly(
      "(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 5))) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  RtlInsn call_insn;
  call_insn.canonical_pattern =
      "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Helper\"))) (const_int 16))) "
      "(clobber (reg:SI 31 ra)) ] )";
  call_insn.has_explicit_call_fusage = true;
  bb0.AddInsn(std::move(call_insn));
  bb0.AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 72))) "
      "(expr_list:REG_DEAD (reg:SI 72) (nil))");
  bb0.AddPatternOnly("(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");
  pre_reload.rpo_blocks.push_back(std::move(bb0));

  hooks->ApplyCompilationProfile(prof);
  const SubfunctionBoundarySnapshot reload_snap = hooks->ExecuteSubfunctionBoundary(
      SubfunctionId::kReload, pre_reload, {}, prof.optimize_level, prof.c_flags);
  const SubfunctionBoundarySnapshot expected_greg = hooks->ExecuteSubfunctionBoundary(
      SubfunctionId::kAlterReg, reload_snap.post_state, {}, prof.optimize_level, prof.c_flags);
  ASSERT_EQ(expected_greg.post_state.rpo_blocks[0].instructions.size(), 6u);
  ASSERT_EQ(expected_greg.post_state.sideband.frame_size_bytes, 4);

  const absl::StatusOr<RtlControlFlowGraph> post_alter_lifted =
      InvertAlterReg(expected_greg.post_state, prof);
  ASSERT_TRUE(post_alter_lifted.ok()) << post_alter_lifted.status();
  ASSERT_TRUE(post_alter_lifted->sideband.reg_n_calls_crossed.empty());
  ASSERT_EQ(post_alter_lifted->sideband.reg_renumber.size(), 1u);

  absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(*post_alter_lifted, prof);
  ASSERT_TRUE(lifted.ok()) << lifted.status();

  // Save & restore stripped (`6 -> 4` insns), pre-`alter_reg` pseudo preserved, `frame_size_bytes`
  // shrunk `4 -> 0`, and `reg_n_calls_crossed` reconstructed to `1`!
  ASSERT_EQ(lifted->rpo_blocks[0].instructions.size(), 4u);
  EXPECT_EQ(lifted->sideband.frame_size_bytes, 0);
  ASSERT_EQ(lifted->sideband.reg_renumber.size(), 1u);
  const int unified_p = lifted->sideband.reg_renumber.begin()->first;
  ASSERT_TRUE(lifted->sideband.reg_n_calls_crossed.contains(unified_p));
  EXPECT_EQ(lifted->sideband.reg_n_calls_crossed.at(unified_p), 1);

  ReloadOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);
  EXPECT_TRUE(verifier.VerifySubfunctionBoundaryRightInverse(reload_snap).matches)
      << verifier.VerifySubfunctionBoundaryRightInverse(reload_snap).diff_detail;
  EXPECT_TRUE(verifier.VerifyReloadRightInverse(reload_snap.post_state).matches)
      << verifier.VerifyReloadRightInverse(reload_snap.post_state).diff_detail;
  EXPECT_TRUE(verifier.VerifyReloadRightInverse(*post_alter_lifted).matches)
      << verifier.VerifyReloadRightInverse(*post_alter_lifted).diff_detail;

  // Also verify `VerifyRtlPassRightInverse` across the composed `InvertAlterReg -> InvertReload`
  // pipeline on `expected_greg.post_state`!
  const RightInverseResult alter_reload_res = verifier.VerifyRtlPassRightInverse(
      expected_greg.post_state,
      [&](const RtlControlFlowGraph& x) {
        const absl::StatusOr<RtlControlFlowGraph> pa = InvertAlterReg(x, prof);
        if (!pa.ok()) {
          return RtlControlFlowGraph{};
        }
        const absl::StatusOr<RtlControlFlowGraph> pr = InvertReload(*pa, prof);
        return pr.ok() ? *pr : RtlControlFlowGraph{};
      },
      [&](GccContext* gctx, FunctionHooks* ghooks) {
        ghooks->RunReload(gctx->GetInsns(), /*global=*/1);
        for (int regno = 68; regno < gctx->MaxRegNum(); ++regno) {
          ghooks->RunAlterReg(regno, /*from_reg=*/-1);
        }
      },
      RtlPassKind::kGreg);
  EXPECT_TRUE(alter_reload_res.matches) << alter_reload_res.diff_detail;
}

// Positive synthetic test 5: Zero-Oracle Spill Recovery & Callee-Saved Scratch
// Cleanup on `InvertAlterReg`-Style Input (preserving adjacent 4-byte C stack
// local, folding RMW + inherited reloads, and pruning reload-only `$s0`).
TEST_F(InvertReloadTest, ZeroOracleSpillRecoveryPreservesLocalAndPrunesReloadCalleeSavedReg) {
  const CompilationProfile prof{2, {"-O2", "-mips2", "-mcpu=r4000"}, {}};

  // Frame layout (`starting_frame_offset = 16`):
  // - `[16, 24)`: genuine 4-byte C stack local at `[sp + 16]` (address taken & passed to call)
  // - `[24, 32)`: 8-byte big-endian `alter_reg` spill slot (`SImode` accessed at `24 + 4 = 28`)
  //   reloaded using reload-only callee-saved `$s0` (`16`)!
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kGreg;
  cfg.sideband.frame_pointer_needed = false;
  cfg.sideband.outgoing_args_size = 16;
  cfg.sideband.frame_size_bytes = 16;        // `[16, 24)` C local + `[24, 32)` spilled pseudo
  cfg.sideband.saved_gpr_regnos = {16, 31};  // `$s0` (16) used ONLY as reload scratch!
  cfg.sideband.max_regno = 78;
  cfg.sideband.reg_renumber[72] = 4;   // `$a0`
  cfg.sideband.reg_renumber[73] = 16;  // `$s0` scratch pseudo #1 (output + inherited reload)
  cfg.sideband.reg_renumber[74] = 16;  // `$s0` scratch pseudo #2a (RMW input reload)
  cfg.sideband.reg_renumber[75] = 4;   // `$a0` temp for C stack local `[16]`
  cfg.sideband.reg_renumber[76] = 16;  // `$s0` scratch pseudo #3 (input reload after call)
  cfg.sideband.reg_renumber[77] = 16;  // `$s0` scratch pseudo #2b (RMW output reload)

  RtlBasicBlock bb0;
  bb0.id = 0;
  bb0.AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  // Store to C stack local at `[sp + 16]`.
  bb0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 72))");
  // Output reload + reload inheritance on spill slot `[sp + 28]` via `73` (`$s0`):
  bb0.AddPatternOnly(
      "(set (reg:SI 73) (plus:SI (reg:SI 72) (const_int 9))) "
      "(expr_list:REG_DEAD (reg:SI 72) (nil))");
  bb0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 73))");
  // Inherited use of `73` before `73` dies:
  bb0.AddPatternOnly(
      "(set (reg:SI 75) (plus:SI (reg:SI 73) (const_int 1))) "
      "(expr_list:REG_DEAD (reg:SI 73) (nil))");
  bb0.AddPatternOnly(
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 75)) "
      "(expr_list:REG_DEAD (reg:SI 75) (nil))");
  // RMW reload on spill slot `[sp + 28]` via `74` & `77` (`$s0`):
  bb0.AddPatternOnly("(set (reg:SI 74) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
  bb0.AddPatternOnly(
      "(set (reg:SI 77) (plus:SI (reg:SI 74) (const_int 3))) "
      "(expr_list:REG_DEAD (reg:SI 74) (nil))");
  bb0.AddPatternOnly(
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 77)) "
      "(expr_list:REG_DEAD (reg:SI 77) (nil))");
  // Pass address of C stack local `[sp + 16]` to `TouchLocal(&local)`:
  bb0.AddPatternOnly("(set (reg:SI 4 a0) (plus:SI (reg:SI 29 sp) (const_int 16)))");
  RtlInsn call_insn;
  call_insn.canonical_pattern =
      "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"TouchLocal\"))) "
      "(const_int 16))) (clobber (reg:SI 31 ra)) ] )";
  call_insn.has_explicit_call_fusage = true;
  bb0.AddInsn(std::move(call_insn));
  // Input reload of spill slot `[sp + 28]` after call via `76` (`$s0`):
  bb0.AddPatternOnly("(set (reg:SI 76) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
  bb0.AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 76))) "
      "(expr_list:REG_DEAD (reg:SI 76) (nil))");
  bb0.AddPatternOnly("(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");
  cfg.rpo_blocks.push_back(std::move(bb0));

  absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(cfg, prof);
  ASSERT_TRUE(lifted.ok()) << lifted.status();

  // 1. C stack local `[fp + 16]` remains a `MEM`, while `[sp + 28]` is reconstructed as a
  //    fresh unallocated pseudo (`>= 78`, absent from `reg_renumber`).
  EXPECT_EQ(lifted->sideband.frame_size_bytes, 8);
  int unallocated_spill_pseudo = -1;
  for (const auto& [p, nrefs] : lifted->sideband.reg_n_refs) {
    if (p >= 68 && nrefs > 0 && !lifted->sideband.reg_renumber.contains(p)) {
      unallocated_spill_pseudo = p;
    }
  }
  EXPECT_GE(unallocated_spill_pseudo, 78);

  // 2. Scratch pseudos `73`, `74`, `76`, `77` (`$s0`) were folded away, and reload-only `$s0`
  // (`16`)
  //    was pruned from `saved_gpr_regnos`!
  EXPECT_FALSE(lifted->sideband.reg_renumber.contains(73));
  EXPECT_FALSE(lifted->sideband.reg_renumber.contains(74));
  EXPECT_FALSE(lifted->sideband.reg_renumber.contains(76));
  EXPECT_FALSE(lifted->sideband.reg_renumber.contains(77));
  EXPECT_EQ(lifted->sideband.saved_gpr_regnos, std::vector<int>({31}));

  // 3. C stack local `[fp + 16]` is still accessed via `(mem:SI (plus:SI (reg:SI 30 fp) (const_int
  // 16)))`,
  //    and spill offset `28` no longer appears in any `MEM` address.
  bool saw_local_fp_mem = false;
  for (const std::string& insn_s : lifted->rpo_blocks[0].instructions) {
    absl::StatusOr<RtlPatternAndNotes> pn = ParsePatternAndNotes(insn_s);
    ASSERT_TRUE(pn.ok()) << pn.status();
    pn->pattern.Visit([&](const RtlExpr& n) {
      if (n.IsMem() && !n.children.empty() && n.children[0].op == RtlOp::kPlus &&
          n.children[0].children.size() == 2 && n.children[0].children[0].op == RtlOp::kReg &&
          n.children[0].children[1].IsConstInt()) {
        if (n.children[0].children[0].RegNo() == 30 && n.children[0].children[1].int_val == 16) {
          saw_local_fp_mem = true;
        }
        EXPECT_NE(n.children[0].children[1].int_val, 28) << insn_s;
      }
    });
  }
  EXPECT_TRUE(saw_local_fp_mem);

  // 4. Materialize the `kReload` snapshot from `*lifted` and verify right-inverse replay via
  //    `RightInverseVerifier`.
  hooks->ApplyCompilationProfile(prof);
  const SubfunctionBoundarySnapshot spill_reload_snap = hooks->ExecuteSubfunctionBoundary(
      SubfunctionId::kReload, *lifted, {}, prof.optimize_level, prof.c_flags);
  ReloadOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);
  const RightInverseResult sub_res =
      verifier.VerifySubfunctionBoundaryRightInverse(spill_reload_snap);
  EXPECT_TRUE(sub_res.matches) << sub_res.diff_detail;
  const RightInverseResult stage_res =
      verifier.VerifyReloadRightInverse(spill_reload_snap.post_state);
  EXPECT_TRUE(stage_res.matches) << stage_res.diff_detail;
}

// Positive + Negative Tests for Unified `reload1.c:483-506, 2426-2450`
// (`mark_home_live` + `mark_scratch_live`) `saved_*_regnos` Pruning
// (migrated from `invert_block_alloc_test.cc` and `invert_global_alloc_test.cc`
// with expanded coverage for both local- and global-allocated pseudos and
// explicit hard-register preservation).
TEST_F(InvertReloadTest, PrunesMarkHomeLiveSavedRegsForLocalAndGlobalPseudos) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000"}, {}};
  ctx->BeginFunction("harness_mark_home_live");
  hooks->ApplyCompilationProfile(o2_prof);

  // Case 1 (migrated from `invert_block_alloc_test.cc` + extended with global
  // pseudos & multi-reg DImode GPR span): single-block local call-crossing
  // pseudos `72:SI -> $s0 (16)` and `73:DF -> $f20..$f21 (52, 53)`, plus
  // multi-block global call-crossing pseudos `74:SI -> $s2 (18)`,
  // `75:DF -> $f22..$f23 (54, 55)`, `76:SI -> $fp (30)`, and
  // `77:DI -> $s4..$s5 (20, 21)` alongside a local stack store
  // `(mem (plus (reg 30 fp) 16))` (`!frame_pointer_needed`), while `$s1 (17)`,
  // `$f24..$f25 (56, 57)`, `$a0 (4)`, `$v0 (2)`, and call-clobbered `$ra (31)`
  // appear explicitly.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.saved_gpr_regnos = {2, 4, 16, 17, 18, 20, 21, 30, 31};
    cfg.sideband.saved_fpr_regnos = {52, 53, 54, 55, 56, 57};
    cfg.sideband.max_regno = 78;
    cfg.sideband.reg_renumber = {
        {72, 16},  // local SImode pseudo -> `$s0` (16)
        {73, 52},  // local DFmode pseudo -> `$f20..$f21` (52, 53)
        {74, 18},  // global SImode pseudo -> `$s2` (18)
        {75, 54},  // global DFmode pseudo -> `$f22..$f23` (54, 55)
        {76, 30},  // global SImode pseudo -> `$fp` (30) when `!frame_pointer_needed`
        {77, 20},  // global DImode pseudo -> `$s4..$s5` (20, 21)
    };

    RtlBasicBlock bb0;
    bb0.id = 0;
    bb0.successors = {1};
    bb0.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    bb0.AddPatternOnly("(set (reg:DF 73) (reg:DF 56 $f24))");
    bb0.AddPatternOnly("(set (reg:SI 74) (reg:SI 4 a0))");
    bb0.AddPatternOnly("(set (reg:DF 75) (reg:DF 56 $f24))");
    bb0.AddPatternOnly("(set (reg:SI 76) (plus:SI (reg:SI 4 a0) (const_int 3)))");
    bb0.AddPatternOnly("(set (reg:DI 77) (sign_extend:DI (reg:SI 4 a0)))");
    // Stack-frame store using `$sp + 16` -> un-eliminated to `$fp + 16`.
    // At `-O2` (`flow.c:1976-1977, 2427-2446`), `$fp` does NOT mark
    // `regs_ever_live[30]`, so `30` (from `mark_home_live(76)`) MUST be pruned!
    bb0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 17 s1))");
    RtlInsn call_insn;
    call_insn.canonical_pattern =
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"ExtFn\"))) (const_int 16))) "
        "(clobber (reg:SI 31 ra)) ] )";
    call_insn.has_explicit_call_fusage = true;
    bb0.AddInsn(std::move(call_insn));
    bb0.AddPatternOnly("(set (mem:DF (reg:SI 17 s1)) (reg:DF 73))");
    bb0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 72)))");
    cfg.rpo_blocks.push_back(std::move(bb0));

    RtlBasicBlock bb1;
    bb1.id = 1;
    bb1.has_label = true;
    bb1.AddPatternOnly("(set (mem:DF (plus:SI (reg:SI 17 s1) (const_int 8))) (reg:DF 75))");
    bb1.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 17 s1) (const_int 16))) (reg:DI 77))");
    bb1.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 74)))");
    bb1.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 76)))");
    bb1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks.push_back(std::move(bb1));

    absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(cfg, o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    // Local (`16`, `52..53`) and global (`18`, `20..21`, `30`, `54..55`)
    // `mark_home_live` entries are pruned; explicit hard regs
    // (`2`, `4`, `17`, `31`, `56..57`) are preserved!
    EXPECT_EQ(lifted->sideband.saved_gpr_regnos, std::vector<int>({2, 4, 17, 31}));
    EXPECT_EQ(lifted->sideband.saved_fpr_regnos, std::vector<int>({56, 57}));
  }

  // Case 2 (migrated from `invert_global_alloc_test.cc`): global pseudo `72 -> 16`
  // live across a conditional branch and call with a `$fp` stack store ->
  // genuine GCC `reload()` adds `16` via `mark_home_live(72)` (`reload1.c:502`),
  // `InvertReload` prunes `16` while preserving `31`, and satisfies
  // `VerifySubfunctionBoundaryRightInverse`.
  {
    RtlControlFlowGraph pre_cfg;
    pre_cfg.pass = RtlPassKind::kLreg;
    pre_cfg.sideband.frame_pointer_needed = false;
    pre_cfg.sideband.outgoing_args_size = 24;
    pre_cfg.sideband.frame_size_bytes = 8;
    pre_cfg.sideband.saved_gpr_regnos = {31};
    pre_cfg.sideband.max_regno = 73;
    pre_cfg.sideband.reg_renumber[72] = 16;

    RtlBasicBlock bb0;
    bb0.id = 0;
    bb0.successors = {2, 1};
    bb0.AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    bb0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 30 fp) (const_int 24))) (reg:SI 5 a1))");
    bb0.AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) (label_ref L2) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    pre_cfg.rpo_blocks.push_back(std::move(bb0));

    RtlBasicBlock bb1;
    bb1.id = 1;
    bb1.successors = {2};
    RtlInsn call_insn;
    call_insn.canonical_pattern =
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Callee\"))) (const_int "
        "24))) "
        "(clobber (reg:SI 31 ra)) ] )";
    call_insn.has_explicit_call_fusage = true;
    bb1.AddInsn(std::move(call_insn));
    pre_cfg.rpo_blocks.push_back(std::move(bb1));

    RtlBasicBlock bb2;
    bb2.id = 2;
    bb2.has_label = true;
    bb2.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 72) (const_int 7))) "
        "(expr_list:REG_DEAD (reg:SI 72) (nil))");
    bb2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    pre_cfg.rpo_blocks.push_back(std::move(bb2));

    const SubfunctionBoundarySnapshot snap = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kReload, pre_cfg, {}, o2_prof.optimize_level, o2_prof.c_flags);
    // Genuine GCC `reload()` (`reload1.c:502`) added `16` via `mark_home_live(72)`.
    EXPECT_NE(std::find(snap.post_state.sideband.saved_gpr_regnos.begin(),
                        snap.post_state.sideband.saved_gpr_regnos.end(), 16),
              snap.post_state.sideband.saved_gpr_regnos.end());

    absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(snap.post_state, o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_EQ(std::find(lifted->sideband.saved_gpr_regnos.begin(),
                        lifted->sideband.saved_gpr_regnos.end(), 16),
              lifted->sideband.saved_gpr_regnos.end());
    EXPECT_NE(std::find(lifted->sideband.saved_gpr_regnos.begin(),
                        lifted->sideband.saved_gpr_regnos.end(), 31),
              lifted->sideband.saved_gpr_regnos.end());

    ReloadOnlyInverseProvider provider;
    RightInverseVerifier verifier(ctx, hooks, &provider);
    const RightInverseResult res = verifier.VerifySubfunctionBoundaryRightInverse(snap);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST_F(InvertReloadTest, PrunesMatchScratchLiveAndPreservesExplicitOrFramePointerSavedRegs) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000"}, {}};
  const CompilationProfile o0_prof{0, {"-O0", "-mips2", "-mcpu=r4000"}, {}};

  // Case 1 (`reload1.c:504-506, 2441-2450` `mark_scratch_live`, both GPR and
  // multi-reg `DFmode` FPR scratch clobbers):
  // - `movstrsi_internal` has `(clobber (reg:SI 16 s0))` (scratch-only -> MUST
  //   be pruned) and `(clobber (reg:SI 17 s1))` (ALSO explicitly read -> MUST
  //   be preserved!).
  // - `fix_truncdfsi2` (`config/mips/mips.md:2485-2489`) with GPR dest has
  //   `(clobber (reg:DF 52 $f20))` (multi-reg scratch-only `52..53` -> BOTH
  //   `52` and `53` MUST be pruned!), while explicit `$f24..$f25 (56, 57)` is
  //   preserved.
  // - Explicit hard reg `$s2 (18)` that also backs pseudo `72 -> 18` is
  //   preserved.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.max_regno = 74;
    cfg.sideband.saved_gpr_regnos = {2, 4, 5, 16, 17, 18, 19};
    cfg.sideband.saved_fpr_regnos = {52, 53, 56, 57};
    cfg.sideband.reg_renumber = {{72, 18}, {73, 19}};

    RtlBasicBlock bb0;
    bb0.id = 0;
    bb0.AddPatternOnly(
        "(parallel[ (set (mem:BLK (reg:SI 4 a0)) (mem:BLK (reg:SI 5 a1))) "
        "(clobber (reg:SI 16 s0)) (clobber (reg:SI 17 s1)) "
        "(clobber (reg:SI 6 a2)) (clobber (reg:SI 7 a3)) "
        "(use (const_int 8)) (use (const_int 1)) (use (const_int 0)) ] )");
    bb0.AddPatternOnly(
        "(parallel[ (set (reg:SI 73) (fix:SI (reg:DF 56 $f24))) "
        "(clobber (reg:SI 8 t0)) (clobber (reg:DF 52 $f20)) ] )");
    bb0.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 17 s1) (reg:SI 18 s2)))");
    bb0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 72) (reg:SI 73)))");
    bb0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks.push_back(std::move(bb0));

    absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(cfg, o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_EQ(lifted->sideband.saved_gpr_regnos, std::vector<int>({2, 4, 5, 17, 18}));
    EXPECT_EQ(lifted->sideband.saved_fpr_regnos, std::vector<int>({56, 57}));
  }

  // Case 2 (Non-vacuous negative — `frame_pointer_needed == true` vs `false` at
  // `-O2`): `73 -> 30` puts `$fp (30)` in `reload_marked_hard_regs`. With
  // `frame_pointer_needed == true`, `$fp (30)` MUST be preserved (`reload1.c:
  // 713-715, 1520-1526, 3457-3458`); toggling `frame_pointer_needed = false` on
  // the identical CFG at `-O2` (even with an explicit `(set (reg:SI 30 fp) ...)`
  // per `flow.c:1976-1977`) prunes `$fp (30)`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.saved_gpr_regnos = {2, 16, 30};
    cfg.sideband.max_regno = 74;
    cfg.sideband.reg_renumber = {{72, 16}, {73, 30}};

    RtlBasicBlock bb0;
    bb0.id = 0;
    bb0.AddPatternOnly("(set (reg:SI 72) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 16))))");
    bb0.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 72) (const_int 1)))");
    bb0.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 73))");
    bb0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks.push_back(std::move(bb0));

    absl::StatusOr<RtlControlFlowGraph> lifted_with_fp = InvertReload(cfg, o2_prof);
    ASSERT_TRUE(lifted_with_fp.ok()) << lifted_with_fp.status();
    EXPECT_EQ(lifted_with_fp->sideband.saved_gpr_regnos, std::vector<int>({2, 30}));

    RtlControlFlowGraph cfg_no_fp = cfg;
    cfg_no_fp.sideband.frame_pointer_needed = false;
    cfg_no_fp.rpo_blocks[0].AddPatternOnly("(set (reg:SI 30 $fp) (reg:SI 73))");
    absl::StatusOr<RtlControlFlowGraph> lifted_no_fp = InvertReload(cfg_no_fp, o2_prof);
    ASSERT_TRUE(lifted_no_fp.ok()) << lifted_no_fp.status();
    EXPECT_EQ(lifted_no_fp->sideband.saved_gpr_regnos, std::vector<int>({2}));
  }

  // Case 3 (Non-vacuous negative — `-O0` `stupid.c:519-528` vs `-O2`
  // `flow.c:1976-1977, 2427-2446`): `73 -> 30` puts `$fp (30)` in
  // `reload_marked_hard_regs`, while the stack-local load un-eliminates
  // `[sp + 16]` -> `[fp + 16]`. At `-O0`, `stupid.c:519-528` marks `$fp (30)`
  // explicitly live on read (so `30` is preserved while `16` is pruned); at
  // `-O2` on the identical CFG, `flow.c:2427-2446` does not mark `$fp (30)`
  // live (so both `16` and `30` are pruned).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.saved_gpr_regnos = {2, 16, 30};
    cfg.sideband.max_regno = 74;
    cfg.sideband.reg_renumber = {{72, 16}, {73, 30}};

    RtlBasicBlock bb0;
    bb0.id = 0;
    bb0.AddPatternOnly("(set (reg:SI 72) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))");
    bb0.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 72) (const_int 1)))");
    bb0.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 73))");
    bb0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks.push_back(std::move(bb0));

    absl::StatusOr<RtlControlFlowGraph> lifted_o0 = InvertReload(cfg, o0_prof);
    ASSERT_TRUE(lifted_o0.ok()) << lifted_o0.status();
    EXPECT_EQ(lifted_o0->sideband.saved_gpr_regnos, std::vector<int>({2, 30}));

    absl::StatusOr<RtlControlFlowGraph> lifted_o2 = InvertReload(cfg, o2_prof);
    ASSERT_TRUE(lifted_o2.ok()) << lifted_o2.status();
    EXPECT_EQ(lifted_o2->sideband.saved_gpr_regnos, std::vector<int>({2}));
  }
}

// Adversarial Negative Test A: A stack local written before a call AND also read
// outside the `caller-save` restore pattern (or aliased) MUST NOT be stripped as
// `caller-save`!
TEST_F(InvertReloadTest, AdversarialDoesNotStripAliasedStackLocalAsCallerSave) {
  const CompilationProfile prof{2, {"-O2", "-mips2", "-mcpu=r4000"}, {}};

  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kGreg;
  cfg.sideband.frame_pointer_needed = false;
  cfg.sideband.outgoing_args_size = 16;
  cfg.sideband.frame_size_bytes = 8;
  cfg.sideband.saved_gpr_regnos = {31};
  cfg.sideband.max_regno = 75;
  cfg.sideband.reg_renumber[72] = 8;  // `$t0`
  cfg.sideband.reg_renumber[73] = 8;  // `$t0`
  cfg.sideband.reg_renumber[74] = 9;  // `$t1` extra reader of `[sp + 16]`!

  RtlBasicBlock bb0;
  bb0.id = 0;
  bb0.AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  bb0.AddPatternOnly(
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 72)) "
      "(expr_list:REG_DEAD (reg:SI 72) (nil))");
  // Pass `&local` (`sp + 16`) to callee -> aliases `[sp + 16]`!
  bb0.AddPatternOnly("(set (reg:SI 4 a0) (plus:SI (reg:SI 29 sp) (const_int 16)))");
  RtlInsn call_insn;
  call_insn.canonical_pattern =
      "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"MutateSlot\"))) "
      "(const_int 16))) (clobber (reg:SI 31 ra)) ] )";
  call_insn.has_explicit_call_fusage = true;
  bb0.AddInsn(std::move(call_insn));
  bb0.AddPatternOnly("(set (reg:SI 73) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))");
  bb0.AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 73))) "
      "(expr_list:REG_DEAD (reg:SI 73) (nil))");
  bb0.AddPatternOnly("(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");
  cfg.rpo_blocks.push_back(std::move(bb0));

  absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(cfg, prof);
  ASSERT_TRUE(lifted.ok()) << lifted.status();
  // Store & load to `[fp + 16]` MUST remain intact (`7` insns, `frame_size_bytes == 8`)!
  EXPECT_EQ(lifted->rpo_blocks[0].instructions.size(), 7u);
  EXPECT_EQ(lifted->sideband.frame_size_bytes, 8);
  EXPECT_TRUE(lifted->sideband.reg_renumber.contains(72));
  EXPECT_TRUE(lifted->sideband.reg_renumber.contains(73));
}

// Adversarial Negative Test B: `mem/v` (volatile) and `mem/s` (struct) stack
// slots in `[starting_frame_offset, frame_top)` MUST NOT be lifted to spilled pseudos!
TEST_F(InvertReloadTest, AdversarialDoesNotLiftVolatileOrStructStackLocalsAsSpilledPseudos) {
  const CompilationProfile prof{2, {"-O2", "-mips2", "-mcpu=r4000"}, {}};

  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kGreg;
  cfg.sideband.frame_pointer_needed = false;
  cfg.sideband.outgoing_args_size = 0;
  cfg.sideband.frame_size_bytes = 16;  // `[0, 8)` volatile local, `[8, 16)` struct local
  cfg.sideband.max_regno = 75;
  cfg.sideband.reg_renumber[72] = 8;
  cfg.sideband.reg_renumber[73] = 9;
  cfg.sideband.reg_renumber[74] = 2;

  RtlBasicBlock bb0;
  bb0.id = 0;
  bb0.instructions = {
      "(set (reg:SI 72) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
      "(set (mem/v:SI (reg:SI 29 sp)) (reg:SI 72)) (expr_list:REG_DEAD (reg:SI 72) (nil))",
      "(set (mem/s:SI (plus:SI (reg:SI 29 sp) (const_int 8))) (reg:SI 5 a1)) "
      "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
      "(set (reg:SI 73) (mem/v:SI (reg:SI 29 sp)))",
      "(set (reg:SI 74) (mem/s:SI (plus:SI (reg:SI 29 sp) (const_int 8))))",
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 73) (reg:SI 74))) "
      "(expr_list:REG_DEAD (reg:SI 73) (expr_list:REG_DEAD (reg:SI 74) (nil)))",
      "(use (reg/i:SI 2 v0))",
  };
  bb0.SyncRtlInsnsFromInstructions();
  cfg.rpo_blocks.push_back(bb0);

  absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(cfg, prof);
  ASSERT_TRUE(lifted.ok()) << lifted.status();
  EXPECT_EQ(lifted->sideband.frame_size_bytes, 16);
  EXPECT_EQ(lifted->rpo_blocks[0].instructions.size(), 7u);
  for (const auto& [p, nrefs] : lifted->sideband.reg_n_refs) {
    if (p >= 68 && nrefs > 0) {
      EXPECT_TRUE(lifted->sideband.reg_renumber.contains(p))
          << "Unexpectedly synthesized unallocated spill pseudo " << p;
    }
  }
}

// Positive synthetic test 6: Reverses earlyclobber clobber output reload after PARALLEL.
TEST_F(InvertReloadTest, ReversesEarlyclobberClobberOutputReloadsOnParallel) {
  RtlControlFlowGraph reload_cfg;
  reload_cfg.pass = RtlPassKind::kGreg;
  reload_cfg.sideband.frame_pointer_needed = false;
  reload_cfg.sideband.max_regno = 68;
  reload_cfg.sideband.saved_gpr_regnos = {2, 3, 4, 5, 6, 7};
  reload_cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29};
  reload_cfg.sideband.reg_n_deaths[4] = 1;
  reload_cfg.sideband.reg_n_deaths[5] = 1;

  RtlBasicBlock bb0;
  bb0.id = 0;
  bb0.instructions = {
      "(parallel[ (set (mem:BLK (reg:SI 4 a0)) (mem:BLK (reg:SI 5 a1))) "
      "(clobber (reg:SI 2 v0)) (clobber (reg:SI 3 v1)) "
      "(clobber (reg:SI 6 a2)) (clobber (reg:SI 7 a3)) "
      "(use (const_int 8)) (use (const_int 1)) (use (const_int 0)) ] ) "
      "(expr_list:REG_DEAD (reg:SI 5 a1) (expr_list:REG_UNUSED (scratch:SI) "
      "(expr_list:REG_UNUSED (scratch:SI) (expr_list:REG_UNUSED (scratch:SI) "
      "(expr_list:REG_UNUSED (scratch:SI) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))))))",
      "(set (reg:SI 5 a1) (reg:SI 7 a3))",
      "(set (reg:SI 4 a0) (reg:SI 6 a2))",
  };
  bb0.SyncRtlInsnsFromInstructions();
  reload_cfg.rpo_blocks.push_back(bb0);

  absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(reload_cfg);
  ASSERT_TRUE(lifted.ok()) << lifted.status();
  ASSERT_EQ(lifted->rpo_blocks[0].instructions.size(), 1u);
  EXPECT_EQ(lifted->rpo_blocks[0].instructions[0],
            "(parallel[ (set (mem:BLK (reg:SI 4 a0)) (mem:BLK (reg:SI 5 a1))) "
            "(clobber (reg:SI 2 v0)) (clobber (reg:SI 3 v1)) "
            "(clobber (reg:SI 4 a0)) (clobber (reg:SI 5 a1)) "
            "(use (const_int 8)) (use (const_int 1)) (use (const_int 0)) ] ) "
            "(expr_list:REG_DEAD (reg:SI 5 a1) (expr_list:REG_UNUSED (scratch:SI) "
            "(expr_list:REG_UNUSED (scratch:SI) (expr_list:REG_UNUSED (scratch:SI) "
            "(expr_list:REG_UNUSED (scratch:SI) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))))))");

  ReloadOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);
  RightInverseResult vres = verifier.VerifyReloadRightInverse(reload_cfg);
  EXPECT_TRUE(vres.matches) << vres.diff_detail;
}

// Positive synthetic test 7: Reverses frame-offset address calculation and REG_NOTES.
TEST_F(InvertReloadTest, ReversesFramePointerInAddressArithmeticAndNotes) {
  FunctionCompilationTrace trace = hooks->TraceForwardCompilation(
      "int take_ptr(int* p);\nint foo(int x) { int a = x + 1; return take_ptr(&a); }\n", "foo",
      {"-O2"});
  ReloadOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);
  bool found_reload = false;
  for (const SubfunctionBoundarySnapshot& snap : trace.subfunction_snapshots) {
    if (snap.subfunction_id == SubfunctionId::kReload) {
      found_reload = true;
      absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(snap.post_state);
      ASSERT_TRUE(lifted.ok()) << lifted.status();
      RightInverseResult vres = verifier.VerifySubfunctionBoundaryRightInverse(snap);
      EXPECT_TRUE(vres.matches) << vres.diff_detail;
    }
  }
  EXPECT_TRUE(found_reload);
}

// Positive synthetic test 8: Multi-register pressure / stack spill & reload sequence.
TEST_F(InvertReloadTest, ReversesSpillAndReloadUnderHighRegisterPressure) {
  FunctionCompilationTrace trace = hooks->TraceForwardCompilation(
      "int bar(int a, int b, int c, int d) {\n"
      "  volatile int s0 = a + b;\n"
      "  volatile int s1 = c + d;\n"
      "  return s0 * s1 + (a ^ c) + (b ^ d);\n"
      "}\n",
      "bar", {"-O2"});
  ReloadOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);
  bool found_reload = false;
  for (const SubfunctionBoundarySnapshot& snap : trace.subfunction_snapshots) {
    if (snap.subfunction_id == SubfunctionId::kReload) {
      found_reload = true;
      RightInverseResult vres = verifier.VerifySubfunctionBoundaryRightInverse(snap);
      EXPECT_TRUE(vres.matches) << vres.diff_detail;
    }
  }
  EXPECT_TRUE(found_reload);
}

// Negative test 1: Rejects empty CFG.
TEST_F(InvertReloadTest, RejectsEmptyCfg) {
  RtlControlFlowGraph empty_cfg;
  absl::StatusOr<RtlControlFlowGraph> res = InvertReload(empty_cfg);
  EXPECT_FALSE(res.ok());
}

// Negative test 2: Rejects malformed S-expression in instruction.
TEST_F(InvertReloadTest, RejectsMalformedSexprInstruction) {
  RtlControlFlowGraph bad_cfg;
  RtlBasicBlock bb0;
  bb0.id = 0;
  bb0.instructions = {"(set (reg:SI 2 $2) (plus:SI (reg:SI 4 $4)"};
  bad_cfg.rpo_blocks.push_back(bb0);

  absl::StatusOr<RtlControlFlowGraph> res = InvertReload(bad_cfg);
  EXPECT_FALSE(res.ok());
}

// Negative test 3: Rejects out-of-bounds CFG successor edge.
TEST_F(InvertReloadTest, RejectsOutOfBoundsSuccessorEdge) {
  RtlControlFlowGraph bad_cfg;
  RtlBasicBlock bb0;
  bb0.id = 0;
  bb0.instructions = {"(set (reg:SI 2 $2) (const_int 0))"};
  bb0.successors = {5};
  bad_cfg.rpo_blocks.push_back(bb0);

  absl::StatusOr<RtlControlFlowGraph> res = InvertReload(bad_cfg);
  EXPECT_FALSE(res.ok());
}

// Negative test 4: Rejects invalid negative register number in instruction or sideband.
TEST_F(InvertReloadTest, RejectsInvalidNegativeRegisterNumber) {
  RtlControlFlowGraph bad_cfg;
  RtlBasicBlock bb0;
  bb0.id = 0;
  bb0.instructions = {"(set (reg:SI -5) (const_int 0))"};
  bad_cfg.rpo_blocks.push_back(bb0);

  EXPECT_FALSE(InvertReload(bad_cfg).ok());

  RtlControlFlowGraph bad_sideband_cfg;
  RtlBasicBlock valid_bb;
  valid_bb.id = 0;
  valid_bb.instructions = {"(set (reg:SI 2 $2) (const_int 0))"};
  bad_sideband_cfg.rpo_blocks.push_back(valid_bb);
  bad_sideband_cfg.sideband.reg_renumber[10] = 2;  // Not a pseudo register (< 68).
  EXPECT_FALSE(InvertReload(bad_sideband_cfg).ok());

  RtlControlFlowGraph fcr31_sideband_cfg = bad_sideband_cfg;
  fcr31_sideband_cfg.sideband.reg_renumber.clear();
  fcr31_sideband_cfg.sideband.reg_renumber[67] = 2;  // $fcr31 (67) is a hard register (< 68).
  EXPECT_FALSE(InvertReload(fcr31_sideband_cfg).ok());
}

// Negative test 5: Verifies that `VerifyReloadRightInverse` rejects a corrupted inverse.
TEST_F(InvertReloadTest, VerifierRejectsCorruptedInverseProvider) {
  RtlControlFlowGraph reload_cfg;
  reload_cfg.pass = RtlPassKind::kGreg;
  RtlBasicBlock bb0;
  bb0.id = 0;
  bb0.instructions = {
      "(set (reg:SI 2 $2) (const_int 42))",
      "(use (reg/i:SI 2 $2))",
  };
  bb0.SyncRtlInsnsFromInstructions();
  reload_cfg.rpo_blocks.push_back(bb0);

  CorruptedReloadInverseProvider bad_provider;
  RightInverseVerifier verifier(ctx, hooks, &bad_provider);
  RightInverseResult vres = verifier.VerifyReloadRightInverse(reload_cfg);
  EXPECT_FALSE(vres.matches);
}

TEST_F(InvertReloadTest, ReversesCallerSaveSaveRestorePairsAndRestoresFrameOffset) {
  RtlControlFlowGraph pre_reload_cfg;
  pre_reload_cfg.pass = RtlPassKind::kLreg;
  pre_reload_cfg.sideband.frame_pointer_needed = false;
  pre_reload_cfg.sideband.outgoing_args_size = 16;
  pre_reload_cfg.sideband.frame_size_bytes = 8;
  pre_reload_cfg.sideband.reg_renumber[72] = 8;  // $t0 (call-clobbered)
  pre_reload_cfg.sideband.reg_n_calls_crossed[72] = 1;
  pre_reload_cfg.sideband.reg_n_refs[72] = 4;
  pre_reload_cfg.sideband.reg_live_length[72] = 4;

  RtlBasicBlock bb0;
  bb0.id = 0;
  bb0.AddPatternOnly("(set (mem/v:SI (plus:SI (reg:SI 30 fp) (const_int 16))) (const_int 0))");
  bb0.AddPatternOnly("(set (reg:SI 72) (const_int 11))");
  RtlInsn call_insn;
  call_insn.canonical_pattern =
      "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Helper\"))) (const_int 16))) "
      "(clobber (reg:SI 31 ra)) ] )";
  call_insn.has_explicit_call_fusage = true;
  call_insn.call_fusage = {};
  bb0.AddInsn(std::move(call_insn));
  bb0.AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 72))) "
      "(expr_list:REG_DEAD (reg:SI 72) (nil))");
  bb0.AddPatternOnly("(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");
  pre_reload_cfg.rpo_blocks.push_back(std::move(bb0));

  const SubfunctionBoundarySnapshot reload_snap = hooks->ExecuteSubfunctionBoundary(
      SubfunctionId::kReload, pre_reload_cfg, {}, /*optimize_level=*/2, {"-O2", "-mips2"});
  ASSERT_GT(reload_snap.post_state.rpo_blocks[0].instructions.size(), 5u)
      << reload_snap.post_state.FormatSummary();
  EXPECT_GT(reload_snap.post_state.sideband.frame_size_bytes, 8);

  absl::StatusOr<RtlControlFlowGraph> pre_or = InvertReload(reload_snap.post_state);
  ASSERT_TRUE(pre_or.ok()) << pre_or.status();
  EXPECT_EQ(pre_or->rpo_blocks[0].instructions.size(), 5u);
  EXPECT_EQ(pre_or->sideband.frame_size_bytes, 8);

  ReloadOnlyInverseProvider good_provider;
  RightInverseVerifier good_verifier(ctx, hooks, &good_provider);
  const RightInverseResult pos_sub_res =
      good_verifier.VerifySubfunctionBoundaryRightInverse(reload_snap);
  EXPECT_TRUE(pos_sub_res.matches) << pos_sub_res.diff_detail;
  const RightInverseResult pos_stage_res =
      good_verifier.VerifyReloadRightInverse(reload_snap.post_state);
  EXPECT_TRUE(pos_stage_res.matches) << pos_stage_res.diff_detail;

  // Adversarial negative: failing to strip the caller-save save/restore pairs or corrupting the
  // pre-image must fail `RightInverseVerifier`.
  class NoOpCallerSaveReloadProvider final : public SubfunctionInverseProvider {
   public:
    RtlControlFlowGraph InvertReload(const RtlControlFlowGraph& x) const override { return x; }
  };
  NoOpCallerSaveReloadProvider noop_provider;
  RightInverseVerifier noop_verifier(ctx, hooks, &noop_provider);
  EXPECT_FALSE(noop_verifier.VerifySubfunctionBoundaryRightInverse(reload_snap).matches);
}

TEST_F(InvertReloadTest, ReconstructsSpilledPseudosAlongsideCallerSaveAcrossOutgoingArgCall) {
  FunctionCompilationTrace trace = hooks->TraceForwardCompilation(
      "int Dispatch8Args(int a, int b, int c, int d, int e, int f, int g, int h);\n"
      "int SpillAndCallerSave(int* p) {\n"
      "  int v0 = p[0], v1 = p[1], v2 = p[2], v3 = p[3], v4 = p[4], v5 = p[5];\n"
      "  int v6 = p[6], v7 = p[7], v8 = p[8], v9 = p[9], v10 = p[10], v11 = p[11];\n"
      "  int c0 = v0 ^ v1, c1 = v2 ^ v3, c2 = v4 ^ v5, c3 = v6 ^ v7;\n"
      "  int r = Dispatch8Args(c0, c1, c2, c3, v8 ^ v9, v10 ^ v11, v0 + v6, v1 + v7);\n"
      "  return r + v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7 + v8 + v9 + v10 + v11;\n"
      "}\n",
      "SpillAndCallerSave", {"-O2", "-mips2", "-mcpu=r4000"});

  ReloadOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);
  bool found_reload = false;
  for (const SubfunctionBoundarySnapshot& snap : trace.subfunction_snapshots) {
    if (snap.subfunction_id == SubfunctionId::kReload) {
      found_reload = true;
      RightInverseResult vres = verifier.VerifySubfunctionBoundaryRightInverse(snap);
      EXPECT_TRUE(vres.matches) << vres.diff_detail;
    }
  }
  EXPECT_TRUE(found_reload);
}

TEST_F(InvertReloadTest, ReconstructsActiveSpilledPseudoAlongsidePhantomAlterRegPseudos) {
  FunctionCompilationTrace trace = hooks->TraceForwardCompilation(
      "int ProbeStep(int iter, int acc);\n"
      "int LoopSpillAndCallerSave(const int* base, int unused_arg, int steps) {\n"
      "  int k0 = base[0], k1 = base[1], k2 = base[2], k3 = base[3], k4 = base[4], k5 = base[5];\n"
      "  int a0 = 1, a1 = 2, a2 = 3, a3 = 4, a4 = 5, a5 = 6;\n"
      "  int b0 = 7, b1 = 8, b2 = 9, b3 = 10, b4 = 11, b5 = 12;\n"
      "  int i;\n"
      "  for (i = 0; i < steps; i++) {\n"
      "    int p = ProbeStep(i, a0 + b5);\n"
      "    a0 = (a0 + k0) ^ p; a1 = (a1 + k1) + a0; a2 = (a2 ^ k2) + a1;\n"
      "    a3 = (a3 + k3) ^ a2; a4 = (a4 - k4) + a3; a5 = (a5 + k5) ^ a4;\n"
      "    b0 = (b0 ^ a5) + k5; b1 = (b1 + b0) ^ k4; b2 = (b2 - b1) + k3;\n"
      "    b3 = (b3 ^ b2) + k2; b4 = (b4 + b3) ^ k1; b5 = (b5 - b4) + k0;\n"
      "  }\n"
      "  return a0 + a1 + a2 + a3 + a4 + a5 + b0 + b1 + b2 + b3 + b4 + b5;\n"
      "}\n",
      "LoopSpillAndCallerSave", {"-O2", "-mips2", "-mcpu=r4000"});

  const SubfunctionBoundarySnapshot* base_reload = nullptr;
  for (const SubfunctionBoundarySnapshot& snap : trace.subfunction_snapshots) {
    if (snap.subfunction_id == SubfunctionId::kReload) {
      base_reload = &snap;
      break;
    }
  }
  ASSERT_NE(base_reload, nullptr);

  RtlControlFlowGraph pre_cfg = base_reload->pre_state;
  const int base_frame = pre_cfg.sideband.frame_size_bytes;
  constexpr int kLowPhantomPseudo = 73;
  ASSERT_FALSE(pre_cfg.sideband.reg_renumber.contains(kLowPhantomPseudo));
  const int high_phantom_pseudo = pre_cfg.sideband.max_regno + 2;
  pre_cfg.sideband.max_regno = high_phantom_pseudo + 1;
  pre_cfg.sideband.reg_n_refs[kLowPhantomPseudo] = 2;
  pre_cfg.sideband.reg_live_length[kLowPhantomPseudo] = 2;
  pre_cfg.sideband.reg_n_sets.erase(kLowPhantomPseudo);
  pre_cfg.sideband.reg_n_deaths.erase(kLowPhantomPseudo);

  pre_cfg.sideband.reg_n_refs[high_phantom_pseudo] = 2;
  pre_cfg.sideband.reg_live_length[high_phantom_pseudo] = 2;

  const SubfunctionBoundarySnapshot reload_snap = hooks->ExecuteSubfunctionBoundary(
      SubfunctionId::kReload, pre_cfg, {}, /*optimize_level=*/2, {"-O2", "-mips2", "-mcpu=r4000"});
  EXPECT_EQ(reload_snap.post_state.sideband.frame_size_bytes,
            base_reload->post_state.sideband.frame_size_bytes + 16);

  absl::StatusOr<RtlControlFlowGraph> base_lifted = InvertReload(base_reload->post_state);
  ASSERT_TRUE(base_lifted.ok()) << base_lifted.status();
  auto count_phantom_pseudos = [](const RtlControlFlowGraph& g) {
    absl::flat_hash_set<int> used;
    for (const RtlBasicBlock& blk : g.rpo_blocks) {
      for (const std::string& s : blk.instructions) {
        if (auto pn = ParsePatternAndNotes(s); pn.ok()) {
          pn->pattern.Visit([&](const RtlExpr& e) {
            if (e.IsPseudoReg()) {
              used.insert(e.RegNo());
            }
          });
        }
      }
    }
    size_t count = 0;
    for (const auto& [p, nrefs] : g.sideband.reg_n_refs) {
      if (p >= 68 && nrefs > 0 && !g.sideband.reg_renumber.contains(p) && !used.contains(p)) {
        ++count;
      }
    }
    return count;
  };
  const size_t base_phantom_count = count_phantom_pseudos(*base_lifted);

  // Clear incoming `reg_n_refs`/`reg_live_length`/`reg_n_deaths` on a copy of `post_state` to prove
  // `InvertReload` infers phantom `alter_reg` slots purely from unreferenced 8-byte stack gaps in
  // `[starting_frame_offset, pre_caller_save_top)` with zero oracle sideband dependence.
  RtlControlFlowGraph stripped_post = reload_snap.post_state;
  stripped_post.sideband.reg_n_refs.clear();
  stripped_post.sideband.reg_n_sets.clear();
  stripped_post.sideband.reg_n_deaths.clear();
  stripped_post.sideband.reg_live_length.clear();
  stripped_post.sideband.reg_n_calls_crossed.clear();

  absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(stripped_post);
  ASSERT_TRUE(lifted.ok()) << lifted.status();
  EXPECT_EQ(lifted->sideband.frame_size_bytes, base_frame);

  // Collect RTL-referenced pseudos vs synthesized zero-occurrence phantom pseudos.
  absl::flat_hash_set<int> rtl_pseudos;
  for (const RtlBasicBlock& blk : lifted->rpo_blocks) {
    for (const std::string& insn_s : blk.instructions) {
      absl::StatusOr<RtlPatternAndNotes> pn = ParsePatternAndNotes(insn_s);
      ASSERT_TRUE(pn.ok()) << pn.status();
      pn->pattern.Visit([&](const RtlExpr& e) {
        if (e.IsPseudoReg()) {
          rtl_pseudos.insert(e.RegNo());
        }
      });
    }
  }
  std::vector<int> unalloc_pseudos;
  std::vector<int> phantom_pseudos;
  for (const auto& [p, nrefs] : lifted->sideband.reg_n_refs) {
    if (p >= 68 && nrefs > 0 && !lifted->sideband.reg_renumber.contains(p)) {
      unalloc_pseudos.push_back(p);
      if (!rtl_pseudos.contains(p)) {
        phantom_pseudos.push_back(p);
        EXPECT_EQ(nrefs, 2);
        EXPECT_FALSE(lifted->sideband.reg_n_sets.contains(p));
        // Phantom `alter_reg` gap pseudos carry `reg_n_deaths == 0` and
        // `reg_live_length == -1` so `global_alloc` (`global.c:388`) skips them
        // while `reload` (`reload1.c:654-658`) still reserves their stack slots.
        ASSERT_TRUE(lifted->sideband.reg_n_deaths.contains(p));
        EXPECT_EQ(lifted->sideband.reg_n_deaths.at(p), 0);
        ASSERT_TRUE(lifted->sideband.reg_live_length.contains(p));
        EXPECT_EQ(lifted->sideband.reg_live_length.at(p), -1);
      }
    }
  }
  std::sort(unalloc_pseudos.begin(), unalloc_pseudos.end());
  std::sort(phantom_pseudos.begin(), phantom_pseudos.end());
  ASSERT_GE(unalloc_pseudos.size(), base_phantom_count + 3u);
  ASSERT_EQ(phantom_pseudos.size(), base_phantom_count + 2u);
  // The low phantom gap precedes the active spilled pseudo(s) and the high phantom gap follows them
  // in ascending pseudo order (`reload1.c:654-658`).
  EXPECT_EQ(phantom_pseudos.front(), unalloc_pseudos.front());
  EXPECT_EQ(phantom_pseudos.back(), unalloc_pseudos.back());

  ReloadOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);
  const RightInverseResult sub_res = verifier.VerifySubfunctionBoundaryRightInverse(reload_snap);
  EXPECT_TRUE(sub_res.matches) << sub_res.diff_detail;
  hooks->ApplyCompilationProfile({2, {"-O2", "-mips2", "-mcpu=r4000"}, {}});
  const RightInverseResult stage_res = verifier.VerifyReloadRightInverse(stripped_post);
  EXPECT_TRUE(stage_res.matches) << stage_res.diff_detail;
}

TEST_F(InvertReloadTest, DoesNotSynthesizePhantomPseudosForTrailingCallerSaveSetupSaveAreasGap) {
  // Under `-mips3` (`64-bit` GPR/FPR save slots), `setup_save_areas` (`caller-save.c:263-331`)
  // conservatively allocates 8-byte save slots for BOTH `$t0 = 8` (`[16, 24)`) and `$f0 = 32`
  // (`[24, 32)`), whereas `save_call_clobbered_regs` (`caller-save.c:459`) skips saving `$f0` at
  // `DoubleCall` in `B1` because `DoubleCall` itself sets `(reg:DF 32 $f0)` (`this_call_sets`),
  // while `B0 -> B2` keeps pseudo `73` (`$f0`) reaching `B2` as a single web! Thus `[24, 32)` is a
  // trailing unreferenced 8-byte `setup_save_areas` slot ABOVE `pre_caller_save_top` (`16`), NOT a
  // pre-`caller-save` phantom `alter_reg` slot!
  const CompilationProfile prof{2, {"-O2", "-mips3"}, {}};
  RtlControlFlowGraph pre_cfg;
  pre_cfg.pass = RtlPassKind::kLreg;
  pre_cfg.sideband.frame_pointer_needed = false;
  pre_cfg.sideband.outgoing_args_size = 16;
  pre_cfg.sideband.frame_size_bytes = 0;
  pre_cfg.sideband.saved_gpr_regnos = {31};
  pre_cfg.sideband.max_regno = 74;
  pre_cfg.sideband.reg_renumber[72] = 8;   // `$t0` saved & restored at `[16, 24)`
  pre_cfg.sideband.reg_renumber[73] = 32;  // `$f0` (`DFmode`) allocated `[24, 32)` by
                                           // `setup_save_areas`, skipped by `this_call_sets`!
  pre_cfg.sideband.reg_n_calls_crossed[72] = 1;
  pre_cfg.sideband.reg_n_calls_crossed[73] = 1;
  pre_cfg.sideband.reg_n_refs[72] = 2;
  pre_cfg.sideband.reg_n_refs[73] = 2;
  pre_cfg.sideband.reg_live_length[72] = 6;
  pre_cfg.sideband.reg_live_length[73] = 6;
  pre_cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 44};
  pre_cfg.sideband.basic_block_live_at_start[1] = {29, 72, 73};
  pre_cfg.sideband.basic_block_live_at_start[2] = {29, 72, 73};

  RtlBasicBlock bb0;
  bb0.id = 0;
  bb0.AddPatternOnly("(set (reg:DI 72) (reg:DI 4 a0)) (expr_list:REG_DEAD (reg:DI 4 a0) (nil))");
  bb0.AddPatternOnly(
      "(set (reg:DF 73) (reg:DF 44 $f12)) (expr_list:REG_DEAD (reg:DF 44 $f12) (nil))");
  bb0.AddPatternOnly(
      "(set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) (label_ref L0) (pc))) "
      "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
  bb0.successors = {2, 1};
  pre_cfg.rpo_blocks.push_back(std::move(bb0));

  RtlBasicBlock bb1;
  bb1.id = 1;
  bb1.predecessors = {0};
  RtlInsn call_insn;
  call_insn.canonical_pattern =
      "(parallel[ (set (reg:DF 32 $f0) (call (mem:SI (symbol_ref:SI (\"DoubleCall\"))) "
      "(const_int 16))) (clobber (reg:SI 31 ra)) ] ) "
      "(expr_list:REG_UNUSED (reg:DF 32 $f0) (nil))";
  call_insn.has_explicit_call_fusage = true;
  bb1.AddInsn(std::move(call_insn));
  bb1.successors = {2};
  pre_cfg.rpo_blocks.push_back(std::move(bb1));

  RtlBasicBlock bb2;
  bb2.id = 2;
  bb2.has_label = true;
  bb2.predecessors = {0, 1};
  bb2.AddPatternOnly(
      "(set (mem/v:DF (reg:DI 72)) (reg:DF 73)) "
      "(expr_list:REG_DEAD (reg:DI 72) (expr_list:REG_DEAD (reg:DF 73) (nil)))");
  bb2.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
  bb2.AddPatternOnly("(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");
  pre_cfg.rpo_blocks.push_back(std::move(bb2));

  hooks->ApplyCompilationProfile(prof);
  const SubfunctionBoundarySnapshot reload_snap = hooks->ExecuteSubfunctionBoundary(
      SubfunctionId::kReload, pre_cfg, {}, prof.optimize_level, prof.c_flags);
  // `setup_save_areas` allocated 16 bytes (`[16, 24)` for `$t0`, `[24, 32)` for `$f0`), even
  // though `[24, 32)` is never referenced in RTL!
  EXPECT_EQ(reload_snap.post_state.sideband.frame_size_bytes, 16);

  absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(reload_snap.post_state, prof);
  ASSERT_TRUE(lifted.ok()) << lifted.status();
  EXPECT_EQ(lifted->sideband.frame_size_bytes, 0);
  for (const auto& [p, nrefs] : lifted->sideband.reg_n_refs) {
    if (p >= 68 && nrefs > 0) {
      EXPECT_TRUE(lifted->sideband.reg_renumber.contains(p))
          << "Unexpected phantom pseudo synthesized for trailing caller-save gap: " << p;
    }
  }

  ReloadOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);
  const RightInverseResult sub_res = verifier.VerifySubfunctionBoundaryRightInverse(reload_snap);
  EXPECT_TRUE(sub_res.matches) << sub_res.diff_detail;
}

TEST_F(InvertReloadTest, RejectsNegativeFrameSizeAndDetectsMissingPhantomGapSynthesis) {
  // 1. Negative `frame_size_bytes` must be rejected with a non-OK `absl::Status`.
  RtlControlFlowGraph bad_frame_cfg;
  bad_frame_cfg.pass = RtlPassKind::kGreg;
  bad_frame_cfg.sideband.frame_size_bytes = -8;
  RtlBasicBlock bb0;
  bb0.id = 0;
  bb0.instructions = {"(set (reg:SI 2 v0) (const_int 0))"};
  bb0.SyncRtlInsnsFromInstructions();
  bad_frame_cfg.rpo_blocks.push_back(bb0);
  EXPECT_FALSE(InvertReload(bad_frame_cfg).ok());

  // 2. Omitting phantom-gap synthesis when an unreferenced 8-byte slot precedes an active spilled
  //    pseudo shifts the spilled pseudo's stack offset on replay and fails `RightInverseVerifier`.
  const CompilationProfile prof{2, {"-O2", "-mips2", "-mcpu=r4000"}, {}};
  RtlControlFlowGraph pre_cfg;
  pre_cfg.pass = RtlPassKind::kLreg;
  pre_cfg.sideband.frame_pointer_needed = false;
  pre_cfg.sideband.outgoing_args_size = 16;
  pre_cfg.sideband.frame_size_bytes = 0;
  pre_cfg.sideband.saved_gpr_regnos = {31};
  pre_cfg.sideband.max_regno = 74;
  // `72` is a phantom unallocated pseudo (`[16, 24)`), `73` is an active spilled pseudo (`[24,
  // 32)`).
  pre_cfg.sideband.reg_n_refs[72] = 2;
  pre_cfg.sideband.reg_live_length[72] = 2;
  pre_cfg.sideband.reg_n_refs[73] = 2;
  pre_cfg.sideband.reg_n_sets[73] = 1;
  pre_cfg.sideband.reg_n_deaths[73] = 1;
  pre_cfg.sideband.reg_live_length[73] = 4;
  pre_cfg.sideband.reg_n_calls_crossed[73] = 1;
  pre_cfg.sideband.basic_block_live_at_start[0] = {4, 29};

  RtlBasicBlock spill_bb;
  spill_bb.id = 0;
  spill_bb.AddPatternOnly(
      "(set (reg:SI 73) (plus:SI (reg:SI 4 a0) (const_int 1))) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  RtlInsn call_insn;
  call_insn.canonical_pattern =
      "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Helper\"))) (const_int 16))) "
      "(clobber (reg:SI 31 ra)) ] )";
  call_insn.has_explicit_call_fusage = true;
  spill_bb.AddInsn(std::move(call_insn));
  spill_bb.AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 73))) "
      "(expr_list:REG_DEAD (reg:SI 73) (nil))");
  spill_bb.AddPatternOnly("(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");
  pre_cfg.rpo_blocks.push_back(std::move(spill_bb));

  hooks->ApplyCompilationProfile(prof);
  const SubfunctionBoundarySnapshot reload_snap = hooks->ExecuteSubfunctionBoundary(
      SubfunctionId::kReload, pre_cfg, {}, prof.optimize_level, prof.c_flags);
  EXPECT_EQ(reload_snap.post_state.sideband.frame_size_bytes, 16);

  ReloadOnlyInverseProvider good_provider;
  RightInverseVerifier good_verifier(ctx, hooks, &good_provider);
  EXPECT_TRUE(good_verifier.VerifySubfunctionBoundaryRightInverse(reload_snap).matches)
      << good_verifier.VerifySubfunctionBoundaryRightInverse(reload_snap).diff_detail;

  class StripPhantomPseudosReloadProvider final : public SubfunctionInverseProvider {
   public:
    RtlControlFlowGraph InvertReload(const RtlControlFlowGraph& reload_cfg,
                                     const CompilationProfile& profile) const override {
      absl::StatusOr<RtlControlFlowGraph> res =
          ::rom_nom_nom::lifter::InvertReload(reload_cfg, profile);
      if (!res.ok()) {
        return {};
      }
      absl::flat_hash_set<int> rtl_regs;
      for (const RtlBasicBlock& blk : res->rpo_blocks) {
        for (const std::string& insn_s : blk.instructions) {
          if (auto pn = ParsePatternAndNotes(insn_s); pn.ok()) {
            pn->pattern.Visit([&](const RtlExpr& e) {
              if (e.IsPseudoReg()) {
                rtl_regs.insert(e.RegNo());
              }
            });
          }
        }
      }
      for (auto it = res->sideband.reg_n_refs.begin(); it != res->sideband.reg_n_refs.end();) {
        if (it->first >= 68 && !res->sideband.reg_renumber.contains(it->first) &&
            !rtl_regs.contains(it->first)) {
          res->sideband.reg_n_deaths.erase(it->first);
          res->sideband.reg_live_length.erase(it->first);
          res->sideband.reg_n_refs.erase(it++);
        } else {
          ++it;
        }
      }
      return *res;
    }
  };
  StripPhantomPseudosReloadProvider bad_provider;
  RightInverseVerifier bad_verifier(ctx, hooks, &bad_provider);
  EXPECT_FALSE(bad_verifier.VerifySubfunctionBoundaryRightInverse(reload_snap).matches);
}

TEST_F(InvertReloadTest,
       UnreferencedLocalAggregateGapCanonicallyAttributedToPhantomPseudoAndMatchesReload) {
  // Residual many-to-one ambiguity #4 (`non_invalidated_begin == 0`):
  // `char unused_buf[8];` is allocated at `starting_frame_offset` by
  // `stmt.c:expand_decl` (`snap.pre_state.sideband.frame_size_bytes == 8`) with
  // zero RTL occurrences in `.08.lreg`. In `.09.greg`, that unaccessed 8-byte
  // gap before spilled pseudos is bit-for-bit identical to an unallocated
  // phantom `alter_reg` pseudo slot. Verify `InvertReload` canonically
  // attributes the unaccessed 8-byte gap to a phantom spilled pseudo
  // (`lifted->sideband.frame_size_bytes == 0`) and satisfies $f(g(x)) = x$
  // across `SubfunctionId::kReload`.
  FunctionCompilationTrace trace = hooks->TraceForwardCompilation(
      "int ExternalStep(int x);\n"
      "int UnusedBufWithSpills(const int* p) {\n"
      "  char unused_buf[8];\n"
      "  int v0 = p[0], v1 = p[1], v2 = p[2], v3 = p[3], v4 = p[4], v5 = p[5];\n"
      "  int v6 = p[6], v7 = p[7], v8 = p[8], v9 = p[9], v10 = p[10];\n"
      "  int r = ExternalStep(v0 + v1);\n"
      "  return r + v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7 + v8 + v9 + v10;\n"
      "}\n",
      "UnusedBufWithSpills", {"-O2", "-mips2", "-mcpu=r4000"});

  const SubfunctionBoundarySnapshot* reload_snap = nullptr;
  for (const SubfunctionBoundarySnapshot& snap : trace.subfunction_snapshots) {
    if (snap.subfunction_id == SubfunctionId::kReload) {
      reload_snap = &snap;
      break;
    }
  }
  ASSERT_NE(reload_snap, nullptr);
  EXPECT_EQ(reload_snap->pre_state.sideband.frame_size_bytes, 8);
  EXPECT_GT(reload_snap->post_state.sideband.frame_size_bytes, 8);

  const CompilationProfile prof{reload_snap->optimize_level, reload_snap->c_flags,
                                reload_snap->gp_symbol_sizes};
  absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(reload_snap->post_state, prof);
  ASSERT_TRUE(lifted.ok()) << lifted.status();
  EXPECT_EQ(lifted->sideband.frame_size_bytes, 0);

  absl::flat_hash_set<int> rtl_pseudos;
  for (const RtlBasicBlock& blk : lifted->rpo_blocks) {
    for (const std::string& insn_s : blk.instructions) {
      if (auto pn = ParsePatternAndNotes(insn_s); pn.ok()) {
        pn->pattern.Visit([&](const RtlExpr& e) {
          if (e.IsPseudoReg()) {
            rtl_pseudos.insert(e.RegNo());
          }
        });
      }
    }
  }
  std::vector<int> unalloc_pseudos;
  std::vector<int> phantom_pseudos;
  for (const auto& [p, nrefs] : lifted->sideband.reg_n_refs) {
    if (p >= 68 && nrefs > 0 && !lifted->sideband.reg_renumber.contains(p)) {
      unalloc_pseudos.push_back(p);
      if (!rtl_pseudos.contains(p)) {
        phantom_pseudos.push_back(p);
      }
    }
  }
  std::sort(unalloc_pseudos.begin(), unalloc_pseudos.end());
  std::sort(phantom_pseudos.begin(), phantom_pseudos.end());
  ASSERT_FALSE(phantom_pseudos.empty());
  ASSERT_GT(unalloc_pseudos.size(), phantom_pseudos.size());
  EXPECT_EQ(phantom_pseudos.front(), unalloc_pseudos.front());

  ReloadOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);
  const RightInverseResult sub_res = verifier.VerifySubfunctionBoundaryRightInverse(*reload_snap);
  EXPECT_TRUE(sub_res.matches) << sub_res.diff_detail;
  hooks->ApplyCompilationProfile(prof);
  const RightInverseResult stage_res = verifier.VerifyReloadRightInverse(reload_snap->post_state);
  EXPECT_TRUE(stage_res.matches) << stage_res.diff_detail;
}

TEST_F(InvertReloadTest, UnifiesFlaggedUserVarCallerSaveWebAcrossCallAlongsideSpills) {
  // When a user variable `(reg/v:SI ...)` is allocated to a caller-saved hard register (`$v1 = 3`)
  // across a call, `caller-save.c:insert_save_restore` emits unflagged `(reg:SI 3 v1)` save/restore
  // instructions at the top of the frame. Because of the `/v` vs non-`/v` signature boundary,
  // `InvertAlterReg` keeps both the pre-call and post-call webs on physical hard register `3`.
  // `InvertReload` must unify the pre-call and post-call webs into a cross-call pseudo and strip
  // the 4-byte caller-save slot so all underlying 8-byte spill slots and their `REG_DEAD` `MEM`
  // notes lift cleanly without leaving raw `MEM` nodes in `REG_NOTES`.
  const std::vector<std::string> flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"};
  ctx->BeginFunction("harness_init");
  hooks->ApplyCompilationProfile({2, flags, {}});
  regclass_init();
  const FunctionCompilationTrace trace = hooks->TraceForwardCompilation(
      "int DispatchMany(int a, int b, int c, int d, int e, int f, int g, int h);\n"
      "int FlaggedCallerSavePlusSpills(const int* p, int seed) {\n"
      "  int x0 = p[0] + seed, x1 = p[1] ^ seed, x2 = p[2] - seed, x3 = p[3] + 1;\n"
      "  int x4 = p[4] + 2, x5 = p[5] + 3, x6 = p[6] + 4, x7 = p[7] + 5;\n"
      "  int x8 = p[8] + 6, x9 = p[9] + 7, x10 = p[10] + 8, x11 = p[11] + 9;\n"
      "  int x12 = p[12] + 10, x13 = p[13] + 11;\n"
      "  int c1 = DispatchMany(x0 + x1, x2 + x3, x4 + x5, x6 + x7,\n"
      "                        x8 ^ x9, x10 ^ x11, x12 - x13, x0 ^ x13);\n"
      "  int y = c1 + x0;\n"
      "  int c2 = DispatchMany(y, x1 + x2, x3 + x4, x5 + x6,\n"
      "                        x7 + x8, x9 + x10, x11 + x12, x13);\n"
      "  return c2 + x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8 + x9 + x10 + x11 + x12 + x13;\n"
      "}\n",
      "FlaggedCallerSavePlusSpills", flags);
  ASSERT_TRUE(trace.pass_snapshots.contains(RtlPassKind::kGreg));
  const RtlControlFlowGraph& greg_cfg = trace.pass_snapshots.at(RtlPassKind::kGreg);

  const RtlControlFlowGraph pre_alter = InvertAlterReg(greg_cfg, trace.stage0_input.profile, 72);
  ASSERT_FALSE(pre_alter.rpo_blocks.empty());
  const absl::StatusOr<RtlControlFlowGraph> pre_reload =
      InvertReload(pre_alter, trace.stage0_input.profile);
  ASSERT_TRUE(pre_reload.ok()) << pre_reload.status();
  EXPECT_EQ(pre_reload->sideband.frame_size_bytes, 0);

  // Verify zero `(expr_list:REG_DEAD (mem:...))` stack notes remain in `pre_reload`.
  for (const RtlBasicBlock& blk : pre_reload->rpo_blocks) {
    for (const std::string& s : blk.instructions) {
      auto pn = ParsePatternAndNotes(s);
      ASSERT_TRUE(pn.ok()) << pn.status();
      for (const RtlRegNote& note : pn->reg_notes) {
        if (note.kind == RtlMachineMode::kRegDead) {
          EXPECT_FALSE(note.datum.IsMem()) << "Unlifted MEM REG_DEAD note left in: " << s;
        }
      }
    }
  }

  const SubfunctionBoundarySnapshot* reload_snap = nullptr;
  for (const SubfunctionBoundarySnapshot& snap : trace.subfunction_snapshots) {
    if (snap.subfunction_id == SubfunctionId::kReload) {
      reload_snap = &snap;
      break;
    }
  }
  ASSERT_NE(reload_snap, nullptr);

  ReloadOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);
  const RightInverseResult sub_res = verifier.VerifySubfunctionBoundaryRightInverse(*reload_snap);
  EXPECT_TRUE(sub_res.matches) << sub_res.diff_detail;
  hooks->ApplyCompilationProfile(trace.stage0_input.profile);
  const RightInverseResult vres = verifier.VerifyReloadRightInverse(reload_snap->post_state);
  EXPECT_TRUE(vres.matches) << vres.diff_detail;

  // Also verify that forward `kReload -> kAlterReg` replay from `*pre_reload`
  // reproduces `greg_cfg` exactly.
  const CompilationProfile& prof = trace.stage0_input.profile;
  ctx->BeginFunction("replay_flagged_caller_save");
  hooks->ApplyCompilationProfile(prof);
  regclass_init();
  RtlControlFlowGraph replayed =
      hooks
          ->ExecuteSubfunctionBoundary(SubfunctionId::kReload, *pre_reload, {}, prof.optimize_level,
                                       prof.c_flags, prof.gp_symbol_sizes)
          .post_state;
  replayed =
      hooks
          ->ExecuteSubfunctionBoundary(SubfunctionId::kAlterReg, replayed, {}, prof.optimize_level,
                                       prof.c_flags, prof.gp_symbol_sizes)
          .post_state;
  const RtlCfgPassComparison cmp = replayed.CompareAgainst(greg_cfg);
  EXPECT_TRUE(cmp.MatchesExactly()) << cmp.mismatch_detail;
}

TEST_F(InvertReloadTest, PreservesPhysicalHiLoClobberAtO0WhenHiLoLiveAcrossNonClobberInsns) {
  // At `-O0`, when `hi` (`64`) / `lo` (`65`) is explicitly live across non-clobber instructions in
  // the block (e.g. `-O0` `divmodsi4` quotient + remainder extraction), `(clobber (reg:SI 66
  // accum))` / physical `hi`/`lo` operands must NOT be rewritten into `(clobber (scratch:SI))`
  // where `stupid_life_analysis` marks `hi`/`lo` live.
  const std::vector<std::string> o0_flags = {"-O0", "-mips2", "-mcpu=r4000", "-Wa,-g"};
  ctx->BeginFunction("harness_init");
  hooks->ApplyCompilationProfile({0, o0_flags, {}});
  regclass_init();
  const FunctionCompilationTrace trace = hooks->TraceForwardCompilation(
      "int DivAndModO0(int a, int b) {\n"
      "  int q = a / b;\n"
      "  int r = a % b;\n"
      "  return q + r;\n"
      "}\n",
      "DivAndModO0", o0_flags);

  ReloadOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);
  bool found_reload = false;
  for (const SubfunctionBoundarySnapshot& snap : trace.subfunction_snapshots) {
    if (snap.subfunction_id == SubfunctionId::kReload) {
      found_reload = true;
      const RightInverseResult sub_res = verifier.VerifySubfunctionBoundaryRightInverse(snap);
      EXPECT_TRUE(sub_res.matches) << sub_res.diff_detail;
      hooks->ApplyCompilationProfile({0, o0_flags, {}});
      const RightInverseResult stage_res = verifier.VerifyReloadRightInverse(snap.post_state);
      EXPECT_TRUE(stage_res.matches) << stage_res.diff_detail;
    }
  }
  EXPECT_TRUE(found_reload);
}

TEST_F(InvertReloadTest,
       MdConsumerRegDeadOrderAndMultiStepBitfieldRmwChainSatisfyFreshReloadRightInverse) {
  ReloadOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);

  auto verify_trace_reload_and_fresh_greg_replay =
      [&](const FunctionCompilationTrace& trace) -> RtlControlFlowGraph {
    bool found_reload = false;
    for (const SubfunctionBoundarySnapshot& snap : trace.subfunction_snapshots) {
      if (snap.subfunction_id == SubfunctionId::kReload) {
        found_reload = true;
        const RightInverseResult sub_res = verifier.VerifySubfunctionBoundaryRightInverse(snap);
        EXPECT_TRUE(sub_res.matches) << sub_res.diff_detail;
        hooks->ApplyCompilationProfile(trace.stage0_input.profile);
        const RightInverseResult vres = verifier.VerifyReloadRightInverse(snap.post_state);
        EXPECT_TRUE(vres.matches) << vres.diff_detail;
      }
    }
    EXPECT_TRUE(found_reload);

    const CompilationProfile prof = EffectiveStage0Profile(trace.stage0_input);
    const RtlControlFlowGraph y0 = InvertFinalAndGasFunction(trace.stage0_input);
    const RtlControlFlowGraph y1 = InvertPass01DbrSchedule(y0, prof);
    const RtlControlFlowGraph y2 = InvertPass02Jump2CrossJump(y1, prof);
    const RtlControlFlowGraph fresh_greg = InvertPass03Sched2PostReload(y2, prof);
    const RtlControlFlowGraph pre_alter = InvertAlterReg(fresh_greg, prof, 72);
    hooks->ApplyCompilationProfile(prof);
    const RightInverseResult fresh_reload_res = verifier.VerifyReloadRightInverse(pre_alter);
    EXPECT_TRUE(fresh_reload_res.matches) << fresh_reload_res.diff_detail;
    const absl::StatusOr<RtlControlFlowGraph> pre_reload = InvertReload(pre_alter, prof);
    EXPECT_TRUE(pre_reload.ok()) << pre_reload.status();
    if (!pre_reload.ok()) {
      return RtlControlFlowGraph{};
    }

    ctx->BeginFunction("replay_fresh_greg");
    hooks->ApplyCompilationProfile(prof);
    regclass_init();
    ctx->MaterializeFromCfg(*pre_reload);
    {
      std::string bad_insn;
      EXPECT_TRUE(hooks->ValidateMaterializedInsnsRecognizable(&bad_insn)) << bad_insn;
    }
    RtlControlFlowGraph replayed =
        hooks
            ->ExecuteSubfunctionBoundary(SubfunctionId::kReload, *pre_reload, {},
                                         prof.optimize_level, prof.c_flags, prof.gp_symbol_sizes)
            .post_state;
    replayed =
        hooks
            ->ExecuteSubfunctionBoundary(SubfunctionId::kAlterReg, replayed, {},
                                         prof.optimize_level, prof.c_flags, prof.gp_symbol_sizes)
            .post_state;
    EXPECT_EQ(replayed.sideband.frame_pointer_needed, fresh_greg.sideband.frame_pointer_needed);
    EXPECT_EQ(replayed.sideband.outgoing_args_size, fresh_greg.sideband.outgoing_args_size);

    constexpr SubfunctionId kPostAlterSubs[] = {
        SubfunctionId::kScheduleBlockSched2,  SubfunctionId::kDoCrossJump,
        SubfunctionId::kFillSimpleDelaySlots, SubfunctionId::kFillEagerDelaySlots,
        SubfunctionId::kRelaxDelaySlots,      SubfunctionId::kMakeReturnInsns,
    };
    for (SubfunctionId sub : kPostAlterSubs) {
      replayed = hooks
                     ->ExecuteSubfunctionBoundary(sub, replayed, {}, prof.optimize_level,
                                                  prof.c_flags, prof.gp_symbol_sizes)
                     .post_state;
    }
    hooks->ApplyCompilationProfile(prof);
    ctx->MaterializeFromCfg(replayed);
    const std::string combined_asm = hooks->RunFinal();
    const Stage0FunctionInput actual_stage0 = hooks->RunGasMdAssembleWithMetadata(combined_asm);
    const std::string stage0_diff =
        CompareStage0ReplayResult(trace.stage0_input, actual_stage0, combined_asm);
    EXPECT_TRUE(stage0_diff.empty()) << stage0_diff;
    return *pre_reload;
  };

  // 1. MD (`65 lo`) input-reload / promotion must rewrite `REG_DEAD (reg:SI 65 lo)` in-place on
  //    the consumer instruction so its `REG_NOTES` list order before `REG_EQUAL` / sibling
  //    `REG_DEAD` notes matches `flow` + `reload`.
  {
    const std::vector<std::string> flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"};
    ctx->BeginFunction("harness_init");
    hooks->ApplyCompilationProfile({2, flags, {}});
    regclass_init();
    const FunctionCompilationTrace trace = hooks->TraceForwardCompilation(
        "int MulAccumConsumerNoteOrder(int a, int b, int c) {\n"
        "  int p = a * b;\n"
        "  return (p + c) ^ c;\n"
        "}\n",
        "MulAccumConsumerNoteOrder", flags);
    verify_trace_reload_and_fresh_greg_replay(trace);
  }

  // 2. Multi-step bitfield RMW chain (`load -> and -> ior`) where `load` and `and` are single-block
  //    and `ior` spans a diamond branch must coalesce the entire 3-step RMW web cleanly.
  {
    const std::vector<std::string> flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"};
    ctx->BeginFunction("harness_init");
    hooks->ApplyCompilationProfile({2, flags, {}});
    regclass_init();
    const FunctionCompilationTrace trace = hooks->TraceForwardCompilation(
        "struct Packet { unsigned int kind : 3; unsigned int len : 13; unsigned int tag : 16; };\n"
        "void EncodePacket(struct Packet* pkt, unsigned int kind, unsigned int len, int clamp) {\n"
        "  if (clamp && len > 1024u) len = 1024u;\n"
        "  pkt->kind = kind;\n"
        "  pkt->len = len;\n"
        "}\n",
        "EncodePacket", flags);
    const RtlControlFlowGraph encode_pre_reload = verify_trace_reload_and_fresh_greg_replay(trace);
    absl::flat_hash_map<int, int> pseudo_rmw_ops_mask;
    for (const RtlBasicBlock& blk : encode_pre_reload.rpo_blocks) {
      for (const std::string& insn_s : blk.instructions) {
        absl::StatusOr<RtlPatternAndNotes> pn = ParsePatternAndNotes(insn_s);
        if (!pn.ok() || pn->pattern.op != RtlOp::kSet || pn->pattern.children.size() < 2) {
          continue;
        }
        const RtlExpr& dst = pn->pattern.children[0];
        const RtlExpr& src = pn->pattern.children[1];
        if (dst.op != RtlOp::kReg || dst.RegNo() < 68) {
          continue;
        }
        const int regno = dst.RegNo();
        if (src.IsMem()) {
          pseudo_rmw_ops_mask[regno] |= 1;
        } else if (src.op == RtlOp::kAnd) {
          pseudo_rmw_ops_mask[regno] |= 2;
        } else if (src.op == RtlOp::kIor) {
          pseudo_rmw_ops_mask[regno] |= 4;
        }
      }
    }
    bool found_coalesced_rmw_web = false;
    for (const auto& [regno, mask] : pseudo_rmw_ops_mask) {
      if (mask == 7) {
        found_coalesced_rmw_web = true;
      }
    }
    EXPECT_TRUE(found_coalesced_rmw_web) << encode_pre_reload.FormatSummary();
  }

  // 3. `-O0 -mips1` GP32 64-bit zero store (`*dst = 0LL`) folds `reload`'s two-word zero
  //    materialization scratch back into `(set (mem:DI ...) (const_int 0))` cleanly.
  {
    const std::vector<std::string> flags = {"-O0", "-mips1", "-Wa,-g"};
    ctx->BeginFunction("harness_init");
    hooks->ApplyCompilationProfile({0, flags, {}});
    regclass_init();
    const FunctionCompilationTrace trace = hooks->TraceForwardCompilation(
        "long long StoreZeroAndAddPair(long long* dst, long long a, long long b) {\n"
        "  *dst = 0LL;\n"
        "  return a + b;\n"
        "}\n",
        "StoreZeroAndAddPair", flags);
    const RtlControlFlowGraph zero_pre_reload = verify_trace_reload_and_fresh_greg_replay(trace);
    bool saw_direct_di_zero_store = false;
    for (const RtlBasicBlock& blk : zero_pre_reload.rpo_blocks) {
      for (const std::string& insn_s : blk.instructions) {
        absl::StatusOr<RtlPatternAndNotes> pn = ParsePatternAndNotes(insn_s);
        if (pn.ok() && pn->pattern.IsSet() && pn->pattern.SetDest().IsMem() &&
            pn->pattern.SetDest().mode == RtlMachineMode::kDi &&
            pn->pattern.SetSrc().IsConstInt() && pn->pattern.SetSrc().int_val == 0) {
          saw_direct_di_zero_store = true;
        }
      }
    }
    EXPECT_TRUE(saw_direct_di_zero_store) << zero_pre_reload.FormatSummary();
  }

  // 4. First-insn `movstrsi` scratch recovery (`RestorePreReloadMatchScratchConflicts` via
  //    `local_alloc_model`) with dead `dst_base` / `src_base` (`$4 a0`, `$5 a1`) when `sched1`
  //    has not split `movstrsi_internal` prior to `reload`, plus cross-class `SFmode` GPR incoming
  //    parameter fresh Stage 4 right-inverse (Stage 5 `optimize_reg_copy_1` verified separately in
  //    `invert_update_equiv_regs_test.cc`).
  {
    const std::vector<std::string> mips1_nosched1_flags = {"-O2", "-fno-schedule-insns", "-mips1",
                                                           "-Wa,-g"};
    const CompilationProfile mips1_nosched1_prof{2, mips1_nosched1_flags, {}};
    ctx->BeginFunction("harness_init");
    hooks->ApplyCompilationProfile(mips1_nosched1_prof);
    regclass_init();

    const FunctionCompilationTrace movstr_trace = hooks->TraceForwardCompilation(
        "struct S16 { int a, b, c, d; };\n"
        "void CopyS16(struct S16* dst, const struct S16* src) {\n"
        "  *dst = *src;\n"
        "}\n",
        "CopyS16", mips1_nosched1_flags);
    bool checked_movstr_reload = false;
    for (const SubfunctionBoundarySnapshot& snap : movstr_trace.subfunction_snapshots) {
      if (snap.subfunction_id != SubfunctionId::kReload) {
        continue;
      }
      checked_movstr_reload = true;
      const RightInverseResult sub_res = verifier.VerifySubfunctionBoundaryRightInverse(snap);
      EXPECT_TRUE(sub_res.matches) << sub_res.diff_detail;
      hooks->ApplyCompilationProfile(mips1_nosched1_prof);
      const RightInverseResult vres = verifier.VerifyReloadRightInverse(snap.post_state);
      EXPECT_TRUE(vres.matches) << vres.diff_detail;
      const absl::StatusOr<RtlControlFlowGraph> movstr_pre_reload =
          InvertReload(snap.post_state, mips1_nosched1_prof);
      ASSERT_TRUE(movstr_pre_reload.ok()) << movstr_pre_reload.status();
      EXPECT_NE(movstr_pre_reload->rpo_blocks[0].instructions[0].find("(clobber (reg:SI 4 a0))"),
                std::string::npos)
          << movstr_pre_reload->FormatSummary();
      EXPECT_NE(movstr_pre_reload->rpo_blocks[0].instructions[0].find("(clobber (reg:SI 5 a1))"),
                std::string::npos)
          << movstr_pre_reload->FormatSummary();
    }
    EXPECT_TRUE(checked_movstr_reload);

    const std::vector<std::string> flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"};
    ctx->BeginFunction("harness_init");
    hooks->ApplyCompilationProfile({2, flags, {}});
    regclass_init();

    const FunctionCompilationTrace cross_cls_trace = hooks->TraceForwardCompilation(
        "float CrossClassSecondFloatArg(int tag, float x, float* out) {\n"
        "  float y = x + 2.0f;\n"
        "  if (tag > 0) *out = x;\n"
        "  return y;\n"
        "}\n",
        "CrossClassSecondFloatArg", flags);
    verify_trace_reload_and_fresh_greg_replay(cross_cls_trace);
  }
}

TEST_F(InvertReloadTest, FoldsInheritedReloadInputMoveAndMdOutputReloadInSelfLoop) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000"}, {}};

  // 1. Positive (`reload1.c:5186-5258`, `reload1.c:6583`):
  //    - Widening `mult:DI` (`=x`) output reload into spilled `DI` slot
  //      `[sp+0]` via secondary spill reg `$16 s0`, with `sched2`-interleaved
  //      loads inside the `mult -> mfhi` window and `sw $16, 0($sp)` sunk past them;
  //    - Followed by an inherited spill-reg copy `(set (reg:DI 83) (reg:DI 16 s0))`
  //      feeding a `plus:DI` that overwrites `r83`, separated by an independent
  //      `(set (reg:DI 84) (reg:DI 64 hi))` reload (`sched2`-interleaved).
  //    Verify:
  //    (a) `FoldInheritedReloadInputMoves` folds `(set r83 P_spill)` into `plus:DI`;
  //    (b) `FoldMdOutputReloads` folds `(set P_spill (reg:DI 64 hi))` into `mult:DI`
  //        even inside a self-loop block with a second multi-use `mult:DI`;
  //    (c) Stage 4 does NOT inject Stage 0 `/s/u` memory alias flags (those are
  //        owned and tested in Stage 0 `sched_stage0_attribution_test.cc`).
  auto build_md_spill_cfg = [](bool add_preceding_varying_store, bool add_extra_read_of_r83) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.max_regno = 88;
    cfg.sideband.reg_renumber = {
        {78, 12}, {79, 11}, {80, 3}, {81, 2}, {82, 2}, {83, 2}, {84, 4}, {85, 6}, {86, 8}, {87, 13},
    };
    {
      RtlBasicBlock b0;
      b0.id = 0;
      b0.has_label = false;
      b0.instructions = {
          "(set (reg:SI 79) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
          "(set (reg:SI 78) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
          "(set (reg:SI 87) (reg:SI 6 a2)) (expr_list:REG_DEAD (reg:SI 6 a2) (nil))",
          "(set (reg:DI 86) (const_int 0))",
      };
      b0.successors = {1};
      cfg.rpo_blocks.push_back(std::move(b0));
    }
    std::vector<std::string> b1_insns;
    if (add_preceding_varying_store) {
      b1_insns.push_back("(set (mem:SI (reg:SI 87)) (const_int 1))");
    }
    b1_insns.push_back("(set (reg:SI 80) (mem:SI (reg:SI 79)))");
    b1_insns.push_back("(set (reg:SI 81) (plus:SI (reg:SI 80) (const_int 3)))");
    b1_insns.push_back(
        "(parallel[ (set (reg:DI 64 hi) (mult:DI (sign_extend:DI (reg:SI 80)) "
        "(sign_extend:DI (reg:SI 81)))) (clobber (reg:SI 66 accum)) ] ) "
        "(expr_list:REG_DEAD (reg:SI 80) (expr_list:REG_DEAD (reg:SI 81) "
        "(expr_list:REG_UNUSED (reg:SI 66 accum) (nil))))");
    b1_insns.push_back("(set (reg:SI 80) (mem:SI (reg:SI 78)))");
    b1_insns.push_back("(set (reg:SI 4 a0) (mem:SI (reg:SI 78)))");
    b1_insns.push_back("(set (reg:DI 16 s0) (reg:DI 64 hi))");
    b1_insns.push_back("(set (reg:SI 82) (plus:SI (reg:SI 4 a0) (const_int 5)))");
    b1_insns.push_back(
        "(parallel[ (set (reg:DI 64 hi) (mult:DI (zero_extend:DI (reg:SI 4 a0)) "
        "(zero_extend:DI (reg:SI 82)))) (clobber (reg:SI 66 accum)) ] ) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 82) "
        "(expr_list:REG_UNUSED (reg:SI 66 accum) (nil))))");
    b1_insns.push_back("(set (reg:DI 83) (reg:DI 16 s0))");
    b1_insns.push_back(
        "(set (mem:DI (reg:SI 29 sp)) (reg:DI 16 s0)) (expr_list:REG_DEAD (reg:DI 16 s0) (nil))");
    b1_insns.push_back("(set (reg:DI 84) (reg:DI 64 hi))");
    if (add_extra_read_of_r83) {
      b1_insns.push_back("(set (mem:DI (reg:SI 87)) (reg:DI 83))");
    }
    b1_insns.push_back(
        "(parallel[ (set (reg:DI 83) (plus:DI (reg:DI 83) (reg:DI 84))) "
        "(clobber (reg:SI 85)) ] ) (expr_list:REG_UNUSED (reg:SI 85) (nil))");
    b1_insns.push_back(
        "(set (reg:DI 86) (xor:DI (reg:DI 86) (reg:DI 83))) "
        "(expr_list:REG_DEAD (reg:DI 83) (nil))");
    b1_insns.push_back(
        "(set (reg:DI 86) (xor:DI (reg:DI 86) (reg:DI 84))) "
        "(expr_list:REG_DEAD (reg:DI 84) (nil))");
    b1_insns.push_back(
        "(set (pc) (if_then_else (ne:SI (reg:SI 7 a3) (const_int 0)) (label_ref L0) (pc)))");
    {
      RtlBasicBlock b1;
      b1.id = 1;
      b1.has_label = true;
      b1.instructions = std::move(b1_insns);
      b1.successors = {1, 2};
      cfg.rpo_blocks.push_back(std::move(b1));
    }
    {
      RtlBasicBlock b2;
      b2.id = 2;
      b2.has_label = true;
      b2.instructions = {
          "(set (reg/i:DI 2 v0) (reg:DI 86)) (expr_list:REG_DEAD (reg:DI 86) (nil))",
          "(use (reg/i:DI 2 v0))",
      };
      cfg.rpo_blocks.push_back(std::move(b2));
    }
    for (auto& blk : cfg.rpo_blocks) {
      blk.SyncRtlInsnsFromInstructions();
    }
    return cfg;
  };

  {
    const absl::StatusOr<RtlControlFlowGraph> pos =
        InvertReload(build_md_spill_cfg(/*add_preceding_varying_store=*/false,
                                        /*add_extra_read_of_r83=*/false),
                     o2_prof);
    ASSERT_TRUE(pos.ok()) << pos.status();
    const std::string summary = pos->FormatSummary();
    EXPECT_EQ(summary.find("(reg:DI 64 hi)"), std::string::npos) << summary;
    EXPECT_EQ(summary.find("(set (reg:DI 83) (reg:DI 88))"), std::string::npos) << summary;
    EXPECT_NE(summary.find("(plus:DI (reg:DI 88) (reg:DI 84))"), std::string::npos) << summary;
    // Stage 4 must NOT synthesize Stage 0 `/s/u` memory alias flags.
    EXPECT_EQ(summary.find("mem/s/u:"), std::string::npos) << summary;
  }

  // 2. Negative: when an intervening instruction reads `r83` before `plus:DI`
  //    overwrites `r83`, `FoldInheritedReloadInputMoves` must NOT delete
  //    `(set r83 P_spill)`.
  {
    const absl::StatusOr<RtlControlFlowGraph> neg =
        InvertReload(build_md_spill_cfg(/*add_preceding_varying_store=*/true,
                                        /*add_extra_read_of_r83=*/true),
                     o2_prof);
    ASSERT_TRUE(neg.ok()) << neg.status();
    const std::string summary = neg->FormatSummary();
    EXPECT_NE(summary.find("(set (reg:DI 83) (reg:DI 88))"), std::string::npos) << summary;
    EXPECT_EQ(summary.find("mem/s/u:"), std::string::npos) << summary;
  }
}

TEST_F(InvertReloadTest, RestoresMatchScratchEarlyclobberConflictsViaLocalAllocModel) {
  // Mirrors `local-alloc.c:1370-1417, 2073-2217` + `reload.c:3146-3218` +
  // `reload1.c:2441-2450, 6254-6276`: in an unlabeled entry block where insn 0
  // is `ffssi2` (`config/mips/mips.md:1596-1600`, two `"=&d"` earlyclobber
  // scratches) with dying input `$4 a0`, `block_alloc` omits
  // `basic_block_live_at_start` from `regs_live_at[1]` and assigns `$3`/`$4`
  // (`$2` occupied by dest). `reload` detects the `$4` earlyclobber conflict,
  // replaces `(clobber (reg:SI 4 a0))` with reload scratch `$16 s0`, and marks
  // `$16` live in `saved_gpr_regnos`.
  const CompilationProfile o2_prof{2, {"-O2", "-mips1"}, {}};
  auto build_ffs_cfg = [](bool prepend_insn) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.max_regno = 72;
    cfg.sideband.saved_gpr_regnos = {16};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.has_label = false;
    if (prepend_insn) {
      b0.instructions.push_back("(set (reg:SI 8 t0) (const_int 1))");
    }
    b0.instructions.push_back(
        "(parallel[ (set (reg/i:SI 2 v0) (ffs:SI (reg:SI 4 a0))) "
        "(clobber (reg:SI 3 v1)) (clobber (reg:SI 16 s0)) ] ) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) "
        "(expr_list:REG_UNUSED (reg:SI 3 v1) "
        "(expr_list:REG_UNUSED (reg:SI 16 s0) (nil))))");
    b0.instructions.push_back("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks.push_back(std::move(b0));
    return cfg;
  };

  // Positive: first insn (`insn_number == 1`) restores `$4 a0` from
  // `local_alloc_model` AND records `$16 s0` in `reversed_reload_regs` so
  // `PruneReloadMarkedRegsEverLive` removes `$16` from `saved_gpr_regnos`.
  {
    const absl::StatusOr<RtlControlFlowGraph> lifted =
        InvertReload(build_ffs_cfg(/*prepend_insn=*/false), o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_NE(lifted->rpo_blocks[0].instructions[0].find("(clobber (reg:SI 4 a0))"),
              std::string::npos)
        << lifted->FormatSummary();
    EXPECT_EQ(lifted->rpo_blocks[0].instructions[0].find("(clobber (reg:SI 16 s0))"),
              std::string::npos)
        << lifted->FormatSummary();
    EXPECT_TRUE(lifted->sideband.saved_gpr_regnos.empty());
  }

  // Negative 1: when a preceding insn runs first (`insn_number == 2`),
  // `regs_live_at[3]` records `$4 a0` live across `ffssi2`, so
  // `local_alloc_model` never assigns `$4 a0` to the scratch and `$16 s0`
  // remains untouched in the `PARALLEL` clobber.
  {
    const absl::StatusOr<RtlControlFlowGraph> lifted =
        InvertReload(build_ffs_cfg(/*prepend_insn=*/true), o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_NE(lifted->rpo_blocks[0].instructions[1].find("(clobber (reg:SI 16 s0))"),
              std::string::npos)
        << lifted->FormatSummary();
    EXPECT_EQ(lifted->rpo_blocks[0].instructions[1].find("(clobber (reg:SI 4 a0))"),
              std::string::npos)
        << lifted->FormatSummary();
  }

  // Negative 2: non-earlyclobber `mulsi3_r4000` (`config/mips/mips.md:860-866`,
  // 3 clobbers `=h`, `=l`, `=a`) has no `"&"` scratch constraints and must remain untouched.
  {
    RtlControlFlowGraph mul_cfg;
    mul_cfg.pass = RtlPassKind::kGreg;
    mul_cfg.sideband.max_regno = 72;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.has_label = false;
    b0.instructions = {
        "(parallel[ (set (reg/i:SI 2 v0) (mult:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] ) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
        "(use (reg/i:SI 2 v0))",
    };
    b0.SyncRtlInsnsFromInstructions();
    mul_cfg.rpo_blocks.push_back(std::move(b0));
    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(mul_cfg, o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_NE(lifted->rpo_blocks[0].instructions[0].find("(clobber (reg:SI 64 hi))"),
              std::string::npos)
        << lifted->FormatSummary();
  }
}

TEST_F(InvertReloadTest, ReconstructsSubregReloadsForSpilledPseudosAndCrossBankFprToGpr) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000"}, {}};
  const CompilationProfile o2_nocs_prof{
      2, {"-O2", "-fno-caller-saves", "-mips2", "-mcpu=r4000"}, {}};
  ReloadOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);

  // 1. Spilled `QImode` pseudo input + output `SUBREG` reloads
  //    (`reload.c:818-884, 922-972, 5027, 5189-5195`, `config/mips/mips.h:1163`):
  //    keep `r72` (`QImode`, `reg_renumber == -1`) live across a `CALL` while
  //    every callee-saved GPR (`$16..$23, $30`) is live so `retry_global_alloc`
  //    cannot re-allocate `r72` to a hard reg. Explicit `(subreg:SI (reg:QI r_rel) 0)`
  //    output and input reloads fold to `(subreg:SI (reg:QI p) 0)` and satisfy
  //    live `VerifyReloadRightInverse`.
  {
    RtlControlFlowGraph pre_cfg;
    pre_cfg.pass = RtlPassKind::kLreg;
    pre_cfg.sideband.max_regno = 83;
    pre_cfg.sideband.outgoing_args_size = 16;
    pre_cfg.sideband.frame_pointer_needed = true;
    pre_cfg.sideband.reg_renumber = {
        {72, -1}, {73, 16}, {74, 17}, {75, 18}, {76, 19},
        {77, 20}, {78, 21}, {79, 22}, {80, 23}, {81, 3},
    };
    pre_cfg.rpo_blocks.resize(1);
    pre_cfg.rpo_blocks[0].id = 0;
    for (int i = 0; i < 8; ++i) {
      pre_cfg.rpo_blocks[0].AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (const_int %d))", 73 + i, i + 1));
    }
    pre_cfg.rpo_blocks[0].AddPatternOnly(
        "(set (subreg:SI (reg:QI 72) 0) (plus:SI (reg:SI 4 a0) (const_int 5))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    pre_cfg.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (call (mem:QI (symbol_ref:SI (\"callee\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    pre_cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 81) (and:SI (subreg:SI (reg:QI 72) 0) (const_int 15))) "
        "(expr_list:REG_DEAD (reg:QI 72) (nil))");
    for (int i = 0; i < 8; ++i) {
      pre_cfg.rpo_blocks[0].AddPatternOnly(
          absl::StrFormat("(set (reg:SI 81) (plus:SI (reg:SI 81) (reg:SI %d))) "
                          "(expr_list:REG_DEAD (reg:SI %d) (nil))",
                          73 + i, 73 + i));
    }
    pre_cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (reg:SI 81)) (expr_list:REG_DEAD (reg:SI 81) (nil))");
    pre_cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    ctx->BeginFunction("subreg_spilled_qi_fwd");
    hooks->ApplyCompilationProfile(o2_nocs_prof);
    regclass_init();
    const SubfunctionBoundarySnapshot snap = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kReload, pre_cfg, {}, o2_nocs_prof.optimize_level, o2_nocs_prof.c_flags);
    ASSERT_FALSE(snap.post_state.rpo_blocks.empty());

    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(snap.post_state, o2_nocs_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    const std::string summary = lifted->FormatSummary();
    EXPECT_NE(summary.find("(set (subreg:SI (reg:QI "), std::string::npos) << summary;
    EXPECT_NE(summary.find("(and:SI (subreg:SI (reg:QI "), std::string::npos) << summary;
    EXPECT_EQ(summary.find("(mem:QI (plus:SI (reg:SI 30"), std::string::npos) << summary;

    ctx->BeginFunction("subreg_spilled_qi_verify");
    hooks->ApplyCompilationProfile(o2_nocs_prof);
    regclass_init();
    const RightInverseResult vres = verifier.VerifyReloadRightInverse(snap.post_state);
    EXPECT_TRUE(vres.matches) << vres.diff_detail;
  }

  // 2. Post-`final.c:2095` `alter_subreg`-collapsed paradoxical `QImode` spilled
  //    output + input reloads (`(set (reg:SI 3 v1) <arith>)` +
  //    `(set (mem:QI [sp+7]) (reg:QI 3 v1)) (REG_DEAD v1)` and
  //    `(set (reg:QI 6 a2) (mem:QI [sp+7]))` + `(plus:SI (reg:SI 6 a2) ...)`).
  {
    RtlControlFlowGraph collapsed_cfg;
    collapsed_cfg.pass = RtlPassKind::kGreg;
    collapsed_cfg.sideband.frame_size_bytes = 8;
    collapsed_cfg.sideband.outgoing_args_size = 0;
    collapsed_cfg.sideband.max_regno = 72;
    collapsed_cfg.rpo_blocks.resize(1);
    collapsed_cfg.rpo_blocks[0].id = 0;
    collapsed_cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 3 v1) (plus:SI (reg:SI 4 a0) (const_int 7))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    collapsed_cfg.rpo_blocks[0].AddPatternOnly(
        "(set (mem:QI (plus:SI (reg:SI 29 sp) (const_int 7))) (reg:QI 3 v1)) "
        "(expr_list:REG_DEAD (reg:QI 3 v1) (nil))");
    collapsed_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 3 v1) (const_int 0))");
    collapsed_cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:QI 6 a2) (mem:QI (plus:SI (reg:SI 29 sp) (const_int 7))))");
    collapsed_cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 6 a2) (reg:SI 3 v1))) "
        "(expr_list:REG_DEAD (reg:SI 6 a2) (expr_list:REG_DEAD (reg:SI 3 v1) (nil)))");
    collapsed_cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(collapsed_cfg, o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    const std::string summary = lifted->FormatSummary();
    EXPECT_NE(summary.find("(set (subreg:SI (reg:QI 72) 0) (plus:SI"), std::string::npos)
        << summary;
    EXPECT_NE(summary.find("(plus:SI (subreg:SI (reg:QI 72) 0) (reg:SI 73))"), std::string::npos)
        << summary;
    EXPECT_EQ(summary.find("(mem:QI "), std::string::npos) << summary;
  }

  // Negative 1: when wider `(reg:SI 3 v1)` is STILL read as `SImode` after
  // `(set (mem:QI [sp+7]) (reg:QI 3 v1))`, Pass 2 must NOT collapse it to a
  // paradoxical `(subreg:SI (reg:QI 72) 0)` write (which would lose upper bits).
  {
    RtlControlFlowGraph live_wide_cfg;
    live_wide_cfg.pass = RtlPassKind::kGreg;
    live_wide_cfg.sideband.frame_size_bytes = 8;
    live_wide_cfg.sideband.outgoing_args_size = 0;
    live_wide_cfg.sideband.max_regno = 72;
    live_wide_cfg.rpo_blocks.resize(1);
    live_wide_cfg.rpo_blocks[0].id = 0;
    live_wide_cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 3 v1) (plus:SI (reg:SI 4 a0) (const_int 7))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    live_wide_cfg.rpo_blocks[0].AddPatternOnly(
        "(set (mem:QI (plus:SI (reg:SI 29 sp) (const_int 7))) (reg:QI 3 v1))");
    live_wide_cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 3 v1) (const_int 9))) "
        "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
    live_wide_cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(live_wide_cfg, o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    const std::string summary = lifted->FormatSummary();
    EXPECT_EQ(summary.find("(subreg:SI (reg:QI "), std::string::npos) << summary;
    EXPECT_NE(summary.find("(set (reg:SI 3 v1) (plus:SI"), std::string::npos) << summary;
  }

  // 3. Cross-bank FPR->GPR `SUBREG` input & output reloads
  //    (`reload.c:840-854, 893-913, 933-944, 981-1002, 5168-5180`):
  //    positive verifies both input `(subreg:SI (reg:SF p_fpr) 0)` and output
  //    `(set (subreg:SI (reg:SF p_fpr) 0) ...)` fold cleanly and pass live
  //    `VerifyReloadRightInverse`; negative verifies non-dead GPR copy is kept.
  {
    RtlControlFlowGraph xbank_pre;
    xbank_pre.pass = RtlPassKind::kLreg;
    xbank_pre.sideband.max_regno = 74;
    xbank_pre.sideband.reg_renumber = {{72, 52}, {73, 54}};
    xbank_pre.rpo_blocks.resize(1);
    xbank_pre.rpo_blocks[0].id = 0;
    xbank_pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SF 72) (reg:SF 44 $f12)) (expr_list:REG_DEAD (reg:SF 44 $f12) (nil))");
    xbank_pre.rpo_blocks[0].AddPatternOnly(
        "(set (subreg:SI (reg:SF 73) 0) "
        "(and:SI (subreg:SI (reg:SF 72) 0) (const_int 255))) "
        "(expr_list:REG_DEAD (reg:SF 72) (nil))");
    xbank_pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:SF 32 $f0) (reg:SF 73)) (expr_list:REG_DEAD (reg:SF 73) (nil))");
    xbank_pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SF 32 $f0))");

    ctx->BeginFunction("subreg_xbank_fpr_gpr_fwd");
    hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    const SubfunctionBoundarySnapshot snap = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kReload, xbank_pre, {}, o2_prof.optimize_level, o2_prof.c_flags);
    ASSERT_FALSE(snap.post_state.rpo_blocks.empty());

    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(snap.post_state, o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    const std::string summary = lifted->FormatSummary();
    EXPECT_NE(summary.find("(subreg:SI (reg:SF 72) 0)"), std::string::npos) << summary;
    EXPECT_NE(summary.find("(set (subreg:SI (reg:SF 73) 0)"), std::string::npos) << summary;

    ctx->BeginFunction("subreg_xbank_fpr_gpr_verify");
    hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    const RightInverseResult vres = verifier.VerifyReloadRightInverse(snap.post_state);
    EXPECT_TRUE(vres.matches) << vres.diff_detail;
  }

  // Negative 2: when GPR `$3 v1` in `(set (reg:SF 3 v1) (reg:SF 72))` stays live
  // after the integer consumer (read later as `SFmode`), Pass E must NOT fold it.
  {
    RtlControlFlowGraph live_gpr_cfg;
    live_gpr_cfg.pass = RtlPassKind::kGreg;
    live_gpr_cfg.sideband.max_regno = 74;
    live_gpr_cfg.sideband.reg_renumber = {{72, 52}, {73, 4}};
    live_gpr_cfg.rpo_blocks.resize(1);
    live_gpr_cfg.rpo_blocks[0].id = 0;
    live_gpr_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SF 3 v1) (reg:SF 72))");
    live_gpr_cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 73) (and:SI (reg:SI 3 v1) (const_int 255)))");
    live_gpr_cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:SF 32 $f0) (reg:SF 3 v1)) (expr_list:REG_DEAD (reg:SF 3 v1) (nil))");
    live_gpr_cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SF 32 $f0))");
    live_gpr_cfg.rpo_blocks[0].AddPatternOnly("(use (reg:SI 73))");

    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(live_gpr_cfg, o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    const std::string summary = lifted->FormatSummary();
    EXPECT_NE(summary.find("(set (reg:SF 3 v1) (reg:SF 72))"), std::string::npos) << summary;
    EXPECT_EQ(summary.find("(subreg:SI (reg:SF 72) 0)"), std::string::npos) << summary;
  }

  // Negative 3: Pass E.2 must NOT fold `(set (subreg:SI (reg:SF 3 v1) 0) ...)` +
  // `(set (reg:SF 73) (reg:SF 3 v1))` across an intervening instruction that
  // reads a distinct pseudo `r72` sharing `r73`'s hard register `fpr_hr == 54`
  // (WAR hazard), whereas a non-overlapping `r72` (`fpr_hr == 56`) folds cleanly.
  {
    auto make_war_cfg = [](int r72_hr) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kGreg;
      cfg.sideband.max_regno = 75;
      cfg.sideband.reg_renumber = {{72, r72_hr}, {73, 54}, {74, 52}};
      cfg.rpo_blocks.resize(1);
      cfg.rpo_blocks[0].id = 0;
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (subreg:SI (reg:SF 3 v1) 0) (and:SI (reg:SI 4 a0) (const_int 255))) "
          "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg:SF 74) (plus:SF (reg:SF 72) (reg:SF 44 $f12))) "
          "(expr_list:REG_DEAD (reg:SF 72) (expr_list:REG_DEAD (reg:SF 44 $f12) (nil)))");
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg:SF 73) (reg:SF 3 v1)) (expr_list:REG_DEAD (reg:SF 3 v1) (nil))");
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 73) (reg:SF 74))) "
          "(expr_list:REG_DEAD (reg:SF 73) (expr_list:REG_DEAD (reg:SF 74) (nil)))");
      cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SF 32 $f0))");
      return cfg;
    };

    const absl::StatusOr<RtlControlFlowGraph> blocked =
        InvertReload(make_war_cfg(/*r72_hr=*/54), o2_prof);
    ASSERT_TRUE(blocked.ok()) << blocked.status();
    const std::string blocked_sum = blocked->FormatSummary();
    EXPECT_NE(blocked_sum.find("(set (subreg:SI (reg:SF 3 v1) 0)"), std::string::npos)
        << blocked_sum;
    EXPECT_NE(blocked_sum.find("(set (reg:SF 73) (reg:SF 3 v1))"), std::string::npos)
        << blocked_sum;
    EXPECT_EQ(blocked_sum.find("(set (subreg:SI (reg:SF 73) 0)"), std::string::npos) << blocked_sum;

    const absl::StatusOr<RtlControlFlowGraph> folded =
        InvertReload(make_war_cfg(/*r72_hr=*/56), o2_prof);
    ASSERT_TRUE(folded.ok()) << folded.status();
    const std::string folded_sum = folded->FormatSummary();
    EXPECT_NE(folded_sum.find("(set (subreg:SI (reg:SF 73) 0)"), std::string::npos) << folded_sum;
    EXPECT_EQ(folded_sum.find("(set (reg:SF 73) (reg:SF 3 v1))"), std::string::npos) << folded_sum;
  }
}

TEST_F(InvertReloadTest, RestoresSpilledSingleMdRegRenumberForHighpartUnlessOverlapped) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}, {}};

  auto make_cfg = [](bool include_intervening_call) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.max_regno = 85;
    cfg.sideband.reg_renumber = {
        {72, 4}, {73, 5}, {74, 8}, {75, 16}, {79, 18},
    };
    std::vector<std::string> insns = {
        "(parallel[ (set (reg:DI 78) (mult:DI (sign_extend:DI (reg:SI 72)) "
        "(sign_extend:DI (reg:SI 73)))) (clobber (reg:SI 66 accum)) ] )",
    };
    if (include_intervening_call) {
      insns.push_back(
          "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"helper\"))) "
          "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    } else {
      insns.push_back("(set (reg:SI 74) (plus:SI (reg:SI 72) (const_int 1)))");
    }
    insns.push_back(
        "(parallel[ (set (reg:DI 75) (plus:DI (reg:DI 75) (reg:DI 78))) "
        "(clobber (reg:SI 80)) ] ) (expr_list:REG_DEAD (reg:DI 78) (nil))");
    // A second `mult:DI` allocated to GPR `$18` needs `MD_REGS` as a reload reg
    // (`reload1.c:3445`), triggering `RestoreSpilledSingleMdRegRenumber` for `78`.
    insns.push_back(
        "(parallel[ (set (reg:DI 79) (mult:DI (sign_extend:DI (reg:SI 72)) "
        "(sign_extend:DI (reg:SI 73)))) (clobber (reg:SI 66 accum)) ] )");
    insns.push_back(
        "(set (reg/i:DI 2 v0) (xor:DI (reg:DI 75) (reg:DI 79))) "
        "(expr_list:REG_DEAD (reg:DI 75) (expr_list:REG_DEAD (reg:DI 79) (nil)))");
    insns.push_back("(use (reg/i:DI 2 v0))");
    cfg.rpo_blocks.push_back(RtlBasicBlock{.id = 0, .instructions = std::move(insns)});
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    return cfg;
  };

  // Positive (`reload1.c:3445` + `local-alloc.c:1824`): when a single-block
  // `DI` `mult:DI` pseudo (`78`) is spilled (absent from `reg_renumber`) with
  // no conflicting MD op or call across its live range,
  // `RestoreSpilledSingleMdRegRenumber` restores its pre-reload `reg_renumber = 64`.
  {
    const absl::StatusOr<RtlControlFlowGraph> pos =
        InvertReload(make_cfg(/*include_intervening_call=*/false), o2_prof);
    ASSERT_TRUE(pos.ok()) << pos.status();
    ASSERT_TRUE(pos->sideband.reg_renumber.contains(78)) << pos->FormatSummary();
    EXPECT_EQ(pos->sideband.reg_renumber.at(78), 64) << pos->FormatSummary();
  }

  // Negative: when an intervening `CALL_INSN` clobbers `MD_REGS` (`{64, 65}`)
  // across the spilled pseudo's live range, `78` must NOT be restored to `64`.
  {
    const absl::StatusOr<RtlControlFlowGraph> neg =
        InvertReload(make_cfg(/*include_intervening_call=*/true), o2_prof);
    ASSERT_TRUE(neg.ok()) << neg.status();
    EXPECT_FALSE(neg->sideband.reg_renumber.contains(78) && neg->sideband.reg_renumber.at(78) == 64)
        << neg->FormatSummary();
  }
}

TEST_F(InvertReloadTest, AppliesFallthroughInheritedReloadsOnlyAcrossUnlabeledEdges) {
  // Mirrors `reload1.c:3965-3981` (`ApplyFallthroughInheritedReloads`):
  // `reload_as_needed` preserves `reg_reloaded_contents[]` across a conditional
  // jump fallthrough into an unlabeled block (positive), and clears it at a
  // `CODE_LABEL` (negative).
  CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  auto make_cfg = [](bool b1_has_label) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.reg_renumber = {{72, 4}, {73, 5}, {74, 52}};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {2, 1};
    b0.instructions = {
        "(set (reg:SF 38 $f6) (plus:SF (reg:SF 74) (reg:SF 74)))",
        "(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SF 38 $f6))",
        "(set (pc) (if_then_else (eq:SI (reg:SI 72) (const_int 0)) (label_ref L1) (pc)))",
    };
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = b1_has_label;
    b1.successors = {2};
    b1.instructions = {
        "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 38 $f6) (reg:SF 74)))",
    };
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.instructions = {
        "(set (reg:SF 40 $f8) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 20))))",
        "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 40 $f8) (reg:SF 74)))",
        "(use (reg/i:SF 32 $f0))",
    };
    b2.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    return cfg;
  };

  // Positive: unlabeled fallthrough `B1` inherits the spilled pseudo from `$f6`.
  {
    const absl::StatusOr<RtlControlFlowGraph> pos =
        InvertReload(make_cfg(/*b1_has_label=*/false), o2_prof);
    ASSERT_TRUE(pos.ok()) << pos.status();
    EXPECT_EQ(pos->rpo_blocks[1].instructions[0].find("(reg:SF 38 $f6)"), std::string::npos)
        << pos->FormatSummary();
  }

  // Negative: `CODE_LABEL` on `B1` blocks fallthrough reload inheritance.
  {
    const absl::StatusOr<RtlControlFlowGraph> neg =
        InvertReload(make_cfg(/*b1_has_label=*/true), o2_prof);
    ASSERT_TRUE(neg.ok()) << neg.status();
    EXPECT_EQ(neg->rpo_blocks[1].instructions[0].find("(reg:SF 75)"), std::string::npos)
        << neg->FormatSummary();
  }
}

TEST_F(InvertReloadTest, FoldsMultiDefFprScratchReloadsConstDoublesAndZone3SpillSlots) {
  CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  // 1. Multi-def single-block FPR scratch pseudo (`r95` on `$f4`) folds both
  //    output-reload and input-reload live ranges and is dropped from `reg_renumber`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.reg_renumber = {{72, 17}, {73, 18}, {74, 52}, {95, 36}};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.instructions = {
        "(set (reg:SF 95) (plus:SF (reg:SF 74) (reg:SF 74)))",
        "(set (reg:SF 72) (reg:SF 95)) (expr_list:REG_DEAD (reg:SF 95) (nil))",
        "(set (reg:SF 95) (reg:SF 73))",
        "(set (reg/i:SF 32 $f0) (mult:SF (reg:SF 95) (reg:SF 74))) "
        "(expr_list:REG_DEAD (reg:SF 95) (nil))",
        "(use (reg/i:SF 32 $f0))",
    };
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(cfg, o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_FALSE(lifted->sideband.reg_renumber.contains(95)) << lifted->FormatSummary();
    EXPECT_EQ(lifted->FormatSummary().find("(reg:SF 95)"), std::string::npos)
        << lifted->FormatSummary();

    // Negative: incoming hard-GPR argument copy `(set (reg:SF 73) (reg:SF 5 a1))`
    // must NOT be folded by Pass B into FP consumers.
    RtlControlFlowGraph arg_cfg;
    arg_cfg.pass = RtlPassKind::kGreg;
    arg_cfg.sideband.outgoing_args_size = 16;
    arg_cfg.sideband.reg_renumber = {{72, 32}, {73, 34}};
    RtlBasicBlock ab0;
    ab0.id = 0;
    ab0.instructions = {
        "(set (reg:SF 72) (mem/u:SF (reg:SI 4 a0)))",
        "(set (reg:SF 73) (reg:SF 5 a1)) (expr_list:REG_DEAD (reg:SF 5 a1) (nil))",
        "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 72) (reg:SF 73))) "
        "(expr_list:REG_DEAD (reg:SF 72) (expr_list:REG_DEAD (reg:SF 73) (nil)))",
        "(use (reg/i:SF 32 $f0))",
    };
    ab0.SyncRtlInsnsFromInstructions();
    arg_cfg.rpo_blocks = {std::move(ab0)};
    const absl::StatusOr<RtlControlFlowGraph> arg_lifted = InvertReload(arg_cfg, o2_prof);
    ASSERT_TRUE(arg_lifted.ok()) << arg_lifted.status();
    EXPECT_TRUE(arg_lifted->sideband.reg_renumber.contains(73)) << arg_lifted->FormatSummary();
    EXPECT_NE(arg_lifted->FormatSummary().find("(set (reg:SF 73) (reg:SF 5 a1))"),
              std::string::npos)
        << arg_lifted->FormatSummary();
  }

  // 2. Spilled `const_double` on a `proven_spill_regs` FPR inside a self-loop
  //    whose unique non-self predecessor ends in a conditional jump hoists to
  //    that predecessor before its branch (positive), while a non-spill FPR
  //    `const_double` is left untouched (negative).
  {
    auto make_loop_cfg = [](int cd_fpr_hr) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kGreg;
      cfg.sideband.outgoing_args_size = 16;
      cfg.sideband.reg_renumber = {{72, 17}, {73, 52}, {74, 16}};
      RtlBasicBlock b0;
      b0.id = 0;
      b0.successors = {2, 1};
      b0.instructions = {
          "(set (pc) (if_then_else (le:SI (reg:SI 74) (const_int 0)) (label_ref L1) (pc)))",
      };
      b0.SyncRtlInsnsFromInstructions();

      RtlBasicBlock b1;
      b1.id = 1;
      b1.has_label = true;
      b1.successors = {1, 2};
      b1.instructions = {
          // Proves `$f6` (`38`) is a spill reg via GPR->FPR input reload.
          "(set (reg:SF 38 $f6) (reg:SF 72))",
          "(set (reg:SF 73) (plus:SF (reg:SF 73) (reg:SF 38 $f6)))",
          absl::StrFormat("(set (reg:SF %d $f%d) (const_double:SF (cc0) 0 1072693248))", cd_fpr_hr,
                          cd_fpr_hr - 32),
          absl::StrFormat("(set (reg:SF 73) (plus:SF (reg:SF 73) (reg:SF %d $f%d)))", cd_fpr_hr,
                          cd_fpr_hr - 32),
          "(set (reg:SI 74) (plus:SI (reg:SI 74) (const_int -1)))",
          "(set (pc) (if_then_else (ne:SI (reg:SI 74) (const_int 0)) (label_ref L0) (pc)))",
      };
      b1.SyncRtlInsnsFromInstructions();

      RtlBasicBlock b2;
      b2.id = 2;
      b2.has_label = true;
      b2.instructions = {
          "(set (reg/i:SF 32 $f0) (reg:SF 73))",
          "(use (reg/i:SF 32 $f0))",
      };
      b2.SyncRtlInsnsFromInstructions();

      cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
      return cfg;
    };

    const absl::StatusOr<RtlControlFlowGraph> pos = InvertReload(make_loop_cfg(38), o2_prof);
    ASSERT_TRUE(pos.ok()) << pos.status();
    ASSERT_EQ(pos->rpo_blocks[0].instructions.size(), 2u) << pos->FormatSummary();
    EXPECT_NE(pos->rpo_blocks[0].instructions[0].find("REG_EQUIV (const_double:SF"),
              std::string::npos)
        << pos->FormatSummary();

    const absl::StatusOr<RtlControlFlowGraph> neg = InvertReload(make_loop_cfg(40), o2_prof);
    ASSERT_TRUE(neg.ok()) << neg.status();
    EXPECT_EQ(neg->rpo_blocks[0].instructions.size(), 1u) << neg->FormatSummary();
  }

  // 3. Three-zone stack layout (`reload1.c:658, 1446, 2363-2400, 3499`):
  //    Zone 1 `[sp+20]`, stripped caller-save `[sp+32..40)`, Zone 3 `[sp+44]`
  //    (2 accesses) and `[sp+52]` (4 accesses across 2 disjoint single-block
  //    live ranges). Skips phantom allocation on `[32..40)`, assigns `[sp+44]`
  //    to higher spill reg `42` and splits `[sp+52]` into 2 single-def pseudos
  //    on lower spill reg `38`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 40;  // [16..56): Zone1 [16..32), CS [32..40), Zone3 [40..56)
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.reg_renumber = {{72, 48}, {73, 50}, {74, 17}, {75, 18}, {76, 52}};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.instructions = {
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 6 a2))",
        "(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:SF 48 $f16))",
        "(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SF 50 $f18))",
        "(parallel[ (set (reg:SF 32 $f0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )",
        "(set (reg:SF 48 $f16) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 32))))",
        "(set (reg:SF 50 $f18) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 36))))",
        // Prove `38` (`$f6`) and `42` (`$f10`) as FP spill regs.
        "(set (reg:SF 38 $f6) (reg:SF 74))",
        "(set (reg:SF 42 $f10) (reg:SF 75))",
        "(set (reg:SF 76) (plus:SF (reg:SF 38 $f6) (reg:SF 42 $f10)))",
        // Zone-3 slot `[sp+52]` live range 1 (2 accesses)
        "(set (reg:SF 42 $f10) (mult:SF (reg:SF 72) (reg:SF 76)))",
        "(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 52))) (reg:SF 42 $f10))",
        // Zone-3 slot `[sp+44]` live range (2 accesses total)
        "(set (reg:SF 38 $f6) (mult:SF (reg:SF 73) (reg:SF 76)))",
        "(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SF 38 $f6))",
        "(set (reg:SF 38 $f6) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 52))))",
        "(set (reg:SF 72) (plus:SF (reg:SF 72) (reg:SF 38 $f6))) "
        "(expr_list:REG_DEAD (mem:SF (plus:SI (reg:SI 29 sp) (const_int 52))) (nil))",
        // Zone-3 slot `[sp+52]` live range 2 (4 accesses total -> splits into 2 pseudos on `38`)
        "(set (reg:SF 38 $f6) (mult:SF (reg:SF 72) (reg:SF 73)))",
        "(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 52))) (reg:SF 38 $f6))",
        "(set (reg:SF 42 $f10) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 44))))",
        "(set (reg:SF 73) (plus:SF (reg:SF 73) (reg:SF 42 $f10))) "
        "(expr_list:REG_DEAD (mem:SF (plus:SI (reg:SI 29 sp) (const_int 44))) (nil))",
        "(set (reg:SF 42 $f10) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 52))))",
        "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 72) (reg:SF 42 $f10))) "
        "(expr_list:REG_DEAD (mem:SF (plus:SI (reg:SI 29 sp) (const_int 52))) (nil))",
        "(set (reg:SI 3 v1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))",
        "(use (reg:SI 3 v1))",
        "(use (reg/i:SF 32 $f0))",
    };
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(cfg, o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    int on_38 = 0;
    int on_42 = 0;
    for (const auto& [p, hr] : lifted->sideband.reg_renumber) {
      if (hr == 38) ++on_38;
      if (hr == 42) ++on_42;
    }
    EXPECT_EQ(on_42, 1) << lifted->FormatSummary();
    EXPECT_EQ(on_38, 2) << lifted->FormatSummary();
    // Caller-save `[32..40)` must not generate a phantom slot (only `[24..32)`
    // is a Zone-1 phantom, `[16..24)` is real `[sp+20]`, so `frame_size_bytes == 0`).
    EXPECT_EQ(lifted->sideband.frame_size_bytes, 0) << lifted->FormatSummary();
  }
}

TEST_F(InvertReloadTest, PreservesNarrowDiSubregDeadNoteAndFoldsO0DiMdMemStoreInputReload) {
  // 1. Subword `REG_DEAD` preservation on `(subreg:SI (reg:DI base) w)` (`!gp64`):
  //    when `(set r73 (xor:SI (subreg:SI (reg:DI 72) 1) ...))` already carries
  //    `(REG_DEAD (reg:SI 5 a1))` on the narrower subword (not `DI`), `InvertReload`
  //    must preserve `(REG_DEAD (reg:SI 5 a1))` rather than overwriting it with
  //    `(REG_DEAD (reg:DI 72))`.
  {
    const CompilationProfile o1_prof{1, {"-O1", "-mips2", "-Wa,-g"}, {}};
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.reg_renumber = {{72, 4}, {73, 2}};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.instructions = {
        "(set (reg:DI 72) (mem:DI (reg:SI 16 s0)))",
        "(set (reg:SI 73) (xor:SI (subreg:SI (reg:DI 72) 1) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 73) (subreg:SI (reg:DI 72) 0))) "
        "(expr_list:REG_DEAD (reg:SI 73) (expr_list:REG_DEAD (reg:DI 72) (nil)))",
        "(use (reg/i:SI 2 v0))",
    };
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(cfg, o1_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_NE(lifted->rpo_blocks[0].instructions[1].find("REG_DEAD (reg:SI 5 a1)"),
              std::string::npos)
        << lifted->FormatSummary();
    EXPECT_EQ(lifted->rpo_blocks[0].instructions[1].find("REG_DEAD (reg:DI 72)"), std::string::npos)
        << lifted->FormatSummary();
  }

  // 2. `-O0` `!gp64` `FoldMdGprInputReloads` on `DI` `64 hi -> scr -> mem:DI`:
  //    folds `(set (reg:DI 10 t2) (reg:DI 72))` (`reg_renumber[72] == 64`) into
  //    `(set (mem:DI ...) (reg:DI 10 t2))` (positive), but leaves a non-`MEM`
  //    consumer (`xor:DI`) unfolded at `-O0` (negative).
  const CompilationProfile o0_prof{0, {"-O0", "-mips2", "-Wa,-g"}, {}};
  auto make_o0_md_cfg = [](bool mem_store_consumer) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.reg_renumber = {{72, 64}, {73, 2}, {74, 3}, {75, 4}};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.instructions = {
        "(set (reg:SI 73) (mem:SI (reg:SI 30 $fp)))",
        "(set (reg:SI 74) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 4))))",
        "(parallel[ (set (reg:DI 72) (mult:DI (sign_extend:DI (reg:SI 73)) "
        "(sign_extend:DI (reg:SI 74)))) (clobber (reg:SI 66 accum)) ] )",
        "(set (reg:DI 10 t2) (reg:DI 72))",
        mem_store_consumer
            ? "(set (mem:DI (plus:SI (reg:SI 30 $fp) (const_int 16))) (reg:DI 10 t2))"
            : "(set (reg:DI 75) (xor:DI (reg:DI 10 t2) (reg:DI 75)))",
        "(set (reg/i:DI 2 v0) (mem:DI (plus:SI (reg:SI 30 $fp) (const_int 16))))",
        "(use (reg/i:DI 2 v0))",
    };
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return cfg;
  };
  {
    const absl::StatusOr<RtlControlFlowGraph> pos =
        InvertReload(make_o0_md_cfg(/*mem_store_consumer=*/true), o0_prof);
    ASSERT_TRUE(pos.ok()) << pos.status();
    EXPECT_EQ(pos->FormatSummary().find("(set (reg:DI 10 t2) (reg:DI 72))"), std::string::npos)
        << pos->FormatSummary();
    EXPECT_NE(pos->FormatSummary().find(
                  "(set (mem:DI (plus:SI (reg:SI 30 $fp) (const_int 16))) (reg:DI 72))"),
              std::string::npos)
        << pos->FormatSummary();

    const absl::StatusOr<RtlControlFlowGraph> neg =
        InvertReload(make_o0_md_cfg(/*mem_store_consumer=*/false), o0_prof);
    ASSERT_TRUE(neg.ok()) << neg.status();
    EXPECT_NE(neg->FormatSummary().find("(set (reg:DI 10 t2) (reg:DI 72))"), std::string::npos)
        << neg->FormatSummary();
  }
}

TEST_F(InvertReloadTest, FoldsCrossBlockFallthroughFprInputAndOverwritingOutputReloads) {
  const CompilationProfile o1_prof{1, {"-O1", "-mips2", "-Wa,-g"}, {}};

  // 1. Cross-block unlabeled fallthrough GPR->FPR `"f"` input reload
  //    inheritance (`reload1.c:3965-3981, 5186-5258`): folds across an
  //    unlabeled fallthrough `B0 -> B1` (positive), but refuses when `B1`
  //    carries a `CODE_LABEL` (negative).
  auto make_cross_blk_fpr_cfg = [](bool b1_has_label) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 0;
    cfg.sideband.reg_renumber = {{72, 52}, {73, 16}, {74, 32}};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {2, 1};
    b0.instructions = {
        "(set (reg:SF 38 $f6) (reg:SF 73))",
        "(set (reg:CC_FP 67 $fcr31) (lt:CC_FP (reg:SF 72) (reg:SF 38 $f6)))",
        "(set (pc) (if_then_else (eq:CC_FP (reg:CC_FP 67 $fcr31) (const_int 0)) "
        "(label_ref L2) (pc))) (expr_list:REG_DEAD (reg:CC_FP 67 $fcr31) (nil))",
    };
    b0.SyncRtlInsnsFromInstructions();
    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = b1_has_label;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.instructions = {
        "(set (reg:SF 74) (minus:SF (reg:SF 72) (reg:SF 38 $f6))) "
        "(expr_list:REG_DEAD (reg:SF 73) (expr_list:REG_DEAD (reg:SF 72) (nil)))",
        "(set (pc) (label_ref L2))",
    };
    b1.SyncRtlInsnsFromInstructions();
    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0, 1};
    b2.instructions = {
        "(set (reg/i:SF 32 $f0) (reg:SF 74))",
        "(use (reg/i:SF 32 $f0))",
    };
    b2.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    return cfg;
  };
  {
    const absl::StatusOr<RtlControlFlowGraph> pos =
        InvertReload(make_cross_blk_fpr_cfg(/*b1_has_label=*/false), o1_prof);
    ASSERT_TRUE(pos.ok()) << pos.status();
    EXPECT_EQ(pos->FormatSummary().find("(reg:SF 38 $f6)"), std::string::npos)
        << pos->FormatSummary();
    EXPECT_NE(pos->rpo_blocks[1].instructions[0].find("(minus:SF (reg:SF 72) (reg:SF 73))"),
              std::string::npos)
        << pos->FormatSummary();

    const absl::StatusOr<RtlControlFlowGraph> neg =
        InvertReload(make_cross_blk_fpr_cfg(/*b1_has_label=*/true), o1_prof);
    ASSERT_TRUE(neg.ok()) << neg.status();
    EXPECT_NE(neg->rpo_blocks[1].instructions[0].find("(reg:SF 38 $f6)"), std::string::npos)
        << neg->FormatSummary();
  }

  // 2. Overwriting-consumer FPR output reload inheritance
  //    (`reload1.c:5186-5258, 6582-6636`): `(set (reg:SF 32 $f0) <fp_op>) ;
  //    (set (reg:SF 73) (reg:SF 32 $f0)) ; (set (reg:DF 32 $f0)
  //    (float_extend:DF (reg:SF 32 $f0)))` folds the overwriting inherited read
  //    into `(reg:SF 73)` (positive), but refuses when `$f0` is clobbered
  //    before the `float_extend` (negative).
  auto make_fpr_out_inh_cfg = [](bool clobber_between) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 0;
    cfg.sideband.reg_renumber = {{72, 44}, {73, 16}, {74, 46}};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.instructions = {
        "(set (reg:SF 32 $f0) (plus:SF (reg:SF 72) (reg:SF 74))) "
        "(expr_list:REG_DEAD (reg:SF 72) (expr_list:REG_DEAD (reg:SF 74) (nil)))",
        "(set (reg:SF 73) (reg:SF 32 $f0))",
    };
    if (clobber_between) {
      b0.instructions.push_back("(set (reg:SF 32 $f0) (const_double:SF (cc0) 0 0))");
    }
    b0.instructions.push_back("(set (reg/i:DF 32 $f0) (float_extend:DF (reg:SF 32 $f0)))");
    b0.instructions.push_back("(use (reg/i:DF 32 $f0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return cfg;
  };
  {
    const absl::StatusOr<RtlControlFlowGraph> pos =
        InvertReload(make_fpr_out_inh_cfg(/*clobber_between=*/false), o1_prof);
    ASSERT_TRUE(pos.ok()) << pos.status();
    EXPECT_NE(pos->FormatSummary().find("(set (reg/i:DF 32 $f0) (float_extend:DF (reg:SF 73)))"),
              std::string::npos)
        << pos->FormatSummary();
    EXPECT_EQ(pos->FormatSummary().find("(set (reg:SF 73) (reg:SF 32 $f0))"), std::string::npos)
        << pos->FormatSummary();

    const absl::StatusOr<RtlControlFlowGraph> neg =
        InvertReload(make_fpr_out_inh_cfg(/*clobber_between=*/true), o1_prof);
    ASSERT_TRUE(neg.ok()) << neg.status();
    EXPECT_EQ(neg->FormatSummary().find("(float_extend:DF (reg:SF 73))"), std::string::npos)
        << neg->FormatSummary();
  }
}

TEST_F(InvertReloadTest,
       FoldsParadoxicalSubwordPostStoreInheritedReadAndDiArgEquivWithSharedClobber) {
  const CompilationProfile o1_prof{1, {"-O1", "-mips2", "-Wa,-g"}, {}};

  // 1. Paradoxical subword output reload with post-store inherited read
  //    before a clobbering `CALL_INSN` (`reload.c:916-972`, `reload1.c:5186-5258`,
  //    `config/mips/mips.h:642-674`): folds def, store, and inherited read
  //    when no `REG_DEAD` appears on the post-store read (positive), and
  //    refuses when the post-store consumer carries `(REG_DEAD (reg:SI 9 t1))`
  //    (negative).
  auto make_paradoxical_cfg = [](bool dead_note_on_post_read) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.is_leaf_function = false;
    cfg.sideband.saved_gpr_regnos = {16, 31};
    cfg.sideband.reg_renumber = {{72, 16}, {73, 2}};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.instructions = {
        "(set (reg:SI 72) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(set (reg:SI 9 t1) (zero_extend:SI (mem:HI (reg:SI 72))))",
        "(set (mem:HI (plus:SI (reg:SI 29 sp) (const_int 22))) (reg:HI 9 t1))",
        dead_note_on_post_read ? "(set (reg:SI 4 a0) (ashift:SI (reg:SI 9 t1) (const_int 16))) "
                                 "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))"
                               : "(set (reg:SI 4 a0) (ashift:SI (reg:SI 9 t1) (const_int 16)))",
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )",
        "(set (reg:SI 73) (zero_extend:SI (mem:HI (plus:SI (reg:SI 29 sp) (const_int 22))))) "
        "(expr_list:REG_DEAD (mem:HI (plus:SI (reg:SI 29 sp) (const_int 22))) (nil))",
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 73)))",
        "(use (reg/i:SI 2 v0))",
    };
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return cfg;
  };
  {
    const absl::StatusOr<RtlControlFlowGraph> pos =
        InvertReload(make_paradoxical_cfg(/*dead_note_on_post_read=*/false), o1_prof);
    ASSERT_TRUE(pos.ok()) << pos.status();
    EXPECT_EQ(pos->FormatSummary().find("(reg:HI 9 t1)"), std::string::npos)
        << pos->FormatSummary();
    EXPECT_EQ(pos->FormatSummary().find("(reg:SI 9 t1)"), std::string::npos)
        << pos->FormatSummary();
    EXPECT_NE(pos->FormatSummary().find("(ashift:SI (subreg:SI (reg:HI 74) 0) (const_int 16))"),
              std::string::npos)
        << pos->FormatSummary();

    const absl::StatusOr<RtlControlFlowGraph> neg =
        InvertReload(make_paradoxical_cfg(/*dead_note_on_post_read=*/true), o1_prof);
    ASSERT_TRUE(neg.ok()) << neg.status();
    EXPECT_NE(neg->FormatSummary().find("(reg:HI 9 t1)"), std::string::npos)
        << neg->FormatSummary();
  }

  // 2. Incoming-arg `DI` `REG_EQUIV` subreg unification (`reload1.c:2928-2934`)
  //    + `RewriteRegEquivFoldedConsumers` preserving `REG_UNUSED` on a
  //    shared-reg `PARALLEL` clobber (`reload.c:4550`): unifies `DI` and
  //    `SI` halves of `[sp+48]`, drops `(use (mem:DI (+ sp 48)))`, and keeps
  //    the `PARALLEL` clobber's `REG_UNUSED` note intact (positive). When
  //    `[sp+48]` has no `DI` access (negative), no `DI` incoming-arg pseudo
  //    is synthesized for `[sp+48]` and an unrelated `(use (mem:DI (+ sp 56)))`
  //    is untouched.
  auto make_di_arg_cfg = [](bool include_di_use) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.saved_gpr_regnos = {16, 17};
    cfg.sideband.reg_renumber = {{72, 16}};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.instructions = {
        "(set (reg:DI 72) (mem:DI (reg:SI 29 sp)))",
    };
    if (include_di_use) {
      b0.instructions.push_back(
          "(set (reg:DI 10 t2) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 48))))");
      b0.instructions.push_back(
          "(parallel[ (set (reg:DI 2 v0) (lshiftrt:DI (reg:DI 10 t2) (const_int 32))) "
          "(clobber (reg:SI 10 t2)) ] ) (expr_list:REG_UNUSED (reg:SI 10 t2) (nil))");
      b0.instructions.push_back("(use (mem:DI (plus:SI (reg:SI 29 sp) (const_int 48))))");
    } else {
      b0.instructions.push_back("(use (mem:DI (plus:SI (reg:SI 29 sp) (const_int 56))))");
    }
    b0.instructions.push_back(
        "(set (reg:SI 10 t2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))))");
    b0.instructions.push_back("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 10 t2)))");
    b0.instructions.push_back("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return cfg;
  };
  {
    const absl::StatusOr<RtlControlFlowGraph> pos =
        InvertReload(make_di_arg_cfg(/*include_di_use=*/true), o1_prof);
    ASSERT_TRUE(pos.ok()) << pos.status();
    EXPECT_EQ(pos->FormatSummary().find("(use (mem:DI"), std::string::npos) << pos->FormatSummary();
    EXPECT_NE(pos->FormatSummary().find("REG_UNUSED"), std::string::npos) << pos->FormatSummary();
    EXPECT_NE(pos->FormatSummary().find("(subreg:SI (reg:DI"), std::string::npos)
        << pos->FormatSummary();

    const absl::StatusOr<RtlControlFlowGraph> neg =
        InvertReload(make_di_arg_cfg(/*include_di_use=*/false), o1_prof);
    ASSERT_TRUE(neg.ok()) << neg.status();
    EXPECT_NE(neg->FormatSummary().find("(use (mem:DI"), std::string::npos) << neg->FormatSummary();
    EXPECT_EQ(neg->FormatSummary().find("(subreg:SI (reg:DI"), std::string::npos)
        << neg->FormatSummary();
  }
}

TEST_F(InvertReloadTest, EnforcesRegEquivConflictAndCrossBlockDeadAndDiOverlapAndGp64Guards) {
  const CompilationProfile o1_prof{1, {"-O1", "-mips2", "-Wa,-g"}, {}};
  const CompilationProfile o1_gp64_prof{1, {"-O1", "-mips3", "-mgp64", "-Wa,-g"}, {}};

  // 1. `ScanRegEquivReloadConsumers`: mutating a non-frame base register of a
  //    `REG_EQUIV (MEM)` breaks consumer scanning so no consumer after the base
  //    mutation is folded (negative), whereas without the mutation both
  //    consumers fold (positive).
  auto make_base_clobber_cfg = [](bool mutate_base_between) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 0;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18};
    cfg.sideband.reg_renumber = {{72, 16}, {73, 17}, {74, 18}};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.instructions = {
        "(set (reg:SI 72) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(set (reg:SI 8 t0) (mem:SI (reg:SI 72)))",
        "(set (reg:SI 73) (plus:SI (reg:SI 73) (reg:SI 8 t0)))",
    };
    if (mutate_base_between) {
      b0.instructions.push_back("(set (reg:SI 72) (plus:SI (reg:SI 72) (const_int 4)))");
    }
    b0.instructions.push_back(
        "(set (reg:SI 74) (plus:SI (reg:SI 74) (reg:SI 8 t0))) "
        "(expr_list:REG_DEAD (mem:SI (reg:SI 72)) (nil))");
    b0.instructions.push_back("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 73) (reg:SI 74)))");
    b0.instructions.push_back("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return cfg;
  };
  {
    const absl::StatusOr<RtlControlFlowGraph> pos =
        InvertReload(make_base_clobber_cfg(/*mutate_base_between=*/false), o1_prof);
    ASSERT_TRUE(pos.ok()) << pos.status();
    EXPECT_EQ(pos->FormatSummary().find("(reg:SI 8 t0)"), std::string::npos)
        << pos->FormatSummary();

    const absl::StatusOr<RtlControlFlowGraph> neg =
        InvertReload(make_base_clobber_cfg(/*mutate_base_between=*/true), o1_prof);
    ASSERT_TRUE(neg.ok()) << neg.status();
    EXPECT_NE(neg->FormatSummary().find("(plus:SI (reg:SI 74) (reg:SI 8 t0))"), std::string::npos)
        << neg->FormatSummary();
  }

  // 2. `ScanCrossBlockRegEquivConsumers`: across an unlabeled fallthrough
  //    `B0 -> B1`, a scratch pseudo consumer with no `REG_DEAD` folds
  //    (positive), whereas a scratch pseudo carrying `REG_DEAD (reg:SI 73)` in
  //    `B1` is rejected as a genuine pre-reload allocated pseudo (negative).
  auto make_cross_blk_scratch_cfg = [](bool dead_note_in_b1) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.saved_gpr_regnos = {16};
    cfg.sideband.reg_renumber = {{72, 16}, {73, 8}};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {2, 1};
    b0.instructions = {
        "(set (reg:SI 72) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(set (reg:SI 73) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))))",
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 72) (reg:SI 73)))",
        "(set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) (label_ref L2) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
    };
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = false;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.instructions = {
        dead_note_in_b1 ? "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 73))) "
                          "(expr_list:REG_DEAD (reg:SI 73) (nil))"
                        : "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 73)))",
    };
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0, 1};
    b2.instructions = {"(use (reg/i:SI 2 v0))"};
    b2.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    return cfg;
  };
  {
    const absl::StatusOr<RtlControlFlowGraph> pos =
        InvertReload(make_cross_blk_scratch_cfg(/*dead_note_in_b1=*/false), o1_prof);
    ASSERT_TRUE(pos.ok()) << pos.status();
    EXPECT_EQ(pos->FormatSummary().find("(reg:SI 73)"), std::string::npos) << pos->FormatSummary();

    const absl::StatusOr<RtlControlFlowGraph> neg =
        InvertReload(make_cross_blk_scratch_cfg(/*dead_note_in_b1=*/true), o1_prof);
    ASSERT_TRUE(neg.ok()) << neg.status();
    EXPECT_NE(neg->FormatSummary().find("(reg:SI 73)"), std::string::npos) << neg->FormatSummary();
  }

  // 3. `IsHardReloadRegDeadAfterStore`: rejects when a later insn reads an
  //    overlapping multi-word `(reg:DI 8 t0)` covering `r_rel == 9` (negative),
  //    while still folding when `r_rel == 9` dies at a `CALL_INSN` (positive).
  auto make_di_overlap_cfg = [](bool read_di_pair_before_call) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.is_leaf_function = false;
    cfg.sideband.saved_gpr_regnos = {16, 31};
    cfg.sideband.reg_renumber = {{72, 16}, {73, 2}};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.instructions = {
        "(set (reg:SI 72) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(set (reg:SI 9 t1) (zero_extend:SI (mem:HI (reg:SI 72))))",
        "(set (mem:HI (plus:SI (reg:SI 29 sp) (const_int 22))) (reg:HI 9 t1))",
        "(set (reg:SI 4 a0) (ashift:SI (reg:SI 9 t1) (const_int 16)))",
    };
    if (read_di_pair_before_call) {
      b0.instructions.push_back("(set (reg:DI 6 a2) (plus:DI (reg:DI 8 t0) (reg:DI 6 a2)))");
    }
    b0.instructions.push_back(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    b0.instructions.push_back(
        "(set (reg:SI 73) (zero_extend:SI (mem:HI (plus:SI (reg:SI 29 sp) (const_int 22))))) "
        "(expr_list:REG_DEAD (mem:HI (plus:SI (reg:SI 29 sp) (const_int 22))) (nil))");
    b0.instructions.push_back("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 73)))");
    b0.instructions.push_back("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return cfg;
  };
  {
    const absl::StatusOr<RtlControlFlowGraph> pos =
        InvertReload(make_di_overlap_cfg(/*read_di_pair_before_call=*/false), o1_prof);
    ASSERT_TRUE(pos.ok()) << pos.status();
    EXPECT_EQ(pos->FormatSummary().find("(reg:HI 9 t1)"), std::string::npos)
        << pos->FormatSummary();

    const absl::StatusOr<RtlControlFlowGraph> neg =
        InvertReload(make_di_overlap_cfg(/*read_di_pair_before_call=*/true), o1_prof);
    ASSERT_TRUE(neg.ok()) << neg.status();
    EXPECT_NE(neg->FormatSummary().find("(reg:HI 9 t1)"), std::string::npos)
        << neg->FormatSummary();
  }

  // 4. `FoldSpilledRegEquivReloads` + `DropReloadSynthesizedUseDiEquivMems`:
  //    `!gp64` splits `DI` incoming-arg `SI` half loads into `(subreg:SI
  //    (reg:DI ...) 0)` and drops note-free `(use (mem:DI ...))` (positive);
  //    `-mgp64` skips `subreg_word = 0/1` splitting (negative A), and a
  //    `(use (mem:DI ...))` carrying `reg_notes` is preserved (negative B).
  auto make_di_guard_cfg = [](bool note_on_use) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.saved_gpr_regnos = {16, 17};
    cfg.sideband.reg_renumber = {{72, 16}};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.instructions = {
        "(set (reg:DI 72) (mem:DI (reg:SI 29 sp)))",
        "(set (reg:DI 10 t2) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 48))))",
        "(set (reg:DI 2 v0) (plus:DI (reg:DI 2 v0) (reg:DI 10 t2)))",
        note_on_use ? "(use (mem:DI (plus:SI (reg:SI 29 sp) (const_int 48)))) "
                      "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))"
                    : "(use (mem:DI (plus:SI (reg:SI 29 sp) (const_int 48))))",
        "(set (reg:SI 10 t2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))))",
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 10 t2)))",
        "(use (reg/i:SI 2 v0))",
    };
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return cfg;
  };
  {
    const absl::StatusOr<RtlControlFlowGraph> pos =
        InvertReload(make_di_guard_cfg(/*note_on_use=*/false), o1_prof);
    ASSERT_TRUE(pos.ok()) << pos.status();
    EXPECT_NE(pos->FormatSummary().find("(subreg:SI (reg:DI"), std::string::npos)
        << pos->FormatSummary();
    EXPECT_EQ(pos->FormatSummary().find("(use (mem:DI"), std::string::npos) << pos->FormatSummary();

    const absl::StatusOr<RtlControlFlowGraph> neg_gp64 =
        InvertReload(make_di_guard_cfg(/*note_on_use=*/false), o1_gp64_prof);
    ASSERT_TRUE(neg_gp64.ok()) << neg_gp64.status();
    EXPECT_EQ(neg_gp64->FormatSummary().find("(subreg:SI (reg:DI"), std::string::npos)
        << neg_gp64->FormatSummary();

    const absl::StatusOr<RtlControlFlowGraph> neg_noted_use =
        InvertReload(make_di_guard_cfg(/*note_on_use=*/true), o1_prof);
    ASSERT_TRUE(neg_noted_use.ok()) << neg_noted_use.status();
    EXPECT_NE(neg_noted_use->FormatSummary().find("(use (mem:DI"), std::string::npos)
        << neg_noted_use->FormatSummary();
  }
}

TEST_F(InvertReloadTest, CrossBankFprInputReloadInvalidatesOnPartialOverlapNarrowingWrite) {
  // Mirrors `reload1.c:4010-4050` (`forget_old_reloads_1`): when insn `[2]`
  // itself consumes `(reg:DF 32 $f0)` via a narrowing `SFmode` write to `$f0`
  // (either `(reg:SF 75)` or `(subreg:SF (reg:DF 75) 0)` with `75` in `$f0`),
  // `PatternOverwrittenFprWordMaskForInputReload` returns `mask = 0b01`:
  // - Positive (`f1_still_live = true`): un-overwritten `$f1` (33) is still
  //   live at `[3]`, blocking the fold and keeping `[0]` intact.
  // - Complement (`f1_still_live = false`): `$f1` is dead after `[2]`, so `[2]`
  //   folds to `(float_truncate:SF (reg:DF 72))` and `[0]` is deleted.
  // - Negative/contrast A (`disjoint $f4` write): `mask = 0`, so both `[2]` and
  //   `[3]` fold back to `(reg:DF 72)` and `[0]` is deleted.
  // - Negative/contrast B (`subreg:SF (reg:DF 75) 0` dest overlapping `$f0`
  //   with `$f1` still live): `UnwrapRegOrSubregOperand` yields `mask = 0b01`,
  //   blocking the fold and keeping `[0]` intact.
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  auto make_cfg = [](bool overlap_f0, bool f1_still_live, bool use_subreg_dest) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 0;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.saved_gpr_regnos = {16, 17};
    cfg.sideband.reg_renumber = {
        {72, 16}, {73, 34}, {74, 38}, {75, overlap_f0 ? 32 : 36}, {76, 40}};
    RtlBasicBlock b0;
    b0.id = 0;
    const std::string narrow_dst = use_subreg_dest ? "(subreg:SF (reg:DF 75) 0)" : "(reg:SF 75)";
    b0.instructions = {
        "(set (reg:DF 32 $f0) (reg:DF 72))",
        "(set (reg:DF 74) (plus:DF (reg:DF 32 $f0) (reg:DF 73)))",
        "(set " + narrow_dst + " (float_truncate:SF (reg:DF 32 $f0)))",
        f1_still_live ? "(set (reg:DF 76) (minus:DF (reg:DF 32 $f0) (reg:DF 74)))"
                      : "(set (reg:DF 76) (minus:DF (reg:DF 74) (reg:DF 73)))",
        "(set (reg/i:DF 32 $f0) (reg:DF 76))",
        "(use (reg/i:DF 32 $f0))",
    };
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return cfg;
  };

  // Positive: `$f0` overwritten by `(reg:SF 75)` while `$f1` stays live at `[3]`.
  {
    const absl::StatusOr<RtlControlFlowGraph> pos = InvertReload(
        make_cfg(/*overlap_f0=*/true, /*f1_still_live=*/true, /*use_subreg_dest=*/false), o2_prof);
    ASSERT_TRUE(pos.ok()) << pos.status();
    const std::string s = pos->FormatSummary();
    EXPECT_NE(s.find("(set (reg:DF 32 $f0) (reg:DF 72))"), std::string::npos) << s;
    EXPECT_NE(s.find("(float_truncate:SF (reg:DF 32 $f0))"), std::string::npos) << s;
    EXPECT_NE(s.find("(minus:DF (reg:DF 32 $f0)"), std::string::npos) << s;
  }

  // Complement: `$f0` overwritten by `(reg:SF 75)` and `$f1` is dead after `[2]`.
  {
    const absl::StatusOr<RtlControlFlowGraph> comp = InvertReload(
        make_cfg(/*overlap_f0=*/true, /*f1_still_live=*/false, /*use_subreg_dest=*/false), o2_prof);
    ASSERT_TRUE(comp.ok()) << comp.status();
    const std::string s = comp->FormatSummary();
    EXPECT_EQ(s.find("(set (reg:DF 32 $f0) (reg:DF 72))"), std::string::npos) << s;
    EXPECT_NE(s.find("(float_truncate:SF (reg:DF 72))"), std::string::npos) << s;
  }

  // Negative/contrast A: disjoint `$f4` write preserves `$f0:$f1` across `[2]` and `[3]`.
  {
    const absl::StatusOr<RtlControlFlowGraph> neg_disjoint = InvertReload(
        make_cfg(/*overlap_f0=*/false, /*f1_still_live=*/true, /*use_subreg_dest=*/false), o2_prof);
    ASSERT_TRUE(neg_disjoint.ok()) << neg_disjoint.status();
    const std::string s = neg_disjoint->FormatSummary();
    EXPECT_EQ(s.find("(set (reg:DF 32 $f0) (reg:DF 72))"), std::string::npos) << s;
    EXPECT_NE(s.find("(float_truncate:SF (reg:DF 72))"), std::string::npos) << s;
    EXPECT_NE(s.find("(minus:DF (reg:DF 72)"), std::string::npos) << s;
  }

  // Negative/contrast B: `(subreg:SF (reg:DF 75) 0)` overlapping `$f0` with `$f1` live blocks fold.
  {
    const absl::StatusOr<RtlControlFlowGraph> pos_subreg = InvertReload(
        make_cfg(/*overlap_f0=*/true, /*f1_still_live=*/true, /*use_subreg_dest=*/true), o2_prof);
    ASSERT_TRUE(pos_subreg.ok()) << pos_subreg.status();
    const std::string s = pos_subreg->FormatSummary();
    EXPECT_NE(s.find("(set (reg:DF 32 $f0) (reg:DF 72))"), std::string::npos) << s;
    EXPECT_NE(s.find("(float_truncate:SF (reg:DF 32 $f0))"), std::string::npos) << s;
    EXPECT_NE(s.find("(minus:DF (reg:DF 32 $f0)"), std::string::npos) << s;
  }
}

TEST_F(InvertReloadTest, AttachDisjointNarrowerLocalSpillUsesFreeGapBeforeRotating) {
  // Mirrors `reload1.c:2363-2401, 3445-3508` (`alter_reg`, `spill_hard_reg`):
  // when a narrower `SImode` spill slot must be attached to `DImode` spill pair
  // `8..9 (t0:t1)` with regno `< first_wider_occ`:
  // 1. Positive: if a free unused pseudo regno gap exists strictly below
  //    `first_wider_occ`, `AttachDisjointNarrowerLocalSpillToSpillReg` places
  //    the narrower spill pseudo into that gap without rotating/shifting any
  //    surviving `pre_alter` pseudos.
  // 2. Negative (contrast): if no free gap exists below `first_wider_occ`,
  //    fallback right-rotation still orders `s_narrow < first_wider_occ`.
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  auto make_cfg = [](bool leave_free_gap) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 24;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23};
    // Exhaust all non-spill GPRs (2..7, 10..25) so `8..9` is the pure spill pair.
    const int base_hi = leave_free_gap ? 92 : 76;
    const int p_wide = base_hi + 2;
    const int p_surv = base_hi + 3;
    const std::vector<std::pair<int, int>> allocs = {
        {72, 4},         {73, 6},           {74, 16},         {75, 18},
        {base_hi, 20},   {base_hi + 1, 22}, {p_wide, 8},      {p_surv, 24},
        {p_surv + 1, 2}, {p_surv + 2, 10},  {p_surv + 3, 12}, {p_surv + 4, 14},
    };
    for (const auto& [p, hr] : allocs) {
      cfg.sideband.reg_renumber[p] = hr;
    }
    RtlBasicBlock b0;
    b0.id = 0;
    b0.instructions = {
        "(set (reg:DI 72) (reg:DI 4 a0)) (expr_list:REG_DEAD (reg:DI 4 a0) (nil))",
        "(set (reg:DI 73) (reg:DI 6 a2)) (expr_list:REG_DEAD (reg:DI 6 a2) (nil))",
        "(set (reg:DI 74) (xor:DI (reg:DI 72) (reg:DI 73)))",
        "(set (reg:DI 75) (ior:DI (reg:DI 72) (reg:DI 73)))",
        "(set (reg:DI " + std::to_string(base_hi) + ") (and:DI (reg:DI 74) (reg:DI 75)))",
        "(set (reg:DI " + std::to_string(base_hi + 1) + ") (xor:DI (reg:DI 74) (reg:DI 75)))",
        "(set (reg:DI " + std::to_string(p_wide) + ") (ior:DI (reg:DI " + std::to_string(base_hi) +
            ") (reg:DI " + std::to_string(base_hi + 1) + ")))",
        "(set (reg:DI " + std::to_string(p_surv) + ") (and:DI (reg:DI 72) (reg:DI " +
            std::to_string(p_wide) + "))) (expr_list:REG_DEAD (reg:DI " + std::to_string(p_wide) +
            ") (nil))",
        "(set (reg:DI 8 t0) (xor:DI (reg:DI 74) (reg:DI " + std::to_string(p_surv) + ")))",
        "(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:DI 8 t0))",
        "(set (reg:DI 8 t0) (ior:DI (reg:DI 75) (reg:DI " + std::to_string(base_hi) + ")))",
        "(set (mem:DI (reg:SI 29 sp)) (reg:DI 8 t0))",
        "(set (reg:DI " + std::to_string(p_surv + 1) + ") (xor:DI (reg:DI 72) (reg:DI 73)))",
        "(set (reg:DI " + std::to_string(p_surv + 2) + ") (ior:DI (reg:DI 74) (reg:DI 75)))",
        "(set (reg:DI " + std::to_string(p_surv + 3) + ") (and:DI (reg:DI " +
            std::to_string(p_surv + 1) + ") (reg:DI " + std::to_string(p_surv + 2) + ")))",
        "(set (reg:DI " + std::to_string(p_surv + 4) + ") (xor:DI (reg:DI " +
            std::to_string(p_surv + 3) + ") (reg:DI " + std::to_string(p_surv) + ")))",
        "(set (reg:DI " + std::to_string(p_surv + 1) + ") (ior:DI (reg:DI " +
            std::to_string(p_surv + 1) + ") (reg:DI " + std::to_string(base_hi + 1) + ")))",
        "(set (reg:DI " + std::to_string(p_surv + 2) + ") (and:DI (reg:DI " +
            std::to_string(p_surv + 2) + ") (reg:DI " + std::to_string(base_hi) + ")))",
        "(set (reg:DI " + std::to_string(p_surv + 3) + ") (xor:DI (reg:DI " +
            std::to_string(p_surv + 3) + ") (reg:DI " + std::to_string(p_surv + 4) + ")))",
        "(set (reg:DI " + std::to_string(p_surv + 4) + ") (ior:DI (reg:DI " +
            std::to_string(p_surv + 4) + ") (reg:DI " + std::to_string(p_surv) + ")))",
        "(set (reg:DI " + std::to_string(p_surv + 1) + ") (xor:DI (reg:DI " +
            std::to_string(p_surv + 1) + ") (reg:DI " + std::to_string(p_surv + 3) + ")))",
        "(set (reg:DI " + std::to_string(p_surv + 2) + ") (ior:DI (reg:DI " +
            std::to_string(p_surv + 2) + ") (reg:DI " + std::to_string(p_surv + 4) + ")))",
        "(set (reg:DI " + std::to_string(p_surv + 3) + ") (and:DI (reg:DI 72) (reg:DI 73)))",
        "(set (reg:DI " + std::to_string(p_surv + 4) + ") (xor:DI (reg:DI 74) (reg:DI 75)))",
        "(set (reg:DI " + std::to_string(p_surv + 1) + ") (ior:DI (reg:DI " +
            std::to_string(base_hi) + ") (reg:DI " + std::to_string(base_hi + 1) + ")))",
        "(set (reg:DI " + std::to_string(p_surv + 2) + ") (xor:DI (reg:DI " +
            std::to_string(p_surv) + ") (reg:DI 73)))",
        "(set (reg:DI " + std::to_string(p_surv + 3) + ") (ior:DI (reg:DI 74) (reg:DI " +
            std::to_string(base_hi) + ")))",
        "(set (reg:DI " + std::to_string(p_surv + 4) + ") (and:DI (reg:DI 75) (reg:DI " +
            std::to_string(base_hi + 1) + ")))",
        "(set (reg:DI " + std::to_string(p_surv + 1) + ") (xor:DI (reg:DI " +
            std::to_string(p_surv) + ") (reg:DI 73)))",
        "(set (reg:DI " + std::to_string(p_surv + 2) + ") (ior:DI (reg:DI " +
            std::to_string(base_hi) + ") (reg:DI " + std::to_string(base_hi + 1) + ")))",
        "(set (reg:DI " + std::to_string(p_surv + 3) + ") (xor:DI (reg:DI " +
            std::to_string(p_surv) + ") (reg:DI 74)))",
        "(set (reg:DI " + std::to_string(p_surv + 4) + ") (ior:DI (reg:DI 75) (reg:DI 73)))",
        "(set (reg:DI " + std::to_string(p_surv + 1) + ") (and:DI (reg:DI " +
            std::to_string(base_hi) + ") (reg:DI " + std::to_string(base_hi + 1) + ")))",
        "(set (reg:DI " + std::to_string(p_surv + 2) + ") (xor:DI (reg:DI " +
            std::to_string(p_surv) + ") (reg:DI " + std::to_string(p_surv + 3) + ")))",
        "(set (reg:DI 8 t0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))))",
        "(set (reg:DI " + std::to_string(p_surv + 2) + ") (xor:DI (reg:DI " +
            std::to_string(p_surv + 2) +
            ") (reg:DI 8 t0))) "
            "(expr_list:REG_DEAD (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))) (nil))",
        "(set (reg:SI 9 t1) (and:SI (subreg:SI (reg:DI 72) 1) (const_int 63)))",
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12))) (reg:SI 9 t1))",
        "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12))))",
        "(set (reg:DI " + std::to_string(p_surv + 1) + ") (ashift:DI (reg:DI " +
            std::to_string(p_surv + 4) +
            ") (reg:SI 8 t0))) "
            "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12))) (nil))",
        "(set (reg:DI 8 t0) (mem:DI (reg:SI 29 sp)))",
        "(set (reg/i:DI 2 v0) (ior:DI (reg:DI " + std::to_string(p_surv + 2) +
            ") (reg:DI 8 t0))) (expr_list:REG_DEAD (mem:DI (reg:SI 29 sp)) (nil))",
        "(set (reg/i:DI 2 v0) (xor:DI (reg/i:DI 2 v0) (reg:DI " + std::to_string(p_surv + 1) +
            ")))",
        "(use (reg/i:DI 2 v0))",
    };
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return std::make_tuple(std::move(cfg), p_wide, p_surv);
  };

  {
    auto [cfg, p_wide, p_surv] = make_cfg(/*leave_free_gap=*/true);
    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(cfg, o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    // Surviving pseudo `p_surv` (and `p_wide`) must NOT be shifted when a free
    // gap exists strictly below `p_wide`, while the narrower `SImode` spill
    // pseudo IS attached to `8` into a free gap strictly below `p_wide`.
    ASSERT_TRUE(lifted->sideband.reg_renumber.contains(p_surv)) << lifted->FormatSummary();
    EXPECT_EQ(lifted->sideband.reg_renumber.at(p_surv), 24);
    ASSERT_TRUE(lifted->sideband.reg_renumber.contains(p_wide)) << lifted->FormatSummary();
    EXPECT_EQ(lifted->sideband.reg_renumber.at(p_wide), 8);
    int gap_si_p = -1;
    for (const auto& [p, hr] : lifted->sideband.reg_renumber) {
      if (hr == 8 && p >= 72 && p < p_wide &&
          lifted->FormatSummary().find("(reg:SI " + std::to_string(p) + ")") != std::string::npos) {
        gap_si_p = p;
      }
    }
    EXPECT_GE(gap_si_p, 72) << lifted->FormatSummary();
    EXPECT_LT(gap_si_p, p_wide) << lifted->FormatSummary();
  }

  {
    auto [cfg, p_wide, p_surv] = make_cfg(/*leave_free_gap=*/false);
    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(cfg, o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    // Without a free gap below `p_wide`, rotation shifts `p_wide` upward by +1
    // so the attached `SImode` spill pseudo still precedes it on `8`.
    int narrow_si_p = -1;
    int first_wide_p = std::numeric_limits<int>::max();
    for (const auto& [p, hr] : lifted->sideband.reg_renumber) {
      if (hr != 8 || p < 72) continue;
      if (lifted->FormatSummary().find("(reg:SI " + std::to_string(p) + ")") != std::string::npos) {
        narrow_si_p = p;
      } else if (lifted->FormatSummary().find("(reg:DI " + std::to_string(p) + ")") !=
                 std::string::npos) {
        first_wide_p = std::min(first_wide_p, p);
      }
    }
    EXPECT_GE(narrow_si_p, 72) << lifted->FormatSummary();
    EXPECT_LT(narrow_si_p, first_wide_p) << lifted->FormatSummary();
  }
}

class InvertReloadCorpusTest : public InvertReloadTest,
                               public ::testing::WithParamInterface<RoundTripTestCase> {};

TEST_P(InvertReloadCorpusTest, All4172CasesSatisfyBoundaryAndFreshPreReloadRightInverse) {
  const RoundTripTestCase& tc = GetParam();
  const absl::StatusOr<const FunctionCompilationTrace*> cached_trace =
      gcc_harness::GetCachedSharedCorpusTrace(tc.test_name);
  ASSERT_TRUE(cached_trace.ok()) << tc.test_name << ": " << cached_trace.status();
  const FunctionCompilationTrace& trace = **cached_trace;

  ctx->BeginFunction("harness_func");
  hooks->ApplyCompilationProfile(trace.stage0_input.profile);
  regclass_init();
  ASSERT_FALSE(trace.subfunction_snapshots.empty())
      << "Failed to capture snapshots for " << tc.test_name;

  ReloadOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);

  // 1. Isolated `SubfunctionId::kReload` boundary right-inverse (`f(g(x)) == x`).
  bool found_reload = false;
  for (const SubfunctionBoundarySnapshot& snap : trace.subfunction_snapshots) {
    if (snap.subfunction_id == SubfunctionId::kReload) {
      found_reload = true;
      const RightInverseResult vres = verifier.VerifySubfunctionBoundaryRightInverse(snap);
      const CompilationProfile prof{snap.optimize_level, snap.c_flags, snap.gp_symbol_sizes};
      const absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(snap.post_state, prof);
      EXPECT_TRUE(vres.matches) << "Case " << tc.test_name
                                << " failed VerifySubfunctionBoundaryRightInverse(kReload): "
                                << vres.diff_detail << "\nsnap.pre_state:\n"
                                << snap.pre_state.FormatSummary() << "\nlifted:\n"
                                << (lifted.ok() ? lifted->FormatSummary()
                                                : std::string(lifted.status().message()));
    }
  }
  EXPECT_TRUE(found_reload) << "Missing kReload snapshot for " << tc.test_name;

  // 2. Fresh cumulative composition (`Stages 0..3` via `LiftCumulativeChain` ->
  //    `InvertAlterReg` -> `InvertReload`) and fresh-context forward replay to
  //    bit-exact `.text` machine words, relocations, jump tables, and constant pools.
  const CumulativeLiftChain chain = LiftCumulativeChain(trace.stage0_input, RtlPassKind::kLreg);
  ASSERT_TRUE(chain.stages.contains(RtlPassKind::kGreg))
      << "Empty Pass03 .09.greg CFG on " << tc.test_name;
  const CompilationProfile& effective_profile = chain.effective_profile;
  const RtlControlFlowGraph& fresh_greg = chain.stages.at(RtlPassKind::kGreg);
  ASSERT_FALSE(fresh_greg.rpo_blocks.empty()) << "Empty Pass03 .09.greg CFG on " << tc.test_name;

  const RtlControlFlowGraph lifted_pre_alter = InvertAlterReg(fresh_greg, effective_profile, 72);
  ASSERT_FALSE(lifted_pre_alter.rpo_blocks.empty())
      << "Empty InvertAlterReg CFG on " << tc.test_name;

  const absl::StatusOr<RtlControlFlowGraph> lifted_pre_reload_or =
      InvertReload(lifted_pre_alter, effective_profile);
  ASSERT_TRUE(lifted_pre_reload_or.ok())
      << "Fresh InvertReload failed on " << tc.test_name << ": " << lifted_pre_reload_or.status();
  const RtlControlFlowGraph& lifted_pre_reload = *lifted_pre_reload_or;
  ASSERT_FALSE(lifted_pre_reload.rpo_blocks.empty()) << tc.test_name;
  EXPECT_EQ(lifted_pre_reload.pass, RtlPassKind::kLreg) << tc.test_name;

  ctx->BeginFunction("harness_reload_fresh");
  hooks->ApplyCompilationProfile(effective_profile);
  const RightInverseResult fresh_reload_res = verifier.VerifyReloadRightInverse(lifted_pre_alter);
  EXPECT_TRUE(fresh_reload_res.matches)
      << "Case " << tc.test_name << " failed fresh VerifyReloadRightInverse(lifted_pre_alter): "
      << fresh_reload_res.diff_detail << "\nlifted_pre_alter:\n"
      << lifted_pre_alter.FormatSummary() << "\nlifted_pre_reload:\n"
      << lifted_pre_reload.FormatSummary() << "\nactual:\n"
      << fresh_reload_res.actual_summary;

  for (const auto& [pseudo, hard] : lifted_pre_reload.sideband.reg_renumber) {
    EXPECT_GE(pseudo, 68) << tc.test_name;
    EXPECT_GE(hard, -1) << tc.test_name;
    EXPECT_LT(hard, 68) << tc.test_name;
  }
  if (!fresh_greg.sideband.frame_pointer_needed) {
    EXPECT_FALSE(HasRawSpMemAboveOutgoingArgs(lifted_pre_reload))
        << "Un-eliminated raw $sp local/incoming stack MEM left in fresh lifted_pre_reload on "
        << tc.test_name << ":\n"
        << lifted_pre_reload.FormatSummary();
  }

  // Reset `ctx` and replay forward from `SubfunctionId::kReload` through
  // `RunFinal` + `RunGasMdAssembleWithMetadata` with zero oracle leakage.
  ctx->BeginFunction("harness_func");
  hooks->ApplyCompilationProfile(effective_profile);
  ctx->MaterializeFromCfg(lifted_pre_reload);
  {
    std::string bad_insn;
    ASSERT_TRUE(hooks->ValidateMaterializedInsnsRecognizable(&bad_insn))
        << "Unrecognizable lifted_pre_reload insn on " << tc.test_name << ": " << bad_insn << "\n"
        << lifted_pre_reload.FormatSummary();
  }

  constexpr SubfunctionId kReplaySubs[] = {
      SubfunctionId::kReload,
      SubfunctionId::kAlterReg,
      SubfunctionId::kScheduleBlockSched2,
      SubfunctionId::kDoCrossJump,
      SubfunctionId::kFillSimpleDelaySlots,
      SubfunctionId::kFillEagerDelaySlots,
      SubfunctionId::kRelaxDelaySlots,
      SubfunctionId::kMakeReturnInsns,
  };
  RtlControlFlowGraph current_cfg = lifted_pre_reload;
  RtlControlFlowGraph replayed_post_alter;
  for (SubfunctionId sub : kReplaySubs) {
    current_cfg = hooks
                      ->ExecuteSubfunctionBoundary(
                          sub, current_cfg, {}, effective_profile.optimize_level,
                          effective_profile.c_flags, effective_profile.gp_symbol_sizes)
                      .post_state;
    if (sub == SubfunctionId::kAlterReg) {
      replayed_post_alter = current_cfg;
      EXPECT_EQ(current_cfg.sideband.frame_pointer_needed, fresh_greg.sideband.frame_pointer_needed)
          << "Post-kAlterReg frame_pointer_needed mismatch on " << tc.test_name;
      EXPECT_EQ(current_cfg.sideband.outgoing_args_size, fresh_greg.sideband.outgoing_args_size)
          << "Post-kAlterReg outgoing_args_size mismatch on " << tc.test_name;
    }
  }

  hooks->ApplyCompilationProfile(effective_profile);
  ctx->MaterializeFromCfg(current_cfg);
  {
    std::string bad_insn;
    ASSERT_TRUE(hooks->ValidateMaterializedInsnsRecognizable(&bad_insn))
        << "Unrecognizable post-replay RTL insn on " << tc.test_name << ": " << bad_insn;
  }
  const std::string combined_asm = hooks->RunFinal();
  const Stage0FunctionInput actual_stage0 = hooks->RunGasMdAssembleWithMetadata(combined_asm);
  const std::string stage0_diff =
      CompareStage0ReplayResult(trace.stage0_input, actual_stage0, combined_asm);
  EXPECT_TRUE(stage0_diff.empty())
      << "Fresh Pass00..InvertReload -> forward Stage0 replay mismatch on " << tc.test_name << ":\n"
      << stage0_diff << "\nlifted_pre_reload:\n"
      << lifted_pre_reload.FormatSummary() << "\nreplayed_post_alter:\n"
      << replayed_post_alter.FormatSummary();
}

TEST_F(InvertReloadTest, RestoreSpilledSingleMdPreservesBlockingGprAndRestoresDiMulsidi3) {
  // Mirrors `global.c:955-988` (`find_reg` ascending GPR scan) and
  // `reload1.c:3493-3497` (`spill_hard_reg` -> `retry_global_alloc`):
  // when a 32-bit `DI` `mulsidi3` pseudo (`r82`, allocated to `HI..LO` `64..65`
  // during `global_alloc` and relocated to GPR pair `14..15` by
  // `retry_global_alloc`) overlaps two single-MD `mulsi3` pseudos (`r79 -> 7`
  // and `r77 -> 10`), `RestoreSpilledSingleMdRegRenumber` MUST:
  //   1. NOT promote `r79` from GPR `7` to `65 lo` (because `7` blocks `r77`
  //      from taking `7` instead of `10`), and
  //   2. Restore `r82` from GPR pair `14..15` back to `64 hi`!
  const CompilationProfile o2_prof{2, {"-O2", "-mips1"}, {}};
  ctx->BeginFunction("harness_md_block");
  hooks->ApplyCompilationProfile(o2_prof);
  regclass_init();

  RtlControlFlowGraph lreg_cfg;
  lreg_cfg.pass = RtlPassKind::kLreg;
  lreg_cfg.sideband.max_regno = 75;
  lreg_cfg.sideband.reg_n_refs = {{72, 2}, {73, 2}, {74, 2}};
  lreg_cfg.sideband.reg_live_length = {{72, 4}, {73, 3}, {74, 1}};
  lreg_cfg.sideband.reg_n_deaths = {{72, 1}, {73, 1}, {74, 1}};
  lreg_cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 7};
  RtlBasicBlock bb0;
  bb0.id = 0;
  bb0.AddPatternOnly(
      "(parallel[ (set (reg:SI 72) (mult:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
      "(clobber (scratch:SI)) (clobber (scratch:SI)) ] ) "
      "(expr_list:REG_UNUSED (scratch:SI) (expr_list:REG_UNUSED (scratch:SI) (nil)))");
  bb0.AddPatternOnly(
      "(parallel[ (set (reg:SI 73) (mult:SI (reg:SI 5 a1) (reg:SI 6 a2))) "
      "(clobber (scratch:SI)) (clobber (scratch:SI)) ] ) "
      "(expr_list:REG_DEAD (reg:SI 5 a1) (expr_list:REG_UNUSED (scratch:SI) "
      "(expr_list:REG_UNUSED (scratch:SI) (nil))))");
  bb0.AddPatternOnly(
      "(parallel[ (set (reg:DI 74) (mult:DI (sign_extend:DI (reg:SI 4 a0)) "
      "(sign_extend:DI (reg:SI 6 a2)))) (clobber (scratch:SI)) ] ) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 6 a2) "
      "(expr_list:REG_UNUSED (scratch:SI) (nil))))");
  bb0.AddPatternOnly(
      "(set (mem:DI (reg:SI 7 a3)) (reg:DI 74)) "
      "(expr_list:REG_DEAD (reg:SI 7 a3) (expr_list:REG_DEAD (reg:DI 74) (nil)))");
  bb0.AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 72) (reg:SI 73))) "
      "(expr_list:REG_DEAD (reg:SI 72) (expr_list:REG_DEAD (reg:SI 73) (nil)))");
  bb0.AddPatternOnly("(use (reg/i:SI 2 v0))");
  lreg_cfg.rpo_blocks.push_back(std::move(bb0));

  // 1. Standalone `kGlobalAlloc` -> `kReload` boundary: `r74` gets `64 hi` in
  //    `kGlobalAlloc`, is spilled by `kReload` (`max_allocno == 0`), and
  //    `VerifyReloadRightInverse` succeeds.
  const SubfunctionBoundarySnapshot ga_snap = hooks->ExecuteSubfunctionBoundary(
      SubfunctionId::kGlobalAlloc, lreg_cfg, {}, 2, o2_prof.c_flags);
  ASSERT_TRUE(ga_snap.post_state.sideband.reg_renumber.contains(74));
  ASSERT_EQ(ga_snap.post_state.sideband.reg_renumber.at(74), 64);

  const SubfunctionBoundarySnapshot rel_snap = hooks->ExecuteSubfunctionBoundary(
      SubfunctionId::kReload, ga_snap.post_state, {}, 2, o2_prof.c_flags);
  ReloadOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);
  hooks->ApplyCompilationProfile(o2_prof);
  regclass_init();
  const RightInverseResult vres = verifier.VerifyReloadRightInverse(rel_snap.post_state);
  EXPECT_TRUE(vres.matches) << vres.diff_detail;

  // 2. Full Stage 4 `RunGlobalAlloc()` (`global_alloc` + `reload` with live
  //    `retry_global_alloc`): `spill_hard_reg(65)` relocates `r74` from `64`
  //    to a GPR pair (`2..31`). `InvertReload` must restore `r74` back to `64`
  //    while keeping the blocking `mulsi3` pseudo on its GPR (not `65 lo`).
  ctx->BeginFunction("harness_md_block_stage4");
  hooks->ApplyCompilationProfile(o2_prof);
  regclass_init();
  ctx->MaterializeFromCfg(lreg_cfg);
  hooks->RunGlobalAlloc();
  const RtlControlFlowGraph greg_cfg = ctx->DematerializeToCfg(ctx->GetInsns(), RtlPassKind::kGreg);

  const RtlControlFlowGraph pre_alter = InvertAlterReg(greg_cfg, o2_prof, 72);
  ASSERT_FALSE(pre_alter.rpo_blocks.empty());
  const absl::StatusOr<RtlControlFlowGraph> pre_reload = InvertReload(pre_alter, o2_prof);
  ASSERT_TRUE(pre_reload.ok()) << pre_reload.status();

  bool saw_restored_di_md = false;
  for (const auto& [p, hr_before] : pre_reload->sideband.reg_renumber) {
    if (hr_before == 64) {
      const auto it = pre_alter.sideband.reg_renumber.find(p);
      if (it != pre_alter.sideband.reg_renumber.end() && it->second >= 2 && it->second < 32) {
        saw_restored_di_md = true;
      }
    }
    EXPECT_NE(hr_before, 65) << pre_reload->FormatSummary();
  }
  EXPECT_TRUE(saw_restored_di_md) << pre_reload->FormatSummary();
}

TEST_F(InvertReloadTest, FoldSpilledInputReloadPreservesEmptyCallFusageAndO0NonMulsidi3DiSpill) {
  // 1. Verify `InvertReload` preserves `has_explicit_call_fusage == true` with
  //    empty `call_fusage` on a 0-arg `CALL_INSN` even when a spilled pseudo is
  //    reloaded immediately after/around the call (`reload1.c:658`).
  {
    const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000"}, {}};
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.saved_gpr_regnos = {31};
    cfg.sideband.max_regno = 74;
    cfg.sideband.reg_renumber[72] = 8;
    cfg.sideband.reg_renumber[73] = 8;

    RtlBasicBlock bb0;
    bb0.id = 0;
    bb0.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 11)))");
    bb0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 72)) "
        "(expr_list:REG_DEAD (reg:SI 72) (nil))");
    RtlInsn zero_arg_call;
    zero_arg_call.canonical_pattern =
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"ZeroArgFn\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )";
    zero_arg_call.has_explicit_call_fusage = true;
    zero_arg_call.call_fusage.clear();
    bb0.AddInsn(std::move(zero_arg_call));
    bb0.AddPatternOnly("(set (reg:SI 73) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    bb0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 73))) "
        "(expr_list:REG_DEAD (reg:SI 73) (nil))");
    bb0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks.push_back(std::move(bb0));

    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(cfg, o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    bool saw_zero_arg_call = false;
    for (const RtlInsn& rinsn : lifted->rpo_blocks[0].rtl_insns) {
      if (rinsn.canonical_pattern.find("ZeroArgFn") != std::string::npos) {
        saw_zero_arg_call = true;
        EXPECT_TRUE(rinsn.has_explicit_call_fusage);
        EXPECT_TRUE(rinsn.call_fusage.empty());
      }
    }
    EXPECT_TRUE(saw_zero_arg_call);
  }

  // 2. Verify `-O0` (`stupid.c:340-397`, `config/mips/mips.h:1273`): on `-mgp32`,
  //    a non-`mulsidi3` `DImode` spill slot spanning a call when all even
  //    callee-saved GPR pairs (`16..17, 18..19, 20..21, 22..23`) are busy is
  //    reconstructed cleanly and passes `VerifyReloadRightInverse`.
  {
    const std::vector<std::string> o0_flags = {"-O0", "-mips2", "-mcpu=r4000"};
    const std::string o0_di_src =
        "extern long long ExtDi0(long long x);\n"
        "long long O0NonMulsidi3DiPressure(const long long* p) {\n"
        "  long long a0 = p[0], a1 = p[1], a2 = p[2], a3 = p[3], a4 = p[4], a5 = p[5];\n"
        "  long long r = ExtDi0(a0 + a1);\n"
        "  return r + a0 + a1 + a2 + a3 + a4 + a5;\n"
        "}\n";
    ctx->BeginFunction("harness_o0_di");
    hooks->ApplyCompilationProfile({0, o0_flags, {}});
    regclass_init();
    const FunctionCompilationTrace trace =
        hooks->TraceForwardCompilation(o0_di_src, "O0NonMulsidi3DiPressure", o0_flags);
    bool found_reload = false;
    ReloadOnlyInverseProvider provider;
    RightInverseVerifier verifier(ctx, hooks, &provider);
    for (const SubfunctionBoundarySnapshot& snap : trace.subfunction_snapshots) {
      if (snap.subfunction_id == SubfunctionId::kReload) {
        found_reload = true;
        const RightInverseResult vres = verifier.VerifySubfunctionBoundaryRightInverse(snap);
        EXPECT_TRUE(vres.matches) << vres.diff_detail;
      }
    }
    EXPECT_TRUE(found_reload);
  }
}

TEST_F(InvertReloadTest,
       RestoresCrossTierMatchScratchClobbersWhilePreservingSameTierLocalScratches) {
  // Mirrors `reload1.c:3690-3711` (`order_regs_for_reload`) and
  // `local-alloc.c:2320`: in a register bank with no spilled pseudos, a tier-0
  // (`unused call-used`) `match_scratch` clobber strictly preceding a tier-1
  // (`callee-saved`) earlyclobber reload reg (`t8`/`t9` ahead of `s0` on
  // `ffssi2`) was allocated by `reload` and must be restored to `(scratch:SI)`,
  // whereas same-tier tier-0 clobbers (`v0`/`v1` alongside earlyclobber reload
  // regs `a2`/`a3` on `movstrsi_internal`) were allocated by `local_alloc` and
  // must stay hard registers.
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}, {}};

  // 1. Cross-tier positive (`ffssi2`: tier-0 `24 t8`/`25 t9` preceding tier-1
  //    earlyclobber output reload reg `16 s0` when `2..15` are occupied).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.max_regno = 88;
    cfg.sideband.reg_renumber = {
        {72, 2},  {73, 3},  {74, 4},  {75, 5},  {76, 6},  {77, 7},  {78, 8}, {79, 9},
        {80, 10}, {81, 11}, {82, 12}, {83, 13}, {84, 14}, {85, 15}, {86, 2},
    };
    RtlBasicBlock bb0;
    bb0.id = 0;
    bb0.AddPatternOnly(
        "(parallel[ (set (reg:SI 16 s0) (ffs:SI (reg:SI 72))) "
        "(clobber (reg:SI 24 t8)) (clobber (reg:SI 25 t9)) ] ) "
        "(expr_list:REG_DEAD (reg:SI 72) "
        "(expr_list:REG_UNUSED (reg:SI 24 t8) (expr_list:REG_UNUSED (reg:SI 25 t9) (nil))))");
    bb0.AddPatternOnly("(set (reg:SI 86) (reg:SI 16 s0))");
    bb0.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 86)) (expr_list:REG_DEAD (reg:SI 86) (nil))");
    bb0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks.push_back(std::move(bb0));

    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(cfg, o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    const std::string ffs_insn = lifted->rpo_blocks[0].instructions[0];
    EXPECT_NE(ffs_insn.find("(set (reg:SI 86) (ffs:SI (reg:SI 72)))"), std::string::npos)
        << lifted->FormatSummary();
    EXPECT_NE(ffs_insn.find("(clobber (scratch:SI)) (clobber (scratch:SI))"), std::string::npos)
        << lifted->FormatSummary();
  }

  // 1b. Mixed proven tier-1 + preceding tier-0 (`ffssi2`: tier-0 `25 t9` plus
  //     already-proven tier-1 `16 s0` clobber when `16 s0`/`17 s1` are proven
  //     earlyclobber reload regs in a bank without spilled pseudos).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.max_regno = 92;
    cfg.sideband.reg_renumber = {
        {72, 2},  {73, 3},  {74, 4},  {75, 5},  {76, 6},  {77, 7},  {78, 8},
        {79, 9},  {80, 10}, {81, 11}, {82, 12}, {83, 13}, {84, 14}, {85, 15},
        {86, 24}, {87, 8},  {88, 10}, {89, 10}, {90, 2},
    };
    RtlBasicBlock bb0;
    bb0.id = 0;
    bb0.AddPatternOnly(
        "(parallel[ (set (reg:DI 16 s0) (plus:DI (reg:DI 87) (reg:DI 88))) "
        "(clobber (reg:SI 86)) ] ) "
        "(expr_list:REG_DEAD (reg:DI 87) (expr_list:REG_DEAD (reg:DI 88) "
        "(expr_list:REG_UNUSED (reg:SI 86) (nil))))");
    bb0.AddPatternOnly("(set (reg:DI 89) (reg:DI 16 s0))");
    bb0.AddPatternOnly(
        "(parallel[ (set (reg:SI 17 s1) (ffs:SI (reg:SI 72))) "
        "(clobber (reg:SI 25 t9)) (clobber (reg:SI 16 s0)) ] ) "
        "(expr_list:REG_DEAD (reg:SI 72) "
        "(expr_list:REG_UNUSED (reg:SI 25 t9) (expr_list:REG_UNUSED (reg:SI 16 s0) (nil))))");
    bb0.AddPatternOnly("(set (reg:SI 90) (reg:SI 17 s1))");
    bb0.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 90)) (expr_list:REG_DEAD (reg:SI 90) (nil))");
    bb0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks.push_back(std::move(bb0));

    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(cfg, o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    bool saw_restored_ffs = false;
    for (const std::string& insn : lifted->rpo_blocks[0].instructions) {
      if (insn.find("ffs:SI") != std::string::npos) {
        saw_restored_ffs =
            (insn.find("(set (reg:SI 90) (ffs:SI (reg:SI 72)))") != std::string::npos &&
             insn.find("(clobber (scratch:SI)) (clobber (scratch:SI))") != std::string::npos);
      }
    }
    EXPECT_TRUE(saw_restored_ffs) << lifted->FormatSummary();
  }

  // 2. Same-tier negative (`movstrsi_internal`: tier-0 `2 v0`/`3 v1` clobbers
  //    alongside same-tier tier-0 earlyclobber reload regs `6 a2`/`7 a3`).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.max_regno = 72;
    RtlBasicBlock bb0;
    bb0.id = 0;
    bb0.AddPatternOnly(
        "(parallel[ (set (mem:BLK (reg:SI 4 a0)) (mem:BLK (reg:SI 5 a1))) "
        "(clobber (reg:SI 2 v0)) (clobber (reg:SI 3 v1)) "
        "(clobber (reg:SI 6 a2)) (clobber (reg:SI 7 a3)) "
        "(use (const_int 8)) (use (const_int 1)) (use (const_int 0)) ] ) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) "
        "(expr_list:REG_UNUSED (reg:SI 2 v0) (expr_list:REG_UNUSED (reg:SI 3 v1) (nil)))))");
    bb0.AddPatternOnly("(set (reg:SI 4 a0) (reg:SI 6 a2))");
    bb0.AddPatternOnly("(set (reg:SI 5 a1) (reg:SI 7 a3))");
    cfg.rpo_blocks.push_back(std::move(bb0));

    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(cfg, o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    const std::string movstr_insn = lifted->rpo_blocks[0].instructions[0];
    EXPECT_NE(movstr_insn.find("(clobber (reg:SI 4 a0)) (clobber (reg:SI 5 a1))"),
              std::string::npos)
        << lifted->FormatSummary();
    EXPECT_NE(movstr_insn.find("(clobber (reg:SI 2 v0)) (clobber (reg:SI 3 v1))"),
              std::string::npos)
        << lifted->FormatSummary();
    EXPECT_EQ(movstr_insn.find("(scratch:SI)"), std::string::npos) << lifted->FormatSummary();
  }

  // 2b. Tier-0 proven-spill negative (`fix_truncsfsi2`: tier-0 `32 $f0` is in
  //     `proven_spill_regs` solely from a cross-bank GPR->FPR input reload of
  //     `(reg:SF 6 a2)` with no spilled FPR pseudos; `local_alloc` already
  //     allocated `(clobber (reg:SF 32 $f0))`, so it must stay a hard reg).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.max_regno = 74;
    cfg.sideband.reg_renumber = {{72, 44}, {73, 44}};
    RtlBasicBlock bb0;
    bb0.id = 0;
    bb0.AddPatternOnly(
        "(set (reg:SF 72) (plus:SF (reg:SF 44 $f12) (reg:SF 46 $f14))) "
        "(expr_list:REG_DEAD (reg:SF 44 $f12) (expr_list:REG_DEAD (reg:SF 46 $f14) (nil)))");
    bb0.AddPatternOnly("(set (reg:SF 32 $f0) (reg:SF 6 a2))");
    bb0.AddPatternOnly(
        "(set (reg:SF 73) (mult:SF (reg:SF 72) (reg:SF 32 $f0))) "
        "(expr_list:REG_DEAD (reg:SF 72) (expr_list:REG_DEAD (reg:SF 6 a2) (nil)))");
    bb0.AddPatternOnly(
        "(parallel[ (set (reg/i:SI 2 v0) (fix:SI (reg:SF 73))) "
        "(clobber (reg:SI 3 v1)) (clobber (reg:SF 32 $f0)) ] ) "
        "(expr_list:REG_DEAD (reg:SF 73) "
        "(expr_list:REG_UNUSED (reg:SF 32 $f0) (expr_list:REG_UNUSED (reg:SI 3 v1) (nil))))");
    bb0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks.push_back(std::move(bb0));

    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(cfg, o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    bool saw_preserved_fix = false;
    for (const std::string& insn : lifted->rpo_blocks[0].instructions) {
      if (insn.find("fix:SI") != std::string::npos) {
        saw_preserved_fix = (insn.find("(clobber (reg:SF 32 $f0))") != std::string::npos &&
                             insn.find("(scratch:SF)") == std::string::npos);
      }
    }
    EXPECT_TRUE(saw_preserved_fix) << lifted->FormatSummary();
  }
}

TEST_F(InvertReloadTest, ScanEightByteSpillSlotsExcludesRegEquivAndHonorsSetjmpSpills) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}, {}};

  // 1. Positive + negative `REG_EQUIV` exclusion (`local-alloc.c:990-1055`):
  //    even when accessed via a raw hard register (`$f0`), a top-of-frame slot
  //    referenced by `REG_EQUIV (mem ...)` is a pre-reload local and must NOT
  //    be lifted as a spilled pseudo or shrink `frame_size_bytes`.
  auto build_equiv_cfg = [](bool add_reg_equiv) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.max_regno = 74;
    cfg.sideband.reg_renumber = {{72, 34}};
    RtlBasicBlock bb0;
    bb0.id = 0;
    bb0.AddPatternOnly(
        "(set (reg:DF 72) (plus:DF (reg:DF 44 $f12) (reg:DF 46 $f14))) "
        "(expr_list:REG_DEAD (reg:DF 44 $f12) (expr_list:REG_DEAD (reg:DF 46 $f14) (nil)))");
    bb0.AddPatternOnly(
        "(set (mem:DF (reg:SI 29 sp)) (reg:DF 72)) "
        "(expr_list:REG_DEAD (reg:DF 72) (nil))");
    bb0.AddPatternOnly(add_reg_equiv ? "(set (reg:DF 32 $f0) (mem:DF (reg:SI 29 sp))) "
                                       "(expr_list:REG_EQUIV (mem:DF (reg:SI 29 sp)) (nil))"
                                     : "(set (reg:DF 32 $f0) (mem:DF (reg:SI 29 sp)))");
    bb0.AddPatternOnly("(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 32 $f0) (reg:DF 32 $f0)))");
    bb0.AddPatternOnly("(use (reg/i:DF 32 $f0))");
    cfg.rpo_blocks.push_back(std::move(bb0));
    return cfg;
  };
  {
    const absl::StatusOr<RtlControlFlowGraph> lifted =
        InvertReload(build_equiv_cfg(/*add_reg_equiv=*/true), o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_EQ(lifted->sideband.frame_size_bytes, 8) << lifted->FormatSummary();
    EXPECT_NE(lifted->FormatSummary().find("(mem:DF (reg:SI 30 $fp))"), std::string::npos)
        << lifted->FormatSummary();
  }
  {
    const absl::StatusOr<RtlControlFlowGraph> lifted =
        InvertReload(build_equiv_cfg(/*add_reg_equiv=*/false), o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_EQ(lifted->sideband.frame_size_bytes, 0) << lifted->FormatSummary();
  }

  // 2. Positive + negative `returns_twice` (`calls.c:855-888`, `global.c:388`):
  //    when `_setjmp` is called, a regular-pseudo-accessed slot stays a valid
  //    spill candidate even while `$s0..$s7` are unused; without `_setjmp`,
  //    unused callee-saved GPRs invalidate the slot as a local variable.
  auto build_setjmp_cfg = [](const char* callee) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.max_regno = 75;
    cfg.sideband.reg_renumber = {{72, 2}, {73, 3}, {74, 2}};
    RtlBasicBlock bb0;
    bb0.id = 0;
    bb0.AddPatternOnly(
        "(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    // Exercise `HI`/`LO` hard registers (`64`/`65`, `>= 64`) in `o1_used_hrs`
    // to guard against `uint64_t{1} << hr` shift UB.
    bb0.AddPatternOnly(
        "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 72) (reg:SI 5 a1))) "
        "(clobber (reg:SI 64 hi)) ] ) "
        "(expr_list:REG_UNUSED (reg:SI 64 hi) (nil))");
    bb0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 72)) "
        "(expr_list:REG_DEAD (reg:SI 72) (nil))");
    bb0.AddPatternOnly(
        std::string("(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"") + callee +
        "\"))) (const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    bb0.AddPatternOnly("(set (reg:SI 73) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    bb0.AddPatternOnly(
        "(set (reg:SI 74) (plus:SI (reg:SI 73) (reg:SI 2 v0))) "
        "(expr_list:REG_DEAD (reg:SI 73) (expr_list:REG_DEAD (reg:SI 2 v0) (nil)))");
    bb0.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 74)) (expr_list:REG_DEAD (reg:SI 74) (nil))");
    bb0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks.push_back(std::move(bb0));
    return cfg;
  };
  {
    const absl::StatusOr<RtlControlFlowGraph> lifted =
        InvertReload(build_setjmp_cfg("_setjmp"), o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_EQ(lifted->sideband.frame_size_bytes, 0) << lifted->FormatSummary();
  }
  {
    const absl::StatusOr<RtlControlFlowGraph> lifted =
        InvertReload(build_setjmp_cfg("normal_helper"), o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_EQ(lifted->sideband.frame_size_bytes, 8) << lifted->FormatSummary();
  }
}

TEST_F(InvertReloadTest, NestedSpilledPointerMemInsideRegEquivAddressDoesNotInvalidateSpillSlot) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}, {}};

  // Mirrors `reload1.c:2331-2358` (`alter_reg`), `reload1.c:2689-2707` (`eliminate_regs`),
  // `reload1.c:3380-3381` (`eliminate_regs_in_insn`), and `local-alloc.c:990-1055`:
  // - Positive (`nested_in_addr == true`): `[sp+20]` nested inside the address of
  //   `REG_EQUIV (mem:SI (mem:SI [sp+20]))` is a spilled pointer pseudo, so `InvertReload`
  //   still folds `[sp+20]` into a spilled pseudo (`frame_size_bytes == 0`).
  // - Negative (`nested_in_addr == false`): a top-level `REG_EQUIV (mem:SI [sp+20])` proves
  //   `[sp+20]` is a pre-reload local variable (`frame_size_bytes == 8`).
  auto build_cfg = [](bool nested_in_addr) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.max_regno = 74;
    cfg.sideband.reg_renumber = {{72, 16}, {73, 2}};
    RtlBasicBlock bb0;
    bb0.id = 0;
    bb0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 4 a0)) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    bb0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"_setjmp\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    bb0.AddPatternOnly("(set (reg:SI 3 v1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    bb0.AddPatternOnly(
        nested_in_addr
            ? "(set (reg:SI 72) (mem:SI (reg:SI 3 v1))) "
              "(expr_list:REG_EQUIV (mem:SI (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20)))) "
              "(nil))"
            : "(set (reg:SI 72) (mem:SI (reg:SI 3 v1))) "
              "(expr_list:REG_EQUIV (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (nil))");
    bb0.AddPatternOnly(
        "(set (reg:SI 73) (plus:SI (reg:SI 72) (reg:SI 2 v0))) "
        "(expr_list:REG_DEAD (reg:SI 72) (expr_list:REG_DEAD (reg:SI 2 v0) (nil)))");
    bb0.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 73)) (expr_list:REG_DEAD (reg:SI 73) (nil))");
    bb0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks.push_back(std::move(bb0));
    return cfg;
  };

  {
    const absl::StatusOr<RtlControlFlowGraph> lifted =
        InvertReload(build_cfg(/*nested_in_addr=*/true), o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_EQ(lifted->sideband.frame_size_bytes, 0) << lifted->FormatSummary();
    EXPECT_EQ(lifted->FormatSummary().find("(plus:SI (reg:SI 30 $fp) (const_int 20))"),
              std::string::npos)
        << lifted->FormatSummary();
  }
  {
    const absl::StatusOr<RtlControlFlowGraph> lifted =
        InvertReload(build_cfg(/*nested_in_addr=*/false), o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_EQ(lifted->sideband.frame_size_bytes, 8) << lifted->FormatSummary();
  }
}

TEST_F(InvertReloadTest, SubregSpilledSlotAndFallthroughAndCalleeSavedReloads) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2"}};

  // Positive 1 (`reload.c:818-884, 5027`): `(subreg:HI (mem:SI [slot]) 0)` input
  // reload folds into `(subreg:HI (reg:SI p) 0)` and clears the spill slot.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.max_regno = 74;
    cfg.sideband.reg_renumber[72] = 2;
    cfg.sideband.reg_renumber[73] = 3;
    cfg.sideband.basic_block_live_at_start[0] = {4, 29, 31};
    RtlBasicBlock bb0;
    bb0.id = 0;
    bb0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 4 a0)) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    bb0.AddPatternOnly(
        "(set (reg:HI 72) (subreg:HI (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) 0))");
    bb0.AddPatternOnly(
        "(set (reg:SI 73) (zero_extend:SI (reg:HI 72))) (expr_list:REG_DEAD (reg:HI 72) (nil))");
    bb0.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 73)) (expr_list:REG_DEAD (reg:SI 73) (nil))");
    bb0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks.push_back(std::move(bb0));

    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(cfg, o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_EQ(lifted->sideband.frame_size_bytes, 0) << lifted->FormatSummary();
    EXPECT_NE(lifted->FormatSummary().find("(subreg:HI (reg:SI"), std::string::npos)
        << lifted->FormatSummary();
  }

  // Positive 2 & Negative 2 (`reload1.c:3965-3981`): input reload on `$s0` (16)
  // survives across a `CALL_INSN` (callee-saved), whereas caller-saved `$v0` (2)
  // does not inherit across a `CALL_INSN`.
  auto build_call_inherit_cfg = [](int reload_hr) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.max_regno = 75;
    cfg.sideband.reg_renumber[72] = reload_hr;
    cfg.sideband.reg_renumber[73] = 17;
    cfg.sideband.reg_renumber[74] = 18;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    RtlBasicBlock bb0;
    bb0.id = 0;
    bb0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 4 a0)) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    bb0.AddPatternOnly("(set (reg:SI 72) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    bb0.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 72) (const_int 1)))");
    bb0.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"ExtFn\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    bb0.AddPatternOnly(
        "(set (reg:SI 74) (plus:SI (reg:SI 73) (reg:SI 72))) "
        "(expr_list:REG_DEAD (reg:SI 73) (expr_list:REG_DEAD (reg:SI 72) (nil)))");
    bb0.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 74)) (expr_list:REG_DEAD (reg:SI 74) (nil))");
    bb0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks.push_back(std::move(bb0));
    return cfg;
  };
  {
    const absl::StatusOr<RtlControlFlowGraph> lifted =
        InvertReload(build_call_inherit_cfg(/*reload_hr=*/16), o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_EQ(lifted->sideband.frame_size_bytes, 0) << lifted->FormatSummary();
  }
  {
    const absl::StatusOr<RtlControlFlowGraph> lifted =
        InvertReload(build_call_inherit_cfg(/*reload_hr=*/2), o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    // Caller-saved `$v0` does not inherit across `CALL_INSN`, so the explicit
    // reload pseudo `r72` stays visible after the call.
    EXPECT_NE(lifted->FormatSummary().find("(reg:SI 72)"), std::string::npos)
        << lifted->FormatSummary();
  }

  // Positive 3 (`reload1.c:3965-3981`): input reload survives across trailing
  // conditional `JUMP_INSN` into fallthrough block 1, and consumer `REG_EQUIV`
  // does not block `DemoteMultiDefOrFallthroughSpillScratchPseudos`.
  auto build_fallthrough_cfg = [](bool clobber_before_branch) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.max_regno = 75;
    cfg.sideband.reg_renumber[72] = 3;
    cfg.sideband.reg_renumber[73] = 16;
    cfg.sideband.reg_renumber[74] = 17;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    RtlBasicBlock bb0;
    bb0.id = 0;
    bb0.successors = {1, 2};
    bb0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 4 a0))");
    bb0.AddPatternOnly("(set (reg:SI 72) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    if (clobber_before_branch) {
      bb0.AddPatternOnly("(set (reg:SI 72) (const_int 99))");
    }
    bb0.AddPatternOnly(
        "(set (pc) (if_then_else (eq (reg:SI 5 a1) (const_int 0)) "
        "(label_ref 2) (pc)))");
    RtlBasicBlock bb1;
    bb1.id = 1;
    bb1.successors = {2};
    bb1.AddPatternOnly(
        "(set (reg:SI 73) (plus:SI (reg:SI 72) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 72) (expr_list:REG_EQUIV (const_int 5) (nil)))");
    RtlBasicBlock bb2;
    bb2.id = 2;
    bb2.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 73)) (expr_list:REG_DEAD (reg:SI 73) (nil))");
    bb2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks = {std::move(bb0), std::move(bb1), std::move(bb2)};
    return cfg;
  };
  {
    const absl::StatusOr<RtlControlFlowGraph> lifted =
        InvertReload(build_fallthrough_cfg(/*clobber_before_branch=*/false), o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_EQ(lifted->sideband.frame_size_bytes, 0) << lifted->FormatSummary();
  }
  {
    const absl::StatusOr<RtlControlFlowGraph> lifted =
        InvertReload(build_fallthrough_cfg(/*clobber_before_branch=*/true), o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_NE(lifted->rpo_blocks[1].instructions[0].find("(reg:SI 72)"), std::string::npos)
        << lifted->FormatSummary();
  }
}

TEST_F(InvertReloadTest, FprRegEquivConstDoubleDeadAndO0DummyReuseAndFprOutputReload) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2"}};
  const CompilationProfile o0_prof{.optimize_level = 0, .c_flags = {"-O0"}};

  // Positive 1 & Negative 1 (`reload1.c:541-595, 1917-1929`):
  // - Positive: `SF` `REG_EQUIV (MEM)` reload into callee-saved FPR `$f22` (54)
  //   proven by `REG_DEAD (mem:SF ...)` on its dying consumer folds `r73` into
  //   a spilled pseudo; and `FoldSpilledConstDoubleReloads` reclaims a genuine
  //   orphaned `REG_DEAD (reg:DF 80)` pseudo on the `CONST_DOUBLE` consumer.
  // - Negative: without `REG_DEAD (mem:SF ...)` or `is_proven_equiv_mem`, the
  //   `SF` `MEM` reload into `r73` must NOT fold.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.frame_size_bytes = 24;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.max_regno = 82;
    cfg.sideband.reg_renumber[72] = 52;  // live callee-saved SF
    cfg.sideband.reg_renumber[73] = 54;  // SF REG_EQUIV (MEM) reload scratch
    cfg.sideband.reg_renumber[74] = 34;  // DF CONST_DOUBLE reload scratch on proven spill `$f2`
    cfg.sideband.reg_renumber[75] = 32;
    cfg.sideband.reg_renumber[76] = 34;  // DF output reload scratch to spill slot `[fp+16]`
    cfg.sideband.reg_renumber[77] = 34;  // DF input reload scratch from spill slot `[fp+16]`
    cfg.sideband.reg_renumber[78] = 56;  // live callee-saved DF
    cfg.sideband.reg_renumber[79] = 36;
    // Note: `r80` is intentionally absent from `reg_renumber` and all insn
    // patterns, appearing only as an orphaned `REG_DEAD (reg:DF 80)` note.
    cfg.sideband.basic_block_live_at_start[0] = {4, 29, 30, 31, 52, 56};
    RtlBasicBlock bb0;
    bb0.id = 0;
    bb0.AddPatternOnly("(set (reg:DF 76) (plus:DF (reg:DF 78) (reg:DF 78)))");
    bb0.AddPatternOnly(
        "(set (mem:DF (plus:SI (reg:SI 30 $fp) (const_int 16))) (reg:DF 76)) "
        "(expr_list:REG_DEAD (reg:DF 76) (nil))");
    bb0.AddPatternOnly("(set (reg:DF 77) (mem:DF (plus:SI (reg:SI 30 $fp) (const_int 16))))");
    bb0.AddPatternOnly("(set (reg:DF 74) (const_double:DF (const_int 0) 0 1072693248))");
    bb0.AddPatternOnly(
        "(set (reg:DF 79) (plus:DF (reg:DF 77) (reg:DF 74))) "
        "(expr_list:REG_DEAD (reg:DF 80) (nil))");
    bb0.AddPatternOnly("(set (reg:SF 73) (mem:SF (reg:SI 4 a0)))");
    bb0.AddPatternOnly(
        "(set (reg:SF 75) (plus:SF (reg:SF 73) (reg:SF 72))) "
        "(expr_list:REG_DEAD (mem:SF (reg:SI 4 a0)) (nil))");
    bb0.AddPatternOnly(
        "(set (mem:DF (symbol_ref:SI (\"g_df\"))) (reg:DF 79)) "
        "(expr_list:REG_DEAD (reg:DF 79) (nil))");
    bb0.AddPatternOnly(
        "(set (reg/i:SF 32 $f0) (reg:SF 75)) (expr_list:REG_DEAD (reg:SF 75) (nil))");
    bb0.AddPatternOnly("(use (reg/i:SF 32 $f0))");
    cfg.rpo_blocks.push_back(std::move(bb0));

    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(cfg, o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    const std::string summary = lifted->FormatSummary();
    // `r73` folded into an unallocated spilled `REG_EQUIV (mem:SF ...)` pseudo.
    EXPECT_EQ(summary.find("(reg:SF 73)"), std::string::npos) << summary;
    EXPECT_EQ(summary.find("REG_DEAD (mem:SF"), std::string::npos) << summary;
    EXPECT_NE(summary.find("REG_EQUIV (mem:SF (reg:SI 4 a0))"), std::string::npos) << summary;
    EXPECT_FALSE(lifted->sideband.reg_renumber.contains(73)) << summary;
    // `r74` folded by reclaiming orphaned `REG_DEAD (reg:DF 80)` directly.
    EXPECT_EQ(summary.find("(reg:DF 74)"), std::string::npos) << summary;
    EXPECT_NE(summary.find("(set (reg:DF 80) (const_double:DF"), std::string::npos) << summary;
    EXPECT_FALSE(lifted->sideband.reg_renumber.contains(80)) << summary;
  }
  {
    RtlControlFlowGraph neg_cfg;
    neg_cfg.pass = RtlPassKind::kGreg;
    neg_cfg.sideband.max_regno = 76;
    neg_cfg.sideband.reg_renumber[72] = 52;
    neg_cfg.sideband.reg_renumber[73] = 54;
    neg_cfg.sideband.reg_renumber[75] = 32;
    neg_cfg.sideband.basic_block_live_at_start[0] = {4, 29, 31, 52};
    RtlBasicBlock bb0;
    bb0.id = 0;
    bb0.AddPatternOnly("(set (reg:SF 73) (mem:SF (reg:SI 4 a0)))");
    bb0.AddPatternOnly(
        "(set (reg:SF 75) (plus:SF (reg:SF 73) (reg:SF 72))) "
        "(expr_list:REG_DEAD (reg:SF 73) (nil))");
    bb0.AddPatternOnly(
        "(set (reg/i:SF 32 $f0) (reg:SF 75)) (expr_list:REG_DEAD (reg:SF 75) (nil))");
    bb0.AddPatternOnly("(use (reg/i:SF 32 $f0))");
    neg_cfg.rpo_blocks.push_back(std::move(bb0));

    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(neg_cfg, o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_NE(lifted->FormatSummary().find("(reg:SF 73)"), std::string::npos)
        << lifted->FormatSummary();
    ASSERT_TRUE(lifted->sideband.reg_renumber.contains(73));
    EXPECT_EQ(lifted->sideband.reg_renumber.at(73), 54);
  }

  // Positive 2 & Negative 2 (`reload.c:1661-1703` `find_dummy_reload` at `-O0`):
  // input reload on explicitly-used `$a0` (4) folds ONLY when reused as the
  // next instruction's own output register (`dhr == hr == 4`).
  auto build_o0_dummy_cfg = [](int out_hr) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.frame_size_bytes = 24;
    cfg.sideband.max_regno = 77;
    cfg.sideband.reg_renumber[72] = 4;       // input reload on explicitly-used `$a0`
    cfg.sideband.reg_renumber[73] = -1;      // unallocated DI pseudo
    cfg.sideband.reg_renumber[74] = out_hr;  // consumer output hard reg
    cfg.sideband.reg_renumber[75] = 8;       // other input
    cfg.sideband.reg_renumber[76] = 2;       // clobber scratch
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 8, 9, 29, 30, 31};
    RtlBasicBlock bb0;
    bb0.id = 0;
    bb0.AddPatternOnly("(set (reg:SI 4 a0) (const_int 1))");  // marks `$a0` explicit
    bb0.AddPatternOnly("(set (reg:DI 73) (mem:DI (symbol_ref:SI (\"g_di\"))))");
    bb0.AddPatternOnly("(set (reg:DI 72) (reg:DI 73))");
    bb0.AddPatternOnly(
        "(parallel[ (set (reg:DI 74) (plus:DI (reg:DI 72) (reg:DI 75))) "
        "(clobber (reg:SI 76)) ] )");
    bb0.AddPatternOnly("(set (mem:DI (symbol_ref:SI (\"g_out\"))) (reg:DI 74))");
    bb0.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    bb0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks.push_back(std::move(bb0));
    return cfg;
  };
  {
    const absl::StatusOr<RtlControlFlowGraph> lifted =
        InvertReload(build_o0_dummy_cfg(/*out_hr=*/4), o0_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_EQ(lifted->FormatSummary().find("(reg:DI 72)"), std::string::npos)
        << lifted->FormatSummary();
  }
  {
    const absl::StatusOr<RtlControlFlowGraph> lifted =
        InvertReload(build_o0_dummy_cfg(/*out_hr=*/6), o0_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_NE(lifted->FormatSummary().find("(reg:DI 72)"), std::string::npos)
        << lifted->FormatSummary();
  }

  // Positive 3 & Negative 3 (`stupid.c:322-370`, `reload1.c:3628-3711`):
  // `-O0` FPR output reload on `$f6` (38) folds when a lower caller-saved FPR
  // (`$f0` 32) is unoccupied across `[i, i+1]`, and does NOT fold when all
  // lower caller-saved FPRs (`$f0` 32, `$f2` 34, `$f4` 36) are occupied.
  for (bool occupy_lower_fprs : {false, true}) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.max_regno = 78;
    cfg.sideband.reg_renumber[72] = 52;
    cfg.sideband.reg_renumber[73] = 54;
    cfg.sideband.reg_renumber[74] = 38;  // `$f6` candidate output-reload scratch
    cfg.sideband.basic_block_live_at_start[0] = {52, 54, 29, 31};
    RtlBasicBlock bb0;
    bb0.id = 0;
    if (occupy_lower_fprs) {
      cfg.sideband.reg_renumber[75] = 32;  // occupies `$f0` across `[i, i+1]`
      cfg.sideband.reg_renumber[76] = 34;  // occupies `$f2` across `[i, i+1]`
      cfg.sideband.reg_renumber[77] = 36;  // occupies `$f4` across `[i, i+1]`
      bb0.AddPatternOnly("(set (reg:SF 75) (mem:SF (symbol_ref:SI (\"g_f0\"))))");
      bb0.AddPatternOnly("(set (reg:SF 76) (mem:SF (symbol_ref:SI (\"g_f2\"))))");
      bb0.AddPatternOnly("(set (reg:SF 77) (mem:SF (symbol_ref:SI (\"g_f4\"))))");
    }
    bb0.AddPatternOnly("(set (reg:SF 74) (plus:SF (reg:SF 72) (reg:SF 73)))");
    bb0.AddPatternOnly("(set (reg:SF 5 a1) (reg:SF 74))");
    if (occupy_lower_fprs) {
      bb0.AddPatternOnly("(set (mem:SF (symbol_ref:SI (\"g_o0\"))) (reg:SF 75))");
      bb0.AddPatternOnly("(set (mem:SF (symbol_ref:SI (\"g_o2\"))) (reg:SF 76))");
      bb0.AddPatternOnly("(set (mem:SF (symbol_ref:SI (\"g_o4\"))) (reg:SF 77))");
    }
    bb0.AddPatternOnly(
        "(parallel[ (set (reg:SF 32 $f0) (call (mem:SI (symbol_ref:SI (\"Fn\"))) (const_int 16))) "
        "(clobber (reg:SI 31 ra)) ] )");
    bb0.AddPatternOnly("(use (reg/i:SF 32 $f0))");
    cfg.rpo_blocks.push_back(std::move(bb0));
    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(cfg, o0_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    if (!occupy_lower_fprs) {
      EXPECT_EQ(lifted->FormatSummary().find("(reg:SF 74)"), std::string::npos)
          << lifted->FormatSummary();
    } else {
      EXPECT_NE(lifted->FormatSummary().find("(reg:SF 74)"), std::string::npos)
          << lifted->FormatSummary();
    }
  }
}

TEST_F(InvertReloadTest, FoldMdOutputReloadsNonAdjacentDiMultHardGprAndCallBarrier) {
  // Mirrors `config/mips/mips.md:963-972, 1014-1023` (`mulsidi3_internal` /
  // `umulsidi3_internal`) + `reload1.c:6490, 6583`: at `-O2+`, `sched2` can
  // separate `(set (reg:DI 64 hi) (mult:DI ...))` from its hard-GPR output
  // reload `(set (reg:DI 16 s0) (reg:DI 64 hi))`. Fold across independent
  // insns, but never across an intervening `CALL_INSN`.
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  auto make_cfg = [](bool insert_call_barrier) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.max_regno = 74;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    RtlBasicBlock bb0;
    bb0.id = 0;
    bb0.AddPatternOnly(
        "(parallel[ (set (reg:DI 64 hi) (mult:DI (zero_extend:DI (reg:SI 4 a0)) "
        "(zero_extend:DI (reg:SI 5 a1)))) (clobber (reg:SI 65 lo)) ] ) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) "
        "(expr_list:REG_UNUSED (reg:SI 65 lo) (nil))))");
    if (insert_call_barrier) {
      bb0.AddPatternOnly(
          "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Helper\"))) "
          "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    } else {
      bb0.AddPatternOnly("(set (reg:SI 2 v0) (const_int 1))");
    }
    bb0.AddPatternOnly("(set (reg:DI 16 s0) (reg:DI 64 hi))");
    bb0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 2 v0)))");
    bb0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks.push_back(std::move(bb0));
    return cfg;
  };
  {
    const absl::StatusOr<RtlControlFlowGraph> lifted =
        InvertReload(make_cfg(/*insert_call_barrier=*/false), o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    const std::string summary = lifted->FormatSummary();
    EXPECT_NE(summary.find("(set (reg:DI 16 s0) (mult:DI"), std::string::npos) << summary;
    EXPECT_EQ(summary.find("(set (reg:DI 16 s0) (reg:DI 64 hi))"), std::string::npos) << summary;
  }
  {
    const absl::StatusOr<RtlControlFlowGraph> lifted =
        InvertReload(make_cfg(/*insert_call_barrier=*/true), o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    const std::string summary = lifted->FormatSummary();
    EXPECT_EQ(summary.find("(set (reg:DI 16 s0) (mult:DI"), std::string::npos) << summary;
    EXPECT_NE(summary.find("(set (reg:DI 16 s0) (reg:DI 64 hi))"), std::string::npos) << summary;
  }
}

TEST_F(InvertReloadTest, CleanupReversedReloadRegsEnforcesSingleModePerPseudo) {
  // Mirrors `emit-rtl.c:515-520` (`gen_reg_rtx`): every pseudo register has a
  // single canonical `regno_reg_rtx[p]` mode. `CleanupReversedReloadRegsExplicitUses`
  // must split `PARALLEL` `SET_DEST` definitions into fresh single-mode pseudos
  // and must never collapse cross-block distinct-mode references into one pseudo.
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};
  auto assert_single_mode_per_pseudo = [](const RtlControlFlowGraph& cfg) {
    absl::flat_hash_map<int, RtlMachineMode> seen_mode;
    for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
      for (const std::string& insn_str : blk.instructions) {
        auto parsed = ParsePatternAndNotes(insn_str);
        ASSERT_TRUE(parsed.ok()) << insn_str;
        auto check_expr = [&](const RtlExpr& expr) {
          expr.Visit([&](const RtlExpr& n) {
            if (n.IsPseudoReg()) {
              auto [it, inserted] = seen_mode.emplace(n.RegNo(), n.mode);
              EXPECT_EQ(it->second, n.mode)
                  << "Pseudo reg " << n.RegNo() << " used with multiple modes in: " << insn_str;
            }
          });
        };
        check_expr(parsed->pattern);
        for (const RtlRegNote& note : parsed->reg_notes) {
          check_expr(note.datum);
        }
      }
    }
  };

  // Positive: single-block reversed reload reg `$v1` (3) defined once by a
  // `PARALLEL` (`SI`) and once by a `SET` (`DI`) splits into distinct pseudos.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.max_regno = 74;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    RtlBasicBlock bb0;
    bb0.id = 0;
    // Spill slot `[sp+20]` uses `$v1` (3) so `3` enters `reversed_reload_regs`.
    bb0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 4 a0)) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    bb0.AddPatternOnly("(set (reg:SI 3 v1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    bb0.AddPatternOnly(
        "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 3 v1))) "
        "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) "
        "(nil))");
    bb0.AddPatternOnly(
        "(parallel[ (set (reg:SI 3 v1) (div:SI (reg:SI 5 a1) (const_int 3))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) ] )");
    bb0.AddPatternOnly(
        "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 3 v1))) "
        "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
    bb0.AddPatternOnly("(set (reg:DI 3 v1) (mem:DI (symbol_ref:SI (\"g_di\"))))");
    bb0.AddPatternOnly(
        "(set (mem:DI (symbol_ref:SI (\"g_out\"))) (reg:DI 3 v1)) "
        "(expr_list:REG_DEAD (reg:DI 3 v1) (nil))");
    bb0.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 16 s0))");
    bb0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks.push_back(std::move(bb0));
    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(cfg, o1_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    assert_single_mode_per_pseudo(*lifted);
  }

  // Negative: cross-block reversed reload reg `$v1` (3) with `SI` in block 0
  // and `DI` in block 1 must NOT be collapsed into a single multi-mode pseudo.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.max_regno = 74;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {16, 29, 31};
    RtlBasicBlock bb0;
    bb0.id = 0;
    bb0.successors = {1};
    bb0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 4 a0)) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    bb0.AddPatternOnly("(set (reg:SI 3 v1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    bb0.AddPatternOnly(
        "(set (reg:SI 16 s0) (plus:SI (reg:SI 5 a1) (reg:SI 3 v1))) "
        "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) "
        "(nil))");
    bb0.AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 16 s0) (const_int 1)))");
    bb0.AddPatternOnly(
        "(set (reg:SI 16 s0) (xor:SI (reg:SI 16 s0) (reg:SI 3 v1))) "
        "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
    RtlBasicBlock bb1;
    bb1.id = 1;
    bb1.predecessors = {0};
    bb1.AddPatternOnly("(set (reg:DI 3 v1) (mem:DI (symbol_ref:SI (\"g_di\"))))");
    bb1.AddPatternOnly(
        "(set (mem:DI (symbol_ref:SI (\"g_out\"))) (reg:DI 3 v1)) "
        "(expr_list:REG_DEAD (reg:DI 3 v1) (nil))");
    bb1.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 16 s0))");
    bb1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks.push_back(std::move(bb0));
    cfg.rpo_blocks.push_back(std::move(bb1));
    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(cfg, o1_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    assert_single_mode_per_pseudo(*lifted);
  }
}

TEST_F(InvertReloadTest, FinalizePreReloadLivenessRestoresCallerSaveMissingDeadNote) {
  // Mirrors `caller-save.c:261-276, 395-488, 665`, `reload1.c:1905`, and
  // `toplev.c:3387-3395`: at `-O2` when a pseudo crosses a `CALL_INSN`
  // (`caller_save_needed` may be set), if a dead call-clobbered hard reg
  // (`$t0` = 8) lacks `(REG_DEAD (reg:SI 8 t0))` before the `CALL_INSN` with no
  // save area (`regno_save_mem[8][1] == 0`), `FinalizePreReloadLivenessAndSideband`
  // restores the `REG_DEAD` note so `save_call_clobbered_regs` does not abort.
  // Without a `CALL_INSN` or at `-O1` (`flag_caller_saves == 0`), unrelated
  // missing notes are not spuriously added.
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};
  auto make_cfg = [](bool include_call) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.max_regno = 74;
    cfg.sideband.reg_renumber[72] = 16;
    cfg.sideband.basic_block_live_at_start[0] = {4, 29, 31};
    RtlBasicBlock bb0;
    bb0.id = 0;
    bb0.AddPatternOnly("(set (reg:SI 72) (const_int 1))");
    bb0.AddPatternOnly("(set (reg:SI 8 t0) (const_int 7))");
    // Deliberately omit `(REG_DEAD (reg:SI 8 t0))` on the last pre-call use.
    bb0.AddPatternOnly("(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (reg:SI 8 t0)))");
    if (include_call) {
      bb0.AddPatternOnly(
          "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Callee\"))) "
          "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
      bb0.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 72))) "
          "(expr_list:REG_DEAD (reg:SI 72) (nil))");
    } else {
      bb0.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 72))) "
          "(expr_list:REG_DEAD (reg:SI 72) (nil))");
    }
    bb0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks.push_back(std::move(bb0));
    return cfg;
  };
  auto has_restored_t0_dead = [](const RtlControlFlowGraph& cfg) {
    if (cfg.rpo_blocks.empty()) return false;
    for (const std::string& s : cfg.rpo_blocks[0].instructions) {
      if (s.find("plus:SI (reg:SI 4 a0)") != std::string::npos &&
          s.find("REG_DEAD (reg:SI 8 t0)") != std::string::npos) {
        return true;
      }
    }
    return false;
  };
  {
    const absl::StatusOr<RtlControlFlowGraph> lifted =
        InvertReload(make_cfg(/*include_call=*/true), o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_TRUE(has_restored_t0_dead(*lifted)) << lifted->FormatSummary();
  }
  {
    const absl::StatusOr<RtlControlFlowGraph> lifted =
        InvertReload(make_cfg(/*include_call=*/false), o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_FALSE(has_restored_t0_dead(*lifted)) << lifted->FormatSummary();
  }
  {
    const absl::StatusOr<RtlControlFlowGraph> lifted =
        InvertReload(make_cfg(/*include_call=*/true), o1_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_FALSE(has_restored_t0_dead(*lifted)) << lifted->FormatSummary();
  }
  // Negative (`caller-save.c:485-487`): a first `CALL_INSN` carrying
  // `(REG_UNUSED (reg:SI 2 v0))` clears `$v0` from `hard_regs_live` before a
  // second void `CALL_INSN`, so `$v0` is not spuriously flagged as leaked.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.max_regno = 74;
    cfg.sideband.reg_renumber[72] = 16;
    cfg.sideband.basic_block_live_at_start[0] = {4, 29, 31};
    RtlBasicBlock bb0;
    bb0.id = 0;
    bb0.AddPatternOnly("(set (reg:SI 72) (const_int 1))");
    bb0.AddPatternOnly("(set (reg:SI 2 v0) (const_int 5))");
    // Deliberately omit `(REG_DEAD (reg:SI 2 v0))` before call 1 (which overwrites `$v0`).
    bb0.AddPatternOnly("(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (reg:SI 2 v0)))");
    bb0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Callee1\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] ) "
        "(expr_list:REG_UNUSED (reg:SI 2 v0) (nil))");
    bb0.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"Callee2\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    bb0.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 72)) (expr_list:REG_DEAD (reg:SI 72) (nil))");
    bb0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks.push_back(std::move(bb0));
    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(cfg, o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    ASSERT_FALSE(lifted->rpo_blocks.empty());
    bool found_spurious_v0_dead = false;
    for (const std::string& s : lifted->rpo_blocks[0].instructions) {
      if (s.find("plus:SI (reg:SI 4 a0)") != std::string::npos &&
          s.find("REG_DEAD (reg:SI 2 v0)") != std::string::npos) {
        found_spurious_v0_dead = true;
      }
    }
    EXPECT_FALSE(found_spurious_v0_dead) << lifted->FormatSummary();
  }
  // Negative (`caller-save.c:110-126, 456`): under `-mfp32` (`-mips2`), odd
  // FPR `33` (`$f1`) is in `call_fixed_regs` and excluded from caller-save
  // leak detection.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.max_regno = 74;
    cfg.sideband.reg_renumber[72] = 16;
    cfg.sideband.basic_block_live_at_start[0] = {4, 44, 29, 31};
    RtlBasicBlock bb0;
    bb0.id = 0;
    bb0.AddPatternOnly("(set (reg:SI 72) (const_int 1))");
    bb0.AddPatternOnly("(set (reg:SF 33 $f1) (reg:SF 44 $f12))");
    // Deliberately omit `(REG_DEAD (reg:SF 33 $f1))` before the call.
    bb0.AddPatternOnly("(set (reg:SF 44 $f12) (plus:SF (reg:SF 44 $f12) (reg:SF 33 $f1)))");
    bb0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Callee\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    bb0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 72))) "
        "(expr_list:REG_DEAD (reg:SI 72) (nil))");
    bb0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks.push_back(std::move(bb0));
    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(cfg, o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    ASSERT_FALSE(lifted->rpo_blocks.empty());
    bool found_spurious_f1_dead = false;
    for (const std::string& s : lifted->rpo_blocks[0].instructions) {
      if (s.find("plus:SF") != std::string::npos &&
          s.find("REG_DEAD (reg:SF 33 $f1)") != std::string::npos) {
        found_spurious_f1_dead = true;
      }
    }
    EXPECT_FALSE(found_spurious_f1_dead) << lifted->FormatSummary();
  }
}

TEST_F(InvertReloadTest, RestoreParallelScratchClobbersRecoversSpilledLocalAllocGpr) {
  // Mirrors `local-alloc.c:2158-2182` (`find_free_reg`) + `reload1.c:3509-3531`
  // (`spill_hard_reg`): when a `movstrsi_internal` clobber holds a proven spill
  // reg `$t0` (8) sitting in slot 2 between kept clobbers `$v0` (2) and `$a0`
  // (4), and `$v1` (3) is an unoccupied proven spill reg, `InvertReload`
  // restores `(clobber (reg:SI 3 v1))` + `(REG_UNUSED (reg:SI 3 v1))`. When
  // `$v1` (3) is occupied by a live pseudo, it falls back to `(scratch:SI)`.
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};
  auto make_cfg = [](bool occupy_v1) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.max_regno = 76;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 7, 29, 31};
    if (occupy_v1) {
      cfg.sideband.reg_renumber[75] = 3;
    }
    RtlBasicBlock bb0;
    bb0.id = 0;
    bb0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 4 a0)) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    bb0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 6 a2)) "
        "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
    if (occupy_v1) {
      bb0.AddPatternOnly("(set (reg:SI 75) (const_int 9))");
    }
    // Establish `$t0` (8) as a proven spill reg via `[sp+44]`.
    bb0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (symbol_ref:SI (\"g_a\"))))");
    bb0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 8 t0))");
    // Establish `$v1` (3) as a proven spill reg via `[sp+28]` load (when not occupied).
    if (!occupy_v1) {
      bb0.AddPatternOnly("(set (reg:SI 3 v1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
      bb0.AddPatternOnly(
          "(parallel[ (set (mem:BLK (reg:SI 3 v1)) (mem:BLK (reg:SI 5 a1))) "
          "(clobber (reg:SI 2 v0)) (clobber (reg:SI 8 t0)) (clobber (reg:SI 4 a0)) "
          "(clobber (reg:SI 6 a2)) (use (const_int 17)) (use (const_int 1)) (use (const_int 0)) ] "
          ") "
          "(expr_list:REG_DEAD (reg:SI 5 a1) (expr_list:REG_UNUSED (reg:SI 2 v0) "
          "(expr_list:REG_UNUSED (reg:SI 8 t0) (expr_list:REG_UNUSED (reg:SI 4 a0) "
          "(expr_list:REG_UNUSED (reg:SI 6 a2) (nil))))))");
    } else {
      bb0.AddPatternOnly("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
      bb0.AddPatternOnly(
          "(parallel[ (set (mem:BLK (reg:SI 9 t1)) (mem:BLK (reg:SI 5 a1))) "
          "(clobber (reg:SI 2 v0)) (clobber (reg:SI 8 t0)) (clobber (reg:SI 4 a0)) "
          "(clobber (reg:SI 6 a2)) (use (const_int 17)) (use (const_int 1)) (use (const_int 0)) ] "
          ") "
          "(expr_list:REG_DEAD (reg:SI 5 a1) (expr_list:REG_UNUSED (reg:SI 2 v0) "
          "(expr_list:REG_UNUSED (reg:SI 8 t0) (expr_list:REG_UNUSED (reg:SI 4 a0) "
          "(expr_list:REG_UNUSED (reg:SI 6 a2) (nil))))))");
    }
    bb0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))");
    bb0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (const_int 1))) "
        "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) "
        "(nil))");
    if (occupy_v1) {
      bb0.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg/i:SI 2 v0) (reg:SI 75))) "
          "(expr_list:REG_DEAD (reg:SI 75) (nil))");
    }
    bb0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    bb0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg/i:SI 2 v0) (reg:SI 8 t0))) "
        "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) "
        "(nil))");
    bb0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    bb0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg/i:SI 2 v0) (reg:SI 8 t0))) "
        "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) "
        "(nil))");
    bb0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks.push_back(std::move(bb0));
    return cfg;
  };
  {
    const absl::StatusOr<RtlControlFlowGraph> lifted =
        InvertReload(make_cfg(/*occupy_v1=*/false), o1_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    const std::string summary = lifted->FormatSummary();
    EXPECT_NE(summary.find("(clobber (reg:SI 3 v1))"), std::string::npos) << summary;
    EXPECT_NE(summary.find("REG_UNUSED (reg:SI 3 v1)"), std::string::npos) << summary;
  }
  {
    const absl::StatusOr<RtlControlFlowGraph> lifted =
        InvertReload(make_cfg(/*occupy_v1=*/true), o1_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    const std::string summary = lifted->FormatSummary();
    EXPECT_NE(summary.find("(clobber (scratch:SI))"), std::string::npos) << summary;
    EXPECT_EQ(summary.find("(clobber (reg:SI 3 v1))"), std::string::npos) << summary;
  }
}

TEST_F(InvertReloadTest, EntryBlockEquivDefPlacementAndMultiBlockDfConstDoubleEquivSpillOccupancy) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2", "-Wa,-g"}};

  // Part 1 (`function.c:3817-3833`, `sched.c:2385, 3020-3030`):
  // reconstructed `REG_EQUIV (mem [argp+16])` def sits AFTER leading reg-arg
  // copies, and at `-O2` when unused in `B0` is placed immediately before
  // `B0`'s trailing conditional jump (positive); at `-O1` (or when read in
  // `B0`, negative), it stays early right after the arg copies.
  auto run_equiv_place = [&](const CompilationProfile& prof, bool used_in_b0) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.max_regno = 76;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.reg_renumber = {{72, 16}, {73, 17}};
    cfg.rpo_blocks.resize(3);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1, 2};
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 72) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (const_int 11))");
    // Establish `$t0` (8) as a proven spill reg via a `[sp+20]` spill pair.
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (symbol_ref:SI (\"g_spill\"))))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 8 t0))");
    if (used_in_b0) {
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 96))))");
      cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 73) (reg:SI 8 t0)))");
    }
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (le:SI (reg:SI 72) (const_int 0)) (label_ref L2) (pc)))");
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].successors = {2};
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 73) (plus:SI (reg:SI 73) (reg:SI 8 t0))) "
        "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (nil))");
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 96))))");
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 73) (plus:SI (reg:SI 73) (reg:SI 8 t0))) "
        "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 96))) (nil))");
    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].predecessors = {0, 1};
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 73))");
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
    return InvertReload(cfg, prof);
  };
  auto find_idx = [](const std::vector<std::string>& insns, absl::string_view needle) -> int {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };
  {
    const auto pos = run_equiv_place(o2_prof, /*used_in_b0=*/false);
    ASSERT_TRUE(pos.ok()) << pos.status();
    const auto& b0 = pos->rpo_blocks[0].instructions;
    const int arg_copy = find_idx(b0, "(set (reg:SI 72) (reg:SI 4 a0))");
    const int const11 = find_idx(b0, "(const_int 11)");
    const int equiv_def = find_idx(b0, "REG_EQUIV (mem:SI (plus:SI (reg:SI 0 argp)");
    const int jump_idx = find_idx(b0, "(if_then_else");
    ASSERT_GE(arg_copy, 0);
    ASSERT_GE(const11, 0);
    ASSERT_GE(equiv_def, 0);
    ASSERT_GE(jump_idx, 0);
    EXPECT_GT(equiv_def, const11) << pos->FormatSummary();
    EXPECT_EQ(equiv_def + 1, jump_idx) << pos->FormatSummary();

    const auto neg_o1 = run_equiv_place(o1_prof, /*used_in_b0=*/false);
    ASSERT_TRUE(neg_o1.ok()) << neg_o1.status();
    const auto& b0_o1 = neg_o1->rpo_blocks[0].instructions;
    const int o1_const11 = find_idx(b0_o1, "(const_int 11)");
    const int o1_equiv = find_idx(b0_o1, "REG_EQUIV (mem:SI (plus:SI (reg:SI 0 argp)");
    ASSERT_GE(o1_const11, 0);
    ASSERT_GE(o1_equiv, 0);
    EXPECT_LT(o1_equiv, o1_const11) << neg_o1->FormatSummary();
  }

  // Part 2 (`global.c:586-608`): multi-block `DFmode` `const_double` `REG_EQUIV`
  // pseudos reloaded inside a self-loop with saturated FPRs re-attach onto
  // even spill FPRs (`$f0/$f2/$f4`) in descending preheader hard-reg order
  // (positive); when a non-spill FPR is completely free (negative), the
  // `const_double` pseudo stays unallocated (`-1`).
  auto run_df_cd = [&](bool saturate_non_spill_fprs) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.max_regno = 96;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_fpr_regnos = {52, 54, 56, 58, 60, 62};
    // Occupy all non-spill even FPRs `$f6..$f30` (38..62) when `saturate_non_spill_fprs`.
    int p_id = 72;
    std::vector<int> occ_fprs;
    const int max_fpr = saturate_non_spill_fprs ? 62 : 50;
    for (int f = 38; f <= max_fpr; f += 2) {
      cfg.sideband.reg_renumber[p_id] = f;
      occ_fprs.push_back(p_id++);
    }
    cfg.sideband.reg_renumber[p_id] = 16;  // loop counter `s0`
    const int cnt_p = p_id++;
    cfg.sideband.max_regno = p_id;

    cfg.rpo_blocks.resize(3);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    // Establish `$f2` (34) and `$f4` (36) as proven DFmode spill regs via
    // `[sp+16]`/`[sp+24]` defined BEFORE a call so the stack-spilled pseudos
    // cross the call and cannot be re-attached to call-used `$f2`/`$f4`.
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:DF 34 $f2) (mem:DF (plus:SI (reg:SI 5 a1) (const_int 8))))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:DF 34 $f2))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:DF 36 $f4) (mem:DF (plus:SI (reg:SI 5 a1) (const_int 16))))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:DF 36 $f4))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI " + std::to_string(cnt_p) + ") (reg:SI 4 a0))");
    {
      RtlInsn call_insn;
      call_insn.canonical_pattern =
          "(parallel[ (call (mem:SI (symbol_ref:SI (\"Sync\"))) (const_int 16)) "
          "(clobber (reg:SI 31 ra)) ] )";
      call_insn.has_explicit_call_fusage = true;
      cfg.rpo_blocks[0].AddInsn(std::move(call_insn));
    }
    for (int op : occ_fprs) {
      cfg.rpo_blocks[0].AddPatternOnly("(set (reg:DF " + std::to_string(op) + ") (mem:DF (reg:SI " +
                                       std::to_string(cnt_p) + ")))");
    }

    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].has_label = true;
    cfg.rpo_blocks[1].predecessors = {0, 1};
    cfg.rpo_blocks[1].successors = {1, 2};
    const std::string f0_s = std::to_string(occ_fprs[0]);
    const std::string f1_s = std::to_string(occ_fprs[1]);
    const std::string cnt_s = std::to_string(cnt_p);
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:DF 34 $f2) (const_double:DF (cc0) 0 1072693248))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:DF " + f0_s + ") (plus:DF (reg:DF " + f0_s +
                                     ") (reg:DF 34 $f2)))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:DF 36 $f4) (const_double:DF (cc0) 0 1073741824))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:DF " + f1_s + ") (plus:DF (reg:DF " + f1_s +
                                     ") (reg:DF 36 $f4)))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI " + cnt_s + ") (plus:SI (reg:SI " + cnt_s +
                                     ") (const_int -1)))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (pc) (if_then_else (ne:SI (reg:SI " + cnt_s +
                                     ") (const_int 0)) (label_ref L1) (pc)))");

    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].predecessors = {1};
    cfg.rpo_blocks[2].AddPatternOnly(
        "(set (reg:DF 34 $f2) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 16))))");
    cfg.rpo_blocks[2].AddPatternOnly(
        "(set (reg:DF 36 $f4) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24))))");
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:DF 32 $f0) (plus:DF (reg:DF " + f0_s +
                                     ") (reg:DF 34 $f2)))");
    for (size_t k = 1; k < occ_fprs.size(); ++k) {
      cfg.rpo_blocks[2].AddPatternOnly(
          "(set (reg/i:DF 32 $f0) (plus:DF (reg/i:DF 32 $f0) (reg:DF " +
          std::to_string(occ_fprs[k]) + ")))");
      cfg.rpo_blocks[2].AddPatternOnly(
          "(set (reg/i:DF 32 $f0) (plus:DF (reg/i:DF 32 $f0) (reg:DF " +
          std::to_string(occ_fprs[k]) + ")))");
    }
    cfg.rpo_blocks[2].AddPatternOnly(
        "(set (reg/i:DF 32 $f0) (plus:DF (reg/i:DF 32 $f0) (reg:DF 36 $f4)))");
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:DF 32 $f0))");
    return InvertReload(cfg, o2_prof);
  };
  {
    const auto pos = run_df_cd(/*saturate_non_spill_fprs=*/true);
    ASSERT_TRUE(pos.ok()) << pos.status();
    std::vector<int> reattached_cd_hrs;
    for (const std::string& insn : pos->rpo_blocks[0].instructions) {
      if (insn.find("REG_EQUIV (const_double:DF") != std::string::npos) {
        auto parsed = ParsePatternAndNotes(insn);
        ASSERT_TRUE(parsed.ok());
        const int p = parsed->pattern.SetDest().RegNo();
        if (const auto it = pos->sideband.reg_renumber.find(p);
            it != pos->sideband.reg_renumber.end() && it->second >= 32) {
          reattached_cd_hrs.push_back(it->second);
        }
      }
    }
    ASSERT_EQ(reattached_cd_hrs.size(), 2u) << pos->FormatSummary();
    EXPECT_GT(reattached_cd_hrs[0], reattached_cd_hrs[1]) << pos->FormatSummary();

    const auto neg = run_df_cd(/*saturate_non_spill_fprs=*/false);
    ASSERT_TRUE(neg.ok()) << neg.status();
    int neg_reattached = 0;
    for (const std::string& insn : neg->rpo_blocks[0].instructions) {
      if (insn.find("REG_EQUIV (const_double:DF") != std::string::npos) {
        auto parsed = ParsePatternAndNotes(insn);
        ASSERT_TRUE(parsed.ok());
        const int p = parsed->pattern.SetDest().RegNo();
        if (const auto it = neg->sideband.reg_renumber.find(p);
            it != neg->sideband.reg_renumber.end() && it->second >= 32) {
          ++neg_reattached;
        }
      }
    }
    EXPECT_EQ(neg_reattached, 0) << neg->FormatSummary();
  }
}

TEST_F(InvertReloadTest,
       CanonicalizeReattachedAllocatedPseudoRegnosFillsUnusedGapWithoutRenamingExistingPseudos) {
  auto run_case = [&](int opt_level, bool leave_gap) {
    const CompilationProfile prof{
        .optimize_level = opt_level,
        .c_flags = {opt_level == 0 ? "-O0" : "-O2"},
    };
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_fpr_regnos = {52, 54, 56, 58, 60, 62};
    // B0 allocates `cnt_p = 72` and `occ_fprs = 73..85` (13 non-spill even FPRs
    // `$f6..$f30`). When `leave_gap == true`, B1's allocated pseudo `b1_p` is
    // `88` (leaving unused gaps `86` and `87` between B0's `85` and B1's `88`);
    // when `leave_gap == false`, `b1_p = 86` (no gap).
    int p_id = 72;
    const int cnt_p = p_id++;
    cfg.sideband.reg_renumber[cnt_p] = 16;  // `s0`
    std::vector<int> occ_fprs;
    for (int f = 38; f <= 62; f += 2) {
      cfg.sideband.reg_renumber[p_id] = f;
      occ_fprs.push_back(p_id++);
    }
    const int b1_p = leave_gap ? (p_id + 2) : p_id;
    cfg.sideband.reg_renumber[b1_p] = 17;  // `s1`
    cfg.sideband.max_regno = b1_p + 1;

    cfg.rpo_blocks.resize(3);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:DF 34 $f2) (mem:DF (plus:SI (reg:SI 5 a1) (const_int 8))))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:DF 34 $f2))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:DF 36 $f4) (mem:DF (plus:SI (reg:SI 5 a1) (const_int 16))))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:DF 36 $f4))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI " + std::to_string(cnt_p) + ") (reg:SI 4 a0))");
    {
      RtlInsn call_insn;
      call_insn.canonical_pattern =
          "(parallel[ (call (mem:SI (symbol_ref:SI (\"Sync\"))) (const_int 16)) "
          "(clobber (reg:SI 31 ra)) ] )";
      call_insn.has_explicit_call_fusage = true;
      cfg.rpo_blocks[0].AddInsn(std::move(call_insn));
    }
    for (int op : occ_fprs) {
      cfg.rpo_blocks[0].AddPatternOnly("(set (reg:DF " + std::to_string(op) + ") (mem:DF (reg:SI " +
                                       std::to_string(cnt_p) + ")))");
    }

    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].has_label = true;
    cfg.rpo_blocks[1].predecessors = {0, 1};
    cfg.rpo_blocks[1].successors = {1, 2};
    const std::string f0_s = std::to_string(occ_fprs[0]);
    const std::string f1_s = std::to_string(occ_fprs[1]);
    const std::string cnt_s = std::to_string(cnt_p);
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI " + std::to_string(b1_p) +
                                     ") (plus:SI (reg:SI " + cnt_s + ") (const_int 1)))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:DF 34 $f2) (const_double:DF (cc0) 0 1072693248))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:DF " + f0_s + ") (plus:DF (reg:DF " + f0_s +
                                     ") (reg:DF 34 $f2)))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:DF 36 $f4) (const_double:DF (cc0) 0 1073741824))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:DF " + f1_s + ") (plus:DF (reg:DF " + f1_s +
                                     ") (reg:DF 36 $f4)))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI " + cnt_s + ") (plus:SI (reg:SI " + cnt_s +
                                     ") (const_int -1)))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (pc) (if_then_else (ne:SI (reg:SI " + cnt_s +
                                     ") (const_int 0)) (label_ref L1) (pc)))");

    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].predecessors = {1};
    cfg.rpo_blocks[2].AddPatternOnly(
        "(set (reg:DF 34 $f2) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 16))))");
    cfg.rpo_blocks[2].AddPatternOnly(
        "(set (reg:DF 36 $f4) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24))))");
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:DF 32 $f0) (plus:DF (reg:DF " + f0_s +
                                     ") (reg:DF 34 $f2)))");
    for (size_t k = 1; k < occ_fprs.size(); ++k) {
      cfg.rpo_blocks[2].AddPatternOnly(
          "(set (reg/i:DF 32 $f0) (plus:DF (reg/i:DF 32 $f0) (reg:DF " +
          std::to_string(occ_fprs[k]) + ")))");
      cfg.rpo_blocks[2].AddPatternOnly(
          "(set (reg/i:DF 32 $f0) (plus:DF (reg/i:DF 32 $f0) (reg:DF " +
          std::to_string(occ_fprs[k]) + ")))");
    }
    cfg.rpo_blocks[2].AddPatternOnly(
        "(set (reg/i:DF 32 $f0) (plus:DF (reg/i:DF 32 $f0) (reg:DF 36 $f4)))");
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg:SI " + std::to_string(b1_p) + "))");
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:DF 32 $f0))");
    return InvertReload(cfg, prof);
  };

  // Positive: at `-O2` with unused gaps `86` and `87` between B0's `85` and
  // B1's `88`, the two re-attached `$f4`/`$f2` `const_double` pseudos are
  // placed into gaps `86` and `87`, while ALL pre-existing pseudos (`72..85`
  // and `88`) keep their exact original regnos.
  const auto pos = run_case(/*opt_level=*/2, /*leave_gap=*/true);
  ASSERT_TRUE(pos.ok()) << pos.status();
  ASSERT_TRUE(pos->sideband.reg_renumber.contains(85)) << pos->FormatSummary();
  ASSERT_TRUE(pos->sideband.reg_renumber.contains(86)) << pos->FormatSummary();
  ASSERT_TRUE(pos->sideband.reg_renumber.contains(87)) << pos->FormatSummary();
  ASSERT_TRUE(pos->sideband.reg_renumber.contains(88)) << pos->FormatSummary();
  EXPECT_EQ(pos->sideband.reg_renumber.at(85), 62);
  EXPECT_EQ(pos->sideband.reg_renumber.at(86), 36);
  EXPECT_EQ(pos->sideband.reg_renumber.at(87), 34);
  EXPECT_EQ(pos->sideband.reg_renumber.at(88), 17);

  // Negative 1: when no unused gap exists between `85` and `86`, pre-existing
  // pseudos `85` and `86` are NEVER shifted/renamed.
  const auto no_gap = run_case(/*opt_level=*/2, /*leave_gap=*/false);
  ASSERT_TRUE(no_gap.ok()) << no_gap.status();
  ASSERT_TRUE(no_gap->sideband.reg_renumber.contains(85)) << no_gap->FormatSummary();
  ASSERT_TRUE(no_gap->sideband.reg_renumber.contains(86)) << no_gap->FormatSummary();
  EXPECT_EQ(no_gap->sideband.reg_renumber.at(85), 62);
  EXPECT_EQ(no_gap->sideband.reg_renumber.at(86), 17);

  // Negative 2: at `-O0`, gap canonicalization does not run (gaps `86`/`87` stay unused).
  const auto neg_o0 = run_case(/*opt_level=*/0, /*leave_gap=*/true);
  ASSERT_TRUE(neg_o0.ok()) << neg_o0.status();
  EXPECT_FALSE(neg_o0->sideband.reg_renumber.contains(86)) << neg_o0->FormatSummary();
  EXPECT_FALSE(neg_o0->sideband.reg_renumber.contains(87)) << neg_o0->FormatSummary();

  // Positive 2 (sideband mode preservation): when a reconstructed `DFmode`
  // tail-spilled pseudo is re-attached onto proven spill FPR `$f2` (`34`) and
  // canonicalized into unused gap `73` (between pre-existing `72` and `74`),
  // `pseudo_widest_mode` and `sideband.spill_slots` are remapped to `73` so
  // `slot.mode == kDF` and `slot.byte_size == 8` (never falling back to `kSI`).
  {
    const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2"}};
    RtlControlFlowGraph df_cfg;
    df_cfg.pass = RtlPassKind::kGreg;
    df_cfg.sideband.frame_size_bytes = 8;
    df_cfg.sideband.outgoing_args_size = 0;
    df_cfg.sideband.frame_pointer_needed = false;
    df_cfg.sideband.saved_fpr_regnos = {52, 54, 56, 58, 60, 62};
    df_cfg.sideband.reg_renumber[72] = 36;  // `$f4` before spill store
    // Leave gap `73` unused; occupy every remaining non-spill even FPR
    // `$f6..$f30` (`38..62`) with `74..86`.
    std::vector<int> occ_fprs;
    int pid = 74;
    for (int f = 38; f <= 62; f += 2) {
      df_cfg.sideband.reg_renumber[pid] = f;
      occ_fprs.push_back(pid++);
    }
    df_cfg.sideband.max_regno = pid;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:DF 72) (mem:DF (reg:SI 4 a0)))");
    b0.AddPatternOnly("(set (reg:DF 34 $f2) (mem:DF (plus:SI (reg:SI 4 a0) (const_int 8))))");
    b0.AddPatternOnly(
        "(set (mem:DF (reg:SI 29 sp)) (reg:DF 34 $f2)) "
        "(expr_list:REG_DEAD (reg:DF 34 $f2) (nil))");
    for (size_t k = 0; k < occ_fprs.size(); ++k) {
      b0.AddPatternOnly("(set (reg:DF " + std::to_string(occ_fprs[k]) +
                        ") (mem:DF (plus:SI (reg:SI 4 a0) (const_int " +
                        std::to_string(16 + static_cast<int>(k) * 8) + "))))");
    }
    b0.AddPatternOnly(
        "(set (reg:DF 34 $f2) (mem:DF (reg:SI 29 sp))) "
        "(expr_list:REG_DEAD (mem:DF (reg:SI 29 sp)) (nil))");
    b0.AddPatternOnly(
        "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 72) (reg:DF 34 $f2))) "
        "(expr_list:REG_DEAD (reg:DF 72) (expr_list:REG_DEAD (reg:DF 34 $f2) (nil)))");
    for (int op : occ_fprs) {
      b0.AddPatternOnly("(set (reg/i:DF 32 $f0) (plus:DF (reg/i:DF 32 $f0) (reg:DF " +
                        std::to_string(op) + "))) (expr_list:REG_DEAD (reg:DF " +
                        std::to_string(op) + ") (nil))");
    }
    b0.AddPatternOnly("(use (reg/i:DF 32 $f0))");
    df_cfg.rpo_blocks.push_back(std::move(b0));

    const auto df_res = InvertReload(df_cfg, o2_prof);
    ASSERT_TRUE(df_res.ok()) << df_res.status();
    ASSERT_TRUE(df_res->sideband.reg_renumber.contains(73)) << df_res->FormatSummary();
    EXPECT_EQ(df_res->sideband.reg_renumber.at(73), 34);
    EXPECT_EQ(df_res->sideband.reg_renumber.at(72), 36);
    EXPECT_EQ(df_res->sideband.reg_renumber.at(74), 38);
    bool found_df_slot_73 = false;
    for (const RtlSpillSlotInfo& slot : df_res->sideband.spill_slots) {
      if (slot.recovered_pseudo_regno == 73) {
        found_df_slot_73 = true;
        EXPECT_EQ(slot.mode, RtlMachineMode::kDF);
        EXPECT_EQ(slot.byte_size, 8);
      }
      EXPECT_LT(slot.recovered_pseudo_regno, pid) << df_res->FormatSummary();
    }
    EXPECT_TRUE(found_df_slot_73) << df_res->FormatSummary();
  }
}

TEST_F(InvertReloadTest, RestoreRetryRelocatedFprPseudosInGprsPositiveAndNegative) {
  // Mirrors `reload1.c:1671, 3445-3507, 3591-3665` (`spill_hard_reg`,
  // `order_regs_for_reload`) + `global.c:383, 1203-1227` (`retry_global_alloc`):
  // when `FP_REGS` is completely exhausted except unoccupied proven spill FPRs
  // (`$f2`, `$f4`) and low-use `DFmode` pseudos (`pref = FP_REGS, alt = GR_REGS`)
  // were relocated into GPRs (`$t2`, `$t4`), `InvertReload` restores them onto
  // the unoccupied proven spill FPRs (positive), while skipping restoration when
  // a non-spill FPR is free (negative 1) or the candidate crosses a call and
  // only call-used spill FPRs are free (negative 2).
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};

  auto build_cfg = [](bool leave_non_spill_fpr_free, bool p_reloc1_crosses_call) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 24;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {31};
    cfg.sideband.saved_fpr_regnos = {52, 54, 56, 58, 60, 62};
    // Occupy all non-spill even FPRs `$f6..$f30` (`38..62`) — or skip `$f30`
    // (`62`) in negative 1 — with high-use `DFmode` pseudos (4 refs each).
    std::vector<int> occ_pseudos;
    int pid = 72;
    const int last_occ_fpr = leave_non_spill_fpr_free ? 60 : 62;
    for (int f = 38; f <= last_occ_fpr; f += 2) {
      cfg.sideband.reg_renumber[pid] = f;
      occ_pseudos.push_back(pid++);
    }
    const int p_reloc1 = pid++;
    const int p_reloc2 = pid++;
    cfg.sideband.reg_renumber[p_reloc1] = 10;  // relocated into `$t2:$t3`
    cfg.sideband.reg_renumber[p_reloc2] = 12;  // relocated into `$t4:$t5`
    cfg.sideband.max_regno = pid;

    RtlBasicBlock b0;
    b0.id = 0;
    // Define and reference every non-spill FPR occupant 4 times (`refs >= 4`).
    for (size_t k = 0; k < occ_pseudos.size(); ++k) {
      const std::string ps = std::to_string(occ_pseudos[k]);
      b0.AddPatternOnly("(set (reg:DF " + ps + ") (mem:DF (plus:SI (reg:SI 4 a0) (const_int " +
                        std::to_string(16 + static_cast<int>(k) * 8) + "))))");
      b0.AddPatternOnly("(set (reg:DF " + ps + ") (plus:DF (reg:DF " + ps + ") (reg:DF " + ps +
                        ")))");
    }
    // Authentic `reload` GPR<->FPR reloads via unoccupied proven spill FPRs
    // `$f2` (34) and `$f4` (36) for `retry_global_alloc`-relocated `p_reloc1`
    // (`$t2 = 10`) and `p_reloc2` (`$t4 = 12`).
    b0.AddPatternOnly("(set (reg:DF 34 $f2) (plus:DF (reg:DF " + std::to_string(occ_pseudos[0]) +
                      ") (reg:DF " + std::to_string(occ_pseudos[1]) + ")))");
    b0.AddPatternOnly("(set (reg:DF " + std::to_string(p_reloc1) + ") (reg:DF 34 $f2))");
    if (p_reloc1_crosses_call) {
      b0.AddPatternOnly(
          "(parallel[ (call (mem:SI (symbol_ref:SI (\"barrier\"))) (const_int 16)) "
          "(clobber (reg:SI 31 ra)) ] )");
    }
    b0.AddPatternOnly("(set (reg:DF 36 $f4) (plus:DF (reg:DF " + std::to_string(occ_pseudos[2]) +
                      ") (reg:DF " + std::to_string(occ_pseudos[3]) + ")))");
    b0.AddPatternOnly("(set (reg:DF " + std::to_string(p_reloc2) + ") (reg:DF 36 $f4))");
    // Input reloads of `p_reloc1` / `p_reloc2` through `$f2` / `$f4` into return `$f0` (32).
    b0.AddPatternOnly("(set (reg:DF 34 $f2) (reg:DF " + std::to_string(p_reloc1) +
                      ")) (expr_list:REG_DEAD (reg:DF " + std::to_string(p_reloc1) + ") (nil))");
    b0.AddPatternOnly("(set (reg:DF 36 $f4) (reg:DF " + std::to_string(p_reloc2) +
                      ")) (expr_list:REG_DEAD (reg:DF " + std::to_string(p_reloc2) + ") (nil))");
    b0.AddPatternOnly(
        "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 34 $f2) (reg:DF 36 $f4))) "
        "(expr_list:REG_DEAD (reg:DF 34 $f2) (expr_list:REG_DEAD (reg:DF 36 $f4) "
        "(nil)))");
    for (int op : occ_pseudos) {
      b0.AddPatternOnly("(set (reg/i:DF 32 $f0) (plus:DF (reg/i:DF 32 $f0) (reg:DF " +
                        std::to_string(op) + "))) (expr_list:REG_DEAD (reg:DF " +
                        std::to_string(op) + ") (nil))");
    }
    b0.AddPatternOnly("(use (reg/i:DF 32 $f0))");
    cfg.rpo_blocks.push_back(std::move(b0));
    return std::tuple{std::move(cfg), p_reloc1, p_reloc2};
  };

  // Positive: `FP_REGS` exhausted except unoccupied spill FPRs `$f2`/`$f4`;
  // both GPR-relocated `DFmode` pseudos are restored to `$f2` (34) and `$f4` (36).
  {
    auto [cfg, p1, p2] = build_cfg(/*leave_non_spill_fpr_free=*/false,
                                   /*p_reloc1_crosses_call=*/false);
    const auto res = InvertReload(cfg, o1_prof);
    ASSERT_TRUE(res.ok()) << res.status();
    ASSERT_TRUE(res->sideband.reg_renumber.contains(p1));
    ASSERT_TRUE(res->sideband.reg_renumber.contains(p2));
    EXPECT_EQ(res->sideband.reg_renumber.at(p1), 34) << res->FormatSummary();
    EXPECT_EQ(res->sideband.reg_renumber.at(p2), 36) << res->FormatSummary();
  }

  // Negative 1: non-spill FPR `$f30` (62) is free -> `FP_REGS` not exhausted,
  // so neither GPR-relocated pseudo is moved onto spill FPRs.
  {
    auto [cfg, p1, p2] = build_cfg(/*leave_non_spill_fpr_free=*/true,
                                   /*p_reloc1_crosses_call=*/false);
    const auto res = InvertReload(cfg, o1_prof);
    ASSERT_TRUE(res.ok()) << res.status();
    EXPECT_EQ(res->sideband.reg_renumber.at(p1), 10) << res->FormatSummary();
    EXPECT_EQ(res->sideband.reg_renumber.at(p2), 12) << res->FormatSummary();
  }

  // Negative 2: `p1` crosses a call while only call-used spill FPRs `$f2`/`$f4`
  // are unoccupied -> `p1` must NOT be relocated into call-used `$f2`/`$f4`,
  // and skipping `p1` must NOT starve non-call-crossing `p2` from receiving `$f2` (34).
  {
    auto [cfg, p1, p2] = build_cfg(/*leave_non_spill_fpr_free=*/false,
                                   /*p_reloc1_crosses_call=*/true);
    const auto res = InvertReload(cfg, o1_prof);
    ASSERT_TRUE(res.ok()) << res.status();
    EXPECT_EQ(res->sideband.reg_renumber.at(p1), 10) << res->FormatSummary();
    EXPECT_EQ(res->sideband.reg_renumber.at(p2), 34) << res->FormatSummary();
  }
}

TEST_F(InvertReloadTest, RestoreRetryRelocatedFprSelectsHighestGprAndLoopWeightedRefs) {
  // Mirrors `global.c:964-990, 1203-1227` + `reload1.c:3591-3638` +
  // `flow.c:441, 2067, 2501`:
  // 1) Positive: when 3 tied-ref GPR-fallback `DFmode` pseudos occupy ascending
  //    GPRs (`$t2=10`, `$t4=12`, `$t8=24`) and only `$f30` (`62`) is an
  //    unoccupied proven spill FPR inside a loop lacking `NOTE_INSN_LOOP_BEG`,
  //    natural linear loop-depth weighting (`depth = 2` for a single loop)
  //    gives each cross-loop constant `1 + 2 = 3` refs (`< 4` refs for
  //    loop-interior `$f2..$f28`) and selects the highest GPR (`24 -> 62`),
  //    leaving `10` and `12` contiguous without a lower-GPR hole.
  // 2) Negative: when all 3 GPR-fallback `DFmode` pseudos are instead read twice
  //    inside the loop (`1 + 4 = 5` refs >= loop-interior `$f2` at `4` refs),
  //    none is restored onto `$f30` (`62`).
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  auto build_loop_cfg = [](bool double_loop_read) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 24;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_fpr_regnos = {52, 54, 56, 58, 60, 62};

    // Occupy all non-spill even FPRs `$f2..$f28` (`34..60`, 14 pairs; `$f0` is
    // explicit return reg, `$f30` = `62` is the unoccupied proven spill FPR).
    std::vector<int> occ_pseudos;
    int pid = 72;
    for (int f = 34; f <= 60; f += 2) {
      cfg.sideband.reg_renumber[pid] = f;
      occ_pseudos.push_back(pid++);
    }
    const int p_g10 = pid++;
    const int p_g12 = pid++;
    const int p_g24 = pid++;
    cfg.sideband.reg_renumber[p_g10] = 10;
    cfg.sideband.reg_renumber[p_g12] = 12;
    cfg.sideband.reg_renumber[p_g24] = 24;
    cfg.sideband.max_regno = pid;

    // B0: preheader defining the 3 cross-loop GPR-fallback DF pseudos (`1` ref
    // outside loop) and non-spill FPR accumulators (`$f4..$f28`).
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    for (size_t k = 1; k < occ_pseudos.size(); ++k) {
      b0.AddPatternOnly("(set (reg:DF " + std::to_string(occ_pseudos[k]) +
                        ") (mem:DF (plus:SI (reg:SI 4 a0) (const_int " +
                        std::to_string(static_cast<int>(k) * 8) + "))))");
    }
    b0.AddPatternOnly("(set (reg:DF " + std::to_string(p_g10) +
                      ") (const_double:DF (const_int 0) 0 1071644672))");
    b0.AddPatternOnly("(set (reg:DF " + std::to_string(p_g12) +
                      ") (const_double:DF (const_int 0) 0 1070596096))");
    b0.AddPatternOnly("(set (reg:DF " + std::to_string(p_g24) +
                      ") (const_double:DF (const_int 0) 0 1069547520))");

    // B1: self-loop WITHOUT `NOTE_INSN_LOOP_BEG`/`NOTE_INSN_LOOP_END`.
    // `occ_pseudos[0]` (`$f2 = 34`) is loop-interior (`2` refs -> `4` weighted).
    // Each GPR-fallback pseudo reloads through `$f30` (`62`) once (`3` weighted)
    // or twice (`5` weighted in the negative case).
    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0, 1};
    b1.successors = {1, 2};
    b1.AddPatternOnly("(set (reg:DF " + std::to_string(occ_pseudos[0]) +
                      ") (mem:DF (reg:SI 4 a0)))");
    for (int gp : {p_g10, p_g12, p_g24}) {
      const int reps = double_loop_read ? 2 : 1;
      for (int rep = 0; rep < reps; ++rep) {
        b1.AddPatternOnly("(set (reg:DF 62 $f30) (reg:DF " + std::to_string(gp) + "))");
        b1.AddPatternOnly("(set (reg:DF " + std::to_string(occ_pseudos[1]) + ") (plus:DF (reg:DF " +
                          std::to_string(occ_pseudos[1]) +
                          ") (reg:DF 62 $f30))) (expr_list:REG_DEAD (reg:DF 62 $f30) (nil))");
      }
    }
    b1.AddPatternOnly("(set (reg:DF " + std::to_string(occ_pseudos[2]) + ") (plus:DF (reg:DF " +
                      std::to_string(occ_pseudos[2]) + ") (reg:DF " +
                      std::to_string(occ_pseudos[0]) + "))) (expr_list:REG_DEAD (reg:DF " +
                      std::to_string(occ_pseudos[0]) + ") (nil))");
    for (size_t k = 3; k < occ_pseudos.size(); ++k) {
      b1.AddPatternOnly("(set (reg:DF " + std::to_string(occ_pseudos[k]) + ") (plus:DF (reg:DF " +
                        std::to_string(occ_pseudos[k]) + ") (reg:DF " +
                        std::to_string(occ_pseudos[k]) + ")))");
    }
    b1.AddPatternOnly("(set (reg:SI 5 a1) (plus:SI (reg:SI 5 a1) (const_int -1)))");
    b1.AddPatternOnly(
        "(set (pc) (if_then_else (gt:SI (reg:SI 5 a1) (const_int 0)) (label_ref L0) (pc)))");

    // B2: exit consuming accumulators into `$f0` (`32`).
    RtlBasicBlock b2;
    b2.id = 2;
    b2.predecessors = {1};
    b2.AddPatternOnly("(set (reg/i:DF 32 $f0) (reg:DF " + std::to_string(occ_pseudos[1]) +
                      ")) (expr_list:REG_DEAD (reg:DF " + std::to_string(occ_pseudos[1]) +
                      ") (nil))");
    for (size_t k = 2; k < occ_pseudos.size(); ++k) {
      b2.AddPatternOnly("(set (reg/i:DF 32 $f0) (plus:DF (reg/i:DF 32 $f0) (reg:DF " +
                        std::to_string(occ_pseudos[k]) + "))) (expr_list:REG_DEAD (reg:DF " +
                        std::to_string(occ_pseudos[k]) + ") (nil))");
    }
    b2.AddPatternOnly("(use (reg/i:DF 32 $f0))");
    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    return std::tuple{std::move(cfg), p_g10, p_g12, p_g24};
  };

  // Positive: loop-weighted refs (`3 < 4`) allow restoration and select the
  // highest GPR (`p_g24 -> 62`), preserving `p_g10 -> 10`, `p_g12 -> 12`.
  {
    auto [cfg, p10, p12, p24] = build_loop_cfg(/*double_loop_read=*/false);
    const auto res = InvertReload(cfg, o2_prof);
    ASSERT_TRUE(res.ok()) << res.status();
    EXPECT_EQ(res->sideband.reg_renumber.at(p10), 10) << res->FormatSummary();
    EXPECT_EQ(res->sideband.reg_renumber.at(p12), 12) << res->FormatSummary();
    EXPECT_EQ(res->sideband.reg_renumber.at(p24), 62) << res->FormatSummary();
  }

  // Negative: when each GPR-fallback pseudo has `1 + 4 = 5` weighted refs
  // (`>= 4` on loop-interior `$f2 = 34`), none is restored onto `$f30` (`62`).
  {
    auto [cfg, p10, p12, p24] = build_loop_cfg(/*double_loop_read=*/true);
    const auto res = InvertReload(cfg, o2_prof);
    ASSERT_TRUE(res.ok()) << res.status();
    EXPECT_EQ(res->sideband.reg_renumber.at(p10), 10) << res->FormatSummary();
    EXPECT_EQ(res->sideband.reg_renumber.at(p12), 12) << res->FormatSummary();
    EXPECT_EQ(res->sideband.reg_renumber.at(p24), 24) << res->FormatSummary();
  }
}

TEST_F(InvertReloadTest, NarrowedBigEndianSubregSpillAndUnnotedExitReadPositiveAndNegative) {
  // Mirrors `reload1.c:2844-2854, 2928-2970` (`eliminate_regs` `case SUBREG`) and
  // `flow.c:2506-2560`:
  // 1) Positive: a spilled `SImode` slot (`sp+36`) read via `(use (mem:SI 36))`
  //    + narrowed big-endian `QImode` reload (`sp+39`) folds into
  //    `(subreg:QI (reg:SI p) 0)` and drops the `(use (mem:SI ...))`.
  // 2) Negative: an exit-block direct `(zero_extend:SI (mem:QI (+ sp 31)))`
  //    read of a local byte slot with NO `(REG_DEAD (mem:QI ...))` note is NOT
  //    falsely lifted as a spilled `QImode` pseudo.
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};

  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kGreg;
  cfg.sideband.frame_size_bytes = 32;
  cfg.sideband.outgoing_args_size = 16;
  cfg.sideband.frame_pointer_needed = false;
  cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
  // Occupy all callee-saved GPRs so `sp+36` is a valid exhausted-bank spill slot.
  int pid = 72;
  for (int hr : {16, 17, 18, 19, 20, 21, 22, 23, 30}) {
    cfg.sideband.reg_renumber[pid++] = hr;
  }
  const int p_tmp_store = pid++;
  const int p_tmp_sub = pid++;
  const int p_tmp_wide = pid++;
  const int p_byte_out = pid++;
  cfg.sideband.reg_renumber[p_tmp_store] = 13;
  cfg.sideband.reg_renumber[p_tmp_sub] = 14;
  cfg.sideband.reg_renumber[p_tmp_wide] = 12;
  cfg.sideband.reg_renumber[p_byte_out] = 3;
  cfg.sideband.max_regno = pid;

  RtlBasicBlock b0;
  b0.id = 0;
  b0.successors = {1};
  b0.AddPatternOnly("(set (reg:SI " + std::to_string(p_tmp_store) + ") (mem:SI (reg:SI 4 a0)))");
  b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI " +
                    std::to_string(p_tmp_store) + "))");
  b0.AddPatternOnly("(use (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
  b0.AddPatternOnly("(set (reg:QI " + std::to_string(p_tmp_sub) +
                    ") (mem:QI (plus:SI (reg:SI 29 sp) (const_int 39))))");
  b0.AddPatternOnly("(set (mem:QI (plus:SI (reg:SI 29 sp) (const_int 31))) (reg:QI " +
                    std::to_string(p_tmp_sub) + "))");
  // Local byte write to `sp+31` (`24 + (8 - 1)`), read directly without `REG_DEAD` in exit B1.

  RtlBasicBlock b1;
  b1.id = 1;
  b1.AddPatternOnly("(set (reg:SI " + std::to_string(p_tmp_wide) +
                    ") (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
  b1.AddPatternOnly("(set (reg:SI " + std::to_string(p_byte_out) +
                    ") (zero_extend:SI (mem:QI (plus:SI (reg:SI 29 sp) (const_int 31)))))");
  b1.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI " + std::to_string(p_tmp_wide) +
                    ") (reg:SI " + std::to_string(p_byte_out) +
                    "))) (expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) "
                    "(expr_list:REG_DEAD (reg:SI " +
                    std::to_string(p_byte_out) + ") (nil)))");
  // Trailing `reload1.c:2932` `(use (mem:SI ...))` in an exit block (as placed
  // by `sched2`) must NOT falsely trigger `has_unnoted_exit_direct_read`.
  b1.AddPatternOnly("(use (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
  b1.AddPatternOnly("(use (reg/i:SI 2 v0))");

  cfg.rpo_blocks = {std::move(b0), std::move(b1)};
  for (RtlBasicBlock& blk : cfg.rpo_blocks) blk.SyncRtlInsnsFromInstructions();

  const auto res = InvertReload(cfg, o1_prof);
  ASSERT_TRUE(res.ok()) << res.status();
  const std::string summary = res->FormatSummary();
  // Positive: `(use (mem:SI 36))` removed and narrowed `QI` access folded to `(subreg:QI (reg:SI p)
  // 0)`.
  EXPECT_EQ(summary.find("(use (mem:SI"), std::string::npos) << summary;
  EXPECT_NE(summary.find("(subreg:QI (reg:SI "), std::string::npos) << summary;
  // Negative: unnoted exit-block direct `zero_extend:SI (mem:QI (+ fp 31))` stays a `MEM` read.
  EXPECT_NE(summary.find("(zero_extend:SI (mem:QI (plus:SI (reg:SI 30 $fp) (const_int 31))))"),
            std::string::npos)
      << summary;
}

TEST_F(InvertReloadTest,
       SpilledDiSubregRmwStripsUseBeforePass2AndPromotesTwoWordSiBucketPositiveAndNegative) {
  // Mirrors `reload1.c:2928-2934` (`eliminate_regs`, `case SUBREG`) +
  // `reload1.c:2941-2970`: (1) stripping synthetic `(use (mem:DI slot))` BEFORE
  // Pass 1/Pass 2 prevents a false same-slot conflict from blocking Pass 2
  // output-reload folding on a narrowed word-1 (`slot + 4`) `SImode` RMW
  // update, and (2) `ScanEightByteSpillSlotsAcrossCfg` promotes a `!gp64`
  // bucket with both word-0 (`slot`) and word-1 (`slot + 4`) `SImode` accesses
  // to `DImode` (positive). An intervening real store to `sp+20` between the
  // ALU op and the output reload still blocks output-reload folding (negative).
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_case = [&](bool real_slot_conflict) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    int pid = 72;
    for (int hr : {16, 17, 18, 19, 20, 21, 22, 23, 30}) cfg.sideband.reg_renumber[pid++] = hr;
    const int p_init0 = pid++;
    const int p_init1 = pid++;
    const int p_rmw = pid++;
    const int p_out0 = pid++;
    const int p_out1 = pid++;
    cfg.sideband.reg_renumber[p_init0] = 8;
    cfg.sideband.reg_renumber[p_init1] = 9;
    cfg.sideband.reg_renumber[p_rmw] = 10;
    cfg.sideband.reg_renumber[p_out0] = 2;
    cfg.sideband.reg_renumber[p_out1] = 3;
    cfg.sideband.max_regno = pid;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI " + std::to_string(p_init0) + ") (reg:SI 4 a0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI " +
                      std::to_string(p_init0) + "))");
    b0.AddPatternOnly("(set (reg:SI " + std::to_string(p_init1) + ") (reg:SI 5 a1))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI " +
                      std::to_string(p_init1) + "))");
    b0.AddPatternOnly("(use (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))))");
    b0.AddPatternOnly("(set (reg:SI " + std::to_string(p_rmw) +
                      ") (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    b0.AddPatternOnly("(set (reg:SI " + std::to_string(p_rmw) + ") (xor:SI (reg:SI " +
                      std::to_string(p_rmw) + ") (const_int 1)))");
    if (real_slot_conflict) {
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 6 a2))");
    } else {
      b0.AddPatternOnly("(use (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))))");
    }
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI " +
                      std::to_string(p_rmw) + "))");
    b0.AddPatternOnly("(set (reg:SI " + std::to_string(p_out0) +
                      ") (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))");
    b0.AddPatternOnly("(set (reg:SI " + std::to_string(p_out1) +
                      ") (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI " + std::to_string(p_out0) +
                      ") (reg:SI " + std::to_string(p_out1) + ")))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return InvertReload(cfg, o1_prof);
  };

  // Positive: `sp+16` promoted to `DImode`, `(use (mem:DI ...))` stripped, RMW folded into
  // `(set (subreg:SI (reg:DI p) 1) (xor:SI (subreg:SI (reg:DI p) 1) (const_int 1)))`.
  const auto pos = run_case(/*real_slot_conflict=*/false);
  ASSERT_TRUE(pos.ok()) << pos.status();
  const std::string pos_s = pos->FormatSummary();
  EXPECT_EQ(pos_s.find("(use (mem:DI"), std::string::npos) << pos_s;
  EXPECT_NE(pos_s.find("(set (subreg:SI (reg:DI "), std::string::npos) << pos_s;
  EXPECT_NE(pos_s.find("(xor:SI (subreg:SI (reg:DI "), std::string::npos) << pos_s;

  // Negative: real intervening store to `sp+20` prevents Pass 2 from folding the output reload
  // into `(set (subreg:SI (reg:DI p) 1) (xor:SI ...))`.
  const auto neg = run_case(/*real_slot_conflict=*/true);
  ASSERT_TRUE(neg.ok()) << neg.status();
  const std::string neg_s = neg->FormatSummary();
  EXPECT_EQ(neg_s.find(") 1) (xor:SI"), std::string::npos) << neg_s;
}

TEST_F(InvertReloadTest, ReverseCallerSaveStripsStaleMidLifetimeRegDeadOnSinglePseudo) {
  // Mirrors `caller-save.c:455-467` + `sched.c:2971`: a single caller-saved
  // pseudo `p` (not unioned across two pseudos) whose save slot is reused
  // across call #2 without a second save can carry a stale mid-lifetime
  // `(REG_DEAD p)` before call #2; `ReverseCallerSaveAcrossCfg` must add `p`
  // to `unified_pseudos` and strip the stale mid-lifetime `REG_DEAD` (positive),
  // while leaving a callee-saved pseudo's normal `REG_DEAD` note intact (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kGreg;
  cfg.sideband.frame_size_bytes = 40;
  cfg.sideband.outgoing_args_size = 16;
  cfg.sideband.frame_pointer_needed = false;
  cfg.sideband.saved_gpr_regnos = {16, 31};
  cfg.sideband.reg_renumber[80] = 8;   // caller-saved `$t0`
  cfg.sideband.reg_renumber[81] = 16;  // callee-saved `$s0`
  cfg.sideband.max_regno = 82;

  RtlBasicBlock b0;
  b0.id = 0;
  b0.AddPatternOnly("(set (reg:SI 80) (reg:SI 4 a0))");
  b0.AddPatternOnly("(set (reg:SI 81) (reg:SI 5 a1))");
  b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 80))");
  b0.AddPatternOnly(
      "(parallel[ (call (mem:SI (symbol_ref:SI (\"f1\"))) (const_int 16)) "
      "(clobber (reg:SI 31 ra)) ] )");
  b0.AddPatternOnly("(set (reg:SI 80) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))");
  b0.AddPatternOnly(
      "(set (reg:SI 4 a0) (plus:SI (reg:SI 80) (reg:SI 81))) "
      "(expr_list:REG_DEAD (reg:SI 80) (expr_list:REG_DEAD (reg:SI 81) (nil)))");
  b0.AddPatternOnly(
      "(parallel[ (call (mem:SI (symbol_ref:SI (\"f2\"))) (const_int 16)) "
      "(clobber (reg:SI 31 ra)) ] )");
  b0.AddPatternOnly("(set (reg:SI 80) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))");
  b0.AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 80))) "
      "(expr_list:REG_DEAD (reg:SI 80) (nil))");
  b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
  b0.SyncRtlInsnsFromInstructions();
  cfg.rpo_blocks = {std::move(b0)};

  const auto res = InvertReload(cfg, o2_prof);
  ASSERT_TRUE(res.ok()) << res.status();
  const auto& insns = res->rpo_blocks[0].instructions;
  bool checked_mid = false;
  for (const std::string& s : insns) {
    if (s.find("(plus:SI (reg:SI 80) (reg:SI 81))") != std::string::npos) {
      checked_mid = true;
      // Positive: stale mid-lifetime `REG_DEAD (reg:SI 80)` stripped.
      EXPECT_EQ(s.find("REG_DEAD (reg:SI 80)"), std::string::npos) << s;
      // Negative: callee-saved `REG_DEAD (reg:SI 81)` preserved.
      EXPECT_NE(s.find("REG_DEAD (reg:SI 81)"), std::string::npos) << s;
    }
  }
  EXPECT_TRUE(checked_mid) << res->FormatSummary();
}

TEST_F(InvertReloadTest, AlignReconstructedEntryEquivDefsForSched1PositiveAndNegative) {
  // Mirrors `function.c:3803-3835`, `sched.c:2251-2257, 2385-2429`, and
  // `reload1.c:1917-1929`: when `B0` reconstructs an incoming-arg `REG_EQUIV`
  // load whose only post-reload use follows a `CALL_INSN`, `-O2` `sched1`
  // defers it past higher-priority pre-call chains, so
  // `AlignReconstructedEntryEquivDefsForSched1` shifts the reconstructed def
  // into its `kSched1` slot and refreshes `reg_live_length[p]` while preserving
  // phantom spill slot metadata (positive). Under `-O1` (`!RunsSched1()`), the
  // reconstructed def remains at entry head (negative).
  auto run_case = [&](const CompilationProfile& prof) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 24;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {31};
    // Total frame = 48 bytes; incoming stack arg 5 is at `sp + 48 + 16 = sp + 64`.
    cfg.sideband.reg_renumber[80] = 8;
    cfg.sideband.reg_renumber[81] = 9;
    cfg.sideband.reg_renumber[82] = 10;
    cfg.sideband.max_regno = 83;

    RtlBasicBlock b0;
    b0.id = 0;
    // Higher-priority pre-call multiply + dependent chain feeding `$a0` for call #1.
    b0.AddPatternOnly("(set (reg:SI 80) (mult:SI (reg:SI 4 a0) (reg:SI 5 a1)))");
    b0.AddPatternOnly(
        "(set (reg:SI 81) (plus:SI (reg:SI 80) (const_int 3))) "
        "(expr_list:REG_DEAD (reg:SI 80) (nil))");
    b0.AddPatternOnly(
        "(set (reg:SI 4 a0) (plus:SI (reg:SI 81) (const_int 5))) "
        "(expr_list:REG_DEAD (reg:SI 81) (nil))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"f1\"))) (const_int 16))) "
        "(clobber (reg:SI 31 ra)) ] ) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    // Spilled incoming arg 5 (`sp+64`) loaded only AFTER call #1 with `REG_DEAD (mem ...)`.
    b0.AddPatternOnly(
        "(set (reg:SI 82) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64)))) "
        "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))) (nil))");
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 82))) "
        "(expr_list:REG_DEAD (reg:SI 82) (nil))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return InvertReload(cfg, prof);
  };

  auto find_reconst_and_mult = [](const RtlControlFlowGraph& cfg, int* reconst_idx, int* mult_idx,
                                  int* call_idx) {
    *reconst_idx = -1;
    *mult_idx = -1;
    *call_idx = -1;
    const auto& insns = cfg.rpo_blocks[0].instructions;
    for (int i = 0; i < static_cast<int>(insns.size()); ++i) {
      if (insns[i].find("REG_EQUIV (mem:SI (plus:SI (reg:SI 0 argp) (const_int 16)))") !=
          std::string::npos) {
        *reconst_idx = i;
      }
      if (insns[i].find("(mult:SI") != std::string::npos) *mult_idx = i;
      if (insns[i].find("\"f1\"") != std::string::npos) *call_idx = i;
    }
  };

  // Positive (`-O2`): reconstructed incoming-arg def shifts past `(mult:SI ...)`
  // (still before the call) into its `kSched1`-achievable slot.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  const auto pos = run_case(o2_prof);
  ASSERT_TRUE(pos.ok()) << pos.status();
  int pos_reconst = -1, pos_mult = -1, pos_call = -1;
  find_reconst_and_mult(*pos, &pos_reconst, &pos_mult, &pos_call);
  ASSERT_GE(pos_reconst, 0) << pos->FormatSummary();
  ASSERT_GE(pos_mult, 0) << pos->FormatSummary();
  ASSERT_GE(pos_call, 0) << pos->FormatSummary();
  EXPECT_GT(pos_reconst, pos_mult) << pos->FormatSummary();
  EXPECT_LT(pos_reconst, pos_call) << pos->FormatSummary();

  // Negative (`-O1`, no `sched1`): reconstructed def remains at entry head (before `mult`).
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  const auto neg = run_case(o1_prof);
  ASSERT_TRUE(neg.ok()) << neg.status();
  int neg_reconst = -1, neg_mult = -1, neg_call = -1;
  find_reconst_and_mult(*neg, &neg_reconst, &neg_mult, &neg_call);
  ASSERT_GE(neg_reconst, 0) << neg->FormatSummary();
  ASSERT_GE(neg_mult, 0) << neg->FormatSummary();
  EXPECT_LT(neg_reconst, neg_mult) << neg->FormatSummary();
}

TEST_F(InvertReloadTest, PreserveNonSubregSpilledUseInsnAndFoldSymbolRefEquivOrphan) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  // 1. `reload1.c:2928-2934`: `(use (mem:SI [sp+20]))` with NO narrowed/SUBREG
  //    access in the CFG is an original pre-reload `(use (reg:SI P))` and must
  //    be preserved (positive); adding a narrowed `QI` access `[sp+23]` marks it
  //    as a synthetic `eliminate_regs` `USE` and strips it (negative).
  auto run_use_case = [&](bool with_narrowed_qi) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 16;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {31};
    cfg.sideband.max_regno = 76;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 4 a0)) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b0.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"f1\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly("(use (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    if (with_narrowed_qi) {
      b0.AddPatternOnly("(set (reg/i:QI 2 v0) (mem:QI (plus:SI (reg:SI 29 sp) (const_int 23))))");
    } else {
      b0.AddPatternOnly("(set (reg/i:SI 2 v0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    }
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return InvertReload(cfg, o2_prof);
  };
  {
    const auto pos = run_use_case(/*with_narrowed_qi=*/false);
    ASSERT_TRUE(pos.ok()) << pos.status();
    bool has_pseudo_use = false;
    for (const std::string& insn : pos->rpo_blocks[0].instructions) {
      if (insn.find("(use (reg:SI ") != std::string::npos) has_pseudo_use = true;
    }
    EXPECT_TRUE(has_pseudo_use) << pos->FormatSummary();
  }
  {
    const auto neg = run_use_case(/*with_narrowed_qi=*/true);
    ASSERT_TRUE(neg.ok()) << neg.status();
    bool has_pseudo_use = false;
    for (const std::string& insn : neg->rpo_blocks[0].instructions) {
      if (insn.find("(use (reg:SI ") != std::string::npos) has_pseudo_use = true;
    }
    EXPECT_FALSE(has_pseudo_use) << neg->FormatSummary();
  }

  // 2. `reload1.c:546-585`: a spilled `symbol_ref` `REG_EQUIV` reload leaving
  //    an orphaned unallocated `REG_DEAD (reg:SI 74)` on its consumer folds back
  //    to `(set (reg:SI 74) (symbol_ref:SI ("g_sym"))) (REG_EQUIV ...)`
  //    (positive); without an orphan `REG_DEAD`, a bare `symbol_ref` load into
  //    an explicit hard register is NOT folded (negative).
  auto run_sym_case = [&](bool with_orphan_dead) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 0;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.max_regno = 76;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 6 a2) (symbol_ref:SI (\"g_sym\")))");
    b0.AddPatternOnly(with_orphan_dead ? "(set (reg/i:SI 2 v0) (mem:SI (reg:SI 6 a2))) "
                                         "(expr_list:REG_DEAD (reg:SI 74) (nil))"
                                       : "(set (reg/i:SI 2 v0) (mem:SI (reg:SI 6 a2))) "
                                         "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return InvertReload(cfg, o2_prof);
  };
  {
    const auto pos = run_sym_case(/*with_orphan_dead=*/true);
    ASSERT_TRUE(pos.ok()) << pos.status();
    EXPECT_NE(
        pos->rpo_blocks[0].instructions[0].find("(set (reg:SI 74) (symbol_ref:SI (\"g_sym\")))"),
        std::string::npos)
        << pos->FormatSummary();
    EXPECT_NE(pos->rpo_blocks[0].instructions[0].find("REG_EQUIV (symbol_ref:SI (\"g_sym\"))"),
              std::string::npos)
        << pos->FormatSummary();
  }
  {
    const auto neg = run_sym_case(/*with_orphan_dead=*/false);
    ASSERT_TRUE(neg.ok()) << neg.status();
    EXPECT_EQ(neg->rpo_blocks[0].instructions[0].find("REG_EQUIV"), std::string::npos)
        << neg->FormatSummary();
  }
}

TEST_F(InvertReloadTest, DirectCopyStoreFallthroughAcrossCondJumpPositiveAndNegative) {
  // Mirrors `reload1.c:5276-5356, 5733-5751`: a direct spilled-slot copy store
  // `(set (mem:SI [sp+20]) (reg:SI 4 a0)) (REG_DEAD (reg:SI 4 a0))` surviving
  // across a conditional jump propagates `4 a0 -> P` into an unlabeled
  // fallthrough block `B1` (positive), but does NOT propagate when `B1` has a
  // label (`has_label == true`, `CODE_LABEL` invalidates reload inheritance,
  // negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_case = [&](bool b1_has_label) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 16;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {31};
    cfg.sideband.max_regno = 74;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {2, 1};
    b0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 4 a0)) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) (label_ref L2) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = b1_has_label;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 5)))");
    b1.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"f1\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0, 1};
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    return InvertReload(cfg, o2_prof);
  };

  // Positive: unlabeled `B1` inherits the spilled pseudo instead of `(reg:SI 4 a0)`.
  {
    const auto pos = run_case(/*b1_has_label=*/false);
    ASSERT_TRUE(pos.ok()) << pos.status();
    EXPECT_EQ(pos->rpo_blocks[1].instructions[0].find("(reg:SI 4 a0)"), std::string::npos)
        << pos->FormatSummary();
  }
  // Negative: labeled `B1` (`CODE_LABEL`) clears inheritance, preserving `(reg:SI 4 a0)`.
  {
    const auto neg = run_case(/*b1_has_label=*/true);
    ASSERT_TRUE(neg.ok()) << neg.status();
    EXPECT_NE(neg->rpo_blocks[1].instructions[0].find("(reg:SI 4 a0)"), std::string::npos)
        << neg->FormatSummary();
  }
}

TEST_F(InvertReloadTest, DeleteOutputReloadUnallocationAndPostAlterPhantomReclaim) {
  // Mirrors `reload1.c:654-658, 3660-3712, 6929-6974`:
  // 1. Pre-`alter_reg` (`REG_DEAD (reg:SI 79)` with `reg_renumber[79] == 7` on
  //    proven spill reg `$a3` while `$t0` is unused, plus unaccessed phantom
  //    slot `sp+28`): unallocates `r79` (`!reg_renumber.contains(79)`), compacts
  //    earlier spilled slot (`sp+20`) below `79`, and records `79` in
  //    `spill_slots` (positive).
  // 2. Post-`alter_reg` (`REG_DEAD (reg:SI 7 a3)` on proven spill reg `$a3` with
  //    phantom slot `sp+28`): reclaims the phantom slot as an unallocated pseudo
  //    in `spill_slots` (positive); without a phantom slot, leaves `7 a3`
  //    unfolded (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_case = [&](bool pre_alter, bool with_phantom_slot) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = with_phantom_slot ? 24 : 16;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {31};
    cfg.sideband.reg_renumber[85] = 2;
    if (pre_alter) {
      cfg.sideband.reg_renumber[79] = 7;
    }
    cfg.sideband.max_regno = 86;

    const std::string slot2 = with_phantom_slot ? "36" : "28";
    RtlBasicBlock b0;
    b0.id = 0;
    // Slot 0 (`sp+20`): spilled arg.
    b0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 4 a0)) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    // Slot 2 (`sp+36` if phantom at `sp+28`, else `sp+28`): proves `$a3` (`7`) is a spill reg.
    b0.AddPatternOnly("(set (reg:SI 7 a3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    b0.AddPatternOnly("(set (reg:SI 7 a3) (plus:SI (reg:SI 7 a3) (const_int 3)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int " + slot2 +
                      "))) (reg:SI 7 a3))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"f1\"))) (const_int 16))) "
        "(clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly("(set (reg:SI 3 v1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int " + slot2 +
                      "))))");
    b0.AddPatternOnly("(set (reg:SI 7 a3) (xor:SI (reg:SI 3 v1) (const_int 1)))");
    b0.AddPatternOnly(pre_alter
                          ? "(set (reg/v:SI 85) (plus:SI (reg:SI 2 v0) (reg:SI 7 a3))) "
                            "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 79) "
                            "(nil)))"
                          : "(set (reg/v:SI 85) (plus:SI (reg:SI 2 v0) (reg:SI 7 a3))) "
                            "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 7 a3) "
                            "(nil)))");
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (reg/v:SI 85)) (expr_list:REG_DEAD (reg/v:SI 85) (nil))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return InvertReload(cfg, o2_prof);
  };

  // Positive 1: pre-`alter_reg` unallocates `r79` and compacts slot 0 below `79`.
  {
    const auto pos = run_case(/*pre_alter=*/true, /*with_phantom_slot=*/true);
    ASSERT_TRUE(pos.ok()) << pos.status();
    EXPECT_FALSE(pos->sideband.reg_renumber.contains(79)) << pos->FormatSummary();
    auto def_slot0 = ParsePatternAndNotes(pos->rpo_blocks[0].instructions[0]);
    ASSERT_TRUE(def_slot0.ok());
    EXPECT_GE(def_slot0->pattern.SetDest().RegNo(), 72);
    EXPECT_LT(def_slot0->pattern.SetDest().RegNo(), 79);
  }
  // Positive 2: post-`alter_reg` reclaims phantom slot for `(xor ...)` as an unallocated spill.
  {
    const auto pos = run_case(/*pre_alter=*/false, /*with_phantom_slot=*/true);
    ASSERT_TRUE(pos.ok()) << pos.status();
    int xor_dst = -1;
    for (const std::string& insn : pos->rpo_blocks[0].instructions) {
      if (insn.find("(xor:SI") != std::string::npos) {
        auto pn = ParsePatternAndNotes(insn);
        ASSERT_TRUE(pn.ok());
        xor_dst = pn->pattern.SetDest().RegNo();
      }
    }
    ASSERT_GE(xor_dst, 72) << pos->FormatSummary();
    EXPECT_FALSE(pos->sideband.reg_renumber.contains(xor_dst)) << pos->FormatSummary();
  }
  // Negative: post-`alter_reg` without a phantom slot does not fabricate an unallocated spill.
  {
    const auto neg = run_case(/*pre_alter=*/false, /*with_phantom_slot=*/false);
    ASSERT_TRUE(neg.ok()) << neg.status();
    int xor_dst = -1;
    for (const std::string& insn : neg->rpo_blocks[0].instructions) {
      if (insn.find("(xor:SI") != std::string::npos) {
        auto pn = ParsePatternAndNotes(insn);
        ASSERT_TRUE(pn.ok());
        xor_dst = pn->pattern.SetDest().RegNo();
      }
    }
    EXPECT_TRUE(xor_dst < 72 || neg->sideband.reg_renumber.contains(xor_dst))
        << neg->FormatSummary();
  }
}

TEST_F(InvertReloadTest, O0PressureEvictedSpillHardRegOccupantRecoveryPositiveAndNegative) {
  // Mirrors `stupid.c:364-370` (`stupid_find_reg`) and
  // `reload1.c:2363-2401, 3445-3508` (`spill_hard_reg`): at `-O0`, when an
  // unallocated `DImode` pseudo is accessed via a proven spill register pair
  // `6:7` (`$a2:$a3`) with zero surviving allocated occupants on `[6, 8)`
  // across its live span `[lo, hi]` while a strictly higher GPR (`8 t0`) IS
  // occupied across `[lo, hi]`, recover `reg_renumber[p] = 6` (positive). When
  // no higher GPR is occupied across `[lo, hi]`, or when the span crosses a
  // call on call-used `6:7`, keep `p` unallocated (negative).
  const CompilationProfile o0_prof{
      .optimize_level = 0,
      .c_flags = {"-O0", "-mips2", "-mcpu=r4000", "-fno-omit-frame-pointer", "-Wa,-g"}};
  auto run_case = [&](bool with_higher_occupant, bool with_call_inside) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 24;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.saved_gpr_regnos = {30, 31};
    // `r72` (`DI`, unallocated `-1`) is accessed via scratch pseudos `r73`, `r74` on `6 a2`.
    // `r75` (`SI`) is an allocated occupant on `8 t0` (higher than `6:7`) when enabled.
    cfg.sideband.reg_renumber[73] = 6;
    cfg.sideband.reg_renumber[74] = 6;
    if (with_higher_occupant) {
      cfg.sideband.reg_renumber[75] = 8;
    }
    cfg.sideband.max_regno = 76;

    RtlBasicBlock b0;
    b0.id = 0;
    if (with_higher_occupant) {
      b0.AddPatternOnly("(set (reg:SI 75) (const_int 11))");
    }
    b0.AddPatternOnly("(set (reg:DI 73) (mem:DI (symbol_ref:SI (\"g_di\"))))");
    b0.AddPatternOnly("(set (reg:DI 72) (reg:DI 73))");
    if (with_call_inside) {
      b0.AddPatternOnly(
          "(parallel[ (call (mem:SI (symbol_ref:SI (\"f1\"))) (const_int 16)) "
          "(clobber (reg:SI 31 ra)) ] )");
    }
    b0.AddPatternOnly("(set (reg:DI 74) (reg:DI 72))");
    b0.AddPatternOnly("(set (mem:DI (symbol_ref:SI (\"g_di_out\"))) (reg:DI 74))");
    if (with_higher_occupant) {
      b0.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 75))");
    } else {
      b0.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    }
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return InvertReload(cfg, o0_prof);
  };

  // Positive: higher GPR `8 t0` occupied across `r72`'s non-call-crossing span -> `r72` gets `6`.
  {
    const auto pos = run_case(/*with_higher_occupant=*/true, /*with_call_inside=*/false);
    ASSERT_TRUE(pos.ok()) << pos.status();
    ASSERT_TRUE(pos->sideband.reg_renumber.contains(72)) << pos->FormatSummary();
    EXPECT_EQ(pos->sideband.reg_renumber.at(72), 6);
  }
  // Negative 1: no higher GPR occupant across `r72`'s span -> stays unallocated.
  {
    const auto neg1 = run_case(/*with_higher_occupant=*/false, /*with_call_inside=*/false);
    ASSERT_TRUE(neg1.ok()) << neg1.status();
    EXPECT_FALSE(neg1->sideband.reg_renumber.contains(72)) << neg1->FormatSummary();
  }
  // Negative 2: call inside `r72`'s span on call-used `6:7` -> stays unallocated.
  {
    const auto neg2 = run_case(/*with_higher_occupant=*/true, /*with_call_inside=*/true);
    ASSERT_TRUE(neg2.ok()) << neg2.status();
    EXPECT_FALSE(neg2->sideband.reg_renumber.contains(72)) << neg2->FormatSummary();
  }
}

TEST_F(InvertReloadTest, DirectCopyStoreFallthroughBlockedByFoldedReloadOverwrite) {
  // Mirrors `reload1.c:3965-3981, 5276-5356, 5733-5751`: a direct spilled-slot
  // copy store `(set (mem [sp+20]) (reg:SI 4 a0)) (REG_DEAD (reg:SI 4 a0))`
  // seeds `4 a0 -> p` only until `4 a0` is overwritten — including when a later
  // Pass-1 folded input reload or Pass-2 folded output reload reuses `4 a0` for
  // a different spilled pseudo `q` (`sp+28`) and is dropped/rewritten before
  // the direct-copy propagation pass runs. Unlabeled fallthrough `B1` reading
  // `4 a0` must inherit `q` (NOT stale `p`).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_case = [&](int mode) {
    // mode 0: no overwrite of `4 a0` -> B1 inherits `p` (positive control).
    // mode 1: Pass-1 folded input reload of `q` into `4 a0` -> B1 inherits `q`.
    // mode 2: Pass-2 folded RMW output reload of `q` via `4 a0` -> B0 RMW reads
    //         `p` on RHS, stops at output-reload kill, and B1 inherits `q`.
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 16;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {31};
    cfg.sideband.max_regno = 72;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1, 2};
    // Direct copy store of `p` (`sp+20`) from `4 a0` with `REG_DEAD 4 a0`.
    b0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 4 a0)) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    if (mode == 0) {
      b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 5 a1) (const_int 5)))");
      b0.AddPatternOnly(
          "(set (pc) (if_then_else (eq (reg:SI 8 t0) (const_int 0)) (label_ref L2) (pc)))");
    } else if (mode == 1) {
      b0.AddPatternOnly(
          "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 5 a1)) "
          "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
      // Pass-1 input reload overwrites `4 a0` with `q` (`sp+28`).
      b0.AddPatternOnly("(set (reg:SI 4 a0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
      b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 5)))");
      b0.AddPatternOnly(
          "(set (pc) (if_then_else (eq (reg:SI 8 t0) (const_int 0)) (label_ref L2) (pc)))");
    } else {
      // Pass-2 RMW output reload reads `4 a0` (`p`) and overwrites `4 a0` with `q` (`sp+28`).
      b0.AddPatternOnly("(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 9)))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 4 a0))");
      b0.AddPatternOnly(
          "(set (pc) (if_then_else (eq (reg:SI 5 a1) (const_int 0)) (label_ref L2) (pc)))");
    }
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    b1.successors = {2};
    // Unlabeled fallthrough block reading inherited `4 a0`.
    b1.AddPatternOnly("(set (reg:SI 9 t1) (xor:SI (reg:SI 4 a0) (const_int 7)))");
    b1.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 9 t1) "
        "(mem:SI (plus:SI (reg:SI 29 sp) (const_int 20)))))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0, 1};
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    return InvertReload(cfg, o2_prof);
  };

  // Control: without an intervening reload into `4 a0`, `B1` inherits `p`.
  {
    const auto ctrl = run_case(/*mode=*/0);
    ASSERT_TRUE(ctrl.ok()) << ctrl.status();
    auto def_p = ParsePatternAndNotes(ctrl->rpo_blocks[0].instructions[0]);
    auto b1_xor = ParsePatternAndNotes(ctrl->rpo_blocks[1].instructions[0]);
    ASSERT_TRUE(def_p.ok() && b1_xor.ok());
    const int p_reg = def_p->pattern.SetDest().RegNo();
    ASSERT_GE(p_reg, 72) << ctrl->FormatSummary();
    EXPECT_EQ(b1_xor->pattern.children[1].children[0].RegNo(), p_reg) << ctrl->FormatSummary();
  }
  // Negative 1: Pass-1 folded input reload of `q` into `4 a0` blocks stale `p` in `B1`.
  {
    const auto neg1 = run_case(/*mode=*/1);
    ASSERT_TRUE(neg1.ok()) << neg1.status();
    auto def_p = ParsePatternAndNotes(neg1->rpo_blocks[0].instructions[0]);
    auto def_q = ParsePatternAndNotes(neg1->rpo_blocks[0].instructions[1]);
    auto b1_xor = ParsePatternAndNotes(neg1->rpo_blocks[1].instructions[0]);
    ASSERT_TRUE(def_p.ok() && def_q.ok() && b1_xor.ok());
    const int p_reg = def_p->pattern.SetDest().RegNo();
    const int q_reg = def_q->pattern.SetDest().RegNo();
    ASSERT_GE(p_reg, 72);
    ASSERT_GE(q_reg, 72);
    ASSERT_NE(p_reg, q_reg);
    EXPECT_EQ(b1_xor->pattern.children[1].children[0].RegNo(), q_reg) << neg1->FormatSummary();
  }
  // Negative 2: Pass-2 folded RMW output reload of `q` via `4 a0` reads `p` on RHS
  // and blocks stale `p` from overwriting `q` in `B1`.
  {
    const auto neg2 = run_case(/*mode=*/2);
    ASSERT_TRUE(neg2.ok()) << neg2.status();
    auto def_p = ParsePatternAndNotes(neg2->rpo_blocks[0].instructions[0]);
    auto def_q = ParsePatternAndNotes(neg2->rpo_blocks[0].instructions[1]);
    auto b1_xor = ParsePatternAndNotes(neg2->rpo_blocks[1].instructions[0]);
    ASSERT_TRUE(def_p.ok() && def_q.ok() && b1_xor.ok());
    const int p_reg = def_p->pattern.SetDest().RegNo();
    const int q_reg = def_q->pattern.SetDest().RegNo();
    ASSERT_GE(p_reg, 72);
    ASSERT_GE(q_reg, 72);
    ASSERT_NE(p_reg, q_reg);
    EXPECT_EQ(def_q->pattern.children[1].children[0].RegNo(), p_reg) << neg2->FormatSummary();
    EXPECT_EQ(b1_xor->pattern.children[1].children[0].RegNo(), q_reg) << neg2->FormatSummary();
  }
}

TEST_F(InvertReloadTest, UnallocateOrphanDeleteOutputReloadRespectsMultiWordRegRenumber) {
  // Mirrors `reload1.c:3660-3712, 6972`: `UnallocateOrphanDeleteOutputReloadPseudos`
  // must mark ALL hard-register words occupied by multi-word entries in
  // `reg_renumber` (e.g., `DImode` pseudo at `2:3` under `!gp64`). When `$v1`
  // (`3`) is the sole remaining caller-saved GPR peer and is occupied as the
  // second word of a `DImode` pseudo at `2`, `r79` (`reg_renumber[79] == 7`)
  // must NOT be falsely unallocated (negative); when that pseudo is `SImode`
  // so `3` is genuinely unused, `r79` IS unallocated (control).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_case = [&](bool r90_is_dimode) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 24;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {16, 31};
    cfg.sideband.reg_renumber[79] = 7;
    cfg.sideband.reg_renumber[85] = 16;
    cfg.sideband.reg_renumber[90] = 2;
    // Occupy every other caller-saved GPR `{4,5,6,8..15,24,25}` (leaving only
    // `3` potentially free depending on whether `r90` at `2` is `DI` or `SI`).
    const std::vector<int> peer_hrs = {4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 24, 25};
    for (size_t idx = 0; idx < peer_hrs.size(); ++idx) {
      cfg.sideband.reg_renumber[91 + static_cast<int>(idx)] = peer_hrs[idx];
    }
    cfg.sideband.max_regno = 91 + static_cast<int>(peer_hrs.size());

    RtlBasicBlock b0;
    b0.id = 0;
    // Slot 0 (`sp+20`): spilled arg.
    b0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 4 a0)) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    // Slot 2 (`sp+36` with phantom at `sp+28`): proves `7 a3` is a spill reg.
    b0.AddPatternOnly("(set (reg:SI 7 a3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    b0.AddPatternOnly("(set (reg:SI 7 a3) (plus:SI (reg:SI 7 a3) (const_int 3)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 7 a3))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"f1\"))) (const_int 16))) "
        "(clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    // Reference `r90` (DI -> occupies `2:3`; SI -> occupies only `2`) and peers `r91..r103`.
    if (r90_is_dimode) {
      b0.AddPatternOnly("(set (reg:DI 90) (mem:DI (symbol_ref:SI (\"g_di\"))))");
      b0.AddPatternOnly("(use (reg:DI 90))");
    } else {
      b0.AddPatternOnly("(set (reg:SI 90) (const_int 1))");
      b0.AddPatternOnly("(use (reg:SI 90))");
    }
    for (size_t idx = 0; idx < peer_hrs.size(); ++idx) {
      const int p = 91 + static_cast<int>(idx);
      b0.AddPatternOnly("(set (reg:SI " + std::to_string(p) + ") (const_int 1))");
      b0.AddPatternOnly("(use (reg:SI " + std::to_string(p) + "))");
    }
    b0.AddPatternOnly("(set (reg:SI 7 a3) (xor:SI (reg:SI 16 s0) (const_int 1)))");
    b0.AddPatternOnly(
        "(set (reg/v:SI 85) (plus:SI (reg:SI 16 s0) (reg:SI 7 a3))) "
        "(expr_list:REG_DEAD (reg:SI 79) (nil))");
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (reg/v:SI 85)) (expr_list:REG_DEAD (reg/v:SI 85) (nil))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return InvertReload(cfg, o2_prof);
  };

  // Negative: `r90` (`DI` at `2:3`) occupies `3`, leaving zero free caller-saved
  // GPR peers -> `r79` MUST retain `reg_renumber[79] == 7`.
  {
    const auto neg = run_case(/*r90_is_dimode=*/true);
    ASSERT_TRUE(neg.ok()) << neg.status();
    ASSERT_TRUE(neg->sideband.reg_renumber.contains(79)) << neg->FormatSummary();
    EXPECT_EQ(neg->sideband.reg_renumber.at(79), 7);
  }
  // Control: `r90` (`SI` at `2`) leaves `3` unused -> `r79` IS unallocated.
  {
    const auto ctrl = run_case(/*r90_is_dimode=*/false);
    ASSERT_TRUE(ctrl.ok()) << ctrl.status();
    EXPECT_FALSE(ctrl->sideband.reg_renumber.contains(79)) << ctrl->FormatSummary();
  }
}

TEST_F(InvertReloadTest, SubwordSpillSlotMemInRegDeadRewritesToWholePseudoWithoutSubreg) {
  CompilationProfile o2_prof;
  o2_prof.optimize_level = 2;
  o2_prof.c_flags = {"-O2", "-G0", "-mips2"};

  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kGreg;
  cfg.sideband.max_regno = 76;
  cfg.sideband.frame_pointer_needed = false;
  cfg.sideband.frame_size_bytes = 8;
  cfg.sideband.outgoing_args_size = 16;
  cfg.sideband.saved_gpr_regnos = {31};

  RtlBasicBlock b0;
  b0.id = 0;
  b0.AddPatternOnly(
      "(set (reg:SI 9 t1) (plus:SI (reg:SI 5 a1) (const_int 3))) "
      "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
  b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 9 t1))");
  b0.AddPatternOnly(
      "(set (reg:SI 10 t2) (zero_extend:SI (mem:QI (plus:SI (reg:SI 29 sp) (const_int 23))))) "
      "(expr_list:REG_EQUAL (zero_extend:SI (mem:QI (plus:SI (reg:SI 29 sp) (const_int 23)))) "
      "(expr_list:REG_DEAD (mem:QI (plus:SI (reg:SI 29 sp) (const_int 23))) (nil)))");
  b0.AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 10 t2) (reg:SI 4 a0))) "
      "(expr_list:REG_DEAD (reg:SI 10 t2) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))");
  b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
  b0.SyncRtlInsnsFromInstructions();
  cfg.rpo_blocks = {std::move(b0)};

  const auto lifted = InvertReload(cfg, o2_prof);
  ASSERT_TRUE(lifted.ok()) << lifted.status();
  bool saw_spill_reg_dead = false;
  bool saw_subreg_in_reg_equal = false;
  for (const std::string& insn_s : lifted->rpo_blocks[0].instructions) {
    auto pn = ParsePatternAndNotes(insn_s);
    ASSERT_TRUE(pn.ok()) << insn_s;
    for (const RtlRegNote& note : pn->reg_notes) {
      if (note.kind == RtlMachineMode::kRegDead) {
        // Positive: spill-slot `REG_DEAD` never contains `(subreg ...)` (which
        // would crash `global.c:1480` `mark_reg_death`).
        EXPECT_NE(note.datum.op, RtlOp::kSubreg) << insn_s;
        if (note.datum.IsPseudoReg() && note.datum.RegNo() >= 76) {
          saw_spill_reg_dead = true;
        }
      } else if (note.kind == RtlMachineMode::kRegEqual) {
        // Negative: non-register-only notes (`REG_EQUAL`) still rewrite the
        // subword spill-slot `MEM` to `(subreg:QI (reg:SI p) 0)`.
        note.datum.Visit([&](const RtlExpr& n) {
          if (n.op == RtlOp::kSubreg && !n.children.empty() && n.children[0].IsPseudoReg() &&
              n.children[0].RegNo() >= 76) {
            saw_subreg_in_reg_equal = true;
          }
        });
      }
    }
  }
  EXPECT_TRUE(saw_spill_reg_dead) << lifted->FormatSummary();
  EXPECT_TRUE(saw_subreg_in_reg_equal) << lifted->FormatSummary();
}

TEST_F(InvertReloadTest, LoopCycleConstIntRegEquivHoistedToPreheader) {
  CompilationProfile o2_prof;
  o2_prof.optimize_level = 2;
  o2_prof.c_flags = {"-O2", "-G0", "-mips2"};

  auto run_case = [&](bool has_back_edge) -> absl::StatusOr<RtlControlFlowGraph> {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.max_regno = 76;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {31};
    cfg.sideband.reg_renumber[72] = 16;
    cfg.sideband.reg_renumber[73] = 17;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b0.AddPatternOnly("(set (reg:SI 73) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    b0.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 72) (const_int 1)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 9 t1))");
    b0.successors = {1};
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = has_back_edge ? std::vector<size_t>{0, 1} : std::vector<size_t>{0};
    b1.AddPatternOnly("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    b1.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 72) (reg:SI 9 t1)))");
    b1.AddPatternOnly("(set (reg:SI 9 t1) (const_int -2))");
    if (has_back_edge) {
      b1.AddPatternOnly(
          "(set (pc) (if_then_else (ne:SI (reg:SI 72) (reg:SI 9 t1)) (label_ref L0) (pc)))");
      b1.successors = {1, 2};
    } else {
      b1.AddPatternOnly(
          "(set (reg:SI 73) (plus:SI (reg:SI 72) (reg:SI 9 t1))) "
          "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))");
      b1.successors = {2};
    }
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.predecessors = {1};
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 73)) (expr_list:REG_DEAD (reg:SI 73) (nil))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    return InvertReload(cfg, o2_prof);
  };

  auto has_const_equiv_minus2 = [](const RtlBasicBlock& blk) {
    for (const std::string& insn_s : blk.instructions) {
      if (insn_s.find("(const_int -2)") != std::string::npos &&
          insn_s.find("REG_EQUIV (const_int -2)") != std::string::npos) {
        return true;
      }
    }
    return false;
  };

  // Positive: in a loop cycle (`B1 -> B1`), reconstructed `(const_int -2)`
  // `REG_EQUIV` definition is hoisted into forward preheader `B0` rather than
  // emitted inside `B1`.
  {
    const auto pos = run_case(/*has_back_edge=*/true);
    ASSERT_TRUE(pos.ok()) << pos.status();
    EXPECT_TRUE(has_const_equiv_minus2(pos->rpo_blocks[0])) << pos->FormatSummary();
    EXPECT_FALSE(has_const_equiv_minus2(pos->rpo_blocks[1])) << pos->FormatSummary();
  }

  // Negative 1: without a loop cycle (`B1` acyclic, consumer carries `REG_DEAD`),
  // the reconstructed `REG_EQUIV` stays local to `B1`.
  {
    const auto neg = run_case(/*has_back_edge=*/false);
    ASSERT_TRUE(neg.ok()) << neg.status();
    EXPECT_FALSE(has_const_equiv_minus2(neg->rpo_blocks[0])) << neg->FormatSummary();
    EXPECT_TRUE(has_const_equiv_minus2(neg->rpo_blocks[1])) << neg->FormatSummary();
  }

  // Negative 2 (B2): in a 2-block cycle `B0 -> B1 (header) -> B2 (interior) -> B1`,
  // `B1` is reachable from `B2` and MUST NOT be chosen as preheader for `B2`'s
  // rematerialized `(const_int -2)` — hoist falls back to entry block `B0`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.max_regno = 76;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {31};
    cfg.sideband.reg_renumber[72] = 16;
    cfg.sideband.reg_renumber[73] = 17;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b0.AddPatternOnly("(set (reg:SI 73) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    b0.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 72) (const_int 1)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 9 t1))");
    b0.successors = {1};
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0, 2};
    b1.AddPatternOnly("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    b1.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 72) (reg:SI 9 t1)))");
    b1.AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 72) (const_int 0)) (label_ref L1) (pc)))");
    b1.successors = {2, 3};
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.predecessors = {1};
    b2.AddPatternOnly("(set (reg:SI 9 t1) (const_int -2))");
    b2.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 72) (reg:SI 9 t1)))");
    b2.AddPatternOnly("(set (pc) (label_ref L0))");
    b2.successors = {1};
    b2.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b3;
    b3.id = 3;
    b3.has_label = true;
    b3.predecessors = {1};
    b3.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 73)) (expr_list:REG_DEAD (reg:SI 73) (nil))");
    b3.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b3.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2), std::move(b3)};
    const auto res = InvertReload(cfg, o2_prof);
    ASSERT_TRUE(res.ok()) << res.status();
    EXPECT_TRUE(has_const_equiv_minus2(res->rpo_blocks[0])) << res->FormatSummary();
    EXPECT_FALSE(has_const_equiv_minus2(res->rpo_blocks[1])) << res->FormatSummary();
    EXPECT_FALSE(has_const_equiv_minus2(res->rpo_blocks[2])) << res->FormatSummary();
  }

  // Negative 3 (B2): even inside a loop cycle (`B1 -> B1`), if the consumer
  // carries `(REG_DEAD (reg:SI 9 t1))`, the constant died in-loop and MUST stay
  // local to `B1` rather than being hoisted to preheader `B0`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.max_regno = 76;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {31};
    cfg.sideband.reg_renumber[72] = 16;
    cfg.sideband.reg_renumber[73] = 17;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b0.AddPatternOnly("(set (reg:SI 73) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    b0.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 72) (const_int 1)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 9 t1))");
    b0.successors = {1};
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0, 1};
    b1.AddPatternOnly("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    b1.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 72) (reg:SI 9 t1)))");
    b1.AddPatternOnly("(set (reg:SI 9 t1) (const_int -2))");
    b1.AddPatternOnly(
        "(set (pc) (if_then_else (ne:SI (reg:SI 72) (reg:SI 9 t1)) (label_ref L0) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))");
    b1.successors = {1, 2};
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.predecessors = {1};
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 73)) (expr_list:REG_DEAD (reg:SI 73) (nil))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    const auto res = InvertReload(cfg, o2_prof);
    ASSERT_TRUE(res.ok()) << res.status();
    EXPECT_FALSE(has_const_equiv_minus2(res->rpo_blocks[0])) << res->FormatSummary();
    EXPECT_TRUE(has_const_equiv_minus2(res->rpo_blocks[1])) << res->FormatSummary();
  }
}

TEST_F(InvertReloadTest, DemoteSpillScratchAllowsRegEqualOnlyOnOutputReload) {
  CompilationProfile o2_prof;
  o2_prof.optimize_level = 2;
  o2_prof.c_flags = {"-O2", "-G0", "-mips2"};

  auto run_case = [&](bool reg_equal_on_output) -> absl::StatusOr<RtlControlFlowGraph> {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.max_regno = 76;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {31};
    cfg.sideband.reg_renumber[72] = 16;
    // Multi-block scratch pseudo `r75` (`9 t1`) has an output reload in `B0`
    // and an input reload in `B1`.
    cfg.sideband.reg_renumber[75] = 9;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    if (reg_equal_on_output) {
      b0.AddPatternOnly(
          "(set (reg:SI 75) (ashift:SI (reg:SI 72) (const_int 2))) "
          "(expr_list:REG_EQUAL (mult:SI (reg:SI 72) (const_int 4)) (nil))");
    } else {
      b0.AddPatternOnly("(set (reg:SI 75) (ashift:SI (reg:SI 72) (const_int 2)))");
    }
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 75))");
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 72) (const_int 0)) (label_ref L0) (pc)))");
    b0.successors = {1, 2};
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    if (reg_equal_on_output) {
      b1.AddPatternOnly("(set (reg:SI 75) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    } else {
      b1.AddPatternOnly(
          "(set (reg:SI 75) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20)))) "
          "(expr_list:REG_EQUAL (mult:SI (reg:SI 72) (const_int 4)) (nil))");
    }
    b1.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 75) (reg:SI 72)))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0};
    b2.AddPatternOnly("(set (reg:SI 10 t2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    b2.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (reg:SI 10 t2)) (expr_list:REG_DEAD (reg:SI 10 t2) (nil))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    return InvertReload(cfg, o2_prof);
  };

  // Positive (B1): output-reload def carrying self-free `REG_EQUAL` IS demoted
  // by `DemoteMultiDefOrFallthroughSpillScratchPseudos`, removing `r75` and
  // folding the spill slot into a fresh spilled pseudo (`>= 76`).
  {
    const auto pos = run_case(/*reg_equal_on_output=*/true);
    ASSERT_TRUE(pos.ok()) << pos.status();
    EXPECT_FALSE(pos->sideband.reg_renumber.contains(75)) << pos->FormatSummary();
  }

  // Negative (B1): input-reload def carrying `REG_EQUAL` MUST NOT be demoted,
  // so `r75` remains allocated on `9 t1`.
  {
    const auto neg = run_case(/*reg_equal_on_output=*/false);
    ASSERT_TRUE(neg.ok()) << neg.status();
    ASSERT_TRUE(neg->sideband.reg_renumber.contains(75)) << neg->FormatSummary();
    EXPECT_EQ(neg->sideband.reg_renumber.at(75), 9);
  }
}

TEST_F(InvertReloadTest, InheritedReloadInputMoveFoldsAcrossOverlappingMultiWordOutputReload) {
  CompilationProfile o2_prof;
  o2_prof.optimize_level = 2;
  o2_prof.c_flags = {"-O2", "-G0", "-mips2"};

  auto run_case = [&](bool output_overlaps_input) -> absl::StatusOr<RtlControlFlowGraph> {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.max_regno = 74;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 16;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {31};

    RtlBasicBlock b0;
    b0.id = 0;
    // Spill a 32-bit pointer in big-endian slot `20($sp)` using `9 t1`, then
    // inherit into `7 a3` right before a `DI` load whose output reload writes
    // `6..7` (overlapping `7 a3`) vs `8..9` (disjoint from `7 a3`, with `7 a3`
    // still read afterward).
    b0.AddPatternOnly(
        "(set (reg:SI 9 t1) (plus:SI (reg:SI 4 a0) (const_int 8))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 9 t1))");
    b0.AddPatternOnly("(set (reg:SI 7 a3) (reg:SI 9 t1))");
    if (output_overlaps_input) {
      b0.AddPatternOnly("(set (reg:DI 6 a2) (mem:DI (reg:SI 7 a3)))");
      b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:DI 6 a2))");
      b0.AddPatternOnly("(set (reg:DI 10 t2) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))))");
      b0.AddPatternOnly(
          "(set (mem:DI (symbol_ref:SI (\"g_di_sink\"))) (reg:DI 10 t2)) "
          "(expr_list:REG_DEAD (reg:DI 10 t2) (nil))");
      b0.AddPatternOnly("(set (reg:SI 11 t3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
      b0.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (reg:SI 11 t3)) (expr_list:REG_DEAD (reg:SI 11 t3) (nil))");
    } else {
      b0.AddPatternOnly("(set (reg:DI 8 t0) (mem:DI (reg:SI 7 a3)))");
      b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:DI 8 t0))");
      b0.AddPatternOnly("(set (reg:DI 10 t2) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))))");
      b0.AddPatternOnly(
          "(set (mem:DI (symbol_ref:SI (\"g_di_sink\"))) (reg:DI 10 t2)) "
          "(expr_list:REG_DEAD (reg:DI 10 t2) (nil))");
      b0.AddPatternOnly("(set (reg:SI 11 t3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
      b0.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 7 a3) (reg:SI 11 t3))) "
          "(expr_list:REG_DEAD (reg:SI 7 a3) (expr_list:REG_DEAD (reg:SI 11 t3) (nil)))");
    }
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return InvertReload(cfg, o2_prof);
  };

  // Positive: `(set (reg:DI 6 a2) (mem:DI (reg:SI 7 a3)))` overwrites `{6, 7}`,
  // covering `7 a3`, so the inherited input move `(set (reg:SI 7 a3) (reg:SI p))`
  // folds into `(mem:DI (reg:SI p))`.
  {
    const auto pos = run_case(/*output_overlaps_input=*/true);
    ASSERT_TRUE(pos.ok()) << pos.status();
    bool has_a3_move = false;
    bool has_pseudo_di_load = false;
    for (const std::string& insn_s : pos->rpo_blocks[0].instructions) {
      if (insn_s.find("(set (reg:SI 7 a3)") != std::string::npos) {
        has_a3_move = true;
      }
      if (insn_s.find("(mem:DI (reg:SI ") != std::string::npos &&
          insn_s.find("(mem:DI (reg:SI 7 a3))") == std::string::npos) {
        has_pseudo_di_load = true;
      }
    }
    EXPECT_FALSE(has_a3_move) << pos->FormatSummary();
    EXPECT_TRUE(has_pseudo_di_load) << pos->FormatSummary();
  }

  // Negative: when the `DI` output writes disjoint `{8, 9}` and `7 a3` remains
  // live afterward, `(set (reg:SI 7 a3) ...)` MUST NOT be folded away.
  {
    const auto neg = run_case(/*output_overlaps_input=*/false);
    ASSERT_TRUE(neg.ok()) << neg.status();
    bool has_a3_def = false;
    for (const std::string& insn_s : neg->rpo_blocks[0].instructions) {
      if (insn_s.find("(set (reg:SI 7 a3)") != std::string::npos) {
        has_a3_def = true;
      }
    }
    EXPECT_TRUE(has_a3_def) << neg->FormatSummary();
  }
}

TEST_F(InvertReloadTest, O0NonImmutableRegEquivMemFoldsUnlessVolatileOrBaseModified) {
  const CompilationProfile o0_prof{.optimize_level = 0, .c_flags = {"-O0"}};
  enum class MemCase {
    kValid,
    kVolatile,
    kModifyBase,
    kSpilledBase,
    kNestedMem,
    kTwoRegAddr,
  };
  auto run_case = [&](MemCase mc) -> absl::StatusOr<RtlControlFlowGraph> {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.max_regno = 77;
    cfg.sideband.reg_renumber[72] = -1;  // spilled pseudo establishing `3 v1` as proven spill reg
    cfg.sideband.reg_renumber[73] = 3;   // reload scratch on `3 v1`
    cfg.sideband.reg_renumber[74] = 3;   // `REG_EQUIV (mem ...)` reload on `3 v1`
    cfg.sideband.reg_renumber[75] = 17;  // consumer dest
    // Call-preserved base pointer (`16 s0`), or spilled (`-1`) in `kSpilledBase`.
    cfg.sideband.reg_renumber[76] = (mc == MemCase::kSpilledBase) ? -1 : 16;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 76) (reg:SI 4 a0))");
    b0.AddPatternOnly("(set (reg:SI 72) (reg:SI 5 a1))");
    b0.AddPatternOnly("(set (reg:SI 73) (reg:SI 72))");
    b0.AddPatternOnly("(set (reg:SI 75) (plus:SI (reg:SI 73) (const_int 1)))");
    b0.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"ExtFn\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    if (mc == MemCase::kModifyBase) {
      b0.AddPatternOnly("(set (reg:SI 76) (const_int 0))");
    }
    std::string mem_str = "(mem:SI (reg:SI 76))";
    if (mc == MemCase::kVolatile) {
      mem_str = "(mem/v:SI (reg:SI 76))";
    } else if (mc == MemCase::kNestedMem) {
      mem_str = "(mem:SI (mem:SI (reg:SI 76)))";
    } else if (mc == MemCase::kTwoRegAddr) {
      mem_str = "(mem:SI (plus:SI (reg:SI 76) (reg:SI 17 s1)))";
    }
    b0.AddPatternOnly("(set (reg:SI 74) " + mem_str + ")");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 75) (reg:SI 74)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return InvertReload(cfg, o0_prof);
  };

  // Positive: non-volatile non-local-frame `MEM` on proven spill reg `3 v1`
  // with allocated unmodified base folds into an unallocated `REG_EQUIV (mem ...)` pseudo.
  {
    const auto pos = run_case(MemCase::kValid);
    ASSERT_TRUE(pos.ok()) << pos.status();
    bool has_reg_equiv_mem = false;
    for (const std::string& insn : pos->rpo_blocks[0].instructions) {
      if (insn.find("REG_EQUIV (mem:SI") != std::string::npos) {
        has_reg_equiv_mem = true;
      }
    }
    EXPECT_TRUE(has_reg_equiv_mem) << pos->FormatSummary();
  }

  // Negatives (`reload1.c:546-585, 852-882`): volatile `MEM`, modified base,
  // spilled base (`reg_renumber[76] == -1`), nested `MEM`, and two-register
  // `PLUS(REG, REG)` addresses must NOT fold into a `REG_EQUIV (mem ...)` pseudo.
  for (MemCase mc : {MemCase::kVolatile, MemCase::kModifyBase, MemCase::kSpilledBase,
                     MemCase::kNestedMem, MemCase::kTwoRegAddr}) {
    const auto neg = run_case(mc);
    ASSERT_TRUE(neg.ok()) << neg.status();
    bool has_reg_equiv_mem = false;
    for (const std::string& insn : neg->rpo_blocks[0].instructions) {
      if (insn.find("REG_EQUIV (mem") != std::string::npos) {
        has_reg_equiv_mem = true;
      }
    }
    EXPECT_FALSE(has_reg_equiv_mem) << "case=" << static_cast<int>(mc) << "\n"
                                    << neg->FormatSummary();
  }
}

TEST_F(InvertReloadTest, MultiScratchParallelRestoresUnoccupiedScratchWhenLowerOccupiedFree) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2"}};
  auto run_case = [&](bool has_locally_free_lower_occupied, bool add_spilled_gpr_entry,
                      bool clobber_di_over_v1) -> absl::StatusOr<RtlControlFlowGraph> {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 40000;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.max_regno = add_spilled_gpr_entry ? 77 : 76;
    cfg.sideband.reg_renumber[72] = 16;
    cfg.sideband.reg_renumber[73] = 17;
    cfg.sideband.reg_renumber[75] = 18;
    if (has_locally_free_lower_occupied) {
      cfg.sideband.reg_renumber[74] = 3;  // lower occupied GPR `3 v1`, dead before PARALLEL
    }
    if (add_spilled_gpr_entry) {
      cfg.sideband.reg_renumber[76] = -1;  // explicit `-1` spilled GPR entry
    }

    RtlBasicBlock b0;
    b0.id = 0;
    if (has_locally_free_lower_occupied) {
      b0.AddPatternOnly("(set (reg:SI 74) (const_int 7))");
      b0.AddPatternOnly(
          "(set (mem:SI (symbol_ref:SI (\"g_use\"))) (reg:SI 74)) "
          "(expr_list:REG_DEAD (reg:SI 74) (nil))");
    }
    if (add_spilled_gpr_entry) {
      b0.AddPatternOnly("(use (reg:SI 76))");
    }
    // Two-scratch `ffssi2` `PARALLEL` carrying proven spill reg `7 a3` AND an
    // unoccupied scratch clobber `8 t0`, followed by a large-frame `addsi3`
    // constant-operand reload establishing `7 a3` as a proven spill reg.
    b0.AddPatternOnly(
        "(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    if (clobber_di_over_v1) {
      b0.AddPatternOnly(
          "(parallel[ (set (reg:SI 73) (ffs:SI (reg:SI 72))) "
          "(clobber (reg:SI 7 a3)) (clobber (reg:SI 8 t0)) (clobber (reg:DI 2 v0)) ] ) "
          "(expr_list:REG_DEAD (reg:SI 72) (expr_list:REG_UNUSED (reg:SI 7 a3) "
          "(expr_list:REG_UNUSED (reg:SI 8 t0) (expr_list:REG_UNUSED (reg:DI 2 v0) (nil)))))");
    } else {
      b0.AddPatternOnly(
          "(parallel[ (set (reg:SI 73) (ffs:SI (reg:SI 72))) "
          "(clobber (reg:SI 7 a3)) (clobber (reg:SI 8 t0)) ] ) "
          "(expr_list:REG_DEAD (reg:SI 72) (expr_list:REG_UNUSED (reg:SI 7 a3) "
          "(expr_list:REG_UNUSED (reg:SI 8 t0) (nil))))");
    }
    b0.AddPatternOnly("(set (reg:SI 7 a3) (const_int 36000))");
    b0.AddPatternOnly("(set (reg:SI 75) (plus:SI (reg:SI 29 sp) (reg:SI 7 a3)))");
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 73) (reg:SI 75))) "
        "(expr_list:REG_DEAD (reg:SI 73) (expr_list:REG_DEAD (reg:SI 75) (nil)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return InvertReload(cfg, o2_prof);
  };
  auto count_scratch_clobbers = [](const RtlControlFlowGraph& g) {
    int count = 0;
    for (const std::string& insn : g.rpo_blocks[0].instructions) {
      if (insn.find("(ffs:SI") != std::string::npos) {
        size_t pos_s = 0;
        while ((pos_s = insn.find("(clobber (scratch:SI))", pos_s)) != std::string::npos) {
          ++count;
          pos_s += 22;
        }
      }
    }
    return count;
  };

  // Positive: lower occupied GPR `3 v1` is locally free at the `PARALLEL`, so
  // `local_alloc` would have picked `3 v1` instead of `8 t0`; `8 t0` MUST be
  // restored to `(clobber (scratch:SI))` alongside proven spill reg `7 a3`.
  {
    const auto pos = run_case(/*has_locally_free_lower_occupied=*/true,
                              /*add_spilled_gpr_entry=*/false, /*clobber_di_over_v1=*/false);
    ASSERT_TRUE(pos.ok()) << pos.status();
    EXPECT_EQ(count_scratch_clobbers(*pos), 2) << pos->FormatSummary();
  }

  // Negative 1: without a locally-free lower globally-occupied GPR (and with `8 t0`
  // not a proven spill reg), neither scratch clobber is restored via the skip rule.
  {
    const auto neg = run_case(/*has_locally_free_lower_occupied=*/false,
                              /*add_spilled_gpr_entry=*/false, /*clobber_di_over_v1=*/false);
    ASSERT_TRUE(neg.ok()) << neg.status();
    EXPECT_EQ(count_scratch_clobbers(*neg), 0) << neg->FormatSummary();
  }

  // Negative 2: an explicit `reg_renumber[p] = -1` entry in the GPR bank marks
  // `has_spilled_pseudo_in_bank = true`, disabling `allow_reload_skipped_local`
  // so only proven spill reg `7 a3` (not `8 t0`) restores to `(scratch:SI)`.
  {
    const auto neg = run_case(/*has_locally_free_lower_occupied=*/true,
                              /*add_spilled_gpr_entry=*/true, /*clobber_di_over_v1=*/false);
    ASSERT_TRUE(neg.ok()) << neg.status();
    EXPECT_EQ(count_scratch_clobbers(*neg), 1) << neg->FormatSummary();
  }

  // Negative 3: `(clobber (reg:DI 2 v0))` covers word 1 (`3 v1`) in `pat`, so
  // `3 v1` is NOT locally free at the `PARALLEL` and `allow_reload_skipped_local`
  // must stay false.
  {
    const auto neg = run_case(/*has_locally_free_lower_occupied=*/true,
                              /*add_spilled_gpr_entry=*/false, /*clobber_di_over_v1=*/true);
    ASSERT_TRUE(neg.ok()) << neg.status();
    EXPECT_EQ(count_scratch_clobbers(*neg), 0) << neg->FormatSummary();
  }
}

TEST_F(InvertReloadTest, EightByteSpillSlotRequiresExplicitDiMentionAndAvoidsMemSubreg) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2"}};
  auto run_case = [&](bool include_di_use) -> absl::StatusOr<RtlControlFlowGraph> {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.max_regno = 74;

    RtlBasicBlock b0;
    b0.id = 0;
    if (include_di_use) {
      b0.AddPatternOnly("(use (mem:DI (plus:SI (reg:SI 30 $fp) (const_int 16))))");
    }
    // Two adjacent 4-byte `SI` accesses at `16($fp)` and `20($fp)`, with `16($fp)`
    // loaded into a pointer register used as a `MEM` address.
    b0.AddPatternOnly("(set (reg:SI 7 a3) (reg:SI 4 a0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 16))) (reg:SI 7 a3))");
    b0.AddPatternOnly("(set (reg:SI 7 a3) (reg:SI 5 a1))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 20))) (reg:SI 7 a3))");
    b0.AddPatternOnly("(set (reg:SI 7 a3) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 16))))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (reg:SI 7 a3)))");
    b0.AddPatternOnly("(set (reg:SI 7 a3) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 20))))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 7 a3)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return InvertReload(cfg, o2_prof);
  };

  // Positive: without any explicit `DI` mention (`reload1.c:2928-2970`), `16($fp)`
  // and `20($fp)` are NOT falsely merged into a `DI` spilled pseudo or
  // illegitimate `(mem:SI (subreg:SI (reg:DI ...)))` (`mips.h:2284-2353`).
  {
    const auto pos = run_case(/*include_di_use=*/false);
    ASSERT_TRUE(pos.ok()) << pos.status();
    for (const std::string& insn : pos->rpo_blocks[0].instructions) {
      EXPECT_EQ(insn.find("(subreg:SI (reg:DI"), std::string::npos) << pos->FormatSummary();
      EXPECT_EQ(insn.find("(mem:SI (subreg:"), std::string::npos) << pos->FormatSummary();
    }
  }

  // Negative: when an explicit `(use (mem:DI [fp+16]))` is present, the slot IS
  // recognized as a `DI` spill slot, while `ReplaceSpilledReadInExpr` still
  // refuses to produce an illegitimate `(mem:SI (subreg:SI ...))`.
  {
    const auto neg = run_case(/*include_di_use=*/true);
    ASSERT_TRUE(neg.ok()) << neg.status();
    bool has_di_subreg = false;
    for (const std::string& insn : neg->rpo_blocks[0].instructions) {
      if (insn.find("(subreg:SI (reg:DI") != std::string::npos) {
        has_di_subreg = true;
      }
      EXPECT_EQ(insn.find("(mem:SI (subreg:"), std::string::npos) << neg->FormatSummary();
    }
    EXPECT_TRUE(has_di_subreg) << neg->FormatSummary();
  }
}

TEST_F(InvertReloadTest, MultiDefSpillScratchWithRematerializedConstDemotesOnlyWithSpillDef) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2"}};
  auto run_case = [&](bool second_def_is_spill_load) -> absl::StatusOr<RtlControlFlowGraph> {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.max_regno = 76;
    cfg.sideband.reg_renumber[72] = 3;  // multi-block multi-def candidate on `3 v1`
    cfg.sideband.reg_renumber[73] = 16;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 20))) (reg:SI 4 a0)) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b0.AddPatternOnly("(set (reg:SI 72) (const_int -2))");
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (ne:SI (reg:SI 5 a1) (reg:SI 72)) "
        "(label_ref L1) (pc)))");
    b0.successors = {1, 2};
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    if (second_def_is_spill_load) {
      b1.AddPatternOnly("(set (reg:SI 72) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 20))))");
    } else {
      b1.AddPatternOnly("(set (reg:SI 72) (const_int 9))");
    }
    b1.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 5 a1) (reg:SI 72)))");
    b1.successors = {2};
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 73)) (expr_list:REG_DEAD (reg:SI 73) (nil))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    return InvertReload(cfg, o2_prof);
  };

  // Positive: `r72` (`3 v1`) has BOTH a spill-slot load def AND a rematerialized
  // constant def with no `REG_DEAD`, so `DemoteMultiDefOrFallthroughSpillScratchPseudos`
  // demotes `r72` (`3 v1`) and folds both reloads cleanly (`r72` disappears).
  {
    const auto pos = run_case(/*second_def_is_spill_load=*/true);
    ASSERT_TRUE(pos.ok()) << pos.status();
    EXPECT_FALSE(pos->sideband.reg_renumber.contains(72)) << pos->FormatSummary();
  }

  // Negative: when `r72` has ONLY constant defs (zero spill-slot/MD reload defs),
  // `DemoteMultiDefOrFallthroughSpillScratchPseudos` MUST NOT demote `r72`.
  {
    const auto neg = run_case(/*second_def_is_spill_load=*/false);
    ASSERT_TRUE(neg.ok()) << neg.status();
    ASSERT_TRUE(neg->sideband.reg_renumber.contains(72)) << neg->FormatSummary();
    EXPECT_EQ(neg->sideband.reg_renumber.at(72), 3);
  }
}

TEST_F(InvertReloadTest, PreseedProvenSpillRegFromLaterBlockFoldsEarlierConstIntRegEquiv) {
  // Mirrors `reload1.c:171, 2229, 1844-1890, 1917-1929, 5926-5931`: `spill_regs[]`
  // is function-global across all basic blocks, so when a later block `B1`
  // proves `$12 t4` is a spill register via a `REG_DEAD (mem ...)` input
  // reload, `PreseedProvenSpillRegsFromRegEquivReloads` seeds `$12` before
  // RPO folding so an earlier block `B0`'s rematerialized `(set (reg:SI 12 t4)
  // (const_int 100000))` folds into a `REG_EQUIV (const_int 100000)` pseudo
  // (positive). When `$12` is never proven as a spill register in any block,
  // `B0`'s constant load is NOT folded into a `REG_EQUIV` pseudo (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_case = [&](bool prove_t4_in_later_block) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 24;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {31};
    cfg.sideband.reg_renumber[72] = 2;
    cfg.sideband.reg_renumber[73] = 3;
    cfg.sideband.max_regno = 74;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 4 a0)) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    // Earlier block rematerializes `const_int 100000` into `$12 t4` (no `REG_DEAD`).
    b0.AddPatternOnly("(set (reg:SI 12 t4) (const_int 100000))");
    b0.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 5 a1) (reg:SI 12 t4)))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    if (prove_t4_in_later_block) {
      // Later block proves `$12 t4` is a function-global spill register via
      // `REG_DEAD (mem:SI [sp+20])` on its consumer.
      b1.AddPatternOnly("(set (reg:SI 12 t4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
      b1.AddPatternOnly(
          "(set (reg:SI 73) (plus:SI (reg:SI 72) (reg:SI 12 t4))) "
          "(expr_list:REG_DEAD (reg:SI 72) "
          "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (nil)))");
    } else {
      b1.AddPatternOnly(
          "(set (reg:SI 73) (plus:SI (reg:SI 72) (const_int 1))) "
          "(expr_list:REG_DEAD (reg:SI 72) (nil))");
    }
    b1.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 73)) (expr_list:REG_DEAD (reg:SI 73) (nil))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    return InvertReload(cfg, o2_prof);
  };

  // Positive: later-block spill proof on `$12 t4` folds `B0`'s `const_int 100000`
  // into a `REG_EQUIV (const_int 100000)` pseudo.
  {
    const auto pos = run_case(/*prove_t4_in_later_block=*/true);
    ASSERT_TRUE(pos.ok()) << pos.status();
    const std::string s = pos->FormatSummary();
    EXPECT_NE(s.find("REG_EQUIV (const_int 100000)"), std::string::npos) << s;
  }

  // Negative: without any spill proof on `$12 t4`, `B0`'s `const_int 100000` is
  // NOT folded into a `REG_EQUIV` pseudo.
  {
    const auto neg = run_case(/*prove_t4_in_later_block=*/false);
    ASSERT_TRUE(neg.ok()) << neg.status();
    const std::string s = neg->FormatSummary();
    EXPECT_EQ(s.find("REG_EQUIV (const_int 100000)"), std::string::npos) << s;
  }
}

TEST_F(InvertReloadTest, FoldO0DiZeroMemStoreReloadsDeadHardRegPairPositiveAndNegative) {
  const CompilationProfile o0_prof{.optimize_level = 0, .c_flags = {"-O0"}};
  auto run_case = [&](bool keep_pair_live_after_store) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.frame_size_bytes = 96;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.max_regno = 74;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:DI 10 t2) (const_int 0))");
    b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 30 $fp) (const_int 56))) (reg:DI 10 t2))");
    if (!keep_pair_live_after_store) {
      // Reuse `$10/$11` via a fresh definition later in the block; the reload
      // pair is still dead immediately after the store.
      b0.AddPatternOnly("(set (reg:DI 10 t2) (mem:DI (plus:SI (reg:SI 30 $fp) (const_int 56))))");
    }
    b0.AddPatternOnly("(set (reg/i:DI 2 v0) (reg:DI 10 t2))");
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return InvertReload(cfg, o0_prof);
  };

  // Positive: dead `$10/$11` zero-store reload pair folds to direct
  // `(set (mem:DI ...) (const_int 0))` even when `$10/$11` is redefined later.
  {
    const auto pos = run_case(/*keep_pair_live_after_store=*/false);
    ASSERT_TRUE(pos.ok()) << pos.status();
    const std::string s = pos->FormatSummary();
    EXPECT_NE(s.find("(set (mem:DI (plus:SI (reg:SI 30 $fp) (const_int 56))) (const_int 0))"),
              std::string::npos)
        << s;
  }
  // Negative: live `$10/$11` read after the store must NOT fold to `(const_int 0)`.
  {
    const auto neg = run_case(/*keep_pair_live_after_store=*/true);
    ASSERT_TRUE(neg.ok()) << neg.status();
    const std::string s = neg->FormatSummary();
    EXPECT_EQ(s.find("(set (mem:DI (plus:SI (reg:SI 30 $fp) (const_int 56))) (const_int 0))"),
              std::string::npos)
        << s;
  }
}

TEST_F(InvertReloadTest, RestoreTailSpilledHardRegOccupantsRespectsUnreclaimedPass1PhantomOrder) {
  // Mirrors `reload1.c:657-658, 2331-2352, 3499` (`alter_reg` Pass-1 vs Pass-2
  // `spill_hard_reg`): when an unreclaimed trailing Pass-1 phantom gap pseudo
  // `ph > s` occupies the top 8-byte frame bucket (`frame_size_bytes = 32`
  // above slots `[sp+4], [sp+12], [sp+20]`), re-attaching a Pass-1 tail spill
  // candidate `s` onto an unoccupied proven spill register would shift `s` into
  // Pass-2 `spill_hard_reg` AFTER `ph`, permuting frame slot offsets. Without
  // an unreclaimed Pass-1 phantom (`frame_size_bytes = 24`), re-attaching the
  // tail candidate onto the unoccupied spill register preserves exact offsets.
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_case = [&](int frame_size_bytes) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = frame_size_bytes;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.max_regno = 96;

    // Occupy all non-spill GPRs `2..21, 24..25` across B0 -> B1, leaving
    // proven spill regs `s6 (22)` and `s7 (23)` unoccupied in `reg_renumber`.
    std::vector<int> occ_hrs = {2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12,
                                13, 14, 15, 16, 17, 18, 19, 20, 21, 24, 25};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    int next_p = 72;
    for (int hr : occ_hrs) {
      const int p = next_p++;
      cfg.sideband.reg_renumber[p] = hr;
      b0.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (const_int %d))", p, hr));
    }
    // Three Pass-1 spilled slots `[sp+4], [sp+12], [sp+20]` written via spill
    // regs `s6 (22)` and `s7 (23)`.
    b0.AddPatternOnly("(set (reg:SI 22 s6) (plus:SI (reg:SI 72) (const_int 1)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))) (reg:SI 22 s6))");
    b0.AddPatternOnly("(set (reg:SI 23 s7) (plus:SI (reg:SI 73) (const_int 2)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12))) (reg:SI 23 s7))");
    b0.AddPatternOnly("(set (reg:SI 22 s6) (plus:SI (reg:SI 74) (const_int 3)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 22 s6))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    b1.has_label = true;
    b1.AddPatternOnly("(set (reg:SI 22 s6) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))))");
    b1.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 72) (reg:SI 22 s6)))");
    b1.AddPatternOnly("(set (reg:SI 23 s7) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12))))");
    b1.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 72) (reg:SI 23 s7)))");
    b1.AddPatternOnly("(set (reg:SI 22 s6) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    b1.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 72) (reg:SI 22 s6)))");
    for (int p = 73; p < next_p; ++p) {
      b1.AddPatternOnly(absl::StrFormat("(set (reg:SI 72) (plus:SI (reg:SI 72) (reg:SI %d)))", p));
      b1.AddPatternOnly(absl::StrFormat("(set (reg:SI 72) (xor:SI (reg:SI 72) (reg:SI %d)))", p));
    }
    b1.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 72))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    return InvertReload(cfg, o1_prof);
  };

  auto has_reattached_spill_hr = [](const RtlControlFlowGraph& g) {
    for (const auto& [p, hr] : g.sideband.reg_renumber) {
      if (hr == 22 || hr == 23) return true;
    }
    return false;
  };

  // Positive: trailing unreclaimed Pass-1 phantom gap (`frame_size_bytes = 32`
  // above 24 bytes of accessed spill slots) prevents Pass-1 tail re-attachment
  // onto `s6`/`s7`.
  {
    const auto pos = run_case(/*frame_size_bytes=*/32);
    ASSERT_TRUE(pos.ok()) << pos.status();
    EXPECT_FALSE(has_reattached_spill_hr(*pos)) << pos->FormatSummary();
  }
  // Negative control: with exact 24-byte frame (no trailing Pass-1 phantom),
  // tail spill occupants re-attach onto `s6`/`s7`.
  {
    const auto neg = run_case(/*frame_size_bytes=*/24);
    ASSERT_TRUE(neg.ok()) << neg.status();
    EXPECT_TRUE(has_reattached_spill_hr(*neg)) << neg->FormatSummary();
  }
}

TEST_F(InvertReloadTest, DeletedOutputReloadChainFoldsAndInteriorPhantomReclaims) {
  CompilationProfile o1_prof;
  o1_prof.optimize_level = 1;
  o1_prof.c_flags = {"-O1"};

  auto run_chain_case = [&](bool add_reg_dead_on_rmw, bool include_narrow_clobber_phantom) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = include_narrow_clobber_phantom ? 40 : 16;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.max_regno = 82;
    cfg.sideband.reg_renumber[72] = 18;
    cfg.sideband.reg_renumber[73] = 7;
    cfg.sideband.reg_renumber[74] = 2;
    cfg.sideband.reg_renumber[75] = 10;
    cfg.sideband.reg_renumber[76] = 12;
    cfg.sideband.reg_renumber[77] = 14;
    cfg.sideband.reg_renumber[78] = 16;
    cfg.sideband.reg_renumber[79] = 22;
    cfg.sideband.reg_renumber[80] = 24;
    if (include_narrow_clobber_phantom) {
      cfg.sideband.reg_renumber[81] = 8;
    }

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:DI 72) (reg:DI 4 a0))");
    b0.AddPatternOnly("(set (reg:DI 75) (reg:DI 6 a2))");
    b0.AddPatternOnly("(set (reg:SI 73) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 112))))");
    if (include_narrow_clobber_phantom) {
      b0.AddPatternOnly("(set (reg:DI 76) (xor:DI (reg:DI 72) (reg:DI 75)))");
      b0.AddPatternOnly("(set (reg:DI 77) (ior:DI (reg:DI 72) (reg:DI 75)))");
      b0.AddPatternOnly("(set (reg:DI 78) (and:DI (reg:DI 72) (reg:DI 75)))");
      b0.AddPatternOnly("(set (reg:DI 79) (xor:DI (reg:DI 76) (reg:DI 77)))");
      b0.AddPatternOnly("(set (reg:DI 80) (ior:DI (reg:DI 77) (reg:DI 78)))");
      b0.AddPatternOnly(
          "(parallel[ (set (reg:DI 74) (lshiftrt:DI (reg:DI 72) (const_int 3))) "
          "(clobber (reg:SI 81)) ] ) (expr_list:REG_UNUSED (reg:SI 81) (nil))");
      b0.AddPatternOnly(
          "(parallel[ (set (reg:DI 8 t0) (neg:DI (reg:DI 72))) (clobber (reg:SI 2 v0)) ] )");
      b0.AddPatternOnly("(set (mem:DI (reg:SI 29 sp)) (reg:DI 8 t0))");
      b0.AddPatternOnly("(set (reg:DI 20 s4) (not:DI (reg:DI 75)))");
      b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 8))) (reg:DI 20 s4))");
      b0.AddPatternOnly("(set (reg:DI 8 t0) (not:DI (reg:DI 72)))");
      b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:DI 8 t0))");
    } else {
      b0.AddPatternOnly(
          "(parallel[ (set (reg:DI 74) (lshiftrt:DI (reg:DI 72) (const_int 3))) "
          "(clobber (reg:SI 4 a0)) ] )");
    }
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 20 s4) (lshiftrt:DI (reg:DI 72) (reg:SI 73))) "
        "(clobber (reg:SI 4 a0)) ] )");
    if (!include_narrow_clobber_phantom) {
      b0.AddPatternOnly("(set (reg:DI 76) (xor:DI (reg:DI 75) (reg:DI 74)))");
    }
    b0.AddPatternOnly(add_reg_dead_on_rmw
                          ? "(set (reg:DI 20 s4) (ior:DI (reg:DI 20 s4) (reg:DI 74))) "
                            "(expr_list:REG_DEAD (reg:DI 20 s4) (nil))"
                          : "(set (reg:DI 20 s4) (ior:DI (reg:DI 20 s4) (reg:DI 74)))");
    const int chain_off = include_narrow_clobber_phantom ? 32 : 8;
    b0.AddPatternOnly(absl::StrFormat(
        "(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int %d))) (reg:DI 20 s4))", chain_off));
    b0.AddPatternOnly(absl::StrFormat(
        "(set (reg:DI 20 s4) (mem:DI (plus:SI (reg:SI 29 sp) (const_int %d))))", chain_off));
    if (include_narrow_clobber_phantom) {
      b0.AddPatternOnly("(set (reg:DI 76) (xor:DI (reg:DI 76) (reg:DI 20 s4)))");
      b0.AddPatternOnly("(set (reg:DI 8 t0) (mem:DI (reg:SI 29 sp)))");
      b0.AddPatternOnly("(set (reg:DI 77) (xor:DI (reg:DI 77) (reg:DI 8 t0)))");
      b0.AddPatternOnly("(set (reg:DI 8 t0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 8))))");
      b0.AddPatternOnly("(set (reg:DI 78) (xor:DI (reg:DI 78) (reg:DI 8 t0)))");
      b0.AddPatternOnly("(set (reg:DI 8 t0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))))");
      b0.AddPatternOnly("(set (reg:DI 79) (xor:DI (reg:DI 79) (reg:DI 8 t0)))");
      b0.AddPatternOnly("(set (reg:DI 76) (ior:DI (reg:DI 76) (reg:DI 74)))");
      b0.AddPatternOnly("(set (reg:DI 78) (xor:DI (reg:DI 78) (reg:DI 74)))");
      b0.AddPatternOnly("(set (reg:DI 79) (xor:DI (reg:DI 79) (reg:DI 74)))");
      b0.AddPatternOnly("(set (reg:DI 80) (xor:DI (reg:DI 80) (reg:DI 76)))");
      b0.AddPatternOnly("(set (reg:DI 80) (xor:DI (reg:DI 80) (reg:DI 79)))");
      b0.AddPatternOnly("(set (reg:DI 80) (xor:DI (reg:DI 80) (reg:DI 78)))");
      b0.AddPatternOnly("(set (reg/i:DI 2 v0) (xor:DI (reg:DI 80) (reg:DI 77)))");
    } else {
      b0.AddPatternOnly("(set (reg/i:DI 2 v0) (xor:DI (reg:DI 20 s4) (reg:DI 76)))");
    }
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return InvertReload(cfg, o1_prof);
  };

  // Positive 1: without `REG_DEAD s4` on the RMW, `TryFoldDeletedOutputReloadChain`
  // folds both `lshiftrt:DI` and `ior:DI` onto the same spilled `DI` pseudo
  // (leaving zero bare `20 s4` references and matching producer/RMW pseudos).
  {
    const auto res = run_chain_case(/*add_reg_dead_on_rmw=*/false,
                                    /*include_narrow_clobber_phantom=*/false);
    ASSERT_TRUE(res.ok()) << res.status();
    const std::string summary = res->FormatSummary();
    EXPECT_EQ(summary.find("20 s4"), std::string::npos) << summary;
    const auto& insns = res->rpo_blocks[0].instructions;
    int lshift_reg = -1, ior_dst = -1, ior_lhs = -1;
    for (const std::string& insn : insns) {
      const auto parsed = ParsePatternAndNotes(insn);
      ASSERT_TRUE(parsed.ok()) << insn;
      const RtlExpr& p = parsed->pattern;
      if (p.op == RtlOp::kParallel && !p.children.empty() && p.children[0].IsSet() &&
          p.children[0].SetSrc().op == RtlOp::kLshiftrt &&
          p.children[0].SetSrc().children[1].IsReg()) {
        lshift_reg = p.children[0].SetDest().RegNo();
      }
      if (p.IsSet() && p.SetSrc().op == RtlOp::kIor) {
        ior_dst = p.SetDest().RegNo();
        ior_lhs = p.SetSrc().children[0].RegNo();
      }
    }
    EXPECT_GE(lshift_reg, kMipsFirstPseudoRegister) << summary;
    EXPECT_EQ(lshift_reg, ior_dst) << summary;
    EXPECT_EQ(ior_lhs, ior_dst) << summary;
  }
  // Negative control: with `REG_DEAD s4` on the RMW (`reload.c:1718`
  // `find_dummy_reload`), the chain is NOT folded backward onto the same spilled
  // pseudo — `lshiftrt:DI` and `ior:DI` stay on distinct pseudos.
  {
    const auto res = run_chain_case(/*add_reg_dead_on_rmw=*/true,
                                    /*include_narrow_clobber_phantom=*/false);
    ASSERT_TRUE(res.ok()) << res.status();
    const std::string summary = res->FormatSummary();
    const auto& insns = res->rpo_blocks[0].instructions;
    int lshift_reg = -1, ior_dst = -1, ior_lhs = -1;
    for (const std::string& insn : insns) {
      const auto parsed = ParsePatternAndNotes(insn);
      ASSERT_TRUE(parsed.ok()) << insn;
      const RtlExpr& p = parsed->pattern;
      if (p.op == RtlOp::kParallel && !p.children.empty() && p.children[0].IsSet() &&
          p.children[0].SetSrc().op == RtlOp::kLshiftrt &&
          p.children[0].SetSrc().children[1].IsReg()) {
        lshift_reg = p.children[0].SetDest().RegNo();
      }
      if (p.IsSet() && p.SetSrc().op == RtlOp::kIor) {
        ior_dst = p.SetDest().RegNo();
        ior_lhs = p.SetSrc().children[0].RegNo();
      }
    }
    EXPECT_GE(lshift_reg, kMipsFirstPseudoRegister) << summary;
    EXPECT_GE(ior_dst, kMipsFirstPseudoRegister) << summary;
    EXPECT_NE(lshift_reg, ior_dst) << summary;
    EXPECT_EQ(ior_lhs, lshift_reg) << summary;
  }
  // Positive 2: with `SI` clobber pseudo `81` on proven spill reg `8 t0` and an
  // interior phantom gap `[sp+16]` below `DI` spills `[sp+24]`/`[sp+32]`,
  // `ReclaimInteriorSpillSlotPhantomsAfterTailRestore` drops the phantom so
  // only the 4 accessed `DI` spill slots remain in `sideband.spill_slots` and
  // zero unreferenced phantom `reg_n_refs` entries survive.
  {
    const auto res = run_chain_case(/*add_reg_dead_on_rmw=*/false,
                                    /*include_narrow_clobber_phantom=*/true);
    ASSERT_TRUE(res.ok()) << res.status();
    const std::string summary = res->FormatSummary();
    EXPECT_EQ(summary.find("20 s4"), std::string::npos) << summary;
    int unreferenced_refs = 0;
    for (const auto& [p, refs] : res->sideband.reg_n_refs) {
      if (p >= kMipsFirstPseudoRegister && refs > 0 &&
          summary.find(absl::StrFormat(" %d)", p)) == std::string::npos) {
        ++unreferenced_refs;
      }
    }
    EXPECT_EQ(unreferenced_refs, 0) << summary;
  }
  // Negative 2 (`ReclaimInteriorSpillSlotPhantomsAfterTailRestore`): when an
  // interior Pass-1 phantom `ph` (`[sp+16]`) sits below a still-unallocated
  // wider (`DImode`) Pass-1 spilled pseudo `p > ph` (`[sp+24]`, live across a
  // call with all callee-saved GPRs occupied), `ph` must NOT be popped even
  // though a tail `DImode` spill (`[sp+32]`) re-attaches onto `8 t0` alongside
  // `SI` clobber `81`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 40;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.max_regno = 85;
    cfg.sideband.reg_renumber[72] = 16;  // s0:s1
    cfg.sideband.reg_renumber[73] = 18;  // s2:s3
    cfg.sideband.reg_renumber[74] = 20;  // s4:s5
    cfg.sideband.reg_renumber[75] = 22;  // s6:s7
    cfg.sideband.reg_renumber[81] = 8;   // SI clobber on proven spill reg 8 t0

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:DI 72) (reg:DI 4 a0))");
    b0.AddPatternOnly("(set (reg:DI 73) (reg:DI 6 a2))");
    b0.AddPatternOnly("(set (reg:DI 74) (xor:DI (reg:DI 72) (reg:DI 73)))");
    b0.AddPatternOnly("(set (reg:DI 75) (ior:DI (reg:DI 72) (reg:DI 73)))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 2 v0) (lshiftrt:DI (reg:DI 72) (const_int 3))) "
        "(clobber (reg:SI 81)) ] ) (expr_list:REG_UNUSED (reg:SI 81) (nil))");
    b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:DI 2 v0))");
    b0.AddPatternOnly("(set (reg:DI 8 t0) (not:DI (reg:DI 73)))");
    b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:DI 8 t0))");
    // Gap at `[sp+32]` (unaccessed interior Pass-1 phantom `ph`!).
    b0.AddPatternOnly("(set (reg:DI 8 t0) (not:DI (reg:DI 74)))");
    b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:DI 8 t0))");
    b0.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"ext_fn\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly("(set (reg:DI 8 t0) (not:DI (reg:DI 75)))");
    b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:DI 8 t0))");
    b0.AddPatternOnly("(set (reg:DI 8 t0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))))");
    b0.AddPatternOnly("(set (reg:DI 72) (xor:DI (reg:DI 72) (reg:DI 8 t0)))");
    b0.AddPatternOnly("(set (reg:DI 8 t0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))))");
    b0.AddPatternOnly("(set (reg:DI 73) (xor:DI (reg:DI 73) (reg:DI 8 t0)))");
    b0.AddPatternOnly("(set (reg:DI 8 t0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 40))))");
    b0.AddPatternOnly("(set (reg:DI 74) (xor:DI (reg:DI 74) (reg:DI 8 t0)))");
    b0.AddPatternOnly("(set (reg:DI 8 t0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 48))))");
    b0.AddPatternOnly("(set (reg:DI 75) (xor:DI (reg:DI 75) (reg:DI 8 t0)))");
    b0.AddPatternOnly("(set (reg:DI 72) (xor:DI (reg:DI 72) (reg:DI 73)))");
    b0.AddPatternOnly("(set (reg:DI 74) (xor:DI (reg:DI 74) (reg:DI 75)))");
    b0.AddPatternOnly("(set (reg/i:DI 2 v0) (xor:DI (reg:DI 72) (reg:DI 74)))");
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    const auto res = InvertReload(cfg, o1_prof);
    ASSERT_TRUE(res.ok()) << res.status();
    const std::string summary = res->FormatSummary();
    int unreferenced_refs = 0;
    for (const auto& [p, refs] : res->sideband.reg_n_refs) {
      if (p >= kMipsFirstPseudoRegister && refs > 0 &&
          summary.find(absl::StrFormat(" %d)", p)) == std::string::npos) {
        ++unreferenced_refs;
      }
    }
    EXPECT_GE(unreferenced_refs, 1) << summary;
  }
}

TEST_F(InvertReloadTest, NoNoteDeadIncomingArgReloadAndSpilledSingleMdPromotion) {
  CompilationProfile o2_prof;
  o2_prof.optimize_level = 2;
  o2_prof.c_flags = {"-O2", "-mips1"};

  // 1. Positive + negative for `is_dead_no_note_incoming_arg_reload`: bare
  // hard-reg load of incoming stack arg `[sp+64]` with no `REG_NOTES` and no
  // `REG_DEAD` on its consumer folds into a hoisted `REG_EQUIV` pseudo when
  // dead across all exits (`12 t4`), but does NOT fold when loaded into
  // implicit return register `2 v0`.
  auto run_incoming_arg_case = [&](int rel_hr) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 0;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.max_regno = 76;
    cfg.sideband.reg_renumber[72] = 16;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly(absl::StrFormat(
        "(set (reg:SI %d) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))))", rel_hr));
    b0.AddPatternOnly(absl::StrFormat("(set (reg:SI 72) (mem/v:SI (reg:SI %d)))", rel_hr));
    if (rel_hr != 2) {
      b0.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 72))");
    }
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return InvertReload(cfg, o2_prof);
  };
  {
    const auto pos = run_incoming_arg_case(/*rel_hr=*/12);
    ASSERT_TRUE(pos.ok()) << pos.status();
    const std::string s = pos->FormatSummary();
    EXPECT_EQ(s.find("12 t4"), std::string::npos) << s;
    EXPECT_NE(s.find("REG_EQUIV (mem:SI"), std::string::npos) << s;
  }
  {
    const auto neg = run_incoming_arg_case(/*rel_hr=*/2);
    ASSERT_TRUE(neg.ok()) << neg.status();
    const std::string s = neg->FormatSummary();
    EXPECT_NE(s.find("2 v0"), std::string::npos) << s;
  }

  // 2. Positive + negatives for spilled single-MD promotion in
  // `RestoreSpilledSingleMdRegRenumber`: a stack-spilled `mult:SI -> lo` pseudo
  // at the top spill slot promotes to `65 lo` ahead of a longer overlapping GPR
  // `mult:SI`, whereas when a higher-regno unallocated spill OR an unreclaimed
  // Pass-1 phantom (`ph > p`) sits above it (`IsPreSpilledBelowOtherSpilledPseudo`),
  // it stays unallocated.
  auto run_spilled_md_case = [&](bool add_higher_unalloc_spill, int frame_size_bytes) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = frame_size_bytes;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.max_regno = 79;
    cfg.sideband.reg_renumber[72] = 4;
    cfg.sideband.reg_renumber[73] = 5;
    cfg.sideband.reg_renumber[74] = 6;
    cfg.sideband.reg_renumber[75] = 7;
    cfg.sideband.reg_renumber[76] = 8;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
    b0.AddPatternOnly("(set (reg:SI 73) (reg:SI 5 a1))");
    b0.AddPatternOnly("(set (reg:SI 74) (reg:SI 6 a2))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 72) (reg:SI 73))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )");
    b0.AddPatternOnly("(set (reg:SI 17 s1) (reg:SI 65 lo))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))) (reg:SI 17 s1))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 73) (reg:SI 74))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )");
    b0.AddPatternOnly("(set (reg:SI 75) (reg:SI 65 lo))");
    if (add_higher_unalloc_spill) {
      b0.AddPatternOnly("(set (reg:SI 17 s1) (plus:SI (reg:SI 72) (const_int 9)))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12))) (reg:SI 17 s1))");
    }
    b0.AddPatternOnly("(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))))");
    b0.AddPatternOnly("(set (reg:SI 76) (plus:SI (reg:SI 72) (reg:SI 17 s1)))");
    b0.AddPatternOnly("(set (reg:SI 76) (plus:SI (reg:SI 76) (reg:SI 75)))");
    if (add_higher_unalloc_spill) {
      b0.AddPatternOnly("(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12))))");
      b0.AddPatternOnly("(set (reg:SI 76) (plus:SI (reg:SI 76) (reg:SI 17 s1)))");
    }
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 76))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return InvertReload(cfg, o2_prof);
  };
  {
    const auto pos =
        run_spilled_md_case(/*add_higher_unalloc_spill=*/false, /*frame_size_bytes=*/8);
    ASSERT_TRUE(pos.ok()) << pos.status();
    bool found_spilled_lo = false;
    for (const RtlSpillSlotInfo& slot : pos->sideband.spill_slots) {
      const auto rit = pos->sideband.reg_renumber.find(slot.recovered_pseudo_regno);
      if (rit != pos->sideband.reg_renumber.end() && rit->second == 65) {
        found_spilled_lo = true;
      }
    }
    EXPECT_TRUE(found_spilled_lo) << pos->FormatSummary();
  }
  {
    const auto neg =
        run_spilled_md_case(/*add_higher_unalloc_spill=*/true, /*frame_size_bytes=*/16);
    ASSERT_TRUE(neg.ok()) << neg.status();
    ASSERT_GE(neg->sideband.spill_slots.size(), 2u);
    const int first_spill_p = neg->sideband.spill_slots.front().recovered_pseudo_regno;
    const auto rit = neg->sideband.reg_renumber.find(first_spill_p);
    EXPECT_TRUE(rit == neg->sideband.reg_renumber.end() || rit->second != 65)
        << neg->FormatSummary();
  }
  // Negative 2: unreclaimed Pass-1 phantom `ph > p` (`frame_size_bytes == 16`
  // with only `[sp+4]` accessed) must also block `65 lo` promotion.
  {
    const auto neg_ph =
        run_spilled_md_case(/*add_higher_unalloc_spill=*/false, /*frame_size_bytes=*/16);
    ASSERT_TRUE(neg_ph.ok()) << neg_ph.status();
    ASSERT_FALSE(neg_ph->sideband.spill_slots.empty());
    const int first_spill_p = neg_ph->sideband.spill_slots.front().recovered_pseudo_regno;
    const auto rit = neg_ph->sideband.reg_renumber.find(first_spill_p);
    EXPECT_TRUE(rit == neg_ph->sideband.reg_renumber.end() || rit->second != 65)
        << neg_ph->FormatSummary();
  }
}

TEST_F(InvertReloadTest, TailSpillLiveThroughOverlapLoopDepthWeightingAndMultiBlockGprDiReattach) {
  const CompilationProfile o2_prof{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"},
  };

  // 1. `RestoreTailSpilledHardRegOccupants` exact backward CFG live-through
  // overlap + natural-loop depth weighting (`flow.c:434-472`, `reload1.c:3690-3711`).
  // Every GPR `2..25` except proven spill reg `16 s0` is occupied or explicit.
  // Outer pseudo `p_outer` on callee-saved `18 s2` is defined in B0 and read in
  // B3 (live-through loop B1 and B2 without appearing inside them), while
  // multi-block spilled pseudo `s` spans loop B1 (`depth 2`) and B2 (`depth 1`).
  auto run_tail_spill_case = [&](bool outer_live_through, int extra_loop_uses_of_s) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.frame_pointer_needed = false;

    // Map pseudos 80..102 onto GPRs 2..25 excluding spill reg 16 and 18 (`p_outer`).
    int next_p = 80;
    std::vector<int> filler_pseudos;
    for (int hr = 2; hr <= 25; ++hr) {
      if (hr == 16 || hr == 18) continue;
      cfg.sideband.reg_renumber[next_p] = hr;
      filler_pseudos.push_back(next_p);
      ++next_p;
    }
    const int p_outer = next_p++;
    cfg.sideband.reg_renumber[p_outer] = 18;
    cfg.sideband.max_regno = next_p + 2;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    // Initialize `p_outer` (`18 s2`) with 6 total depth-1 refs when live-through
    // (3 in B0 + 3 in B3), or 5 depth-1 refs solely in B0 when not live-through.
    b0.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (reg:SI 4 a0))", p_outer));
    b0.AddPatternOnly(
        absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (const_int 1)))", p_outer, p_outer));
    if (!outer_live_through) {
      b0.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (const_int 2)))",
                                        p_outer, p_outer));
    }
    for (int fp : filler_pseudos) {
      b0.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (reg:SI 5 a1))", fp));
    }
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0, 1};
    b1.successors = {1, 2};
    // Keep all filler pseudos heavily referenced in loop B1 (`depth 2`) so
    // `min_non_spill_rank` is anchored by `p_outer` on `18 s2` (`weight == 6`).
    for (int fp : filler_pseudos) {
      b1.AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (const_int 1)))", fp, fp));
      b1.AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (const_int 2)))", fp, fp));
    }
    // Big-endian `SI` spill slot at `[sp+4]` via proven spill reg `16 s0`:
    // 1 def in B1 (`depth 2`, weight 2) + `extra_loop_uses_of_s` uses in B1
    // (`depth 2`, weight 2 each) + 1 use in B2 (`depth 1`, weight 1).
    b1.AddPatternOnly(absl::StrFormat("(set (reg:SI 16 s0) (plus:SI (reg:SI %d) (const_int 3)))",
                                      filler_pseudos[0]));
    b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))) (reg:SI 16 s0))");
    for (int u = 0; u < extra_loop_uses_of_s; ++u) {
      b1.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))))");
      b1.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI 16 s0)))",
                                        filler_pseudos[1], filler_pseudos[1]));
    }
    b1.AddPatternOnly(
        absl::StrFormat("(set (pc) (if_then_else (ne (reg:SI %d) (const_int 0)) "
                        "(label_ref 1) (pc)))",
                        filler_pseudos[0]));
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {1};
    b2.successors = {3};
    b2.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))))");
    b2.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI 16 s0)))",
                                      filler_pseudos[2], filler_pseudos[2]));
    b2.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b3;
    b3.id = 3;
    b3.has_label = true;
    b3.predecessors = {2};
    if (outer_live_through) {
      b3.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (const_int 2)))",
                                        p_outer, p_outer));
      b3.AddPatternOnly(absl::StrFormat("(set (reg/i:SI 2 v0) (plus:SI (reg:SI %d) (reg:SI %d)))",
                                        p_outer, filler_pseudos[2]));
    } else {
      b3.AddPatternOnly(absl::StrFormat("(set (reg/i:SI 2 v0) (plus:SI (reg:SI %d) (reg:SI %d)))",
                                        filler_pseudos[1], filler_pseudos[2]));
    }
    b3.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b3.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2), std::move(b3)};
    return InvertReload(cfg, o2_prof);
  };

  // Positive: `p_outer` (`18 s2`) is live-through B1/B2 (weight = 6) and `s`
  // has weight `2*1 + 1 = 3 < 6`, so `18 s2` is covered and `s` re-attaches to `16 s0`.
  {
    const auto pos = run_tail_spill_case(/*outer_live_through=*/true, /*extra_loop_uses_of_s=*/0);
    ASSERT_TRUE(pos.ok()) << pos.status();
    ASSERT_FALSE(pos->sideband.spill_slots.empty()) << pos->FormatSummary();
    const int sp = pos->sideband.spill_slots.front().recovered_pseudo_regno;
    const auto rit = pos->sideband.reg_renumber.find(sp);
    ASSERT_NE(rit, pos->sideband.reg_renumber.end()) << pos->FormatSummary();
    EXPECT_EQ(rit->second, 16) << pos->FormatSummary();
  }
  // Negative 1 (live-through absence): `p_outer` dies in B0 -> `18 s2` is
  // uncovered at multi-block `s`, blocking re-attachment to `16 s0`.
  {
    const auto neg_no_lt =
        run_tail_spill_case(/*outer_live_through=*/false, /*extra_loop_uses_of_s=*/0);
    ASSERT_TRUE(neg_no_lt.ok()) << neg_no_lt.status();
    ASSERT_FALSE(neg_no_lt->sideband.spill_slots.empty()) << neg_no_lt->FormatSummary();
    const int sp = neg_no_lt->sideband.spill_slots.front().recovered_pseudo_regno;
    EXPECT_FALSE(neg_no_lt->sideband.reg_renumber.contains(sp)) << neg_no_lt->FormatSummary();
  }
  // Negative 2 (loop-depth weighting): 2 extra uses of `s` in loop B1 (`depth 2`)
  // raise `s`'s weighted refs to `2*3 + 1 = 7 > 6` (whereas unweighted `4 < 6`),
  // so `s` exceeds `min_non_spill_rank` (`18 s2`) and stays unallocated.
  {
    const auto neg_weight =
        run_tail_spill_case(/*outer_live_through=*/true, /*extra_loop_uses_of_s=*/2);
    ASSERT_TRUE(neg_weight.ok()) << neg_weight.status();
    ASSERT_FALSE(neg_weight->sideband.spill_slots.empty()) << neg_weight->FormatSummary();
    const int sp = neg_weight->sideband.spill_slots.front().recovered_pseudo_regno;
    EXPECT_FALSE(neg_weight->sideband.reg_renumber.contains(sp)) << neg_weight->FormatSummary();
  }

  // 2. `RestoreSpilledRegEquivSpillRegOccupants` multi-block GPR `DI` pair
  // re-attachment + dead/folded scratch pseudo skipping (`p_refs == 0`).
  auto run_const_equiv_di_case = [&](bool make_dead_scratch_live) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.frame_pointer_needed = false;

    int next_p = 80;
    std::vector<int> filler_pseudos;
    for (int hr = 2; hr <= 25; ++hr) {
      if (hr == 16 || hr == 17) continue;
      cfg.sideband.reg_renumber[next_p] = hr;
      filler_pseudos.push_back(next_p);
      ++next_p;
    }
    const int p_dead_scratch = next_p++;
    cfg.sideband.reg_renumber[p_dead_scratch] = 16;
    const int p_const_di = next_p++;
    cfg.sideband.max_regno = next_p + 2;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    for (int fp : filler_pseudos) {
      b0.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (reg:SI 4 a0))", fp));
    }
    if (make_dead_scratch_live) {
      b0.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI 4 a0) (const_int 5)))",
                                        p_dead_scratch));
      b0.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI %d)))",
                                        filler_pseudos[0], filler_pseudos[0], p_dead_scratch));
    }
    b0.AddPatternOnly(absl::StrFormat(
        "(set (reg:DI %d) (const_int 1)) (expr_list:REG_EQUIV (const_int 1) (nil))", p_const_di));
    b0.AddPatternOnly("(set (reg:DI 16 s0) (reg:DI 4 a0))");
    b0.AddPatternOnly("(set (mem:DI (reg:SI 29 sp)) (reg:DI 16 s0))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0, 1};
    b1.successors = {1, 2};
    // Heavily reference all filler pseudos (`depth 2`) so `min_non_spill_rank`
    // is high (`>= 9`), and heavily reference spilled `DI` `[sp+0]` (`>= 16`)
    // so `RestoreTailSpilledHardRegOccupants` leaves `16:17` open for
    // `p_const_di` (weight `1 + 2 = 3`).
    for (int fp : filler_pseudos) {
      b1.AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (const_int 1)))", fp, fp));
      b1.AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (const_int 2)))", fp, fp));
    }
    for (int k = 0; k < 4; ++k) {
      b1.AddPatternOnly("(set (reg:DI 16 s0) (mem:DI (reg:SI 29 sp)))");
      b1.AddPatternOnly("(set (reg:DI 16 s0) (plus:DI (reg:DI 16 s0) (const_int 1)))");
      b1.AddPatternOnly("(set (mem:DI (reg:SI 29 sp)) (reg:DI 16 s0))");
    }
    b1.AddPatternOnly(
        absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (subreg:SI (reg:DI %d) 1)))",
                        filler_pseudos[0], filler_pseudos[0], p_const_di));
    b1.AddPatternOnly(
        absl::StrFormat("(set (pc) (if_then_else (ne (reg:SI %d) (const_int 0)) "
                        "(label_ref 1) (pc)))",
                        filler_pseudos[0]));
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {1};
    b2.AddPatternOnly("(set (reg:DI 16 s0) (mem:DI (reg:SI 29 sp)))");
    b2.AddPatternOnly("(set (reg/i:DI 2 v0) (plus:DI (reg:DI 16 s0) (const_int 1)))");
    b2.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b2.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    return std::make_pair(p_const_di, InvertReload(cfg, o2_prof));
  };

  // Positive: dead/folded scratch `p_dead_scratch` on `16 s0` (`p_refs == 0`)
  // does not block occupancy, so multi-block GPR `DI` `p_const_di` re-attaches
  // to even-aligned spill pair `16 s0:17 s1`.
  {
    const auto [p_const_di, pos] = run_const_equiv_di_case(/*make_dead_scratch_live=*/false);
    ASSERT_TRUE(pos.ok()) << pos.status();
    const auto rit = pos->sideband.reg_renumber.find(p_const_di);
    ASSERT_NE(rit, pos->sideband.reg_renumber.end()) << pos->FormatSummary();
    EXPECT_EQ(rit->second, 16) << pos->FormatSummary();
  }
  // Negative: when `p_dead_scratch` is live on `16 s0` (`p_refs > 0`), `16 s0`
  // is occupied and `p_const_di` is NOT re-attached.
  {
    const auto [p_const_di, neg] = run_const_equiv_di_case(/*make_dead_scratch_live=*/true);
    ASSERT_TRUE(neg.ok()) << neg.status();
    EXPECT_FALSE(neg->sideband.reg_renumber.contains(p_const_di)) << neg->FormatSummary();
  }
}

TEST_F(InvertReloadTest, CanonicalizeReattachedPseudoClampsHiAndPreservesMonotonicity) {
  const CompilationProfile o2_prof{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"},
  };

  // Mirrors `reload1.c:657-658, 2309, 3499`:
  // 1. An earlier re-attached pseudo `rp` (`p_const_di = 103`, appearing in B0
  //    ahead of a higher pre-existing allocated pseudo `p_hi = 150` in B0/B1)
  //    must clamp `hi = std::min(hi, alloc_first_order[j])` so `rp` is never
  //    remapped upward into a gap above `rp` (`104..149`).
  // 2. Two re-attached tail-spilled pseudos `rp1 < rp2` where `rp1` appears in
  //    B0 ahead of `p_arg1 = 73` (no gap in `[76, 73)`) and `rp2` appears in B1
  //    after `p_arg2 = 76` (with a free gap `77`) preserve `rp1 < rp2`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.frame_pointer_needed = false;

    int next_p = 80;
    std::vector<int> filler_pseudos;
    for (int hr = 2; hr <= 25; ++hr) {
      if (hr == 16 || hr == 17) continue;
      // Put the last filler at a much higher regno `150` while leaving gaps
      // `104..149` above `p_const_di = 103`.
      const int p_num = (hr == 25) ? 150 : next_p++;
      cfg.sideband.reg_renumber[p_num] = hr;
      filler_pseudos.push_back(p_num);
    }
    const int p_const_di = 103;
    cfg.sideband.max_regno = 152;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    // `p_const_di` (`103`) appears BEFORE `p_hi = 150` in `alloc_first_order`,
    // and after `80..100` (so `lo = 100`, `alloc_first_order[j] = 150 > 103`).
    // Occupy `101, 102`? Even simpler: fill `80..102` so `lo = 102` and NO
    // downward gap exists in `[103, 103)`, while `104..149` are free above `103`!
    for (size_t idx = 0; idx + 1 < filler_pseudos.size(); ++idx) {
      b0.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (reg:SI 4 a0))", filler_pseudos[idx]));
    }
    // Use `101` and `102` as pre-existing allocated pseudos mapped onto `$18`
    // (non-overlapping in B0) so `lo = 102` right before `p_const_di = 103`.
    cfg.sideband.reg_renumber[101] = 18;
    cfg.sideband.reg_renumber[102] = 18;
    b0.AddPatternOnly("(set (reg:SI 101) (reg:SI 4 a0))");
    b0.AddPatternOnly("(set (reg:SI 102) (plus:SI (reg:SI 101) (const_int 1)))");
    b0.AddPatternOnly(absl::StrFormat(
        "(set (reg:DI %d) (const_int 1)) (expr_list:REG_EQUIV (const_int 1) (nil))", p_const_di));
    b0.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (reg:SI 4 a0))", filler_pseudos.back()));
    b0.AddPatternOnly("(set (reg:DI 16 s0) (reg:DI 4 a0))");
    b0.AddPatternOnly("(set (mem:DI (reg:SI 29 sp)) (reg:DI 16 s0))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0, 1};
    b1.successors = {1, 2};
    for (int fp : filler_pseudos) {
      b1.AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (const_int 1)))", fp, fp));
      b1.AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (const_int 2)))", fp, fp));
    }
    for (int k = 0; k < 4; ++k) {
      b1.AddPatternOnly("(set (reg:DI 16 s0) (mem:DI (reg:SI 29 sp)))");
      b1.AddPatternOnly("(set (reg:DI 16 s0) (plus:DI (reg:DI 16 s0) (const_int 1)))");
      b1.AddPatternOnly("(set (mem:DI (reg:SI 29 sp)) (reg:DI 16 s0))");
    }
    b1.AddPatternOnly(
        absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (subreg:SI (reg:DI %d) 1)))",
                        filler_pseudos[0], filler_pseudos[0], p_const_di));
    b1.AddPatternOnly(
        absl::StrFormat("(set (pc) (if_then_else (ne (reg:SI %d) (const_int 0)) "
                        "(label_ref 1) (pc)))",
                        filler_pseudos[0]));
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {1};
    b2.AddPatternOnly("(set (reg:DI 16 s0) (mem:DI (reg:SI 29 sp)))");
    b2.AddPatternOnly("(set (reg/i:DI 2 v0) (plus:DI (reg:DI 16 s0) (const_int 1)))");
    b2.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b2.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    const auto res = InvertReload(cfg, o2_prof);
    ASSERT_TRUE(res.ok()) << res.status();
    // Without `hi = std::min(hi, alloc_first_order[j])`, `103` would remap
    // upward to `104`; with the clamp, `103` stays at `103` on `16 s0`.
    const auto rit = res->sideband.reg_renumber.find(p_const_di);
    ASSERT_NE(rit, res->sideband.reg_renumber.end()) << res->FormatSummary();
    EXPECT_EQ(rit->second, 16) << res->FormatSummary();
    EXPECT_FALSE(res->sideband.reg_renumber.contains(104)) << res->FormatSummary();
  }
}

TEST_F(InvertReloadTest, RestoreSpilledSingleMdRegRenumberPreservesProvenSpillGprOccupant) {
  // Mirrors `reload1.c:3445-3508` (`spill_hard_reg`): when a reconstructed
  // spilled `mult:SI -> lo` pseudo has already been re-attached onto a
  // `proven_spill_regs` GPR (here `$16 s0`), `RestoreSpilledSingleMdRegRenumber`
  // MUST leave it on that spill GPR instead of promoting it onto `65 lo`
  // (positive). When no tail-spill re-attachment puts it on `$16 s0` and it
  // stays unallocated (`-1`), it still promotes to `65 lo` (negative control).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"}};

  // Positive: tail-spilled `mult:SI -> lo` pseudo at `[sp+12]` re-attaches onto
  // proven spill GPR `$16 s0` (all other allocatable GPRs occupied across `b0`
  // and `b1`), and `RestoreSpilledSingleMdRegRenumber` preserves `16` (not `65`).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 24;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.frame_pointer_needed = false;

    int next_p = 80;
    std::vector<int> fillers;
    for (int hr = 2; hr <= 25; ++hr) {
      if (hr == 8 || hr == 16) continue;
      cfg.sideband.reg_renumber[next_p] = hr;
      fillers.push_back(next_p++);
    }
    cfg.sideband.reg_renumber[next_p] = 30;
    fillers.push_back(next_p++);
    cfg.sideband.max_regno = next_p + 2;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    for (int fp : fillers) {
      b0.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (reg:SI 4 a0))", fp));
    }
    // Two proven spill GPRs (`$8 t0` via `[sp+12]` and `$16 s0` via `[sp+20]`),
    // with `[sp+20]` above `[sp+12]` so pass-1 `spilled_only` skips `[sp+12]`,
    // then `RestoreTailSpilledHardRegOccupants` re-attaches BOTH tail slots
    // onto `{8, 16}` so pass-2 `RestoreSpilledSingleMdRegRenumber` sees `[sp+12]`
    // already on a `proven_spill_regs` GPR and preserves it (not `65 lo`).
    b0.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 4 a0) (const_int 9)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 16 s0))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0, 1};
    b1.successors = {1, 2};
    for (int fp : fillers) {
      for (int j = 0; j < 4; ++j) {
        b1.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (const_int %d)))",
                                          fp, fp, j + 1));
      }
    }
    b1.AddPatternOnly(
        absl::StrFormat("(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI %d) (reg:SI %d))) "
                        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )",
                        fillers[0], fillers[1]));
    b1.AddPatternOnly("(set (reg:SI 8 t0) (reg:SI 65 lo))");
    b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12))) (reg:SI 8 t0))");
    b1.AddPatternOnly(
        absl::StrFormat("(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI %d) (reg:SI %d))) "
                        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )",
                        fillers[1], fillers[2]));
    b1.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (reg:SI 65 lo))", fillers[3]));
    b1.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12))))");
    b1.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI 8 t0)))",
                                      fillers[4], fillers[4]));
    b1.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    b1.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (const_int 1)))");
    b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 16 s0))");
    b1.AddPatternOnly(absl::StrFormat(
        "(set (pc) (if_then_else (ne (reg:SI %d) (const_int 0)) (label_ref 1) (pc)))", fillers[0]));
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {1};
    b2.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    b2.AddPatternOnly(
        absl::StrFormat("(set (reg/i:SI 2 v0) (plus:SI (reg:SI %d) (reg:SI 16 s0)))", fillers[4]));
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    const auto pos = InvertReload(cfg, o2_prof);
    ASSERT_TRUE(pos.ok()) << pos.status();
    int md_slot_p = -1;
    for (const std::string& insn_str : pos->rpo_blocks[1].instructions) {
      const auto pn = ParsePatternAndNotes(insn_str);
      if (pn.ok() && pn->pattern.op == RtlOp::kParallel && !pn->pattern.children.empty() &&
          pn->pattern.children[0].IsSet() && pn->pattern.children[0].SetDest().IsReg() &&
          pn->pattern.children[0].SetSrc().op == RtlOp::kMult &&
          pn->pattern.children[0].SetSrc().ContainsReg(fillers[0])) {
        md_slot_p = pn->pattern.children[0].SetDest().RegNo();
        break;
      }
    }
    ASSERT_GE(md_slot_p, 72) << pos->FormatSummary();
    const auto rit = pos->sideband.reg_renumber.find(md_slot_p);
    ASSERT_NE(rit, pos->sideband.reg_renumber.end()) << pos->FormatSummary();
    EXPECT_TRUE(rit->second == 8 || rit->second == 16) << "got=" << rit->second << "\n"
                                                       << pos->FormatSummary();
  }

  // Negative control: unattached spilled `mult:SI -> lo` pseudo at the top
  // spill slot still promotes to `65 lo`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.max_regno = 79;
    cfg.sideband.reg_renumber[72] = 4;
    cfg.sideband.reg_renumber[73] = 5;
    cfg.sideband.reg_renumber[74] = 6;
    cfg.sideband.reg_renumber[75] = 7;
    cfg.sideband.reg_renumber[76] = 8;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
    b0.AddPatternOnly("(set (reg:SI 73) (reg:SI 5 a1))");
    b0.AddPatternOnly("(set (reg:SI 74) (reg:SI 6 a2))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 72) (reg:SI 73))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 65 lo))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))) (reg:SI 16 s0))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 73) (reg:SI 74))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )");
    b0.AddPatternOnly("(set (reg:SI 75) (reg:SI 65 lo))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))))");
    b0.AddPatternOnly("(set (reg:SI 76) (plus:SI (reg:SI 72) (reg:SI 16 s0)))");
    b0.AddPatternOnly("(set (reg:SI 76) (plus:SI (reg:SI 76) (reg:SI 75)))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 76))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    const auto neg = InvertReload(cfg, o2_prof);
    ASSERT_TRUE(neg.ok()) << neg.status();
    ASSERT_FALSE(neg->sideband.spill_slots.empty()) << neg->FormatSummary();
    const int p = neg->sideband.spill_slots.front().recovered_pseudo_regno;
    const auto rit = neg->sideband.reg_renumber.find(p);
    ASSERT_NE(rit, neg->sideband.reg_renumber.end()) << neg->FormatSummary();
    EXPECT_EQ(rit->second, 65) << neg->FormatSummary();
  }
}

TEST_F(InvertReloadTest, TailSpillEvenPairSkipsOddLowerUseRegAndInteriorClobberKeepsFullBankHr) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips1"}, {}};
  const CompilationProfile o1_prof{1, {"-O1", "-mips1"}, {}};

  // Part 1 (`reload1.c:1616-1742`): a 2-word `DImode` tail spill on `$s2:$s3`
  // (`18..19`, 4 uses) compares against `min_even_pair`, skipping a lower-use
  // odd non-spill register (`$t3 = 11`, 2 uses), but still stays unattached
  // when an even non-spill pair (`$s4:$s5 = 20..21`) has fewer uses (2 < 4).
  auto run_even_pair_case = [&](int low_use_hr) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    int next_p = 72;
    std::vector<std::pair<int, int>> fillers;  // (pseudo, hr)
    for (int hr = 2; hr <= 25; ++hr) {
      if (hr == 2 || hr == 4 || hr == 18 || hr == 19) continue;
      cfg.sideband.reg_renumber[next_p] = hr;
      fillers.emplace_back(next_p++, hr);
    }
    cfg.sideband.max_regno = next_p + 2;

    RtlBasicBlock b0;
    b0.id = 0;
    for (const auto& [fp, hr] : fillers) {
      b0.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (reg:SI 4 a0))", fp));
    }
    b0.AddPatternOnly("(set (reg:DI 18 s2) (plus:DI (reg:DI 4 a0) (const_int 7)))");
    b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:DI 18 s2))");
    for (int u = 0; u < 3; ++u) {
      b0.AddPatternOnly("(set (reg:DI 18 s2) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))))");
      b0.AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (subreg:SI (reg:DI 18 s2) 1)))",
                          fillers[0].first, fillers[0].first));
    }
    for (const auto& [fp, hr] : fillers) {
      const int extra = (hr == low_use_hr) ? 0 : 4;
      for (int j = 0; j < extra; ++j) {
        b0.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (const_int %d)))",
                                          fp, fp, j + 1));
      }
    }
    int acc = fillers[0].first;
    for (size_t fi = 1; fi < fillers.size(); ++fi) {
      b0.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI %d)))", acc,
                                        acc, fillers[fi].first));
    }
    b0.AddPatternOnly(absl::StrFormat("(set (reg/i:SI 2 v0) (reg:SI %d))", acc));
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return InvertReload(cfg, o2_prof);
  };

  {
    const auto pos = run_even_pair_case(/*low_use_hr=*/11);
    ASSERT_TRUE(pos.ok()) << pos.status();
    ASSERT_EQ(pos->sideband.spill_slots.size(), 1u) << pos->FormatSummary();
    const int p = pos->sideband.spill_slots[0].recovered_pseudo_regno;
    const auto rit = pos->sideband.reg_renumber.find(p);
    ASSERT_NE(rit, pos->sideband.reg_renumber.end()) << pos->FormatSummary();
    EXPECT_EQ(rit->second, 18) << pos->FormatSummary();
  }
  {
    const auto neg = run_even_pair_case(/*low_use_hr=*/20);
    ASSERT_TRUE(neg.ok()) << neg.status();
    ASSERT_EQ(neg->sideband.spill_slots.size(), 1u) << neg->FormatSummary();
    const int p = neg->sideband.spill_slots[0].recovered_pseudo_regno;
    EXPECT_FALSE(neg->sideband.reg_renumber.contains(p)) << neg->FormatSummary();
  }

  // Part 2 (`reload1.c:2362-2376, 3493-3500`): an interior narrow `PARALLEL`
  // `(clobber (reg:SI 8 t0))` keeps `reg_renumber[p_clob] == 8` when the GR
  // bank has no free non-spill register, and erases `reg_renumber[p_clob]`
  // when a free non-spill GR exists.
  auto run_interior_clobber_case = [&](bool fill_all_non_spill) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 16;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    int next_p = 72;
    std::vector<int> fillers;
    for (int hr = 2; hr <= 25; ++hr) {
      if (hr == 2 || hr == 4 || hr == 8 || hr == 9) continue;
      if (!fill_all_non_spill && hr == 10) continue;
      cfg.sideband.reg_renumber[next_p] = hr;
      fillers.push_back(next_p++);
    }
    cfg.sideband.max_regno = next_p + 2;

    RtlBasicBlock b0;
    b0.id = 0;
    for (int fp : fillers) {
      b0.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (reg:SI 4 a0))", fp));
    }
    // 8B spill slot at `[sp+24]` leaves an interior 4B gap at `[sp+16..23]`
    // (`trailing_phantom_count == 0`, 1 interior phantom) for the `PARALLEL`
    // `(clobber (reg:SI 8 t0))`.
    b0.AddPatternOnly("(set (reg:DI 8 t0) (plus:DI (reg:DI 4 a0) (const_int 11)))");
    b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:DI 8 t0))");
    b0.AddPatternOnly(
        absl::StrFormat("(parallel[ (set (reg:SI %d) (plus:SI (reg:SI %d) (const_int 1))) "
                        "(clobber (reg:SI 8 t0)) ] ) (expr_list:REG_UNUSED (reg:SI 8 t0) (nil))",
                        fillers[0], fillers[0]));
    b0.AddPatternOnly("(set (reg:DI 8 t0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))))");
    b0.AddPatternOnly(
        absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (subreg:SI (reg:DI 8 t0) 1)))",
                        fillers[0], fillers[0]));
    for (int fp : fillers) {
      for (int j = 0; j < 4; ++j) {
        b0.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (const_int %d)))",
                                          fp, fp, j + 1));
      }
    }
    int acc = fillers[0];
    for (size_t fi = 1; fi < fillers.size(); ++fi) {
      b0.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI %d)))", acc,
                                        acc, fillers[fi]));
    }
    b0.AddPatternOnly(absl::StrFormat("(set (reg/i:SI 2 v0) (reg:SI %d))", acc));
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return InvertReload(cfg, o1_prof);
  };

  auto find_clobber_pseudo = [](const RtlControlFlowGraph& out) -> int {
    for (const std::string& insn : out.rpo_blocks[0].instructions) {
      auto pn = ParsePatternAndNotes(insn);
      if (!pn.ok() || !pn->pattern.IsParallel()) continue;
      for (const RtlExpr& ch : pn->pattern.children) {
        if (ch.op == RtlOp::kClobber && ch.children.size() == 1 && ch.children[0].IsPseudoReg()) {
          return ch.children[0].RegNo();
        }
      }
    }
    return -1;
  };

  {
    const auto pos = run_interior_clobber_case(/*fill_all_non_spill=*/true);
    ASSERT_TRUE(pos.ok()) << pos.status();
    const int p_clob = find_clobber_pseudo(*pos);
    ASSERT_GE(p_clob, 72) << pos->FormatSummary();
    const auto rit = pos->sideband.reg_renumber.find(p_clob);
    ASSERT_NE(rit, pos->sideband.reg_renumber.end()) << pos->FormatSummary();
    EXPECT_EQ(rit->second, 8) << pos->FormatSummary();
  }
  {
    const auto neg = run_interior_clobber_case(/*fill_all_non_spill=*/false);
    ASSERT_TRUE(neg.ok()) << neg.status();
    const int p_clob = find_clobber_pseudo(*neg);
    ASSERT_GE(p_clob, 72) << neg->FormatSummary();
    EXPECT_FALSE(neg->sideband.reg_renumber.contains(p_clob)) << neg->FormatSummary();
  }

  // Part 3 (`-mfp32`, `bank_step == 2`): on `!fp64`, only even FPRs
  // (`32, 34, ..., 62`) are allocatable, so odd FPRs (`33, 35, ...`) must NOT
  // look like free non-spill registers when checking `has_free_non_spill_in_bank`.
  const CompilationProfile o1_mfp32{1, {"-O1", "-mips1", "-mfp32"}, {}};
  auto run_mfp32_fpr_clobber_case = [&](bool fill_all_even_fprs) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 16;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    int next_p = 72;
    std::vector<int> fillers;
    for (int hr = 32; hr <= 62; hr += 2) {
      if (hr == 32 || hr == 40) continue;
      if (!fill_all_even_fprs && hr == 42) continue;
      cfg.sideband.reg_renumber[next_p] = hr;
      fillers.push_back(next_p++);
    }
    cfg.sideband.max_regno = next_p + 2;

    RtlBasicBlock b0;
    b0.id = 0;
    for (int fp : fillers) {
      b0.AddPatternOnly(absl::StrFormat("(set (reg:SF %d) (reg:SF 44 $f12))", fp));
    }
    // 8B `DFmode` spill at `[sp+24]` on `$f8/$f9 (40..41)` leaves an 8B
    // interior gap `[sp+16..23]` (`trailing_phantom_count == 0`).
    b0.AddPatternOnly("(set (reg:DF 40 $f8) (plus:DF (reg:DF 44 $f12) (reg:DF 46 $f14)))");
    b0.AddPatternOnly("(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:DF 40 $f8))");
    b0.AddPatternOnly(
        absl::StrFormat("(parallel[ (set (reg:SF %d) (plus:SF (reg:SF %d) (reg:SF %d))) "
                        "(clobber (reg:SF 40 $f8)) ] ) (expr_list:REG_UNUSED (reg:SF 40 $f8) "
                        "(nil))",
                        fillers[0], fillers[0], fillers[1]));
    b0.AddPatternOnly("(set (reg:DF 40 $f8) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24))))");
    b0.AddPatternOnly(
        absl::StrFormat("(set (reg:SF %d) (plus:SF (reg:SF %d) (subreg:SF (reg:DF 40 $f8) 0)))",
                        fillers[0], fillers[0]));
    for (int fp : fillers) {
      for (int j = 0; j < 4; ++j) {
        b0.AddPatternOnly(absl::StrFormat("(set (reg:SF %d) (plus:SF (reg:SF %d) (reg:SF %d)))", fp,
                                          fp, fillers[0]));
      }
    }
    int acc = fillers[0];
    for (size_t fi = 1; fi < fillers.size(); ++fi) {
      b0.AddPatternOnly(absl::StrFormat("(set (reg:SF %d) (plus:SF (reg:SF %d) (reg:SF %d)))", acc,
                                        acc, fillers[fi]));
    }
    b0.AddPatternOnly(absl::StrFormat("(set (reg/i:SF 32 $f0) (reg:SF %d))", acc));
    b0.AddPatternOnly("(use (reg/i:SF 32 $f0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return InvertReload(cfg, o1_mfp32);
  };

  {
    const auto pos = run_mfp32_fpr_clobber_case(/*fill_all_even_fprs=*/true);
    ASSERT_TRUE(pos.ok()) << pos.status();
    const int p_clob = find_clobber_pseudo(*pos);
    ASSERT_GE(p_clob, 72) << pos->FormatSummary();
    const auto rit = pos->sideband.reg_renumber.find(p_clob);
    ASSERT_NE(rit, pos->sideband.reg_renumber.end()) << pos->FormatSummary();
    EXPECT_EQ(rit->second, 40) << pos->FormatSummary();
  }
  {
    const auto neg = run_mfp32_fpr_clobber_case(/*fill_all_even_fprs=*/false);
    ASSERT_TRUE(neg.ok()) << neg.status();
    const int p_clob = find_clobber_pseudo(*neg);
    ASSERT_GE(p_clob, 72) << neg->FormatSummary();
    EXPECT_FALSE(neg->sideband.reg_renumber.contains(p_clob)) << neg->FormatSummary();
  }
}

TEST_F(InvertReloadTest, CanonicalizeReattachedAllocatedPseudoRegnosSkipsPass1UnallocatedSpills) {
  // Mirrors `reload1.c:657-658, 3470-3508`: Pass 1 calls `alter_reg(i, -1)`
  // for all unallocated spilled pseudos before Pass 2 (`spill_hard_reg`) spills
  // allocated pseudos. Thus an earlier Pass-1 unallocated spilled pseudo at `75`
  // must NOT block a Pass-2 re-attached allocated pseudo from moving into unused
  // gap `73` (positive), whereas an earlier Pass-2 allocated spilled pseudo at
  // `75` MUST still enforce ascending Pass-2 monotonicity (negative).
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2"}};

  auto run_case = [&](bool earlier_spill_is_pass1_unallocated) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 16;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_fpr_regnos = {52, 54, 56, 58, 60, 62};
    // Pre-existing `76` on `$f6 (38)`, unused gap `77` (`>= kFirstPseudoRegister + 4`),
    // pre-existing `78` on `$f8 (40)`, and remaining even FPRs `$f10..$f30` occupied.
    cfg.sideband.reg_renumber[76] = 38;  // `$f6`
    cfg.sideband.reg_renumber[78] = 40;  // `$f8`
    std::vector<int> occ_fprs = {78};
    int pid = 79;
    for (int f = 42; f <= 62; f += 2) {
      cfg.sideband.reg_renumber[pid] = f;
      occ_fprs.push_back(pid++);
    }
    if (earlier_spill_is_pass1_unallocated) {
      // Occupy `$f4 (36)` so `[sp+0]` has NO free spill reg to re-attach (stays Pass-1 unalloc).
      cfg.sideband.reg_renumber[pid] = 36;
      occ_fprs.push_back(pid++);
    }
    cfg.sideband.max_regno = pid;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:DF 76) (mem:DF (reg:SI 4 a0)))");
    // Spill slot 1 (`[sp+8]`): born strictly between `76` and `78` (unused gap `77`!).
    b0.AddPatternOnly("(set (reg:DF 34 $f2) (mem:DF (plus:SI (reg:SI 4 a0) (const_int 16))))");
    b0.AddPatternOnly(
        "(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 8))) (reg:DF 34 $f2)) "
        "(expr_list:REG_DEAD (reg:DF 34 $f2) (nil))");
    for (size_t k = 0; k < occ_fprs.size(); ++k) {
      b0.AddPatternOnly("(set (reg:DF " + std::to_string(occ_fprs[k]) +
                        ") (mem:DF (plus:SI (reg:SI 4 a0) (const_int " +
                        std::to_string(24 + static_cast<int>(k) * 8) + "))))");
    }
    // Spill slot 0 (`[sp+0]`): born AFTER all `occ_fprs` (no unused gap > 78!).
    // Uses `$f4 (36)`: in positive mode `$f4 (36)` is already occupied by an
    // existing pseudo in `occ_fprs`, so `[sp+0]` stays Pass-1 unallocated and
    // does NOT block `[sp+8]` (`$f2`) from moving into gap `77`. In negative
    // mode `$f4 (36)` is unoccupied, so `[sp+0]` re-attaches as Pass-2
    // allocated on `$f4 (36)` at regno `>= 90`, blocking `[sp+8]` from `77`.
    const std::string slot0_reg = "(reg:DF 36 $f4)";
    b0.AddPatternOnly("(set " + slot0_reg + " (mem:DF (plus:SI (reg:SI 4 a0) (const_int 8))))");
    b0.AddPatternOnly("(set (mem:DF (reg:SI 29 sp)) " + slot0_reg + ") (expr_list:REG_DEAD " +
                      slot0_reg + " (nil))");
    b0.AddPatternOnly(
        "(set (reg:DF 34 $f2) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 8)))) "
        "(expr_list:REG_DEAD (mem:DF (plus:SI (reg:SI 29 sp) (const_int 8))) (nil))");
    b0.AddPatternOnly(
        "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 76) (reg:DF 34 $f2))) "
        "(expr_list:REG_DEAD (reg:DF 76) (expr_list:REG_DEAD (reg:DF 34 $f2) (nil)))");
    b0.AddPatternOnly(
        "(set " + slot0_reg +
        " (mem:DF (reg:SI 29 sp))) (expr_list:REG_DEAD (mem:DF (reg:SI 29 sp)) (nil))");
    b0.AddPatternOnly("(set (reg/i:DF 32 $f0) (plus:DF (reg/i:DF 32 $f0) " + slot0_reg +
                      ")) (expr_list:REG_DEAD " + slot0_reg + " (nil))");
    for (int op : occ_fprs) {
      b0.AddPatternOnly("(set (reg/i:DF 32 $f0) (plus:DF (reg/i:DF 32 $f0) (reg:DF " +
                        std::to_string(op) + "))) (expr_list:REG_DEAD (reg:DF " +
                        std::to_string(op) + ") (nil))");
    }
    b0.AddPatternOnly("(use (reg/i:DF 32 $f0))");
    cfg.rpo_blocks = {std::move(b0)};
    return InvertReload(cfg, o2_prof);
  };

  // Positive: Pass-1 unallocated `[sp+0]` does not block Pass-2 `[sp+8]` (`$f2`) from gap `77`.
  {
    const auto pos = run_case(/*earlier_spill_is_pass1_unallocated=*/true);
    ASSERT_TRUE(pos.ok()) << pos.status();
    ASSERT_TRUE(pos->sideband.reg_renumber.contains(77)) << pos->FormatSummary();
    EXPECT_EQ(pos->sideband.reg_renumber.at(77), 34) << pos->FormatSummary();
    ASSERT_EQ(pos->sideband.spill_slots.size(), 2u);
    int slot0_p = -1;
    for (const RtlSpillSlotInfo& sl : pos->sideband.spill_slots) {
      if (sl.frame_offset == 0) slot0_p = sl.recovered_pseudo_regno;
    }
    ASSERT_GE(slot0_p, 72) << pos->FormatSummary();
    EXPECT_FALSE(pos->sideband.reg_renumber.contains(slot0_p)) << pos->FormatSummary();
  }

  // Negative: Pass-2 allocated `[sp+0]` (`$f4`) blocks moving `[sp+8]` (`$f2`) below it into `77`.
  {
    const auto neg = run_case(/*earlier_spill_is_pass1_unallocated=*/false);
    ASSERT_TRUE(neg.ok()) << neg.status();
    EXPECT_FALSE(neg->sideband.reg_renumber.contains(77)) << neg->FormatSummary();
    ASSERT_EQ(neg->sideband.spill_slots.size(), 2u);
    EXPECT_LT(neg->sideband.spill_slots[0].recovered_pseudo_regno,
              neg->sideband.spill_slots[1].recovered_pseudo_regno);
  }
}

TEST_F(InvertReloadTest, FoldSpilledConstDoubleReloadsHoistsCalleeSavedFprAcrossMultiBlockLoop) {
  // Mirrors `reload1.c:517, 569, 657-663, 2204-2240, 2769-2782`: prologue-saved
  // callee-saved FPR `$f30 (62)` rematerializing >= 2 note-less `const_double`
  // loads inside a 2-block reducible natural loop (`B1 -> B2 -> B1`) with unique
  // preheader `B0` hoists both `REG_EQUIV (const_double ...)` pseudos into `B0`
  // (positive), whereas when `$f30` also carries a non-`const_double` def, it
  // is not treated as a rematerialization-only spill reg (negative).
  const CompilationProfile mips1_o2{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"},
  };
  auto run_case = [&](bool non_const_double_def_on_f30) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.frame_size_bytes = 0;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.saved_fpr_regnos = {52, 54, 56, 58, 60, 62};
    cfg.sideband.reg_renumber = {{72, 48}, {73, 44}, {74, 34}, {75, 36}, {76, 4}};
    cfg.sideband.max_regno = 77;

    cfg.rpo_blocks.resize(4);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:DF 72) (reg:DF 73))");
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].has_label = true;
    cfg.rpo_blocks[1].predecessors = {0, 2};
    cfg.rpo_blocks[1].successors = {2};
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:DF 62 $f30) (const_double:DF (cc0) 0 1071644672))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:DF 74) (mult:DF (reg:DF 73) (reg:DF 62 $f30)))");
    if (non_const_double_def_on_f30) {
      cfg.rpo_blocks[1].AddPatternOnly(
          "(set (reg:DF 62 $f30) (plus:DF (reg:DF 72) (reg:DF 74))) "
          "(expr_list:REG_DEAD (reg:DF 74) (nil))");
      cfg.rpo_blocks[1].AddPatternOnly("(set (reg:DF 72) (reg:DF 62 $f30))");
    } else {
      cfg.rpo_blocks[1].AddPatternOnly(
          "(set (reg:DF 72) (plus:DF (reg:DF 72) (reg:DF 74))) "
          "(expr_list:REG_DEAD (reg:DF 74) (nil))");
    }
    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].predecessors = {1};
    cfg.rpo_blocks[2].successors = {1, 3};
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg:DF 62 $f30) (const_double:DF (cc0) 0 1070596096))");
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg:DF 75) (mult:DF (reg:DF 73) (reg:DF 62 $f30)))");
    cfg.rpo_blocks[2].AddPatternOnly(
        "(set (reg:DF 72) (plus:DF (reg:DF 72) (reg:DF 75))) "
        "(expr_list:REG_DEAD (reg:DF 75) (nil))");
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg:SI 76) (plus:SI (reg:SI 76) (const_int -1)))");
    cfg.rpo_blocks[2].AddPatternOnly(
        "(set (pc) (if_then_else (gt:SI (reg:SI 76) (const_int 0)) (label_ref L1) (pc)))");
    cfg.rpo_blocks[3].id = 3;
    cfg.rpo_blocks[3].predecessors = {2};
    cfg.rpo_blocks[3].AddPatternOnly("(set (reg/i:DF 32 $f0) (reg:DF 72))");
    cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:DF 32 $f0))");
    for (auto& blk : cfg.rpo_blocks) blk.SyncRtlInsnsFromInstructions();
    return InvertReload(cfg, mips1_o2);
  };

  const auto pos = run_case(/*non_const_double_def_on_f30=*/false);
  ASSERT_TRUE(pos.ok()) << pos.status();
  int preheader_cd_equivs = 0;
  for (const std::string& insn : pos->rpo_blocks[0].instructions) {
    if (insn.find("REG_EQUIV (const_double:DF") != std::string::npos) ++preheader_cd_equivs;
  }
  EXPECT_EQ(preheader_cd_equivs, 2) << pos->FormatSummary();
  for (const std::string& insn : pos->rpo_blocks[1].instructions) {
    EXPECT_EQ(insn.find("(reg:DF 62 $f30)"), std::string::npos) << pos->FormatSummary();
  }

  const auto neg = run_case(/*non_const_double_def_on_f30=*/true);
  ASSERT_TRUE(neg.ok()) << neg.status();
  int neg_cd_equivs = 0;
  for (const std::string& insn : neg->rpo_blocks[0].instructions) {
    if (insn.find("REG_EQUIV (const_double:DF") != std::string::npos) ++neg_cd_equivs;
  }
  EXPECT_EQ(neg_cd_equivs, 0) << neg->FormatSummary();

  // Positive (`-mfp64`): independent 64-bit `$f21 (53)` live/used alongside
  // rematerialized `$f20 (52)` does NOT disqualify `$f20`.
  {
    const CompilationProfile fp64_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips3", "-mfp64"}};
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.saved_fpr_regnos = {52, 53};
    cfg.sideband.reg_renumber = {{72, 53}, {73, 44}, {74, 34}, {75, 36}, {76, 4}};
    cfg.sideband.max_regno = 77;
    cfg.rpo_blocks.resize(3);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:DF 72) (reg:DF 73))");
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].has_label = true;
    cfg.rpo_blocks[1].predecessors = {0, 1};
    cfg.rpo_blocks[1].successors = {1, 2};
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:DF 52 $f20) (const_double:DF (cc0) 0 1071644672))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:DF 74) (mult:DF (reg:DF 73) (reg:DF 52 $f20)))");
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:DF 72) (plus:DF (reg:DF 72) (reg:DF 74))) "
        "(expr_list:REG_DEAD (reg:DF 74) (nil))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:DF 52 $f20) (const_double:DF (cc0) 0 1070596096))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:DF 75) (mult:DF (reg:DF 73) (reg:DF 52 $f20)))");
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:DF 72) (plus:DF (reg:DF 72) (reg:DF 75))) "
        "(expr_list:REG_DEAD (reg:DF 75) (nil))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 76) (plus:SI (reg:SI 76) (const_int -1)))");
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (pc) (if_then_else (gt:SI (reg:SI 76) (const_int 0)) (label_ref L1) (pc)))");
    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].predecessors = {1};
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:DF 32 $f0) (reg:DF 72))");
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:DF 32 $f0))");
    for (auto& blk : cfg.rpo_blocks) blk.SyncRtlInsnsFromInstructions();
    const auto fp64_res = InvertReload(cfg, fp64_o2);
    ASSERT_TRUE(fp64_res.ok()) << fp64_res.status();
    int hoisted = 0;
    for (const std::string& insn : fp64_res->rpo_blocks[0].instructions) {
      if (insn.find("REG_EQUIV (const_double:DF") != std::string::npos) ++hoisted;
    }
    EXPECT_EQ(hoisted, 2) << fp64_res->FormatSummary();
  }

  // Negative (switch-entered irreducible loop / `tablejump` preheader): `B0`
  // dispatches via `addr_vec_targets = {1, 2}` into both `B1` and `B2` ->
  // must NOT hoist `const_double` into `B0`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.saved_fpr_regnos = {62};
    cfg.sideband.reg_renumber = {{72, 48}, {73, 44}, {74, 34}, {75, 36}, {76, 4}};
    cfg.sideband.max_regno = 77;
    cfg.rpo_blocks.resize(4);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].addr_vec_targets = {1, 2};
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:DF 72) (reg:DF 73))");
    cfg.rpo_blocks[0].AddPatternOnly("(parallel[ (set (pc) (reg:SI 76)) (use (label_ref L1)) ] )");
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].has_label = true;
    cfg.rpo_blocks[1].predecessors = {0, 2};
    cfg.rpo_blocks[1].successors = {2};
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:DF 62 $f30) (const_double:DF (cc0) 0 1071644672))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:DF 74) (mult:DF (reg:DF 73) (reg:DF 62 $f30)))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:DF 72) (plus:DF (reg:DF 72) (reg:DF 74)))");
    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].predecessors = {0, 1};
    cfg.rpo_blocks[2].successors = {1, 3};
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg:DF 62 $f30) (const_double:DF (cc0) 0 1070596096))");
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg:DF 75) (mult:DF (reg:DF 73) (reg:DF 62 $f30)))");
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg:DF 72) (plus:DF (reg:DF 72) (reg:DF 75)))");
    cfg.rpo_blocks[2].AddPatternOnly(
        "(set (pc) (if_then_else (gt:SI (reg:SI 76) (const_int 0)) (label_ref L1) (pc)))");
    cfg.rpo_blocks[3].id = 3;
    cfg.rpo_blocks[3].predecessors = {2};
    cfg.rpo_blocks[3].AddPatternOnly("(set (reg/i:DF 32 $f0) (reg:DF 72))");
    cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:DF 32 $f0))");
    for (auto& blk : cfg.rpo_blocks) blk.SyncRtlInsnsFromInstructions();
    const auto sw_res = InvertReload(cfg, mips1_o2);
    ASSERT_TRUE(sw_res.ok()) << sw_res.status();
    int hoisted = 0;
    for (const std::string& insn : sw_res->rpo_blocks[0].instructions) {
      if (insn.find("REG_EQUIV (const_double:DF") != std::string::npos) ++hoisted;
    }
    EXPECT_EQ(hoisted, 0) << sw_res->FormatSummary();
  }
}

TEST(InvertReloadUnitTest, FoldFprOutputDeadInputReuseMultiBlockPositiveAndNegative) {
  // Mirrors `reload.c:1575-1606` + `reload1.c:6243-6330`: when an FPR output
  // reload targeting a call-arg GPR (`$a2`) reuses a dying callee-saved /
  // multi-block input FPR pseudo (`r88` -> `$f24`), emitting an RMW
  // `(set r88 (plus r88 r85))` followed by a note-free `(set a2 r88)` before
  // `r88` is overwritten, `InvertReload` folds them to `(set a2 (plus r88 r85))
  // (REG_DEAD r88)` without erasing `r88` from `reg_renumber` (positive).
  // Negative 1: if `(set a2 r88)` carries `(REG_DEAD r88)` (genuine pre-reload
  // copy), do NOT fold. Negative 2: if `r88` is read again before overwrite, do NOT fold.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto run_case = [&](bool op_has_dead_note, bool copy_has_dead_note, bool read_r88_after_copy) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.reg_renumber = {{85, 58}, {88, 56}};
    cfg.sideband.max_regno = 90;
    cfg.rpo_blocks.resize(2);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:DF 88) (reg:DF 44 $f12))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:DF 85) (reg:DF 46 $f14))");

    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].AddPatternOnly(op_has_dead_note
                                         ? "(set (reg:DF 88) (plus:DF (reg:DF 88) (reg:DF 85))) "
                                           "(expr_list:REG_DEAD (reg:DF 88) (nil))"
                                         : "(set (reg:DF 88) (plus:DF (reg:DF 88) (reg:DF 85)))");
    cfg.rpo_blocks[1].AddPatternOnly(
        copy_has_dead_note
            ? "(set (reg:DF 6 a2) (reg:DF 88)) (expr_list:REG_DEAD (reg:DF 88) (nil))"
            : "(set (reg:DF 6 a2) (reg:DF 88))");
    if (read_r88_after_copy) {
      cfg.rpo_blocks[1].AddPatternOnly(
          "(set (mem:DF (reg:SI 4 a0)) (reg:DF 88)) (expr_list:REG_DEAD (reg:DF 88) (nil))");
    }
    cfg.rpo_blocks[1].AddPatternOnly(
        "(parallel[ (set (reg:DF 32 $f0) (call (mem:SI (symbol_ref:SI (\"fn\"))) (const_int 16))) "
        "(clobber (reg:SI 31 ra)) ] )");
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:DF 88) (reg:DF 32 $f0)) (expr_list:REG_DEAD (reg:DF 32 $f0) (nil))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg/i:DF 32 $f0) (reg:DF 88))");
    cfg.rpo_blocks[1].AddPatternOnly("(use (reg/i:DF 32 $f0))");
    for (auto& blk : cfg.rpo_blocks) blk.SyncRtlInsnsFromInstructions();
    return InvertReload(cfg, o2_prof);
  };

  // Positive: folds to `(set (reg:DF 6 a2) (plus:DF (reg:DF 88) (reg:DF 85))) (REG_DEAD r88)`
  // and keeps `r88` in `reg_renumber`.
  const auto pos = run_case(/*op_has_dead_note=*/true, /*copy_has_dead_note=*/false,
                            /*read_r88_after_copy=*/false);
  ASSERT_TRUE(pos.ok()) << pos.status();
  const std::string pos_s = pos->FormatSummary();
  EXPECT_NE(pos_s.find("(set (reg:DF 6 a2) (plus:DF (reg:DF 88) (reg:DF 85))) "
                       "(expr_list:REG_DEAD (reg:DF 88)"),
            std::string::npos)
      << pos_s;
  EXPECT_EQ(pos_s.find("(set (reg:DF 6 a2) (reg:DF 88))"), std::string::npos) << pos_s;
  EXPECT_TRUE(pos->sideband.reg_renumber.contains(88));

  // Negative 1: missing `(REG_DEAD r88)` on RMW `op_insn` blocks folding (`reload.c:1579`).
  const auto neg_no_op_dead = run_case(/*op_has_dead_note=*/false, /*copy_has_dead_note=*/false,
                                       /*read_r88_after_copy=*/false);
  ASSERT_TRUE(neg_no_op_dead.ok()) << neg_no_op_dead.status();
  EXPECT_NE(neg_no_op_dead->FormatSummary().find("(set (reg:DF 6 a2) (reg:DF 88))"),
            std::string::npos)
      << neg_no_op_dead->FormatSummary();

  // Negative 2: `(REG_DEAD r88)` on copy blocks folding.
  const auto neg_dead = run_case(/*op_has_dead_note=*/true, /*copy_has_dead_note=*/true,
                                 /*read_r88_after_copy=*/false);
  ASSERT_TRUE(neg_dead.ok()) << neg_dead.status();
  EXPECT_NE(neg_dead->FormatSummary().find("(set (reg:DF 6 a2) (reg:DF 88))"), std::string::npos)
      << neg_dead->FormatSummary();

  // Negative 3: live read of `r88` after copy blocks folding.
  const auto neg_live = run_case(/*op_has_dead_note=*/true, /*copy_has_dead_note=*/false,
                                 /*read_r88_after_copy=*/true);
  ASSERT_TRUE(neg_live.ok()) << neg_live.status();
  EXPECT_NE(neg_live->FormatSummary().find("(set (reg:DF 6 a2) (reg:DF 88))"), std::string::npos)
      << neg_live->FormatSummary();
}

TEST_F(InvertReloadTest, AlignReconstructedPreheaderConstEquivDefForSched1PositiveAndNegative) {
  // Mirrors `loop.c:1529-1860` (`move_movables`, `1810, 1854`),
  // `sched.c:2251-2257, 2385-2429` (`rank_for_schedule`), and
  // `reload1.c:1917-1929`: when a spilled loop-invariant `const_int 74565`
  // `REG_EQUIV` pseudo is reconstructed at the tail of non-entry loop
  // preheader `B1` (after a load-to-`plus:SI` pair with a 2-cycle `-mips1`
  // load latency), `-O2 -mips1` `sched1` fills the load-use delay slot with
  // the reconstructed constant def, so `AlignReconstructedEquivDefsForSched1`
  // shifts the preheader def backward ahead of the `plus:SI` (positive).
  // Under `-O1` (`!RunsSched1()`), the reconstructed preheader def remains at
  // the preheader tail (negative).
  auto run_case = [](const CompilationProfile& prof) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {16, 17, 31};
    cfg.sideband.reg_renumber[72] = 17;  // `$s1` loop SI accumulator
    cfg.sideband.reg_renumber[73] = 16;  // `$s0` loop counter
    cfg.sideband.reg_renumber[74] = 8;   // `$t0` preheader load temp
    cfg.sideband.max_regno = 75;

    // B0: entry block branching to non-entry preheader `B1` or exit `B3`.
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {3, 1};
    b0.AddPatternOnly("(set (reg:SI 73) (reg:SI 6 a2)) (expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
    b0.AddPatternOnly("(set (reg:SI 72) (const_int 0))");
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (le:SI (reg:SI 73) (const_int 0)) (label_ref L3) (pc)))");
    b0.SyncRtlInsnsFromInstructions();

    // B1: non-entry loop preheader (`b == 1`) with a 2-cycle `-mips1` load
    // feeding an immediate dependent ALU insn.
    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.AddPatternOnly(
        "(set (reg:SI 74) (mem:SI (reg:SI 4 a0))) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b1.AddPatternOnly(
        "(set (reg:SI 73) (plus:SI (reg:SI 73) (reg:SI 74))) "
        "(expr_list:REG_DEAD (reg:SI 74) (nil))");
    b1.AddPatternOnly("(note NOTE_INSN_LOOP_BEG)");
    b1.SyncRtlInsnsFromInstructions();

    // B2: loop body rematerializing invariant `const_int 74565` into proven
    // spill GPR `$v1` (proved by `REG_DEAD (mem [sp+96])` in `B3`), closed by
    // overwriting `$v1` without a consumer `REG_DEAD` note so
    // `FoldSpilledRegEquivReloads` hoists its reconstructed def into `B1`.
    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {1, 2};
    b2.successors = {2, 3};
    b2.AddPatternOnly("(set (reg:SI 3 v1) (const_int 74565))");
    b2.AddPatternOnly("(set (reg:SI 72) (xor:SI (reg:SI 72) (reg:SI 3 v1)))");
    b2.AddPatternOnly("(set (reg:SI 3 v1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 96))))");
    b2.AddPatternOnly(
        "(set (reg:SI 72) (plus:SI (reg:SI 72) (reg:SI 3 v1))) "
        "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
    b2.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 73) (const_int -1)))");
    b2.AddPatternOnly(
        "(set (pc) (if_then_else (gt:SI (reg:SI 73) (const_int 0)) (label_ref L2) (pc)))");
    b2.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b3;
    b3.id = 3;
    b3.has_label = true;
    b3.predecessors = {0, 2};
    b3.AddPatternOnly("(note NOTE_INSN_LOOP_END)");
    // Incoming arg 5 (`sp + 80 + 16 = sp + 96`) with `REG_DEAD (mem ...)`
    // proves `$v1` as a reload spill register (`reload1.c:1917-1929`).
    b3.AddPatternOnly(
        "(set (reg:SI 3 v1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 96)))) "
        "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 96))) (nil))");
    b3.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 72) (reg:SI 3 v1)))");
    b3.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b3.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2), std::move(b3)};
    return InvertReload(cfg, prof);
  };

  auto find_const_and_plus = [](const RtlControlFlowGraph& cfg, int* const_idx, int* plus_idx) {
    *const_idx = -1;
    *plus_idx = -1;
    const auto& insns = cfg.rpo_blocks[1].instructions;
    for (int i = 0; i < static_cast<int>(insns.size()); ++i) {
      if (insns[i].find("74565") != std::string::npos) *const_idx = i;
      if (insns[i].find("(plus:SI (reg:SI 73) (reg:SI 74))") != std::string::npos) *plus_idx = i;
    }
  };

  // Positive (`-O2 -mips1`): reconstructed preheader `const_int 74565` def
  // shifts backward ahead of the dependent `plus:SI` into the `-mips1`
  // load-delay slot.
  const CompilationProfile o2_mips1{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips1", "-funsigned-char"}};
  const auto pos = run_case(o2_mips1);
  ASSERT_TRUE(pos.ok()) << pos.status();
  int pos_const = -1, pos_plus = -1;
  find_const_and_plus(*pos, &pos_const, &pos_plus);
  ASSERT_GE(pos_const, 0) << pos->FormatSummary();
  ASSERT_GE(pos_plus, 0) << pos->FormatSummary();
  EXPECT_LT(pos_const, pos_plus) << pos->FormatSummary();

  // Negative (`-O1 -mips1`): without `sched1`, preheader def stays at tail
  // (after `plus:SI`).
  const CompilationProfile o1_mips1{.optimize_level = 1,
                                    .c_flags = {"-O1", "-mips1", "-funsigned-char"}};
  const auto neg = run_case(o1_mips1);
  ASSERT_TRUE(neg.ok()) << neg.status();
  int neg_const = -1, neg_plus = -1;
  find_const_and_plus(*neg, &neg_const, &neg_plus);
  ASSERT_GE(neg_const, 0) << neg->FormatSummary();
  ASSERT_GE(neg_plus, 0) << neg->FormatSummary();
  EXPECT_GT(neg_const, neg_plus) << neg->FormatSummary();
}

TEST_F(InvertReloadTest,
       AlignReconstructedEquivDefNormalizesUnusedClobberForSched1PositiveAndNegative) {
  // Mirrors `local-alloc.c:1200-1315` (`block_alloc` scratch allocation) +
  // `sched.c:1681`: in `AlignReconstructedEquivDefsForSched1`'s read-only
  // `kSched1` probe, non-call `PARALLEL` `(clobber (reg:SI 64/65/66))` operands
  // carrying `REG_UNUSED` normalize back to `(clobber (scratch:SI))` so
  // independent `divmodsi4` insns do not inherit `ComputePriority` through a
  // spurious MD output-dependence link:
  // - On `-O2 -mips2 -mcpu=r4000`, `div1` reads a 2-load chain (`prio(div1)=5`)
  //   and sits before `div2` (`prio(div2)=1` with `(scratch:SI)`, `5` with
  //   hard-reg MD `kOutput`). `store_f` (two `DFmode` divs, `prio=71`) lies
  //   strictly between `store_q2`'s clean `prio=69` and inflated `prio=73`.
  // - Positive (`-O2`, `REG_UNUSED` present): Fix 5 normalizes `64/65/66` to
  //   `(scratch:SI)` (`69 < 71`), so `[..., store_q2, store_f, ...]` is
  //   `kSched1`-achievable and `AlignReconstructedEquivDefsForSched1` shifts
  //   the hoisted arg load past `div1`/`div2` (`re > d1`).
  // - Negative 1 (`-O2`, `REG_UNUSED` absent): hard-reg MD `kOutput` inflates
  //   `prio(store_q2)` to `73 > 71`, breaking `kSched1` achievability so the
  //   reconstructed arg load stays unmoved at `B0[0]` (`re < d1`).
  // - Negative 2 (`-O1`, `REG_UNUSED` present): `!RunsSched1()`, so the
  //   reconstructed arg load stays unmoved at `B0[0]` (`re < d1`).
  auto run_case = [](const CompilationProfile& prof, bool with_reg_unused) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 0;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.reg_renumber[72] = 8;   // `$t0`
    cfg.sideband.reg_renumber[73] = 9;   // `$t1`
    cfg.sideband.reg_renumber[75] = 16;  // `$s0`
    cfg.sideband.reg_renumber[76] = 10;  // `$t2`
    cfg.sideband.reg_renumber[77] = 17;  // `$s1`
    cfg.sideband.reg_renumber[78] = 11;  // `$t3`
    cfg.sideband.reg_renumber[79] = 34;  // `$f2`
    cfg.sideband.reg_renumber[80] = 36;  // `$f4`
    cfg.sideband.reg_renumber[81] = 13;  // `$t5`
    cfg.sideband.max_regno = 82;

    const std::string unused_md =
        with_reg_unused ? " (expr_list:REG_UNUSED (reg:SI 64 hi) (expr_list:REG_UNUSED "
                          "(reg:SI 65 lo) (expr_list:REG_UNUSED (reg:SI 66 accum) (nil))))"
                        : "";
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 72) (mem:SI (reg:SI 4 a0)))");
    b0.AddPatternOnly("(set (reg:SI 73) (mem:SI (reg:SI 72)))");
    b0.AddPatternOnly(
        absl::StrFormat("(parallel[ (set (reg:SI 75) (div:SI (reg:SI 73) (reg:SI 5 a1))) "
                        "(set (reg:SI 76) (mod:SI (reg:SI 73) (reg:SI 5 a1))) "
                        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) "
                        "(clobber (reg:SI 66 accum)) ] )%s",
                        unused_md));
    b0.AddPatternOnly("(set (reg:DF 79) (div:DF (reg:DF 44 $f12) (reg:DF 46 $f14)))");
    b0.AddPatternOnly(
        absl::StrFormat("(parallel[ (set (reg:SI 77) (div:SI (reg:SI 5 a1) (reg:SI 6 a2))) "
                        "(set (reg:SI 78) (mod:SI (reg:SI 5 a1) (reg:SI 6 a2))) "
                        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) "
                        "(clobber (reg:SI 66 accum)) ] )%s",
                        unused_md));
    b0.AddPatternOnly("(set (reg:DF 80) (div:DF (reg:DF 79) (reg:DF 46 $f14)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 16))) (reg:SI 75))");
    b0.AddPatternOnly("(set (reg:SI 81) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 16))))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 24))) (reg:SI 77))");
    b0.AddPatternOnly("(set (mem:DF (plus:SI (reg:SI 4 a0) (const_int 8))) (reg:DF 80))");
    b0.AddPatternOnly("(set (reg:SI 12 t4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 81) (reg:SI 12 t4)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0)};
    return InvertReload(cfg, prof);
  };

  auto find_positions = [](const RtlControlFlowGraph& cfg, int* reconst_ld, int* div1) {
    *reconst_ld = -1;
    *div1 = -1;
    const auto& insns = cfg.rpo_blocks[0].instructions;
    for (int i = 0; i < static_cast<int>(insns.size()); ++i) {
      if (insns[i].find("REG_EQUIV (mem:SI") != std::string::npos) {
        *reconst_ld = i;
      }
      if (insns[i].find("(set (reg:SI 75) (div:SI") != std::string::npos) *div1 = i;
    }
  };

  const CompilationProfile o2_r4000{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-O2"}};
  const CompilationProfile o1_r4000{.optimize_level = 1,
                                    .c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-O2"}};

  // Positive 1 (`-O2`, `REG_UNUSED` present): `AlignReconstructedEquivDefsForSched1`
  // normalizes `REG_UNUSED` MD clobbers to `(scratch:SI)` and shifts hoisted
  // `reconst_load` past `div1` into its exact `kSched1` slot.
  {
    const auto pos = run_case(o2_r4000, /*with_reg_unused=*/true);
    ASSERT_TRUE(pos.ok()) << pos.status();
    int re = -1, d1 = -1;
    find_positions(*pos, &re, &d1);
    ASSERT_GE(re, 0) << pos->FormatSummary();
    ASSERT_GE(d1, 0) << pos->FormatSummary();
    EXPECT_GT(re, d1) << pos->FormatSummary();
  }
  // Positive 2 (`-O2`, `REG_UNUSED` absent, partial-progress alignment): even
  // when a later unrelated `store_q2`/`store_f` `kSched1` conflict remains
  // (because hard-reg MD `kOutput` inflates `prio(store_q2)` without
  // `REG_UNUSED`), `AlignReconstructedEquivDefsForSched1` still advances
  // `reconst_load` into its `kSched1` slot (`re > d1`) because doing so
  // strictly reduces `kSched1` displacement without regressing the first
  // conflict, leaving downstream Stage 3 guidance focused on real insns.
  {
    const auto partial = run_case(o2_r4000, /*with_reg_unused=*/false);
    ASSERT_TRUE(partial.ok()) << partial.status();
    int re = -1, d1 = -1;
    find_positions(*partial, &re, &d1);
    ASSERT_GE(re, 0) << partial->FormatSummary();
    ASSERT_GE(d1, 0) << partial->FormatSummary();
    EXPECT_GT(re, d1) << partial->FormatSummary();
  }
  // Negative (`-O1`, `REG_UNUSED` present): `!RunsSched1()`, so `reconst_load`
  // stays unmoved at `B0[0]` ahead of `div1`.
  {
    const auto neg_o1 = run_case(o1_r4000, /*with_reg_unused=*/true);
    ASSERT_TRUE(neg_o1.ok()) << neg_o1.status();
    int re = -1, d1 = -1;
    find_positions(*neg_o1, &re, &d1);
    ASSERT_GE(re, 0) << neg_o1->FormatSummary();
    ASSERT_GE(d1, 0) << neg_o1->FormatSummary();
    EXPECT_LT(re, d1) << neg_o1->FormatSummary();
  }
}

TEST_F(InvertReloadTest, InsertReconstructedEntryBlockEquivDefsPreservesHardRegEntryArgCopy) {
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips1", "-funsigned-char"}};
  auto run_case = [&](bool leading_is_entry_arg_copy) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 0;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.max_regno = 72;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly(leading_is_entry_arg_copy ? "(set (reg:SI 16 s0) (reg:SI 4 a0))"
                                                : "(set (reg:SI 16 s0) (reg:SI 8 t0))");
    b0.AddPatternOnly("(set (reg:SI 12 t4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 12 t4)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return InvertReload(cfg, o1_prof);
  };

  auto find_equiv_idx = [](const RtlControlFlowGraph& cfg) {
    const auto& insns = cfg.rpo_blocks[0].instructions;
    for (int i = 0; i < static_cast<int>(insns.size()); ++i) {
      if (insns[i].find("REG_EQUIV (mem:SI") != std::string::npos) return i;
    }
    return -1;
  };

  // Positive: hard-reg entry-arg copy `(set (reg:SI 16 s0) (reg:SI 4 a0))`
  // remains at `B0[0]` ahead of the reconstructed `REG_EQUIV` stack-arg def.
  const auto pos = run_case(/*leading_is_entry_arg_copy=*/true);
  ASSERT_TRUE(pos.ok()) << pos.status();
  EXPECT_EQ(find_equiv_idx(*pos), 1) << pos->FormatSummary();

  // Negative: non-arg copy `(set (reg:SI 16 s0) (reg:SI 8 t0))` is not a
  // leading ABI parameter copy, so the reconstructed `REG_EQUIV` def inserts
  // ahead of it at `B0[0]`.
  const auto neg = run_case(/*leading_is_entry_arg_copy=*/false);
  ASSERT_TRUE(neg.ok()) << neg.status();
  EXPECT_EQ(find_equiv_idx(*neg), 0) << neg->FormatSummary();
}

TEST_F(InvertReloadTest, FoldParadoxicalLowpartSubregPseudoOutputReloadPositiveAndNegative) {
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000"}};
  const CompilationProfile o0_prof{.optimize_level = 0,
                                   .c_flags = {"-O0", "-mips2", "-mcpu=r4000"}};
  auto run_case = [&](const CompilationProfile& prof, bool extra_use_of_scratch) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 96;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.max_regno = 86;
    cfg.sideband.reg_renumber[82] = 2;
    cfg.sideband.reg_renumber[83] = 2;
    cfg.sideband.reg_renumber[84] = 3;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 82) (mem:SI (reg:SI 5 a1)))");
    b0.AddPatternOnly(
        "(set (reg:SI 83) (lshiftrt:SI (reg:SI 82) (const_int 8))) "
        "(expr_list:REG_DEAD (reg:SI 82) (nil))");
    b0.AddPatternOnly(
        "(set (mem:HI (plus:SI (reg:SI 29 sp) (const_int 62))) (subreg:HI (reg:SI 83) 0))" +
        std::string(extra_use_of_scratch ? "" : " (expr_list:REG_DEAD (reg:SI 83) (nil))"));
    if (extra_use_of_scratch) {
      b0.AddPatternOnly(
          "(set (reg:SI 84) (plus:SI (reg:SI 83) (const_int 1))) "
          "(expr_list:REG_DEAD (reg:SI 83) (nil))");
    } else {
      b0.AddPatternOnly("(set (reg:SI 84) (const_int 1))");
    }
    b0.AddPatternOnly("(set (reg:HI 10 t2) (mem:HI (plus:SI (reg:SI 29 sp) (const_int 62))))");
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (subreg:SI (reg:HI 10 t2) 0) (reg:SI 84))) "
        "(expr_list:REG_DEAD (reg:SI 84) (nil))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return InvertReload(cfg, prof);
  };

  // Positive (`reload.c:916-972`, `reload1.c:6237-6315`): at `-O1`, single-def
  // single-use scratch pseudo `r83` stored via lowpart `(subreg:HI (reg:SI 83) 0)`
  // into spill slot `62($sp)` folds into `(set (subreg:SI (reg:HI P) 0) (lshiftrt ...))`.
  {
    const auto pos = run_case(o1_prof, /*extra_use_of_scratch=*/false);
    ASSERT_TRUE(pos.ok()) << pos.status();
    const std::string s = pos->FormatSummary();
    EXPECT_NE(s.find("(set (subreg:SI (reg:HI "), std::string::npos) << s;
    EXPECT_EQ(s.find("(subreg:HI (reg:SI 83) 0)"), std::string::npos) << s;
  }

  // Negative 1: when `r83` has an additional post-store use, it must NOT fold.
  {
    const auto neg_use = run_case(o1_prof, /*extra_use_of_scratch=*/true);
    ASSERT_TRUE(neg_use.ok()) << neg_use.status();
    const std::string s = neg_use->FormatSummary();
    EXPECT_NE(s.find("(subreg:HI (reg:SI 83) 0)"), std::string::npos) << s;
  }

  // Negative 2: at `-O0`, paradoxical subreg output-reload folding for scratch
  // pseudos is disabled because `combine` never produced paradoxical outputs.
  {
    const auto neg_o0 = run_case(o0_prof, /*extra_use_of_scratch=*/false);
    ASSERT_TRUE(neg_o0.ok()) << neg_o0.status();
    const std::string s = neg_o0->FormatSummary();
    EXPECT_EQ(s.find("(set (subreg:SI (reg:HI "), std::string::npos) << s;
  }
}

TEST_F(InvertReloadTest, O0DiZeroStoreFoldsBeforeUnallocReloadAndSkipsMdSecondarySpillOccupant) {
  // Mirrors `reload1.c:486, 3442-3500, 3651-3660`:
  // 1) Folding `-O0` 32-bit `DImode` zero-to-`MEM` input reloads BEFORE
  //    `FoldO0UnallocatedPseudoReloads` clears `10 t2`/`11 t3` from
  //    `explicit_hard_regs` so unallocated-pseudo reloads using `11 t3` fold.
  // 2) An `-O0` unallocated pseudo written via an `MD` (`64 hi`) secondary
  //    output reload `(set tmp 64) ; (set p_unalloc tmp)` must NOT be
  //    misattributed as a `match_scratch`-evicted GPR occupant even when `tmp`'s
  //    hard reg appears in a `fix_truncdfsi2` `match_scratch` clobber, whereas
  //    a genuine GPR-written unallocated pseudo reloaded via that same
  //    `match_scratch` hard reg IS restored to that GPR (negative control).
  const CompilationProfile o0_prof{
      .optimize_level = 0,
      .c_flags = {"-O0", "-mips2", "-mcpu=r4000", "-Wa,-g"},
  };

  // Positive 1: `DImode` zero store on `$10:$11` folds before unalloc reload on `$11`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.max_regno = 85;
    cfg.sideband.reg_renumber[72] = 2;
    cfg.sideband.reg_renumber[73] = 3;
    cfg.sideband.reg_renumber[74] = 10;
    cfg.sideband.reg_renumber[75] = 11;
    cfg.sideband.reg_renumber[76] = 4;
    cfg.sideband.reg_renumber[77] = -1;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:DI 10 t2) (const_int 0))");
    b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 30 $fp) (const_int 24))) (reg:DI 10 t2))");
    b0.AddPatternOnly("(set (reg:SI 72) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 32))))");
    b0.AddPatternOnly("(set (reg:SI 73) (const_int 7))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 64 hi) (truncate:SI (lshiftrt:DI (mult:DI "
        "(sign_extend:DI (reg:SI 72)) (sign_extend:DI (reg:SI 73))) (const_int 32)))) "
        "(clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] )");
    b0.AddPatternOnly("(set (reg:SI 74) (reg:SI 64 hi))");
    b0.AddPatternOnly("(set (reg:SI 77) (reg:SI 74))");
    b0.AddPatternOnly("(set (reg:SI 75) (reg:SI 77))");
    b0.AddPatternOnly("(set (reg:SI 76) (plus:SI (reg:SI 75) (reg:SI 72)))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 76))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};

    const auto res = InvertReload(cfg, o0_prof);
    ASSERT_TRUE(res.ok()) << res.status();
    const std::string s = res->FormatSummary();
    EXPECT_NE(s.find("(set (mem:DI (plus:SI (reg:SI 30 $fp) (const_int 24))) (const_int 0))"),
              std::string::npos)
        << s;
    EXPECT_NE(s.find("(plus:SI (reg:SI 77) (reg:SI 72))"), std::string::npos) << s;
    EXPECT_EQ(s.find("(set (reg:SI 75) (reg:SI 77))"), std::string::npos) << s;
  }

  // Positive 2 vs Negative control: `MD` secondary spill (`64 hi -> 12 t4 -> p77`)
  // keeps `reg_renumber[77] == -1`, whereas a GPR-written `p77` reloaded via
  // `match_scratch` reg `12 t4` restores `reg_renumber[77] == 12`.
  auto run_md_vs_gpr = [&](bool written_from_md) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.max_regno = 85;
    cfg.sideband.reg_renumber[72] = 2;
    cfg.sideband.reg_renumber[73] = 3;
    cfg.sideband.reg_renumber[74] = 12;
    cfg.sideband.reg_renumber[75] = 12;
    cfg.sideband.reg_renumber[76] = 4;
    cfg.sideband.reg_renumber[77] = -1;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly(
        "(parallel[ (set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 16))) "
        "(fix:SI (reg:DF 32 $f0))) (clobber (reg:SI 12 t4)) (clobber (reg:DF 38 $f6)) ] )");
    b0.AddPatternOnly("(set (reg:SI 72) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 32))))");
    b0.AddPatternOnly("(set (reg:SI 73) (const_int 7))");
    if (written_from_md) {
      b0.AddPatternOnly(
          "(parallel[ (set (reg:SI 64 hi) (truncate:SI (lshiftrt:DI (mult:DI "
          "(sign_extend:DI (reg:SI 72)) (sign_extend:DI (reg:SI 73))) (const_int 32)))) "
          "(clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] )");
      b0.AddPatternOnly("(set (reg:SI 74) (reg:SI 64 hi))");
      b0.AddPatternOnly("(set (reg:SI 77) (reg:SI 74))");
    } else {
      b0.AddPatternOnly("(set (reg:SI 74) (plus:SI (reg:SI 72) (reg:SI 73)))");
      b0.AddPatternOnly("(set (reg:SI 77) (reg:SI 74))");
    }
    b0.AddPatternOnly("(set (reg:SI 75) (reg:SI 77))");
    b0.AddPatternOnly("(set (reg:SI 76) (minus:SI (reg:SI 75) (reg:SI 73)))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 76))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return InvertReload(cfg, o0_prof);
  };

  {
    const auto md_res = run_md_vs_gpr(/*written_from_md=*/true);
    ASSERT_TRUE(md_res.ok()) << md_res.status();
    const std::string md_s = md_res->FormatSummary();
    EXPECT_NE(md_s.find("(reg:SI 77)"), std::string::npos) << md_s;
    const auto it = md_res->sideband.reg_renumber.find(77);
    const int renum = (it == md_res->sideband.reg_renumber.end()) ? -1 : it->second;
    EXPECT_EQ(renum, -1) << md_s;
  }
  {
    const auto gpr_res = run_md_vs_gpr(/*written_from_md=*/false);
    ASSERT_TRUE(gpr_res.ok()) << gpr_res.status();
    const auto it = gpr_res->sideband.reg_renumber.find(77);
    ASSERT_NE(it, gpr_res->sideband.reg_renumber.end());
    EXPECT_EQ(it->second, 12);
  }
}

TEST_F(InvertReloadTest, FoldsNonAdjacentHighpartMultiUseAndHiAllocatedInputReloads) {
  // Mirrors `config/mips/mips.md:970-1010` (`smulsi3_highpart`/`umulsi3_highpart`),
  // `reload1.c:486,709,2221,3651-3661` (unfolded explicit `HI_REG` enters
  // `regs_explicitly_used` -> `forbidden_regs` and aborts `reload` with
  // `exit(33)` when another insn reloads through `HI_REG`), and
  // `reload.c:4997-5016` (input reload of a `HI_REG`-allocated pseudo).
  const CompilationProfile o1_prof{1, {"-O1", "-mips1"}, {}};
  const CompilationProfile o2_prof{2, {"-O2", "-mips1"}, {}};

  // Positive 1: `-O2` `sched2`-separated `umulsi3_highpart` output reload into
  // a multi-use pseudo (`use_count == 2`) with no intervening `dst_hr` conflict
  // must fold `(reg:SI 64 hi)` into `(reg:SI 74)`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.max_regno = 77;
    cfg.sideband.reg_renumber = {{72, 4}, {73, 5}, {74, 3}, {75, 6}, {76, 2}};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 64 hi) (truncate:SI (lshiftrt:DI (mult:DI "
        "(zero_extend:DI (reg:SI 72)) (zero_extend:DI (reg:SI 73))) (const_int 32)))) "
        "(clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] ) "
        "(expr_list:REG_DEAD (reg:SI 72) (expr_list:REG_DEAD (reg:SI 73) "
        "(expr_list:REG_UNUSED (reg:SI 65 lo) (expr_list:REG_UNUSED (reg:SI 66 accum) (nil)))))");
    b0.AddPatternOnly("(set (reg:SI 75) (plus:SI (reg:SI 75) (const_int 1)))");
    b0.AddPatternOnly("(set (reg:SI 74) (reg:SI 64 hi))");
    b0.AddPatternOnly("(set (reg:SI 76) (lshiftrt:SI (reg:SI 74) (const_int 3)))");
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 76) (reg:SI 74))) "
        "(expr_list:REG_DEAD (reg:SI 76) (expr_list:REG_DEAD (reg:SI 74) (nil)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};

    const auto res = InvertReload(cfg, o2_prof);
    ASSERT_TRUE(res.ok()) << res.status();
    const std::string s = res->FormatSummary();
    EXPECT_EQ(s.find("(reg:SI 64 hi)"), std::string::npos) << s;
    EXPECT_NE(s.find("(set (reg:SI 74) (truncate:SI"), std::string::npos) << s;
  }

  // Positive 2 vs Negative 1: non-adjacent `HI_REG`-allocated single-use pseudo
  // input reload (`dst_hr == $3 v1` busy in the gap) folds and reassigns
  // `reg_renumber[74] = 64` at both `-O1` and `-O2`; adding a second use of
  // `r74` disables the input-reload fold and leaves `mfhi` unfolded.
  auto run_hi_input_reload = [&](const CompilationProfile& prof, bool second_use,
                                 bool clobber_hi_in_gap, bool plain_move_consumer = false) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.max_regno = 78;
    cfg.sideband.reg_renumber = {{72, 4}, {73, 5}, {74, 3}, {75, 3}, {76, 6}, {77, 2}};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 64 hi) (truncate:SI (lshiftrt:DI (mult:DI "
        "(zero_extend:DI (reg:SI 72)) (zero_extend:DI (reg:SI 73))) (const_int 32)))) "
        "(clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] ) "
        "(expr_list:REG_UNUSED (reg:SI 65 lo) (expr_list:REG_UNUSED (reg:SI 66 accum) (nil)))");
    b0.AddPatternOnly("(set (reg:SI 75) (plus:SI (reg:SI 72) (const_int 1)))");
    b0.AddPatternOnly(
        "(set (reg:SI 76) (xor:SI (reg:SI 75) (reg:SI 73))) "
        "(expr_list:REG_DEAD (reg:SI 75) (nil))");
    if (clobber_hi_in_gap) {
      b0.AddPatternOnly(
          "(parallel[ (set (reg:SI 64 hi) (truncate:SI (lshiftrt:DI (mult:DI "
          "(zero_extend:DI (reg:SI 72)) (zero_extend:DI (reg:SI 73))) (const_int 32)))) "
          "(clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] )");
    }
    b0.AddPatternOnly("(set (reg:SI 74) (reg:SI 64 hi))");
    if (second_use) {
      b0.AddPatternOnly("(set (reg:SI 76) (plus:SI (reg:SI 76) (reg:SI 74)))");
    }
    if (plain_move_consumer) {
      b0.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (reg:SI 74)) "
          "(expr_list:REG_DEAD (reg:SI 74) (nil))");
    } else {
      b0.AddPatternOnly(
          "(set (reg:SI 77) (lshiftrt:SI (reg:SI 74) (const_int 5))) "
          "(expr_list:REG_DEAD (reg:SI 74) (nil))");
      b0.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 77) (reg:SI 76))) "
          "(expr_list:REG_DEAD (reg:SI 77) (expr_list:REG_DEAD (reg:SI 76) (nil)))");
    }
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return InvertReload(cfg, prof);
  };

  for (const CompilationProfile& prof : {o1_prof, o2_prof}) {
    const auto pos = run_hi_input_reload(prof, /*second_use=*/false, /*clobber_hi_in_gap=*/false);
    ASSERT_TRUE(pos.ok()) << pos.status();
    const std::string s = pos->FormatSummary();
    EXPECT_EQ(s.find("(reg:SI 64 hi)"), std::string::npos) << s;
    EXPECT_NE(s.find("(set (reg:SI 74) (truncate:SI"), std::string::npos) << s;
    const auto it = pos->sideband.reg_renumber.find(74);
    ASSERT_NE(it, pos->sideband.reg_renumber.end());
    EXPECT_EQ(it->second, 64);
  }

  // Negative 1: multi-use `r74` with busy intervening `dst_hr` (`$3 v1`) must
  // NOT fold.
  {
    const auto neg = run_hi_input_reload(o2_prof, /*second_use=*/true, /*clobber_hi_in_gap=*/false);
    ASSERT_TRUE(neg.ok()) << neg.status();
    const std::string s = neg->FormatSummary();
    EXPECT_NE(s.find("(set (reg:SI 74) (reg:SI 64 hi))"), std::string::npos) << s;
    const auto it = neg->sideband.reg_renumber.find(74);
    ASSERT_NE(it, neg->sideband.reg_renumber.end());
    EXPECT_EQ(it->second, 3);
  }

  // Negative 2: intervening clobber of `64 hi` must block folding the first
  // `umulsi3_highpart`.
  {
    const auto neg = run_hi_input_reload(o2_prof, /*second_use=*/false, /*clobber_hi_in_gap=*/true);
    ASSERT_TRUE(neg.ok()) << neg.status();
    const std::string s = neg->FormatSummary();
    EXPECT_NE(s.find("(set (reg:SI 64 hi) (truncate:SI"), std::string::npos) << s;
  }

  // Negative 3: plain GPR move consumer (`movsi_internal2` `=d,*x` accepts
  // `HI`/`LO` directly without an input reload) must NOT fold via
  // `use_input_reload_fold`.
  {
    const auto neg = run_hi_input_reload(o2_prof, /*second_use=*/false,
                                         /*clobber_hi_in_gap=*/false,
                                         /*plain_move_consumer=*/true);
    ASSERT_TRUE(neg.ok()) << neg.status();
    const std::string s = neg->FormatSummary();
    EXPECT_NE(s.find("(set (reg:SI 74) (reg:SI 64 hi))"), std::string::npos) << s;
    const auto it = neg->sideband.reg_renumber.find(74);
    ASSERT_NE(it, neg->sideband.reg_renumber.end());
    EXPECT_EQ(it->second, 3);
  }
}

TEST_F(InvertReloadTest, RewritesNestedSpilledEquivMemBasesInRegEquivNotes) {
  // Mirrors `reload1.c:1980-1988`: when a spilled `REG_EQUIV (MEM)` pseudo `rP`
  // is folded out of a reload, any nested occurrence of that exact `MEM` inside
  // another insn's `REG_EQUIV`/`REG_EQUAL (MEM ...)` address within `rP`'s live
  // segment is restored to `(reg:SI rP)` without modifying `rP`'s own top-level
  // `REG_EQUIV (MEM)` (positive). An unrelated nested `MEM` at a different
  // offset, a post-death `REG_EQUIV` note after `REG_DEAD (mem ...)`, and a
  // second block after a killed `REG_EQUIV (MEM)` fold are left untouched
  // (negatives).
  CompilationProfile o1_prof;
  o1_prof.optimize_level = 1;
  o1_prof.c_flags = {"-O1", "-mips2"};

  auto run_case = [&](int64_t nested_off, bool add_post_death_and_other_block) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.max_regno = 76;
    cfg.sideband.reg_renumber[72] = 32;
    cfg.sideband.reg_renumber[73] = 44;
    cfg.sideband.reg_renumber[74] = 34;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 12 t4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80))))");
    b0.AddPatternOnly(
        absl::StrFormat("(set (reg:SF 72) (float_truncate:SF (reg:DF 73))) "
                        "(expr_list:REG_EQUIV (mem:SF (plus:SI (mem:SI (plus:SI (reg:SI 29 sp) "
                        "(const_int %d))) (const_int 4))) (nil))",
                        static_cast<int>(nested_off)));
    b0.AddPatternOnly(
        "(set (mem:SF (plus:SI (reg:SI 12 t4) (const_int 4))) (reg:SF 72)) "
        "(expr_list:REG_DEAD (reg:SF 72) "
        "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80))) (nil)))");
    if (add_post_death_and_other_block) {
      b0.successors = {1};
      b0.AddPatternOnly(
          "(set (reg:SF 74) (float_truncate:SF (reg:DF 73))) "
          "(expr_list:REG_EQUIV (mem:SF (plus:SI (mem:SI (plus:SI (reg:SI 29 sp) "
          "(const_int 80))) (const_int 8))) (nil))");
    } else {
      b0.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
      b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    }
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks.push_back(std::move(b0));
    if (add_post_death_and_other_block) {
      RtlBasicBlock b1;
      b1.id = 1;
      b1.has_label = true;
      b1.predecessors = {0};
      b1.AddPatternOnly(
          "(set (reg:SF 74) (float_truncate:SF (reg:DF 73))) "
          "(expr_list:REG_EQUIV (mem:SF (plus:SI (mem:SI (plus:SI (reg:SI 29 sp) "
          "(const_int 80))) (const_int 12))) (nil))");
      b1.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
      b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
      b1.SyncRtlInsnsFromInstructions();
      cfg.rpo_blocks.push_back(std::move(b1));
    }
    return InvertReload(cfg, o1_prof);
  };

  auto find_float_trunc_equiv_base = [](const RtlBasicBlock& blk,
                                        int dest_regno) -> std::optional<RtlExpr> {
    for (const std::string& insn : blk.instructions) {
      const auto pn = ParsePatternAndNotes(insn);
      if (!pn.ok() || !pn->pattern.IsSet() || pn->pattern.SetSrc().op != RtlOp::kFloatTruncate ||
          !pn->pattern.SetDest().IsReg() || pn->pattern.SetDest().RegNo() != dest_regno) {
        continue;
      }
      for (const RtlRegNote& note : pn->reg_notes) {
        if (note.kind == RtlMachineMode::kRegEquiv && note.datum.op == RtlOp::kMem &&
            note.datum.children.size() == 1 && note.datum.children[0].op == RtlOp::kPlus &&
            note.datum.children[0].children.size() == 2) {
          return note.datum.children[0].children[0];
        }
      }
    }
    return std::nullopt;
  };

  // Positive: nested `[sp+80]` within `rP`'s live segment rewrites to `rP`,
  // while `rP`'s own def keeps its top-level `REG_EQUIV (mem:SI ...)`.
  {
    const auto pos = run_case(/*nested_off=*/80, /*add_post_death_and_other_block=*/false);
    ASSERT_TRUE(pos.ok()) << pos.status();
    const auto base = find_float_trunc_equiv_base(pos->rpo_blocks[0], 72);
    ASSERT_TRUE(base.has_value()) << pos->FormatSummary();
    ASSERT_TRUE(base->IsPseudoReg()) << pos->FormatSummary();
    const int p = base->RegNo();
    EXPECT_NE(pos->FormatSummary().find(absl::StrFormat("(set (reg:SI %d) (mem:SI", p)),
              std::string::npos)
        << pos->FormatSummary();
    EXPECT_NE(pos->FormatSummary().find("REG_EQUIV (mem:SI"), std::string::npos)
        << pos->FormatSummary();
  }

  // Negative 1: unrelated nested `[sp+88]` stays a `MEM` expression.
  {
    const auto neg = run_case(/*nested_off=*/88, /*add_post_death_and_other_block=*/false);
    ASSERT_TRUE(neg.ok()) << neg.status();
    const auto base = find_float_trunc_equiv_base(neg->rpo_blocks[0], 72);
    ASSERT_TRUE(base.has_value()) << neg->FormatSummary();
    EXPECT_EQ(base->op, RtlOp::kMem) << neg->FormatSummary();
  }

  // Negative 2: after `REG_DEAD (mem:SI (+ sp 80))` kills `rP` in `B0`, neither
  // a post-death `REG_EQUIV` note in `B0` nor a `REG_EQUIV` note in `B1` is
  // overwritten with the dead pseudo `rP`.
  {
    const auto scoped = run_case(/*nested_off=*/80, /*add_post_death_and_other_block=*/true);
    ASSERT_TRUE(scoped.ok()) << scoped.status();
    const auto live_base = find_float_trunc_equiv_base(scoped->rpo_blocks[0], 72);
    ASSERT_TRUE(live_base.has_value()) << scoped->FormatSummary();
    EXPECT_TRUE(live_base->IsPseudoReg()) << scoped->FormatSummary();
    const auto post_death_base = find_float_trunc_equiv_base(scoped->rpo_blocks[0], 74);
    ASSERT_TRUE(post_death_base.has_value()) << scoped->FormatSummary();
    EXPECT_EQ(post_death_base->op, RtlOp::kMem) << scoped->FormatSummary();
    const auto other_blk_base = find_float_trunc_equiv_base(scoped->rpo_blocks[1], 74);
    ASSERT_TRUE(other_blk_base.has_value()) << scoped->FormatSummary();
    EXPECT_EQ(other_blk_base->op, RtlOp::kMem) << scoped->FormatSummary();
  }
}

TEST_F(InvertReloadTest, RestoresTailSpilledDiGroupsWithDisjointRegEquivRiderPositiveAndNegative) {
  // Mirrors `local-alloc.c:1598-1623` (`qty_compare_1`) + `reload1.c:1710-1741,
  // 3591-3711` (`TryAttachSpilledRegEquivRidersToTailGroups`): when two
  // overlapping single-block tail-spilled `DImode` pseudos (`p_early` at
  // `[sp+16]`, longer span/lower `qty_pri`; `p_late` at `[sp+24]`, shorter
  // span/higher `qty_pri`, equal uses) compete for unoccupied spill pairs
  // `8:9` and `10:11`, a disjoint unallocated `REG_EQUIV (mem:SI (+ sp 48))`
  // pseudo `q` attaches to `p_late`'s group (`uses` raised above `p_early`),
  // assigning `p_late` & `q` to `8` and `p_early` to `10` (positive). When `q`
  // overlaps `p_late`, `q` is NOT attached and stays unallocated while
  // `p_early` / `p_late` take ascending `8` / `10` (negative).
  CompilationProfile o1_prof;
  o1_prof.optimize_level = 1;
  o1_prof.c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"};

  auto run_case = [&](bool q_overlaps_p_late) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 16;
    cfg.sideband.outgoing_args_size = 16;

    // Occupy every non-spill GPR `2..7, 12..25` (except `2, 4` explicit ABI
    // regs) with a high-use (`>= 10` refs) pseudo live across the entire block
    // so `unoccupied_spill_hrs == {8, 9, 10, 11}` and `non_spill_ranks.min_even_pair`
    // exceeds both tail-spill groups.
    int next_p = 72;
    std::vector<int> occ_pseudos;
    for (int hr = 2; hr <= 25; ++hr) {
      if (hr == 2 || hr == 4 || (hr >= 8 && hr <= 11)) continue;
      cfg.sideband.reg_renumber[next_p] = hr;
      occ_pseudos.push_back(next_p++);
    }
    cfg.sideband.max_regno = next_p + 2;

    RtlBasicBlock b0;
    b0.id = 0;
    for (int p : occ_pseudos) {
      b0.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (reg:SI 4 a0))", p));
    }

    // Disjoint `REG_EQUIV (mem:SI (+ sp 48))` load/use BEFORE `p_late` (positive),
    // or started before `p_late` and kept alive past `p_late` (negative).
    if (!q_overlaps_p_late) {
      b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))))");
      b0.AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI 8 t0))) "
                          "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) "
                          "(nil))",
                          occ_pseudos[0], occ_pseudos[0]));
    } else {
      b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))))");
    }

    // `p_early` (`[sp+16]`, 4 refs: birth here, 3 uses near bottom -> longer
    // span, lower `qty_pri`).
    b0.AddPatternOnly(
        absl::StrFormat("(set (reg:DI 8 t0) (sign_extend:DI (reg:SI %d)))", occ_pseudos[1]));
    b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:DI 8 t0))");

    // `p_late` (`[sp+24]`, 4 refs: birth here, 3 uses shortly after -> shorter
    // span, higher `qty_pri`, overlaps `p_early`).
    b0.AddPatternOnly(
        absl::StrFormat("(set (reg:DI 10 t2) (sign_extend:DI (reg:SI %d)))", occ_pseudos[2]));
    b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:DI 10 t2))");

    // Read `p_late` (`[sp+24]`) early so `span(p_late) < span(p_early)`.
    for (int u = 0; u < 3; ++u) {
      b0.AddPatternOnly("(set (reg:DI 10 t2) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))))");
      b0.AddPatternOnly(absl::StrFormat(
          "(set (reg:SI %d) (plus:SI (reg:SI %d) (subreg:SI (reg:DI 10 t2) 1)))%s", occ_pseudos[0],
          occ_pseudos[0],
          (u == 2 ? " (expr_list:REG_DEAD (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))) (nil))"
                  : "")));
    }

    if (q_overlaps_p_late) {
      b0.AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI 8 t0))) "
                          "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) "
                          "(nil))",
                          occ_pseudos[0], occ_pseudos[0]));
    }

    // Extra uses of non-spill occupants between `p_late` death and `p_early`
    // death so `span(p_early) >> span(p_late)` and every non-spill occupant has
    // >= 10 refs.
    for (int rep = 0; rep < 4; ++rep) {
      for (int p : occ_pseudos) {
        b0.AddPatternOnly(
            absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (const_int 1)))", p, p));
      }
    }

    // Read `p_early` (`[sp+16]`) after padding.
    for (int u = 0; u < 3; ++u) {
      b0.AddPatternOnly("(set (reg:DI 8 t0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))))");
      b0.AddPatternOnly(absl::StrFormat(
          "(set (reg:SI %d) (plus:SI (reg:SI %d) (subreg:SI (reg:DI 8 t0) 1)))%s", occ_pseudos[1],
          occ_pseudos[1],
          (u == 2 ? " (expr_list:REG_DEAD (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))) (nil))"
                  : "")));
    }

    int acc = occ_pseudos[0];
    for (size_t fi = 1; fi < occ_pseudos.size(); ++fi) {
      b0.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI %d)))", acc,
                                        acc, occ_pseudos[fi]));
    }
    b0.AddPatternOnly(absl::StrFormat("(set (reg/i:SI 2 v0) (reg:SI %d))", acc));
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks.push_back(std::move(b0));
    return InvertReload(cfg, o1_prof);
  };

  auto find_reconstructed_pseudos = [](const RtlControlFlowGraph& out) {
    int p_q = -1;
    int p_early = -1;
    int p_late = -1;
    for (const std::string& insn : out.rpo_blocks[0].instructions) {
      const auto pn = ParsePatternAndNotes(insn);
      if (!pn.ok() || !pn->pattern.IsSet() || !pn->pattern.SetDest().IsPseudoReg()) continue;
      if (pn->pattern.SetDest().mode == RtlMachineMode::kSI &&
          pn->pattern.SetSrc().op == RtlOp::kMem) {
        p_q = pn->pattern.SetDest().RegNo();
      } else if (pn->pattern.SetDest().mode == RtlMachineMode::kDI &&
                 pn->pattern.SetSrc().op == RtlOp::kSignExtend &&
                 pn->pattern.SetSrc().children.size() == 1 &&
                 pn->pattern.SetSrc().children[0].IsPseudoReg()) {
        if (pn->pattern.SetSrc().children[0].RegNo() == 73) {
          p_early = pn->pattern.SetDest().RegNo();
        } else if (pn->pattern.SetSrc().children[0].RegNo() == 74) {
          p_late = pn->pattern.SetDest().RegNo();
        }
      }
    }
    return std::tuple<int, int, int>(p_q, p_early, p_late);
  };

  // Positive: disjoint `q` rides on `p_late` -> `p_late` & `q` get `8`, `p_early` gets `10`.
  {
    const auto pos = run_case(/*q_overlaps_p_late=*/false);
    ASSERT_TRUE(pos.ok()) << pos.status();
    const auto [p_q, p_early, p_late] = find_reconstructed_pseudos(*pos);
    ASSERT_GE(p_q, 72) << pos->FormatSummary();
    ASSERT_GE(p_early, 72) << pos->FormatSummary();
    ASSERT_GE(p_late, 72) << pos->FormatSummary();
    ASSERT_TRUE(pos->sideband.reg_renumber.contains(p_q)) << pos->FormatSummary();
    ASSERT_TRUE(pos->sideband.reg_renumber.contains(p_early)) << pos->FormatSummary();
    ASSERT_TRUE(pos->sideband.reg_renumber.contains(p_late)) << pos->FormatSummary();
    EXPECT_EQ(pos->sideband.reg_renumber.at(p_q), 8) << pos->FormatSummary();
    EXPECT_EQ(pos->sideband.reg_renumber.at(p_late), 8) << pos->FormatSummary();
    EXPECT_EQ(pos->sideband.reg_renumber.at(p_early), 10) << pos->FormatSummary();
  }

  // Negative: overlapping `q` cannot ride on `p_late` -> `q` stays unallocated,
  // `p_early` gets `8` and `p_late` gets `10`.
  {
    const auto neg = run_case(/*q_overlaps_p_late=*/true);
    ASSERT_TRUE(neg.ok()) << neg.status();
    const auto [p_q, p_early, p_late] = find_reconstructed_pseudos(*neg);
    ASSERT_GE(p_q, 72) << neg->FormatSummary();
    ASSERT_GE(p_early, 72) << neg->FormatSummary();
    ASSERT_GE(p_late, 72) << neg->FormatSummary();
    EXPECT_FALSE(neg->sideband.reg_renumber.contains(p_q)) << neg->FormatSummary();
    ASSERT_TRUE(neg->sideband.reg_renumber.contains(p_early)) << neg->FormatSummary();
    ASSERT_TRUE(neg->sideband.reg_renumber.contains(p_late)) << neg->FormatSummary();
    EXPECT_EQ(neg->sideband.reg_renumber.at(p_early), 8) << neg->FormatSummary();
    EXPECT_EQ(neg->sideband.reg_renumber.at(p_late), 10) << neg->FormatSummary();
  }
}

TEST_F(InvertReloadTest, ReconstructsAlteredGprSubregOnlyForLiveDiPseudoPositiveAndNegative) {
  // Mirrors `reload.c:4533, 5055` (`alter_subreg`) + `reload1.c:emit_reload_insns`:
  // cross-bank GPR<->FPR reload folding reconstructs `(subreg:SF/DF (reg:DI p) w)`
  // only when `p` is actually live at the reload site (read before any
  // overwriting def or call clobber on call-used regs).
  CompilationProfile o1_prof;
  o1_prof.optimize_level = 1;
  o1_prof.c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"};

  // Positive + Negative 1 (fresh overwrite before read): `r80` (`reg_renumber=18`)
  // is ONLY born at `(set (reg:DI 80) (plus:DI (reg/v:DI 18 s2) (reg:DI 81)))`,
  // so the earlier FPR output reload to `(reg:DF 18 s2)` MUST remain bare
  // `(reg:DF 18 s2)` (negative), whereas the later FPR input reload from
  // `(reg:DF 18 s2)` while `r80` is live MUST reconstruct
  // `(subreg:DF (reg:DI 80) 0)` (positive). Meanwhile `r82` (`reg_renumber=2`)
  // dies before the call, so the post-call `(set (reg:SF 2 v0) (reg:SF 32 $f0))`
  // MUST NOT hijack dead pre-call `r82` (negative 2).
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kGreg;
  cfg.sideband.frame_pointer_needed = false;
  cfg.sideband.frame_size_bytes = 0;
  cfg.sideband.outgoing_args_size = 16;
  cfg.sideband.reg_renumber[80] = 18;
  cfg.sideband.reg_renumber[81] = 4;
  cfg.sideband.reg_renumber[82] = 2;
  cfg.sideband.reg_renumber[83] = 52;
  cfg.sideband.reg_renumber[84] = 54;
  cfg.sideband.reg_renumber[85] = 56;
  cfg.sideband.max_regno = 86;

  RtlBasicBlock b0;
  b0.id = 0;
  b0.AddPatternOnly("(set (reg:DF 34 $f2) (plus:DF (reg:DF 83) (reg:DF 84)))");
  b0.AddPatternOnly("(set (reg:DF 18 s2) (reg:DF 34 $f2))");
  b0.AddPatternOnly("(set (reg:DI 82) (reg:DI 81))");
  b0.AddPatternOnly(
      "(set (reg:DI 81) (ior:DI (reg:DI 81) (reg:DI 82))) "
      "(expr_list:REG_DEAD (reg:DI 82) (nil))");
  b0.AddPatternOnly(
      "(set (reg:DI 80) (plus:DI (reg/v:DI 18 s2) (reg:DI 81))) "
      "(expr_list:REG_DEAD (reg/v:DI 18 s2) (expr_list:REG_DEAD (reg:DI 81) (nil)))");
  b0.AddPatternOnly("(set (reg:DF 36 $f4) (reg:DF 18 s2))");
  b0.AddPatternOnly(
      "(set (reg:DF 85) (plus:DF (reg:DF 85) (reg:DF 36 $f4))) "
      "(expr_list:REG_DEAD (reg:DF 36 $f4) (nil))");
  b0.AddPatternOnly(
      "(parallel[ (set (reg:DF 32 $f0) (call (mem:SI (symbol_ref:SI (\"Helper\"))) "
      "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
  b0.AddPatternOnly(
      "(set (reg:SF 32 $f0) (float_truncate:SF (reg:DF 32 $f0))) "
      "(expr_list:REG_DEAD (reg:DF 32 $f0) (nil))");
  b0.AddPatternOnly("(set (reg:SF 2 v0) (reg:SF 32 $f0))");
  b0.AddPatternOnly("(set (reg:DF 38 $f6) (reg:DF 18 s2))");
  b0.AddPatternOnly(
      "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 85) (reg:DF 38 $f6))) "
      "(expr_list:REG_DEAD (reg:DI 80) (expr_list:REG_DEAD (reg:DF 38 $f6) (nil)))");
  b0.AddPatternOnly("(use (reg/i:DF 32 $f0))");
  b0.AddPatternOnly("(use (reg:SI 2 v0))");
  b0.SyncRtlInsnsFromInstructions();
  cfg.rpo_blocks.push_back(std::move(b0));

  const auto out = InvertReload(cfg, o1_prof);
  ASSERT_TRUE(out.ok()) << out.status();
  bool saw_bare_s2_df_def = false;
  int subreg_df_r80_reads = 0;
  bool saw_bare_v0_sf_def = false;
  bool saw_bad_r82_subreg = false;
  bool saw_bad_r80_subreg_def = false;
  for (const std::string& insn : out->rpo_blocks[0].instructions) {
    const auto pn = ParsePatternAndNotes(insn);
    ASSERT_TRUE(pn.ok()) << insn;
    if (pn->pattern.IsSet()) {
      const RtlExpr& dst = pn->pattern.SetDest();
      const RtlExpr& src = pn->pattern.SetSrc();
      if (dst.IsHardReg() && dst.RegNo() == 18 && dst.mode == RtlMachineMode::kDF &&
          src.op == RtlOp::kPlus) {
        saw_bare_s2_df_def = true;
      }
      if (dst.IsSubreg() && !dst.children.empty() && dst.children[0].IsPseudoReg() &&
          dst.children[0].RegNo() == 80 && src.op == RtlOp::kPlus) {
        saw_bad_r80_subreg_def = true;
      }
      if (dst.IsHardReg() && dst.RegNo() == 2 && dst.mode == RtlMachineMode::kSF &&
          src.op == RtlOp::kFloatTruncate) {
        saw_bare_v0_sf_def = true;
      }
      src.Visit([&](const RtlExpr& n) {
        if (n.IsSubreg() && n.mode == RtlMachineMode::kDF && !n.children.empty() &&
            n.children[0].IsPseudoReg() && n.children[0].RegNo() == 80) {
          ++subreg_df_r80_reads;
        }
      });
    }
    pn->pattern.Visit([&](const RtlExpr& n) {
      if (n.IsSubreg() && !n.children.empty() && n.children[0].IsPseudoReg() &&
          n.children[0].RegNo() == 82) {
        saw_bad_r82_subreg = true;
      }
    });
  }
  EXPECT_TRUE(saw_bare_s2_df_def) << out->FormatSummary();
  EXPECT_FALSE(saw_bad_r80_subreg_def) << out->FormatSummary();
  EXPECT_EQ(subreg_df_r80_reads, 2) << out->FormatSummary();
  EXPECT_TRUE(saw_bare_v0_sf_def) << out->FormatSummary();
  EXPECT_FALSE(saw_bad_r82_subreg) << out->FormatSummary();
}

TEST_F(InvertReloadTest, ModePunnedEightByteSpillAndDeletedOutputReloadIntermediateReader) {
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000"}};

  // Part 1 (`reload1.c:2941-2970`): same-size cross-bank 8-byte spill slot
  // `[sp+16]` (`frame_size_bytes = 8, outgoing_args_size = 16`) written in
  // `DFmode` and read in `DImode` reconstructs a single spilled pseudo with a
  // `(subreg:DI (reg:DF p) 0)` read (or vice versa) and leaves no bare stack
  // `[sp+16]` reference.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.reg_renumber[80] = 44;
    cfg.sideband.max_regno = 81;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:DF 32 $f0) (plus:DF (reg:DF 80) (reg:DF 80)))");
    b0.AddPatternOnly("(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:DF 32 $f0))");
    b0.AddPatternOnly("(use (mem:DF (plus:SI (reg:SI 29 sp) (const_int 16))))");
    b0.AddPatternOnly("(set (reg:DI 2 v0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))))");
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks.push_back(std::move(b0));

    const auto out = InvertReload(cfg, o1_prof);
    ASSERT_TRUE(out.ok()) << out.status();
    bool saw_mode_pun_subreg = false;
    bool saw_sp16_mem = false;
    for (const std::string& insn : out->rpo_blocks[0].instructions) {
      if (insn.find("(const_int 16)") != std::string::npos) {
        saw_sp16_mem = true;
      }
      if (insn.find("(subreg:DI (reg:DF") != std::string::npos ||
          insn.find("(subreg:DF (reg:DI") != std::string::npos) {
        saw_mode_pun_subreg = true;
      }
    }
    EXPECT_FALSE(saw_sp16_mem) << out->FormatSummary();
    EXPECT_TRUE(saw_mode_pun_subreg) << out->FormatSummary();
  }

  // Part 2 (`reload1.c:6890-6925`, `5534-5560`): when a deleted-output-reload
  // chain on `$8 t0` includes an intermediate pure reader `(set r82 (xor $8
  // r81))` without `REG_DEAD $8` between the root def and the RMW output-reload
  // store into spill slot `[sp+20]`, `TryFoldDeletedOutputReloadChain` folds
  // both the root def AND the intermediate pure reader to the spilled pseudo
  // (positive). When the intermediate insn carries `(REG_DEAD (reg:SI 8 t0))`,
  // it must NOT fold across the death (negative).
  auto run_reader_chain = [&](bool intermediate_has_dead) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.reg_renumber[80] = 4;
    cfg.sideband.reg_renumber[81] = 5;
    cfg.sideband.reg_renumber[82] = 9;
    cfg.sideband.max_regno = 83;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 80) (const_int 1)))");
    b0.AddPatternOnly(intermediate_has_dead
                          ? "(set (reg:SI 82) (xor:SI (reg:SI 8 t0) (reg:SI 81))) "
                            "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))"
                          : "(set (reg:SI 82) (xor:SI (reg:SI 8 t0) (reg:SI 81)))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (const_int 3)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 8 t0))");
    b0.AddPatternOnly("(set (reg:SI 10 t2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 82) (reg:SI 10 t2))) "
        "(expr_list:REG_DEAD (reg:SI 82) (expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) "
        "(const_int 20))) (nil)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks.push_back(std::move(b0));

    return InvertReload(cfg, o1_prof);
  };

  {
    const auto pos = run_reader_chain(/*intermediate_has_dead=*/false);
    ASSERT_TRUE(pos.ok()) << pos.status();
    bool saw_bare_t0_in_xor = false;
    for (const std::string& insn : pos->rpo_blocks[0].instructions) {
      if (insn.find("(xor:SI") != std::string::npos &&
          insn.find("(reg:SI 8 t0)") != std::string::npos) {
        saw_bare_t0_in_xor = true;
      }
    }
    EXPECT_FALSE(saw_bare_t0_in_xor) << pos->FormatSummary();
  }
  {
    const auto neg = run_reader_chain(/*intermediate_has_dead=*/true);
    ASSERT_TRUE(neg.ok()) << neg.status();
    bool saw_bare_t0_in_xor = false;
    for (const std::string& insn : neg->rpo_blocks[0].instructions) {
      if (insn.find("(xor:SI") != std::string::npos &&
          insn.find("(reg:SI 8 t0)") != std::string::npos) {
        saw_bare_t0_in_xor = true;
      }
    }
    EXPECT_TRUE(saw_bare_t0_in_xor) << neg->FormatSummary();
  }
}

TEST_F(InvertReloadTest, CombineStaleRefTieBlockerRestoresPass2TailSpillAndLiftsOccupantRefs) {
  // Mirrors `combine.c:55-58` (`reg_n_refs` not decremented when `combine`
  // folds an expression) + `reload1.c:3606` (`order_regs_for_reload`): when an
  // occupied non-spill hard reg (`$10 t2`, holding `r80`) has post-combine
  // static `orig_uses <= max_group_uses` so `(orig_uses, 10) <= (grp.uses, 11)`
  // tie-blocks re-attaching a Pass-2 tail-spilled pseudo onto spill reg `$11`,
  // `InvertReload` excludes the tie-blocking `$10` to re-attach the tail-spilled
  // pseudo to `$11` AND lifts `r80`'s `reg_n_refs` above `grp.uses` (positive).
  // When `$10` already has strictly more static uses than `grp.uses` (4 > 2),
  // `r80`'s `reg_n_refs` stays at its exact static count (negative).
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000"}};
  auto run_case = [&](bool extra_r80_uses) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.outgoing_args_size = 16;
    // Occupy all GPRs `2..25` except `$11 t3` (the single spill reg):
    // `$10 t2` (`r80`) has 2 refs (tie-blocking `$11`) or 4 refs (non-blocking),
    // while all other occupied GPRs have 4+ refs.
    cfg.sideband.reg_renumber[80] = 10;
    int next_p = 81;
    std::vector<int> high_use_hrs;
    for (int hr = 2; hr <= 25; ++hr) {
      if (hr == 10 || hr == 11) continue;
      high_use_hrs.push_back(hr);
      cfg.sideband.reg_renumber[next_p++] = hr;
    }
    cfg.sideband.max_regno = next_p;

    RtlBasicBlock b0;
    b0.id = 0;
    for (size_t idx = 0; idx < high_use_hrs.size(); ++idx) {
      const int p = 81 + static_cast<int>(idx);
      b0.AddPatternOnly(absl::StrCat("(set (reg:SI ", p, ") (const_int ", idx + 1, "))"));
      b0.AddPatternOnly(
          absl::StrCat("(set (reg:SI ", p, ") (plus:SI (reg:SI ", p, ") (const_int 1)))"));
      b0.AddPatternOnly(
          absl::StrCat("(set (reg:SI ", p, ") (plus:SI (reg:SI ", p, ") (const_int 2)))"));
    }
    b0.AddPatternOnly("(set (reg:SI 80) (const_int 42))");
    if (extra_r80_uses) {
      b0.AddPatternOnly("(set (reg:SI 80) (plus:SI (reg:SI 80) (const_int 1)))");
    }
    // Proven spill slot `[sp+20]` using spill reg `$11 t3` (2 uses: 1 def + 1 use),
    // live while ALL other occupied GPRs (`2..10, 12..25`) are simultaneously live.
    b0.AddPatternOnly("(set (reg:SI 11 t3) (plus:SI (reg:SI 81) (reg:SI 82)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 11 t3))");
    b0.AddPatternOnly("(set (reg:SI 11 t3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    b0.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_spill_out\"))) (reg:SI 11 t3)) "
        "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (nil))");
    b0.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_sink80\"))) (reg:SI 80)) "
        "(expr_list:REG_DEAD (reg:SI 80) (nil))");
    for (size_t idx = 0; idx < high_use_hrs.size(); ++idx) {
      const int p = 81 + static_cast<int>(idx);
      b0.AddPatternOnly(absl::StrCat("(set (mem:SI (symbol_ref:SI (\"g_u", idx, "\"))) (reg:SI ", p,
                                     ")) (expr_list:REG_DEAD (reg:SI ", p, ") (nil))"));
    }
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks.push_back(std::move(b0));

    return InvertReload(cfg, o1_prof);
  };

  auto find_pseudo_on_hr = [](const RtlControlFlowGraph& cfg, int target_hr) -> int {
    for (const auto& [p, hr] : cfg.sideband.reg_renumber) {
      if (p >= kMipsFirstPseudoRegister && hr == target_hr) {
        return p;
      }
    }
    return -1;
  };

  // Positive: `$10` had static `orig_uses = 2 <= (2, 11)` -> tail-spilled pseudo
  // re-attaches to `$11` AND `$10`'s occupant gets `reg_n_refs > 2`.
  {
    const auto pos = run_case(/*extra_r80_uses=*/false);
    ASSERT_TRUE(pos.ok()) << pos.status();
    const int p_on_11 = find_pseudo_on_hr(*pos, 11);
    const int p_on_10 = find_pseudo_on_hr(*pos, 10);
    EXPECT_GE(p_on_11, kMipsFirstPseudoRegister) << pos->FormatSummary();
    ASSERT_GE(p_on_10, kMipsFirstPseudoRegister) << pos->FormatSummary();
    EXPECT_GT(pos->sideband.reg_n_refs.at(p_on_10), 2) << pos->FormatSummary();
  }

  // Negative: `$10` already has 4 static uses (`> 2`) -> no stale-ref inflation.
  {
    const auto neg = run_case(/*extra_r80_uses=*/true);
    ASSERT_TRUE(neg.ok()) << neg.status();
    const int p_on_11 = find_pseudo_on_hr(*neg, 11);
    const int p_on_10 = find_pseudo_on_hr(*neg, 10);
    EXPECT_GE(p_on_11, kMipsFirstPseudoRegister) << neg->FormatSummary();
    ASSERT_GE(p_on_10, kMipsFirstPseudoRegister) << neg->FormatSummary();
    EXPECT_EQ(neg->sideband.reg_n_refs.at(p_on_10), 4) << neg->FormatSummary();
  }
}

TEST_F(InvertReloadTest, FoldSpilledConstDoubleReloadsMatchesDominatedCrossBlockOrphanRegDead) {
  // Mirrors `reload1.c:541-595, 1917-1929` and `flow.c:2504-2555`: when a
  // spilled `REG_EQUIV (const_double:SF ...)` pseudo (`r90`) is rematerialized
  // into a spill FPR (`$f14 = 46`) in a dominating block `B0` (no `REG_DEAD`)
  // and again in a strictly dominated block `B2` carrying orphan
  // `REG_DEAD (reg:SF 90)`, `FoldSpilledConstDoubleReloads` emits ONE
  // `REG_EQUIV` def for `r90` in `B0` and reuses `r90` in `B2` without a
  // duplicate def, while refusing to reuse dead `r90` in:
  //   (a) a same-block post-death reload after `REG_DEAD (reg:SF 90)` in `B2`,
  //   (b) a loop-backedge block `B3` reaching `B2` only through `B0`,
  // and preferring a same-block later orphan `r91` over a strictly downstream
  // orphan `r92` in `B2`.
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}, {}};

  auto count_const_double_defs_for = [](const RtlBasicBlock& blk, int pseudo) {
    int count = 0;
    for (const std::string& insn : blk.instructions) {
      auto parsed = ParsePatternAndNotes(insn);
      if (parsed.ok() && parsed->pattern.IsSet() && parsed->pattern.SetDest().IsPseudoReg() &&
          parsed->pattern.SetDest().RegNo() == pseudo &&
          parsed->pattern.SetSrc().op == RtlOp::kConstDouble) {
        ++count;
      }
    }
    return count;
  };
  auto block_uses_pseudo = [](const RtlBasicBlock& blk, int pseudo) {
    for (const std::string& insn : blk.instructions) {
      auto parsed = ParsePatternAndNotes(insn);
      if (parsed.ok() && parsed->pattern.IsSet() && parsed->pattern.SetSrc().ContainsReg(pseudo)) {
        return true;
      }
    }
    return false;
  };
  auto count_uses_of_pseudo_in_block = [](const RtlBasicBlock& blk, int pseudo) {
    int count = 0;
    for (const std::string& insn : blk.instructions) {
      auto parsed = ParsePatternAndNotes(insn);
      if (parsed.ok() && parsed->pattern.IsSet() && parsed->pattern.SetSrc().ContainsReg(pseudo)) {
        ++count;
      }
    }
    return count;
  };

  // Subtest 1: Cross-block dominating orphan reclaim (`B0` -> `B2` with
  // `REG_DEAD 90`), plus (a) same-block post-death reload in `B2` after
  // `REG_DEAD 90`, and (b) loop-backedge post-death block `B3 -> B0` reaching
  // `B2` only through `cand_def_b = B0` — NEITHER post-death reload may reuse
  // dead `r90`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.max_regno = 91;
    cfg.sideband.reg_renumber = {
        {72, 6}, {73, 48}, {74, 50}, {75, 52}, {76, 54}, {77, 56},
    };
    cfg.rpo_blocks.resize(5);

    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.has_label = true;
    b0.successors = {1, 2};
    b0.AddPatternOnly("(set (reg:SF 46 $f14) (reg:SF 72))");
    b0.AddPatternOnly("(set (reg:SF 73) (plus:SF (reg:SF 73) (reg:SF 46 $f14)))");
    b0.AddPatternOnly("(set (reg:SF 46 $f14) (const_double:SF (cc0) 0 0))");
    b0.AddPatternOnly("(set (reg:SF 74) (plus:SF (reg:SF 73) (reg:SF 46 $f14)))");
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L2) (pc)))");
    b0.SyncRtlInsnsFromInstructions();

    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.successors = {2};
    b1.AddPatternOnly("(set (reg:SF 74) (plus:SF (reg:SF 74) (reg:SF 73)))");
    b1.SyncRtlInsnsFromInstructions();

    // B2: first reload dies with `REG_DEAD 90`; second reload in the SAME block
    // occurs AFTER `REG_DEAD 90` and must NOT reuse dead `r90`.
    auto& b2 = cfg.rpo_blocks[2];
    b2.id = 2;
    b2.has_label = true;
    b2.successors = {3, 4};
    b2.AddPatternOnly("(set (reg:SF 46 $f14) (const_double:SF (cc0) 0 0))");
    b2.AddPatternOnly(
        "(set (reg:SF 75) (plus:SF (reg:SF 74) (reg:SF 46 $f14))) "
        "(expr_list:REG_DEAD (reg:SF 90) (nil))");
    b2.AddPatternOnly("(set (reg:SF 46 $f14) (const_double:SF (cc0) 0 0))");
    b2.AddPatternOnly("(set (reg:SF 77) (plus:SF (reg:SF 75) (reg:SF 46 $f14)))");
    b2.AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) (label_ref L4) (pc)))");
    b2.SyncRtlInsnsFromInstructions();

    // B3: loop-backedge block `B3 -> B0` (reaches `B2` ONLY by re-entering
    // `cand_def_b = B0`!) must NOT reuse dead `r90`.
    auto& b3 = cfg.rpo_blocks[3];
    b3.id = 3;
    b3.successors = {0};
    b3.AddPatternOnly("(set (reg:SF 46 $f14) (const_double:SF (cc0) 0 0))");
    b3.AddPatternOnly("(set (reg:SF 76) (plus:SF (reg:SF 77) (reg:SF 46 $f14)))");
    b3.AddPatternOnly("(set (pc) (label_ref L0))");
    b3.SyncRtlInsnsFromInstructions();

    auto& b4 = cfg.rpo_blocks[4];
    b4.id = 4;
    b4.has_label = true;
    b4.AddPatternOnly("(set (reg/i:SF 32 $f0) (reg:SF 77))");
    b4.AddPatternOnly("(use (reg/i:SF 32 $f0))");
    b4.SyncRtlInsnsFromInstructions();

    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(cfg, o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();

    EXPECT_EQ(count_const_double_defs_for(lifted->rpo_blocks[0], 90), 1) << lifted->FormatSummary();
    EXPECT_TRUE(block_uses_pseudo(lifted->rpo_blocks[0], 90)) << lifted->FormatSummary();
    EXPECT_EQ(count_const_double_defs_for(lifted->rpo_blocks[2], 90), 0) << lifted->FormatSummary();
    // Positive + Negative (a): `B2` uses `r90` ONLY at the first consumer
    // (NOT at the same-block post-death reload after `REG_DEAD 90`).
    EXPECT_EQ(count_uses_of_pseudo_in_block(lifted->rpo_blocks[2], 90), 1)
        << lifted->FormatSummary();
    for (const std::string& insn : lifted->rpo_blocks[0].instructions) {
      auto parsed = ParsePatternAndNotes(insn);
      if (parsed.ok() && parsed->pattern.IsSet() && parsed->pattern.SetSrc().ContainsReg(90)) {
        const bool has_dead_90 = std::any_of(
            parsed->reg_notes.begin(), parsed->reg_notes.end(), [](const RtlRegNote& n) {
              return n.kind == RtlMachineMode::kRegDead && n.datum.IsPseudoReg() &&
                     n.datum.RegNo() == 90;
            });
        EXPECT_FALSE(has_dead_90) << insn;
      }
    }
    // Negative (b): loop-backedge block `B3 -> B0` must NOT reuse dead `r90`.
    EXPECT_FALSE(block_uses_pseudo(lifted->rpo_blocks[3], 90)) << lifted->FormatSummary();
  }

  // Subtest 2 (Case c): Same-block Reload 1 (no `REG_DEAD`) -> Reload 2
  // (`REG_DEAD 91`) in `B0`, alongside a strictly downstream `B1` carrying
  // `REG_DEAD 92`. `B0` Reload 1 must reclaim same-block `r91` (1 def in `B0`,
  // 2 uses in `B0`) rather than stealing downstream `r92` from `B1`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.max_regno = 93;
    cfg.sideband.reg_renumber = {
        {72, 6}, {73, 48}, {74, 50}, {75, 52}, {76, 54},
    };
    cfg.rpo_blocks.resize(2);

    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SF 46 $f14) (reg:SF 72))");
    b0.AddPatternOnly("(set (reg:SF 73) (plus:SF (reg:SF 73) (reg:SF 46 $f14)))");
    b0.AddPatternOnly("(set (reg:SF 46 $f14) (const_double:SF (cc0) 0 0))");
    b0.AddPatternOnly("(set (reg:SF 74) (plus:SF (reg:SF 73) (reg:SF 46 $f14)))");
    b0.AddPatternOnly("(set (reg:SF 46 $f14) (const_double:SF (cc0) 0 0))");
    b0.AddPatternOnly(
        "(set (reg:SF 75) (plus:SF (reg:SF 74) (reg:SF 46 $f14))) "
        "(expr_list:REG_DEAD (reg:SF 91) (nil))");
    b0.SyncRtlInsnsFromInstructions();

    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.AddPatternOnly("(set (reg:SF 46 $f14) (const_double:SF (cc0) 0 0))");
    b1.AddPatternOnly(
        "(set (reg:SF 76) (plus:SF (reg:SF 75) (reg:SF 46 $f14))) "
        "(expr_list:REG_DEAD (reg:SF 92) (nil))");
    b1.AddPatternOnly("(set (reg/i:SF 32 $f0) (reg:SF 76))");
    b1.AddPatternOnly("(use (reg/i:SF 32 $f0))");
    b1.SyncRtlInsnsFromInstructions();

    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(cfg, o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_EQ(count_const_double_defs_for(lifted->rpo_blocks[0], 91), 1) << lifted->FormatSummary();
    EXPECT_EQ(count_uses_of_pseudo_in_block(lifted->rpo_blocks[0], 91), 2)
        << lifted->FormatSummary();
    EXPECT_EQ(count_const_double_defs_for(lifted->rpo_blocks[0], 92), 0) << lifted->FormatSummary();
    EXPECT_EQ(count_const_double_defs_for(lifted->rpo_blocks[1], 92), 1) << lifted->FormatSummary();
    EXPECT_TRUE(block_uses_pseudo(lifted->rpo_blocks[1], 92)) << lifted->FormatSummary();
  }
}

// Cluster 1 (`ComputeCallCrossingPseudos` + `RestoreSpilledRegEquivSpillRegOccupants`):
// A multi-block spilled pseudo whose live range crosses a `CALL_INSN` cannot be
// allocated to a call-used proven spill reg (`flow.c:1356-1651`, `global.c:614-775`),
// so a `REG_EQUIV (const_int)` pseudo MUST NOT be spuriously attached onto that
// call-used spill reg (positive). Without the call, the same multi-block spilled
// pseudo threatens the call-used spill reg and the `const_equiv` rider DOES attach
// (negative).
TEST_F(InvertReloadTest,
       ComputeCallCrossingPseudosPreventsMultiBlockCallCrossingThreatOnCallUsedSpillReg) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-Wa,-g"}, {}};

  auto make_cfg = [](bool include_call) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.is_leaf_function = !include_call;
    cfg.sideband.outgoing_args_size = include_call ? 16 : 0;
    cfg.sideband.frame_size_bytes = 16;
    cfg.sideband.saved_gpr_regnos = include_call
                                        ? std::vector<int>{16, 17, 18, 19, 20, 21, 22, 23, 31}
                                        : std::vector<int>{16, 17, 18, 19, 20, 21, 22, 23};
    // Occupy every allocatable GPR in `2..25` except proven spill reg `14 t6`
    // (explicitly used in `B0` as a spill-slot reload carrier, then folded out)
    // and `4 a0` / `2 v0` (explicitly referenced).
    int next_p = 72;
    for (int hr = 2; hr <= 25; ++hr) {
      if (hr == 14 || hr == 2 || hr == 4) {
        continue;
      }
      cfg.sideband.reg_renumber[next_p++] = hr;
    }
    const int const_p = next_p++;  // Unallocated `REG_EQUIV (const_int 65535)`.
    cfg.sideband.max_regno = next_p + 2;

    const int slot_off = include_call ? 20 : 4;
    cfg.rpo_blocks.resize(2);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    // Keep every allocated non-spill pseudo live with >= 8 uses across B0..B1.
    for (const auto& [p, hr] : cfg.sideband.reg_renumber) {
      b0.AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI 4 a0) (const_int %d)))", p, hr));
      b0.AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (const_int 1)))", p, p));
    }
    // Spilled pseudo stored via `14 t6` -> `sp+slot_off`, spanning `B0 -> B1`.
    b0.AddPatternOnly("(set (reg:SI 14 t6) (plus:SI (reg:SI 4 a0) (const_int 99)))");
    b0.AddPatternOnly(absl::StrFormat(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int %d))) (reg:SI 14 t6))", slot_off));
    if (include_call) {
      b0.AddPatternOnly(
          "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Helper\"))) "
          "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    }
    b0.SyncRtlInsnsFromInstructions();

    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    // Reload spilled pseudo via `14 t6` in `B1` (multi-block!).
    b1.AddPatternOnly(absl::StrFormat(
        "(set (reg:SI 14 t6) (mem:SI (plus:SI (reg:SI 29 sp) (const_int %d))))", slot_off));
    b1.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 14 t6)))");
    // Unallocated `const_equiv` pseudo `const_p` used in `B1` only (2 uses).
    b1.AddPatternOnly(absl::StrFormat(
        "(set (reg:SI %d) (const_int 65535)) (expr_list:REG_EQUIV (const_int 65535) (nil))",
        const_p));
    b1.AddPatternOnly(
        absl::StrFormat("(set (reg/i:SI 2 v0) (and:SI (reg/i:SI 2 v0) (reg:SI %d)))", const_p));
    for (const auto& [p, _] : cfg.sideband.reg_renumber) {
      b1.AddPatternOnly(
          absl::StrFormat("(set (reg/i:SI 2 v0) (xor:SI (reg/i:SI 2 v0) (reg:SI %d)))", p));
    }
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();
    return std::make_pair(std::move(cfg), const_p);
  };

  // Positive: with the intervening `CALL_INSN`, the multi-block spilled pseudo
  // crosses a call and cannot grab call-used `14 t6`, so `const_p` stays unallocated.
  {
    auto [cfg, const_p] = make_cfg(/*include_call=*/true);
    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(cfg, o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    const auto it = lifted->sideband.reg_renumber.find(const_p);
    EXPECT_TRUE(it == lifted->sideband.reg_renumber.end() || it->second < 0)
        << "Multi-block call-crossing spilled pseudo must not attach const_equiv to call-used hr:\n"
        << lifted->FormatSummary();
  }

  // Negative: without the `CALL_INSN`, the multi-block spilled pseudo threatens
  // unoccupied spill reg `14 t6`, so `const_p` (or its canonicalized regno) attaches to `14`.
  {
    auto [cfg, const_p] = make_cfg(/*include_call=*/false);
    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertReload(cfg, o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    bool any_const_on_14 = false;
    for (const auto& [p, hr] : lifted->sideband.reg_renumber) {
      if (hr == 14) {
        any_const_on_14 = true;
      }
    }
    EXPECT_TRUE(any_const_on_14) << "Non-call-crossing spilled pseudo should attach const_equiv "
                                    "onto unoccupied spill reg 14:\n"
                                 << lifted->FormatSummary();
  }
}

// Cluster 2 (`RestoreFindEquivRegInheritedMemEquivReloads`):
// When >= 2 non-`DI` GPR spill regs are proven while no lifted insn demands >= 2
// unallocated GPR reloads, an earlier `(set (reg:SI r_val) mem_equiv)` load can be
// walked back across an intervening `VOIDmode` spilled-pseudo store
// (`reload.c:5348-5696`, `reload1.c:1968-1988, 3855, 6398`) to restore
// `r_val -> p_mem` in a `(set (mem (reg r_val)) unalloc_src)` store (positive). An intervening
// `CALL_INSN` (negative A) or raw `MEM` write (negative B) MUST stop `find_equiv_reg` walking and
// prevent rewriting.
TEST_F(InvertReloadTest, RestoreFindEquivRegInheritedMemEquivReloadsRewritesAndRespectsBarriers) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-Wa,-g"}, {}};

  enum class BarrierKind { kNone, kCall, kRawMemWrite };
  auto make_cfg = [](BarrierKind barrier) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.is_leaf_function = (barrier != BarrierKind::kCall);
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_size_bytes = 16;
    cfg.sideband.saved_gpr_regnos =
        (barrier == BarrierKind::kCall) ? std::vector<int>{16, 17, 31} : std::vector<int>{16, 17};
    // Stack frame layout (`-mgp32`): outgoing=16, local=16 (`sp+16..31`),
    // saved regs=8 or 12, rounded to 8 -> incoming arg0 at `sp+40` (non-call)
    // or `sp+48` (call). Compute incoming arg4 offset dynamically to match
    // `MipsReloadFrameLayout` (`starting_frame_offset=16`, total frame=40 or 48).
    const int arg_off = (barrier == BarrierKind::kCall) ? 48 + 16 : 40 + 16;
    cfg.sideband.reg_renumber = {{72, 16}, {73, 17}};
    cfg.sideband.max_regno = 76;

    RtlBasicBlock b0;
    b0.id = 0;
    // Two distinct proven single-word GPR spill regs: `10 t2` (slot `sp+20`)
    // and `11 t3` (slot `sp+28`, big-endian `SI` inside 8-byte spill slots).
    b0.AddPatternOnly("(set (reg:SI 11 t3) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 11 t3))");
    b0.AddPatternOnly("(set (reg:SI 11 t3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    b0.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 73) (reg:SI 11 t3)))");

    // Load incoming-arg `REG_EQUIV (MEM (sp+arg_off))` into allocated `r72` (`16 s0`).
    b0.AddPatternOnly(absl::StrFormat(
        "(set (reg:SI 72) (mem:SI (plus:SI (reg:SI 29 sp) (const_int %d))))", arg_off));
    // Intervening `VOIDmode` spilled-pseudo store (`sp+20`) via `10 t2`.
    b0.AddPatternOnly("(set (reg:SI 10 t2) (plus:SI (reg:SI 5 a1) (const_int 7)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 10 t2))");
    if (barrier == BarrierKind::kCall) {
      b0.AddPatternOnly(
          "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Callee\"))) "
          "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    } else if (barrier == BarrierKind::kRawMemWrite) {
      b0.AddPatternOnly("(set (mem:SI (reg:SI 73)) (reg:SI 6 a2))");
    }
    // Store spilled pseudo (`sp+20`) to `(mem:SI (reg:SI 72))`: in `PRE` this
    // used `p_mem` directly in the address, demanding 2 GPR reloads (`10` & `11`).
    b0.AddPatternOnly("(set (reg:SI 10 t2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    b0.AddPatternOnly("(set (mem:SI (reg:SI 72)) (reg:SI 10 t2))");
    // Secondary use of the incoming-arg `MEM` via `11 t3` so `FoldSpilledRegEquivReloads`
    // creates `p_mem` with a `REG_EQUIV (MEM)` entry def in `B0`.
    b0.AddPatternOnly(absl::StrFormat(
        "(set (reg:SI 11 t3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int %d))))", arg_off));
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 72) (reg:SI 11 t3)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return cfg;
  };

  auto has_mem_store_via_r72 = [](const RtlControlFlowGraph& cfg) {
    for (const std::string& raw : cfg.rpo_blocks[0].instructions) {
      auto parsed = ParsePatternAndNotes(raw);
      if (parsed.ok() && parsed->pattern.IsSet() && parsed->pattern.SetDest().op == RtlOp::kMem &&
          parsed->pattern.SetDest().ContainsReg(72)) {
        return true;
      }
    }
    return false;
  };

  // Positive: clean intervening spilled-pseudo store -> `(mem:SI (reg:SI 72))`
  // is rewritten to `(mem:SI (reg:SI p_mem))` and `r72` copies from `p_mem`.
  {
    const absl::StatusOr<RtlControlFlowGraph> pos =
        InvertReload(make_cfg(BarrierKind::kNone), o2_prof);
    ASSERT_TRUE(pos.ok()) << pos.status();
    EXPECT_FALSE(has_mem_store_via_r72(*pos)) << pos->FormatSummary();
  }

  // Negative A: intervening `CALL_INSN` blocks `find_equiv_reg` walking.
  {
    const absl::StatusOr<RtlControlFlowGraph> neg_call =
        InvertReload(make_cfg(BarrierKind::kCall), o2_prof);
    ASSERT_TRUE(neg_call.ok()) << neg_call.status();
    EXPECT_TRUE(has_mem_store_via_r72(*neg_call)) << neg_call->FormatSummary();
  }

  // Negative B: intervening raw `MEM` write blocks `find_equiv_reg` walking.
  {
    const absl::StatusOr<RtlControlFlowGraph> neg_mem =
        InvertReload(make_cfg(BarrierKind::kRawMemWrite), o2_prof);
    ASSERT_TRUE(neg_mem.ok()) << neg_mem.status();
    EXPECT_TRUE(has_mem_store_via_r72(*neg_mem)) << neg_mem->FormatSummary();
  }
}

// Cluster 3 (`CollectProvenDiSpillPairs` + `AssignTailSpillGroupsToPool`):
// Mirrors `reload1.c:1616-1742` (`max_groups` before `max_needs`): when `-mgp32`
// proves a `DImode` spill pair `(22 s6, 23 s7)`, the lower spill slot MUST be
// attributed to even `22` and the higher spill slot MUST immediately complete odd
// `23` even when the higher slot has FEWER uses than the lower slot (positive).
// Without a `DImode` spill pair, single-reg `max_needs` sorts ascending by
// `(uses, hr)`, assigning the fewer-uses slot to `22` and more-uses to `23` (negative).
TEST_F(InvertReloadTest, AssignTailSpillGroupsPrioritizesGp32DiSpillPairInEvenOddOrder) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-Wa,-g"}, {}};

  auto make_cfg = [](bool has_di_pair_reload) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.frame_size_bytes = 24;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23};
    // Occupy every allocatable GPR in `2..25` EXCEPT proven spill regs `22, 23`
    // (and explicit `2 v0`, `4 a0`). Give each occupied reg >= 12 uses so `22, 23`
    // cleanly stay below `min_non_spill_rank`.
    int next_p = 72;
    for (int hr = 2; hr <= 25; ++hr) {
      if (hr == 22 || hr == 23 || hr == 2 || hr == 4) {
        continue;
      }
      cfg.sideband.reg_renumber[next_p++] = hr;
    }
    cfg.sideband.max_regno = next_p + 4;

    RtlBasicBlock b0;
    b0.id = 0;
    for (const auto& [p, hr] : cfg.sideband.reg_renumber) {
      b0.AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI 4 a0) (const_int %d)))", p, hr));
      for (int u = 0; u < 6; ++u) {
        b0.AddPatternOnly(
            absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (const_int 1)))", p, p));
      }
    }
    // Zone-1 unallocated spill slot at `sp+0` (`DI` on `(22, 23)` when
    // `has_di_pair_reload`, or `SI` at `sp+4` on `22` otherwise) so Group A and
    // Group B are the 2 trailing Zone-3 slots matching `(22, 23)`.
    if (has_di_pair_reload) {
      b0.AddPatternOnly("(set (reg:DI 22 s6) (const_int 7))");
      b0.AddPatternOnly("(set (mem:DI (reg:SI 29 sp)) (reg:DI 22 s6))");
      b0.AddPatternOnly("(set (reg:DI 22 s6) (mem:DI (reg:SI 29 sp)))");
      b0.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (subreg:SI (reg:DI 22 s6) 1)))");
    } else {
      b0.AddPatternOnly("(set (reg:SI 22 s6) (const_int 7))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))) (reg:SI 22 s6))");
      b0.AddPatternOnly("(set (reg:SI 22 s6) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))))");
      b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 22 s6)))");
    }
    // Group A at trailing lower slot `sp+12` (`uses = 5`: 1 def + 4 reads).
    b0.AddPatternOnly("(set (reg:SI 22 s6) (plus:SI (reg:SI 4 a0) (const_int 111)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12))) (reg:SI 22 s6))");
    for (int u = 0; u < 4; ++u) {
      b0.AddPatternOnly("(set (reg:SI 22 s6) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12))))");
      b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 22 s6)))");
    }
    // Group B at trailing higher slot `sp+20` (`uses = 2`: 1 def + 1 read — FEWER uses than Group
    // A!).
    b0.AddPatternOnly("(set (reg:SI 23 s7) (plus:SI (reg:SI 4 a0) (const_int 333)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 23 s7))");
    b0.AddPatternOnly("(set (reg:SI 23 s7) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (xor:SI (reg:SI 2 v0) (reg:SI 23 s7)))");
    for (const auto& [p, _] : cfg.sideband.reg_renumber) {
      b0.AddPatternOnly(
          absl::StrFormat("(set (reg/i:SI 2 v0) (xor:SI (reg/i:SI 2 v0) (reg:SI %d)))", p));
    }
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return cfg;
  };

  auto find_pseudo_for_const = [](const RtlControlFlowGraph& cfg, int const_val) -> int {
    for (const std::string& raw : cfg.rpo_blocks[0].instructions) {
      auto parsed = ParsePatternAndNotes(raw);
      if (parsed.ok() && parsed->pattern.IsSet() && parsed->pattern.SetDest().IsPseudoReg() &&
          parsed->pattern.SetSrc().op == RtlOp::kPlus &&
          parsed->pattern.SetSrc().children.size() == 2 &&
          parsed->pattern.SetSrc().children[1].op == RtlOp::kConstInt &&
          parsed->pattern.SetSrc().children[1].int_val == const_val) {
        return parsed->pattern.SetDest().RegNo();
      }
    }
    return -1;
  };

  // Positive: with `DImode` pair `(22, 23)`, Group A (lower slot, `const_int 111`,
  // `uses=5`) MUST get even `22`, and Group B (higher slot, `const_int 333`,
  // `uses=2`) MUST complete odd `23`.
  {
    const absl::StatusOr<RtlControlFlowGraph> pos =
        InvertReload(make_cfg(/*has_di_pair_reload=*/true), o2_prof);
    ASSERT_TRUE(pos.ok()) << pos.status();
    const int p_lo = find_pseudo_for_const(*pos, 111);
    const int p_hi = find_pseudo_for_const(*pos, 333);
    ASSERT_GE(p_lo, kMipsFirstPseudoRegister) << pos->FormatSummary();
    ASSERT_GE(p_hi, kMipsFirstPseudoRegister) << pos->FormatSummary();
    ASSERT_TRUE(pos->sideband.reg_renumber.contains(p_lo)) << pos->FormatSummary();
    ASSERT_TRUE(pos->sideband.reg_renumber.contains(p_hi)) << pos->FormatSummary();
    EXPECT_EQ(pos->sideband.reg_renumber.at(p_lo), 22) << pos->FormatSummary();
    EXPECT_EQ(pos->sideband.reg_renumber.at(p_hi), 23) << pos->FormatSummary();
  }

  // Negative: without a `DImode` pair, `max_needs` sorts by ascending `(uses, hr)`,
  // so Group A (`uses=5`) gets the HIGHER-rank reg (`23`) or Group B (`uses=2`)
  // gets the LOWER-rank reg (`22`) — specifically `uses[hr(p_lo)]` can exceed `uses[hr(p_hi)]`
  // ONLY under `max_groups`, while without `max_groups` the `uses=2` group cannot get
  // assigned AFTER a `uses=5` group on `22`!
  {
    const absl::StatusOr<RtlControlFlowGraph> neg =
        InvertReload(make_cfg(/*has_di_pair_reload=*/false), o2_prof);
    ASSERT_TRUE(neg.ok()) << neg.status();
    const int p_lo = find_pseudo_for_const(*neg, 111);
    const int p_hi = find_pseudo_for_const(*neg, 333);
    ASSERT_GE(p_lo, kMipsFirstPseudoRegister) << neg->FormatSummary();
    ASSERT_GE(p_hi, kMipsFirstPseudoRegister) << neg->FormatSummary();
    const int hr_lo =
        neg->sideband.reg_renumber.contains(p_lo) ? neg->sideband.reg_renumber.at(p_lo) : -1;
    const int hr_hi =
        neg->sideband.reg_renumber.contains(p_hi) ? neg->sideband.reg_renumber.at(p_hi) : -1;
    // Without `DImode` pair priority, `p_lo` (`uses=5`) cannot beat `p_hi` (`uses=2`)
    // onto `(22, 23)` in `(22, 23)` order.
    EXPECT_FALSE(hr_lo == 22 && hr_hi == 23) << neg->FormatSummary();
  }
}

// Cluster 4 (`DetectO0MdSecondarySpillHr` + `ValidateSpillCandidateSlotsByOptLevel`
// + `FoldMdOutputReloads`):
// At `-O0`, a `smulsi3_highpart` secondary output reload (`64 hi -> GPR -> fp+slot`,
// `fp+slot -> GPR2 -> use`) MUST attribute the spill slot to `64 hi` even when:
//   (a) the secondary reload GPR also appears in a `match_scratch` clobber (positive A),
//   (b) store and load use distinct non-clobber GPRs while other GPRs are free (positive B).
// Conversely, a call-crossing `-O0` `smulsi3_highpart` secondary reload MUST fold the
// slot as an unallocated `reload1.c:658` pre-spill without attributing it to call-used
// `64 hi` (`config/mips/mips.h:1203-1210`, `stupid.c:340-341`, negative A), and a plain
// non-`MD` ALU store to the same slot MUST NOT be attributed to `64 hi` (negative B).
TEST_F(InvertReloadTest, O0MdSecondaryOutputReloadAttributesSlotToHiLoAndRespectsNonMdNegative) {
  const CompilationProfile o0_prof{0, {"-O0", "-mips2", "-Wa,-g"}, {}};

  enum class Mode {
    kMdWithScratchClobberGpr,
    kMdDistinctFreeGprs,
    kMdCallCrossing,
    kPlainAluStore,
  };
  auto make_cfg = [](Mode mode) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = true;
    const bool has_call = (mode == Mode::kMdCallCrossing);
    cfg.sideband.is_leaf_function = !has_call;
    cfg.sideband.outgoing_args_size = has_call ? 16 : 0;
    cfg.sideband.frame_size_bytes = 24;
    cfg.sideband.saved_gpr_regnos = has_call ? std::vector<int>{30, 31} : std::vector<int>{30};
    cfg.sideband.reg_renumber = {{72, 2}, {73, 3}, {74, 8}, {75, 9}};
    cfg.sideband.max_regno = 76;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
    b0.AddPatternOnly("(set (reg:SI 73) (reg:SI 5 a1))");
    if (mode == Mode::kMdWithScratchClobberGpr) {
      // `12 t4` appears in a `match_scratch` clobber (`fix_truncdfsi2`-like).
      b0.AddPatternOnly(
          "(parallel[ (set (reg:SI 74) (fix:SI (reg:DF 44 $f12))) "
          "(clobber (reg:DF 34 $f2)) (clobber (reg:SI 12 t4)) ] )");
      b0.AddPatternOnly(
          "(parallel[ (set (reg:SI 64 hi) (truncate:SI (lshiftrt:DI "
          "(mult:DI (sign_extend:DI (reg:SI 72)) (sign_extend:DI (reg:SI 73))) "
          "(const_int 32)))) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] )");
      b0.AddPatternOnly("(set (reg:SI 12 t4) (reg:SI 64 hi))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 20))) (reg:SI 12 t4))");
      b0.AddPatternOnly("(set (reg:SI 12 t4) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 20))))");
      b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 74) (reg:SI 12 t4)))");
    } else if (mode == Mode::kMdDistinctFreeGprs) {
      // Store via `10 t2`, reload via distinct `11 t3`, with plenty of free GPRs.
      b0.AddPatternOnly(
          "(parallel[ (set (reg:SI 64 hi) (truncate:SI (lshiftrt:DI "
          "(mult:DI (sign_extend:DI (reg:SI 72)) (sign_extend:DI (reg:SI 73))) "
          "(const_int 32)))) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] )");
      b0.AddPatternOnly("(set (reg:SI 10 t2) (reg:SI 64 hi))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 20))) (reg:SI 10 t2))");
      b0.AddPatternOnly("(set (reg:SI 11 t3) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 20))))");
      b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 72) (reg:SI 11 t3)))");
    } else if (mode == Mode::kMdCallCrossing) {
      // Same secondary output reload across a `CALL_INSN`: big-endian `SI` slot 0
      // sits at `starting_frame_offset(16) + 4 = 20` (`fp+20`).
      b0.AddPatternOnly(
          "(parallel[ (set (reg:SI 64 hi) (truncate:SI (lshiftrt:DI "
          "(mult:DI (sign_extend:DI (reg:SI 72)) (sign_extend:DI (reg:SI 73))) "
          "(const_int 32)))) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] )");
      b0.AddPatternOnly("(set (reg:SI 10 t2) (reg:SI 64 hi))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 20))) (reg:SI 10 t2))");
      b0.AddPatternOnly(
          "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Callee\"))) "
          "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
      b0.AddPatternOnly("(set (reg:SI 11 t3) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 20))))");
      b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 11 t3)))");
    } else {
      // Plain non-MD ALU store via `12 t4` (with `12 t4` in a `match_scratch` clobber).
      b0.AddPatternOnly(
          "(parallel[ (set (reg:SI 74) (fix:SI (reg:DF 44 $f12))) "
          "(clobber (reg:DF 34 $f2)) (clobber (reg:SI 12 t4)) ] )");
      b0.AddPatternOnly("(set (reg:SI 12 t4) (plus:SI (reg:SI 72) (reg:SI 73)))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 20))) (reg:SI 12 t4))");
      b0.AddPatternOnly("(set (reg:SI 12 t4) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 20))))");
      b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 74) (reg:SI 12 t4)))");
    }
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return cfg;
  };

  auto has_pseudo_allocated_to = [](const RtlControlFlowGraph& cfg, int target_hr) {
    for (const auto& [p, hr] : cfg.sideband.reg_renumber) {
      if (hr == target_hr) {
        return true;
      }
    }
    return false;
  };

  // Positive A: attributed to `64 hi`, NOT `12 t4`.
  {
    const absl::StatusOr<RtlControlFlowGraph> pos_a =
        InvertReload(make_cfg(Mode::kMdWithScratchClobberGpr), o0_prof);
    ASSERT_TRUE(pos_a.ok()) << pos_a.status();
    EXPECT_TRUE(has_pseudo_allocated_to(*pos_a, 64)) << pos_a->FormatSummary();
    EXPECT_FALSE(has_pseudo_allocated_to(*pos_a, 12)) << pos_a->FormatSummary();
  }

  // Positive B: distinct store `10 t2` / load `11 t3` -> NOT dropped by
  // `all_eligible_busy`, and attributed to `64 hi`.
  {
    const absl::StatusOr<RtlControlFlowGraph> pos_b =
        InvertReload(make_cfg(Mode::kMdDistinctFreeGprs), o0_prof);
    ASSERT_TRUE(pos_b.ok()) << pos_b.status();
    EXPECT_TRUE(has_pseudo_allocated_to(*pos_b, 64)) << pos_b->FormatSummary();
    EXPECT_EQ(pos_b->FormatSummary().find("(const_int 20)"), std::string::npos)
        << pos_b->FormatSummary();
  }

  // Negative A: call-crossing `-O0` `smulsi3_highpart` folds the slot as an
  // unallocated pre-spill and MUST NOT attribute it to call-used `64 hi`.
  {
    const absl::StatusOr<RtlControlFlowGraph> neg_call =
        InvertReload(make_cfg(Mode::kMdCallCrossing), o0_prof);
    ASSERT_TRUE(neg_call.ok()) << neg_call.status();
    EXPECT_EQ(neg_call->FormatSummary().find("(const_int 20)"), std::string::npos)
        << neg_call->FormatSummary();
    EXPECT_FALSE(has_pseudo_allocated_to(*neg_call, 64)) << neg_call->FormatSummary();
  }

  // Negative B: plain ALU store via `12 t4` MUST NOT be attributed to `64 hi`.
  {
    const absl::StatusOr<RtlControlFlowGraph> neg =
        InvertReload(make_cfg(Mode::kPlainAluStore), o0_prof);
    ASSERT_TRUE(neg.ok()) << neg.status();
    EXPECT_FALSE(has_pseudo_allocated_to(*neg, 64)) << neg->FormatSummary();
    EXPECT_TRUE(has_pseudo_allocated_to(*neg, 12)) << neg->FormatSummary();
  }
}

// Cluster 5 (`FindOrphanDeleteOutputReloadPseudo` +
// `AttachDisjointTailSpillToDeleteOutputSpillReg` +
// `RestoreParallelScratchClobbers` upper-word trailing phantom reclamation):
//   1. A pattern-absent `REG_DEAD (reg:DI 123)` on a consumer of a `delete_output_reload`
//      spill carrier `hr = 8` is reclaimed back to `r123` (positive A), whereas a
//      pattern-present `r123` is NOT stolen (negative A).
//   2. When all GPR spill regs `(8, 9)` are covered by a single-block `delete_output_reload`
//      `DI` occupant (`r123`), a disjoint trailing unallocated `DI` spill shares `hr = 8`
//      (0 extra stack slots) while an upper-word `hr = 9` scratch clobber reclaims the
//      trailing phantom onto `hr = 9` (positive B); if the trailing `DI` spill overlaps
//      `r123`, it MUST NOT attach onto `hr = 8` (negative B).
TEST_F(InvertReloadTest,
       OrphanDeleteOutputPseudoReclaimAndDisjointDiSpillSharingAndUpperWordClobbers) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-Wa,-g"}, {}};

  // Subtest A: `FindOrphanDeleteOutputReloadPseudo` positive vs negative +
  // post-consumer clean overwrite / upper-word overwrite regression checks.
  enum class OrphanMode {
    kCleanOrphan,
    kPatternPresent,
    kPostConsumerCleanOverwrite,
    kPostConsumerUpperWordOverwrite,
  };
  auto make_orphan_cfg = [](OrphanMode mode) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.saved_gpr_regnos = {16, 17};
    cfg.sideband.reg_renumber = {{72, 16}};
    if (mode == OrphanMode::kPatternPresent) {
      cfg.sideband.reg_renumber[123] = 18;
    }
    cfg.sideband.max_regno = 126;

    RtlBasicBlock b0;
    b0.id = 0;
    // Prove `8 t0` / `9 t1` as reversed reload regs via a spilled `DI` slot at `sp+0`.
    b0.AddPatternOnly("(set (reg:DI 8 t0) (const_int 5))");
    b0.AddPatternOnly("(set (mem:DI (reg:SI 29 sp)) (reg:DI 8 t0))");
    b0.AddPatternOnly("(set (reg:DI 8 t0) (mem:DI (reg:SI 29 sp)))");
    b0.AddPatternOnly("(set (reg:DI 72) (plus:DI (reg:DI 72) (reg:DI 8 t0)))");
    // Explicit `delete_output_reload` `DI` chain on `8 t0` with orphan `REG_DEAD 123`.
    b0.AddPatternOnly("(set (reg:DI 8 t0) (ashift:DI (reg:DI 4 a0) (const_int 1)))");
    if (mode == OrphanMode::kPatternPresent) {
      b0.AddPatternOnly(
          "(set (reg:DI 72) (xor:DI (reg:DI 123) (reg:DI 8 t0))) "
          "(expr_list:REG_DEAD (reg:DI 123) (nil))");
    } else {
      b0.AddPatternOnly(
          "(set (reg:DI 72) (xor:DI (reg:DI 72) (reg:DI 8 t0))) "
          "(expr_list:REG_DEAD (reg:DI 123) (nil))");
    }
    if (mode == OrphanMode::kPostConsumerCleanOverwrite) {
      // Clean overwrite of `8 t0` carrying an unrelated orphan `REG_DEAD 124`:
      // `FindOrphanDeleteOutputReloadPseudo` must NOT treat `SET_DEST` as a read
      // of `8 t0`, so `r123` is reclaimed and `r124` is NOT stolen.
      b0.AddPatternOnly(
          "(set (reg:DI 8 t0) (const_int 99)) "
          "(expr_list:REG_DEAD (reg:DI 124) (nil))");
      b0.AddPatternOnly("(set (reg:DI 72) (plus:DI (reg:DI 72) (reg:DI 8 t0)))");
    } else if (mode == OrphanMode::kPostConsumerUpperWordOverwrite) {
      // Upper-word `(clobber (reg:SI 9 t1))` kills the `DI` value `(8, 9)` before
      // a later insn mentioning `(reg:DI 8 t0)` with unrelated `REG_DEAD 124`:
      // must stop at the upper-word clobber and still reclaim `r123` (not `r124`).
      b0.AddPatternOnly(
          "(parallel[ (set (reg:DI 4 a0) (plus:DI (reg:DI 4 a0) (reg:DI 4 a0))) "
          "(clobber (reg:SI 9 t1)) ] )");
      b0.AddPatternOnly(
          "(set (reg:DI 72) (plus:DI (reg:DI 72) (reg:DI 8 t0))) "
          "(expr_list:REG_DEAD (reg:DI 124) (nil))");
    }
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (subreg:SI (reg:DI 72) 1))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return cfg;
  };
  {
    const absl::StatusOr<RtlControlFlowGraph> pos_a =
        InvertReload(make_orphan_cfg(OrphanMode::kCleanOrphan), o2_prof);
    ASSERT_TRUE(pos_a.ok()) << pos_a.status();
    ASSERT_TRUE(pos_a->sideband.reg_renumber.contains(123)) << pos_a->FormatSummary();
    EXPECT_EQ(pos_a->sideband.reg_renumber.at(123), 8) << pos_a->FormatSummary();

    const absl::StatusOr<RtlControlFlowGraph> neg_a =
        InvertReload(make_orphan_cfg(OrphanMode::kPatternPresent), o2_prof);
    ASSERT_TRUE(neg_a.ok()) << neg_a.status();
    ASSERT_TRUE(neg_a->sideband.reg_renumber.contains(123)) << neg_a->FormatSummary();
    EXPECT_EQ(neg_a->sideband.reg_renumber.at(123), 18) << neg_a->FormatSummary();

    const absl::StatusOr<RtlControlFlowGraph> overwrite_a =
        InvertReload(make_orphan_cfg(OrphanMode::kPostConsumerCleanOverwrite), o2_prof);
    ASSERT_TRUE(overwrite_a.ok()) << overwrite_a.status();
    ASSERT_TRUE(overwrite_a->sideband.reg_renumber.contains(123)) << overwrite_a->FormatSummary();
    EXPECT_EQ(overwrite_a->sideband.reg_renumber.at(123), 8) << overwrite_a->FormatSummary();
    EXPECT_FALSE(overwrite_a->sideband.reg_renumber.contains(124)) << overwrite_a->FormatSummary();

    const absl::StatusOr<RtlControlFlowGraph> upper_overwrite_a =
        InvertReload(make_orphan_cfg(OrphanMode::kPostConsumerUpperWordOverwrite), o2_prof);
    ASSERT_TRUE(upper_overwrite_a.ok()) << upper_overwrite_a.status();
    ASSERT_TRUE(upper_overwrite_a->sideband.reg_renumber.contains(123))
        << upper_overwrite_a->FormatSummary();
    EXPECT_EQ(upper_overwrite_a->sideband.reg_renumber.at(123), 8)
        << upper_overwrite_a->FormatSummary();
    EXPECT_FALSE(upper_overwrite_a->sideband.reg_renumber.contains(124))
        << upper_overwrite_a->FormatSummary();
  }

  // Subtest B: `AttachDisjointTailSpillToDeleteOutputSpillReg` + upper-word
  // `RestoreParallelScratchClobbers` phantom reclamation (positive vs negative).
  auto make_share_cfg = [](bool overlap_tail_with_del_occ) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.frame_size_bytes = 16;  // `sp+0` (DI tail spill), `sp+8` (trailing phantom).
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23};
    // Occupy every allocatable GPR in `2..25` EXCEPT proven spill pair `(8, 9)`
    // and explicit `(2, 4, 5)` so the GPR bank is exhausted.
    int next_p = 72;
    for (int hr = 2; hr <= 25; ++hr) {
      if (hr == 8 || hr == 9 || hr == 2 || hr == 4 || hr == 5) {
        continue;
      }
      cfg.sideband.reg_renumber[next_p++] = hr;
    }
    cfg.sideband.max_regno = 130;

    RtlBasicBlock b0;
    b0.id = 0;
    for (const auto& [p, hr] : cfg.sideband.reg_renumber) {
      b0.AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI 4 a0) (const_int %d)))", p, hr));
      for (int u = 0; u < 6; ++u) {
        b0.AddPatternOnly(
            absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (const_int 1)))", p, p));
      }
    }
    if (overlap_tail_with_del_occ) {
      // Tail `DI` spill (`sp+0`) starts BEFORE `r123` and ends AFTER `r123` (overlaps!).
      b0.AddPatternOnly("(set (reg:DI 8 t0) (plus:DI (reg:DI 4 a0) (const_int 111)))");
      b0.AddPatternOnly("(set (mem:DI (reg:SI 29 sp)) (reg:DI 8 t0))");
      b0.AddPatternOnly("(set (reg:DI 8 t0) (ashift:DI (reg:DI 4 a0) (const_int 2)))");
      b0.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (xor:SI (reg:SI 2 v0) (subreg:SI (reg:DI 8 t0) 1))) "
          "(expr_list:REG_DEAD (reg:DI 123) (nil))");
      b0.AddPatternOnly("(set (reg:DI 8 t0) (mem:DI (reg:SI 29 sp)))");
      b0.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (subreg:SI (reg:DI 8 t0) 1)))");
    } else {
      // Disjoint: `r123` (`DI` on `8 t0`) completes before tail `DI` spill (`sp+0`).
      b0.AddPatternOnly("(set (reg:DI 8 t0) (ashift:DI (reg:DI 4 a0) (const_int 2)))");
      b0.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (xor:SI (reg:SI 2 v0) (subreg:SI (reg:DI 8 t0) 1))) "
          "(expr_list:REG_DEAD (reg:DI 123) (nil))");
      b0.AddPatternOnly("(set (reg:DI 8 t0) (plus:DI (reg:DI 4 a0) (const_int 111)))");
      b0.AddPatternOnly("(set (mem:DI (reg:SI 29 sp)) (reg:DI 8 t0))");
      b0.AddPatternOnly("(set (reg:DI 8 t0) (mem:DI (reg:SI 29 sp)))");
      b0.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (subreg:SI (reg:DI 8 t0) 1)))");
    }
    // Non-`match_scratch` `PARALLEL` clobber (`adddi3`) on upper word `9 t1`
    // carrying `REG_UNUSED (reg:SI 9 t1)` (reclaims trailing phantom `sp+8`
    // onto `9` when `hr=8` has a reconstructed spill occupant).
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 4 a0) (plus:DI (reg:DI 4 a0) (reg:DI 4 a0))) "
        "(clobber (reg:SI 9 t1)) ] ) (expr_list:REG_UNUSED (reg:SI 9 t1) (nil))");
    for (const auto& [p, _] : cfg.sideband.reg_renumber) {
      b0.AddPatternOnly(
          absl::StrFormat("(set (reg/i:SI 2 v0) (xor:SI (reg/i:SI 2 v0) (reg:SI %d)))", p));
    }
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return cfg;
  };

  auto count_pseudos_on_hr = [](const RtlControlFlowGraph& cfg, int target_hr) {
    int n = 0;
    for (const auto& [p, hr] : cfg.sideband.reg_renumber) {
      if (hr == target_hr) {
        ++n;
      }
    }
    return n;
  };

  auto find_tail_di_pseudo = [](const RtlControlFlowGraph& cfg) -> int {
    for (const std::string& raw : cfg.rpo_blocks[0].instructions) {
      auto parsed = ParsePatternAndNotes(raw);
      if (parsed.ok() && parsed->pattern.IsSet() && parsed->pattern.SetDest().IsPseudoReg() &&
          parsed->pattern.SetDest().mode == RtlMachineMode::kDI &&
          parsed->pattern.SetSrc().op == RtlOp::kPlus &&
          parsed->pattern.SetSrc().children.size() == 2 &&
          parsed->pattern.SetSrc().children[1].op == RtlOp::kConstInt &&
          parsed->pattern.SetSrc().children[1].int_val == 111) {
        return parsed->pattern.SetDest().RegNo();
      }
    }
    return -1;
  };

  // Positive B: disjoint trailing `DI` spill shares `hr = 8` alongside `r123`,
  // and upper-word `hr = 9` clobber reclaims the trailing phantom onto `hr = 9`.
  {
    const absl::StatusOr<RtlControlFlowGraph> pos_b =
        InvertReload(make_share_cfg(/*overlap_tail_with_del_occ=*/false), o2_prof);
    ASSERT_TRUE(pos_b.ok()) << pos_b.status();
    const int p_tail = find_tail_di_pseudo(*pos_b);
    ASSERT_GE(p_tail, kMipsFirstPseudoRegister) << pos_b->FormatSummary();
    ASSERT_TRUE(pos_b->sideband.reg_renumber.contains(p_tail)) << pos_b->FormatSummary();
    EXPECT_EQ(pos_b->sideband.reg_renumber.at(p_tail), 8) << pos_b->FormatSummary();
    EXPECT_EQ(count_pseudos_on_hr(*pos_b, 9), 1) << pos_b->FormatSummary();
  }

  // Negative B: overlapping trailing `DI` spill MUST NOT share `hr = 8` with
  // `r123` (stays unallocated), and without a reconstructed spill occupant on
  // `hr = 8` the upper-word clobber MUST NOT reclaim onto `hr = 9`.
  {
    const absl::StatusOr<RtlControlFlowGraph> neg_b =
        InvertReload(make_share_cfg(/*overlap_tail_with_del_occ=*/true), o2_prof);
    ASSERT_TRUE(neg_b.ok()) << neg_b.status();
    const int p_tail = find_tail_di_pseudo(*neg_b);
    ASSERT_GE(p_tail, kMipsFirstPseudoRegister) << neg_b->FormatSummary();
    const auto it = neg_b->sideband.reg_renumber.find(p_tail);
    EXPECT_TRUE(it == neg_b->sideband.reg_renumber.end() || it->second < 0)
        << neg_b->FormatSummary();
    EXPECT_EQ(count_pseudos_on_hr(*neg_b, 9), 0) << neg_b->FormatSummary();
  }
}

TEST_F(InvertReloadTest,
       NarrowerLocalSpillRotationAndParallelClobberLocalAllocRestorationPositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  // Subtest A (`AttachDisjointNarrowerLocalSpillToSpillReg` + big-endian
  // `assign_stack_local` width ordering `function.c:682-705`, `reload1.c:2362-2401`):
  // When `hr = 8` holds a `DImode` occupant `r123` and a disjoint trailing `DI`
  // spill (`sp+8`, `const_int 111`), a disjoint single-def narrower `SImode`
  // spill (`sp+0`, `const_int 77`) attaches onto `hr = 8` and rotates ahead of
  // `first_wider_occ` (`p_narrow < p_di_occ`). When `sp+0` overlaps `r123`,
  // it stays unallocated and does NOT attach to `hr = 8`.
  enum class NarrowMode {
    kPositive,
    kNegOverlapR123,
    kNegPass1OrderGuard,
    kNegExistingSameWidthBeforeWider,
  };
  auto make_narrow_cfg = [](NarrowMode mode) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.is_leaf_function = true;
    // `sp+4` (SI `s_narrow` in slot 0), optionally `sp+12` (SI `u` in slot 1),
    // `sp+8`/`sp+16` (DI `s_tail`), plus 8-byte trailing phantom.
    cfg.sideband.frame_size_bytes = (mode == NarrowMode::kNegPass1OrderGuard) ? 32 : 24;
    cfg.sideband.saved_gpr_regnos = {};
    int next_p = 72;
    for (int hr = 2; hr <= 25; ++hr) {
      if (hr == 8 || hr == 9 || hr == 2 || hr == 4 || hr == 5) {
        continue;
      }
      cfg.sideband.reg_renumber[next_p++] = hr;
    }
    if (mode == NarrowMode::kNegExistingSameWidthBeforeWider) {
      // Existing 4-byte (`SImode`) occupant `r120` on `hr = 8` with `120 < 123`
      // (`first_wider_occ`) must block attaching `s_narrow` onto `hr = 8`.
      cfg.sideband.reg_renumber[120] = 8;
    }
    cfg.sideband.max_regno = 130;

    RtlBasicBlock b0;
    b0.id = 0;
    for (const auto& [p, hr] : cfg.sideband.reg_renumber) {
      if (p == 120) continue;
      b0.AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI 4 a0) (const_int %d)))", p, hr));
      for (int u = 0; u < 6; ++u) {
        b0.AddPatternOnly(
            absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (const_int 1)))", p, p));
      }
    }
    b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 5 a1)))");
    if (mode == NarrowMode::kNegExistingSameWidthBeforeWider) {
      b0.AddPatternOnly("(set (reg:SI 120) (plus:SI (reg:SI 4 a0) (const_int 55)))");
      b0.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (xor:SI (reg:SI 2 v0) (reg:SI 120))) "
          "(expr_list:REG_DEAD (reg:SI 120) (nil))");
    }
    if (mode == NarrowMode::kNegOverlapR123) {
      // Narrow `SI` spill in big-endian 8-byte slot 0 (`sp+4` = `0 + (8 - 4)`)
      // starts BEFORE `r123` and reloads AFTER `r123` (while `$2, $4, $5` are
      // live so all allocatable GPRs `2..25` are busy across the spill span).
      b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 77)))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))) (reg:SI 8 t0))");
      b0.AddPatternOnly("(set (reg:DI 8 t0) (ashift:DI (reg:DI 4 a0) (const_int 2)))");
      b0.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (xor:SI (reg:SI 2 v0) (subreg:SI (reg:DI 8 t0) 1))) "
          "(expr_list:REG_DEAD (reg:DI 123) (nil))");
      b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))))");
      b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 8 t0)))");
    } else if (mode == NarrowMode::kNegPass1OrderGuard) {
      // Disjoint narrower `SI` spill `s_narrow` in big-endian slot 0 (`sp+4`),
      // followed by Pass-1 `SI` spill `u` in big-endian slot 1 (`sp+12`,
      // overlapping `r123` so `u` remains unallocated in Pass-1 with
      // `s_narrow < u`), forbidding `s_narrow` from moving into Pass-2 (`hr = 8`).
      b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 77)))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))) (reg:SI 8 t0))");
      b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))))");
      b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 8 t0)))");
      b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 88)))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12))) (reg:SI 8 t0))");
      b0.AddPatternOnly("(set (reg:DI 8 t0) (ashift:DI (reg:DI 4 a0) (const_int 2)))");
      b0.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (xor:SI (reg:SI 2 v0) (subreg:SI (reg:DI 8 t0) 1))) "
          "(expr_list:REG_DEAD (reg:DI 123) (nil))");
      b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12))))");
      b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 8 t0)))");
    } else {
      // Disjoint: `r123` completes, then narrow `SI` spill (`sp+4`, big-endian
      // slot 0), then `DI` tail (`sp+8`).
      b0.AddPatternOnly("(set (reg:DI 8 t0) (ashift:DI (reg:DI 4 a0) (const_int 2)))");
      b0.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (xor:SI (reg:SI 2 v0) (subreg:SI (reg:DI 8 t0) 1))) "
          "(expr_list:REG_DEAD (reg:DI 123) (nil))");
      b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 77)))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))) (reg:SI 8 t0))");
      b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))))");
      b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 8 t0)))");
    }
    const int tail_off = (mode == NarrowMode::kNegPass1OrderGuard) ? 16 : 8;
    b0.AddPatternOnly("(set (reg:DI 8 t0) (plus:DI (reg:DI 4 a0) (const_int 111)))");
    b0.AddPatternOnly(absl::StrFormat(
        "(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int %d))) (reg:DI 8 t0))", tail_off));
    b0.AddPatternOnly(absl::StrFormat(
        "(set (reg:DI 8 t0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int %d))))", tail_off));
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (subreg:SI (reg:DI 8 t0) 1)))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (xor:SI (reg:SI 2 v0) (reg:SI 5 a1)))");
    for (const auto& [p, _] : cfg.sideband.reg_renumber) {
      if (p == 120) continue;
      b0.AddPatternOnly(
          absl::StrFormat("(set (reg/i:SI 2 v0) (xor:SI (reg/i:SI 2 v0) (reg:SI %d)))", p));
    }
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return cfg;
  };

  auto find_pseudo_by_const = [](const RtlControlFlowGraph& cfg, int64_t imm) -> int {
    for (const std::string& raw : cfg.rpo_blocks[0].instructions) {
      auto parsed = ParsePatternAndNotes(raw);
      if (parsed.ok() && parsed->pattern.IsSet() && parsed->pattern.SetDest().IsPseudoReg() &&
          parsed->pattern.SetSrc().op == RtlOp::kPlus &&
          parsed->pattern.SetSrc().children.size() == 2 &&
          parsed->pattern.SetSrc().children[1].IsConstInt() &&
          parsed->pattern.SetSrc().children[1].int_val == imm) {
        return parsed->pattern.SetDest().RegNo();
      }
    }
    return -1;
  };
  auto find_ashift_di_pseudo = [](const RtlControlFlowGraph& cfg) -> int {
    for (const std::string& raw : cfg.rpo_blocks[0].instructions) {
      auto parsed = ParsePatternAndNotes(raw);
      if (parsed.ok() && parsed->pattern.IsSet() && parsed->pattern.SetDest().IsPseudoReg() &&
          parsed->pattern.SetDest().mode == RtlMachineMode::kDi &&
          parsed->pattern.SetSrc().op == RtlOp::kAshift) {
        return parsed->pattern.SetDest().RegNo();
      }
    }
    return -1;
  };

  {
    const absl::StatusOr<RtlControlFlowGraph> pos =
        InvertReload(make_narrow_cfg(NarrowMode::kPositive), o2_prof);
    ASSERT_TRUE(pos.ok()) << pos.status();
    const int p_narrow = find_pseudo_by_const(*pos, 77);
    const int p_di_occ = find_ashift_di_pseudo(*pos);
    const int p_tail = find_pseudo_by_const(*pos, 111);
    ASSERT_GE(p_narrow, kMipsFirstPseudoRegister) << pos->FormatSummary();
    ASSERT_GE(p_di_occ, kMipsFirstPseudoRegister) << pos->FormatSummary();
    ASSERT_GE(p_tail, kMipsFirstPseudoRegister) << pos->FormatSummary();
    ASSERT_TRUE(pos->sideband.reg_renumber.contains(p_narrow)) << pos->FormatSummary();
    EXPECT_EQ(pos->sideband.reg_renumber.at(p_narrow), 8) << pos->FormatSummary();
    EXPECT_EQ(pos->sideband.reg_renumber.at(p_di_occ), 8) << pos->FormatSummary();
    EXPECT_EQ(pos->sideband.reg_renumber.at(p_tail), 8) << pos->FormatSummary();
    EXPECT_LT(p_narrow, p_di_occ) << pos->FormatSummary();
  }

  // Negative A1: narrow spill overlapping `r123` stays unallocated.
  {
    const absl::StatusOr<RtlControlFlowGraph> neg =
        InvertReload(make_narrow_cfg(NarrowMode::kNegOverlapR123), o2_prof);
    ASSERT_TRUE(neg.ok()) << neg.status();
    const int p_narrow = find_pseudo_by_const(*neg, 77);
    ASSERT_GE(p_narrow, kMipsFirstPseudoRegister) << neg->FormatSummary();
    const auto it = neg->sideband.reg_renumber.find(p_narrow);
    EXPECT_TRUE(it == neg->sideband.reg_renumber.end() || it->second < 0) << neg->FormatSummary();
  }

  // Negative A2 (Pass-1 `s_narrow < u` ordering guard): when a higher-regno
  // unallocated Pass-1 spilled pseudo `u` (`const_int 88`) remains unallocated,
  // `s_narrow` (`const_int 77`, `s_narrow < u`) must NOT attach to `hr = 8`.
  {
    const absl::StatusOr<RtlControlFlowGraph> neg =
        InvertReload(make_narrow_cfg(NarrowMode::kNegPass1OrderGuard), o2_prof);
    ASSERT_TRUE(neg.ok()) << neg.status();
    const int p_narrow = find_pseudo_by_const(*neg, 77);
    const int p_u = find_pseudo_by_const(*neg, 88);
    ASSERT_GE(p_narrow, kMipsFirstPseudoRegister) << neg->FormatSummary();
    ASSERT_GE(p_u, kMipsFirstPseudoRegister) << neg->FormatSummary();
    EXPECT_LT(p_narrow, p_u) << neg->FormatSummary();
    const auto it = neg->sideband.reg_renumber.find(p_narrow);
    EXPECT_TRUE(it == neg->sideband.reg_renumber.end() || it->second < 0) << neg->FormatSummary();
  }

  // Negative A3 (same-width `< first_wider_occ` guard): when an existing 4-byte
  // occupant `r120` on `hr = 8` already precedes `first_wider_occ` (`r123`),
  // `s_narrow` (`const_int 77`) must NOT attach to `hr = 8`.
  {
    const absl::StatusOr<RtlControlFlowGraph> neg =
        InvertReload(make_narrow_cfg(NarrowMode::kNegExistingSameWidthBeforeWider), o2_prof);
    ASSERT_TRUE(neg.ok()) << neg.status();
    const int p_narrow = find_pseudo_by_const(*neg, 77);
    ASSERT_GE(p_narrow, kMipsFirstPseudoRegister) << neg->FormatSummary();
    const auto it = neg->sideband.reg_renumber.find(p_narrow);
    EXPECT_TRUE(it == neg->sideband.reg_renumber.end() || it->second < 0) << neg->FormatSummary();
  }

  // Subtest B (`RestoreSpilledParallelClobberPseudosToLocalAlloc`):
  // A dedicated single-mention `REG_UNUSED` non-call `PARALLEL` clobber pseudo
  // (`r125`, initially on proven `DI`-pair spill start `hr = 8`) is restored to
  // simulated `local_alloc`'s odd half `hr = 9` when `hr = 8` retains another
  // occupant (`r124`), but refuses to move off `hr = 8` when `r125` is the sole
  // occupant of `hr = 8` (`hr_occ_count[8] - 1 == 0`, preserving `spill_stack_slot[8]`).
  auto run_clobber_restore = [&](bool keep_second_occupant_on_hr8, bool also_set_in_same_parallel) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.frame_size_bytes = 16;  // `sp+0` (DI spill proving pair {8, 9}).
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23};
    int next_p = 72;
    for (int hr = 10; hr <= 25; ++hr) {
      cfg.sideband.reg_renumber[next_p++] = hr;
    }
    // `r124` is a high-priority local `SImode` pseudo overlapping `r125` so
    // `SimulateLocalBlockAlloc` assigns `r124 -> $8` first (since `$2..$7` are
    // live hard regs across the `PARALLEL`), pushing `r125 -> $9`.
    // In Positive, `r124` occupies `hr = 8` (`hr_occ_count[8] == 2`, so moving
    // `r125 -> 9` preserves an occupant on `hr = 8`). In Negative 1, `r124` is on
    // `hr = 10` (`hr_occ_count[8] == 1`, so `RestoreSpilledParallelClobberPseudosToLocalAlloc`
    // refuses to empty `hr = 8`). In Negative 2, `r125` appears in BOTH a `SET`
    // and a `CLOBBER` of the SAME `PARALLEL`, so the shared detector MUST NOT
    // misclassify `r125` as a dedicated `PARALLEL` clobber.
    cfg.sideband.reg_renumber[124] = keep_second_occupant_on_hr8 ? 8 : 10;
    cfg.sideband.reg_renumber[125] = 8;
    cfg.sideband.max_regno = 130;

    RtlBasicBlock b0;
    b0.id = 0;
    // Keep hard regs `$2, $3, $4, $5, $6, $7` live across `r124`/`r125` so
    // `SimulateLocalBlockAlloc` sees `$8` and `$9` as the lowest free GPRs.
    b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 5 a1)))");
    b0.AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 6 a2) (reg:SI 7 a3)))");
    for (const auto& [p, hr] : cfg.sideband.reg_renumber) {
      if (p >= 124) continue;
      b0.AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI 4 a0) (const_int %d)))", p, hr));
      for (int u = 0; u < 6; ++u) {
        b0.AddPatternOnly(
            absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (const_int 1)))", p, p));
      }
    }
    // High-density local `r124` (`n_refs = 5`, `diff = 3` -> `qty_compare_1`
    // density `5/3 > 1/1`) strictly beats 1-ref `r125` (`diff = 1`, `n_refs = 1`),
    // taking `$8` and pushing `r125 -> $9`.
    b0.AddPatternOnly("(set (reg:SI 124) (plus:SI (reg:SI 4 a0) (const_int 19)))");
    if (also_set_in_same_parallel) {
      b0.AddPatternOnly(
          "(parallel[ (set (reg:SI 125) (plus:SI (reg:SI 4 a0) (const_int 1))) "
          "(clobber (reg:SI 125)) ] ) (expr_list:REG_UNUSED (reg:SI 125) (nil))");
    } else {
      b0.AddPatternOnly(
          "(parallel[ (set (reg:DI 4 a0) (plus:DI (reg:DI 4 a0) (reg:DI 6 a2))) "
          "(clobber (reg:SI 125)) ] ) (expr_list:REG_UNUSED (reg:SI 125) (nil))");
    }
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (plus:SI (reg:SI 2 v0) (reg:SI 124)) "
        "(plus:SI (reg:SI 124) (reg:SI 124)))) (expr_list:REG_DEAD (reg:SI 124) (nil))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (xor:SI (reg:SI 2 v0) (reg:SI 3 v1)))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (xor:SI (reg:SI 2 v0) (reg:SI 6 a2)))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (xor:SI (reg:SI 2 v0) (reg:SI 7 a3)))");
    // Disjoint `DI` spill on `sp+0` using `$8:$9` proves `{8, 9}` is a
    // `DImode` spill pair (`proven_di_spill_pairs.contains(8)`).
    b0.AddPatternOnly("(set (reg:DI 8 t0) (plus:DI (reg:DI 4 a0) (const_int 99)))");
    b0.AddPatternOnly("(set (mem:DI (reg:SI 29 sp)) (reg:DI 8 t0))");
    b0.AddPatternOnly("(set (reg:DI 8 t0) (mem:DI (reg:SI 29 sp)))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (subreg:SI (reg:DI 8 t0) 1)))");
    // Move final consumers of `72..87` into `B1` so they are cross-block
    // global pseudos (not competing in `SimulateLocalBlockAlloc(B0)`), leaving
    // `r124` (`pri = 26666 -> $8`) and `r125` (`pri = 0 -> $9`) as the only
    // overlapping local pseudos in `B0` while `$2..$7` are live hard regs.
    b0.successors = {1};
    b0.SyncRtlInsnsFromInstructions();
    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    for (const auto& [p, _] : cfg.sideband.reg_renumber) {
      if (p >= 124) continue;
      b1.AddPatternOnly(
          absl::StrFormat("(set (reg/i:SI 2 v0) (xor:SI (reg/i:SI 2 v0) (reg:SI %d)))", p));
    }
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    return InvertReload(cfg, o2_prof);
  };

  {
    const absl::StatusOr<RtlControlFlowGraph> pos =
        run_clobber_restore(/*keep_second_occupant_on_hr8=*/true,
                            /*also_set_in_same_parallel=*/false);
    ASSERT_TRUE(pos.ok()) << pos.status();
    ASSERT_TRUE(pos->sideband.reg_renumber.contains(125)) << pos->FormatSummary();
    EXPECT_EQ(pos->sideband.reg_renumber.at(125), 9) << pos->FormatSummary();
  }

  {
    const absl::StatusOr<RtlControlFlowGraph> neg =
        run_clobber_restore(/*keep_second_occupant_on_hr8=*/false,
                            /*also_set_in_same_parallel=*/false);
    ASSERT_TRUE(neg.ok()) << neg.status();
    ASSERT_TRUE(neg->sideband.reg_renumber.contains(125)) << neg->FormatSummary();
    EXPECT_EQ(neg->sideband.reg_renumber.at(125), 8) << neg->FormatSummary();
  }

  // Negative B2 (`SET+CLOBBER` same-`PARALLEL` guard): a pseudo appearing in
  // BOTH a `SET` and a `CLOBBER` of the SAME `PARALLEL` is NEVER misclassified
  // as a dedicated `PARALLEL` clobber (even when `keep_second_occupant_on_hr8`
  // is true).
  {
    const absl::StatusOr<RtlControlFlowGraph> neg_set_clob =
        run_clobber_restore(/*keep_second_occupant_on_hr8=*/true,
                            /*also_set_in_same_parallel=*/true);
    ASSERT_TRUE(neg_set_clob.ok()) << neg_set_clob.status();
    ASSERT_TRUE(neg_set_clob->sideband.reg_renumber.contains(125)) << neg_set_clob->FormatSummary();
    EXPECT_EQ(neg_set_clob->sideband.reg_renumber.at(125), 8) << neg_set_clob->FormatSummary();
  }
}

TEST(InvertReloadUnitTest,
     AlignReconstructedEquivDefsForSched1HoistsCallCrossingPreheaderConstAndClampsEntryArgMem) {
  // Mirrors `function.c:3817-3833` (`assign_parms`) and `sched.c:1620-1622,
  // 1730-1734, 2251-2257`:
  // 1. An unused-in-`B0` incoming stack-arg `REG_EQUIV (MEM)` reload in `B1`
  //    must be reconstructed before `B0`'s first `CALL_INSN` (`flush_pending_lists`).
  // 2. A loop-hoisted `symbol_ref` `REG_EQUIV` def reconstructed in preheader
  //    `B0` crosses `B0`'s `CALL_INSN` in `Phase::kSched1` when the loop body
  //    `B1 -> B1` itself contains a `CALL_INSN` (`reg_n_calls_crossed > 0`,
  //    positive), whereas without a loop-body `CALL_INSN` (`reg_n_calls_crossed
  //    == 0`, negative) `sched.c:1732` keeps the preheader `symbol_ref` def
  //    after `B0`'s `CALL_INSN`.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4300"}};
  auto build_and_lift = [&](bool loop_has_call) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.is_leaf_function = false;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 31};
    cfg.sideband.reg_renumber = {{72, 16}, {73, 17}, {74, 18}, {75, 19}};
    cfg.sideband.max_regno = 80;
    cfg.rpo_blocks.resize(3);

    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b0.AddPatternOnly("(set (reg:SI 73) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    b0.AddPatternOnly("(set (reg:SI 74) (mem/u:SI (plus:SI (reg:SI 72) (const_int 8))))");
    b0.AddPatternOnly("(set (reg:SI 74) (plus:SI (reg:SI 74) (const_int 1)))");
    b0.AddPatternOnly(
        "(set (reg:SI 75) (mem/u:SI (plus:SI (reg:SI 74) (const_int 4)))) "
        "(expr_list:REG_DEAD (reg:SI 74) (nil))");
    b0.AddPatternOnly("(set (reg:SI 4 a0) (reg:SI 75)) (expr_list:REG_DEAD (reg:SI 75) (nil))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"PreCall\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly(
        "(set (reg:SI 72) (plus:SI (reg:SI 72) (reg:SI 2 v0))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    b0.SyncRtlInsnsFromInstructions();
    b0.rtl_insns[6].has_explicit_call_fusage = true;
    auto use_a0 = RtlExpr::Parse("(use (reg:SI 4 a0))");
    EXPECT_TRUE(use_a0.ok());
    b0.rtl_insns[6].call_fusage.push_back(*use_a0);

    RtlBasicBlock& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.successors = {1, 2};
    // Rematerialized loop-invariant `symbol_ref` on proven spill reg `14 t6`
    // (proven via `REG_DEAD (mem ...)` on the incoming stack-arg reload below).
    b1.AddPatternOnly("(set (reg:SI 14 t6) (symbol_ref:SI (\"kTbl\")))");
    b1.AddPatternOnly("(set (reg:SI 2 v0) (mem/u:SI (plus:SI (reg:SI 14 t6) (reg:SI 73))))");
    b1.AddPatternOnly(
        "(set (reg:SI 72) (plus:SI (reg:SI 72) (reg:SI 2 v0))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    if (loop_has_call) {
      b1.AddPatternOnly(
          "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"LoopCall\"))) "
          "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
      b1.AddPatternOnly(
          "(set (reg:SI 72) (plus:SI (reg:SI 72) (reg:SI 2 v0))) "
          "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    }
    // Incoming stack-arg reload at `sp + 96` (`>= post_reload_tsize = 72` ->
    // `argp + 24`) with `REG_DEAD (mem ...)` proving `14 t6` is a spill reg.
    b1.AddPatternOnly("(set (reg:SI 14 t6) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 96))))");
    b1.AddPatternOnly(
        "(set (reg:SI 73) (plus:SI (reg:SI 73) (reg:SI 14 t6))) "
        "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 96))) (nil))");
    b1.AddPatternOnly(
        "(set (pc) (if_then_else (ne (reg:SI 73) (const_int 16)) (label_ref 1) (pc)))");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock& b2 = cfg.rpo_blocks[2];
    b2.id = 2;
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 72)) (expr_list:REG_DEAD (reg:SI 72) (nil))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.SyncRtlInsnsFromInstructions();

    return InvertReload(cfg, o2_prof);
  };

  auto locate_b0_indices = [](const RtlBasicBlock& b0, size_t* call_idx, size_t* arg_mem_idx,
                              size_t* sym_idx, int* sym_regno) {
    *call_idx = b0.instructions.size();
    *arg_mem_idx = b0.instructions.size();
    *sym_idx = b0.instructions.size();
    *sym_regno = -1;
    for (size_t i = 0; i < b0.instructions.size(); ++i) {
      const auto pn = ParsePatternAndNotes(b0.instructions[i]);
      ASSERT_TRUE(pn.ok());
      if (pn->pattern.IsParallel()) {
        *call_idx = i;
        continue;
      }
      if (!pn->pattern.IsSet() || pn->pattern.children.size() != 2 ||
          !pn->pattern.SetDest().IsPseudoReg()) {
        continue;
      }
      if (pn->pattern.SetSrc().op == RtlOp::kMem) {
        *arg_mem_idx = i;
      } else if (pn->pattern.SetSrc().op == RtlOp::kSymbolRef) {
        *sym_idx = i;
        *sym_regno = pn->pattern.SetDest().RegNo();
      }
    }
  };

  // Positive: loop body contains a `CALL_INSN`, so `sym_regno` already crosses
  // a call (`reg_n_calls_crossed > 0`) and `AlignReconstructedEquivDefsForSched1`
  // hoists its preheader def ahead of `B0`'s `CALL_INSN` while keeping the
  // incoming-arg `REG_EQUIV (MEM)` def ahead of `B0`'s `CALL_INSN`.
  {
    const auto lifted = build_and_lift(/*loop_has_call=*/true);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    size_t call_idx = 0;
    size_t arg_mem_idx = 0;
    size_t sym_idx = 0;
    int sym_regno = -1;
    locate_b0_indices(lifted->rpo_blocks[0], &call_idx, &arg_mem_idx, &sym_idx, &sym_regno);
    ASSERT_LT(call_idx, lifted->rpo_blocks[0].instructions.size()) << lifted->FormatSummary();
    ASSERT_LT(arg_mem_idx, lifted->rpo_blocks[0].instructions.size()) << lifted->FormatSummary();
    ASSERT_LT(sym_idx, lifted->rpo_blocks[0].instructions.size()) << lifted->FormatSummary();
    EXPECT_LT(arg_mem_idx, call_idx) << lifted->FormatSummary();
    EXPECT_LT(sym_idx, call_idx) << lifted->FormatSummary();
    ASSERT_TRUE(lifted->sideband.reg_n_calls_crossed.contains(sym_regno));
    EXPECT_GE(lifted->sideband.reg_n_calls_crossed.at(sym_regno), 2) << lifted->FormatSummary();
  }

  // Negative: loop body has no `CALL_INSN`, so `reg_n_calls_crossed == 0` for
  // `sym_regno` and `sched.c:1732` keeps its preheader def after `B0`'s
  // `CALL_INSN` (while the incoming-arg `REG_EQUIV (MEM)` def is still clamped
  // ahead of `B0`'s `CALL_INSN`).
  {
    const auto lifted = build_and_lift(/*loop_has_call=*/false);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    size_t call_idx = 0;
    size_t arg_mem_idx = 0;
    size_t sym_idx = 0;
    int sym_regno = -1;
    locate_b0_indices(lifted->rpo_blocks[0], &call_idx, &arg_mem_idx, &sym_idx, &sym_regno);
    ASSERT_LT(call_idx, lifted->rpo_blocks[0].instructions.size()) << lifted->FormatSummary();
    ASSERT_LT(arg_mem_idx, lifted->rpo_blocks[0].instructions.size()) << lifted->FormatSummary();
    ASSERT_LT(sym_idx, lifted->rpo_blocks[0].instructions.size()) << lifted->FormatSummary();
    EXPECT_LT(arg_mem_idx, call_idx) << lifted->FormatSummary();
    EXPECT_GT(sym_idx, call_idx) << lifted->FormatSummary();
    const auto nc_it = lifted->sideband.reg_n_calls_crossed.find(sym_regno);
    EXPECT_EQ(nc_it != lifted->sideband.reg_n_calls_crossed.end() ? nc_it->second : 0, 0)
        << lifted->FormatSummary();
  }

  // Sinking (`1 -> 0` erasure, `rtl_liveness.cc:2567-2569`, `sched.c:2251`):
  // a reconstructed `REG_EQUIV (mem/u (symbol_ref))` used only in `B1`
  // (`insert_at_entry = true`, `used_in_b0 = false`) is placed at
  // `before_b0_tail` ahead of `B0`'s `CALL_INSN` (`reg_n_calls_crossed == 1`):
  // - With a normal call (`is_const_call = false`, `FlushPendingLists`), the
  //   def stays before the call (`def_idx < call_idx`) with
  //   `reg_n_calls_crossed == 1`.
  // - With a `CONST_CALL_P` libcall (`REG_LIBCALL`..`REG_RETVAL`), `sched1`
  //   sinks the def past the call (`def_idx > call_idx`, `1 -> 0` calls
  //   crossed), and the stale `reg_n_calls_crossed` entry MUST be erased.
  auto run_sink_past_call_case = [&](bool is_const_libcall) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.is_leaf_function = false;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.saved_gpr_regnos = {16, 17, 31};
    cfg.sideband.reg_renumber = {{72, 16}, {73, 17}};
    cfg.sideband.max_regno = 76;
    cfg.rpo_blocks.resize(2);

    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b0.AddPatternOnly(is_const_libcall ? "(set (reg:SI 4 a0) (plus:SI (reg:SI 72) (const_int 1))) "
                                         "(insn_list:REG_LIBCALL (nil))"
                                       : "(set (reg:SI 4 a0) (plus:SI (reg:SI 72) (const_int 1)))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"__divsi3\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly(is_const_libcall
                          ? "(set (reg:SI 73) (reg:SI 2 v0)) "
                            "(expr_list:REG_DEAD (reg:SI 2 v0) (insn_list:REG_RETVAL (nil)))"
                          : "(set (reg:SI 73) (reg:SI 2 v0)) "
                            "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 73) (mult:SI (reg:SI 73) (reg:SI 72))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) ] )");
    b0.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 73) (const_int 2)))");
    b0.SyncRtlInsnsFromInstructions();
    b0.rtl_insns[2].has_explicit_call_fusage = true;
    auto use_a0 = RtlExpr::Parse("(use (reg:SI 4 a0))");
    EXPECT_TRUE(use_a0.ok());
    b0.rtl_insns[2].call_fusage.push_back(*use_a0);

    RtlBasicBlock& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.AddPatternOnly("(set (reg:SI 14 t6) (mem/u:SI (symbol_ref:SI (\"kConst\"))))");
    b1.AddPatternOnly(
        "(set (reg:SI 73) (plus:SI (reg:SI 73) (reg:SI 14 t6))) "
        "(expr_list:REG_DEAD (mem/u:SI (symbol_ref:SI (\"kConst\"))) (nil))");
    b1.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 73)) (expr_list:REG_DEAD (reg:SI 73) (nil))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();

    return InvertReload(cfg, o2_prof);
  };
  for (bool is_const_libcall : {false, true}) {
    const auto lifted = run_sink_past_call_case(is_const_libcall);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    const RtlBasicBlock& lb0 = lifted->rpo_blocks[0];
    size_t call_idx = lb0.instructions.size();
    size_t mem_def_idx = lb0.instructions.size();
    int mem_pseudo = -1;
    for (size_t i = 0; i < lb0.instructions.size(); ++i) {
      const auto pn = ParsePatternAndNotes(lb0.instructions[i]);
      ASSERT_TRUE(pn.ok());
      if (pn->pattern.IsParallel()) {
        call_idx = i;
      } else if (pn->pattern.IsSet() && pn->pattern.children.size() == 2 &&
                 pn->pattern.SetDest().IsPseudoReg() && pn->pattern.SetSrc().op == RtlOp::kMem) {
        mem_def_idx = i;
        mem_pseudo = pn->pattern.SetDest().RegNo();
      }
    }
    ASSERT_LT(call_idx, lb0.instructions.size()) << lifted->FormatSummary();
    ASSERT_LT(mem_def_idx, lb0.instructions.size()) << lifted->FormatSummary();
    ASSERT_GE(mem_pseudo, 72) << lifted->FormatSummary();
    if (is_const_libcall) {
      EXPECT_GT(mem_def_idx, call_idx) << lifted->FormatSummary();
      EXPECT_FALSE(lifted->sideband.reg_n_calls_crossed.contains(mem_pseudo))
          << lifted->FormatSummary();
    } else {
      EXPECT_LT(mem_def_idx, call_idx) << lifted->FormatSummary();
      ASSERT_TRUE(lifted->sideband.reg_n_calls_crossed.contains(mem_pseudo))
          << lifted->FormatSummary();
      EXPECT_EQ(lifted->sideband.reg_n_calls_crossed.at(mem_pseudo), 1) << lifted->FormatSummary();
    }
  }
}

TEST(InvertReloadUnitTest,
     RestoreFindEquivRegInheritedMemEquivReloadsGuardsEarlyPosRotationPositiveAndNegative) {
  // Mirrors `reload.c:5348-5696` (`find_equiv_reg`) and `function.c:3817-3833`:
  // - Positive (incoming-arg `REG_EQUIV (MEM)`, `base_off >= post_reload_tsize`):
  //   restoring the inherited address operand rotates the incoming-arg def to
  //   `early_pos` (right after leading reg-arg copies, ahead of unrelated local
  //   frame stores).
  // - Negative (local-frame `REG_EQUIV (MEM)`, `base_off < post_reload_tsize`):
  //   an intervening store initializing that local frame slot MUST block early
  //   rotation (`store_idx < def_idx < match_i`), while still restoring the
  //   inherited operand on the consumer store.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4300"}};

  auto run_case = [&](bool incoming_arg_slot) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.is_leaf_function = false;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 31};
    cfg.sideband.reg_renumber = {{72, 16}, {73, 17}, {74, 18}};
    cfg.sideband.max_regno = 86;
    cfg.rpo_blocks.resize(2);

    // `post_reload_tsize = 32 + 16 + 16 = 64`: `sp + 24` is local-frame (< 64),
    // `sp + 96` is incoming-arg (>= 64).
    const std::string slot_mem = incoming_arg_slot
                                     ? "(mem:SI (plus:SI (reg:SI 29 sp) (const_int 96)))"
                                     : "(mem:SI (plus:SI (reg:SI 29 sp) (const_int 24)))";

    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    // 0: Leading reg-arg copy (`early_pos = 1`).
    b0.AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    // 1: Local-frame store at `sp + 24` (unrelated to `sp + 96` in positive
    //    case; initializes `sp + 24` in negative case).
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 72))");
    if (!incoming_arg_slot) {
      // Existing local-frame `REG_EQUIV (MEM)` def of unallocated pseudo `85`
      // strictly AFTER the initializing store to `sp + 24`.
      b0.AddPatternOnly(absl::StrCat("(set (reg:SI 85) ", slot_mem, ") (expr_list:REG_EQUIV ",
                                     slot_mem, " (nil))"));
    }
    // Load `slot_mem` into allocated `r74` (`$18`), then store an unallocated
    // incoming-arg `REG_EQUIV` pseudo (reloaded via proven spill reg `14 t6`
    // from `sp + 100` with `REG_DEAD (mem)`) through `(mem:SI (reg:SI 74))`.
    b0.AddPatternOnly(absl::StrCat("(set (reg:SI 74) ", slot_mem, ")"));
    b0.AddPatternOnly("(set (reg:SI 14 t6) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 100))))");
    b0.AddPatternOnly(
        "(set (mem:SI (reg:SI 74)) (reg:SI 14 t6)) "
        "(expr_list:REG_DEAD (reg:SI 74) "
        "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 100))) (nil)))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    // Incoming-arg reload via `15 t7` with `REG_DEAD (mem)` proves `15 t7` as
    // a second single-GPR spill reg (`proven_single_gpr_spills >= 2`), and in
    // the positive case also reconstructs the incoming-arg `REG_EQUIV` def.
    b1.AddPatternOnly("(set (reg:SI 15 t7) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 96))))");
    b1.AddPatternOnly(
        "(set (reg:SI 73) (plus:SI (reg:SI 72) (reg:SI 15 t7))) "
        "(expr_list:REG_DEAD (reg:SI 72) "
        "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 96))) (nil)))");
    b1.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 73)) (expr_list:REG_DEAD (reg:SI 73) (nil))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();

    return InvertReload(cfg, o2_prof);
  };

  // Positive: incoming-arg `REG_EQUIV` (`sp + 96`) is inherited by `r74`'s
  // load + indirect store AND rotated back to `early_pos = 1` (ahead of the
  // local-frame store to `sp + 24`).
  {
    const auto lifted = run_case(/*incoming_arg_slot=*/true);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    const RtlBasicBlock& lb0 = lifted->rpo_blocks[0];
    size_t arg_def_idx = lb0.instructions.size();
    size_t local_store_idx = lb0.instructions.size();
    size_t copy_r74_idx = lb0.instructions.size();
    size_t indirect_store_idx = lb0.instructions.size();
    int arg_pseudo = -1;
    int copy_r74_src_pseudo = -1;
    int indirect_store_addr_pseudo = -1;
    for (size_t i = 0; i < lb0.instructions.size(); ++i) {
      const auto pn = ParsePatternAndNotes(lb0.instructions[i]);
      ASSERT_TRUE(pn.ok());
      if (!pn->pattern.IsSet() || pn->pattern.children.size() != 2) continue;
      const RtlExpr& dst = pn->pattern.SetDest();
      const RtlExpr& src = pn->pattern.SetSrc();
      const bool has_equiv =
          std::any_of(pn->reg_notes.begin(), pn->reg_notes.end(),
                      [](const RtlRegNote& n) { return n.kind == RtlMachineMode::kRegEquiv; });
      if (dst.IsPseudoReg() && src.op == RtlOp::kMem && has_equiv &&
          src.children[0].op == RtlOp::kPlus && src.children[0].children.size() == 2 &&
          src.children[0].children[1].IsConstInt() && src.children[0].children[1].int_val == 32) {
        arg_def_idx = i;
        arg_pseudo = dst.RegNo();
      } else if (dst.op == RtlOp::kMem && dst.children[0].op == RtlOp::kPlus &&
                 dst.children[0].children.size() == 2 && dst.children[0].children[1].IsConstInt() &&
                 dst.children[0].children[1].int_val == 24) {
        local_store_idx = i;
      } else if (dst.IsPseudoReg() && dst.RegNo() == 74 && src.IsPseudoReg()) {
        copy_r74_idx = i;
        copy_r74_src_pseudo = src.RegNo();
      } else if (dst.op == RtlOp::kMem && dst.children[0].IsPseudoReg()) {
        indirect_store_idx = i;
        indirect_store_addr_pseudo = dst.children[0].RegNo();
      }
    }
    ASSERT_GE(arg_pseudo, 72) << lifted->FormatSummary();
    ASSERT_LT(arg_def_idx, lb0.instructions.size()) << lifted->FormatSummary();
    ASSERT_LT(local_store_idx, lb0.instructions.size()) << lifted->FormatSummary();
    ASSERT_LT(copy_r74_idx, lb0.instructions.size()) << lifted->FormatSummary();
    ASSERT_LT(indirect_store_idx, lb0.instructions.size()) << lifted->FormatSummary();
    EXPECT_LT(arg_def_idx, local_store_idx) << lifted->FormatSummary();
    EXPECT_EQ(copy_r74_src_pseudo, arg_pseudo) << lifted->FormatSummary();
    EXPECT_EQ(indirect_store_addr_pseudo, arg_pseudo) << lifted->FormatSummary();
  }

  // Negative: local-frame `REG_EQUIV` (`sp + 24`, pseudo `85`) still rewrites
  // `r74`'s load + indirect store (proving `RestoreFindEquivRegInheritedMemEquivReloads`
  // ran), but the intervening store to `sp + 24` blocks early rotation so `r85`'s
  // def stays strictly AFTER the initializing store (`local_store_idx < def_idx < copy_r74_idx`).
  {
    const auto lifted = run_case(/*incoming_arg_slot=*/false);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    const RtlBasicBlock& lb0 = lifted->rpo_blocks[0];
    size_t r85_def_idx = lb0.instructions.size();
    size_t local_store_idx = lb0.instructions.size();
    size_t copy_r74_idx = lb0.instructions.size();
    size_t indirect_store_idx = lb0.instructions.size();
    for (size_t i = 0; i < lb0.instructions.size(); ++i) {
      const auto pn = ParsePatternAndNotes(lb0.instructions[i]);
      ASSERT_TRUE(pn.ok());
      if (!pn->pattern.IsSet() || pn->pattern.children.size() != 2) continue;
      const RtlExpr& dst = pn->pattern.SetDest();
      const RtlExpr& src = pn->pattern.SetSrc();
      if (dst.IsPseudoReg() && dst.RegNo() == 85 && src.op == RtlOp::kMem) {
        r85_def_idx = i;
      } else if (dst.op == RtlOp::kMem && dst.children[0].op == RtlOp::kPlus &&
                 dst.children[0].children.size() == 2 && dst.children[0].children[1].IsConstInt() &&
                 dst.children[0].children[1].int_val == 24) {
        local_store_idx = i;
      } else if (dst.IsPseudoReg() && dst.RegNo() == 74 && src.IsPseudoReg() && src.RegNo() == 85) {
        copy_r74_idx = i;
      } else if (dst.op == RtlOp::kMem && dst.children[0].IsPseudoReg() &&
                 dst.children[0].RegNo() == 85) {
        indirect_store_idx = i;
      }
    }
    ASSERT_LT(local_store_idx, lb0.instructions.size()) << lifted->FormatSummary();
    ASSERT_LT(r85_def_idx, lb0.instructions.size()) << lifted->FormatSummary();
    ASSERT_LT(copy_r74_idx, lb0.instructions.size()) << lifted->FormatSummary();
    ASSERT_LT(indirect_store_idx, lb0.instructions.size()) << lifted->FormatSummary();
    EXPECT_LT(local_store_idx, r85_def_idx) << lifted->FormatSummary();
    EXPECT_LT(r85_def_idx, copy_r74_idx) << lifted->FormatSummary();
  }
}

TEST(InvertReloadUnitTest,
     FoldSpilledConstDoubleReloadsCrossBlockNonOrphanDominationAndNoteGating) {
  // Mirrors `reload1.c:541-595, 1917-1929`, `local-alloc.c:472, 2092-2093`,
  // and `sched.c:3545-3625`:
  // - Positive (dominated cross-block non-orphan): rematerialized
  //   `(const_double:DF 1.0)` reloads in `B0` and dominated `B1` without orphan
  //   `REG_DEAD` unify into a single cross-block `REG_EQUIV` pseudo defined in
  //   `B0` (`reg_basic_block == REG_BLOCK_GLOBAL`), and `B1`'s consumer does NOT
  //   receive a spurious `REG_DEAD` note.
  // - Negative 1 (single-block non-orphan): rematerialization in `B0` only
  //   keeps `blks.size() == 1` in `target_note_pseudos`, attaching `(REG_DEAD p)`
  //   on its consumer for `local-alloc` (`find_free_reg`).
  // - Negative 2 (non-dominating sibling blocks `B1`, `B2` with no load in `B0`):
  //   `B1` does NOT dominate `B2`, so `B1` and `B2` get distinct `REG_EQUIV`
  //   pseudos rather than unifying across non-dominating siblings.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  auto run_case = [&](bool load_in_b0, bool load_in_b1, bool load_in_b2) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.reg_renumber[72] = 52;  // `$f20`
    cfg.sideband.reg_renumber[73] = 54;  // `$f22`
    cfg.sideband.reg_renumber[74] = 4;   // `$a0`
    cfg.sideband.basic_block_live_at_start[0] = {4, 52, 54, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {52, 54, 29, 31};
    cfg.sideband.basic_block_live_at_start[2] = {52, 54, 29, 31};
    cfg.rpo_blocks.resize(3);

    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1, 2};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -64)))");
    // Prove `$f14` (46) as a reload spill FPR via a stack spill slot `[sp+24]`.
    b0.AddPatternOnly("(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:DF 72))");
    b0.AddPatternOnly("(set (reg:DF 46 $f14) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24))))");
    b0.AddPatternOnly("(set (reg:DF 73) (plus:DF (reg:DF 73) (reg:DF 46 $f14)))");
    if (load_in_b0) {
      b0.AddPatternOnly("(set (reg:DF 46 $f14) (const_double:DF (cc0) 0 1072693248))");
      b0.AddPatternOnly("(set (reg:DF 72) (plus:DF (reg:DF 72) (reg:DF 46 $f14)))");
    }
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 74) (const_int 0)) (label_ref L2) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 74) (nil))");
    b0.SyncRtlInsnsFromInstructions();

    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = false;
    b1.predecessors = {0};
    if (load_in_b1) {
      b1.AddPatternOnly("(set (reg:DF 46 $f14) (const_double:DF (cc0) 0 1072693248))");
      b1.AddPatternOnly("(set (reg:DF 73) (plus:DF (reg:DF 73) (reg:DF 46 $f14)))");
    }
    b1.AddPatternOnly("(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 72) (reg:DF 73)))");
    b1.AddPatternOnly("(use (reg/i:DF 32 $f0))");
    b1.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 64)))");
    b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b1.SyncRtlInsnsFromInstructions();

    auto& b2 = cfg.rpo_blocks[2];
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0};
    if (load_in_b2) {
      b2.AddPatternOnly("(set (reg:DF 46 $f14) (const_double:DF (cc0) 0 1072693248))");
      b2.AddPatternOnly("(set (reg:DF 73) (minus:DF (reg:DF 73) (reg:DF 46 $f14)))");
    }
    b2.AddPatternOnly("(set (reg/i:DF 32 $f0) (minus:DF (reg:DF 72) (reg:DF 73)))");
    b2.AddPatternOnly("(use (reg/i:DF 32 $f0))");
    b2.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 64)))");
    b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b2.SyncRtlInsnsFromInstructions();

    return InvertReload(cfg, o2_prof);
  };

  auto collect_cd_defs_and_consumers = [](const RtlControlFlowGraph& lifted) {
    struct Info {
      std::vector<std::pair<size_t, int>> defs;
      std::vector<std::tuple<size_t, int, bool>> consumers;
    } out;
    absl::btree_set<int> cd_pseudos;
    for (size_t b = 0; b < lifted.rpo_blocks.size(); ++b) {
      for (const std::string& insn : lifted.rpo_blocks[b].instructions) {
        auto pn = ParsePatternAndNotes(insn);
        if (!pn.ok() || !pn->pattern.IsSet() || pn->pattern.children.size() != 2) continue;
        const RtlExpr& dst = pn->pattern.SetDest();
        const RtlExpr& src = pn->pattern.SetSrc();
        if (dst.IsPseudoReg() && src.op == RtlOp::kConstDouble) {
          out.defs.emplace_back(b, dst.RegNo());
          cd_pseudos.insert(dst.RegNo());
        }
      }
    }
    for (size_t b = 0; b < lifted.rpo_blocks.size(); ++b) {
      for (const std::string& insn : lifted.rpo_blocks[b].instructions) {
        auto pn = ParsePatternAndNotes(insn);
        if (!pn.ok() || !pn->pattern.IsSet() || pn->pattern.children.size() != 2) continue;
        const RtlExpr& dst = pn->pattern.SetDest();
        const RtlExpr& src = pn->pattern.SetSrc();
        if (dst.IsPseudoReg() && (src.op == RtlOp::kPlus || src.op == RtlOp::kMinus) &&
            src.children.size() == 2 && src.children[1].IsPseudoReg() &&
            cd_pseudos.contains(src.children[1].RegNo())) {
          const int p = src.children[1].RegNo();
          const bool has_dead =
              std::any_of(pn->reg_notes.begin(), pn->reg_notes.end(), [&](const RtlRegNote& n) {
                return n.kind == RtlMachineMode::kRegDead && n.datum.IsPseudoReg() &&
                       n.datum.RegNo() == p;
              });
          out.consumers.emplace_back(b, p, has_dead);
        }
      }
    }
    return out;
  };

  // Positive: dominated `B0` + `B1` unify into a single pseudo defined in `B0`,
  // and neither `B0` nor `B1` attaches a spurious `REG_DEAD` on consumers.
  {
    const auto lifted = run_case(/*load_in_b0=*/true, /*load_in_b1=*/true, /*load_in_b2=*/false);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    const auto info = collect_cd_defs_and_consumers(*lifted);
    ASSERT_EQ(info.defs.size(), 1u) << lifted->FormatSummary();
    EXPECT_EQ(info.defs[0].first, 0u) << lifted->FormatSummary();
    const int p = info.defs[0].second;
    ASSERT_EQ(info.consumers.size(), 2u) << lifted->FormatSummary();
    for (const auto& [cb, cp, has_dead] : info.consumers) {
      EXPECT_EQ(cp, p) << lifted->FormatSummary();
      EXPECT_FALSE(has_dead) << "block " << cb << "\n" << lifted->FormatSummary();
    }
  }

  // Negative 1: single-block `B0` only keeps `p` in `target_note_pseudos`,
  // attaching `(REG_DEAD p)` on its consumer in `B0`.
  {
    const auto lifted = run_case(/*load_in_b0=*/true, /*load_in_b1=*/false, /*load_in_b2=*/false);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    const auto info = collect_cd_defs_and_consumers(*lifted);
    ASSERT_EQ(info.defs.size(), 1u) << lifted->FormatSummary();
    ASSERT_EQ(info.consumers.size(), 1u) << lifted->FormatSummary();
    EXPECT_EQ(std::get<1>(info.consumers[0]), info.defs[0].second) << lifted->FormatSummary();
    EXPECT_TRUE(std::get<2>(info.consumers[0])) << lifted->FormatSummary();
  }

  // Negative 2: non-dominating siblings `B1` and `B2` (no load in `B0`) remain
  // two distinct single-block pseudos (one per block), each with `(REG_DEAD p)`.
  {
    const auto lifted = run_case(/*load_in_b0=*/false, /*load_in_b1=*/true, /*load_in_b2=*/true);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    const auto info = collect_cd_defs_and_consumers(*lifted);
    ASSERT_EQ(info.defs.size(), 2u) << lifted->FormatSummary();
    EXPECT_NE(info.defs[0].second, info.defs[1].second) << lifted->FormatSummary();
    ASSERT_EQ(info.consumers.size(), 2u) << lifted->FormatSummary();
    EXPECT_TRUE(std::get<2>(info.consumers[0])) << lifted->FormatSummary();
    EXPECT_TRUE(std::get<2>(info.consumers[1])) << lifted->FormatSummary();
  }
}

TEST(InvertReloadUnitTest,
     HoistsLoopInvariantConstThroughNestedLoopsToOutermostDominatingPreheaderAndGuardsMultiEntry) {
  // Mirrors `loop.c:433-438` (`loop_optimize` innermost-to-outermost): an inner
  // loop constant rematerialized in B2 hoists all the way to the outermost SCC's
  // unique dominating external preheader B0 (positive), whereas an irreducible
  // second external entry into the SCC suppresses hoisting (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};

  auto run_case = [&](bool add_second_external_entry) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.max_regno = 76;
    cfg.sideband.reg_renumber = {{72, 16}, {73, 17}, {74, 18}, {75, 20}};
    cfg.rpo_blocks.resize(7);
    for (size_t i = 0; i < cfg.rpo_blocks.size(); ++i) {
      cfg.rpo_blocks[i].id = static_cast<uint32_t>(i);
    }

    // B0: function entry -> {B6, B1} (keeps non-entry preheader B1 distinct from B0).
    cfg.rpo_blocks[0].successors = {6, 1};
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
        "(label_ref L4) (pc)))");

    // B1: unique dominating external preheader of outermost SCC {B2, B3, B4}.
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].successors = {2};
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 16 s0) (const_int 0))");

    // B2: outer loop header -> B3 (inner loop).
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].predecessors = {1, 4};
    cfg.rpo_blocks[2].successors = {3};
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg:SI 17 s1) (const_int 0))");

    // B3: inner loop body with self back-edge B3 -> B3 and exit B3 -> B4.
    cfg.rpo_blocks[3].has_label = true;
    cfg.rpo_blocks[3].predecessors =
        add_second_external_entry ? std::vector<size_t>{2, 3, 6} : std::vector<size_t>{2, 3};
    cfg.rpo_blocks[3].successors = {3, 4};
    cfg.rpo_blocks[3].AddPatternOnly("(set (reg:SI 14 t6) (symbol_ref:SI (\"g_tbl\")))");
    cfg.rpo_blocks[3].AddPatternOnly(
        "(set (reg:SI 20 s4) (plus:SI (reg:SI 20 s4) (reg:SI 14 t6)))");
    cfg.rpo_blocks[3].AddPatternOnly("(set (reg:SI 17 s1) (plus:SI (reg:SI 17 s1) (const_int 1)))");
    cfg.rpo_blocks[3].AddPatternOnly(
        "(set (pc) (if_then_else (lt:SI (reg:SI 17 s1) (const_int 3)) "
        "(label_ref L1) (pc)))");

    // B4: outer latch -> B2 or exit -> B5.
    cfg.rpo_blocks[4].predecessors = {3};
    cfg.rpo_blocks[4].successors = {2, 5};
    cfg.rpo_blocks[4].AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (const_int 1)))");
    cfg.rpo_blocks[4].AddPatternOnly(
        "(set (pc) (if_then_else (lt:SI (reg:SI 16 s0) (const_int 4)) "
        "(label_ref L0) (pc)))");

    // B5: exit.
    cfg.rpo_blocks[5].has_label = true;
    cfg.rpo_blocks[5].predecessors =
        add_second_external_entry ? std::vector<size_t>{4} : std::vector<size_t>{4, 6};
    cfg.rpo_blocks[5].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 20 s4))");
    cfg.rpo_blocks[5].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[5].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    // B6: alternate branch from B0 — either exits to B5 (single-entry SCC)
    // or enters B3 directly (multi-entry irreducible SCC).
    cfg.rpo_blocks[6].has_label = true;
    cfg.rpo_blocks[6].predecessors = {0};
    cfg.rpo_blocks[6].successors =
        add_second_external_entry ? std::vector<size_t>{3} : std::vector<size_t>{5};
    cfg.rpo_blocks[6].AddPatternOnly("(set (reg:SI 17 s1) (const_int 1))");
    cfg.rpo_blocks[6].AddPatternOnly(add_second_external_entry ? "(set (pc) (label_ref L1))"
                                                               : "(set (pc) (label_ref L2))");
    return InvertReload(cfg, o2_prof);
  };

  // Positive: hoisted `REG_EQUIV (symbol_ref "g_tbl")` lands in B1 (outermost
  // unique dominating preheader of {B2, B3, B4}) rather than remaining in B3.
  {
    const auto lifted = run_case(/*add_second_external_entry=*/false);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    bool b1_has_sym = false;
    for (const std::string& s : lifted->rpo_blocks[1].instructions) {
      if (s.find("(symbol_ref:SI (\"g_tbl\"))") != std::string::npos) b1_has_sym = true;
    }
    EXPECT_TRUE(b1_has_sym) << lifted->FormatSummary();
  }

  // Negative: with second external entry B6 -> B3, {B2, B3, B4} has no unique
  // dominating preheader, so `(symbol_ref:SI ("g_tbl"))` does NOT hoist to B1.
  {
    const auto lifted = run_case(/*add_second_external_entry=*/true);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    for (const std::string& s : lifted->rpo_blocks[1].instructions) {
      EXPECT_EQ(s.find("(symbol_ref:SI (\"g_tbl\"))"), std::string::npos)
          << lifted->FormatSummary();
    }
  }
}

TEST_F(InvertReloadTest, ReconstructsAlteredSiSfGprSubregAcrossMfc1Mtc1ParallelFixAndRegEqual) {
  // Mirrors `reload.c:1013-1025` (`push_reload`), `final.c:2095-2107`
  // (`alter_subreg`), `reload1.c:2309-2326, 5641`, and
  // `config/mips/mips.md:2485-2575` (`fix_trunc*`): Stage 5 (`InvertReload`)
  // reconstructs `(subreg:SF (reg:SI p) 0)` from bare `(reg:SF gpr)` on
  // `mfc1`/`mtc1` constraint reloads, `PARALLEL` `fix_trunc*` consumers with
  // `CLOBBER`s, and `REG_EQUAL` notes, while rejecting fixed `$fp`, intervening
  // GPR overwrites, ambiguous live pseudos, and live-out `PARALLEL` FPR inputs.
  CompilationProfile o2_prof;
  o2_prof.optimize_level = 2;
  o2_prof.c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"};

  // Positive 1: `mfc1` into bare `(reg:SF 30 $fp)` (`frame_pointer_needed=false`)
  // + integer read `(reg:SI 73)` + `mtc1` from bare `(reg:SF 30 $fp)` + `plus:SF`
  // carrying `(REG_DEAD (reg:SI 73))` and `REG_EQUAL` with bare `(reg:SF 30 $fp)`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.basic_block_live_at_start[0] = {4, 29, 31, 44, 46};
    cfg.sideband.reg_renumber = {{72, 2}, {73, 30}};
    cfg.sideband.reg_n_sets = {{72, 1}, {73, 1}};
    cfg.sideband.reg_n_refs = {{72, 2}, {73, 3}};
    cfg.sideband.max_regno = 74;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SF 36 $f4) (minus:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))");
    b0.AddPatternOnly("(set (reg:SF 30 $fp) (reg:SF 36 $f4))");
    b0.AddPatternOnly("(set (reg:SI 72) (and:SI (reg:SI 73) (const_int 4095)))");
    b0.AddPatternOnly(
        "(set (mem:SI (reg:SI 4 a0)) (reg:SI 72)) "
        "(expr_list:REG_DEAD (reg:SI 72) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))");
    b0.AddPatternOnly("(set (reg:SF 48 $f16) (reg:SF 30 $fp))");
    b0.AddPatternOnly(
        "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 44 $f12) (reg:SF 48 $f16))) "
        "(expr_list:REG_DEAD (reg:SF 44 $f12) (expr_list:REG_DEAD (reg:SI 73) "
        "(expr_list:REG_EQUAL (plus:SF (reg:SF 44 $f12) (reg:SF 30 $fp)) (nil))))");
    b0.AddPatternOnly("(use (reg/i:SF 32 $f0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks.push_back(std::move(b0));

    const auto out = InvertReload(cfg, o2_prof);
    ASSERT_TRUE(out.ok()) << out.status();
    bool saw_subreg_def = false;
    bool saw_subreg_add = false;
    bool saw_subreg_equal = false;
    for (const std::string& insn : out->rpo_blocks[0].instructions) {
      const auto pn = ParsePatternAndNotes(insn);
      ASSERT_TRUE(pn.ok()) << insn;
      if (pn->pattern.IsSet() && pn->pattern.SetDest().IsSubreg() &&
          pn->pattern.SetDest().mode == RtlMachineMode::kSF &&
          !pn->pattern.SetDest().children.empty() &&
          pn->pattern.SetDest().children[0].IsPseudoReg() &&
          pn->pattern.SetDest().children[0].RegNo() == 73 &&
          pn->pattern.SetSrc().op == RtlOp::kMinus) {
        saw_subreg_def = true;
      }
      if (pn->pattern.IsSet() && pn->pattern.SetSrc().op == RtlOp::kPlus &&
          pn->pattern.SetSrc().children.size() == 2 &&
          pn->pattern.SetSrc().children[1].IsSubreg() &&
          pn->pattern.SetSrc().children[1].mode == RtlMachineMode::kSF &&
          !pn->pattern.SetSrc().children[1].children.empty() &&
          pn->pattern.SetSrc().children[1].children[0].IsPseudoReg() &&
          pn->pattern.SetSrc().children[1].children[0].RegNo() == 73) {
        saw_subreg_add = true;
        for (const RtlRegNote& rn : pn->reg_notes) {
          if (rn.kind == RtlMachineMode::kRegEqual && rn.datum.op == RtlOp::kPlus &&
              rn.datum.children.size() == 2 && rn.datum.children[1].IsSubreg() &&
              !rn.datum.children[1].children.empty() &&
              rn.datum.children[1].children[0].IsPseudoReg() &&
              rn.datum.children[1].children[0].RegNo() == 73) {
            saw_subreg_equal = true;
          }
        }
      }
    }
    EXPECT_TRUE(saw_subreg_def) << out->FormatSummary();
    EXPECT_TRUE(saw_subreg_add) << out->FormatSummary();
    EXPECT_TRUE(saw_subreg_equal) << out->FormatSummary();
  }

  // Positive 2 (`PARALLEL` `fix_truncsfsi2` with `CLOBBER` overwriting `$f0` +
  // `REG_DEAD` pseudo discovery).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    cfg.sideband.reg_renumber = {{72, 2}};
    cfg.sideband.reg_n_sets = {{72, 1}};
    cfg.sideband.reg_n_refs = {{72, 2}};
    cfg.sideband.max_regno = 73;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly(
        "(set (reg:SI 72) (xor:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))");
    b0.AddPatternOnly("(set (reg:SF 32 $f0) (reg:SF 2 v0))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg/i:SI 2 v0) (fix:SI (reg:SF 32 $f0))) "
        "(clobber (reg:SI 3 v1)) (clobber (reg:SF 32 $f0)) ] ) "
        "(expr_list:REG_DEAD (reg:SI 72) (nil))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks.push_back(std::move(b0));

    const auto out = InvertReload(cfg, o2_prof);
    ASSERT_TRUE(out.ok()) << out.status();
    bool saw_folded_fix = false;
    bool saw_leftover_mtc1 = false;
    for (const std::string& insn : out->rpo_blocks[0].instructions) {
      const auto pn = ParsePatternAndNotes(insn);
      ASSERT_TRUE(pn.ok()) << insn;
      if (pn->pattern.IsSet() && pn->pattern.SetDest().IsHardReg() &&
          pn->pattern.SetDest().RegNo() == 32 && pn->pattern.SetSrc().IsHardReg()) {
        saw_leftover_mtc1 = true;
      }
      if (pn->pattern.IsParallel() && !pn->pattern.children.empty() &&
          pn->pattern.children[0].IsSet() && pn->pattern.children[0].SetSrc().op == RtlOp::kFix &&
          !pn->pattern.children[0].SetSrc().children.empty()) {
        const RtlExpr& arg = pn->pattern.children[0].SetSrc().children[0];
        if (arg.IsSubreg() && arg.mode == RtlMachineMode::kSF && !arg.children.empty() &&
            arg.children[0].IsPseudoReg() && arg.children[0].RegNo() == 72) {
          saw_folded_fix = true;
        }
      }
    }
    EXPECT_TRUE(saw_folded_fix) << out->FormatSummary();
    EXPECT_FALSE(saw_leftover_mtc1) << out->FormatSummary();
  }

  // Negative 1: `frame_pointer_needed = true` refuses to reconstruct
  // `(subreg:SF (reg:SI p) 0)` for `$30 $fp`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.basic_block_live_at_start[0] = {29, 30, 31, 44};
    cfg.sideband.reg_renumber = {{73, 30}};
    cfg.sideband.reg_n_sets = {{73, 1}};
    cfg.sideband.reg_n_refs = {{73, 2}};
    cfg.sideband.max_regno = 74;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SF 48 $f16) (reg:SF 30 $fp))");
    b0.AddPatternOnly(
        "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 44 $f12) (reg:SF 48 $f16))) "
        "(expr_list:REG_DEAD (reg:SF 44 $f12) (expr_list:REG_DEAD (reg:SI 73) (nil)))");
    b0.AddPatternOnly("(use (reg/i:SF 32 $f0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks.push_back(std::move(b0));

    const auto out = InvertReload(cfg, o2_prof);
    ASSERT_TRUE(out.ok()) << out.status();
    EXPECT_EQ(out->FormatSummary().find("(subreg:SF (reg:SI 73)"), std::string::npos)
        << out->FormatSummary();
  }

  // Negative 2: intervening GPR overwrite clobbers `$16 s0` between `(set
  // (reg:SI 72) ...)` and `mtc1 (reg:SF 34 $f2) (reg:SF 16 s0)`, blocking
  // reconstruction of `(subreg:SF (reg:SI 72) 0)`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31, 44};
    cfg.sideband.reg_renumber = {{72, 16}};
    cfg.sideband.reg_n_sets = {{72, 1}};
    cfg.sideband.reg_n_refs = {{72, 2}};
    cfg.sideband.max_regno = 73;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 72) (xor:SI (reg:SI 4 a0) (reg:SI 5 a1)))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (const_int 0))");
    b0.AddPatternOnly("(set (reg:SF 34 $f2) (reg:SF 16 s0))");
    b0.AddPatternOnly(
        "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 44 $f12) (reg:SF 34 $f2))) "
        "(expr_list:REG_DEAD (reg:SF 44 $f12) (nil))");
    b0.AddPatternOnly("(use (reg/i:SF 32 $f0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks.push_back(std::move(b0));

    const auto out = InvertReload(cfg, o2_prof);
    ASSERT_TRUE(out.ok()) << out.status();
    EXPECT_EQ(out->FormatSummary().find("(subreg:SF (reg:SI 72)"), std::string::npos)
        << out->FormatSummary();
  }

  // Negative 3: ambiguous live `SImode` pseudos (`72` and `73` both mapped to
  // `$16 s0`) refuse to guess a subreg target.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31, 44};
    cfg.sideband.reg_renumber = {{72, 16}, {73, 16}};
    cfg.sideband.reg_n_sets = {{72, 1}, {73, 1}};
    cfg.sideband.reg_n_refs = {{72, 2}, {73, 2}};
    cfg.sideband.max_regno = 74;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 72) (xor:SI (reg:SI 4 a0) (reg:SI 5 a1)))");
    b0.AddPatternOnly("(set (reg:SF 34 $f2) (reg:SF 16 s0))");
    b0.AddPatternOnly(
        "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 44 $f12) (reg:SF 34 $f2))) "
        "(expr_list:REG_DEAD (reg:SF 44 $f12) (expr_list:REG_DEAD (reg:SI 73) (nil)))");
    b0.AddPatternOnly("(use (reg/i:SF 32 $f0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks.push_back(std::move(b0));

    const auto out = InvertReload(cfg, o2_prof);
    ASSERT_TRUE(out.ok()) << out.status();
    EXPECT_EQ(out->FormatSummary().find("(subreg:SF (reg:SI"), std::string::npos)
        << out->FormatSummary();
  }

  // Negative 4: `PARALLEL` `fix_truncsfsi2` whose `CLOBBER` does NOT cover
  // `$f2` (`34`) when `$f2` is subsequently read by a non-FP-ALU store must NOT
  // fold/delete the `mtc1` into `$f2`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    cfg.sideband.reg_renumber = {{72, 2}};
    cfg.sideband.reg_n_sets = {{72, 1}};
    cfg.sideband.reg_n_refs = {{72, 2}};
    cfg.sideband.max_regno = 73;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 72) (xor:SI (reg:SI 4 a0) (reg:SI 5 a1)))");
    b0.AddPatternOnly("(set (reg:SF 34 $f2) (reg:SF 2 v0))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 8 t0) (fix:SI (reg:SF 34 $f2))) "
        "(clobber (reg:SI 3 v1)) (clobber (reg:SF 36 $f4)) ] ) "
        "(expr_list:REG_UNUSED (reg:SI 3 v1) (expr_list:REG_UNUSED (reg:SF 36 $f4) (nil)))");
    b0.AddPatternOnly(
        "(set (mem:SF (symbol_ref:SI (\"sink_f2\"))) (reg:SF 34 $f2)) "
        "(expr_list:REG_DEAD (reg:SF 34 $f2) (nil))");
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (reg:SI 8 t0)) (expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks.push_back(std::move(b0));

    const auto out = InvertReload(cfg, o2_prof);
    ASSERT_TRUE(out.ok()) << out.status();
    bool has_mtc1_f2 = false;
    bool fix_reads_f2 = false;
    for (const std::string& insn : out->rpo_blocks[0].instructions) {
      const auto pn = ParsePatternAndNotes(insn);
      ASSERT_TRUE(pn.ok()) << insn;
      if (pn->pattern.IsSet() && pn->pattern.SetDest().IsHardReg() &&
          pn->pattern.SetDest().RegNo() == 34) {
        has_mtc1_f2 = true;
      }
      if (pn->pattern.IsParallel() && !pn->pattern.children.empty() &&
          pn->pattern.children[0].IsSet() && pn->pattern.children[0].SetSrc().op == RtlOp::kFix &&
          pn->pattern.children[0].SetSrc().ContainsReg(34)) {
        fix_reads_f2 = true;
      }
    }
    EXPECT_TRUE(has_mtc1_f2) << out->FormatSummary();
    EXPECT_TRUE(fix_reads_f2) << out->FormatSummary();
  }

  // Negative 5 (`-O0` soundness, `toplev.c:2954-2984`): at `-O0`,
  // `flow_analysis` never runs so `REG_DEAD` notes do not exist. A dead `SImode`
  // pseudo `72` previously read in `$2 v0` followed by an unrelated bare
  // `(reg:SF 2 v0)` `mtc1` MUST NOT be rewritten to `(subreg:SF (reg:SI 72) 0)`.
  {
    const CompilationProfile o0_prof{.optimize_level = 0, .c_flags = {"-O0", "-mips1"}};
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31, 44};
    cfg.sideband.reg_renumber = {{72, 2}};
    cfg.sideband.reg_n_sets = {{72, 1}};
    cfg.sideband.reg_n_refs = {{72, 2}};
    cfg.sideband.max_regno = 73;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 72) (xor:SI (reg:SI 4 a0) (reg:SI 5 a1)))");
    b0.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"g_int\"))) (reg:SI 72))");
    b0.AddPatternOnly("(set (reg:SF 34 $f2) (reg:SF 2 v0))");
    b0.AddPatternOnly("(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 44 $f12) (reg:SF 34 $f2)))");
    b0.AddPatternOnly("(use (reg/i:SF 32 $f0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks.push_back(std::move(b0));

    const auto out = InvertReload(cfg, o0_prof);
    ASSERT_TRUE(out.ok()) << out.status();
    EXPECT_EQ(out->FormatSummary().find("(subreg:SF (reg:SI 72)"), std::string::npos)
        << out->FormatSummary();
  }

  // Positive 2 + Negative 6 (symmetry notes):
  // - Positive: `FoldFprOutputConstraintReloadsInBlock` also rewrites bare
  //   `(reg:SF gpr)` inside `REG_EQUAL` on an inherited consumer when
  //   `reconstructed_dst` is `(subreg:SF (reg:SI 72) 0)`.
  // - Negative: `PatternOverwritesFprForInputReload` requires full span
  //   containment (`dhr <= fpr_hr && dhr + dnw >= fpr_hr + nw`), so a 1-word
  //   `SFmode` clobber of `$f2` (`34`) does NOT count as fully overwriting a
  //   2-word `DFmode` input reload into `$f2/$f3` (`34..35`).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.basic_block_live_at_start[0] = {29, 31, 44, 46};
    cfg.sideband.reg_renumber = {{72, 16}};
    cfg.sideband.reg_n_sets = {{72, 1}};
    cfg.sideband.reg_n_refs = {{72, 2}};
    cfg.sideband.max_regno = 73;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SF 36 $f4) (plus:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))");
    b0.AddPatternOnly("(set (reg:SF 16 s0) (reg:SF 36 $f4))");
    b0.AddPatternOnly(
        "(set (reg:SF 34 $f2) (neg:SF (reg:SF 36 $f4))) "
        "(expr_list:REG_DEAD (reg:SF 36 $f4) "
        "(expr_list:REG_EQUAL (neg:SF (reg:SF 16 s0)) (nil)))");
    b0.AddPatternOnly(
        "(set (mem:SF (symbol_ref:SI (\"out_f2\"))) (reg:SF 34 $f2)) "
        "(expr_list:REG_DEAD (reg:SF 34 $f2) (nil))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 72)) (expr_list:REG_DEAD (reg:SI 72) (nil))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks.push_back(std::move(b0));

    const auto out = InvertReload(cfg, o2_prof);
    ASSERT_TRUE(out.ok()) << out.status();
    bool saw_rewritten_reg_equal = false;
    for (const std::string& insn : out->rpo_blocks[0].instructions) {
      const auto pn = ParsePatternAndNotes(insn);
      ASSERT_TRUE(pn.ok()) << insn;
      for (const RtlRegNote& note : pn->reg_notes) {
        if (note.kind == RtlMachineMode::kRegEqual &&
            note.datum.ToSexprString().find("(subreg:SF (reg:SI 72) 0)") != std::string::npos) {
          saw_rewritten_reg_equal = true;
        }
      }
    }
    EXPECT_TRUE(saw_rewritten_reg_equal) << out->FormatSummary();
  }
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    cfg.sideband.reg_renumber = {{72, 16}};
    cfg.sideband.reg_n_sets = {{72, 1}};
    cfg.sideband.reg_n_refs = {{72, 2}};
    cfg.sideband.max_regno = 73;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:DI 72) (mem:DI (reg:SI 4 a0)))");
    b0.AddPatternOnly("(set (reg:DF 34 $f2) (reg:DF 16 s0))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 8 t0) (fix:SI (reg:DF 34 $f2))) "
        "(clobber (reg:SI 3 v1)) (clobber (reg:SF 34 $f2)) ] ) "
        "(expr_list:REG_UNUSED (reg:SI 3 v1) (expr_list:REG_UNUSED (reg:SF 34 $f2) (nil)))");
    b0.AddPatternOnly(
        "(set (mem:SF (symbol_ref:SI (\"sink_f3\"))) (reg:SF 35 $f3)) "
        "(expr_list:REG_DEAD (reg:SF 35 $f3) (nil))");
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (reg:SI 8 t0)) (expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks.push_back(std::move(b0));

    const auto out = InvertReload(cfg, o2_prof);
    ASSERT_TRUE(out.ok()) << out.status();
    bool has_mtc1_f2 = false;
    for (const std::string& insn : out->rpo_blocks[0].instructions) {
      const auto pn = ParsePatternAndNotes(insn);
      ASSERT_TRUE(pn.ok()) << insn;
      if (pn->pattern.IsSet() && pn->pattern.SetDest().IsHardReg() &&
          pn->pattern.SetDest().RegNo() == 34 &&
          pn->pattern.SetDest().mode == RtlMachineMode::kDF) {
        has_mtc1_f2 = true;
      }
    }
    EXPECT_TRUE(has_mtc1_f2) << out->FormatSummary();
  }
}

TEST_F(InvertReloadTest, FoldFprInputConstraintReloadStopsCrossBlockScanAfterOverwrite) {
  // Mirrors `reload1.c:3965-3981, 5186-5258`: when a multi-block FPR scratch
  // pseudo `r73` (`reg_renumber[73] == 34 $f2`, `def_count == 1`, `use_count == 2`
  // across `B0 -> B1`) is overwritten on its B0 consumer (`overwritten_by_op == true`
  // with `pseudo_reads_covered == 1 < 2 == local_pseudo_uses`),
  // `FoldFprInputConstraintReloadsInBlock` MUST NOT fall through to
  // `ScanCrossBlockFprInputConsumers` past the overwrite.
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  auto build_cfg = [](bool overwrite_f2_in_b0) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31, 44};
    cfg.sideband.basic_block_live_at_start[1] = {16, 29, 31, 34, 44};
    cfg.sideband.reg_renumber = {{72, 16}, {73, 34}};
    cfg.sideband.reg_n_sets = {{72, 1}, {73, 1}};
    cfg.sideband.reg_n_refs = {{72, 2}, {73, 3}};
    cfg.sideband.max_regno = 74;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SF 72) (mem:SF (reg:SI 4 a0)))");
    b0.AddPatternOnly("(set (reg:SF 73) (reg:SF 72))");
    b0.AddPatternOnly(overwrite_f2_in_b0
                          ? "(set (reg:SF 34 $f2) (plus:SF (reg:SF 73) (reg:SF 44 $f12)))"
                          : "(set (reg:SF 36 $f4) (plus:SF (reg:SF 73) (reg:SF 44 $f12)))");
    b0.AddPatternOnly(overwrite_f2_in_b0
                          ? "(set (mem:SF (symbol_ref:SI (\"sink_b0\"))) (reg:SF 34 $f2))"
                          : "(set (mem:SF (symbol_ref:SI (\"sink_b0\"))) (reg:SF 36 $f4))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    b1.AddPatternOnly(
        "(set (reg/i:SF 32 $f0) (mult:SF (reg:SF 73) (reg:SF 44 $f12))) "
        "(expr_list:REG_DEAD (reg:SF 73) (expr_list:REG_DEAD (reg:SF 44 $f12) (nil)))");
    b1.AddPatternOnly("(use (reg/i:SF 32 $f0))");
    b1.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    return cfg;
  };

  auto has_r73_reload_def = [](const RtlControlFlowGraph& cfg) {
    for (const std::string& insn : cfg.rpo_blocks[0].instructions) {
      const auto pn = ParsePatternAndNotes(insn);
      if (pn.ok() && pn->pattern.IsSet() && pn->pattern.SetDest().IsPseudoReg() &&
          pn->pattern.SetDest().RegNo() == 73) {
        return true;
      }
    }
    return false;
  };

  // Positive: B0 consumer writes `$f4` (`!= $f2`), so cross-block fallthrough
  // scan legitimately covers B1's consumer and folds the `(set r73 r72)` reload.
  const auto pos = InvertReload(build_cfg(/*overwrite_f2_in_b0=*/false), o2_prof);
  ASSERT_TRUE(pos.ok()) << pos.status();
  EXPECT_FALSE(has_r73_reload_def(*pos)) << pos->FormatSummary();

  // Negative: B0 consumer overwrites `$f2` (`34`, same hard reg as `r73`), so
  // cross-block scan MUST NOT continue into B1 past the overwrite and the
  // `(set r73 r72)` reload MUST remain unfolded.
  const auto neg = InvertReload(build_cfg(/*overwrite_f2_in_b0=*/true), o2_prof);
  ASSERT_TRUE(neg.ok()) << neg.status();
  EXPECT_TRUE(has_r73_reload_def(*neg)) << neg->FormatSummary();
}

TEST_F(InvertReloadTest, ExplicitReturnUseAllowsDeadF1FprReloadFoldPositiveAndNegative) {
  // Mirrors `flow.c:1020-1075`, `function.c:5380-5428`, and
  // `config/mips/mips.h:1891-1912`: when an exit block carries an explicit
  // `(use (reg/i:SI 2 v0))`, `$f1` (`33`) is NOT implicitly live at function
  // exit, so `IsHardRegRangeDeadFromInsn` allows folding an altered `DFmode`
  // FPR input reload into `$f0/$f1` once `$f0` is killed. Conversely, when the
  // exit block explicitly returns `(use (reg/i:DF 32 $f0))`, `$f0/$f1` ARE
  // live at exit and MUST NOT be folded away.
  const CompilationProfile o0_prof{.optimize_level = 0, .c_flags = {"-O0", "-mips1"}};

  auto run_case = [&](bool return_in_df_f0) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.basic_block_live_at_start[0] = {4, 29, 31};
    cfg.sideband.reg_renumber = {{72, 16}};
    cfg.sideband.reg_n_sets = {{72, 1}};
    cfg.sideband.reg_n_refs = {{72, 2}};
    cfg.sideband.max_regno = 73;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg/v:DI 72) (mem:DI (reg:SI 4 a0)))");
    b0.AddPatternOnly("(set (reg:DF 32 $f0) (reg:DF 16 s0))");
    b0.AddPatternOnly("(set (reg:SF 32 $f0) (float_truncate:SF (reg:DF 32 $f0)))");
    if (return_in_df_f0) {
      b0.AddPatternOnly("(use (reg/i:DF 32 $f0))");
    } else {
      b0.AddPatternOnly("(set (mem:SF (symbol_ref:SI (\"sink_sf\"))) (reg:SF 32 $f0))");
      b0.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
      b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    }
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks.push_back(std::move(b0));
    return InvertReload(cfg, o0_prof);
  };

  auto has_folded_subreg_truncate = [](const RtlControlFlowGraph& g) {
    for (const std::string& insn : g.rpo_blocks[0].instructions) {
      const auto pn = ParsePatternAndNotes(insn);
      if (pn.ok() && pn->pattern.IsSet() && pn->pattern.SetSrc().op == RtlOp::kFloatTruncate &&
          pn->pattern.SetSrc().ToSexprString().find("(subreg:DF (reg/v:DI 72) 0)") !=
              std::string::npos) {
        return true;
      }
    }
    return false;
  };

  // Positive: explicit `(use (reg/i:SI 2 v0))` proves `$f1` is dead at exit,
  // so `(set (reg:DF 32 $f0) (reg:DF 16 s0))` folds into `float_truncate`.
  const auto pos = run_case(/*return_in_df_f0=*/false);
  ASSERT_TRUE(pos.ok()) << pos.status();
  EXPECT_TRUE(has_folded_subreg_truncate(*pos)) << pos->FormatSummary();

  // Negative: explicit `(use (reg/i:DF 32 $f0))` keeps `$f1` live at exit, so
  // `(set (reg:DF 32 $f0) (reg:DF 16 s0))` MUST NOT fold away.
  const auto neg = run_case(/*return_in_df_f0=*/true);
  ASSERT_TRUE(neg.ok()) << neg.status();
  EXPECT_FALSE(has_folded_subreg_truncate(*neg)) << neg->FormatSummary();
}

TEST_F(InvertReloadTest, FoldSpilledMemToMemOutputReloadPositiveAndNegative) {
  // Mirrors `reload1.c:2910-2934` (`eliminate_regs`, `case SUBREG`) and
  // `reload1.c:5641-5920` (`emit_reload_insns` `RELOAD_FOR_OUTPUT`): storing a
  // `SUBREG` of a spilled `DImode` pseudo into `MEM` emits a load from the
  // spill slot into reload reg `r_rel` (carrying `REG_DEAD`) followed by a
  // bare store `(set (mem dst) r_rel)` with empty `REG_NOTES`. When `r_rel` is
  // dead after the store, `FoldSpilledMemToMemOutputReloadsAcrossCfg` folds
  // the pair back to `(set (mem dst) (subreg:SI (reg:DI p_sp) w))`. When
  // `r_rel` is still read after the store, OR when the load RHS is a non-`REG`
  // expression (`label_ref`) whose `int_val` happens to match a reconstructed
  // spill pseudo, it MUST NOT fold.
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  enum class Mode { kPositive, kLiveAfterStore, kNonRegLabelRefRhs };
  auto run_case = [&](Mode mode) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    cfg.sideband.reg_renumber = {{72, 16}, {73, 17}};
    cfg.sideband.reg_n_sets = {{72, 1}, {73, 1}};
    cfg.sideband.reg_n_refs = {{72, 2}, {73, 2}};
    cfg.sideband.max_regno = 74;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
    b0.AddPatternOnly("(set (reg:SI 73) (reg:SI 5 a1))");
    // Spill slot `[sp+0..7]` holds a spilled `DImode` pseudo (reconstructed as `r74`).
    b0.AddPatternOnly("(set (reg:DI 6 a2) (mem:DI (reg:SI 72)))");
    b0.AddPatternOnly("(set (mem:DI (reg:SI 29 sp)) (reg:DI 6 a2))");
    if (mode == Mode::kNonRegLabelRefRhs) {
      // Non-`REG` RHS `(label_ref:SI 74)` whose `int_val` equals reconstructed
      // spill pseudo `74`: `SpilledExprBaseRegNo` MUST return `-1` and NOT fold.
      b0.AddPatternOnly("(set (reg:SI 6 a2) (label_ref:SI 74))");
      b0.AddPatternOnly("(set (mem:SI (reg:SI 73)) (reg:SI 6 a2))");
    } else {
      // Mem-to-mem output reload of low/high `SImode` subreg from `[sp+4]`.
      b0.AddPatternOnly(
          "(set (reg:SI 6 a2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4)))) "
          "(expr_list:REG_DEAD (reg:SI 73) (nil))");
      b0.AddPatternOnly("(set (mem:SI (reg:SI 73)) (reg:SI 6 a2))");
    }
    if (mode == Mode::kLiveAfterStore) {
      b0.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (reg:SI 6 a2)) (expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
    } else {
      b0.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 72)) (expr_list:REG_DEAD (reg:SI 72) (nil))");
    }
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks.push_back(std::move(b0));
    return InvertReload(cfg, o2_prof);
  };

  auto has_folded_mem_subreg_store = [](const RtlControlFlowGraph& g) {
    for (const std::string& insn : g.rpo_blocks[0].instructions) {
      const auto pn = ParsePatternAndNotes(insn);
      if (pn.ok() && pn->pattern.IsSet() && pn->pattern.SetDest().op == RtlOp::kMem &&
          pn->pattern.SetSrc().op == RtlOp::kSubreg && pn->pattern.SetSrc().children.size() == 1 &&
          pn->pattern.SetSrc().children[0].IsPseudoReg()) {
        return true;
      }
    }
    return false;
  };
  auto has_folded_label_ref_mem_store = [](const RtlControlFlowGraph& g) {
    for (const std::string& insn : g.rpo_blocks[0].instructions) {
      const auto pn = ParsePatternAndNotes(insn);
      if (pn.ok() && pn->pattern.IsSet() && pn->pattern.SetDest().op == RtlOp::kMem &&
          pn->pattern.SetSrc().op == RtlOp::kLabelRef) {
        return true;
      }
    }
    return false;
  };

  // Positive: reload reg `$a2` is dead after the store, so the pair folds into
  // `(set (mem:SI (reg:SI 73)) (subreg:SI (reg:DI p_sp) 1))`.
  const auto pos = run_case(Mode::kPositive);
  ASSERT_TRUE(pos.ok()) << pos.status();
  EXPECT_TRUE(has_folded_mem_subreg_store(*pos)) << pos->FormatSummary();

  // Negative 1: `$a2` is still read after the store, so the pair MUST NOT fold.
  const auto neg = run_case(Mode::kLiveAfterStore);
  ASSERT_TRUE(neg.ok()) << neg.status();
  EXPECT_FALSE(has_folded_mem_subreg_store(*neg)) << neg->FormatSummary();

  // Negative 2: non-`REG` RHS `(label_ref:SI 74)` whose `int_val` matches the
  // reconstructed spill pseudo `74` MUST NOT fold into a direct `MEM` store.
  const auto neg_label = run_case(Mode::kNonRegLabelRefRhs);
  ASSERT_TRUE(neg_label.ok()) << neg_label.status();
  EXPECT_FALSE(has_folded_label_ref_mem_store(*neg_label)) << neg_label->FormatSummary();
}

TEST_F(InvertReloadTest, FoldSpilledRegEquivMutableMemReusePositiveAndNegative) {
  // Mirrors `local-alloc.c:540-585`, `sched.c:614-840`, and
  // `reload1.c:550-585, 1917-1929`: when a spilled pseudo has a mutable
  // `REG_EQUIV (MEM)` (not `/u`), a first consumer lacking `REG_DEAD (mem ...)`
  // reuses the same reconstructed pseudo across provably non-aliasing stores
  // (e.g. a distinct symbol `g_other`), but `InvalidateReusableEquivMemsOnInsn`
  // invalidates reuse on BOTH an aliasing indirect/overlapping store (or
  // `(clobber (mem:BLK ...))`) AND a non-const `CALL_INSN`.
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  enum class BetweenOp { kNonAliasingStore, kAliasingIndirectStore, kNonConstCall };
  auto run_case = [&](BetweenOp between) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.basic_block_live_at_start[0] = {4, 29, 31};
    cfg.sideband.reg_renumber = {{72, 16}, {73, 17}};
    cfg.sideband.reg_n_sets = {{72, 1}, {73, 1}};
    cfg.sideband.reg_n_refs = {{72, 3}, {73, 3}};
    cfg.sideband.max_regno = 74;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
    // Prove `$a2` (`6`) is a spill reg via a stack spill slot `[sp+16]`.
    b0.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 72) (const_int 1)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 6 a2))");
    // First load of mutable `REG_EQUIV (MEM)`: consumer has NO `REG_DEAD (mem)`.
    b0.AddPatternOnly("(set (reg:SI 6 a2) (mem:SI (symbol_ref:SI (\"g_mut\"))))");
    b0.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 72) (reg:SI 6 a2)))");
    switch (between) {
      case BetweenOp::kNonAliasingStore:
        b0.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"g_other\"))) (reg:SI 73))");
        break;
      case BetweenOp::kAliasingIndirectStore:
        b0.AddPatternOnly("(set (mem:SI (reg:SI 72)) (reg:SI 73))");
        break;
      case BetweenOp::kNonConstCall:
        b0.AddPatternOnly(
            "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"helper\"))) "
            "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
        break;
    }
    // Second load of the same mutable `MEM`: consumer has `REG_DEAD (mem)`.
    b0.AddPatternOnly("(set (reg:SI 6 a2) (mem:SI (symbol_ref:SI (\"g_mut\"))))");
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 73) (reg:SI 6 a2))) "
        "(expr_list:REG_DEAD (reg:SI 73) "
        "(expr_list:REG_DEAD (mem:SI (symbol_ref:SI (\"g_mut\"))) (nil)))");
    b0.AddPatternOnly("(set (reg:SI 6 a2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg/i:SI 2 v0) (reg:SI 6 a2)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks.push_back(std::move(b0));
    return InvertReload(cfg, o2_prof);
  };

  auto count_g_mut_equiv_defs = [](const RtlControlFlowGraph& g) {
    int count = 0;
    for (const std::string& insn : g.rpo_blocks[0].instructions) {
      const auto pn = ParsePatternAndNotes(insn);
      if (!pn.ok() || !pn->pattern.IsSet() || !pn->pattern.SetDest().IsPseudoReg()) {
        continue;
      }
      for (const RtlRegNote& note : pn->reg_notes) {
        if (note.kind == RtlMachineMode::kRegEquiv &&
            note.datum.ToSexprString() == "(mem:SI (symbol_ref:SI (\"g_mut\")))") {
          ++count;
        }
      }
    }
    return count;
  };

  // Positive: across a provably non-aliasing store to distinct symbol `g_other`,
  // both loads reuse a single reconstructed `REG_EQUIV (MEM)` pseudo (1 def).
  const auto pos = run_case(BetweenOp::kNonAliasingStore);
  ASSERT_TRUE(pos.ok()) << pos.status();
  EXPECT_EQ(count_g_mut_equiv_defs(*pos), 1) << pos->FormatSummary();

  // Negative 1: an intervening indirect pointer store may alias `g_mut`
  // (`TrueDependence == true`), invalidating reuse (2 distinct defs).
  const auto neg_alias = run_case(BetweenOp::kAliasingIndirectStore);
  ASSERT_TRUE(neg_alias.ok()) << neg_alias.status();
  EXPECT_EQ(count_g_mut_equiv_defs(*neg_alias), 2) << neg_alias->FormatSummary();

  // Negative 2: an intervening non-const `CALL_INSN` invalidates mutable `MEM`
  // reuse (`local-alloc.c:583-585`), producing 2 distinct defs.
  const auto neg_call = run_case(BetweenOp::kNonConstCall);
  ASSERT_TRUE(neg_call.ok()) << neg_call.status();
  EXPECT_EQ(count_g_mut_equiv_defs(*neg_call), 2) << neg_call->FormatSummary();
}

TEST_F(InvertReloadTest,
       CleanupReversedReloadRegsOrphanBlockReclaimsTrailingPhantomPositiveAndNegative) {
  // Mirrors `reload1.c:6929-6974` (`delete_output_reload`) + `reload1.c:2331-2419`:
  // when `CleanupReversedReloadRegsExplicitUses` reclaims a non-`REG_EQUIV`
  // orphan `delete_output_reload` pseudo `r74` on a proven spill register in
  // block B1 (with `REG_DEAD (reg:SI 74)` on its consumer), adding B1 to
  // `delete_output_blocks` and running the follow-up
  // `ReclaimDeleteOutputReloadTrailingPhantoms` pass genuinely reclaims the
  // trailing unaccessed phantom slot (`count_unalloc_pseudos == 1`). Without
  // the orphan reclaim, the trailing phantom stays intact (`>= 2`).
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  auto run_case = [&](bool include_orphan_delete_output_reload) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    // One accessed big-endian `SImode` slot `[sp+4]` (bucket `[0..7]`) plus
    // one unaccessed trailing phantom slot `[8..15]` (`frame_size_bytes = 16`).
    cfg.sideband.frame_size_bytes = 16;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.basic_block_live_at_start[0] = {4, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {16, 29, 31};
    cfg.sideband.reg_renumber = {{72, 16}, {73, 17}};
    if (include_orphan_delete_output_reload) {
      cfg.sideband.reg_renumber[74] = 22;
    }
    cfg.sideband.max_regno = 75;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
    // Prove `$22 s6` is a spill reg via big-endian `SImode` slot `[sp+4]`.
    b0.AddPatternOnly("(set (reg:SI 22 s6) (plus:SI (reg:SI 72) (const_int 3)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))) (reg:SI 22 s6))");
    b0.AddPatternOnly("(set (reg:SI 22 s6) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))))");
    b0.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 72) (reg:SI 22 s6)))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    b1.has_label = true;
    if (include_orphan_delete_output_reload) {
      // Non-`REG_EQUIV` `delete_output_reload` orphan `r74` on proven spill reg
      // `$22 s6` (carrying `REG_EQUAL` so `FoldSpilledRegEquivReloads` skips it
      // and `CleanupReversedReloadRegsExplicitUses` reclaims `r74` in B1).
      b1.AddPatternOnly(
          "(set (reg:SI 22 s6) (plus:SI (reg:SI 72) (const_int 7))) "
          "(expr_list:REG_EQUAL (plus:SI (reg:SI 72) (const_int 7)) (nil))");
      b1.AddPatternOnly(
          "(set (reg:SI 73) (plus:SI (reg:SI 72) (reg:SI 22 s6))) "
          "(expr_list:REG_DEAD (reg:SI 74) (nil))");
    } else {
      b1.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 72) (const_int 5)))");
    }
    b1.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 73)) (expr_list:REG_DEAD (reg:SI 73) (nil))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    return InvertReload(cfg, o2_prof);
  };

  auto count_unalloc_pseudos = [](const RtlControlFlowGraph& g) {
    int count = 0;
    for (const auto& [p, refs] : g.sideband.reg_n_refs) {
      if (p >= kMipsFirstPseudoRegister && refs > 0 && !g.sideband.reg_renumber.contains(p)) {
        ++count;
      }
    }
    return count;
  };

  // Positive: reclaiming non-`REG_EQUIV` orphan `r74` in B1 genuinely reclaims
  // the trailing phantom slot, leaving only the 1 accessed spill slot unallocated.
  const auto pos = run_case(/*include_orphan_delete_output_reload=*/true);
  ASSERT_TRUE(pos.ok()) << pos.status();
  const auto neg = run_case(/*include_orphan_delete_output_reload=*/false);
  ASSERT_TRUE(neg.ok()) << neg.status();
  EXPECT_EQ(count_unalloc_pseudos(*pos), 1) << pos->FormatSummary();
  EXPECT_GE(count_unalloc_pseudos(*neg), 2) << neg->FormatSummary();
}

TEST_F(InvertReloadTest, FoldEntryEquivMemOutputAndDirectReloadsPositiveAndNegative) {
  // Mirrors `function.c:3803-3835` (`assign_parms`) + `reload1.c:5641-5920`:
  // an incoming-arg pseudo `p_arg` (`REG_EQUIV (mem:SI (plus argp off))`)
  // reconstructed in B0 can be redefined via an output reload `(set r_rel expr)`
  // + `(set (mem arg_slot) r_rel)` and read via a direct move
  // `(set dst (mem arg_slot))` in successor blocks. When `r_rel` is dead after
  // the store, `FoldEntryEquivMemOutputAndDirectReloads` folds both back to
  // `p_arg`. When `r_rel` is still read after the store, the output reload MUST
  // NOT fold.
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  auto run_case = [&](bool r_rel_live_after_output_store) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 31};
    // `arg_base = frame(8) + outgoing(16) + gp_save(16) = 40`; `argp+16` is `sp+56`.
    cfg.sideband.basic_block_live_at_start[0] = {4, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {16, 17, 29, 31};
    cfg.sideband.reg_renumber = {{72, 16}, {73, 17}};
    cfg.sideband.max_regno = 74;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
    // Prove `$a2` (`6`) is a spill reg via `[sp+16]`.
    b0.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 72) (const_int 1)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 6 a2))");
    // First load from incoming-arg slot `[sp+56]` with `REG_DEAD (mem ...)`,
    // reconstructing `p_arg` with `REG_EQUIV (mem:SI (plus argp 16))`.
    b0.AddPatternOnly("(set (reg:SI 6 a2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))))");
    b0.AddPatternOnly(
        "(set (reg:SI 73) (plus:SI (reg:SI 72) (reg:SI 6 a2))) "
        "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))) (nil))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    b1.has_label = true;
    // Output reload redefining the incoming-arg slot `[sp+56]`.
    b1.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 73) (const_int 9)))");
    b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))) (reg:SI 6 a2))");
    if (r_rel_live_after_output_store) {
      b1.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 73) (reg:SI 6 a2)))");
    }
    // Direct move reading the incoming-arg slot `[sp+56]`.
    b1.AddPatternOnly("(set (reg:SI 72) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))))");
    b1.AddPatternOnly("(set (reg:SI 6 a2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))");
    b1.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 72) (reg:SI 6 a2))) "
        "(expr_list:REG_DEAD (reg:SI 72) (nil))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    return InvertReload(cfg, o2_prof);
  };

  auto has_b1_argp_mem_store = [](const RtlControlFlowGraph& g) {
    for (const std::string& insn : g.rpo_blocks[1].instructions) {
      const auto pn = ParsePatternAndNotes(insn);
      if (pn.ok() && pn->pattern.IsSet() && pn->pattern.SetDest().op == RtlOp::kMem &&
          pn->pattern.SetDest().ToSexprString().find("argp") != std::string::npos) {
        return true;
      }
    }
    return false;
  };
  auto has_b1_direct_move_from_pseudo = [](const RtlControlFlowGraph& g) {
    for (const std::string& insn : g.rpo_blocks[1].instructions) {
      const auto pn = ParsePatternAndNotes(insn);
      if (pn.ok() && pn->pattern.IsSet() && pn->pattern.SetDest().IsPseudoReg() &&
          pn->pattern.SetDest().RegNo() == 72 && pn->pattern.SetSrc().IsPseudoReg()) {
        return true;
      }
    }
    return false;
  };

  // Positive: `$a2` is dead after the store, so B1's output reload folds into
  // `(set p_arg (plus r73 9))` (no `argp` store left) and the direct move folds
  // into `(set (reg:SI 72) (reg:SI p_arg))`.
  const auto pos = run_case(/*r_rel_live_after_output_store=*/false);
  ASSERT_TRUE(pos.ok()) << pos.status();
  EXPECT_FALSE(has_b1_argp_mem_store(*pos)) << pos->FormatSummary();
  EXPECT_TRUE(has_b1_direct_move_from_pseudo(*pos)) << pos->FormatSummary();

  // Negative: `$a2` is still read after the output store, so B1's `argp` store
  // MUST NOT fold.
  const auto neg = run_case(/*r_rel_live_after_output_store=*/true);
  ASSERT_TRUE(neg.ok()) << neg.status();
  EXPECT_TRUE(has_b1_argp_mem_store(*neg)) << neg->FormatSummary();
}

TEST_F(InvertReloadTest, UnallocateOrphanRegEquivFallbackSlotPositiveAndNegative) {
  // Mirrors `reload1.c:852-882` (non-addressable `REG_EQUIV (MEM)` fallback
  // `alter_reg`), `reload1.c:3591-3712` (`order_regs_for_reload`), and
  // `reload1.c:6972` (`delete_output_reload`): when `CleanupReversedReloadRegs`
  // reclaims `delete_output_reload` orphan pseudos carrying a non-addressable
  // `REG_EQUIV (MEM)` (address contains an unallocated spilled base pseudo) on
  // a proven spill register contradicted by a strictly cheaper non-spill peer,
  // `UnallocateOrphanDeleteOutputReloadPseudos` unallocates the orphans AND
  // consumes their Pass-2 phantom slots. When the spill register is NOT
  // contradicted by any strictly cheaper peer, it leaves the pseudo intact.
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  auto run_case = [&](bool include_cheaper_non_spill_peer) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    // Slot `[sp+0]` = spilled base pointer (Pass 1), `[sp+8]` = phantom gap
    // (Pass 2 fallback slot for orphan `r93`).
    cfg.sideband.frame_size_bytes = 16;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.basic_block_live_at_start[0] = {4, 29, 31};
    // Every caller-saved GPR is occupied (`has_unused_caller_saved_peer == false`)
    // so only `has_strictly_cheaper_non_spill_peer` can fire on `hr=6`.
    const std::vector<int> non_spill_hrs = {2,  3,  4,  5,  7,  8,  9,  10, 11, 12, 13, 14,
                                            15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25};
    int next_p = 72;
    for (int hr : non_spill_hrs) {
      cfg.sideband.reg_renumber[next_p++] = hr;
    }
    // Two `delete_output_reload` orphans on proven spill reg `$a2` (`6`):
    // `r96` (refs=2) and `r97` (refs=2) -> `hr_total_refs[6] = 4`.
    cfg.sideband.reg_renumber[96] = 6;
    cfg.sideband.reg_renumber[97] = 6;
    cfg.sideband.max_regno = 98;

    RtlBasicBlock b0;
    b0.id = 0;
    // Initialize every non-spill GPR occupant. In the positive case, `$3` (`v1`)
    // has only 2 refs (`(2, 3) < (4, 6)` and still `(2, 3) < (2, 6)` after
    // decrementing `hr_total_refs[6]` when `r96` is erased!); in the negative
    // case, every non-spill GPR gets >= 6 refs so `(4, 6)` is strictly cheapest.
    for (size_t idx = 0; idx < non_spill_hrs.size(); ++idx) {
      const int p = 72 + static_cast<int>(idx);
      const int hr = non_spill_hrs[idx];
      b0.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (const_int %d))", p, hr));
      if (!include_cheaper_non_spill_peer || hr != 3) {
        b0.AddPatternOnly(
            absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (const_int 1)))", p, p));
        b0.AddPatternOnly(
            absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (const_int 2)))", p, p));
      }
    }
    // Spill slot `[sp+4]` (big-endian `SImode` bucket `[0..7]`) holds an
    // unallocated base pointer via `$a2` (`6`).
    b0.AddPatternOnly("(set (reg:SI 6 a2) (mem:SI (reg:SI 4 a0)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))) (reg:SI 6 a2))");
    // Orphan `r96` (`REG_EQUIV (mem/s:SI (plus:SI (mem:SI (sp+4)) (const_int 20)))`,
    // non-addressable -> Pass-2 fallback slot!).
    b0.AddPatternOnly("(set (reg:SI 6 a2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))))");
    b0.AddPatternOnly(
        "(set (reg:SI 6 a2) (mem/s:SI (plus:SI (reg:SI 6 a2) (const_int 20)))) "
        "(expr_list:REG_EQUIV (mem/s:SI (plus:SI (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))) "
        "(const_int 20))) (nil))");
    b0.AddPatternOnly(
        "(set (reg:SI 72) (plus:SI (reg:SI 72) (reg:SI 6 a2))) "
        "(expr_list:REG_DEAD (reg:SI 96) (nil))");
    // Orphan `r97` (directly-addressable `REG_EQUIV (mem:SI (symbol_ref))` ->
    // Pass-0/no-slot).
    b0.AddPatternOnly(
        "(set (reg:SI 6 a2) (mem:SI (symbol_ref:SI (\"g_direct\")))) "
        "(expr_list:REG_EQUIV (mem:SI (symbol_ref:SI (\"g_direct\"))) (nil))");
    b0.AddPatternOnly(
        "(set (reg:SI 72) (plus:SI (reg:SI 72) (reg:SI 6 a2))) "
        "(expr_list:REG_DEAD (reg:SI 97) (nil))");
    for (size_t idx = 1; idx < non_spill_hrs.size(); ++idx) {
      const int p = 72 + static_cast<int>(idx);
      b0.AddPatternOnly(absl::StrFormat("(set (reg:SI 72) (xor:SI (reg:SI 72) (reg:SI %d)))", p));
    }
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 72)) (expr_list:REG_DEAD (reg:SI 72) (nil))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks.push_back(std::move(b0));
    return InvertReload(cfg, o2_prof);
  };

  auto count_phantom_pseudos = [](const RtlControlFlowGraph& g) {
    absl::btree_set<int> mentioned;
    for (const RtlBasicBlock& blk : g.rpo_blocks) {
      for (const std::string& insn : blk.instructions) {
        if (auto pn = ParsePatternAndNotes(insn); pn.ok()) {
          pn->pattern.Visit([&](const RtlExpr& n) {
            if (n.IsPseudoReg()) {
              mentioned.insert(n.RegNo());
            }
          });
        }
      }
    }
    int count = 0;
    for (const auto& [p, refs] : g.sideband.reg_n_refs) {
      if (p >= kMipsFirstPseudoRegister && refs > 0 && !g.sideband.reg_renumber.contains(p) &&
          !mentioned.contains(p)) {
        ++count;
      }
    }
    return count;
  };

  // Positive: `$3` has strictly smaller `(uses, regno)` rank `(2, 3) < (4, 6)`
  // and `< (2, 6)` even after decrementing `hr_total_refs[6]`, so both
  // reclaimed `REG_EQUIV` orphans `r96` and `r97` are unallocated AND `r96`
  // explicitly consumes the Pass-2 phantom slot (`0` phantom pseudos left).
  const auto pos = run_case(/*include_cheaper_non_spill_peer=*/true);
  ASSERT_TRUE(pos.ok()) << pos.status();
  EXPECT_FALSE(pos->sideband.reg_renumber.contains(96)) << pos->FormatSummary();
  EXPECT_FALSE(pos->sideband.reg_renumber.contains(97)) << pos->FormatSummary();
  EXPECT_EQ(count_phantom_pseudos(*pos), 0) << pos->FormatSummary();

  // Negative: every non-spill GPR has strictly more refs than `$a2` (`6`), so
  // `order_regs_for_reload` is NOT contradicted, `r96`/`r97` stay allocated,
  // and the Pass-2 phantom slot remains unconsumed (`1` phantom pseudo left).
  const auto neg = run_case(/*include_cheaper_non_spill_peer=*/false);
  ASSERT_TRUE(neg.ok()) << neg.status();
  EXPECT_TRUE(neg->sideband.reg_renumber.contains(96)) << neg->FormatSummary();
  EXPECT_TRUE(neg->sideband.reg_renumber.contains(97)) << neg->FormatSummary();
  EXPECT_EQ(count_phantom_pseudos(*neg), 1) << neg->FormatSummary();
}

TEST_F(InvertReloadTest,
       RestoreTailSpilledOccupantsPreservesReloadNeedAndFallsBackToRegEquivConst) {
  // Mirrors `reload1.c:725-1100, 3591-3712`: when a function proves 2 GPR spill
  // registers (`s6=22`, `s7=23`), `RestoreTailSpilledHardRegOccupantsForBank`
  // must reject re-attaching tail stack-spilled pseudos whenever doing so drops
  // `MaxSameBankReloadSlotsNeeded` below 2 (which would prevent `reload` from
  // spilling the second GPR), and instead re-attach evicted unallocated
  // `REG_EQUIV (const_int)` pseudos onto `s6`/`s7`. When attaching a tail stack
  // spill preserves the required reload need (1 proven spill reg), the tail
  // stack spill attaches normally.
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  auto run_case = [&](bool need_two_simultaneous_gpr_reloads) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 16;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {29, 31};

    // Occupy all non-spill GPRs except `22` (and `23` when 2 spill regs).
    std::vector<int> occ_hrs = {2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12,
                                13, 14, 15, 16, 17, 18, 19, 20, 21, 24, 25};
    if (!need_two_simultaneous_gpr_reloads) {
      occ_hrs.push_back(23);
    }
    int next_p = 72;
    for (int hr : occ_hrs) {
      cfg.sideband.reg_renumber[next_p++] = hr;
    }
    // Two unallocated `REG_EQUIV (const_int)` pseudos (`r96`, `r97`) available
    // as fallback spill-reg occupants.
    cfg.sideband.max_regno = 98;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    for (size_t idx = 0; idx < occ_hrs.size(); ++idx) {
      const int p = 72 + static_cast<int>(idx);
      b0.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (const_int %d))", p, occ_hrs[idx]));
      b0.AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (const_int 1)))", p, p));
    }
    // Two big-endian `SImode` stack spill slots `[sp+4]` and `[sp+12]` defined
    // via `s6` (`22`) (and `s7` (`23`) in the 2-spill-reg case).
    b0.AddPatternOnly("(set (reg:SI 22 s6) (plus:SI (reg:SI 72) (const_int 10)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))) (reg:SI 22 s6))");
    const std::string second_hr = need_two_simultaneous_gpr_reloads ? "23 s7" : "22 s6";
    b0.AddPatternOnly(
        absl::StrFormat("(set (reg:SI %s) (plus:SI (reg:SI 73) (const_int 20)))", second_hr));
    b0.AddPatternOnly(absl::StrFormat(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12))) (reg:SI %s))", second_hr));
    // Two unallocated `REG_EQUIV (const_int)` pseudos `r96`, `r97`.
    b0.AddPatternOnly(
        "(set (reg:SI 96) (const_int 70001)) (expr_list:REG_EQUIV (const_int 70001) (nil))");
    b0.AddPatternOnly(
        "(set (reg:SI 97) (const_int 70002)) (expr_list:REG_EQUIV (const_int 70002) (nil))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    b1.has_label = true;
    if (need_two_simultaneous_gpr_reloads) {
      // Single insn requiring 2 simultaneous GPR reloads (`[sp+4]` + `[sp+12]`):
      // attaching either slot drops `MaxSameBankReloadSlotsNeeded` from 2 to 1!
      b1.AddPatternOnly("(set (reg:SI 22 s6) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))))");
      b1.AddPatternOnly("(set (reg:SI 23 s7) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12))))");
      b1.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 22 s6) (reg:SI 23 s7)))");
    } else {
      // Separate 1-reload insns on `s6` (`22`): attaching slot `[sp+12]` leaves
      // `[sp+4]` unallocated, preserving `MaxSameBankReloadSlotsNeeded == 1`.
      b1.AddPatternOnly("(set (reg:SI 22 s6) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))))");
      b1.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 72) (reg:SI 22 s6)))");
      b1.AddPatternOnly("(set (reg:SI 22 s6) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12))))");
      b1.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 72) (reg:SI 22 s6)))");
    }
    b1.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 72) (reg:SI 96)))");
    b1.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 72) (reg:SI 97)))");
    for (size_t idx = 1; idx < occ_hrs.size(); ++idx) {
      const int p = 72 + static_cast<int>(idx);
      b1.AddPatternOnly(absl::StrFormat("(set (reg:SI 72) (xor:SI (reg:SI 72) (reg:SI %d)))", p));
    }
    b1.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 72)) (expr_list:REG_DEAD (reg:SI 72) (nil))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    return InvertReload(cfg, o2_prof);
  };

  auto find_const_equiv_pseudo = [](const RtlControlFlowGraph& g, int64_t val) -> int {
    for (const RtlBasicBlock& blk : g.rpo_blocks) {
      for (const std::string& insn : blk.instructions) {
        if (auto pn = ParsePatternAndNotes(insn);
            pn.ok() && pn->pattern.IsSet() && pn->pattern.SetDest().IsPseudoReg()) {
          for (const RtlRegNote& note : pn->reg_notes) {
            if (note.kind == RtlMachineMode::kRegEquiv && note.datum.op == RtlOp::kConstInt &&
                note.datum.int_val == val) {
              return pn->pattern.SetDest().RegNo();
            }
          }
        }
      }
    }
    return -1;
  };

  // Positive: with 2 proven GPR spill regs whose only 2-reload insn uses both
  // stack slots, attaching either stack slot would drop max reload need below
  // 2 — so `RestoreTailSpilledHardRegOccupantsForBank` declines tail attachment
  // and `RestoreSpilledRegEquivSpillRegOccupants` attaches the `const_int`
  // `REG_EQUIV` pseudos (`70001`, `70002`) onto `s6`/`s7` instead.
  const auto pos = run_case(/*need_two_simultaneous_gpr_reloads=*/true);
  ASSERT_TRUE(pos.ok()) << pos.status();
  const int p1_pos = find_const_equiv_pseudo(*pos, 70001);
  const int p2_pos = find_const_equiv_pseudo(*pos, 70002);
  ASSERT_GE(p1_pos, kMipsFirstPseudoRegister) << pos->FormatSummary();
  ASSERT_GE(p2_pos, kMipsFirstPseudoRegister) << pos->FormatSummary();
  EXPECT_TRUE(
      pos->sideband.reg_renumber.contains(p1_pos) &&
      (pos->sideband.reg_renumber.at(p1_pos) == 22 || pos->sideband.reg_renumber.at(p1_pos) == 23))
      << pos->FormatSummary();
  EXPECT_TRUE(
      pos->sideband.reg_renumber.contains(p2_pos) &&
      (pos->sideband.reg_renumber.at(p2_pos) == 22 || pos->sideband.reg_renumber.at(p2_pos) == 23))
      << pos->FormatSummary();

  // Negative: with 1 proven GPR spill reg (`s6`) and 2 independent 1-reload
  // stack slots, attaching the tail stack slot preserves `max_needs >= 1`, so
  // `70001`/`70002` are NOT attached as fallback occupants.
  const auto neg = run_case(/*need_two_simultaneous_gpr_reloads=*/false);
  ASSERT_TRUE(neg.ok()) << neg.status();
  const int p1_neg = find_const_equiv_pseudo(*neg, 70001);
  const int p2_neg = find_const_equiv_pseudo(*neg, 70002);
  ASSERT_GE(p1_neg, kMipsFirstPseudoRegister) << neg->FormatSummary();
  ASSERT_GE(p2_neg, kMipsFirstPseudoRegister) << neg->FormatSummary();
  EXPECT_FALSE(neg->sideband.reg_renumber.contains(p1_neg)) << neg->FormatSummary();
  EXPECT_FALSE(neg->sideband.reg_renumber.contains(p2_neg)) << neg->FormatSummary();
}

TEST_F(InvertReloadTest, FoldO0UnallocatedRmwScratchReloadsPositiveAndNegative) {
  // Mirrors `reload1.c:3965-3981, 5641-5920`: at `-O0`, an unallocated pseudo
  // `r73` read-modify-written via a non-`/v` single-block scratch pseudo `r74`
  // (`(set r74 r73) ; (set r74 (plus r74 1)) ; (set r73 r74)`) must be folded
  // back into `(set r73 (plus r73 1))` with `r74` erased. When `r74` is a
  // `REG_USERVAR_P` (`/v`) pseudo, the triple must be preserved intact.
  const CompilationProfile o0_prof{.optimize_level = 0, .c_flags = {"-O0", "-mips1"}};
  auto run_case = [&](bool mark_tmp_uservar) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.basic_block_live_at_start[0] = {4, 29, 30, 31};
    // `r72 -> $4`, `r74 -> $3` (`r73` is unallocated!).
    cfg.sideband.reg_renumber[72] = 4;
    cfg.sideband.reg_renumber[74] = 3;
    cfg.sideband.max_regno = 75;

    const std::string tmp_reg = mark_tmp_uservar ? "(reg/v:SI 74)" : "(reg:SI 74)";
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 73) (reg:SI 72))");
    b0.AddPatternOnly(absl::StrFormat("(set %s (reg:SI 73))", tmp_reg));
    b0.AddPatternOnly(absl::StrFormat("(set %s (plus:SI %s (const_int 1)))", tmp_reg, tmp_reg));
    b0.AddPatternOnly(absl::StrFormat("(set (reg:SI 73) %s)", tmp_reg));
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 73))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks.push_back(std::move(b0));
    return InvertReload(cfg, o0_prof);
  };

  // Positive: non-`/v` scratch `r74` folds cleanly into `(set (reg:SI 73)
  // (plus:SI (reg:SI 73) (const_int 1)))` and `r74` is erased.
  const auto pos = run_case(/*mark_tmp_uservar=*/false);
  ASSERT_TRUE(pos.ok()) << pos.status();
  EXPECT_FALSE(pos->sideband.reg_renumber.contains(74)) << pos->FormatSummary();
  bool found_folded_rmw = false;
  for (const std::string& insn : pos->rpo_blocks[0].instructions) {
    if (auto pn = ParsePatternAndNotes(insn);
        pn.ok() && pn->pattern.IsSet() && pn->pattern.SetDest().IsPseudoReg() &&
        pn->pattern.SetDest().RegNo() == 73 && pn->pattern.SetSrc().op == RtlOp::kPlus &&
        pn->pattern.SetSrc().ContainsReg(73)) {
      found_folded_rmw = true;
    }
  }
  EXPECT_TRUE(found_folded_rmw) << pos->FormatSummary();

  // Negative: `reg/v:SI 74` is a user variable, so `FoldO0UnallocatedRmwScratchReloads`
  // leaves the 3-insn sequence and `r74` untouched.
  const auto neg = run_case(/*mark_tmp_uservar=*/true);
  ASSERT_TRUE(neg.ok()) << neg.status();
  EXPECT_TRUE(neg->sideband.reg_renumber.contains(74)) << neg->FormatSummary();
  EXPECT_GE(neg->rpo_blocks[0].instructions.size(), 6u) << neg->FormatSummary();
}

TEST_F(InvertReloadTest, FoldO0DummyOutputSelfReuseReloadsPositiveAndNegative) {
  // Mirrors `config/mips/mips.md:407-412` (`adddi3_internal_1` `"0"` matching
  // constraint), `reload.c:1313, 1624-1707, 2781-2788`, and `stupid.c:224-228,
  // 470-483`: at `-O0 && !gp64`, when `(set (reg:DI p_out) (reg:DI p_unalloc))`
  // immediately precedes `adddi3_internal_1`'s `(parallel [(set p_out (plus:DI
  // p_out op2)) (clobber c)])`, fold `p_unalloc` into operand 1 when the
  // preceding insn does not clobber `c`'s hard reg, and refuse when the
  // preceding insn is a `CALL_INSN` clobbering call-used `c`.
  const CompilationProfile o0_mips1{.optimize_level = 0, .c_flags = {"-O0", "-mips1"}};
  auto run_case = [&](bool prev_is_call, bool op2_is_const_int = false) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.frame_size_bytes = 48;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 7, 29, 30, 31};
    // `r73` is unallocated `DI`; `r74 -> $16 s0` (`DI`), `r75 -> $18 s2` (`DI`),
    // `r76 -> $2 v0` (`SI`, call-used clobber), `r77 -> $8 t0` (`SI`).
    cfg.sideband.reg_renumber = {{74, 16}, {75, 18}, {76, 2}, {77, 8}};
    cfg.sideband.max_regno = 78;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:DI 73) (mem:DI (symbol_ref:SI (\"g_di\"))))");
    if (prev_is_call) {
      b0.AddPatternOnly(
          "(parallel[ (call (mem:SI (symbol_ref:SI (\"helper\"))) (const_int 16)) "
          "(clobber (reg:SI 31 ra)) ] )");
    } else {
      b0.AddPatternOnly("(set (reg:SI 77) (const_int 7))");
    }
    b0.AddPatternOnly("(set (reg:DI 74) (reg:DI 73))");
    if (op2_is_const_int) {
      b0.AddPatternOnly(
          "(parallel[ (set (reg:DI 74) (plus:DI (reg:DI 74) (const_int 1))) "
          "(clobber (reg:SI 76)) ] )");
    } else {
      b0.AddPatternOnly(
          "(parallel[ (set (reg:DI 74) (plus:DI (reg:DI 74) (reg:DI 75))) "
          "(clobber (reg:SI 76)) ] )");
    }
    b0.AddPatternOnly("(set (mem:DI (symbol_ref:SI (\"out_di\"))) (reg:DI 74))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks.push_back(std::move(b0));
    return InvertReload(cfg, o0_mips1);
  };

  auto find_adddi_op1 = [](const RtlControlFlowGraph& g) -> int {
    for (const std::string& insn : g.rpo_blocks[0].instructions) {
      if (auto pn = ParsePatternAndNotes(insn);
          pn.ok() && pn->pattern.op == RtlOp::kParallel && pn->pattern.children.size() == 2 &&
          pn->pattern.children[0].IsSet() && pn->pattern.children[0].SetSrc().op == RtlOp::kPlus &&
          pn->pattern.children[0].SetSrc().mode == RtlMachineMode::kDi &&
          pn->pattern.children[0].SetSrc().children[0].IsPseudoReg()) {
        return pn->pattern.children[0].SetSrc().children[0].RegNo();
      }
    }
    return -1;
  };

  // Positive: preceding insn writes `$8 t0` (`!= $2 v0`), so dummy reload
  // `(set r74 r73)` folds into operand 1 of `adddi3_internal_1` (`r73`).
  const auto pos = run_case(/*prev_is_call=*/false);
  ASSERT_TRUE(pos.ok()) << pos.status();
  EXPECT_EQ(find_adddi_op1(*pos), 73) << pos->FormatSummary();

  // Negative 1: preceding insn is a `CALL_INSN` clobbering call-used `$2 v0`,
  // so `FoldO0DummyOutputSelfReuseReloads` skips folding and keeps operand 1 as
  // `r74`.
  const auto neg = run_case(/*prev_is_call=*/true);
  ASSERT_TRUE(neg.ok()) << neg.status();
  EXPECT_EQ(find_adddi_op1(*neg), 74) << neg->FormatSummary();

  // Negative 2: `op2` is `(const_int 1)` (`adddi3_internal_2`,
  // `config/mips/mips.md:482-486`, which has NO `"0"` matching constraint on
  // operand 1), so `FoldO0DummyOutputSelfReuseReloads` must NOT fold `r73` into
  // operand 1.
  const auto neg_const_op2 = run_case(/*prev_is_call=*/false, /*op2_is_const_int=*/true);
  ASSERT_TRUE(neg_const_op2.ok()) << neg_const_op2.status();
  EXPECT_EQ(find_adddi_op1(*neg_const_op2), 74) << neg_const_op2->FormatSummary();
}

TEST_F(InvertReloadTest, MatchRegEquivSkipsReconstructedSpillSlotPseudoPositiveAndNegative) {
  // Mirrors `reload1.c:2363-2400`: `MatchRegEquivReloadCandidate` must never
  // fold a pseudo that was already reconstructed from a stack spill slot (even
  // after `-O0` spill-reg re-attachment into `reg_renumber`), while still
  // folding a genuine single-block scratch pseudo on a proven spill reg
  // rematerializing a 32-bit `const_int`.
  const CompilationProfile o0_prof{.optimize_level = 0, .c_flags = {"-O0", "-mips1"}};
  auto run_case = [&](bool from_stack_spill_slot) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.basic_block_live_at_start[0] = {4, 29, 30, 31};
    // Occupy all allocatable GPRs `$3..$25` across B0 so `$2 v0` is a genuine
    // `-O0` spill register and `[$fp+4]` / `[$fp+12]` pass `-O0` spill-slot
    // validation. In the negative case, `r96` (`-> $2 v0`) is a genuine
    // non-spill-slot scratch reloading `(const_int 70001)`.
    const std::vector<int> occ_hrs = {3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14,
                                      15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25};
    int next_p = 72;
    for (int hr : occ_hrs) {
      cfg.sideband.reg_renumber[next_p++] = hr;
    }
    const int r_scratch = next_p;  // 95
    if (!from_stack_spill_slot) {
      cfg.sideband.reg_renumber[r_scratch] = 2;
    }
    cfg.sideband.max_regno = r_scratch + 1;

    RtlBasicBlock b0;
    b0.id = 0;
    for (size_t idx = 0; idx < occ_hrs.size(); ++idx) {
      const int p = 72 + static_cast<int>(idx);
      b0.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (const_int %d))", p, occ_hrs[idx]));
    }
    // Spill slot `[$fp+4]` proves `$2 v0` as a spill register.
    b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 72) (const_int 10)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 4))) (reg:SI 2 v0))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 4))))");
    b0.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 72) (reg:SI 2 v0)))");
    if (from_stack_spill_slot) {
      // Spill slot `[$fp+12]` initialized to `70001` via `$2 v0`: reconstructed
      // as a spill-slot pseudo (`reconstructed_spill_pseudos`) and re-attached
      // to `$2 v0` by `RestoreO0SpillHardRegOccupants`.
      b0.AddPatternOnly("(set (reg:SI 2 v0) (const_int 70001))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 12))) (reg:SI 2 v0))");
      b0.AddPatternOnly("(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 12))))");
      b0.AddPatternOnly("(set (reg:SI 72) (xor:SI (reg:SI 72) (reg:SI 2 v0)))");
    } else {
      // Genuine single-block scratch `r95` (`-> $2 v0`) rematerializing `70001`.
      b0.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (const_int 70001))", r_scratch));
      b0.AddPatternOnly(
          absl::StrFormat("(set (reg:SI 72) (xor:SI (reg:SI 72) (reg:SI %d)))", r_scratch));
    }
    for (size_t idx = 1; idx < occ_hrs.size(); ++idx) {
      const int p = 72 + static_cast<int>(idx);
      b0.AddPatternOnly(absl::StrFormat("(set (reg:SI 72) (xor:SI (reg:SI 72) (reg:SI %d)))", p));
    }
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 72))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks.push_back(std::move(b0));
    return InvertReload(cfg, o0_prof);
  };

  auto has_reg_equiv_70001 = [](const RtlControlFlowGraph& g) {
    for (const std::string& insn : g.rpo_blocks[0].instructions) {
      if (auto pn = ParsePatternAndNotes(insn); pn.ok()) {
        for (const RtlRegNote& note : pn->reg_notes) {
          if (note.kind == RtlMachineMode::kRegEquiv && note.datum.op == RtlOp::kConstInt &&
              note.datum.int_val == 70001) {
            return true;
          }
        }
      }
    }
    return false;
  };

  // Positive: the `70001` def came from stack spill slot `[$fp+12]`
  // (`reconstructed_spill_pseudos`), so `MatchRegEquivReloadCandidate` refuses
  // to fold it into a `REG_EQUIV (const_int 70001)` reload scratch.
  const auto pos = run_case(/*from_stack_spill_slot=*/true);
  ASSERT_TRUE(pos.ok()) << pos.status();
  EXPECT_FALSE(has_reg_equiv_70001(*pos)) << pos->FormatSummary();

  // Negative: `r95` is a genuine single-block scratch on proven spill reg
  // `$2 v0` (not in `reconstructed_spill_pseudos`), so
  // `MatchRegEquivReloadCandidate` folds it into a `REG_EQUIV (const_int 70001)`
  // pseudo and erases `r95` from `reg_renumber`.
  const auto neg = run_case(/*from_stack_spill_slot=*/false);
  ASSERT_TRUE(neg.ok()) << neg.status();
  EXPECT_TRUE(has_reg_equiv_70001(*neg)) << neg->FormatSummary();
  EXPECT_FALSE(neg->sideband.reg_renumber.contains(95)) << neg->FormatSummary();
}

TEST_F(InvertReloadTest, SelfReusedEquivInputReloadAndPhantomRemapPositiveAndNegative) {
  // Mirrors `reload1.c:657-658, 852-882, 4128-4380, 6929-6974` and
  // `local-alloc.c:1058`: when a 2-def single-block pseudo `r_rel` on a spill
  // reg (`$6 a2`) holds both an input address reload `(set r_rel [sp+4])` and
  // an immediately following `delete_output_reload` `REG_EQUIV` definition
  // `(set r_rel (mem (plus r_rel 8)))` carrying `(REG_EQUIV (mem (plus [sp+4]
  // 8)))`, `TryFoldSelfReusedEquivInputReload` folds the input reload into the
  // definition and `UnallocateOrphanDeleteOutputReloadPseudos` remaps `r_rel`
  // directly into an unreferenced Pass-2 phantom regno when no free regno
  // strictly below `r_rel` exists. When the `REG_EQUIV` note does not match
  // `rhs([sp+4])`, folding is refused and `r_rel` stays allocated.
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  auto run_case = [&](bool matching_reg_equiv) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 24;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {29, 31};

    // Dense regnos `r72..r94` occupy all non-spill GPRs except `$6 a2`; `$3 v1`
    // has strictly fewer refs (`2`) than `$6 a2` so `order_regs_for_reload`
    // triggers orphan unallocation on `$6 a2`. `r95` is the 2-def self-reused
    // `REG_EQUIV` orphan on `$6 a2` (with ZERO free regnos below `95`!).
    const std::vector<int> occ_hrs = {2,  3,  4,  5,  7,  8,  9,  10, 11, 12, 13, 14,
                                      15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25};
    int next_p = 72;
    for (int hr : occ_hrs) {
      cfg.sideband.reg_renumber[next_p++] = hr;
    }
    const int r_rel = next_p;  // 95, dense: 72..94 all live!
    cfg.sideband.reg_renumber[r_rel] = 6;
    cfg.sideband.max_regno = r_rel + 1;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    for (size_t idx = 0; idx < occ_hrs.size(); ++idx) {
      const int p = 72 + static_cast<int>(idx);
      b0.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (const_int %d))", p, occ_hrs[idx]));
      if (occ_hrs[idx] != 3) {
        // Keep `$3 v1` (`r73`) at 2 refs total; give all other non-spill GPRs
        // extra refs so `$3` is the cheaper non-spill peer forcing `$6` cleanup.
        b0.AddPatternOnly(
            absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (const_int 1)))", p, p));
      }
    }
    // Two stack spill slots `[sp+4]` (base pointer) and `[sp+12]` (proving a
    // Pass-2 phantom slot via a gap `[sp+8]` between them!).
    b0.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 72) (const_int 16)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))) (reg:SI 6 a2))");
    b0.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 74) (const_int 32)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12))) (reg:SI 6 a2))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    b1.has_label = true;
    // Use `[sp+12]` first via raw `$6 a2`, then emit the 2-def self-reused
    // pseudo `r_rel` (`-> $6 a2`) reloading `[sp+4]` and dereferencing `[r_rel+8]`.
    b1.AddPatternOnly("(set (reg:SI 6 a2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12))))");
    b1.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 72) (reg:SI 6 a2)))");
    b1.AddPatternOnly(absl::StrFormat(
        "(set (reg:SI %d) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))))", r_rel));
    if (matching_reg_equiv) {
      b1.AddPatternOnly(absl::StrFormat(
          "(set (reg:SI %d) (mem:SI (plus:SI (reg:SI %d) (const_int 8)))) "
          "(expr_list:REG_EQUIV (mem:SI (plus:SI (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))) "
          "(const_int 8))) (nil))",
          r_rel, r_rel));
    } else {
      b1.AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (mem:SI (plus:SI (reg:SI %d) (const_int 8)))) "
                          "(expr_list:REG_EQUIV (const_int 999) (nil))",
                          r_rel, r_rel));
    }
    b1.AddPatternOnly(
        absl::StrFormat("(set (reg:SI 72) (plus:SI (reg:SI 72) (reg:SI %d))) "
                        "(expr_list:REG_DEAD (reg:SI %d) (nil))",
                        r_rel, r_rel));
    for (size_t idx = 1; idx < occ_hrs.size(); ++idx) {
      const int p = 72 + static_cast<int>(idx);
      b1.AddPatternOnly(absl::StrFormat("(set (reg:SI 72) (xor:SI (reg:SI 72) (reg:SI %d)))", p));
    }
    b1.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 72)) (expr_list:REG_DEAD (reg:SI 72) (nil))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    return InvertReload(cfg, o2_prof);
  };

  auto count_phantom_pseudos = [](const RtlControlFlowGraph& g) {
    absl::btree_set<int> mentioned;
    for (const RtlBasicBlock& blk : g.rpo_blocks) {
      for (const std::string& insn : blk.instructions) {
        if (auto pn = ParsePatternAndNotes(insn); pn.ok()) {
          pn->pattern.Visit([&](const RtlExpr& n) {
            if (n.IsPseudoReg()) {
              mentioned.insert(n.RegNo());
            }
          });
        }
      }
    }
    int count = 0;
    for (const auto& [p, refs] : g.sideband.reg_n_refs) {
      if (p >= kMipsFirstPseudoRegister && refs > 0 && !g.sideband.reg_renumber.contains(p) &&
          !mentioned.contains(p)) {
        ++count;
      }
    }
    return count;
  };

  // Positive: matching `REG_EQUIV` folds `(set r95 [sp+4])` into `(set r95
  // (mem (plus p_slot 8)))`, then `UnallocateOrphanDeleteOutputReloadPseudos`
  // unallocates `r95` and remaps it directly into the Pass-2 phantom regno
  // (`0` phantom pseudos left, and `r95` is no longer allocated to `$6`).
  const auto pos = run_case(/*matching_reg_equiv=*/true);
  ASSERT_TRUE(pos.ok()) << pos.status();
  EXPECT_FALSE(pos->sideband.reg_renumber.contains(95)) << pos->FormatSummary();
  EXPECT_EQ(count_phantom_pseudos(*pos), 0) << pos->FormatSummary();
  bool found_folded_deref = false;
  for (const std::string& insn : pos->rpo_blocks[1].instructions) {
    if (auto pn = ParsePatternAndNotes(insn);
        pn.ok() && pn->pattern.IsSet() && pn->pattern.SetDest().IsPseudoReg() &&
        pn->pattern.SetSrc().op == RtlOp::kMem &&
        pn->pattern.SetSrc().children[0].op == RtlOp::kPlus &&
        pn->pattern.SetSrc().children[0].children[0].IsPseudoReg() &&
        pn->pattern.SetSrc().children[0].children[0].RegNo() != pn->pattern.SetDest().RegNo()) {
      found_folded_deref = true;
    }
  }
  EXPECT_TRUE(found_folded_deref) << pos->FormatSummary();

  // Negative: mismatched `REG_EQUIV (const_int 999)` rejects folding
  // `(set r95 [sp+4])` into insn 3, leaving `r95` allocated and the Pass-2
  // phantom slot unconsumed (`1` phantom pseudo left).
  const auto neg = run_case(/*matching_reg_equiv=*/false);
  ASSERT_TRUE(neg.ok()) << neg.status();
  EXPECT_TRUE(neg->sideband.reg_renumber.contains(95)) << neg->FormatSummary();
  EXPECT_EQ(count_phantom_pseudos(*neg), 1) << neg->FormatSummary();
}

INSTANTIATE_TEST_SUITE_P(All4172Cases, InvertReloadCorpusTest,
                         ::testing::ValuesIn(GetSharedRoundTripTestCases()),
                         [](const ::testing::TestParamInfo<RoundTripTestCase>& info) {
                           return info.param.test_name;
                         });

}  // namespace
}  // namespace rom_nom_nom::lifter
