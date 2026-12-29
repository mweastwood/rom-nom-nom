#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/functional/function_ref.h"
#include "absl/status/statusor.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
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
#include "lifter/flow_model.h"
#include "lifter/fuzz_test_utils.h"
#include "lifter/invert_find_basic_blocks.h"
#include "lifter/pipeline_search.h"

extern "C" {
void GRegclassInit(void) asm("regclass_init");
}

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
using ::rom_nom_nom::lifter::flow_model::FindBasicBlocksPassResult;
using ::rom_nom_nom::lifter::flow_model::FindBasicBlocksReplayResult;

constexpr int kNumFuzzSeeds = 1000;
constexpr int kNumProceduralSeeds = 600;
constexpr int kNumCorpusSeeds = kNumFuzzSeeds - kNumProceduralSeeds;
constexpr uint64_t kFbbFuzzSalt = 0xFBB41F022041ULL;

class FuzzFindBasicBlocksProvider final : public SubfunctionInverseProvider {
 public:
  RtlControlFlowGraph InvertFindBasicBlocks(const RtlControlFlowGraph& x) const override {
    return lifter::InvertFindBasicBlocks(x);
  }

  RtlControlFlowGraph InvertFindBasicBlocks(const RtlControlFlowGraph& x,
                                            const CompilationProfile& profile) const override {
    return lifter::InvertFindBasicBlocks(x, profile);
  }
};

class FixedCfgFindBasicBlocksProvider final : public SubfunctionInverseProvider {
 public:
  explicit FixedCfgFindBasicBlocksProvider(RtlControlFlowGraph pre_cfg)
      : pre_cfg_(std::move(pre_cfg)) {}

  RtlControlFlowGraph InvertFindBasicBlocks(const RtlControlFlowGraph& /*x*/) const override {
    return pre_cfg_;
  }

  RtlControlFlowGraph InvertFindBasicBlocks(const RtlControlFlowGraph& /*x*/,
                                            const CompilationProfile& /*profile*/) const override {
    return pre_cfg_;
  }

 private:
  RtlControlFlowGraph pre_cfg_;
};

// =============================================================================
// 1. 9-Profile Matrix & 10-Scenario Procedural Taxonomy
// =============================================================================

struct ProfileSpec {
  std::string_view label;
  CompilationProfile profile;
};

const std::vector<ProfileSpec>& GetFuzzCompilerProfiles() {
  static const auto* const k_profiles = new std::vector<ProfileSpec>{
      {"O0", {.optimize_level = 0, .c_flags = {"-O0"}}},
      {"O1", {.optimize_level = 1, .c_flags = {"-O1"}}},
      {"O2", {.optimize_level = 2, .c_flags = {"-O2"}}},
      {"O3", {.optimize_level = 3, .c_flags = {"-O3"}}},
      {"mips1_O2", {.optimize_level = 2, .c_flags = {"-mips1", "-O2"}}},
      {"mips3_O2", {.optimize_level = 2, .c_flags = {"-mips3", "-O2"}}},
      {"mips3_gp64_fp64_O2",
       {.optimize_level = 2, .c_flags = {"-mips3", "-mgp64", "-mfp64", "-O2"}}},
      {"mips4_O2", {.optimize_level = 2, .c_flags = {"-mips4", "-O2"}}},
      {"O2_fno_omit_fp", {.optimize_level = 2, .c_flags = {"-O2", "-fno-omit-frame-pointer"}}},
  };
  return *k_profiles;
}

enum class FbbScenarioKind : int {
  kUnreachableLinearChain = 0,
  kUnreachableMultiBlockCycle = 1,
  kReachableAndUnreachableAddrVecSwitch = 2,
  kRegLabelProtectedAndComputedJumpReg = 3,
  kComputedJumpMemVsConstPool = 4,
  kRedundantSimplejumpBridge = 5,
  kDirectSimplejumpToNextAndBarriers = 6,
  kNestedLoopNotesLiveAndDead = 7,
  kLabelDeficitAmbiguousChoices = 8,
  kCombinedComplexFbbStress = 9,
};

constexpr int kNumFbbScenarios = 10;

std::string_view ScenarioName(FbbScenarioKind kind) {
  switch (kind) {
    case FbbScenarioKind::kUnreachableLinearChain:
      return "UnreachChain";
    case FbbScenarioKind::kUnreachableMultiBlockCycle:
      return "UnreachCycle";
    case FbbScenarioKind::kReachableAndUnreachableAddrVecSwitch:
      return "AddrVecSwitch";
    case FbbScenarioKind::kRegLabelProtectedAndComputedJumpReg:
      return "RegLabelComputedReg";
    case FbbScenarioKind::kComputedJumpMemVsConstPool:
      return "ComputedMemVsCp";
    case FbbScenarioKind::kRedundantSimplejumpBridge:
      return "RedundantJumpBridge";
    case FbbScenarioKind::kDirectSimplejumpToNextAndBarriers:
      return "DirectJumpBarriers";
    case FbbScenarioKind::kNestedLoopNotesLiveAndDead:
      return "NestedLoopNotes";
    case FbbScenarioKind::kLabelDeficitAmbiguousChoices:
      return "LabelDeficitChoices";
    case FbbScenarioKind::kCombinedComplexFbbStress:
      return "CombinedComplex";
  }
  return "Unknown";
}

struct GeneratedFbbFuzzCase {
  int seed = 0;
  bool is_corpus_mutated = false;
  size_t profile_idx = 0;
  std::string profile_label;
  CompilationProfile profile;
  FbbScenarioKind scenario = FbbScenarioKind::kUnreachableLinearChain;
  std::string source_label;
  RtlControlFlowGraph pre_cfg;
  // Target-independent `flow.c:765-792` MEM jump patterns (`(set (pc) (mem ...))`)
  // are valid `find_basic_blocks` inputs though not MIPS `indirect_jump_internal1`.
  bool has_synthetic_mem_jump = false;
  bool has_unreachable_cycle = false;
  bool has_unreachable_addr_vec = false;
  bool has_reachable_addr_vec = false;
  bool has_direct_simplejump_to_next = false;
  bool has_reg_label_protected = false;
  bool has_computed_jump_reg = false;
  bool has_computed_jump_mem_non_cp = false;
  bool has_computed_jump_mem_cp = false;
  bool has_loop_notes_in_dead_block = false;
  // When `has_synthetic_mem_jump` is set, expected `block_drops_in[1]` at `-O1+`.
  std::optional<bool> expected_b1_drops_in;
};

// =============================================================================
// 2. Live GCC Replay, Recog, & Full 12-Field Sideband Verification Helpers
// =============================================================================

RtlControlFlowGraph RunLiveGccFindBasicBlocks(GccContext* ctx, FunctionHooks* hooks,
                                              const RtlControlFlowGraph& pre_cfg,
                                              const CompilationProfile& profile) {
  ctx->BeginFunction("invert_fbb_fuzz_fn");
  hooks->ApplyCompilationProfile(profile);
  rtx_def* head = ctx->MaterializeFromCfg(pre_cfg);
  if (head != nullptr && profile.optimize_level > 0) {
    hooks->RunFindBasicBlocks(head, nullptr);
  }
  return ctx->DematerializeToCfg(ctx->GetInsns(), RtlPassKind::kFlow);
}

bool ValidateCfgRecogValid(const RtlControlFlowGraph& cfg, const CompilationProfile& profile,
                           GccContext* ctx, FunctionHooks* hooks, std::string* err) {
  ctx->BeginFunction("fbb_fuzz_recog_check");
  hooks->ApplyCompilationProfile(profile);
  GRegclassInit();
  ctx->MaterializeFromCfg(cfg);
  return hooks->ValidateMaterializedInsnsRecognizable(err);
}

std::string CheckFullSidebandAndAddrVecEqual(const RtlControlFlowGraph& actual,
                                             const RtlControlFlowGraph& expected) {
  if (actual.sideband.max_regno != expected.sideband.max_regno) {
    return absl::StrCat("max_regno got=", actual.sideband.max_regno,
                        " exp=", expected.sideband.max_regno);
  }
  if (actual.sideband.pointer_regnos != expected.sideband.pointer_regnos) {
    return "pointer_regnos mismatch";
  }
  if (actual.sideband.basic_block_live_at_start != expected.sideband.basic_block_live_at_start) {
    return "basic_block_live_at_start mismatch";
  }
  if (actual.sideband.reg_n_refs != expected.sideband.reg_n_refs) {
    return "reg_n_refs mismatch";
  }
  if (actual.sideband.reg_n_sets != expected.sideband.reg_n_sets) {
    return "reg_n_sets mismatch";
  }
  if (actual.sideband.reg_n_deaths != expected.sideband.reg_n_deaths) {
    return "reg_n_deaths mismatch";
  }
  if (actual.sideband.reg_live_length != expected.sideband.reg_live_length) {
    return "reg_live_length mismatch";
  }
  if (actual.sideband.reg_n_calls_crossed != expected.sideband.reg_n_calls_crossed) {
    return "reg_n_calls_crossed mismatch";
  }
  if (actual.sideband.reg_renumber != expected.sideband.reg_renumber) {
    return "reg_renumber mismatch";
  }
  if (actual.sideband.saved_gpr_regnos != expected.sideband.saved_gpr_regnos) {
    return "saved_gpr_regnos mismatch";
  }
  if (actual.sideband.saved_fpr_regnos != expected.sideband.saved_fpr_regnos) {
    return "saved_fpr_regnos mismatch";
  }
  if (actual.sideband.cse_jumps_altered != expected.sideband.cse_jumps_altered) {
    return "cse_jumps_altered mismatch";
  }
  if (actual.rpo_blocks.size() != expected.rpo_blocks.size()) {
    return absl::StrCat("block_count got=", actual.rpo_blocks.size(),
                        " exp=", expected.rpo_blocks.size());
  }
  for (size_t b = 0; b < actual.rpo_blocks.size(); ++b) {
    if (actual.rpo_blocks[b].addr_vec_targets != expected.rpo_blocks[b].addr_vec_targets) {
      return absl::StrCat("B", b, " addr_vec_targets mismatch");
    }
  }
  return "";
}

std::string VerifyCandidatePreAgainstPost(GccContext* ctx, FunctionHooks* hooks,
                                          const RtlControlFlowGraph& cand_pre,
                                          const RtlControlFlowGraph& post_x,
                                          const CompilationProfile& profile, std::string_view tag) {
  FixedCfgFindBasicBlocksProvider fixed_provider(cand_pre);
  RightInverseVerifier fixed_verifier(ctx, hooks, &fixed_provider);

  SubfunctionBoundarySnapshot snap;
  snap.subfunction_id = SubfunctionId::kFindBasicBlocks;
  snap.optimize_level = profile.optimize_level;
  snap.c_flags = profile.c_flags;
  snap.gp_symbol_sizes = profile.gp_symbol_sizes;
  snap.post_state = post_x;
  const RightInverseResult boundary_res =
      fixed_verifier.VerifySubfunctionBoundaryRightInverse(snap);
  if (!boundary_res.matches) {
    return absl::StrCat(tag, " [boundary]: ", boundary_res.diff_detail);
  }

  hooks->ApplyCompilationProfile(profile);
  const RightInverseResult direct_res = fixed_verifier.VerifyFindBasicBlocksRightInverse(post_x);
  if (!direct_res.matches) {
    return absl::StrCat(tag, " [direct]: ", direct_res.diff_detail);
  }

  const RtlControlFlowGraph replayed = RunLiveGccFindBasicBlocks(ctx, hooks, cand_pre, profile);
  std::string sb_err = CheckFullSidebandAndAddrVecEqual(replayed, post_x);
  if (!sb_err.empty()) {
    return absl::StrCat(tag, " [sideband]: ", sb_err);
  }
  return "";
}

std::vector<bool> ExtractBlockHasLabelSignature(const RtlControlFlowGraph& cfg) {
  std::vector<bool> sig;
  sig.reserve(cfg.rpo_blocks.size());
  for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
    sig.push_back(blk.has_label);
  }
  return sig;
}

bool IsJumpOrReturnExpr(const RtlExpr& pat) {
  if (pat.op == RtlOp::kReturn || pat.op == RtlOp::kAddrVec || pat.op == RtlOp::kAddrDiffVec) {
    return true;
  }
  if (pat.IsSet() && pat.SetDest().op == RtlOp::kPc) {
    return true;
  }
  if (pat.IsParallel()) {
    for (const RtlExpr& ch : pat.children) {
      if (ch.op == RtlOp::kReturn || (ch.IsSet() && ch.SetDest().op == RtlOp::kPc)) {
        return true;
      }
    }
  }
  return false;
}

bool IsUncondJumpOrReturnExpr(const RtlExpr& pat) {
  if (pat.op == RtlOp::kReturn) {
    return true;
  }
  if (pat.IsSet() && pat.SetDest().op == RtlOp::kPc) {
    return pat.SetSrc().op != RtlOp::kIfThenElse;
  }
  if (pat.IsParallel()) {
    for (const RtlExpr& ch : pat.children) {
      if (ch.op == RtlOp::kReturn) {
        return true;
      }
      if (ch.IsSet() && ch.SetDest().op == RtlOp::kPc && ch.SetSrc().op != RtlOp::kIfThenElse) {
        return true;
      }
    }
  }
  return false;
}

bool BlockEndsWithUncondOrBarrier(const RtlBasicBlock& blk) {
  if (blk.has_trailing_barrier) {
    return true;
  }
  if (blk.instructions.empty() || ParseRtlLoopNoteKind(blk.instructions.back()).has_value()) {
    return false;
  }
  auto pn = ParsePatternAndNotes(blk.instructions.back());
  return pn.ok() && IsUncondJumpOrReturnExpr(pn->pattern);
}

bool HasNonJumpLabelRefOrCodeLabel(const RtlControlFlowGraph& cfg) {
  for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (ParseRtlLoopNoteKind(blk.instructions[i]).has_value()) {
        continue;
      }
      auto pn = ParsePatternAndNotes(blk.instructions[i]);
      if (!pn.ok()) {
        continue;
      }
      const bool is_final_jump =
          (i + 1 == blk.instructions.size()) && IsJumpOrReturnExpr(pn->pattern);
      bool found = false;
      if (!is_final_jump) {
        pn->pattern.Visit([&](const RtlExpr& e) {
          if (e.op == RtlOp::kLabelRef || e.op == RtlOp::kCodeLabel) {
            found = true;
          }
        });
      }
      for (const RtlRegNote& note : pn->reg_notes) {
        note.datum.Visit([&](const RtlExpr& e) {
          if (e.op == RtlOp::kLabelRef || e.op == RtlOp::kCodeLabel) {
            found = true;
          }
        });
      }
      if (found) {
        return true;
      }
    }
  }
  return false;
}

// =============================================================================
// 3. Procedural Pre-`find_basic_blocks` CFG Generator (Seeds 0..599 — 60%)
// =============================================================================

class ProceduralFbbCfgBuilder {
 public:
  ProceduralFbbCfgBuilder(std::mt19937_64* rng, GeneratedFbbFuzzCase* out)
      : rng_(rng), out_(out), cfg_(&out->pre_cfg) {
    cfg_->pass = RtlPassKind::kCse2;
    cfg_->sideband.pointer_regnos = {kPtrReg};
  }

  static constexpr int kPtrReg = 72;
  static constexpr int kAccReg = 73;
  static constexpr int kAuxReg = 74;

  int AllocPseudo() { return next_reg_++; }
  int AllocLabelNum() { return next_lbl_++; }
  uint64_t NextU64() { return (*rng_)(); }
  int PickRange(int lo, int hi) {
    return lo + static_cast<int>((*rng_)() % static_cast<uint64_t>(hi - lo + 1));
  }

  size_t AddBlock(bool has_label = false) {
    const size_t idx = cfg_->rpo_blocks.size();
    cfg_->rpo_blocks.emplace_back();
    cfg_->rpo_blocks.back().id = static_cast<uint32_t>(idx);
    cfg_->rpo_blocks.back().has_label = has_label;
    return idx;
  }

  void EmitPrologueInits(size_t b) {
    RtlBasicBlock& blk = cfg_->rpo_blocks[b];
    blk.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (reg:SI 4 a0))", kPtrReg));
    blk.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (reg:SI 5 a1))", kAccReg));
    blk.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (reg:SI 6 a2))", kAuxReg));
  }

  void EmitAluOps(size_t b, int count) {
    RtlBasicBlock& blk = cfg_->rpo_blocks[b];
    for (int i = 0; i < count; ++i) {
      const int kind = PickRange(0, 3);
      if (kind == 0) {
        blk.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (const_int %d)))",
                                           kAccReg, kAccReg, PickRange(1, 31)));
      } else if (kind == 1) {
        const int tmp = AllocPseudo();
        blk.AddPatternOnly(
            absl::StrFormat("(set (reg:SI %d) (const_int %d))", tmp, PickRange(3, 99)));
        blk.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (xor:SI (reg:SI %d) (reg:SI %d)))",
                                           kAccReg, kAccReg, tmp));
      } else if (kind == 2) {
        blk.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI %d)))",
                                           kAccReg, kAccReg, kAuxReg));
      } else {
        blk.AddPatternOnly(
            absl::StrFormat("(set (mem:SI (reg:SI %d)) (reg:SI %d))", kPtrReg, kAccReg));
      }
    }
  }

  void EmitReturnTail(size_t b) {
    RtlBasicBlock& blk = cfg_->rpo_blocks[b];
    blk.AddPatternOnly(absl::StrFormat("(set (reg/i:SI 2 v0) (reg:SI %d))", kAccReg));
    blk.AddPatternOnly("(use (reg/i:SI 2 v0))");
    blk.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    blk.has_trailing_barrier = true;
  }

  void EmitSimpleJump(size_t from_b, size_t target_b, int lbl_num) {
    RtlBasicBlock& blk = cfg_->rpo_blocks[from_b];
    blk.AddPatternOnly(absl::StrFormat("(set (pc) (label_ref L%d))", lbl_num));
    blk.successors = {target_b};
    blk.has_trailing_barrier = true;
    cfg_->rpo_blocks[target_b].has_label = true;
  }

  void EmitCondBranch(size_t from_b, size_t taken_b, size_t fall_b, int lbl_num,
                      int reg = kAuxReg) {
    RtlBasicBlock& blk = cfg_->rpo_blocks[from_b];
    const char* op = ((NextU64() & 1U) == 0U) ? "ne" : "eq";
    blk.AddPatternOnly(absl::StrFormat(
        "(set (pc) (if_then_else (%s:SI (reg:SI %d) (const_int 0)) (label_ref L%d) (pc)))", op, reg,
        lbl_num));
    blk.successors = {taken_b, fall_b};
    cfg_->rpo_blocks[taken_b].has_label = true;
  }

  void Finalize() { cfg_->sideband.max_regno = next_reg_; }

  void BuildUnreachableLinearChain() {
    const size_t b0 = AddBlock();
    EmitPrologueInits(b0);
    EmitAluOps(b0, PickRange(1, 2));

    const bool with_diamond = (NextU64() & 1U) == 0U;
    const int n_dead = PickRange(1, 4);
    if (with_diamond) {
      const size_t b_fall = AddBlock();
      const size_t b_dead_start = cfg_->rpo_blocks.size();
      for (int i = 0; i < n_dead; ++i) {
        const size_t bd = AddBlock(/*has_label=*/(i > 0 && (NextU64() & 1U) == 0U));
        EmitAluOps(bd, PickRange(1, 2));
        if (i + 1 < n_dead && (NextU64() & 1U) == 0U) {
          cfg_->rpo_blocks[bd].successors = {bd + 1};
        } else {
          cfg_->rpo_blocks[bd].has_trailing_barrier = true;
        }
      }
      const size_t b_join = AddBlock(/*has_label=*/true);
      EmitAluOps(b_fall, 1);
      EmitReturnTail(b_fall);
      EmitAluOps(b_join, 1);
      EmitReturnTail(b_join);
      EmitCondBranch(b0, b_join, b_fall, AllocLabelNum());
      // Optional consecutive barrier via empty unlabeled block right after first dead block.
      if ((NextU64() % 3) == 0) {
        cfg_->rpo_blocks[b_dead_start].has_trailing_barrier = true;
      }
    } else {
      EmitReturnTail(b0);
      for (int i = 0; i < n_dead; ++i) {
        const size_t bd = AddBlock(/*has_label=*/(NextU64() & 1U) == 0U);
        EmitAluOps(bd, PickRange(1, 2));
        if (i + 1 < n_dead && (NextU64() & 1U) == 0U) {
          cfg_->rpo_blocks[bd].successors = {bd + 1};
        } else {
          EmitReturnTail(bd);
        }
      }
    }
  }

  void BuildUnreachableMultiBlockCycle() {
    out_->has_unreachable_cycle = true;
    const size_t b0 = AddBlock();
    EmitPrologueInits(b0);
    EmitAluOps(b0, 1);

    const bool has_live_tail = (NextU64() & 1U) == 0U;
    const int cycle_len = PickRange(2, 3);
    const bool add_loop_notes = (NextU64() & 1U) == 0U;
    if (add_loop_notes) {
      out_->has_loop_notes_in_dead_block = true;
    }

    size_t b_live_tail = 0;
    const size_t b_cyc_first = cfg_->rpo_blocks.size();
    for (int i = 0; i < cycle_len; ++i) {
      AddBlock(/*has_label=*/(i == 0));
    }
    if (has_live_tail) {
      b_live_tail = AddBlock(/*has_label=*/true);
      EmitCondBranch(b0, b_live_tail, b_live_tail, AllocLabelNum());
      // Ensure `b0` actually ends in unconditional barrier so `b_cyc_first` is unreachable.
      cfg_->rpo_blocks[b0].instructions.pop_back();
      cfg_->rpo_blocks[b0].rtl_insns.pop_back();
      cfg_->rpo_blocks[b0].successors.clear();
      const size_t b_live_arm = b_live_tail;
      EmitSimpleJump(b0, b_live_arm, AllocLabelNum());
      EmitAluOps(b_live_arm, 1);
      EmitReturnTail(b_live_arm);
    } else {
      EmitReturnTail(b0);
    }

    const int cyc_head_lbl = AllocLabelNum();
    for (int i = 0; i < cycle_len; ++i) {
      const size_t cur = b_cyc_first + static_cast<size_t>(i);
      if (add_loop_notes && i == 0) {
        cfg_->rpo_blocks[cur].AddLoopNote(RtlLoopNoteKind::kLoopBeg);
      }
      EmitAluOps(cur, 1);
      if (add_loop_notes && i + 1 == cycle_len) {
        cfg_->rpo_blocks[cur].AddLoopNote(RtlLoopNoteKind::kLoopCont);
        cfg_->rpo_blocks[cur].AddLoopNote(RtlLoopNoteKind::kLoopEnd);
      }
      if (i + 1 < cycle_len) {
        if ((NextU64() & 1U) == 0U) {
          cfg_->rpo_blocks[cur].successors = {cur + 1};
        } else {
          EmitSimpleJump(cur, cur + 1, AllocLabelNum());
        }
      } else {
        // Close unreachable cycle `B_last -> B_cyc_first` (either unconditional or conditional).
        if ((NextU64() & 1U) == 0U) {
          EmitSimpleJump(cur, b_cyc_first, cyc_head_lbl);
        } else {
          EmitCondBranch(cur, b_cyc_first, cur, cyc_head_lbl);
          cfg_->rpo_blocks[cur].has_trailing_barrier = true;
        }
      }
    }
  }

  void BuildReachableAndUnreachableAddrVecSwitch() {
    const int mode = PickRange(0, 2);  // 0: reachable only, 1: unreachable only, 2: both.
    const size_t b0 = AddBlock();
    EmitPrologueInits(b0);
    EmitAluOps(b0, 1);

    if (mode == 0 || mode == 2) {
      out_->has_reachable_addr_vec = true;
      const int n_cases = PickRange(2, 4);
      const size_t b_sw = (NextU64() & 1U) == 0U ? b0 : AddBlock(/*has_label=*/true);
      if (b_sw != b0) {
        EmitCondBranch(b0, b_sw, b_sw, AllocLabelNum());
      }
      const size_t first_case = cfg_->rpo_blocks.size();
      std::vector<size_t> targets;
      for (int c = 0; c < n_cases; ++c) {
        const size_t bc = AddBlock(/*has_label=*/true);
        EmitAluOps(bc, 1);
        targets.push_back(bc);
      }
      const size_t b_join = AddBlock(/*has_label=*/true);
      for (int c = 0; c < n_cases; ++c) {
        const size_t bc = first_case + static_cast<size_t>(c);
        if (c + 1 < n_cases) {
          EmitSimpleJump(bc, b_join, AllocLabelNum());
        } else {
          cfg_->rpo_blocks[bc].successors = {b_join};
        }
      }
      EmitReturnTail(b_join);

      const int tbl_lbl = AllocLabelNum();
      cfg_->rpo_blocks[b_sw].AddPatternOnly(absl::StrFormat(
          "(parallel[ (set (pc) (reg:SI %d)) (use (label_ref L%d)) ] )", kAuxReg, tbl_lbl));
      cfg_->rpo_blocks[b_sw].addr_vec_targets = targets;
      if ((NextU64() & 1U) == 0U) {
        cfg_->rpo_blocks[b_sw].addr_vec_targets.push_back(targets[0]);  // Duplicate target entry.
      }
      cfg_->rpo_blocks[b_sw].successors = targets;
      cfg_->rpo_blocks[b_sw].has_trailing_barrier = true;
    } else {
      EmitReturnTail(b0);
    }

    if (mode == 1 || mode == 2) {
      out_->has_unreachable_addr_vec = true;
      const size_t b_dead_sw = AddBlock();
      const size_t b_dc0 = AddBlock(/*has_label=*/true);
      const size_t b_dc1 = AddBlock(/*has_label=*/true);
      EmitAluOps(b_dead_sw, 1);
      const int dead_tbl_lbl = AllocLabelNum();
      cfg_->rpo_blocks[b_dead_sw].AddPatternOnly(absl::StrFormat(
          "(parallel[ (set (pc) (reg:SI %d)) (use (label_ref L%d)) ] )", kAuxReg, dead_tbl_lbl));
      cfg_->rpo_blocks[b_dead_sw].addr_vec_targets = {b_dc0, b_dc1};
      cfg_->rpo_blocks[b_dead_sw].successors = {b_dc0, b_dc1};
      cfg_->rpo_blocks[b_dead_sw].has_trailing_barrier = true;

      EmitAluOps(b_dc0, 1);
      EmitReturnTail(b_dc0);
      EmitAluOps(b_dc1, 1);
      EmitReturnTail(b_dc1);
    }
  }

  void BuildRegLabelProtectedAndComputedJumpReg() {
    out_->has_reg_label_protected = true;
    const size_t b0 = AddBlock();
    const size_t b1 = AddBlock(/*has_label=*/false);  // Targeted ONLY via `REG_LABEL L0`!
    EmitPrologueInits(b0);
    const int lbl_reg = AllocPseudo();
    // `B0` is unlabeled -> `L0` resolves to `B1` via `gcc_context.cc:3137` (`0 + 1`).
    cfg_->rpo_blocks[b0].AddPatternOnly(
        absl::StrFormat("(set (reg:SI %d) (label_ref:SI L0)) "
                        "(expr_list:REG_LABEL (code_label L0) (nil))",
                        lbl_reg));

    const int sub_mode = PickRange(0, 2);
    if (sub_mode == 0) {
      // Reachable computed indirect jump via `REG`.
      out_->has_computed_jump_reg = true;
      cfg_->rpo_blocks[b0].AddPatternOnly(absl::StrFormat("(set (pc) (reg:SI %d))", lbl_reg));
      cfg_->rpo_blocks[b0].has_trailing_barrier = true;
    } else {
      // `B0` returns; `B1` has NO control-flow predecessor and stays live strictly via `REG_LABEL`.
      EmitReturnTail(b0);
    }

    EmitAluOps(b1, PickRange(1, 2));
    if ((NextU64() & 1U) == 0U) {
      const size_t b_succ = AddBlock(/*has_label=*/false);
      cfg_->rpo_blocks[b1].successors = {b_succ};
      EmitAluOps(b_succ, 1);
      EmitReturnTail(b_succ);
    } else {
      EmitReturnTail(b1);
    }

    if (sub_mode == 1) {
      // Unreachable computed indirect jump (`flow.c:535-574` pre-loop `mark_label_ref`).
      out_->has_computed_jump_reg = true;
      const size_t b_unreach_cj = AddBlock();
      cfg_->rpo_blocks[b_unreach_cj].AddPatternOnly(
          absl::StrFormat("(set (pc) (reg:SI %d))", lbl_reg));
      cfg_->rpo_blocks[b_unreach_cj].has_trailing_barrier = true;
    } else {
      // Truly unreachable decoy block that must be pruned while `B1` survives.
      const size_t b_decoy = AddBlock();
      EmitAluOps(b_decoy, 1);
      EmitReturnTail(b_decoy);
    }
  }

  void BuildComputedJumpMemVsConstPool() {
    out_->has_synthetic_mem_jump = true;
    out_->has_reg_label_protected = true;
    const bool is_const_pool = (NextU64() & 1U) == 0U;
    const bool jump_unreachable = (NextU64() & 1U) == 0U;

    if (is_const_pool) {
      out_->has_computed_jump_mem_cp = true;
      out_->expected_b1_drops_in = true;
      Stage0ConstantPoolEntry cp;
      cp.label_name = ".LC0";
      cp.section_name = ".rdata";
      cp.byte_size = 4;
      cp.words = {0x12345678u};
      cfg_->sideband.constant_pool.push_back(std::move(cp));
    } else {
      out_->has_computed_jump_mem_non_cp = true;
      out_->expected_b1_drops_in = false;
    }

    const size_t b0 = AddBlock();
    const size_t b1 = AddBlock(/*has_label=*/false);
    EmitPrologueInits(b0);
    const int lbl_reg = AllocPseudo();
    cfg_->rpo_blocks[b0].AddPatternOnly(
        absl::StrFormat("(set (reg:SI %d) (label_ref:SI L0)) "
                        "(expr_list:REG_LABEL (code_label L0) (nil))",
                        lbl_reg));

    const std::string jump_pat = is_const_pool
                                     ? "(set (pc) (mem:SI (symbol_ref/u:SI (\".LC0\"))))"
                                     : absl::StrFormat("(set (pc) (mem:SI (reg:SI %d)))", lbl_reg);
    if (!jump_unreachable) {
      cfg_->rpo_blocks[b0].AddPatternOnly(jump_pat);
      cfg_->rpo_blocks[b0].has_trailing_barrier = true;
    } else {
      EmitReturnTail(b0);
    }

    EmitAluOps(b1, PickRange(1, 2));
    EmitReturnTail(b1);

    if (jump_unreachable) {
      const size_t b_dead_j = AddBlock();
      cfg_->rpo_blocks[b_dead_j].AddPatternOnly(jump_pat);
      cfg_->rpo_blocks[b_dead_j].has_trailing_barrier = true;
    }
    if ((NextU64() & 1U) == 0U) {
      const size_t b_dead_extra = AddBlock();
      EmitAluOps(b_dead_extra, 1);
      EmitReturnTail(b_dead_extra);
    }
  }

  void BuildRedundantSimplejumpBridge() {
    const int variant = PickRange(0, 2);
    if (variant == 0) {
      // Single bridge: `B0` (ALU + `simplejump`) jumps over `1..3` dead blocks to `B_join`.
      const size_t b0 = AddBlock();
      EmitPrologueInits(b0);
      EmitAluOps(b0, PickRange(1, 2));
      const int n_dead = PickRange(1, 3);
      for (int i = 0; i < n_dead; ++i) {
        const size_t bd = AddBlock();
        EmitAluOps(bd, 1);
        cfg_->rpo_blocks[bd].has_trailing_barrier = true;
      }
      // Optional consecutive barrier via empty unlabeled block right after last dead block.
      if ((NextU64() & 1U) == 0U) {
        const size_t b_bar = AddBlock();
        cfg_->rpo_blocks[b_bar].has_trailing_barrier = true;
      }
      const size_t b_join = AddBlock(/*has_label=*/true);
      EmitSimpleJump(b0, b_join, AllocLabelNum());
      EmitAluOps(b_join, 1);
      EmitReturnTail(b_join);
    } else if (variant == 1) {
      // Jump-only labeled bridge block `B1` coalescing into `B_join` after deleting `B2`.
      const size_t b0 = AddBlock();
      const size_t b1 = AddBlock(/*has_label=*/true);
      const size_t b2 = AddBlock();
      const size_t b3 = AddBlock(/*has_label=*/true);
      EmitPrologueInits(b0);
      EmitCondBranch(b0, b3, b1, AllocLabelNum());
      EmitSimpleJump(b1, b3, AllocLabelNum());
      EmitAluOps(b2, 1);
      cfg_->rpo_blocks[b2].has_trailing_barrier = true;
      EmitAluOps(b3, 1);
      EmitReturnTail(b3);
    } else {
      // Chained double redundant-jump bridge separated by two dead regions (one a dead cycle!).
      out_->has_unreachable_cycle = true;
      const size_t b0 = AddBlock();
      const size_t b_dead1 = AddBlock();
      const size_t b_mid = AddBlock(/*has_label=*/true);
      const size_t b_cyc_a = AddBlock(/*has_label=*/true);
      const size_t b_cyc_b = AddBlock();
      const size_t b_end = AddBlock(/*has_label=*/true);
      EmitPrologueInits(b0);
      EmitAluOps(b0, 1);
      EmitSimpleJump(b0, b_mid, AllocLabelNum());
      EmitAluOps(b_dead1, 1);
      cfg_->rpo_blocks[b_dead1].has_trailing_barrier = true;
      EmitAluOps(b_mid, 1);
      EmitSimpleJump(b_mid, b_end, AllocLabelNum());
      EmitAluOps(b_cyc_a, 1);
      cfg_->rpo_blocks[b_cyc_a].successors = {b_cyc_b};
      EmitAluOps(b_cyc_b, 1);
      EmitSimpleJump(b_cyc_b, b_cyc_a, AllocLabelNum());
      EmitAluOps(b_end, 1);
      EmitReturnTail(b_end);
    }
  }

  void BuildDirectSimplejumpToNextAndBarriers() {
    out_->has_direct_simplejump_to_next = true;
    const size_t b0 = AddBlock();
    const size_t b1 = AddBlock(/*has_label=*/true);
    const size_t b2 = AddBlock(/*has_label=*/true);
    EmitPrologueInits(b0);
    EmitAluOps(b0, 1);
    // Direct `simplejump` `B0 -> B1` with NO intervening unreachable block: MUST survive!
    EmitSimpleJump(b0, b1, AllocLabelNum());

    EmitAluOps(b1, 1);
    if ((NextU64() & 1U) == 0U) {
      // Second direct `simplejump` `B1 -> B2`.
      EmitSimpleJump(b1, b2, AllocLabelNum());
    } else {
      EmitCondBranch(b1, b2, b2, AllocLabelNum());
    }
    EmitAluOps(b2, 1);
    EmitReturnTail(b2);

    // Optional trailing consecutive `BARRIER` + unreachable block AFTER `B2` (not between B0..B2).
    if ((NextU64() & 1U) == 0U) {
      const size_t b_bar = AddBlock();
      cfg_->rpo_blocks[b_bar].has_trailing_barrier = true;
      const size_t b_dead = AddBlock();
      EmitAluOps(b_dead, 1);
      EmitReturnTail(b_dead);
    }
  }

  void BuildNestedLoopNotesLiveAndDead() {
    out_->has_loop_notes_in_dead_block = true;
    const size_t b0 = AddBlock();
    const size_t b_outer = AddBlock(/*has_label=*/true);
    const size_t b_inner = AddBlock(/*has_label=*/true);
    const size_t b_outer_latch = AddBlock(/*has_label=*/true);
    const size_t b_exit = AddBlock(/*has_label=*/true);
    EmitPrologueInits(b0);
    cfg_->rpo_blocks[b0].AddLoopNote(RtlLoopNoteKind::kLoopBeg);
    cfg_->rpo_blocks[b0].successors = {b_outer};

    EmitAluOps(b_outer, 1);
    cfg_->rpo_blocks[b_outer].AddLoopNote(RtlLoopNoteKind::kLoopBeg);
    cfg_->rpo_blocks[b_outer].successors = {b_inner};

    EmitAluOps(b_inner, 1);
    cfg_->rpo_blocks[b_inner].AddLoopNote(RtlLoopNoteKind::kLoopCont);
    cfg_->rpo_blocks[b_inner].AddPatternOnly(absl::StrFormat(
        "(set (reg:SI %d) (plus:SI (reg:SI %d) (const_int -1)))", kAuxReg, kAuxReg));
    EmitCondBranch(b_inner, b_inner, b_outer_latch, AllocLabelNum());

    cfg_->rpo_blocks[b_outer_latch].AddLoopNote(RtlLoopNoteKind::kLoopEnd);
    cfg_->rpo_blocks[b_outer_latch].AddLoopNote(RtlLoopNoteKind::kLoopVtop);
    EmitAluOps(b_outer_latch, 1);
    cfg_->rpo_blocks[b_outer_latch].AddLoopNote(RtlLoopNoteKind::kLoopEnd);
    EmitCondBranch(b_outer_latch, b_outer, b_exit, AllocLabelNum());

    EmitAluOps(b_exit, 1);
    EmitReturnTail(b_exit);

    // Unreachable block(s) carrying balanced nested `NOTE_INSN_LOOP_*` notes (`flow.c:663-666`).
    const size_t b_dead1 = AddBlock();
    cfg_->rpo_blocks[b_dead1].AddLoopNote(RtlLoopNoteKind::kLoopBeg);
    EmitAluOps(b_dead1, 1);
    if ((NextU64() & 1U) == 0U) {
      cfg_->rpo_blocks[b_dead1].AddLoopNote(RtlLoopNoteKind::kLoopCont);
      cfg_->rpo_blocks[b_dead1].AddLoopNote(RtlLoopNoteKind::kLoopEnd);
      cfg_->rpo_blocks[b_dead1].has_trailing_barrier = true;
    } else {
      const size_t b_dead2 = AddBlock();
      cfg_->rpo_blocks[b_dead1].successors = {b_dead2};
      cfg_->rpo_blocks[b_dead2].AddLoopNote(RtlLoopNoteKind::kLoopBeg);
      EmitAluOps(b_dead2, 1);
      cfg_->rpo_blocks[b_dead2].AddLoopNote(RtlLoopNoteKind::kLoopEnd);
      cfg_->rpo_blocks[b_dead2].AddLoopNote(RtlLoopNoteKind::kLoopEnd);
      EmitReturnTail(b_dead2);
    }
  }

  void BuildLabelDeficitAmbiguousChoices() {
    const int sub_kind = PickRange(0, 2);
    if (sub_kind == 0) {
      // Single-segment ambiguity (`eligible.size() == 2 or 3`, `deficit == 1` or `2`):
      // `B0` cond-jumps to `B_join`, with `1..2` fallthrough blocks before `B_join`
      // carrying unreferenced `has_label = true`.
      const bool three_cand = (NextU64() & 1U) == 0U;
      const size_t b0 = AddBlock();
      const size_t b1 = AddBlock(/*has_label=*/true);  // Unreferenced `CODE_LABEL`!
      size_t b_join = 0;
      EmitPrologueInits(b0);
      if (three_cand) {
        const size_t b2 = AddBlock(/*has_label=*/(NextU64() & 1U) == 0U);
        b_join = AddBlock(/*has_label=*/true);
        EmitCondBranch(b0, b_join, b1, AllocLabelNum());
        EmitCondBranch(b1, b_join, b2, AllocLabelNum());
        EmitAluOps(b2, 1);
        EmitReturnTail(b2);
      } else {
        b_join = AddBlock(/*has_label=*/true);
        EmitCondBranch(b0, b_join, b1, AllocLabelNum());
        EmitAluOps(b1, 1);
        EmitReturnTail(b1);
      }
      EmitAluOps(b_join, 1);
      EmitReturnTail(b_join);
    } else if (sub_kind == 1) {
      // Two independent ambiguous segments in one CFG (`2 x 2 = 4` combined assignments!).
      const size_t b0 = AddBlock();
      const size_t b1 = AddBlock(/*has_label=*/true);  // Unreferenced label in seg 1.
      const size_t b2 = AddBlock(/*has_label=*/true);  // Anchor 1.
      const size_t b3 = AddBlock();
      const size_t b4 = AddBlock(/*has_label=*/true);  // Unreferenced label in seg 2.
      const size_t b5 = AddBlock(/*has_label=*/true);  // Anchor 2.
      EmitPrologueInits(b0);
      EmitCondBranch(b0, b2, b1, AllocLabelNum());
      EmitAluOps(b1, 1);
      EmitReturnTail(b1);
      EmitCondBranch(b2, b5, b3, AllocLabelNum());
      EmitCondBranch(b3, b5, b4, AllocLabelNum());
      EmitAluOps(b4, 1);
      EmitReturnTail(b4);
      EmitAluOps(b5, 1);
      EmitReturnTail(b5);
    } else {
      // Ambiguous segment ending at `AnchorSlot::kTableJumpAfterBlock`!
      out_->has_reachable_addr_vec = true;
      const size_t b0 = AddBlock();
      const size_t b1 = AddBlock(/*has_label=*/true);  // Unreferenced label before B1 tablejump!
      const size_t b2 = AddBlock(/*has_label=*/true);
      const size_t b3 = AddBlock(/*has_label=*/true);
      EmitPrologueInits(b0);
      EmitCondBranch(b0, b2, b1, AllocLabelNum());
      const int tbl_lbl = AllocLabelNum();
      cfg_->rpo_blocks[b1].AddPatternOnly(absl::StrFormat(
          "(parallel[ (set (pc) (reg:SI %d)) (use (label_ref L%d)) ] )", kAuxReg, tbl_lbl));
      cfg_->rpo_blocks[b1].addr_vec_targets = {b2, b3};
      cfg_->rpo_blocks[b1].successors = {b2, b3};
      cfg_->rpo_blocks[b1].has_trailing_barrier = true;
      EmitAluOps(b2, 1);
      EmitReturnTail(b2);
      EmitAluOps(b3, 1);
      EmitReturnTail(b3);
    }
  }

  void BuildCombinedComplexFbbStress() {
    out_->has_reachable_addr_vec = true;
    out_->has_unreachable_cycle = true;
    out_->has_loop_notes_in_dead_block = true;
    // B0: cond branch to B2 (`L_a`), fallthrough to B1 (unreferenced `CODE_LABEL` -> ChoicePoint!).
    const size_t b0 = AddBlock();
    const size_t b1 = AddBlock(/*has_label=*/true);
    const size_t b2 = AddBlock(/*has_label=*/true);  // Tablejump block.
    const size_t b_c0 = AddBlock(/*has_label=*/true);
    const size_t b_dead_bridge = AddBlock();
    const size_t b_c1 = AddBlock(/*has_label=*/true);
    const size_t b_join = AddBlock(/*has_label=*/true);
    const size_t b_cyc0 = AddBlock(/*has_label=*/true);
    const size_t b_cyc1 = AddBlock();

    EmitPrologueInits(b0);
    EmitCondBranch(b0, b2, b1, AllocLabelNum());

    EmitAluOps(b1, 1);
    EmitReturnTail(b1);

    const int tbl_lbl = AllocLabelNum();
    cfg_->rpo_blocks[b2].AddPatternOnly(absl::StrFormat(
        "(parallel[ (set (pc) (reg:SI %d)) (use (label_ref L%d)) ] )", kAuxReg, tbl_lbl));
    cfg_->rpo_blocks[b2].addr_vec_targets = {b_c0, b_c1, b_c0};
    cfg_->rpo_blocks[b2].successors = {b_c0, b_c1};
    cfg_->rpo_blocks[b2].has_trailing_barrier = true;

    // `b_c0` bridges over `b_dead_bridge` via redundant `simplejump` to `b_c1`!
    EmitAluOps(b_c0, 1);
    EmitSimpleJump(b_c0, b_c1, AllocLabelNum());

    // `b_dead_bridge` carries balanced loop notes that survive pruning!
    cfg_->rpo_blocks[b_dead_bridge].AddLoopNote(RtlLoopNoteKind::kLoopBeg);
    EmitAluOps(b_dead_bridge, 1);
    cfg_->rpo_blocks[b_dead_bridge].AddLoopNote(RtlLoopNoteKind::kLoopEnd);
    cfg_->rpo_blocks[b_dead_bridge].has_trailing_barrier = true;

    // `b_c1` uses direct `simplejump` to `b_join` (NO dead block between -> MUST survive!).
    out_->has_direct_simplejump_to_next = true;
    EmitAluOps(b_c1, 1);
    EmitSimpleJump(b_c1, b_join, AllocLabelNum());

    EmitAluOps(b_join, 1);
    EmitReturnTail(b_join);

    // Trailing unreachable 2-block cycle (`b_cyc0 -> b_cyc1 -> b_cyc0`).
    EmitAluOps(b_cyc0, 1);
    cfg_->rpo_blocks[b_cyc0].successors = {b_cyc1};
    EmitAluOps(b_cyc1, 1);
    EmitSimpleJump(b_cyc1, b_cyc0, AllocLabelNum());
  }

 private:
  std::mt19937_64* rng_;
  GeneratedFbbFuzzCase* out_;
  RtlControlFlowGraph* cfg_;
  int next_reg_ = 76;
  int next_lbl_ = 0;
};

GeneratedFbbFuzzCase GenerateProceduralSeed(int seed) {
  const auto& profiles = GetFuzzCompilerProfiles();
  GeneratedFbbFuzzCase out;
  out.seed = seed;
  out.is_corpus_mutated = false;
  out.profile_idx = static_cast<size_t>(seed) % profiles.size();
  out.profile_label = std::string(profiles[out.profile_idx].label);
  out.profile = profiles[out.profile_idx].profile;
  // `gcd(9, 10) == 1`, so every `(profile, scenario)` pair is visited uniformly!
  out.scenario = static_cast<FbbScenarioKind>(seed % kNumFbbScenarios);
  out.source_label = absl::StrFormat("proc_%s_%s", out.profile_label, ScenarioName(out.scenario));

  std::mt19937_64 rng(kFbbFuzzSalt + static_cast<uint64_t>(seed));
  ProceduralFbbCfgBuilder bld(&rng, &out);
  switch (out.scenario) {
    case FbbScenarioKind::kUnreachableLinearChain:
      bld.BuildUnreachableLinearChain();
      break;
    case FbbScenarioKind::kUnreachableMultiBlockCycle:
      bld.BuildUnreachableMultiBlockCycle();
      break;
    case FbbScenarioKind::kReachableAndUnreachableAddrVecSwitch:
      bld.BuildReachableAndUnreachableAddrVecSwitch();
      break;
    case FbbScenarioKind::kRegLabelProtectedAndComputedJumpReg:
      bld.BuildRegLabelProtectedAndComputedJumpReg();
      break;
    case FbbScenarioKind::kComputedJumpMemVsConstPool:
      bld.BuildComputedJumpMemVsConstPool();
      break;
    case FbbScenarioKind::kRedundantSimplejumpBridge:
      bld.BuildRedundantSimplejumpBridge();
      break;
    case FbbScenarioKind::kDirectSimplejumpToNextAndBarriers:
      bld.BuildDirectSimplejumpToNextAndBarriers();
      break;
    case FbbScenarioKind::kNestedLoopNotesLiveAndDead:
      bld.BuildNestedLoopNotesLiveAndDead();
      break;
    case FbbScenarioKind::kLabelDeficitAmbiguousChoices:
      bld.BuildLabelDeficitAmbiguousChoices();
      break;
    case FbbScenarioKind::kCombinedComplexFbbStress:
      bld.BuildCombinedComplexFbbStress();
      break;
  }
  bld.Finalize();
  return out;
}

// =============================================================================
// 4. Stratified `.04.cse2` Corpus-Mutated Generator (Seeds 600..999 — 40%)
// =============================================================================

void InsertBlocksAtAndShiftEdges(RtlControlFlowGraph* cfg, size_t insert_pos,
                                 std::vector<RtlBasicBlock> new_blocks) {
  const size_t shift = new_blocks.size();
  for (RtlBasicBlock& blk : cfg->rpo_blocks) {
    for (size_t& s : blk.successors) {
      if (s >= insert_pos) {
        s += shift;
      }
    }
    for (size_t& t : blk.addr_vec_targets) {
      if (t >= insert_pos) {
        t += shift;
      }
    }
  }
  cfg->rpo_blocks.insert(cfg->rpo_blocks.begin() + static_cast<std::ptrdiff_t>(insert_pos),
                         std::make_move_iterator(new_blocks.begin()),
                         std::make_move_iterator(new_blocks.end()));
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    cfg->rpo_blocks[b].id = static_cast<uint32_t>(b);
  }
}

void ApplyCorpusPreFbbMutations(RtlControlFlowGraph* cfg, std::mt19937_64* rng,
                                GeneratedFbbFuzzCase* out) {
  if (((*rng)() % 4) != 0) {
    ApplyPseudoAlphaRename(cfg, rng);
  }
  int next_p = NextFreshPseudo(*cfg);
  int fresh_lbl = 8000;
  const bool has_non_jump_lbl = HasNonJumpLabelRefOrCodeLabel(*cfg);

  // Mutation 1: Inject unreachable blocks or an unreachable cycle at the tail (always index-safe).
  const int tail_mut = static_cast<int>((*rng)() % 3);
  if (tail_mut == 0 || tail_mut == 1) {
    if (!BlockEndsWithUncondOrBarrier(cfg->rpo_blocks.back())) {
      cfg->rpo_blocks.back().has_trailing_barrier = true;
    }
    if (tail_mut == 0) {
      // Unreachable linear chain of 1..2 blocks (optionally with balanced loop notes!).
      const int n_dead = 1 + static_cast<int>((*rng)() % 2);
      for (int i = 0; i < n_dead; ++i) {
        RtlBasicBlock dead;
        dead.id = static_cast<uint32_t>(cfg->rpo_blocks.size());
        if (i == 0 && ((*rng)() & 1U) == 0U) {
          dead.AddLoopNote(RtlLoopNoteKind::kLoopBeg);
          out->has_loop_notes_in_dead_block = true;
        }
        const int p = next_p++;
        dead.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (const_int %d))", p,
                                            10 + static_cast<int>((*rng)() % 50)));
        if (i == 0 && out->has_loop_notes_in_dead_block) {
          dead.AddLoopNote(RtlLoopNoteKind::kLoopEnd);
        }
        dead.has_trailing_barrier = true;
        cfg->rpo_blocks.push_back(std::move(dead));
      }
    } else {
      // Unreachable 2-block cycle (`B_a -> B_b -> B_a`).
      out->has_unreachable_cycle = true;
      const size_t ba = cfg->rpo_blocks.size();
      const size_t bb = ba + 1;
      const int p1 = next_p++;
      const int p2 = next_p++;
      const int cyc_lbl = fresh_lbl++;

      RtlBasicBlock blk_a;
      blk_a.id = static_cast<uint32_t>(ba);
      blk_a.has_label = true;
      blk_a.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (const_int 71))", p1));
      blk_a.successors = {bb};

      RtlBasicBlock blk_b;
      blk_b.id = static_cast<uint32_t>(bb);
      blk_b.AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (const_int 1)))", p2, p1));
      blk_b.AddPatternOnly(absl::StrFormat("(set (pc) (label_ref L%d))", cyc_lbl));
      blk_b.successors = {ba};
      blk_b.has_trailing_barrier = true;

      cfg->rpo_blocks.push_back(std::move(blk_a));
      cfg->rpo_blocks.push_back(std::move(blk_b));
    }
  }

  // Mutation 2: When no non-jump `label_ref`/`code_label` exists, inject a redundant
  // `simplejump` bridge at an existing fallthrough edge `b -> b + 1`.
  if (!has_non_jump_lbl && ((*rng)() % 2) == 0) {
    std::vector<size_t> fall_sites;
    for (size_t b = 0; b + 1 < cfg->rpo_blocks.size(); ++b) {
      const RtlBasicBlock& blk = cfg->rpo_blocks[b];
      if (blk.successors.size() != 1 || blk.successors[0] != b + 1 || blk.has_trailing_barrier ||
          blk.instructions.empty() || !blk.addr_vec_targets.empty()) {
        continue;
      }
      if (ParseRtlLoopNoteKind(blk.instructions.back()).has_value()) {
        continue;
      }
      auto pn = ParsePatternAndNotes(blk.instructions.back());
      if (!pn.ok() || IsJumpOrReturnExpr(pn->pattern)) {
        continue;
      }
      fall_sites.push_back(b);
    }
    if (!fall_sites.empty()) {
      const size_t b = fall_sites[static_cast<size_t>((*rng)() % fall_sites.size())];
      const int bridge_lbl = fresh_lbl++;
      const int p_dead = next_p++;
      RtlBasicBlock dead;
      dead.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (const_int 919))", p_dead));
      dead.has_trailing_barrier = true;

      // Insert unreachable block between `b` and `b + 1`, then rewrite `b`'s fallthrough
      // into an explicit `simplejump` over the inserted dead block!
      InsertBlocksAtAndShiftEdges(cfg, b + 1, {std::move(dead)});
      const size_t target_b = b + 2;
      cfg->rpo_blocks[b].AddPatternOnly(absl::StrFormat("(set (pc) (label_ref L%d))", bridge_lbl));
      cfg->rpo_blocks[b].successors = {target_b};
      cfg->rpo_blocks[b].has_trailing_barrier = true;
      cfg->rpo_blocks[target_b].has_label = true;
    }
  }

  // Mutation 3: Inject an unreferenced `CODE_LABEL` on an eligible unlabeled reachable block
  // (avoiding consecutive empty-label coalescing and non-jump `REG_LABEL` index shifts).
  if (!has_non_jump_lbl && ((*rng)() % 2) == 0) {
    absl::btree_set<size_t> already_targeted;
    for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
      const RtlBasicBlock& blk = cfg->rpo_blocks[b];
      if (blk.has_label) {
        already_targeted.insert(b);
      }
      const bool ends_uncond = BlockEndsWithUncondOrBarrier(blk);
      for (size_t s : blk.successors) {
        if (s != b + 1 || ends_uncond) {
          already_targeted.insert(s);
        }
      }
      for (size_t t : blk.addr_vec_targets) {
        already_targeted.insert(t);
      }
    }
    std::vector<size_t> label_cands;
    for (size_t u = 0; u < cfg->rpo_blocks.size(); ++u) {
      if (already_targeted.contains(u) || cfg->rpo_blocks[u].instructions.empty()) {
        continue;
      }
      if (u > 0 && cfg->rpo_blocks[u - 1].instructions.empty() &&
          !BlockEndsWithUncondOrBarrier(cfg->rpo_blocks[u - 1])) {
        continue;
      }
      label_cands.push_back(u);
    }
    if (!label_cands.empty()) {
      const size_t pick = label_cands[static_cast<size_t>((*rng)() % label_cands.size())];
      cfg->rpo_blocks[pick].has_label = true;
    }
  }

  // Mutation 4: Inject balanced `NOTE_INSN_LOOP_BEG` / `NOTE_INSN_LOOP_END` into a live block.
  if (((*rng)() % 3) == 0) {
    for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
      RtlBasicBlock& blk = cfg->rpo_blocks[b];
      if (blk.instructions.empty() || ParseRtlLoopNoteKind(blk.instructions[0]).has_value()) {
        continue;
      }
      auto pn = ParsePatternAndNotes(blk.instructions[0]);
      if (pn.ok() && !IsJumpOrReturnExpr(pn->pattern)) {
        const int p_tmp = next_p++;
        InsertInsnsAt(&blk, 0,
                      {MakeRtlInsn("(note NOTE_INSN_LOOP_BEG)"),
                       MakeRtlInsn(absl::StrFormat("(set (reg:SI %d) (const_int 17))", p_tmp)),
                       MakeRtlInsn("(note NOTE_INSN_LOOP_END)")});
        break;
      }
    }
  }

  cfg->sideband.max_regno = std::max(cfg->sideband.max_regno, next_p);
}

GeneratedFbbFuzzCase GenerateCorpusMutatedSeed(int seed, GccContext* ctx, FunctionHooks* hooks) {
  static const auto* const k_indices =
      new std::vector<size_t>(GetStratifiedCorpusCaseIndices(kNumCorpusSeeds));
  const auto& all_cases = GetSharedRoundTripTestCases();
  const auto& profiles = GetFuzzCompilerProfiles();

  const size_t corpus_slot = static_cast<size_t>(seed - kNumProceduralSeeds);
  const RoundTripTestCase& tc = all_cases[(*k_indices)[corpus_slot]];
  const absl::StatusOr<const FunctionCompilationTrace*> cached =
      gcc_harness::GetCachedSharedCorpusTrace(tc.test_name);
  EXPECT_TRUE(cached.ok()) << tc.test_name << ": " << cached.status();

  const SubfunctionBoundarySnapshot* fbb_snap = nullptr;
  for (const SubfunctionBoundarySnapshot& snap : (*cached)->subfunction_snapshots) {
    if (snap.subfunction_id == SubfunctionId::kFindBasicBlocks) {
      fbb_snap = &snap;
      break;
    }
  }
  EXPECT_NE(fbb_snap, nullptr) << tc.test_name;

  GeneratedFbbFuzzCase out;
  out.seed = seed;
  out.is_corpus_mutated = true;
  out.profile_idx = static_cast<size_t>(seed) % profiles.size();
  out.profile_label = std::string(profiles[out.profile_idx].label);
  out.profile = profiles[out.profile_idx].profile;
  out.source_label = absl::StrCat("corpus_", tc.test_name);
  out.pre_cfg = fbb_snap->pre_state;
  out.pre_cfg.pass = RtlPassKind::kCse2;

  std::mt19937_64 rng(kFbbFuzzSalt + static_cast<uint64_t>(seed));
  ApplyCorpusPreFbbMutations(&out.pre_cfg, &rng, &out);

  // Preserve `recog` compatibility when a swept ISA/opt flag rejects a corpus instruction
  // (e.g., `-mips2` corpus instruction tested under `-mips1`).
  if (ctx != nullptr && hooks != nullptr) {
    std::string recog_err;
    if (!ValidateCfgRecogValid(out.pre_cfg, out.profile, ctx, hooks, &recog_err)) {
      CompilationProfile compat = (*cached)->stage0_input.profile;
      compat.optimize_level = out.profile.optimize_level;
      compat.c_flags.push_back(absl::StrCat("-O", out.profile.optimize_level));
      for (const std::string& f : out.profile.c_flags) {
        if (f == "-fno-omit-frame-pointer") {
          compat.c_flags.push_back(f);
        }
      }
      if (ValidateCfgRecogValid(out.pre_cfg, compat, ctx, hooks, &recog_err)) {
        out.profile = std::move(compat);
      } else {
        out.profile = (*cached)->stage0_input.profile;
      }
    }
  }
  return out;
}

GeneratedFbbFuzzCase GenerateFbbFuzzInput(int seed, GccContext* ctx = nullptr,
                                          FunctionHooks* hooks = nullptr) {
  if (seed < kNumProceduralSeeds) {
    return GenerateProceduralSeed(seed);
  }
  return GenerateCorpusMutatedSeed(seed, ctx, hooks);
}

// =============================================================================
// 5. Negative Out-of-Image Mutation Check (`-O1+` Unreachable Block / Cycle)
// =============================================================================

struct NegativeOutOfImageStats {
  bool rejected_unreachable_block = false;
  bool rejected_interior_unreachable_block = false;
  bool rejected_unreachable_cycle = false;
};

size_t NextUnusedCanonicalLabelIndex(const RtlControlFlowGraph& cfg) {
  const size_t n = cfg.rpo_blocks.size();
  std::vector<bool> needs(n, false);
  size_t tbl_count = 0;
  size_t next_from_tokens = 0;
  auto bump_from_expr = [&](const RtlExpr& expr) {
    expr.Visit([&](const RtlExpr& node) {
      std::string_view tok;
      if (node.op == RtlOp::kLabelRef && !node.str_val.empty()) {
        tok = node.str_val;
      } else if (node.op == RtlOp::kCodeLabel && !node.generic_items.empty() &&
                 node.generic_items[0].kind == RtlExpr::GenericItem::Kind::kBareAtom) {
        tok = node.generic_items[0].text;
      }
      if (tok.size() >= 2 && tok[0] == 'L') {
        size_t idx = 0;
        if (absl::SimpleAtoi(tok.substr(1), &idx)) {
          next_from_tokens = std::max(next_from_tokens, idx + 1);
        }
      }
    });
  };
  for (size_t b = 0; b < n; ++b) {
    const RtlBasicBlock& blk = cfg.rpo_blocks[b];
    if (blk.has_label || blk.has_unreachable_entry_label) {
      needs[b] = true;
    }
    if (!blk.addr_vec_targets.empty()) {
      ++tbl_count;
      for (size_t t : blk.addr_vec_targets) {
        if (t < n) needs[t] = true;
      }
    }
    const bool ends_uncond = BlockEndsWithUncondOrBarrier(blk);
    for (size_t s : blk.successors) {
      if (s < n && (s != b + 1 || ends_uncond)) {
        needs[s] = true;
      }
    }
    for (const std::string& insn : blk.instructions) {
      if (ParseRtlLoopNoteKind(insn).has_value()) {
        continue;
      }
      auto pn = ParsePatternAndNotes(insn);
      if (!pn.ok()) {
        continue;
      }
      bump_from_expr(pn->pattern);
      for (const RtlRegNote& note : pn->reg_notes) {
        bump_from_expr(note.datum);
      }
    }
  }
  size_t total = tbl_count;
  for (bool v : needs) {
    if (v) ++total;
  }
  return std::max(total, next_from_tokens);
}

std::string RunNegativeOutOfImageCheck(const RtlControlFlowGraph& live_post,
                                       const CompilationProfile& profile, bool inject_cycle,
                                       bool prefer_interior, NegativeOutOfImageStats* stats) {
  if (profile.optimize_level <= 0 || live_post.rpo_blocks.empty()) {
    return "";
  }
  RtlControlFlowGraph bad = live_post;
  size_t expected_bad_block = bad.rpo_blocks.size();
  bool is_interior = false;
  const int fresh_p = NextFreshPseudo(bad);
  bad.sideband.max_regno = std::max(bad.sideband.max_regno, fresh_p + 2);

  if (!inject_cycle) {
    // When requested and index-safe, inject an unlabeled unreachable block strictly INSIDE
    // `live_post` after an interior `BARRIER` to verify 1-block blame does NOT blame tail blocks!
    if (prefer_interior && !HasNonJumpLabelRefOrCodeLabel(bad)) {
      for (size_t b = 0; b + 1 < bad.rpo_blocks.size(); ++b) {
        if (BlockEndsWithUncondOrBarrier(bad.rpo_blocks[b]) &&
            bad.rpo_blocks[b].addr_vec_targets.empty()) {
          expected_bad_block = b + 1;
          is_interior = true;
          break;
        }
      }
    }
    RtlBasicBlock dead;
    dead.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (const_int 31337))", fresh_p));
    dead.has_trailing_barrier = true;
    if (is_interior) {
      InsertBlocksAtAndShiftEdges(&bad, expected_bad_block, {std::move(dead)});
    } else {
      if (!BlockEndsWithUncondOrBarrier(bad.rpo_blocks.back())) {
        bad.rpo_blocks.back().has_trailing_barrier = true;
      }
      dead.id = static_cast<uint32_t>(expected_bad_block);
      bad.rpo_blocks.push_back(std::move(dead));
    }
  } else {
    if (!BlockEndsWithUncondOrBarrier(bad.rpo_blocks.back())) {
      bad.rpo_blocks.back().has_trailing_barrier = true;
    }
    const size_t next_lbl = NextUnusedCanonicalLabelIndex(bad);
    RtlBasicBlock cyc_a;
    cyc_a.id = static_cast<uint32_t>(expected_bad_block);
    cyc_a.has_label = true;
    cyc_a.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (const_int 111))", fresh_p));
    cyc_a.successors = {expected_bad_block + 1};

    RtlBasicBlock cyc_b;
    cyc_b.id = static_cast<uint32_t>(expected_bad_block + 1);
    cyc_b.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (const_int 1)))",
                                         fresh_p + 1, fresh_p));
    cyc_b.AddPatternOnly(absl::StrFormat("(set (pc) (label_ref L%zu))", next_lbl));
    cyc_b.successors = {expected_bad_block};
    cyc_b.has_trailing_barrier = true;

    bad.rpo_blocks.push_back(std::move(cyc_a));
    bad.rpo_blocks.push_back(std::move(cyc_b));
  }

  const StageStepOutput step = InvertFindBasicBlocksWithChoices(bad, profile, {});
  if (step.ok) {
    return absl::StrFormat("Out-of-image injected unreachable %s at B%zu was not rejected",
                           inject_cycle ? "cycle" : "block", expected_bad_block);
  }
  if (step.conflict.failing_stage != PipelineStage::kStage8Flow) {
    return "Out-of-image conflict reported wrong PipelineStage";
  }
  if (step.conflict.is_global_conflict) {
    return absl::StrCat("Out-of-image conflict unexpectedly global: ", step.conflict.reason);
  }
  const absl::btree_set<size_t> expected_blame{expected_bad_block};
  if (step.conflict.blamed_blocks != expected_blame) {
    return absl::StrFormat("Out-of-image conflict blamed wrong block(s) (expected {%zu}): %s",
                           expected_bad_block, step.conflict.reason);
  }
  if (inject_cycle) {
    stats->rejected_unreachable_cycle = true;
  } else {
    stats->rejected_unreachable_block = true;
    if (is_interior) {
      stats->rejected_interior_unreachable_block = true;
    }
  }
  return "";
}

// =============================================================================
// 6. Full Per-Seed Differential Oracle & Pre-`find_basic_blocks` Shrinker
// =============================================================================

struct FbbOracleOutcome {
  bool failed = false;
  std::string oracle_name;
  std::string detail;
  int pruned_unreachable_blocks = 0;
  int deleted_redundant_jumps = 0;
  int choice_points = 0;
  int choice_alt_ge1_replayed = 0;
  int multi_choice_combined_replayed = 0;
  bool o0_unreachable_survived = false;
  bool loop_notes_survived_in_deleted = false;
  NegativeOutOfImageStats neg_stats;
};

FbbOracleOutcome EvaluateFbbOracles(const GeneratedFbbFuzzCase& gen, GccContext* ctx,
                                    FunctionHooks* hooks, RightInverseVerifier* verifier,
                                    bool inject_cycle_for_neg, bool prefer_interior_neg) {
  FbbOracleOutcome out;
  const RtlControlFlowGraph& pre_cfg = gen.pre_cfg;
  const CompilationProfile& profile = gen.profile;

  // 1) Forward parity vs live in-process GCC `RunFindBasicBlocks()`.
  const RtlControlFlowGraph live_post = RunLiveGccFindBasicBlocks(ctx, hooks, pre_cfg, profile);
  const absl::StatusOr<FindBasicBlocksPassResult> model_pass =
      flow_model::RunFindBasicBlocksPass(pre_cfg, profile);
  if (!model_pass.ok()) {
    out.failed = true;
    out.oracle_name = "fwd_model_status";
    out.detail = std::string(model_pass.status().message());
    return out;
  }
  const FindBasicBlocksReplayResult fwd_replay =
      flow_model::VerifyFindBasicBlocksReplay(pre_cfg, live_post, profile);
  if (!fwd_replay.exact_rtl_match || !fwd_replay.exact_sideband_match) {
    out.failed = true;
    out.oracle_name = fwd_replay.exact_rtl_match ? "fwd_sideband" : "fwd_rtl";
    out.detail = absl::StrCat(fwd_replay.first_diff_detail, " | ", fwd_replay.sideband_diff_detail);
    return out;
  }

  // Verify `uses_reg_or_mem` (`flow.c:765-792`) `block_drops_in` behavior on MEM jump seeds.
  if (gen.expected_b1_drops_in.has_value() && profile.optimize_level > 0) {
    if (model_pass->block_drops_in.size() < 2 ||
        model_pass->block_drops_in[1] != *gen.expected_b1_drops_in) {
      out.failed = true;
      out.oracle_name = "fwd_computed_mem_drops_in";
      out.detail = absl::StrCat("block_drops_in[1] mismatch for MEM vs constant-pool jump");
      return out;
    }
  }

  out.pruned_unreachable_blocks = static_cast<int>(fwd_replay.pruned_unreachable_blocks.size());
  out.deleted_redundant_jumps = static_cast<int>(fwd_replay.deleted_redundant_jumps.size());
  if (profile.optimize_level <= 0) {
    // Check whether an unreachable block genuinely survived at `-O0` (would be pruned at `-O2`).
    const CompilationProfile o2_probe{.optimize_level = 2, .c_flags = {"-O2"}};
    auto probe = flow_model::RunFindBasicBlocksPass(pre_cfg, o2_probe);
    if (probe.ok() && !probe->pruned_unreachable_blocks.empty()) {
      out.o0_unreachable_survived = true;
    }
  }
  if (profile.optimize_level > 0 && gen.has_loop_notes_in_dead_block &&
      !fwd_replay.pruned_unreachable_blocks.empty()) {
    for (const RtlBasicBlock& blk : live_post.rpo_blocks) {
      if (!blk.LoopNotes().empty()) {
        out.loop_notes_survived_in_deleted = true;
        break;
      }
    }
  }

  // 2) Right-inverse parity: `InvertFindBasicBlocksWithChoices` + identity provenance +
  //    BOTH `VerifySubfunctionBoundaryRightInverse(kFindBasicBlocks)` AND
  //    `VerifyFindBasicBlocksRightInverse` + full 12-field sideband + `addr_vec_targets`.
  const StageStepOutput step0 = InvertFindBasicBlocksWithChoices(live_post, profile, {});
  if (!step0.ok) {
    out.failed = true;
    out.oracle_name = "ri_with_choices_alt0";
    out.detail = step0.conflict.reason;
    return out;
  }
  if (step0.cfg.pass != RtlPassKind::kCse2) {
    out.failed = true;
    out.oracle_name = "ri_pass_kind";
    out.detail = "Expected output pass RtlPassKind::kCse2";
    return out;
  }
  if (step0.output_block_to_input_blocks.size() != live_post.rpo_blocks.size()) {
    out.failed = true;
    out.oracle_name = "ri_provenance_size";
    out.detail = "output_block_to_input_blocks size mismatch";
    return out;
  }
  for (size_t b = 0; b < live_post.rpo_blocks.size(); ++b) {
    if (step0.output_block_to_input_blocks[b] != absl::btree_set<size_t>{b}) {
      out.failed = true;
      out.oracle_name = "ri_provenance_identity";
      out.detail = absl::StrCat("Non-identity provenance at B", b);
      return out;
    }
  }

  SubfunctionBoundarySnapshot fbb_snap;
  fbb_snap.subfunction_id = SubfunctionId::kFindBasicBlocks;
  fbb_snap.optimize_level = profile.optimize_level;
  fbb_snap.c_flags = profile.c_flags;
  fbb_snap.gp_symbol_sizes = profile.gp_symbol_sizes;
  fbb_snap.pre_state = pre_cfg;
  fbb_snap.post_state = live_post;
  const RightInverseResult boundary_res = verifier->VerifySubfunctionBoundaryRightInverse(fbb_snap);
  if (!boundary_res.matches) {
    out.failed = true;
    out.oracle_name = "ri_boundary";
    out.detail = boundary_res.diff_detail;
    return out;
  }

  hooks->ApplyCompilationProfile(profile);
  const RightInverseResult direct_res = verifier->VerifyFindBasicBlocksRightInverse(live_post);
  if (!direct_res.matches) {
    out.failed = true;
    out.oracle_name = "ri_direct";
    out.detail = direct_res.diff_detail;
    return out;
  }

  const RtlControlFlowGraph replayed_alt0 =
      RunLiveGccFindBasicBlocks(ctx, hooks, step0.cfg, profile);
  if (std::string sb_err = CheckFullSidebandAndAddrVecEqual(replayed_alt0, live_post);
      !sb_err.empty()) {
    out.failed = true;
    out.oracle_name = "ri_alt0_sideband";
    out.detail = sb_err;
    return out;
  }

  // 3) Live GCC replay of EVERY exposed `ChoicePoint` alternative + distinct `has_label`
  //    verification + combined multi-segment assignments.
  out.choice_points = static_cast<int>(step0.choice_points.size());
  for (const ChoicePoint& cp : step0.choice_points) {
    if (cp.stage != PipelineStage::kStage8Flow || (cp.choice_id >> 56) != uint64_t{0x8B} ||
        cp.num_alternatives < 2 || cp.scope.block_indices.empty()) {
      out.failed = true;
      out.oracle_name = "choice_metadata";
      out.detail = absl::StrCat("Malformed ChoicePoint metadata: ", cp.debug_label);
      return out;
    }
    absl::btree_set<std::vector<bool>> distinct_sigs;
    for (size_t alt = 0; alt < cp.num_alternatives; ++alt) {
      StageAssignments asgn;
      if (alt > 0) {
        asgn[cp.choice_id] = alt;
      }
      const StageStepOutput step_alt =
          (alt == 0) ? step0 : InvertFindBasicBlocksWithChoices(live_post, profile, asgn);
      if (!step_alt.ok) {
        out.failed = true;
        out.oracle_name = "choice_alt_status";
        out.detail = absl::StrCat(cp.debug_label, " alt=", alt, ": ", step_alt.conflict.reason);
        return out;
      }
      distinct_sigs.insert(ExtractBlockHasLabelSignature(step_alt.cfg));
      if (alt > 0) {
        std::string err =
            VerifyCandidatePreAgainstPost(ctx, hooks, step_alt.cfg, live_post, profile,
                                          absl::StrCat(cp.debug_label, "_alt", alt));
        if (!err.empty()) {
          out.failed = true;
          out.oracle_name = "choice_alt_live_replay";
          out.detail = err;
          return out;
        }
        ++out.choice_alt_ge1_replayed;
      }
    }
    if (distinct_sigs.size() != cp.num_alternatives) {
      out.failed = true;
      out.oracle_name = "choice_distinct_labels";
      out.detail = absl::StrCat(cp.debug_label, " produced duplicate has_label placements");
      return out;
    }
  }

  if (step0.choice_points.size() >= 2) {
    const ChoicePoint& cp0 = step0.choice_points[0];
    const ChoicePoint& cp1 = step0.choice_points[1];
    const size_t lim0 = std::min<size_t>(cp0.num_alternatives, 3);
    const size_t lim1 = std::min<size_t>(cp1.num_alternatives, 3);
    absl::btree_set<std::vector<bool>> combined_sigs;
    for (size_t a0 = 0; a0 < lim0; ++a0) {
      for (size_t a1 = 0; a1 < lim1; ++a1) {
        StageAssignments asgn;
        asgn[cp0.choice_id] = a0;
        asgn[cp1.choice_id] = a1;
        const StageStepOutput step_comb =
            InvertFindBasicBlocksWithChoices(live_post, profile, asgn);
        if (!step_comb.ok) {
          out.failed = true;
          out.oracle_name = "choice_combined_status";
          out.detail = step_comb.conflict.reason;
          return out;
        }
        combined_sigs.insert(ExtractBlockHasLabelSignature(step_comb.cfg));
        if (a0 > 0 && a1 > 0) {
          std::string err =
              VerifyCandidatePreAgainstPost(ctx, hooks, step_comb.cfg, live_post, profile,
                                            absl::StrCat("combined_a", a0, "_b", a1));
          if (!err.empty()) {
            out.failed = true;
            out.oracle_name = "choice_combined_live_replay";
            out.detail = err;
            return out;
          }
          ++out.multi_choice_combined_replayed;
        }
      }
    }
    if (combined_sigs.size() != lim0 * lim1) {
      out.failed = true;
      out.oracle_name = "choice_combined_distinct";
      out.detail = "Combined multi-segment choice assignments did not produce distinct labels";
      return out;
    }
  }

  // 4) Negative out-of-image mutation check at `-O1+` (unreachable block or cycle -> 1-block
  // blame).
  if (std::string neg_err = RunNegativeOutOfImageCheck(live_post, profile, inject_cycle_for_neg,
                                                       prefer_interior_neg, &out.neg_stats);
      !neg_err.empty()) {
    out.failed = true;
    out.oracle_name = "negative_out_of_image";
    out.detail = neg_err;
    return out;
  }

  return out;
}

RtlControlFlowGraph NormalizePreFbbCfg(RtlControlFlowGraph cfg) {
  cfg = flow_model::StripFlowNotesAndSideband(cfg);
  cfg.pass = RtlPassKind::kCse2;
  return cfg;
}

RtlControlFlowGraph ShrinkFailingPreFbbCfg(
    const RtlControlFlowGraph& failing_cfg, const CompilationProfile& profile,
    absl::FunctionRef<bool(const RtlControlFlowGraph&)> still_fails) {
  return NormalizePreFbbCfg(GreedyShrinkRtlCfg(
      failing_cfg, profile, /*reload_completed=*/true,
      [&](const RtlControlFlowGraph& cand) { return still_fails(NormalizePreFbbCfg(cand)); },
      /*max_passes=*/6, /*max_checks=*/96));
}

// =============================================================================
// 7. 1,000-Seed Fixed-Seed Differential Fuzz Test Suite (32 Shards)
// =============================================================================

class InvertFindBasicBlocksFuzzTest : public ::testing::TestWithParam<int> {
 protected:
  static void SetUpTestSuite() {
    ctx = new GccContext();
    hooks = new FunctionHooks(ctx);
    provider = new FuzzFindBasicBlocksProvider();
    verifier = new RightInverseVerifier(ctx, hooks, provider);
  }

  static void TearDownTestSuite() {
    delete verifier;
    delete provider;
    delete hooks;
    delete ctx;
    verifier = nullptr;
    provider = nullptr;
    hooks = nullptr;
    ctx = nullptr;
  }

  static GccContext* ctx;
  static FunctionHooks* hooks;
  static FuzzFindBasicBlocksProvider* provider;
  static RightInverseVerifier* verifier;
};

GccContext* InvertFindBasicBlocksFuzzTest::ctx = nullptr;
FunctionHooks* InvertFindBasicBlocksFuzzTest::hooks = nullptr;
FuzzFindBasicBlocksProvider* InvertFindBasicBlocksFuzzTest::provider = nullptr;
RightInverseVerifier* InvertFindBasicBlocksFuzzTest::verifier = nullptr;

TEST_P(InvertFindBasicBlocksFuzzTest, FindBasicBlocksForwardRightInverseChoicesAndConflicts) {
  const int seed = GetParam();
  const GeneratedFbbFuzzCase gen = GenerateFbbFuzzInput(seed, ctx, hooks);

  if (!gen.has_synthetic_mem_jump) {
    std::string recog_err;
    ASSERT_TRUE(ValidateCfgRecogValid(gen.pre_cfg, gen.profile, ctx, hooks, &recog_err))
        << "seed=" << seed << " (" << gen.source_label << ") failed live GCC recog: " << recog_err
        << "\nCFG:\n"
        << gen.pre_cfg.FormatSummary();
  }

  const bool inject_cycle_for_neg = (seed % 2) == 1;
  const bool prefer_interior_neg = (seed % 4) == 0;
  const FbbOracleOutcome outcome =
      EvaluateFbbOracles(gen, ctx, hooks, verifier, inject_cycle_for_neg, prefer_interior_neg);
  if (outcome.failed) {
    const RtlControlFlowGraph shrunk =
        ShrinkFailingPreFbbCfg(gen.pre_cfg, gen.profile, [&](const RtlControlFlowGraph& cand) {
          if (!gen.has_synthetic_mem_jump) {
            std::string err;
            if (!ValidateCfgRecogValid(cand, gen.profile, ctx, hooks, &err)) {
              return false;
            }
          }
          GeneratedFbbFuzzCase sub_gen = gen;
          sub_gen.pre_cfg = cand;
          sub_gen.expected_b1_drops_in = std::nullopt;
          const FbbOracleOutcome sub = EvaluateFbbOracles(
              sub_gen, ctx, hooks, verifier, inject_cycle_for_neg, prefer_interior_neg);
          return sub.failed && sub.oracle_name == outcome.oracle_name;
        });
    FAIL() << "seed=" << seed << " (" << gen.source_label << ", profile=" << gen.profile_label
           << ") failed oracle [" << outcome.oracle_name << "]: " << outcome.detail
           << "\n--- Shrunk pre-find_basic_blocks CFG (" << shrunk.rpo_blocks.size() << " blocks, "
           << shrunk.TotalInsnCount() << " insns) ---\n"
           << shrunk.FormatSummary();
  }

  RecordProperty("is_corpus", gen.is_corpus_mutated ? 1 : 0);
  RecordProperty("profile", gen.profile_label);
  RecordProperty("opt_level", gen.profile.optimize_level);
  RecordProperty("pruned_unreachable_blocks", outcome.pruned_unreachable_blocks);
  RecordProperty("deleted_redundant_jumps", outcome.deleted_redundant_jumps);
  RecordProperty("choice_points", outcome.choice_points);
  RecordProperty("choice_alt_ge1_replayed", outcome.choice_alt_ge1_replayed);
  RecordProperty("multi_choice_combined_replayed", outcome.multi_choice_combined_replayed);
  RecordProperty("o0_unreachable_survived", outcome.o0_unreachable_survived ? 1 : 0);
  RecordProperty("loop_notes_survived_in_deleted", outcome.loop_notes_survived_in_deleted ? 1 : 0);
  RecordProperty("neg_unreach_block_rejected",
                 outcome.neg_stats.rejected_unreachable_block ? 1 : 0);
  RecordProperty("neg_interior_unreach_rejected",
                 outcome.neg_stats.rejected_interior_unreachable_block ? 1 : 0);
  RecordProperty("neg_unreach_cycle_rejected",
                 outcome.neg_stats.rejected_unreachable_cycle ? 1 : 0);
}

INSTANTIATE_TEST_SUITE_P(InvertFindBasicBlocksFuzz1000Seeds, InvertFindBasicBlocksFuzzTest,
                         ::testing::Range(0, kNumFuzzSeeds),
                         [](const ::testing::TestParamInfo<int>& info) {
                           return absl::StrFormat("Seed%04d", info.param);
                         });

// =============================================================================
// 8. Dedicated Meta-Tests: Coverage/Determinism & Shrinker Non-Triviality
// =============================================================================

TEST(InvertFindBasicBlocksFuzzMetaTest, SeedDeterminismZeroSkipCoverageAndNonTriviality) {
  const auto& profiles = GetFuzzCompilerProfiles();
  absl::btree_map<size_t, int> profile_counts;
  absl::btree_map<int, int> scenario_counts;
  int proc_count = 0;
  int corpus_count = 0;

  for (int seed = 0; seed < kNumFuzzSeeds; ++seed) {
    const GeneratedFbbFuzzCase gen = GenerateFbbFuzzInput(seed);
    ASSERT_FALSE(gen.pre_cfg.rpo_blocks.empty()) << "seed=" << seed;
    ASSERT_GT(gen.pre_cfg.TotalInsnCount(), 0U) << "seed=" << seed;
    ++profile_counts[gen.profile_idx];
    if (gen.is_corpus_mutated) {
      ++corpus_count;
    } else {
      ++proc_count;
      ++scenario_counts[static_cast<int>(gen.scenario)];
    }
    if (seed % 50 == 0) {
      const GeneratedFbbFuzzCase again = GenerateFbbFuzzInput(seed);
      EXPECT_TRUE(gen.pre_cfg.CompareAgainst(again.pre_cfg).MatchesExactly())
          << "Non-deterministic generation on seed=" << seed;
      EXPECT_EQ(gen.profile.c_flags, again.profile.c_flags) << "seed=" << seed;
    }
  }

  EXPECT_EQ(proc_count, kNumProceduralSeeds);
  EXPECT_EQ(corpus_count, kNumCorpusSeeds);
  for (size_t p = 0; p < profiles.size(); ++p) {
    EXPECT_GE(profile_counts[p], 100) << "Profile " << profiles[p].label << " under-covered";
  }
  for (int sc = 0; sc < kNumFbbScenarios; ++sc) {
    EXPECT_EQ(scenario_counts[sc], 60) << "Scenario " << sc << " expected 60 seeds";
  }

  // Live differential coverage verification across a deterministic stratified sample
  // spanning all 9 profiles, all 10 procedural scenarios, and mutated `.04.cse2` corpus seeds.
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  FuzzFindBasicBlocksProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);

  int total_pruned_blocks = 0;
  int total_pruned_cycles = 0;
  int total_deleted_jumps = 0;
  int total_direct_jumps_survived = 0;
  int total_reg_label_survived = 0;
  int total_computed_reg = 0;
  int total_computed_mem_non_cp = 0;
  int total_computed_mem_cp = 0;
  int total_addr_vec_reachable = 0;
  int total_addr_vec_pruned = 0;
  int total_loop_notes_dead = 0;
  int total_choice_points = 0;
  int total_choice_alt_ge1 = 0;
  int total_multi_choice_combined = 0;
  int total_o0_unreachable_survived = 0;
  int total_neg_block_rejected = 0;
  int total_neg_interior_rejected = 0;
  int total_neg_cycle_rejected = 0;

  std::vector<int> sample_seeds;
  for (int s = 0; s < 90; ++s) {
    sample_seeds.push_back(s);  // Covers all 9 profiles x 10 scenarios!
  }
  for (int s = 0; s < 30; ++s) {
    sample_seeds.push_back(kNumProceduralSeeds + s * 13);
  }
  for (int seed : sample_seeds) {
    const GeneratedFbbFuzzCase gen = GenerateFbbFuzzInput(seed, &ctx, &hooks);
    const FbbOracleOutcome res =
        EvaluateFbbOracles(gen, &ctx, &hooks, &verifier, /*inject_cycle_for_neg=*/(seed % 2) == 1,
                           /*prefer_interior_neg=*/(seed % 4) == 0);
    ASSERT_FALSE(res.failed) << "seed=" << seed << " [" << res.oracle_name << "]: " << res.detail;
    total_pruned_blocks += res.pruned_unreachable_blocks;
    if (gen.has_unreachable_cycle && res.pruned_unreachable_blocks > 0) ++total_pruned_cycles;
    total_deleted_jumps += res.deleted_redundant_jumps;
    if (gen.has_direct_simplejump_to_next && gen.profile.optimize_level > 0) {
      ++total_direct_jumps_survived;
    }
    if (gen.has_reg_label_protected && gen.profile.optimize_level > 0) ++total_reg_label_survived;
    if (gen.has_computed_jump_reg && gen.profile.optimize_level > 0) ++total_computed_reg;
    if (gen.has_computed_jump_mem_non_cp && gen.profile.optimize_level > 0) {
      ++total_computed_mem_non_cp;
    }
    if (gen.has_computed_jump_mem_cp && gen.profile.optimize_level > 0) ++total_computed_mem_cp;
    if (gen.has_reachable_addr_vec && gen.profile.optimize_level > 0) ++total_addr_vec_reachable;
    if (gen.has_unreachable_addr_vec && res.pruned_unreachable_blocks > 0) ++total_addr_vec_pruned;
    if (res.loop_notes_survived_in_deleted) ++total_loop_notes_dead;
    total_choice_points += res.choice_points;
    total_choice_alt_ge1 += res.choice_alt_ge1_replayed;
    total_multi_choice_combined += res.multi_choice_combined_replayed;
    if (res.o0_unreachable_survived) ++total_o0_unreachable_survived;
    if (res.neg_stats.rejected_unreachable_block) ++total_neg_block_rejected;
    if (res.neg_stats.rejected_interior_unreachable_block) ++total_neg_interior_rejected;
    if (res.neg_stats.rejected_unreachable_cycle) ++total_neg_cycle_rejected;
  }

  EXPECT_GT(total_pruned_blocks, 0);
  EXPECT_GT(total_pruned_cycles, 0);
  EXPECT_GT(total_deleted_jumps, 0);
  EXPECT_GT(total_direct_jumps_survived, 0);
  EXPECT_GT(total_reg_label_survived, 0);
  EXPECT_GT(total_computed_reg, 0);
  EXPECT_GT(total_computed_mem_non_cp, 0);
  EXPECT_GT(total_computed_mem_cp, 0);
  EXPECT_GT(total_addr_vec_reachable, 0);
  EXPECT_GT(total_addr_vec_pruned, 0);
  EXPECT_GT(total_loop_notes_dead, 0);
  EXPECT_GT(total_choice_points, 0);
  EXPECT_GT(total_choice_alt_ge1, 0);
  EXPECT_GT(total_multi_choice_combined, 0);
  EXPECT_GT(total_o0_unreachable_survived, 0);
  EXPECT_GT(total_neg_block_rejected, 0);
  EXPECT_GT(total_neg_interior_rejected, 0);
  EXPECT_GT(total_neg_cycle_rejected, 0);
}

TEST(InvertFindBasicBlocksFuzzMetaTest, ShrinkerNonTrivialityReducesMultiBlockFailingCfg) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  // 1) Multi-block CFG collapsed to 1 block and <= 3 insns on a synthetic failing predicate.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kCse2;
    cfg.sideband.max_regno = 92;
    cfg.rpo_blocks.resize(3);

    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    for (int i = 0; i < 8; ++i) {
      const int val = (i == 4) ? 27182 : (i + 1);
      cfg.rpo_blocks[0].AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (const_int %d))", 72 + i, val));
    }
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 76))");
    cfg.rpo_blocks[0].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    cfg.rpo_blocks[0].has_trailing_barrier = true;

    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].has_label = true;
    for (int i = 0; i < 5; ++i) {
      cfg.rpo_blocks[1].AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (const_int %d))", 82 + i, i + 100));
    }
    cfg.rpo_blocks[1].has_trailing_barrier = true;

    cfg.rpo_blocks[2].id = 2;
    for (int i = 0; i < 4; ++i) {
      cfg.rpo_blocks[2].AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (const_int %d))", 87 + i, i + 200));
    }
    cfg.rpo_blocks[2].has_trailing_barrier = true;

    const RtlControlFlowGraph shrunk =
        ShrinkFailingPreFbbCfg(cfg, o2, [](const RtlControlFlowGraph& cand) {
          for (const RtlBasicBlock& blk : cand.rpo_blocks) {
            for (const std::string& pat : blk.instructions) {
              auto pn = ParsePatternAndNotes(pat);
              if (pn.ok() && pn->pattern.IsSet() && pn->pattern.SetSrc().IsConstInt() &&
                  pn->pattern.SetSrc().IntVal() == 27182) {
                return true;
              }
            }
          }
          return false;
        });
    EXPECT_LT(shrunk.rpo_blocks.size(), cfg.rpo_blocks.size());
    EXPECT_EQ(shrunk.rpo_blocks.size(), 1U);
    EXPECT_LE(shrunk.TotalInsnCount(), 3U);
  }

  // 2) Genuine out-of-image multi-block CFG (unreachable B1 at `-O2`) shrunk strictly
  //    while preserving `!InvertFindBasicBlocksWithChoices(cand, o2, {}).ok`.
  {
    RtlControlFlowGraph bad;
    bad.pass = RtlPassKind::kFlow;
    bad.sideband.max_regno = 90;
    bad.rpo_blocks.resize(2);
    bad.rpo_blocks[0].id = 0;
    for (int i = 0; i < 6; ++i) {
      bad.rpo_blocks[0].AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (const_int %d))", 72 + i, i + 10));
    }
    bad.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 72))");
    bad.rpo_blocks[0].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    bad.rpo_blocks[0].has_trailing_barrier = true;

    bad.rpo_blocks[1].id = 1;
    for (int i = 0; i < 6; ++i) {
      bad.rpo_blocks[1].AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (const_int %d))", 80 + i, i + 50));
    }
    bad.rpo_blocks[1].has_trailing_barrier = true;

    ASSERT_FALSE(InvertFindBasicBlocksWithChoices(bad, o2, {}).ok);
    const RtlControlFlowGraph shrunk =
        ShrinkFailingPreFbbCfg(bad, o2, [&](const RtlControlFlowGraph& cand) {
          RtlControlFlowGraph flow_cand = cand;
          flow_cand.pass = RtlPassKind::kFlow;
          return !InvertFindBasicBlocksWithChoices(flow_cand, o2, {}).ok;
        });
    EXPECT_LT(shrunk.TotalInsnCount(), bad.TotalInsnCount());
    EXPECT_LE(shrunk.TotalInsnCount(), 4U);
    RtlControlFlowGraph shrunk_flow = shrunk;
    shrunk_flow.pass = RtlPassKind::kFlow;
    EXPECT_FALSE(InvertFindBasicBlocksWithChoices(shrunk_flow, o2, {}).ok);
  }
}

}  // namespace
}  // namespace rom_nom_nom::lifter
