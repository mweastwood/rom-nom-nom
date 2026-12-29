#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/status/statusor.h"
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
#include "lifter/invert_propagate_block.h"
#include "lifter/mips_reg_alloc_common.h"
#include "lifter/pipeline_search.h"

extern "C" {
extern int g_obey_regdecls asm("obey_regdecls");
extern int g_max_regno asm("max_regno");
int GMaxRegNum(void) asm("max_reg_num");
void GRestoreRegData(rtx_def* first) asm("restore_reg_data");
void GRegScan(rtx_def* f, int nregs, int repeat) asm("reg_scan");
void GRegclassInit(void) asm("regclass_init");
void GRegclass(rtx_def* f, int nregs) asm("regclass");
void GStupidLifeAnalysis(rtx_def* f, int nregs, FILE* file) asm("stupid_life_analysis");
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
using ::rom_nom_nom::lifter::flow_model::DeletedInsnEvent;
using ::rom_nom_nom::lifter::flow_model::DeletedInsnReason;
using ::rom_nom_nom::lifter::flow_model::FlowDispatchMode;
using ::rom_nom_nom::lifter::flow_model::FlowPassResult;
using ::rom_nom_nom::lifter::flow_model::FlowReplayResult;

constexpr int kNumFuzzSeeds = 1000;
constexpr int kNumProceduralSeeds = 600;
constexpr int kNumCorpusSeeds = kNumFuzzSeeds - kNumProceduralSeeds;
constexpr uint64_t kFlowFuzzSalt = 0xF10AF0220040ULL;

class FuzzPropagateBlockProvider final : public SubfunctionInverseProvider {
 public:
  RtlControlFlowGraph InvertPropagateBlock(const RtlControlFlowGraph& x) const override {
    return lifter::InvertPropagateBlock(x);
  }

  RtlControlFlowGraph InvertPropagateBlock(const RtlControlFlowGraph& x,
                                           const CompilationProfile& profile) const override {
    return lifter::InvertPropagateBlock(x, profile);
  }
};

// =============================================================================
// 1. 9-Profile Matrix, Topology & Construct Family Taxonomy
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

enum class TopologyKind : int {
  kStraightLine = 0,
  kFallthroughChain = 1,
  kDiamond = 2,
  kLoop = 3,
  kTableJumpSwitch = 4,
};

constexpr int kNumTopologies = 5;

std::string_view TopologyName(TopologyKind kind) {
  switch (kind) {
    case TopologyKind::kStraightLine:
      return "StraightLine";
    case TopologyKind::kFallthroughChain:
      return "FallthroughChain";
    case TopologyKind::kDiamond:
      return "Diamond";
    case TopologyKind::kLoop:
      return "Loop";
    case TopologyKind::kTableJumpSwitch:
      return "TableJumpSwitch";
  }
  return "Unknown";
}

enum class ConstructFamily : int {
  kDeadScalarAndMultiWordChains = 0,
  kRedundantMemStoresAndGuards = 1,
  kLibcallCallSpans = 2,
  kNoConflictSubregBlocks = 3,
  kNoopSelfMovesAndRegEqual = 4,
  kRegWas0AndNonLivenessNotes = 5,
  kVolatileMemAndAsmBarrier = 6,
  kParallelScratchAndMultiSet = 7,
  kSubregAndMultiWordHardRegs = 8,
  kCallFusageAndReturnVariants = 9,
};

constexpr int kNumConstructFamilies = 10;

struct GeneratedFlowFuzzCase {
  int seed = 0;
  bool is_corpus_mutated = false;
  size_t profile_idx = 0;
  std::string profile_label;
  CompilationProfile profile;
  TopologyKind topology = TopologyKind::kStraightLine;
  ConstructFamily primary_family = ConstructFamily::kDeadScalarAndMultiWordChains;
  absl::btree_set<int> emitted_families;
  std::string source_label;
  RtlControlFlowGraph pre_cfg;
};

// =============================================================================
// 2. Live GCC Replay & Full Sideband Comparison Helpers
// =============================================================================

RtlControlFlowGraph RunLiveGccForward(GccContext* ctx, FunctionHooks* hooks,
                                      const RtlControlFlowGraph& pre_cfg,
                                      const CompilationProfile& profile, FlowDispatchMode mode) {
  ctx->BeginFunction("flow_model_fuzz_fn");
  if (mode == FlowDispatchMode::kGranularPropagateBlock) {
    return hooks
        ->ExecuteSubfunctionBoundary(SubfunctionId::kPropagateBlock, pre_cfg, {},
                                     profile.optimize_level, profile.c_flags,
                                     profile.gp_symbol_sizes)
        .post_state;
  }
  hooks->ApplyCompilationProfile(profile);
  rtx_def* head = ctx->MaterializeFromCfg(pre_cfg);
  if (profile.optimize_level > 0) {
    if (mode == FlowDispatchMode::kGccFlowAnalysis) {
      hooks->RunFlowAnalysis(head, 0);
    } else {
      hooks->RunLifeAnalysis(head, 0);
    }
  } else if (head != nullptr) {
    g_obey_regdecls = 1;
    GRestoreRegData(head);
    g_max_regno = GMaxRegNum();
    GRegScan(head, g_max_regno, 0);
    GRegclassInit();
    GRegclass(head, g_max_regno);
    GStupidLifeAnalysis(head, g_max_regno, nullptr);
  }
  return ctx->DematerializeToCfg(ctx->GetInsns(), RtlPassKind::kFlow);
}

bool ValidateCfgRecogValid(const RtlControlFlowGraph& cfg, const CompilationProfile& profile,
                           GccContext* ctx, FunctionHooks* hooks, std::string* err) {
  ctx->BeginFunction("flow_fuzz_recog_check");
  hooks->ApplyCompilationProfile(profile);
  GRegclassInit();
  ctx->MaterializeFromCfg(cfg);
  return hooks->ValidateMaterializedInsnsRecognizable(err);
}

absl::btree_set<size_t> FindDeletedHeadOutputBlocks(const RtlControlFlowGraph& pre_cfg,
                                                    const CompilationProfile& profile,
                                                    FlowDispatchMode mode) {
  absl::btree_set<size_t> affected;
  auto fwd = flow_model::RunFlowPass(pre_cfg, profile, mode);
  if (!fwd.ok()) {
    return affected;
  }
  absl::btree_set<size_t> deleted_head_in_blocks;
  for (const DeletedInsnEvent& ev : fwd->deleted_insns) {
    if (ev.block_idx >= pre_cfg.rpo_blocks.size()) {
      continue;
    }
    const auto& insns = pre_cfg.rpo_blocks[ev.block_idx].instructions;
    size_t first_non_note = 0;
    while (first_non_note < insns.size() &&
           ParseRtlLoopNoteKind(insns[first_non_note]).has_value()) {
      ++first_non_note;
    }
    if (ev.insn_idx == first_non_note) {
      deleted_head_in_blocks.insert(ev.block_idx);
    }
  }
  if (deleted_head_in_blocks.empty()) {
    return affected;
  }
  for (size_t out_b = 0; out_b < fwd->out_block_to_in_block.size(); ++out_b) {
    if (deleted_head_in_blocks.contains(fwd->out_block_to_in_block[out_b])) {
      affected.insert(out_b);
    }
  }
  return affected;
}

std::string CheckFullSidebandEqual(const RtlSidebandState& actual, const RtlSidebandState& expected,
                                   bool check_reg_renumber,
                                   const absl::btree_set<size_t>& deleted_head_blocks = {},
                                   const RtlSidebandState* model_replayed_sideband = nullptr,
                                   bool granular_pruned_unreachable = false) {
  if (actual.max_regno != expected.max_regno) {
    return absl::StrCat("max_regno got=", actual.max_regno, " exp=", expected.max_regno);
  }
  if (actual.pointer_regnos != expected.pointer_regnos) {
    return "pointer_regnos mismatch";
  }
  if (deleted_head_blocks.empty()) {
    if (actual.basic_block_live_at_start != expected.basic_block_live_at_start) {
      return "basic_block_live_at_start mismatch";
    }
  } else {
    for (const auto& [b, exp_set] : expected.basic_block_live_at_start) {
      if (deleted_head_blocks.contains(static_cast<size_t>(b))) {
        continue;
      }
      auto it = actual.basic_block_live_at_start.find(b);
      if (it == actual.basic_block_live_at_start.end() || it->second != exp_set) {
        return absl::StrCat("basic_block_live_at_start[", b, "] mismatch");
      }
    }
    if (model_replayed_sideband != nullptr &&
        actual.basic_block_live_at_start != model_replayed_sideband->basic_block_live_at_start) {
      return "basic_block_live_at_start mismatch vs flow_model(lifted_pre)";
    }
  }
  if (actual.reg_n_refs != expected.reg_n_refs) {
    return "reg_n_refs mismatch";
  }
  if (actual.reg_n_sets != expected.reg_n_sets) {
    return "reg_n_sets mismatch";
  }
  if (actual.reg_n_deaths != expected.reg_n_deaths) {
    return "reg_n_deaths mismatch";
  }
  if (!granular_pruned_unreachable) {
    if (actual.reg_live_length != expected.reg_live_length) {
      return "reg_live_length mismatch";
    }
  } else {
    // When forward `find_basic_blocks` (`flow.c:719`) deleted a no-op jump around
    // an unreachable block, `ExecuteLifeAnalysisGranular` (`function_hooks.cc:4758`)
    // drops `$sp`/`$fp` (`r29`/`r30`) across that deleted jump on the pre-pruned
    // CFG, whereas replaying the clean post-pruning `lifted_pre` recovers exact
    // GCC `reg_live_length` matching `flow_model(lifted_pre)`.
    if (model_replayed_sideband != nullptr &&
        actual.reg_live_length != model_replayed_sideband->reg_live_length) {
      return "reg_live_length mismatch vs flow_model(lifted_pre)";
    }
    for (const auto& [r, exp_len] : expected.reg_live_length) {
      if (r == 29 || r == 30) {
        continue;
      }
      auto it = actual.reg_live_length.find(r);
      if (it == actual.reg_live_length.end() || it->second != exp_len) {
        return absl::StrCat("reg_live_length[r", r, "] mismatch");
      }
    }
    for (const auto& [r, act_len] : actual.reg_live_length) {
      if (r == 29 || r == 30) {
        continue;
      }
      if (!expected.reg_live_length.contains(r)) {
        return absl::StrCat("reg_live_length[r", r, "] unexpected extra key (", act_len, ")");
      }
    }
  }
  if (actual.reg_n_calls_crossed != expected.reg_n_calls_crossed) {
    return "reg_n_calls_crossed mismatch";
  }
  if (actual.saved_gpr_regnos != expected.saved_gpr_regnos) {
    return "saved_gpr_regnos mismatch";
  }
  if (actual.saved_fpr_regnos != expected.saved_fpr_regnos) {
    return "saved_fpr_regnos mismatch";
  }
  if (check_reg_renumber && actual.reg_renumber != expected.reg_renumber) {
    return "reg_renumber mismatch";
  }
  return "";
}

// =============================================================================
// 3. Procedural Pre-`flow` CFG Generator (Seeds 0..599 — 60%)
// =============================================================================

class ProceduralFlowCfgBuilder {
 public:
  ProceduralFlowCfgBuilder(const CompilationProfile& profile, std::mt19937_64* rng,
                           absl::btree_set<int>* emitted_families)
      : profile_(profile), rng_(rng), emitted_families_(emitted_families) {}

  int AllocPseudo() { return next_reg_++; }
  int NextRegNo() const { return next_reg_; }
  uint64_t NextU64() { return (*rng_)(); }
  int PickRange(int lo, int hi) {
    return lo + static_cast<int>((*rng_)() % static_cast<uint64_t>(hi - lo + 1));
  }

  void AddCallInsn(RtlBasicBlock* blk, std::string_view fn_name, bool returns_value,
                   std::vector<int> arg_hard_regs, std::vector<RtlRegNote> notes = {}) {
    RtlExpr call_mem =
        RtlExpr::MakeUnary(RtlOp::kMem, RtlMachineMode::kSi,
                           RtlExpr::MakeSymbolRef(RtlMachineMode::kSi, std::string(fn_name)));
    RtlExpr call_expr = RtlExpr::MakeBinary(RtlOp::kCall, RtlMachineMode::kNone,
                                            std::move(call_mem), RtlExpr::MakeConstInt(16));
    RtlExpr main_arm = returns_value ? RtlExpr::MakeSet(RtlExpr::MakeReg(RtlMachineMode::kSi, 2),
                                                        std::move(call_expr))
                                     : std::move(call_expr);
    RtlExpr clob_ra = RtlExpr::MakeClobber(RtlExpr::MakeReg(RtlMachineMode::kSi, 31));
    RtlExpr par = RtlExpr::MakeParallel({std::move(main_arm), std::move(clob_ra)});

    std::string pat = CanonicalizeRtlPattern(
        FormatGccPrintRtlPatternAndNotes(par, notes, /*bracketed=*/false, /*call_fusage=*/{}));
    std::vector<RtlExpr> fusage;
    fusage.reserve(arg_hard_regs.size());
    for (int hr : arg_hard_regs) {
      fusage.push_back(RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, hr)));
    }
    blk->AddInsn(MakeRtlInsn(std::move(pat), std::move(fusage), /*has_explicit_fusage=*/true));
  }

  void EmitFamilyIntoBlock(ConstructFamily family, RtlBasicBlock* blk, int ptr_reg, int acc_reg,
                           int aux_reg, int sf_reg) {
    emitted_families_->insert(static_cast<int>(family));
    switch (family) {
      case ConstructFamily::kDeadScalarAndMultiWordChains: {
        const int d0 = AllocPseudo();
        const int d1 = AllocPseudo();
        const int d2 = AllocPseudo();
        const int di_dead = AllocPseudo();
        const int c1 = PickRange(1, 31);
        const int c2 = PickRange(3, 63);
        blk->AddPatternOnly(absl::StrFormat(
            "(set (reg:SI %d) (plus:SI (reg:SI %d) (const_int %d)))", d0, acc_reg, c1));
        blk->AddPatternOnly(
            absl::StrFormat("(set (reg:SI %d) (xor:SI (reg:SI %d) (reg:SI %d)))", d1, d0, aux_reg));
        blk->AddPatternOnly(
            absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (const_int %d)))", d2, d1, c2));
        // Dead multi-word `DI` move + live accumulator update interleaved.
        blk->AddPatternOnly(absl::StrFormat("(set (reg:DI %d) (reg:DI 4 a0))", di_dead));
        blk->AddPatternOnly(
            absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (const_int %d)))", acc_reg,
                            acc_reg, PickRange(1, 7)));
        break;
      }

      case ConstructFamily::kRedundantMemStoresAndGuards: {
        const int off = 4 * PickRange(0, 4);
        const int val1 = PickRange(1, 15);
        const int val2 = PickRange(16, 40);
        const int val3 = PickRange(41, 70);
        const std::string addr =
            (off == 0) ? absl::StrFormat("(reg:SI %d)", ptr_reg)
                       : absl::StrFormat("(plus:SI (reg:SI %d) (const_int %d))", ptr_reg, off);
        const int tmp1 = AllocPseudo();
        const int tmp2 = AllocPseudo();
        // Positive: consecutive identical non-volatile non-$sp stores separated by ALU.
        blk->AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (const_int %d))", tmp1, val1));
        blk->AddPatternOnly(absl::StrFormat("(set (mem:SI %s) (reg:SI %d))", addr, tmp1));
        if ((NextU64() & 1U) == 0U) {
          blk->AddPatternOnly(
              absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (const_int %d)))", acc_reg,
                              acc_reg, PickRange(1, 5)));
        }
        blk->AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (const_int %d))", tmp2, val2));
        blk->AddPatternOnly(absl::StrFormat("(set (mem:SI %s) (reg:SI %d))", addr, tmp2));

        // Negative guard selected deterministically per seed.
        const int guard_kind = PickRange(0, 4);
        const int tmp3 = AllocPseudo();
        blk->AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (const_int %d))", tmp3, val3));
        if (guard_kind == 0) {
          // Intervening load from memory prevents deleting prior store.
          const int load_r = AllocPseudo();
          blk->AddPatternOnly(
              absl::StrFormat("(set (reg:SI %d) (mem:SI (reg:SI %d)))", load_r, ptr_reg));
          blk->AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI %d)))",
                                              acc_reg, acc_reg, load_r));
          blk->AddPatternOnly(absl::StrFormat("(set (mem:SI %s) (reg:SI %d))", addr, tmp3));
        } else if (guard_kind == 1) {
          // Consecutive volatile stores must both survive.
          blk->AddPatternOnly(absl::StrFormat("(set (mem/v:SI %s) (reg:SI %d))", addr, tmp2));
          blk->AddPatternOnly(absl::StrFormat("(set (mem/v:SI %s) (reg:SI %d))", addr, tmp3));
        } else if (guard_kind == 2) {
          // Consecutive `$sp`-based stores must both survive (`flow.c:1973`).
          blk->AddPatternOnly(absl::StrFormat("(set (mem:SI (reg:SI 29 sp)) (reg:SI %d))", tmp2));
          blk->AddPatternOnly(absl::StrFormat("(set (mem:SI (reg:SI 29 sp)) (reg:SI %d))", tmp3));
        } else if (guard_kind == 3) {
          // Intervening base-pointer modification invalidates `last_mem_set`.
          const int p_local = AllocPseudo();
          blk->AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (reg:SI %d))", p_local, ptr_reg));
          blk->AddPatternOnly(
              absl::StrFormat("(set (mem:SI (reg:SI %d)) (reg:SI %d))", p_local, tmp2));
          blk->AddPatternOnly(absl::StrFormat(
              "(set (reg:SI %d) (plus:SI (reg:SI %d) (const_int 4)))", p_local, p_local));
          blk->AddPatternOnly(
              absl::StrFormat("(set (mem:SI (reg:SI %d)) (reg:SI %d))", p_local, tmp3));
        } else {
          // Intervening `asm_operands/v` memory clobber invalidates `last_mem_set`.
          blk->AddPatternOnly(
              "(parallel[ (asm_operands/v (\"\") (\"\") 0[ ] [ ] (\"\") 11) "
              "(clobber (mem:BLK (scratch))) ] )");
          blk->AddPatternOnly(absl::StrFormat("(set (mem:SI %s) (reg:SI %d))", addr, tmp3));
        }
        break;
      }

      case ConstructFamily::kLibcallCallSpans: {
        // 1) Dead libcall span (`libcall_dead_p == 1`, entire span deleted at `-O1+`).
        const int dead_res = AllocPseudo();
        blk->AddPatternOnly(absl::StrFormat(
            "(set (reg:SI 4 a0) (reg:SI %d)) (insn_list:REG_LIBCALL (nil))", acc_reg));
        blk->AddPatternOnly(absl::StrFormat("(set (reg:SI 5 a1) (reg:SI %d))", aux_reg));
        AddCallInsn(blk, "__fuzz_dead_div", /*returns_value=*/true, {4, 5});
        blk->AddPatternOnly(absl::StrFormat(
            "(set (reg:SI %d) (reg:SI 2 v0)) (insn_list:REG_RETVAL (nil))", dead_res));

        // 2) Optionally pair with a live libcall span.
        if ((NextU64() & 1U) == 0U) {
          const int live_res = AllocPseudo();
          blk->AddPatternOnly(absl::StrFormat(
              "(set (reg:SI 4 a0) (reg:SI %d)) (insn_list:REG_LIBCALL (nil))", aux_reg));
          blk->AddPatternOnly(absl::StrFormat("(set (reg:SI 5 a1) (reg:SI %d))", acc_reg));
          AddCallInsn(blk, "__fuzz_live_mod", /*returns_value=*/true, {4, 5});
          blk->AddPatternOnly(absl::StrFormat(
              "(set (reg:SI %d) (reg:SI 2 v0)) (insn_list:REG_RETVAL (nil))", live_res));
          blk->AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI %d)))",
                                              acc_reg, acc_reg, live_res));
        }
        break;
      }

      case ConstructFamily::kNoConflictSubregBlocks: {
        // Dead non-call `emit_no_conflict_block` -> leaves orphaned `CLOBBER` with
        // `REG_LIBCALL` + `REG_UNUSED`, exercising `kRestoreDeadNoConflictRetval`!
        const int dead_di = AllocPseudo();
        blk->AddPatternOnly(
            absl::StrFormat("(clobber (reg:DI %d)) (insn_list:REG_LIBCALL (nil))", dead_di));
        blk->AddPatternOnly(
            absl::StrFormat("(set (subreg:SI (reg:DI %d) 0) (const_int 0)) "
                            "(expr_list:REG_NO_CONFLICT (reg:SI %d) (nil))",
                            dead_di, acc_reg));
        blk->AddPatternOnly(
            absl::StrFormat("(set (subreg:SI (reg:DI %d) 1) (reg:SI %d)) "
                            "(expr_list:REG_NO_CONFLICT (reg:SI %d) (nil))",
                            dead_di, acc_reg, acc_reg));
        blk->AddPatternOnly(absl::StrFormat(
            "(set (reg:DI %d) (reg:DI %d)) (insn_list:REG_RETVAL (nil))", dead_di, dead_di));

        // Live non-call `emit_no_conflict_block` as well on half of seeds.
        if ((NextU64() & 1U) == 0U) {
          const int live_di = AllocPseudo();
          blk->AddPatternOnly(
              absl::StrFormat("(clobber (reg:DI %d)) (insn_list:REG_LIBCALL (nil))", live_di));
          blk->AddPatternOnly(
              absl::StrFormat("(set (subreg:SI (reg:DI %d) 0) (reg:SI %d)) "
                              "(expr_list:REG_NO_CONFLICT (reg:SI %d) (nil))",
                              live_di, acc_reg, aux_reg));
          blk->AddPatternOnly(
              absl::StrFormat("(set (subreg:SI (reg:DI %d) 1) (reg:SI %d)) "
                              "(expr_list:REG_NO_CONFLICT (reg:SI %d) (nil))",
                              live_di, aux_reg, aux_reg));
          blk->AddPatternOnly(absl::StrFormat(
              "(set (reg:DI %d) (reg:DI %d)) (insn_list:REG_RETVAL (nil))", live_di, live_di));
          blk->AddPatternOnly(
              absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (subreg:SI (reg:DI %d) 1)))",
                              acc_reg, acc_reg, live_di));
        }
        break;
      }

      case ConstructFamily::kNoopSelfMovesAndRegEqual: {
        const int p_self = AllocPseudo();
        const int p_eq = AllocPseudo();
        const int c_val = PickRange(2, 99);
        blk->AddPatternOnly(absl::StrFormat(
            "(set (reg:SI %d) (plus:SI (reg:SI %d) (const_int %d)))", p_self, acc_reg, c_val));
        // Plain no-op self-move (deleted by `life_analysis` pre-pass at `-O1+`).
        blk->AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (reg:SI %d))", p_self, p_self));
        // No-op self-move carrying `REG_EQUAL`.
        blk->AddPatternOnly(absl::StrFormat(
            "(set (reg:SI %d) (reg:SI %d)) (expr_list:REG_EQUAL (const_int %d) (nil))", p_self,
            p_self, c_val));
        // Live insn with `REG_EQUAL` + `REG_NONNEG`.
        blk->AddPatternOnly(absl::StrFormat(
            "(set (reg:SI %d) (const_int %d)) "
            "(expr_list:REG_EQUAL (const_int %d) (expr_list:REG_NONNEG (const_int 0) (nil)))",
            p_eq, c_val, c_val));
        blk->AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI %d)))",
                                            acc_reg, p_self, p_eq));
        break;
      }

      case ConstructFamily::kRegWas0AndNonLivenessNotes: {
        const int p_was0 = AllocPseudo();
        const int p_equiv = AllocPseudo();
        const int p_fp_was0 = AllocPseudo();
        // Integral `REG_WAS_0` witness (exposes `kRestoreWas0DeadInit` ChoicePoint!).
        blk->AddPatternOnly(absl::StrFormat(
            "(set (reg/v:SI %d) (reg:SI %d)) (expr_list:REG_WAS_0 (nil) (nil))", p_was0, aux_reg));
        // `REG_EQUIV` note preserved across flow.
        blk->AddPatternOnly(absl::StrFormat(
            "(set (reg:SI %d) (reg:SI %d)) (expr_list:REG_EQUIV (mem:SI (reg:SI 29 sp)) (nil))",
            p_equiv, acc_reg));
        // Non-integral `SF` with `REG_WAS_0` (negative gate for `kRestoreWas0DeadInit`).
        blk->AddPatternOnly(absl::StrFormat(
            "(set (reg:SF %d) (reg:SF %d)) (expr_list:REG_WAS_0 (nil) (nil))", p_fp_was0, sf_reg));
        blk->AddPatternOnly(absl::StrFormat("(set (reg:SF %d) (reg:SF %d))", sf_reg, p_fp_was0));
        blk->AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (xor:SI (reg/v:SI %d) (reg:SI %d)))",
                                            acc_reg, p_was0, p_equiv));
        break;
      }

      case ConstructFamily::kVolatileMemAndAsmBarrier: {
        // Dead volatile load (deleted in granular, kept in `life_analysis` -> dual-mode test!).
        const int dead_vol = AllocPseudo();
        const int live_vol = AllocPseudo();
        const int asm_in = AllocPseudo();
        blk->AddPatternOnly(
            absl::StrFormat("(set (reg:SI %d) (mem/v:SI (reg:SI %d)))", dead_vol, ptr_reg));
        // Live volatile load.
        blk->AddPatternOnly(absl::StrFormat(
            "(set (reg:SI %d) (mem/v:SI (plus:SI (reg:SI %d) (const_int 4))))", live_vol, ptr_reg));
        // 1-input `asm_operands/v` with dying input + memory clobber.
        blk->AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI %d)))",
                                            asm_in, acc_reg, live_vol));
        blk->AddPatternOnly(absl::StrFormat(
            "(parallel[ (asm_operands/v (\"\") (\"\") 0[ (reg:SI %d) ] "
            "[ (asm_input:SI (\"r\")) ] (\"\") 23) (clobber (mem:BLK (scratch))) ] )",
            asm_in));
        // 0-input pure memory barrier `0[ ] [ ]` between identical stores.
        blk->AddPatternOnly(
            absl::StrFormat("(set (mem:SI (reg:SI %d)) (reg:SI %d))", ptr_reg, live_vol));
        blk->AddPatternOnly(
            "(parallel[ (asm_operands/v (\"\") (\"\") 0[ ] [ ] (\"\") 24) "
            "(clobber (mem:BLK (scratch))) ] )");
        blk->AddPatternOnly(
            absl::StrFormat("(set (mem:SI (reg:SI %d)) (reg:SI %d))", ptr_reg, acc_reg));
        blk->AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI %d)))",
                                            acc_reg, acc_reg, live_vol));
        break;
      }

      case ConstructFamily::kParallelScratchAndMultiSet: {
        // `fix_truncsfsi2` (valid at all opt levels including `-O0`): live + dead variants.
        const int fix_live = AllocPseudo();
        const int fix_dead = AllocPseudo();
        blk->AddPatternOnly(
            absl::StrFormat("(parallel[ (set (reg:SI %d) (fix:SI (reg:SF %d))) "
                            "(clobber (scratch:SI)) (clobber (scratch:SF)) ] )",
                            fix_live, sf_reg));
        blk->AddPatternOnly(
            absl::StrFormat("(parallel[ (set (reg:SI %d) (fix:SI (reg:SF %d))) "
                            "(clobber (scratch:SI)) (clobber (scratch:SF)) ] )",
                            fix_dead, sf_reg));
        blk->AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI %d)))",
                                            acc_reg, acc_reg, fix_live));

        // `divmodsi4` requires `optimize > 0` (`mips.md:1295`): test BOTH partially-dead
        // (1 arm live, 1 arm `REG_UNUSED`) and fully-dead (entire `PARALLEL` deleted).
        if (profile_.optimize_level > 0) {
          const int q_live = AllocPseudo();
          const int r_unused = AllocPseudo();
          blk->AddPatternOnly(absl::StrFormat(
              "(parallel[ (set (reg:SI %d) (div:SI (reg:SI %d) (reg:SI %d))) "
              "(set (reg:SI %d) (mod:SI (reg:SI %d) (reg:SI %d))) "
              "(clobber (scratch:SI)) (clobber (scratch:SI)) (clobber (scratch:SI)) ] )",
              q_live, acc_reg, aux_reg, r_unused, acc_reg, aux_reg));
          const int q_dead = AllocPseudo();
          const int r_dead = AllocPseudo();
          blk->AddPatternOnly(absl::StrFormat(
              "(parallel[ (set (reg:SI %d) (div:SI (reg:SI %d) (reg:SI %d))) "
              "(set (reg:SI %d) (mod:SI (reg:SI %d) (reg:SI %d))) "
              "(clobber (scratch:SI)) (clobber (scratch:SI)) (clobber (scratch:SI)) ] )",
              q_dead, aux_reg, acc_reg, r_dead, aux_reg, acc_reg));
          blk->AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI %d)))",
                                              acc_reg, acc_reg, q_live));
        }
        break;
      }

      case ConstructFamily::kSubregAndMultiWordHardRegs: {
        const int di_p = AllocPseudo();
        const int df_p = AllocPseudo();
        blk->AddPatternOnly(absl::StrFormat("(set (reg:DI %d) (reg:DI 4 a0))", di_p));
        blk->AddPatternOnly(absl::StrFormat("(set (reg:DF %d) (reg:DF 44 $f12))", df_p));
        // Partial word write into `DI` pseudo + partial read.
        blk->AddPatternOnly(
            absl::StrFormat("(set (subreg:SI (reg:DI %d) 0) (reg:SI %d))", di_p, acc_reg));
        blk->AddPatternOnly(
            absl::StrFormat("(set (reg:SI %d) (plus:SI (subreg:SI (reg:DI %d) 0) "
                            "(subreg:SI (reg:DI %d) 1)))",
                            acc_reg, di_p, di_p));
        // Store `DF` to stack slot so `df_p` stays live across hard-reg width modes.
        blk->AddPatternOnly(
            absl::StrFormat("(set (mem:DF (reg:SI %d)) (reg:DF %d))", ptr_reg, df_p));
        break;
      }

      case ConstructFamily::kCallFusageAndReturnVariants: {
        // Value-returning call with explicit `call_fusage` crossing `ptr_reg`/`acc_reg`/`aux_reg`.
        blk->AddPatternOnly(absl::StrFormat("(set (reg:SI 4 a0) (reg:SI %d))", acc_reg));
        blk->AddPatternOnly(absl::StrFormat("(set (reg:SI 5 a1) (reg:SI %d))", aux_reg));
        AddCallInsn(blk, "fuzz_helper_val", /*returns_value=*/true, {4, 5});
        blk->AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI 2 v0)))",
                                            acc_reg, acc_reg));
        if ((NextU64() & 1U) == 0U) {
          blk->AddPatternOnly(absl::StrFormat("(set (reg:SI 4 a0) (reg:SI %d))", ptr_reg));
          AddCallInsn(blk, "fuzz_helper_void", /*returns_value=*/false, {4});
        }
        break;
      }
    }
  }

 private:
  const CompilationProfile& profile_;
  std::mt19937_64* rng_;
  absl::btree_set<int>* emitted_families_;
  int next_reg_ = 76;
};

GeneratedFlowFuzzCase GenerateProceduralSeed(int seed) {
  const auto& profiles = GetFuzzCompilerProfiles();
  GeneratedFlowFuzzCase out;
  out.seed = seed;
  out.is_corpus_mutated = false;
  out.profile_idx = static_cast<size_t>(seed) % profiles.size();
  out.profile_label = std::string(profiles[out.profile_idx].label);
  out.profile = profiles[out.profile_idx].profile;
  out.topology =
      static_cast<TopologyKind>((seed / static_cast<int>(profiles.size())) % kNumTopologies);
  out.primary_family = static_cast<ConstructFamily>(seed % kNumConstructFamilies);
  out.source_label =
      absl::StrFormat("proc_%s_%s_f%d", out.profile_label, TopologyName(out.topology),
                      static_cast<int>(out.primary_family));

  std::mt19937_64 rng(kFlowFuzzSalt + static_cast<uint64_t>(seed));
  ProceduralFlowCfgBuilder bld(out.profile, &rng, &out.emitted_families);

  // Reserve canonical entry pseudos: 72 = ptr, 73 = acc, 74 = aux, 75 = sf.
  constexpr int kPtrReg = 72;
  constexpr int kAccReg = 73;
  constexpr int kAuxReg = 74;
  constexpr int kSfReg = 75;

  const auto secondary_family = static_cast<ConstructFamily>(
      (static_cast<int>(out.primary_family) + 1 + ((seed / kNumConstructFamilies) % 9)) %
      kNumConstructFamilies);
  const bool emit_explicit_return =
      (out.primary_family == ConstructFamily::kCallFusageAndReturnVariants || (rng() % 5) == 0);

  RtlControlFlowGraph& cfg = out.pre_cfg;
  cfg.pass = RtlPassKind::kFlow;
  cfg.sideband.pointer_regnos = {kPtrReg};

  auto emit_prologue_inits = [&](RtlBasicBlock* entry) {
    entry->AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (reg:SI 4 a0))", kPtrReg));
    entry->AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (reg:SI 5 a1))", kAccReg));
    entry->AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (reg:SI 6 a2))", kAuxReg));
    entry->AddPatternOnly(absl::StrFormat("(set (reg:SF %d) (reg:SF 44 $f12))", kSfReg));
  };

  auto emit_return_tail = [&](RtlBasicBlock* exit_blk) {
    exit_blk->AddPatternOnly(absl::StrFormat("(set (reg/i:SI 2 v0) (reg:SI %d))", kAccReg));
    exit_blk->AddPatternOnly("(use (reg/i:SI 2 v0))");
    if (emit_explicit_return) {
      exit_blk->AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    }
  };

  switch (out.topology) {
    case TopologyKind::kStraightLine: {
      cfg.rpo_blocks.resize(1);
      cfg.rpo_blocks[0].id = 0;
      emit_prologue_inits(&cfg.rpo_blocks[0]);
      bld.EmitFamilyIntoBlock(out.primary_family, &cfg.rpo_blocks[0], kPtrReg, kAccReg, kAuxReg,
                              kSfReg);
      bld.EmitFamilyIntoBlock(secondary_family, &cfg.rpo_blocks[0], kPtrReg, kAccReg, kAuxReg,
                              kSfReg);
      emit_return_tail(&cfg.rpo_blocks[0]);
      break;
    }

    case TopologyKind::kFallthroughChain: {
      cfg.rpo_blocks.resize(3);
      cfg.rpo_blocks[0].id = 0;
      cfg.rpo_blocks[0].successors = {1};
      emit_prologue_inits(&cfg.rpo_blocks[0]);
      bld.EmitFamilyIntoBlock(out.primary_family, &cfg.rpo_blocks[0], kPtrReg, kAccReg, kAuxReg,
                              kSfReg);

      cfg.rpo_blocks[1].id = 1;
      cfg.rpo_blocks[1].has_label = true;
      cfg.rpo_blocks[1].successors = {2};
      if ((rng() % 3) == 0) {
        // Dead-only middle block (emptied by `propagate_block` at `-O1+`).
        const int dead_mid = bld.AllocPseudo();
        cfg.rpo_blocks[1].AddPatternOnly(
            absl::StrFormat("(set (reg:SI %d) (const_int 1234))", dead_mid));
      } else {
        bld.EmitFamilyIntoBlock(secondary_family, &cfg.rpo_blocks[1], kPtrReg, kAccReg, kAuxReg,
                                kSfReg);
      }

      cfg.rpo_blocks[2].id = 2;
      cfg.rpo_blocks[2].has_label = true;
      emit_return_tail(&cfg.rpo_blocks[2]);
      break;
    }

    case TopologyKind::kDiamond: {
      cfg.rpo_blocks.resize(4);
      cfg.rpo_blocks[0].id = 0;
      cfg.rpo_blocks[0].successors = {2, 1};
      emit_prologue_inits(&cfg.rpo_blocks[0]);
      cfg.rpo_blocks[0].AddPatternOnly(absl::StrFormat(
          "(set (pc) (if_then_else (ne:SI (reg:SI %d) (const_int 0)) (label_ref L0) (pc)))",
          kAuxReg));

      // B1: unlabeled fallthrough arm -> jumps to B3 (`L1`).
      cfg.rpo_blocks[1].id = 1;
      cfg.rpo_blocks[1].successors = {3};
      bld.EmitFamilyIntoBlock(out.primary_family, &cfg.rpo_blocks[1], kPtrReg, kAccReg, kAuxReg,
                              kSfReg);

      // B2: labeled taken arm (`L0`) -> falls through to B3 (`L1`).
      cfg.rpo_blocks[2].id = 2;
      cfg.rpo_blocks[2].has_label = true;
      cfg.rpo_blocks[2].successors = {3};
      bld.EmitFamilyIntoBlock(secondary_family, &cfg.rpo_blocks[2], kPtrReg, kAccReg, kAuxReg,
                              kSfReg);

      // B3: join (`L1`).
      cfg.rpo_blocks[3].id = 3;
      cfg.rpo_blocks[3].has_label = true;
      emit_return_tail(&cfg.rpo_blocks[3]);
      break;
    }

    case TopologyKind::kLoop: {
      cfg.rpo_blocks.resize(3);
      cfg.rpo_blocks[0].id = 0;
      cfg.rpo_blocks[0].successors = {1};
      emit_prologue_inits(&cfg.rpo_blocks[0]);

      // B1: loop body (`L0`) with balanced `LOOP_BEG` / `LOOP_END` notes.
      cfg.rpo_blocks[1].id = 1;
      cfg.rpo_blocks[1].has_label = true;
      cfg.rpo_blocks[1].successors = {1, 2};
      cfg.rpo_blocks[1].AddLoopNote(RtlLoopNoteKind::kLoopBeg);
      bld.EmitFamilyIntoBlock(out.primary_family, &cfg.rpo_blocks[1], kPtrReg, kAccReg, kAuxReg,
                              kSfReg);
      if ((rng() & 1U) == 0U) {
        bld.EmitFamilyIntoBlock(secondary_family, &cfg.rpo_blocks[1], kPtrReg, kAccReg, kAuxReg,
                                kSfReg);
      }
      cfg.rpo_blocks[1].AddPatternOnly(absl::StrFormat(
          "(set (reg:SI %d) (plus:SI (reg:SI %d) (const_int -1)))", kAuxReg, kAuxReg));
      cfg.rpo_blocks[1].AddLoopNote(RtlLoopNoteKind::kLoopEnd);
      cfg.rpo_blocks[1].AddPatternOnly(absl::StrFormat(
          "(set (pc) (if_then_else (ne:SI (reg:SI %d) (const_int 0)) (label_ref L0) (pc)))",
          kAuxReg));

      // B2: exit.
      cfg.rpo_blocks[2].id = 2;
      emit_return_tail(&cfg.rpo_blocks[2]);
      break;
    }

    case TopologyKind::kTableJumpSwitch: {
      cfg.rpo_blocks.resize(4);
      cfg.rpo_blocks[0].id = 0;
      cfg.rpo_blocks[0].successors = {1, 2};
      cfg.rpo_blocks[0].addr_vec_targets = {1, 2};
      emit_prologue_inits(&cfg.rpo_blocks[0]);
      cfg.rpo_blocks[0].AddPatternOnly(
          absl::StrFormat("(parallel[ (set (pc) (reg:SI %d)) (use (label_ref L0)) ] )", kAuxReg));

      // B1: case 0 (sometimes dead-only to test empty labeled case block after flow!).
      cfg.rpo_blocks[1].id = 1;
      cfg.rpo_blocks[1].has_label = true;
      cfg.rpo_blocks[1].successors = {3};
      if ((rng() % 3) == 0) {
        const int dead_arm = bld.AllocPseudo();
        cfg.rpo_blocks[1].AddPatternOnly(
            absl::StrFormat("(set (reg:SI %d) (const_int 555))", dead_arm));
      } else {
        bld.EmitFamilyIntoBlock(out.primary_family, &cfg.rpo_blocks[1], kPtrReg, kAccReg, kAuxReg,
                                kSfReg);
      }

      // B2: case 1.
      cfg.rpo_blocks[2].id = 2;
      cfg.rpo_blocks[2].has_label = true;
      cfg.rpo_blocks[2].successors = {3};
      bld.EmitFamilyIntoBlock(secondary_family, &cfg.rpo_blocks[2], kPtrReg, kAccReg, kAuxReg,
                              kSfReg);

      // B3: join.
      cfg.rpo_blocks[3].id = 3;
      cfg.rpo_blocks[3].has_label = true;
      emit_return_tail(&cfg.rpo_blocks[3]);
      break;
    }
  }

  cfg.sideband.max_regno = bld.NextRegNo();
  return out;
}

// =============================================================================
// 4. Stratified Corpus-Mutated Pre-`flow` Generator (Seeds 600..999 — 40%)
// =============================================================================

bool IsJumpOrReturnOrUseTop(const RtlExpr& pat) {
  if (pat.op == RtlOp::kReturn || pat.op == RtlOp::kUse || pat.op == RtlOp::kAddrVec ||
      pat.op == RtlOp::kAddrDiffVec) {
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

// Finds a safe `(block_idx, insn_idx)` inside `cfg` strictly before any trailing
// jump/return/`(use ...)` and outside any open `REG_LIBCALL .. REG_RETVAL` span.
std::optional<std::pair<size_t, size_t>> FindSafeCorpusInsertionSite(const RtlControlFlowGraph& cfg,
                                                                     std::mt19937_64* rng) {
  std::vector<std::pair<size_t, size_t>> sites;
  int libcall_depth = 0;
  for (size_t b = 0; b < cfg.rpo_blocks.size(); ++b) {
    const RtlBasicBlock& blk = cfg.rpo_blocks[b];
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (ParseRtlLoopNoteKind(blk.instructions[i]).has_value()) {
        continue;
      }
      auto pn = ParsePatternAndNotes(blk.instructions[i]);
      if (!pn.ok()) {
        continue;
      }
      bool opens_libcall = false;
      bool closes_retval = false;
      for (const RtlRegNote& note : pn->reg_notes) {
        if (note.list_op == RtlOp::kInsnList && note.kind == RtlMachineMode::kRegLibcall) {
          opens_libcall = true;
        }
        if (note.list_op == RtlOp::kInsnList && note.kind == RtlMachineMode::kRegRetval) {
          closes_retval = true;
        }
      }
      if (libcall_depth == 0 && !opens_libcall && !IsJumpOrReturnOrUseTop(pn->pattern)) {
        sites.emplace_back(b, i);
      }
      if (opens_libcall) {
        ++libcall_depth;
      }
      if (closes_retval && libcall_depth > 0) {
        --libcall_depth;
      }
    }
  }
  if (sites.empty()) {
    return std::nullopt;
  }
  return sites[static_cast<size_t>((*rng)() % sites.size())];
}

void ApplyCorpusPreFlowMutations(RtlControlFlowGraph* cfg, std::mt19937_64* rng,
                                 absl::btree_set<int>* emitted_families) {
  if (((*rng)() % 5) != 0) {
    ApplyPseudoAlphaRename(cfg, rng);
  }
  int next_p = NextFreshPseudo(*cfg);
  const int num_mutations = 1 + static_cast<int>((*rng)() % 3);

  for (int m = 0; m < num_mutations; ++m) {
    auto site = FindSafeCorpusInsertionSite(*cfg, rng);
    if (!site.has_value()) {
      break;
    }
    RtlBasicBlock& blk = cfg->rpo_blocks[site->first];
    const size_t pos = site->second;
    const int kind = static_cast<int>((*rng)() % 7);
    std::vector<RtlInsn> insns;

    if (kind == 0) {
      // Dead scalar store chain.
      const int p0 = next_p++;
      const int p1 = next_p++;
      insns.push_back(MakeRtlInsn(absl::StrFormat("(set (reg:SI %d) (const_int %d))", p0,
                                                  1 + static_cast<int>((*rng)() % 63))));
      insns.push_back(MakeRtlInsn(
          absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (const_int 7)))", p1, p0)));
      emitted_families->insert(static_cast<int>(ConstructFamily::kDeadScalarAndMultiWordChains));
    } else if (kind == 1) {
      // Consecutive redundant non-volatile `MEM` stores on fresh pointer pseudo.
      const int ptr = next_p++;
      const int v1 = next_p++;
      const int v2 = next_p++;
      insns.push_back(MakeRtlInsn(absl::StrFormat("(set (reg:SI %d) (reg:SI 29 sp))", ptr)));
      insns.push_back(MakeRtlInsn(absl::StrFormat("(set (reg:SI %d) (const_int 11))", v1)));
      insns.push_back(
          MakeRtlInsn(absl::StrFormat("(set (mem:SI (reg:SI %d)) (reg:SI %d))", ptr, v1)));
      insns.push_back(MakeRtlInsn(absl::StrFormat("(set (reg:SI %d) (const_int 22))", v2)));
      insns.push_back(
          MakeRtlInsn(absl::StrFormat("(set (mem:SI (reg:SI %d)) (reg:SI %d))", ptr, v2)));
      emitted_families->insert(static_cast<int>(ConstructFamily::kRedundantMemStoresAndGuards));
    } else if (kind == 2) {
      // No-op self-move on a live fresh pseudo.
      const int p = next_p++;
      insns.push_back(MakeRtlInsn(absl::StrFormat("(set (reg:SI %d) (const_int 19))", p)));
      insns.push_back(MakeRtlInsn(absl::StrFormat("(set (reg:SI %d) (reg:SI %d))", p, p)));
      insns.push_back(MakeRtlInsn(absl::StrFormat("(set (mem:SI (reg:SI 29 sp)) (reg:SI %d))", p)));
      emitted_families->insert(static_cast<int>(ConstructFamily::kNoopSelfMovesAndRegEqual));
    } else if (kind == 3) {
      // `REG_WAS_0` witness on a live fresh pseudo (exposes `kRestoreWas0DeadInit`!).
      const int p = next_p++;
      insns.push_back(MakeRtlInsn(absl::StrFormat(
          "(set (reg/v:SI %d) (const_int 33)) (expr_list:REG_WAS_0 (nil) (nil))", p)));
      insns.push_back(
          MakeRtlInsn(absl::StrFormat("(set (mem:SI (reg:SI 29 sp)) (reg/v:SI %d))", p)));
      emitted_families->insert(static_cast<int>(ConstructFamily::kRegWas0AndNonLivenessNotes));
    } else if (kind == 4) {
      // Dead volatile load (`uid_volatile` dual-mode divergence on real corpus CFG!).
      const int p = next_p++;
      insns.push_back(
          MakeRtlInsn(absl::StrFormat("(set (reg:SI %d) (mem/v:SI (reg:SI 29 sp)))", p)));
      emitted_families->insert(static_cast<int>(ConstructFamily::kVolatileMemAndAsmBarrier));
    } else if (kind == 5) {
      // Balanced `NOTE_INSN_LOOP_BEG` / `NOTE_INSN_LOOP_END` around live + dead ops.
      const int p_live = next_p++;
      const int p_dead = next_p++;
      insns.push_back(MakeRtlInsn("(note NOTE_INSN_LOOP_BEG)"));
      insns.push_back(MakeRtlInsn(absl::StrFormat("(set (reg:SI %d) (const_int 44))", p_live)));
      insns.push_back(MakeRtlInsn(absl::StrFormat("(set (reg:SI %d) (const_int 55))", p_dead)));
      insns.push_back(
          MakeRtlInsn(absl::StrFormat("(set (mem:SI (reg:SI 29 sp)) (reg:SI %d))", p_live)));
      insns.push_back(MakeRtlInsn("(note NOTE_INSN_LOOP_END)"));
      emitted_families->insert(static_cast<int>(ConstructFamily::kDeadScalarAndMultiWordChains));
    } else {
      // Dead non-call `emit_no_conflict_block` (exposes `kRestoreDeadNoConflictRetval`!).
      const int p_di = next_p++;
      insns.push_back(MakeRtlInsn(
          absl::StrFormat("(clobber (reg:DI %d)) (insn_list:REG_LIBCALL (nil))", p_di)));
      insns.push_back(
          MakeRtlInsn(absl::StrFormat("(set (subreg:SI (reg:DI %d) 0) (const_int 0))", p_di)));
      insns.push_back(MakeRtlInsn(absl::StrFormat(
          "(set (reg:DI %d) (reg:DI %d)) (insn_list:REG_RETVAL (nil))", p_di, p_di)));
      emitted_families->insert(static_cast<int>(ConstructFamily::kNoConflictSubregBlocks));
    }

    InsertInsnsAt(&blk, pos, insns);
  }
  cfg->sideband.max_regno = std::max(cfg->sideband.max_regno, next_p);
}

bool HasOptimizeOnlyParallelDivMod(const RtlControlFlowGraph& cfg) {
  for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
    for (const std::string& raw : blk.instructions) {
      if (ParseRtlLoopNoteKind(raw).has_value()) {
        continue;
      }
      auto pn = ParsePatternAndNotes(raw);
      if (!pn.ok() || !pn->pattern.IsParallel()) {
        continue;
      }
      for (const RtlExpr& ch : pn->pattern.children) {
        if (ch.IsSet()) {
          const RtlOp src_op = ch.SetSrc().op;
          if (src_op == RtlOp::kDiv || src_op == RtlOp::kMod || src_op == RtlOp::kUdiv ||
              src_op == RtlOp::kUmod) {
            return true;
          }
        }
      }
    }
  }
  return false;
}

GeneratedFlowFuzzCase GenerateCorpusMutatedSeed(int seed, GccContext* ctx, FunctionHooks* hooks) {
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

  GeneratedFlowFuzzCase out;
  out.seed = seed;
  out.is_corpus_mutated = true;
  out.profile_idx = static_cast<size_t>(seed) % profiles.size();
  out.profile_label = std::string(profiles[out.profile_idx].label);
  out.profile = profiles[out.profile_idx].profile;
  out.source_label = absl::StrCat("corpus_", tc.test_name);
  out.pre_cfg = fbb_snap->post_state;
  out.pre_cfg.pass = RtlPassKind::kFlow;

  std::mt19937_64 rng(kFlowFuzzSalt + static_cast<uint64_t>(seed));
  ApplyCorpusPreFlowMutations(&out.pre_cfg, &rng, &out.emitted_families);

  // If the swept ISA/opt flag rejects a corpus instruction (e.g. a `-mips2` corpus insn
  // checked under `-mips1`, or `divmodsi4`/`udivmodsi4` requiring `optimize > 0` checked
  // under `-O0` where `regclass` calls `extract_insn`), preserve `recog` compatibility.
  if (out.profile.optimize_level <= 0 && HasOptimizeOnlyParallelDivMod(out.pre_cfg)) {
    out.profile = (*cached)->stage0_input.profile;
  }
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

GeneratedFlowFuzzCase GenerateFlowFuzzInput(int seed, GccContext* ctx = nullptr,
                                            FunctionHooks* hooks = nullptr) {
  if (seed < kNumProceduralSeeds) {
    return GenerateProceduralSeed(seed);
  }
  return GenerateCorpusMutatedSeed(seed, ctx, hooks);
}

// =============================================================================
// 5. Periodic Negative Out-of-Image Mutation & Minimal 1-Block Conflict Oracle
// =============================================================================

struct NegativeCheckStats {
  bool ran_dead_perm = false;
  bool ran_dead_store_or_note = false;
};

std::string RunNegativeOutOfImageChecks(const RtlControlFlowGraph& flow_post,
                                        const CompilationProfile& profile,
                                        NegativeCheckStats* stats) {
  if (profile.optimize_level > 0) {
    // (1) Find an instruction with >= 2 distinct `REG_DEAD` notes and swap the first two.
    for (size_t b = 0; b < flow_post.rpo_blocks.size(); ++b) {
      const RtlBasicBlock& blk = flow_post.rpo_blocks[b];
      for (size_t i = 0; i < blk.instructions.size(); ++i) {
        if (ParseRtlLoopNoteKind(blk.instructions[i]).has_value()) {
          continue;
        }
        auto pn = ParsePatternAndNotes(blk.instructions[i]);
        if (!pn.ok()) {
          continue;
        }
        std::vector<size_t> dead_idx;
        std::vector<int> orig_order;
        for (size_t n = 0; n < pn->reg_notes.size(); ++n) {
          if (pn->reg_notes[n].kind == RtlMachineMode::kRegDead && pn->reg_notes[n].datum.IsReg()) {
            dead_idx.push_back(n);
            orig_order.push_back(pn->reg_notes[n].datum.RegNo());
          }
        }
        if (dead_idx.size() >= 2 && orig_order[0] != orig_order[1]) {
          std::swap(pn->reg_notes[dead_idx[0]], pn->reg_notes[dead_idx[1]]);
          RtlControlFlowGraph bad = flow_post;
          std::string mut_pat = CanonicalizeRtlPattern(
              FormatGccPrintRtlPatternAndNotes(pn->pattern, pn->reg_notes, pn->bracketed_notes,
                                               /*call_fusage=*/{}));
          bad.rpo_blocks[b].instructions[i] = mut_pat;
          if (i < bad.rpo_blocks[b].rtl_insns.size()) {
            bad.rpo_blocks[b].rtl_insns[i].canonical_pattern = mut_pat;
          }
          const StageStepOutput step = InvertPropagateBlockWithChoices(
              bad, profile, {}, {}, FlowDispatchMode::kGranularPropagateBlock);
          if (step.ok) {
            return absl::StrFormat("REG_DEAD permutation in B%zu[%zu] was not rejected", b, i);
          }
          if (step.conflict.failing_stage != PipelineStage::kStage8Flow) {
            return "REG_DEAD permutation conflict wrong stage";
          }
          if (step.conflict.blamed_blocks != absl::btree_set<size_t>{b}) {
            return absl::StrFormat("REG_DEAD permutation expected 1-block blame {%zu}", b);
          }
          auto bit = step.conflict.preferred_block_dead_note_orders.find(b);
          if (bit == step.conflict.preferred_block_dead_note_orders.end() ||
              !bit->second.contains(i) || bit->second.at(i) != orig_order) {
            return absl::StrFormat(
                "REG_DEAD permutation missing exact preferred_block_dead_note_orders[%zu][%zu]", b,
                i);
          }
          stats->ran_dead_perm = true;
          break;
        }
      }
      if (stats->ran_dead_perm) {
        break;
      }
    }

    // (2) Inject a dead local scalar store into a safe block -> must blame exactly 1 block
    //     and keep `blamed_pseudos` empty (purely block-local pseudo).
    std::mt19937_64 local_rng(0xD3AD5702ULL);
    if (auto site = FindSafeCorpusInsertionSite(flow_post, &local_rng); site.has_value()) {
      RtlControlFlowGraph bad = flow_post;
      const int fresh = NextFreshPseudo(bad);
      bad.sideband.max_regno = std::max(bad.sideband.max_regno, fresh + 1);
      const RtlInsn dead_insn =
          MakeRtlInsn(absl::StrFormat("(set (reg:SI %d) (const_int 777))", fresh));
      InsertInsnsAt(&bad.rpo_blocks[site->first], site->second, {dead_insn});
      const StageStepOutput step = InvertPropagateBlockWithChoices(
          bad, profile, {}, {}, FlowDispatchMode::kGranularPropagateBlock);
      if (step.ok) {
        return absl::StrFormat("Injected dead store in B%zu was not rejected", site->first);
      }
      if (step.conflict.failing_stage != PipelineStage::kStage8Flow) {
        return "Dead store conflict wrong stage";
      }
      if (step.conflict.blamed_blocks != absl::btree_set<size_t>{site->first}) {
        return absl::StrFormat("Dead store expected 1-block blame {%zu}", site->first);
      }
      if (!step.conflict.blamed_pseudos.empty()) {
        return "Dead local store must not populate blamed_pseudos";
      }
      stats->ran_dead_store_or_note = true;
    }
  } else {
    // At `-O0`, attach a stray `REG_DEAD` note to a non-call/non-note insn -> must reject
    // with minimal 1-block `ConflictWitness`.
    for (size_t b = 0; b < flow_post.rpo_blocks.size(); ++b) {
      const RtlBasicBlock& blk = flow_post.rpo_blocks[b];
      for (size_t i = 0; i < blk.instructions.size(); ++i) {
        if (ParseRtlLoopNoteKind(blk.instructions[i]).has_value()) {
          continue;
        }
        auto pn = ParsePatternAndNotes(blk.instructions[i]);
        if (!pn.ok() || pn->has_explicit_call_fusage || pn->pattern.op == RtlOp::kCall ||
            (pn->pattern.IsSet() && pn->pattern.SetSrc().op == RtlOp::kCall) ||
            (pn->pattern.IsParallel() && !pn->pattern.children.empty() &&
             (pn->pattern.children[0].op == RtlOp::kCall ||
              (pn->pattern.children[0].IsSet() &&
               pn->pattern.children[0].SetSrc().op == RtlOp::kCall)))) {
          continue;
        }
        pn->reg_notes.push_back(RtlRegNote{
            .kind = RtlMachineMode::kRegDead,
            .list_op = RtlOp::kExprList,
            .datum = RtlExpr::MakeReg(RtlMachineMode::kSi, 4),
        });
        RtlControlFlowGraph bad = flow_post;
        std::string mut_pat = CanonicalizeRtlPattern(
            FormatGccPrintRtlPatternAndNotes(pn->pattern, pn->reg_notes, pn->bracketed_notes,
                                             /*call_fusage=*/{}));
        bad.rpo_blocks[b].instructions[i] = mut_pat;
        if (i < bad.rpo_blocks[b].rtl_insns.size()) {
          bad.rpo_blocks[b].rtl_insns[i].canonical_pattern = mut_pat;
        }
        const StageStepOutput step = InvertPropagateBlockWithChoices(
            bad, profile, {}, {}, FlowDispatchMode::kGranularPropagateBlock);
        if (step.ok) {
          return absl::StrFormat("Stray -O0 REG_DEAD note in B%zu[%zu] was not rejected", b, i);
        }
        if (step.conflict.blamed_blocks != absl::btree_set<size_t>{b}) {
          return absl::StrFormat("Stray -O0 REG_DEAD expected 1-block blame {%zu}", b);
        }
        stats->ran_dead_store_or_note = true;
        break;
      }
      if (stats->ran_dead_store_or_note) {
        break;
      }
    }
  }
  return "";
}

// =============================================================================
// 6. Full Per-Seed Differential Oracle & Pre-Flow CFG Shrinker
// =============================================================================

struct OracleOutcome {
  bool failed = false;
  std::string oracle_name;
  std::string detail;
  int gran_del_total = 0;
  int gran_del_noop = 0;
  int gran_del_reg = 0;
  int gran_del_mem = 0;
  int gran_del_lib = 0;
  int life_del_total = 0;
  int life_del_noop = 0;
  int life_del_reg = 0;
  int life_del_mem = 0;
  int life_del_lib = 0;
  int choice_was0 = 0;
  int choice_noconflict = 0;
  bool dual_mode_diverged = false;
  NegativeCheckStats neg_stats;
};

void TallyDeletions(const std::vector<DeletedInsnEvent>& events, int* total, int* noop, int* reg,
                    int* mem, int* lib) {
  *total = static_cast<int>(events.size());
  *noop = 0;
  *reg = 0;
  *mem = 0;
  *lib = 0;
  for (const DeletedInsnEvent& ev : events) {
    switch (ev.reason) {
      case DeletedInsnReason::kNoopSelfMove:
        ++(*noop);
        break;
      case DeletedInsnReason::kDeadRegStore:
        ++(*reg);
        break;
      case DeletedInsnReason::kRedundantMemStore:
        ++(*mem);
        break;
      case DeletedInsnReason::kDeadLibcallSpan:
        ++(*lib);
        break;
    }
  }
}

OracleOutcome EvaluateFlowOracles(const RtlControlFlowGraph& pre_cfg,
                                  const CompilationProfile& profile, GccContext* ctx,
                                  FunctionHooks* hooks, RightInverseVerifier* verifier,
                                  bool run_negative_checks) {
  OracleOutcome out;

  // 1) Forward parity: `kGranularPropagateBlock` (`ExecuteSubfunctionBoundary`).
  const RtlControlFlowGraph live_gran =
      RunLiveGccForward(ctx, hooks, pre_cfg, profile, FlowDispatchMode::kGranularPropagateBlock);
  const absl::StatusOr<FlowPassResult> model_gran =
      flow_model::RunFlowPass(pre_cfg, profile, FlowDispatchMode::kGranularPropagateBlock);
  if (!model_gran.ok()) {
    out.failed = true;
    out.oracle_name = "fwd_granular_status";
    out.detail = std::string(model_gran.status().message());
    return out;
  }
  const RtlCfgPassComparison gran_cmp = model_gran->post_cfg.CompareAgainst(live_gran);
  if (!gran_cmp.MatchesExactly()) {
    out.failed = true;
    out.oracle_name = "fwd_granular_rtl";
    out.detail = gran_cmp.mismatch_detail;
    return out;
  }
  const FlowReplayResult gran_replay = flow_model::VerifyFlowReplay(
      pre_cfg, live_gran, profile, FlowDispatchMode::kGranularPropagateBlock);
  if (!gran_replay.exact_rtl_match || !gran_replay.exact_sideband_match) {
    out.failed = true;
    out.oracle_name = "fwd_granular_sideband";
    out.detail =
        absl::StrCat(gran_replay.first_diff_detail, " | ", gran_replay.sideband_diff_detail);
    return out;
  }
  TallyDeletions(model_gran->deleted_insns, &out.gran_del_total, &out.gran_del_noop,
                 &out.gran_del_reg, &out.gran_del_mem, &out.gran_del_lib);

  // 2) Forward parity: `kGccLifeAnalysis` (`RunLifeAnalysis` / `stupid_life_analysis`).
  const RtlControlFlowGraph live_life =
      RunLiveGccForward(ctx, hooks, pre_cfg, profile, FlowDispatchMode::kGccLifeAnalysis);
  const absl::StatusOr<FlowPassResult> model_life =
      flow_model::RunFlowPass(pre_cfg, profile, FlowDispatchMode::kGccLifeAnalysis);
  if (!model_life.ok()) {
    out.failed = true;
    out.oracle_name = "fwd_life_status";
    out.detail = std::string(model_life.status().message());
    return out;
  }
  const RtlCfgPassComparison life_cmp = model_life->post_cfg.CompareAgainst(live_life);
  if (!life_cmp.MatchesExactly()) {
    out.failed = true;
    out.oracle_name = "fwd_life_rtl";
    out.detail = life_cmp.mismatch_detail;
    return out;
  }
  const FlowReplayResult life_replay =
      flow_model::VerifyFlowReplay(pre_cfg, live_life, profile, FlowDispatchMode::kGccLifeAnalysis);
  if (!life_replay.exact_rtl_match || !life_replay.exact_sideband_match) {
    out.failed = true;
    out.oracle_name = "fwd_life_sideband";
    out.detail =
        absl::StrCat(life_replay.first_diff_detail, " | ", life_replay.sideband_diff_detail);
    return out;
  }
  TallyDeletions(model_life->deleted_insns, &out.life_del_total, &out.life_del_noop,
                 &out.life_del_reg, &out.life_del_mem, &out.life_del_lib);
  out.dual_mode_diverged = !live_gran.CompareAgainst(live_life).MatchesExactly();

  // 3) Right-inverse parity + full sideband (including `-O0` `reg_renumber`) + Choices.
  {
    SubfunctionBoundarySnapshot gran_snap;
    gran_snap.subfunction_id = SubfunctionId::kPropagateBlock;
    gran_snap.optimize_level = profile.optimize_level;
    gran_snap.c_flags = profile.c_flags;
    gran_snap.gp_symbol_sizes = profile.gp_symbol_sizes;
    gran_snap.pre_state = pre_cfg;
    gran_snap.post_state = live_gran;
    const RightInverseResult gran_ri = verifier->VerifySubfunctionBoundaryRightInverse(gran_snap);
    if (!gran_ri.matches) {
      out.failed = true;
      out.oracle_name = "ri_kPropagateBlock";
      out.detail = gran_ri.diff_detail;
      return out;
    }

    const RtlControlFlowGraph lifted_gran = lifter::InvertPropagateBlock(live_gran, profile);
    const RtlControlFlowGraph rep_gran = RunLiveGccForward(
        ctx, hooks, lifted_gran, profile, FlowDispatchMode::kGranularPropagateBlock);
    const absl::btree_set<size_t> del_heads =
        FindDeletedHeadOutputBlocks(pre_cfg, profile, FlowDispatchMode::kGranularPropagateBlock);
    auto model_rep =
        flow_model::RunFlowPass(lifted_gran, profile, FlowDispatchMode::kGranularPropagateBlock);
    if (!model_rep.ok()) {
      out.failed = true;
      out.oracle_name = "ri_gran_model_rep";
      out.detail = std::string(model_rep.status().message());
      return out;
    }
    const bool pruned_unreachable = (pre_cfg.rpo_blocks.size() > live_gran.rpo_blocks.size());
    std::string sb_err = CheckFullSidebandEqual(
        rep_gran.sideband, live_gran.sideband, /*check_reg_renumber=*/profile.optimize_level <= 0,
        del_heads, &model_rep->post_cfg.sideband, pruned_unreachable);
    if (!sb_err.empty()) {
      out.failed = true;
      out.oracle_name = "ri_gran_sideband";
      out.detail = sb_err;
      return out;
    }
  }

  {
    hooks->ApplyCompilationProfile(profile);
    const RightInverseResult life_ri = verifier->VerifyPropagateBlockRightInverse(live_life);
    if (!life_ri.matches) {
      out.failed = true;
      out.oracle_name = "ri_VerifyPropagateBlockRightInverse";
      out.detail = life_ri.diff_detail;
      return out;
    }

    const RtlControlFlowGraph lifted_life = lifter::InvertPropagateBlock(live_life, profile);
    const RtlControlFlowGraph rep_life =
        RunLiveGccForward(ctx, hooks, lifted_life, profile, FlowDispatchMode::kGccLifeAnalysis);
    const absl::btree_set<size_t> del_heads =
        FindDeletedHeadOutputBlocks(pre_cfg, profile, FlowDispatchMode::kGccLifeAnalysis);
    auto model_rep =
        flow_model::RunFlowPass(lifted_life, profile, FlowDispatchMode::kGccLifeAnalysis);
    if (!model_rep.ok()) {
      out.failed = true;
      out.oracle_name = "ri_life_model_rep";
      out.detail = std::string(model_rep.status().message());
      return out;
    }
    std::string sb_err = CheckFullSidebandEqual(rep_life.sideband, live_life.sideband,
                                                /*check_reg_renumber=*/profile.optimize_level <= 0,
                                                del_heads, &model_rep->post_cfg.sideband);
    if (!sb_err.empty()) {
      out.failed = true;
      out.oracle_name = "ri_life_sideband";
      out.detail = sb_err;
      return out;
    }
  }

  // Choice points (`alt == 0` + live GCC replay of every exposed `alt == 1`) in BOTH modes.
  for (const auto& [target_post, mode, tag] :
       {std::tuple<const RtlControlFlowGraph*, FlowDispatchMode, std::string_view>{
            &live_gran, FlowDispatchMode::kGranularPropagateBlock, "granular"},
        std::tuple<const RtlControlFlowGraph*, FlowDispatchMode, std::string_view>{
            &live_life, FlowDispatchMode::kGccLifeAnalysis, "life"}}) {
    const StageStepOutput step =
        InvertPropagateBlockWithChoices(*target_post, profile, {}, {}, mode);
    if (!step.ok) {
      out.failed = true;
      out.oracle_name = absl::StrCat("choices_", tag, "_alt0");
      out.detail = step.conflict.reason;
      return out;
    }
    for (const ChoicePoint& cp : step.choice_points) {
      if (mode == FlowDispatchMode::kGranularPropagateBlock) {
        const uint64_t kind_tag = cp.choice_id & 0xFFU;
        if (kind_tag == 1U) {
          ++out.choice_was0;
        } else if (kind_tag == 2U) {
          ++out.choice_noconflict;
        }
      }
      StageAssignments assign;
      assign[cp.choice_id] = 1;
      const StageStepOutput alt1 =
          InvertPropagateBlockWithChoices(*target_post, profile, assign, {}, mode);
      if (!alt1.ok) {
        out.failed = true;
        out.oracle_name = absl::StrCat("choices_", tag, "_alt1_", cp.debug_label);
        out.detail = alt1.conflict.reason;
        return out;
      }
      const RtlControlFlowGraph rep1 = RunLiveGccForward(ctx, hooks, alt1.cfg, profile, mode);
      const RtlCfgPassComparison cmp1 = rep1.CompareAgainst(*target_post);
      if (!cmp1.MatchesExactly()) {
        out.failed = true;
        out.oracle_name = absl::StrCat("choices_", tag, "_live_replay_", cp.debug_label);
        out.detail = cmp1.mismatch_detail;
        return out;
      }
    }
  }

  // 4) Periodic negative out-of-image mutation check.
  if (run_negative_checks) {
    std::string neg_err = RunNegativeOutOfImageChecks(live_gran, profile, &out.neg_stats);
    if (!neg_err.empty()) {
      out.failed = true;
      out.oracle_name = "negative_out_of_image_conflict";
      out.detail = neg_err;
      return out;
    }
  }

  return out;
}

RtlControlFlowGraph ShrinkFailingPreFlowCfg(
    const RtlControlFlowGraph& failing_cfg, const CompilationProfile& profile,
    absl::FunctionRef<bool(const RtlControlFlowGraph&)> still_fails) {
  return flow_model::StripFlowNotesAndSideband(GreedyShrinkRtlCfg(
      failing_cfg, profile, /*reload_completed=*/true,
      [&](const RtlControlFlowGraph& cand) {
        return still_fails(flow_model::StripFlowNotesAndSideband(cand));
      },
      /*max_passes=*/6, /*max_checks=*/96));
}

// =============================================================================
// 7. 1,000-Seed Fixed-Seed Differential Fuzz Test Suite (32 Shards)
// =============================================================================

class FlowModelFuzzTest : public ::testing::TestWithParam<int> {
 protected:
  static void SetUpTestSuite() {
    ctx = new GccContext();
    hooks = new FunctionHooks(ctx);
    provider = new FuzzPropagateBlockProvider();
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
  static FuzzPropagateBlockProvider* provider;
  static RightInverseVerifier* verifier;
};

GccContext* FlowModelFuzzTest::ctx = nullptr;
FunctionHooks* FlowModelFuzzTest::hooks = nullptr;
FuzzPropagateBlockProvider* FlowModelFuzzTest::provider = nullptr;
RightInverseVerifier* FlowModelFuzzTest::verifier = nullptr;

TEST_P(FlowModelFuzzTest, PreFlowDualModeForwardAndRightInverseParity) {
  const int seed = GetParam();
  const GeneratedFlowFuzzCase gen = GenerateFlowFuzzInput(seed, ctx, hooks);

  std::string recog_err;
  ASSERT_TRUE(ValidateCfgRecogValid(gen.pre_cfg, gen.profile, ctx, hooks, &recog_err))
      << "seed=" << seed << " (" << gen.source_label << ") failed live GCC recog: " << recog_err
      << "\nCFG:\n"
      << gen.pre_cfg.FormatSummary();

  const bool run_neg = (seed % 4) == 0;
  const OracleOutcome outcome =
      EvaluateFlowOracles(gen.pre_cfg, gen.profile, ctx, hooks, verifier, run_neg);
  if (outcome.failed) {
    const RtlControlFlowGraph shrunk =
        ShrinkFailingPreFlowCfg(gen.pre_cfg, gen.profile, [&](const RtlControlFlowGraph& cand) {
          std::string err;
          if (!ValidateCfgRecogValid(cand, gen.profile, ctx, hooks, &err)) {
            return false;
          }
          const OracleOutcome sub =
              EvaluateFlowOracles(cand, gen.profile, ctx, hooks, verifier, run_neg);
          return sub.failed && sub.oracle_name == outcome.oracle_name;
        });
    FAIL() << "seed=" << seed << " (" << gen.source_label << ", profile=" << gen.profile_label
           << ") failed oracle [" << outcome.oracle_name << "]: " << outcome.detail
           << "\n--- Shrunk pre-flow CFG (" << shrunk.rpo_blocks.size() << " blocks, "
           << shrunk.TotalInsnCount() << " insns) ---\n"
           << shrunk.FormatSummary();
  }

  RecordProperty("is_corpus", gen.is_corpus_mutated ? 1 : 0);
  RecordProperty("profile", gen.profile_label);
  RecordProperty("opt_level", gen.profile.optimize_level);
  RecordProperty("gran_del_total", outcome.gran_del_total);
  RecordProperty("gran_del_noop", outcome.gran_del_noop);
  RecordProperty("gran_del_reg", outcome.gran_del_reg);
  RecordProperty("gran_del_mem", outcome.gran_del_mem);
  RecordProperty("gran_del_lib", outcome.gran_del_lib);
  RecordProperty("life_del_total", outcome.life_del_total);
  RecordProperty("life_del_noop", outcome.life_del_noop);
  RecordProperty("life_del_reg", outcome.life_del_reg);
  RecordProperty("life_del_mem", outcome.life_del_mem);
  RecordProperty("life_del_lib", outcome.life_del_lib);
  RecordProperty("choice_was0", outcome.choice_was0);
  RecordProperty("choice_noconflict", outcome.choice_noconflict);
  RecordProperty("dual_mode_diverged", outcome.dual_mode_diverged ? 1 : 0);
  RecordProperty("neg_dead_perm", outcome.neg_stats.ran_dead_perm ? 1 : 0);
  RecordProperty("neg_dead_store_or_note", outcome.neg_stats.ran_dead_store_or_note ? 1 : 0);
}

INSTANTIATE_TEST_SUITE_P(FlowModelFuzz1000Seeds, FlowModelFuzzTest,
                         ::testing::Range(0, kNumFuzzSeeds),
                         [](const ::testing::TestParamInfo<int>& info) {
                           return absl::StrFormat("Seed%04d", info.param);
                         });

// =============================================================================
// 8. Mandatory Meta-Tests: Determinism, Coverage/Non-Triviality, & Shrinker
// =============================================================================

TEST(FlowModelFuzzMetaTest, SeedDeterminismZeroSkipCoverageAndNonTriviality) {
  const auto& profiles = GetFuzzCompilerProfiles();
  absl::btree_map<size_t, int> profile_counts;
  absl::btree_map<int, int> topology_counts;
  absl::btree_map<int, int> family_counts;
  int proc_count = 0;
  int corpus_count = 0;

  for (int seed = 0; seed < kNumFuzzSeeds; ++seed) {
    const GeneratedFlowFuzzCase gen = GenerateFlowFuzzInput(seed);
    ASSERT_FALSE(gen.pre_cfg.rpo_blocks.empty()) << "seed=" << seed;
    ASSERT_GT(gen.pre_cfg.TotalInsnCount(), 0U) << "seed=" << seed;
    ++profile_counts[gen.profile_idx];
    if (gen.is_corpus_mutated) {
      ++corpus_count;
    } else {
      ++proc_count;
      ++topology_counts[static_cast<int>(gen.topology)];
    }
    for (int f : gen.emitted_families) {
      ++family_counts[f];
    }
    // Check strict seed determinism on a deterministic sample across both generators.
    if (seed % 50 == 0) {
      const GeneratedFlowFuzzCase again = GenerateFlowFuzzInput(seed);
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
  for (int t = 0; t < kNumTopologies; ++t) {
    EXPECT_GE(topology_counts[t], 100) << "Topology " << t << " under-covered";
  }
  for (int f = 0; f < kNumConstructFamilies; ++f) {
    EXPECT_GE(family_counts[f], 100) << "Construct family " << f << " under-covered";
  }

  // Stratified live execution non-triviality check across procedural + corpus seeds:
  // verifies strictly positive deletions across all 4 reasons, both Day-1 choice point
  // kinds, dual-mode divergence, and both negative conflict witness paths.
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  FuzzPropagateBlockProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);

  int total_noop = 0;
  int total_reg = 0;
  int total_mem = 0;
  int total_lib = 0;
  int total_was0 = 0;
  int total_nc = 0;
  int total_div = 0;
  int total_neg_perm = 0;
  int total_neg_store = 0;

  std::vector<int> sample_seeds;
  for (int s = 0; s < 50; ++s) {
    sample_seeds.push_back(s * 11);  // Spans all 9 profiles, 5 topologies, 10 families.
  }
  for (int s = 0; s < 20; ++s) {
    sample_seeds.push_back(kNumProceduralSeeds + s * 17);
  }
  for (int seed : sample_seeds) {
    const GeneratedFlowFuzzCase gen = GenerateFlowFuzzInput(seed, &ctx, &hooks);
    const OracleOutcome res =
        EvaluateFlowOracles(gen.pre_cfg, gen.profile, &ctx, &hooks, &verifier, true);
    ASSERT_FALSE(res.failed) << "seed=" << seed << " [" << res.oracle_name << "]: " << res.detail;
    total_noop += res.life_del_noop;
    total_reg += res.gran_del_reg;
    total_mem += res.gran_del_mem;
    total_lib += res.gran_del_lib;
    total_was0 += res.choice_was0;
    total_nc += res.choice_noconflict;
    if (res.dual_mode_diverged) ++total_div;
    if (res.neg_stats.ran_dead_perm) ++total_neg_perm;
    if (res.neg_stats.ran_dead_store_or_note) ++total_neg_store;
  }

  EXPECT_GT(total_noop, 0);
  EXPECT_GT(total_reg, 0);
  EXPECT_GT(total_mem, 0);
  EXPECT_GT(total_lib, 0);
  EXPECT_GT(total_was0, 0);
  EXPECT_GT(total_nc, 0);
  EXPECT_GT(total_div, 0);
  EXPECT_GT(total_neg_perm, 0);
  EXPECT_GT(total_neg_store, 0);
}

TEST(FlowModelFuzzMetaTest, ShrinkerNonTrivialityReducesMultiBlockPreFlowCfg) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kFlow;
  cfg.sideband.max_regno = 92;
  cfg.rpo_blocks.resize(2);

  cfg.rpo_blocks[0].id = 0;
  cfg.rpo_blocks[0].successors = {1};
  for (int i = 0; i < 8; ++i) {
    const int val = (i == 3) ? 31415 : (i + 1);
    cfg.rpo_blocks[0].AddPatternOnly(
        absl::StrFormat("(set (reg:SI %d) (const_int %d))", 72 + i, val));
  }
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 75))");
  cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

  cfg.rpo_blocks[1].id = 1;
  cfg.rpo_blocks[1].has_label = true;
  for (int i = 0; i < 6; ++i) {
    cfg.rpo_blocks[1].AddPatternOnly(
        absl::StrFormat("(set (reg:SI %d) (const_int %d))", 82 + i, i + 100));
  }
  cfg.rpo_blocks[1].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 82))");
  cfg.rpo_blocks[1].AddPatternOnly("(use (reg/i:SI 2 v0))");

  const RtlControlFlowGraph shrunk =
      ShrinkFailingPreFlowCfg(cfg, o2, [](const RtlControlFlowGraph& cand) {
        for (const RtlBasicBlock& blk : cand.rpo_blocks) {
          for (const std::string& pat : blk.instructions) {
            auto pn = ParsePatternAndNotes(pat);
            if (pn.ok() && pn->pattern.IsSet() && pn->pattern.SetSrc().IsConstInt() &&
                pn->pattern.SetSrc().IntVal() == 31415) {
              return true;
            }
          }
        }
        return false;
      });
  EXPECT_EQ(shrunk.rpo_blocks.size(), 1U);
  EXPECT_LE(shrunk.TotalInsnCount(), 3U);
}

}  // namespace
}  // namespace rom_nom_nom::lifter
