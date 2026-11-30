#include "lifter/mips_multi_insn_idioms.h"

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/btree_set.h"
#include "absl/types/span.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/mips_idiom_utils.h"
#include "lifter/rtl_cfg_utils.h"

namespace rom_nom_nom::lifter {
namespace {

bool IsReturnParallelTop(const RtlExpr& expr) {
  return expr.op == RtlOp::kParallel && !expr.children.empty() &&
         expr.children[0].op == RtlOp::kReturn;
}

bool ExprReadsExplicitDiReg(const RtlExpr& expr, int di_regno, bool in_dest = false) {
  if (expr.op == RtlOp::kSequence && expr.children.size() >= 2) {
    for (size_t sub = 0; sub < 2; ++sub) {
      if (!expr.children[sub].children.empty() &&
          ExprReadsExplicitDiReg(expr.children[sub].children[0], di_regno, false)) {
        return true;
      }
    }
    return false;
  }
  if (expr.op == RtlOp::kSet && expr.children.size() == 2) {
    const bool dst_mem = (expr.children[0].op == RtlOp::kMem);
    if (dst_mem && ExprReadsExplicitDiReg(expr.children[0], di_regno, false)) {
      return true;
    }
    return ExprReadsExplicitDiReg(expr.children[1], di_regno, false);
  }
  if (expr.op == RtlOp::kParallel) {
    for (const RtlExpr& elem : expr.children) {
      if (ExprReadsExplicitDiReg(elem, di_regno, false)) {
        return true;
      }
    }
    return false;
  }
  if (expr.op == RtlOp::kClobber || expr.op == RtlOp::kSubreg) {
    return false;
  }
  if (!in_dest && expr.op == RtlOp::kReg && expr.mode == RtlMachineMode::kDi &&
      expr.RegNo() == di_regno) {
    return true;
  }
  for (const RtlExpr& ch : expr.children) {
    if (ExprReadsExplicitDiReg(ch, di_regno, in_dest)) {
      return true;
    }
  }
  return false;
}

bool IsDiRegConsumedAfterRecombiningTailDelaySlot(const RtlControlFlowGraph& cfg, size_t b,
                                                  absl::Span<const RtlPatternAndNotes> tail_insns,
                                                  int dh, bool gp64, bool fp64) {
  const RtlBasicBlock& blk = cfg.rpo_blocks[b];
  const bool has_epilogue_delay = blk.successors.empty() &&
                                  cfg.sideband.epilogue_delay_pattern.has_value() &&
                                  !cfg.sideband.epilogue_delay_pattern->empty();
  bool has_seq = false;
  for (const RtlPatternAndNotes& pn : tail_insns) {
    if (pn.pattern.op == RtlOp::kSequence) {
      has_seq = true;
      break;
    }
  }
  if (!has_seq && !has_epilogue_delay) {
    return false;
  }
  RtlControlFlowGraph scratch;
  scratch.rpo_blocks.resize(1);
  std::vector<std::vector<RtlPatternAndNotes>> scratch_blocks(1);
  std::vector<RtlPatternAndNotes>& sinsns = scratch_blocks[0];
  auto insert_before_trailing_uses = [&sinsns](RtlPatternAndNotes pn) {
    size_t ins_pos = sinsns.size();
    while (ins_pos > 0 && (sinsns[ins_pos - 1].pattern.op == RtlOp::kUse ||
                           sinsns[ins_pos - 1].pattern.op == RtlOp::kClobber)) {
      --ins_pos;
    }
    sinsns.insert(sinsns.begin() + static_cast<ptrdiff_t>(ins_pos), std::move(pn));
  };
  bool pushed_epilogue_delay = false;
  for (size_t k = 0; k < tail_insns.size(); ++k) {
    const RtlExpr& pat = tail_insns[k].pattern;
    if (pat.op == RtlOp::kSequence && pat.children.size() >= 2) {
      auto head_pn = RtlPatternAndNotes::FromSequenceSubInsn(pat.children[0]);
      auto slot_pn = RtlPatternAndNotes::FromSequenceSubInsn(pat.children[1]);
      if (!head_pn.ok() || !slot_pn.ok()) {
        return false;
      }
      const bool is_call =
          pat.children[0].op == RtlOp::kCallInsn || ContainsCallInExpr(head_pn->pattern);
      if (is_call) {
        sinsns.push_back(std::move(*slot_pn));
        sinsns.push_back(std::move(*head_pn));
      } else {
        insert_before_trailing_uses(std::move(*slot_pn));
        sinsns.push_back(std::move(*head_pn));
      }
      continue;
    }
    if (has_epilogue_delay && !pushed_epilogue_delay &&
        (pat.op == RtlOp::kReturn || IsReturnParallelTop(pat) ||
         (k + 1 == tail_insns.size() && pat.op == RtlOp::kUse))) {
      auto ep_pn = ParsePatternAndNotes(*cfg.sideband.epilogue_delay_pattern);
      if (ep_pn.ok()) {
        insert_before_trailing_uses(std::move(*ep_pn));
        pushed_epilogue_delay = true;
      }
    }
    sinsns.push_back(tail_insns[k]);
  }
  if (has_epilogue_delay && !pushed_epilogue_delay) {
    auto ep_pn = ParsePatternAndNotes(*cfg.sideband.epilogue_delay_pattern);
    if (ep_pn.ok()) {
      insert_before_trailing_uses(std::move(*ep_pn));
    }
  }
  auto sync_scratch_block = [&]() {
    scratch.rpo_blocks[0].instructions.clear();
    scratch.rpo_blocks[0].instructions.reserve(sinsns.size());
    for (const RtlPatternAndNotes& pn : sinsns) {
      scratch.rpo_blocks[0].instructions.push_back(pn.ToGccPrintRtlString());
    }
    scratch.rpo_blocks[0].SyncRtlInsnsFromInstructions();
  };
  sync_scratch_block();

  const int frame_size = DetectStackFrameSize(cfg);
  absl::btree_set<int> compare_di_pairs;
  absl::btree_set<int> existing_di_regs = {dh};
  bool dummy_has_di = true;
  CollectExistingDiEvenRegs(scratch_blocks, &existing_di_regs, &dummy_has_di);
  for (int iter = 0; iter < 4; ++iter) {
    bool changed = TryFoldGp32DiMultiInsnIdiomsInBlock(
        scratch, /*b=*/0, /*mark_newly_folded_sentinel=*/false, &sinsns,
        /*compute_live_in_when_sideband_empty=*/false);
    if (changed) {
      sync_scratch_block();
      CollectExistingDiEvenRegs(scratch_blocks, &existing_di_regs, &dummy_has_di);
    }
    MipsWitnessedDiFoldOptions wit_opts;
    wit_opts.allow_noncontiguous_reg_move = true;
    wit_opts.mark_newly_folded_sentinel = false;
    if (TryFoldGp32DiWitnessedIdioms(scratch, frame_size, compare_di_pairs, existing_di_regs,
                                     wit_opts, &scratch_blocks)) {
      changed = true;
      sync_scratch_block();
    }
    if (!changed) {
      break;
    }
    CollectExistingDiEvenRegs(scratch_blocks, &existing_di_regs, &dummy_has_di);
  }

  const int dl = dh + 1;
  for (const RtlPatternAndNotes& pn : sinsns) {
    if (ExprReadsExplicitDiReg(pn.pattern, dh)) {
      return true;
    }
    MipsHardRegSet defs;
    MipsHardRegSet uses;
    CollectHardRegDefsAndUses(pn.pattern, gp64, fp64, &defs, &uses);
    if (defs.Test(dh) || defs.Test(dl) || ContainsCallInExpr(pn.pattern)) {
      break;
    }
  }
  return false;
}

}  // namespace

void RestoreStage0DbrNoConflictExtendClobbers(RtlControlFlowGraph* cfg, bool gp64, bool fp64,
                                              bool runs_sched2, const CompilationProfile* profile) {
  RestoreNoConflictExtendClobbersWithTailCheck(
      cfg, gp64, fp64, runs_sched2, IsDiRegConsumedAfterRecombiningTailDelaySlot, profile);
}

}  // namespace rom_nom_nom::lifter
