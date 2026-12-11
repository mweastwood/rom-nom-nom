#include "lifter/invert_make_return_insns.h"

#include <cstddef>
#include <cstdint>
#include <utility>

#include "absl/status/statusor.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/reconstruct_hard_reg_liveness.h"
#include "lifter/reorg_model.h"
#include "lifter/rtl_cfg_utils.h"

namespace rom_nom_nom::lifter {
namespace {

bool IsSingleReturnInternalOrSequenceBlock(const RtlBasicBlock& blk) {
  if (blk.instructions.size() != 1) {
    return false;
  }
  auto parsed = ParsePatternAndNotes(blk.instructions[0]);
  if (!parsed.ok()) {
    return false;
  }
  const RtlExpr& expr = parsed->pattern;
  if (IsReturnExpr(expr)) {
    return true;
  }
  return expr.op == RtlOp::kSequence && !expr.children.empty() &&
         expr.children[0].op == RtlOp::kJumpInsn && !expr.children[0].children.empty() &&
         IsReturnExpr(expr.children[0].children[0]);
}

bool TrailingBlockHasExplicitLabelReference(const RtlControlFlowGraph& cfg) {
  const size_t num_blocks = cfg.rpo_blocks.size();
  const size_t last_idx = num_blocks - 1;
  for (size_t b = 0; b < num_blocks; ++b) {
    const auto& blk = cfg.rpo_blocks[b];
    for (size_t target : blk.addr_vec_targets) {
      if (target == last_idx) {
        return true;
      }
    }
    if (b + 1 != last_idx) {
      for (size_t succ : blk.successors) {
        if (succ == last_idx) {
          return true;
        }
      }
      continue;
    }
    if (blk.instructions.empty() || blk.successors.empty()) {
      continue;
    }
    auto last_parsed = ParsePatternAndNotes(blk.instructions.back());
    if (!last_parsed.ok() || !IsAnyJumpOrReturnTopExpr(last_parsed->pattern)) {
      continue;
    }
    if (blk.successors.size() == 1 && blk.successors[0] == last_idx) {
      return true;
    }
    if (blk.successors.size() >= 2) {
      bool all_last = true;
      for (size_t succ : blk.successors) {
        if (succ != last_idx) {
          all_last = false;
          break;
        }
      }
      if (all_last) {
        return true;
      }
    }
  }
  return false;
}

}  // namespace

RtlControlFlowGraph InvertMakeReturnInsns(const RtlControlFlowGraph& dbr_return_cfg_x,
                                          const CompilationProfile& profile,
                                          BlockProvenance* out_provenance) {
  if (!IsValidCfg(dbr_return_cfg_x, CfgEmptyBlockPolicy::kAllowAnyEmptyBlock)) {
    return {};
  }

  RtlControlFlowGraph out = dbr_return_cfg_x;
  BlockProvenance prov = MakeIdentityBlockProvenance(out.rpo_blocks.size());
  out.pass = RtlPassKind::kDbr;
  for (size_t b = 0; b < out.rpo_blocks.size(); ++b) {
    out.rpo_blocks[b].id = static_cast<uint32_t>(b);
    if (out.rpo_blocks[b].rtl_insns.size() != out.rpo_blocks[b].instructions.size()) {
      out.rpo_blocks[b].SyncRtlInsnsFromInstructions();
    }
  }

  // If the final basic block carries an unreferenced label (`LABEL_NUSES == 0`)
  // and would otherwise be mistaken by `RunMakeReturnInsns` for an unused
  // `end_of_function_label`, append a trailing empty `end_of_function_label`
  // block so `RunMakeReturnInsns` deletes the appended label (`reorg.c:4350-4351`)
  // and preserves `out.rpo_blocks.back().has_label`.
  //
  // Also (`reorg.c:3940-3974, 4350-4351`): if `relax_delay_slots` unpacked a
  // trailing `(sequence [(jump_insn (set (pc) (label_ref L_end))) (insn ...
  // (REG_DEAD (const_int 0)))])` and `reorg.c:4350-4351` then deleted the
  // unused trailing `end_of_function_label`, restore the empty trailing
  // `end_of_function_label` block so `InvertRelaxDelaySlots` can re-wrap the
  // deleted jump-to-end `SEQUENCE` and `RunMakeReturnInsns` deletes the
  // unreferenced trailing label back to exact parity.
  const auto& tail_blk = out.rpo_blocks.back();
  const bool tail_has_unpacked_end_jump_slot =
      RunsDbrSchedule(profile) && !tail_blk.instructions.empty() && tail_blk.successors.empty() &&
      [&]() {
        auto last_parsed = ParsePatternAndNotes(tail_blk.instructions.back());
        return last_parsed.ok() && last_parsed->pattern.op != RtlOp::kSequence &&
               !IsAnyJumpOrReturnTopExpr(last_parsed->pattern) &&
               HasRegDeadConstZeroNote(*last_parsed);
      }();
  if (tail_has_unpacked_end_jump_slot ||
      (tail_blk.has_label && !TrailingBlockHasExplicitLabelReference(out) &&
       (tail_blk.instructions.empty() ||
        BlockHasOnlyUseOrClobberInsns(tail_blk, /*skip_notes=*/false) ||
        IsSingleReturnInternalOrSequenceBlock(tail_blk)))) {
    const size_t end_block_id = out.rpo_blocks.size();
    if (!tail_blk.instructions.empty() && tail_blk.successors.empty()) {
      auto last_parsed = ParsePatternAndNotes(tail_blk.instructions.back());
      if (last_parsed.ok() && !IsAnyJumpOrReturnTopExpr(last_parsed->pattern)) {
        out.rpo_blocks.back().successors.push_back(end_block_id);
      }
    }
    RtlBasicBlock end_blk;
    end_blk.id = static_cast<uint32_t>(end_block_id);
    end_blk.has_label = true;
    out.rpo_blocks.push_back(std::move(end_blk));
    prov.push_back({});
  }

  const auto final_preds = BuildPredecessors(out);
  for (size_t b = 0; b < out.rpo_blocks.size(); ++b) {
    out.rpo_blocks[b].id = static_cast<uint32_t>(b);
    out.rpo_blocks[b].predecessors = final_preds[b];
  }
  RecomputePostReloadLiveAtStart(&out, profile);
  if (out_provenance != nullptr) {
    *out_provenance = std::move(prov);
  }
  return out;
}

RtlControlFlowGraph InvertMakeReturnInsns(const RtlControlFlowGraph& dbr_return_cfg_x) {
  const CompilationProfile default_profile{.optimize_level = 2};
  return InvertMakeReturnInsns(dbr_return_cfg_x, default_profile);
}

}  // namespace rom_nom_nom::lifter
