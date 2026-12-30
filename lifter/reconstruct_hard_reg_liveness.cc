#include "lifter/reconstruct_hard_reg_liveness.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/btree_set.h"
#include "core/compiler_flags.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/hard_reg_dataflow.h"
#include "lifter/mips_reg_alloc_common.h"
#include "lifter/reorg_model.h"
#include "lifter/rtl_cfg_utils.h"
#include "lifter/sched_stage0_attribution.h"

namespace rom_nom_nom::lifter {
namespace {

using RegMask = HardRegMask;

template <typename Fn>
void ForEachCfgSucc(const RtlBasicBlock& blk, size_t nb, Fn&& fn) {
  for (size_t succ : blk.successors) {
    if (succ < nb) fn(succ);
  }
  for (size_t target : blk.addr_vec_targets) {
    if (target < nb &&
        std::find(blk.successors.begin(), blk.successors.end(), target) == blk.successors.end()) {
      fn(target);
    }
  }
}

const RtlExpr* ExtractPredecessorExitTailReturnSet(const std::vector<HardRegInsnSummary>& p_sums,
                                                   bool is_fallthrough_pred) {
  if (p_sums.empty()) return nullptr;
  size_t last_active_idx = p_sums.size();
  for (size_t rev = p_sums.size(); rev > 0; --rev) {
    const HardRegInsnSummary& s = p_sums[rev - 1];
    if (s.valid && (s.is_sequence || !s.single.is_note_or_pseudo)) {
      last_active_idx = rev - 1;
      break;
    }
  }
  if (last_active_idx >= p_sums.size()) return nullptr;
  const HardRegInsnSummary& last_s = p_sums[last_active_idx];
  if (last_s.is_sequence) {
    if (last_s.is_call_seq || !IsSimpleUncondJumpExpr(last_s.head_pn.pattern)) return nullptr;
    if (last_s.slot_pn.pattern.IsSet() && last_s.slot_pn.pattern.SetDest().IsReg()) {
      const int sr = last_s.slot_pn.pattern.SetDest().RegNo();
      if (sr == 2 || sr == 32) return &last_s.slot_pn.pattern;
    }
    if ((last_s.slot.defs & kRetCandMask) != 0) return nullptr;
    for (size_t rev = last_active_idx; rev > 0; --rev) {
      const HardRegInsnSummary& prev = p_sums[rev - 1];
      if (!prev.valid || (!prev.is_sequence && prev.single.is_note_or_pseudo)) continue;
      return prev.is_sequence ? nullptr : &prev.top_pn.pattern;
    }
    return nullptr;
  }
  if (IsSimpleUncondJumpExpr(last_s.top_pn.pattern)) {
    for (size_t rev = last_active_idx; rev > 0; --rev) {
      const HardRegInsnSummary& prev = p_sums[rev - 1];
      if (!prev.valid || (!prev.is_sequence && prev.single.is_note_or_pseudo)) continue;
      return prev.is_sequence ? nullptr : &prev.top_pn.pattern;
    }
    return nullptr;
  }
  return is_fallthrough_pred ? &last_s.top_pn.pattern : nullptr;
}

RegMask GetSuppressedSharedReturnExitMaskInPostDbr(const RtlControlFlowGraph& cfg,
                                                   const HardRegDataflowResult& df,
                                                   const CompilationProfile& profile) {
  const size_t n_blocks = cfg.rpo_blocks.size();
  if (n_blocks < 3) return 0;
  const size_t exit_b = n_blocks - 1;
  if (!df.can_exit[exit_b] || !cfg.rpo_blocks[exit_b].successors.empty() ||
      !cfg.rpo_blocks[exit_b].addr_vec_targets.empty() || df.uses_epilogue_delay_at_exit[exit_b]) {
    return 0;
  }
  std::vector<size_t> exit_preds;
  for (size_t b = 0; b + 1 < n_blocks; ++b) {
    for (size_t sb : cfg.rpo_blocks[b].successors) {
      if (sb == exit_b) exit_preds.push_back(b);
    }
  }
  if (exit_preds.size() < 2 || exit_preds.back() != exit_b - 1) return 0;

  int common_ret_hr = -1;
  RtlMachineMode common_ret_mode = RtlMachineMode::kNone;
  for (size_t pb : exit_preds) {
    if (cfg.rpo_blocks[pb].successors.size() != 1 || cfg.rpo_blocks[pb].successors[0] != exit_b ||
        !cfg.rpo_blocks[pb].addr_vec_targets.empty()) {
      return 0;
    }
    const RtlExpr* set_pat =
        ExtractPredecessorExitTailReturnSet(df.block_summaries[pb], pb + 1 == exit_b);
    if (set_pat == nullptr || !set_pat->IsSet() || !set_pat->SetDest().IsReg()) return 0;
    const int r = set_pat->SetDest().RegNo();
    const RtlMachineMode m = set_pat->SetDest().mode;
    const bool valid_scalar_ret =
        (r == 2 && (m == RtlMachineMode::kSi || m == RtlMachineMode::kDi)) ||
        (r == 32 && (m == RtlMachineMode::kSf || m == RtlMachineMode::kDf));
    if (!valid_scalar_ret) return 0;
    if (common_ret_hr < 0) {
      common_ret_hr = r;
      common_ret_mode = m;
    } else if (common_ret_hr != r || common_ret_mode != m) {
      return 0;
    }
  }

  const int ret_span =
      std::max(1, MipsHardRegNregs(common_ret_hr, common_ret_mode, df.gp64, df.fp64));
  RegMask ret_mask = 0;
  for (int k = 0; k < ret_span; ++k) ret_mask |= (RegMask{1} << (common_ret_hr + k));
  for (const HardRegInsnSummary& es : df.block_summaries[exit_b]) {
    if (!es.valid) continue;
    const RegMask edefs = es.is_sequence ? (es.head.defs | es.slot.defs) : es.single.defs;
    if ((edefs & ret_mask) != 0) return 0;
  }

  if (!sched_model::HasStage0DeletedSharedReturnMoveWitness(cfg, profile, common_ret_hr,
                                                            common_ret_mode)) {
    return 0;
  }
  return ret_mask;
}

void PropagateExitReturnNeedMasks(RtlControlFlowGraph* cfg, const HardRegDataflowResult& df,
                                  const CompilationProfile& profile, RegMask exit_ret_mask,
                                  bool attach_notes, std::vector<RegMask>* ret_need_in,
                                  std::vector<RegMask>* ret_need_out) {
  const size_t n_blocks = cfg->rpo_blocks.size();
  ret_need_in->assign(n_blocks, 0);
  ret_need_out->assign(n_blocks, 0);
  if (exit_ret_mask == 0) return;

  if (df.has_epilogue_delay && cfg->sideband.epilogue_delay_pattern.has_value()) {
    auto ep_pn = ParsePatternAndNotes(*cfg->sideband.epilogue_delay_pattern);
    if (ep_pn.ok() &&
        MarkExitReachingReturnSetsInExpr(&ep_pn->pattern, exit_ret_mask, df.gp64, df.fp64)) {
      cfg->sideband.epilogue_delay_pattern = ep_pn->ToGccPrintRtlString();
    }
  }
  auto has_fallthrough_edge = [&](size_t b) -> bool {
    if (b + 1 >= n_blocks) return false;
    const auto& succs = cfg->rpo_blocks[b].successors;
    return std::find(succs.begin(), succs.end(), b + 1) != succs.end();
  };
  auto taken_also_goes_to_ft = [&](size_t b) -> bool {
    if (b + 1 >= n_blocks) return false;
    const auto& succs = cfg->rpo_blocks[b].successors;
    return !succs.empty() &&
           std::all_of(succs.begin(), succs.end(), [b](size_t s) { return s == b + 1; });
  };

  const RegMask suppressed_exit_ret_mask =
      attach_notes ? GetSuppressedSharedReturnExitMaskInPostDbr(*cfg, df, profile) : RegMask{0};
  bool changed_ret = true;
  while (changed_ret) {
    changed_ret = false;
    for (size_t rev = n_blocks; rev > 0; --rev) {
      const size_t b = rev - 1;
      RegMask out_need = 0;
      if (df.can_exit[b]) {
        const RegMask blk_exit_ret =
            (b + 1 == n_blocks) ? (exit_ret_mask & ~suppressed_exit_ret_mask) : exit_ret_mask;
        out_need |= df.uses_epilogue_delay_at_exit[b] ? (blk_exit_ret & ~df.epilogue_delay.defs)
                                                      : blk_exit_ret;
      }
      for (size_t sb : cfg->rpo_blocks[b].successors) {
        if (sb < n_blocks) out_need |= (*ret_need_in)[sb];
      }
      (*ret_need_out)[b] = out_need;
      RegMask cur_need = out_need;
      for (auto it = df.block_summaries[b].rbegin(); it != df.block_summaries[b].rend(); ++it) {
        if (!it->valid) continue;
        if (it->is_sequence) {
          if (it == df.block_summaries[b].rbegin() && it->is_annulled_target_seq &&
              has_fallthrough_edge(b)) {
            RegMask taken_need = df.can_exit[b] ? exit_ret_mask : 0;
            for (size_t sb : cfg->rpo_blocks[b].successors) {
              if ((sb != b + 1 || taken_also_goes_to_ft(b)) && sb < n_blocks) {
                taken_need |= (*ret_need_in)[sb];
              }
            }
            cur_need =
                ((taken_need & ~(it->slot.defs | it->slot.explicit_sets)) | (*ret_need_in)[b + 1]) &
                ~(it->head.defs | it->head.explicit_sets);
          } else {
            cur_need &=
                ~(it->slot.defs | it->slot.explicit_sets | it->head.defs | it->head.explicit_sets);
          }
        } else {
          cur_need &= ~(it->single.defs | it->single.explicit_sets);
        }
      }
      if (cur_need != (*ret_need_in)[b]) {
        (*ret_need_in)[b] = cur_need;
        changed_ret = true;
      }
    }
  }
}

// Mirrors `rtlanal.c:332-386` (`reg_referenced_p`) used by `reorg.c:2298`
// (`update_reg_dead_notes`): true iff `body` reads any hard register overlapping
// `reg_x` (including partial `SUBREG` / `MEM` address in `SET_DEST`).
bool RegReferencedInBody(const RtlExpr& reg_x, const RtlExpr& body, bool gp64, bool fp64) {
  if (!reg_x.IsHardReg() || reg_x.IsArgPointerReg()) return false;
  const RegMask x_mask = HardRegBitMask(reg_x.RegNo(), reg_x.mode, gp64, fp64);
  if (x_mask == 0) return false;
  auto overlaps_expr = [&](const RtlExpr& e) -> bool {
    bool hit = false;
    e.Visit([&](const RtlExpr& node) {
      if (!hit && node.IsHardReg() && !node.IsArgPointerReg()) {
        if ((HardRegBitMask(node.RegNo(), node.mode, gp64, fp64) & x_mask) != 0) {
          hit = true;
        }
      }
    });
    return hit;
  };
  switch (body.op) {
    case RtlOp::kSet: {
      if (body.children.size() < 2) return false;
      if (overlaps_expr(body.SetSrc())) return true;
      const RtlExpr& dst = body.SetDest();
      if (dst.op == RtlOp::kCc0 || dst.op == RtlOp::kPc || dst.IsReg()) return false;
      if (dst.IsSubreg() && !dst.children.empty() && dst.children[0].IsHardReg()) {
        const int inner_r = dst.children[0].RegNo();
        if (MipsHardRegNregs(inner_r, dst.mode, gp64, fp64) ==
            MipsHardRegNregs(inner_r, dst.children[0].mode, gp64, fp64)) {
          return false;
        }
      }
      return overlaps_expr(dst);
    }
    case RtlOp::kParallel:
      for (const RtlExpr& ch : body.children) {
        if (RegReferencedInBody(reg_x, ch, gp64, fp64)) return true;
      }
      return false;
    case RtlOp::kClobber:
      return false;
    default:
      return overlaps_expr(body);
  }
}

void InsertTrailingReturnValueUseIfNeeded(RtlControlFlowGraph* cfg, const HardRegDataflowResult& df,
                                          RegMask exit_ret_mask, bool attach_notes,
                                          const CompilationProfile& profile,
                                          bool* stolen_by_ret_seq_out) {
  if (stolen_by_ret_seq_out != nullptr) *stolen_by_ret_seq_out = false;
  const size_t n_blocks = cfg->rpo_blocks.size();
  if (exit_ret_mask == 0 || !df.can_exit[n_blocks - 1] || HasExistingReturnUse(*cfg)) return;
  bool saw_r2_di = false;
  bool saw_f0_df = false;
  auto inspect_ret_modes = [&](const RtlExpr& expr) {
    expr.Visit([&](const RtlExpr& node) {
      if (node.IsReg() && node.flags.integrated) {
        if (node.RegNo() == 2 && node.mode == RtlMachineMode::kDi) {
          saw_r2_di = true;
        } else if (node.RegNo() == 32 && node.mode == RtlMachineMode::kDf) {
          saw_f0_df = true;
        }
      }
    });
  };
  if (cfg->sideband.epilogue_delay_pattern.has_value()) {
    if (auto ep_pn = ParsePatternAndNotes(*cfg->sideband.epilogue_delay_pattern); ep_pn.ok()) {
      inspect_ret_modes(ep_pn->pattern);
    }
  }
  for (const auto& blk : cfg->rpo_blocks) {
    for (const std::string& pat : blk.instructions) {
      if (auto parsed = ParsePatternAndNotes(pat); parsed.ok()) inspect_ret_modes(parsed->pattern);
    }
  }

  int ret_regno = -1;
  RtlMachineMode ret_mode = RtlMachineMode::kSi;
  if ((exit_ret_mask & ((RegMask{1} << 2) | (RegMask{1} << 3))) != 0) {
    ret_regno = 2;
    ret_mode = (((exit_ret_mask & (RegMask{1} << 3)) != 0) || saw_r2_di) ? RtlMachineMode::kDi
                                                                         : RtlMachineMode::kSi;
  } else if ((exit_ret_mask & ((RegMask{1} << 32) | (RegMask{1} << 33))) != 0) {
    ret_regno = 32;
    ret_mode = (((exit_ret_mask & (RegMask{1} << 33)) != 0) || saw_f0_df) ? RtlMachineMode::kDf
                                                                          : RtlMachineMode::kSf;
  }
  if (ret_regno < 0) return;

  const RtlExpr ret_reg = RtlExpr::MakeReg(ret_mode, ret_regno, RtlFlags{.integrated = true});
  RtlBasicBlock& last_blk = cfg->rpo_blocks[n_blocks - 1];
  bool ends_with_ret_jump = false;
  bool ends_with_ret_seq = false;
  bool stolen_by_ret_seq = false;
  const bool emit_use_dead_note = attach_notes && !IsUnoptimizedProfile(&profile);
  if (!last_blk.instructions.empty()) {
    auto last_parsed = ParsePatternAndNotes(last_blk.instructions.back());
    ends_with_ret_jump = last_parsed.ok() && IsReturnJumpPattern(last_parsed->pattern);
    ends_with_ret_seq = ends_with_ret_jump && last_parsed->pattern.op == RtlOp::kSequence;
    // Mirrors `reorg.c:2283-2306` (`update_reg_dead_notes`): when `reorg` moves
    // an instruction referencing `ret_reg` past `(use (reg/i:M ret_reg))` into
    // `(return)`'s delay slot, it steals `(REG_DEAD (reg/i:M ret_reg))` off the
    // `USE` onto the delay-slot insn (zeroed to `(const_int 0)` by
    // `emit_delay_sequence`). Otherwise (`flow.c:2505-2534`), the `USE` retains
    // `(expr_list:REG_DEAD (reg/i:M ret_reg) (nil))` through `.12.dbr`.
    if (emit_use_dead_note && ends_with_ret_seq && last_parsed->pattern.children.size() >= 2) {
      auto slot_pn = RtlPatternAndNotes::FromSequenceSubInsn(last_parsed->pattern.children[1]);
      if (slot_pn.ok() && RegReferencedInBody(ret_reg, slot_pn->pattern, df.gp64, df.fp64)) {
        stolen_by_ret_seq = true;
      }
    }
  }
  std::string use_sexpr;
  if (emit_use_dead_note && !stolen_by_ret_seq) {
    const std::vector<RtlRegNote> use_notes = {RtlRegNote{
        .kind = RtlMachineMode::kRegDead,
        .list_op = RtlOp::kExprList,
        .datum = ret_reg,
    }};
    use_sexpr = FormatGccPrintRtlPatternAndNotes(RtlExpr::MakeUse(ret_reg), use_notes,
                                                 /*bracketed_notes=*/{}, /*call_fusage=*/{});
  } else {
    use_sexpr = RtlExpr::MakeUse(ret_reg).ToGccPrintRtlString();
  }
  if (stolen_by_ret_seq_out != nullptr) *stolen_by_ret_seq_out = stolen_by_ret_seq;
  bool all_jumpers_to_last_are_annulled_non_t1_steals = false;
  if (ends_with_ret_jump && !ends_with_ret_seq && last_blk.has_label && n_blocks >= 2) {
    const RtlBasicBlock& prev_check = cfg->rpo_blocks[n_blocks - 2];
    RtlExpr prev_last_active_pat;
    bool has_prev_last_active = false;
    for (size_t k = prev_check.instructions.size(); k > 0;) {
      --k;
      auto pk = ParsePatternAndNotes(prev_check.instructions[k]);
      if (pk.ok() && pk->pattern.op != RtlOp::kNote && pk->pattern.op != RtlOp::kUse &&
          pk->pattern.op != RtlOp::kClobber) {
        prev_last_active_pat = pk->pattern;
        has_prev_last_active = true;
        break;
      }
    }
    bool saw_jumper = false;
    bool all_annulled = true;
    for (size_t pb = 0; pb + 1 < n_blocks; ++pb) {
      const auto& pblk = cfg->rpo_blocks[pb];
      if (std::find(pblk.addr_vec_targets.begin(), pblk.addr_vec_targets.end(), n_blocks - 1) !=
          pblk.addr_vec_targets.end()) {
        all_annulled = false;
        break;
      }
      if (std::find(pblk.successors.begin(), pblk.successors.end(), n_blocks - 1) ==
          pblk.successors.end()) {
        continue;
      }
      if (pb + 1 == n_blocks - 1 && pblk.successors.size() == 1) {
        bool p_ends_jump = false;
        if (!pblk.instructions.empty()) {
          auto plast = ParsePatternAndNotes(pblk.instructions.back());
          p_ends_jump = plast.ok() && IsAnyControlTransferPattern(plast->pattern);
        }
        if (!p_ends_jump) continue;
      }
      saw_jumper = true;
      bool is_non_t1_annulled_seq = false;
      if (!pblk.instructions.empty()) {
        auto plast = ParsePatternAndNotes(pblk.instructions.back());
        if (plast.ok() && plast->pattern.op == RtlOp::kSequence &&
            plast->pattern.children.size() == 2 &&
            plast->pattern.children[0].op == RtlOp::kJumpInsn &&
            plast->pattern.children[0].flags.unchanging &&
            plast->pattern.children[1].flags.in_struct) {
          auto pslot = RtlPatternAndNotes::FromSequenceSubInsn(plast->pattern.children[1]);
          if (pslot.ok() && (!has_prev_last_active || !(pslot->pattern == prev_last_active_pat))) {
            is_non_t1_annulled_seq = true;
          }
        }
      }
      if (!is_non_t1_annulled_seq) {
        all_annulled = false;
        break;
      }
    }
    all_jumpers_to_last_are_annulled_non_t1_steals = saw_jumper && all_annulled;
  }

  bool inserted_use = false;
  if (!attach_notes && last_blk.has_label && last_blk.instructions.empty() &&
      last_blk.successors.empty() && n_blocks >= 2) {
    // At `-O0` (`stmt.c:2530-2584`), emit `(use (reg/i:M ret_hr))` directly in
    // each returning predecessor block so `return_label:` remains empty.
    auto expr_sets_integrated_ret = [&](const RtlExpr& expr) -> bool {
      bool found = false;
      auto check_elem = [&](const RtlExpr& elem) {
        if (elem.IsSet() && elem.SetDest().IsReg() && elem.SetDest().flags.integrated &&
            elem.SetDest().RegNo() == ret_regno) {
          found = true;
        }
      };
      if (expr.op == RtlOp::kParallel) {
        for (const RtlExpr& c : expr.children) check_elem(c);
      } else {
        check_elem(expr);
      }
      return found;
    };
    for (size_t pb = 0; pb + 1 < n_blocks; ++pb) {
      RtlBasicBlock& pblk = cfg->rpo_blocks[pb];
      if (std::find(pblk.successors.begin(), pblk.successors.end(), n_blocks - 1) ==
          pblk.successors.end()) {
        continue;
      }
      bool has_ret_set = false;
      for (const std::string& s : pblk.instructions) {
        if (auto p = ParsePatternAndNotes(s); p.ok() && expr_sets_integrated_ret(p->pattern)) {
          has_ret_set = true;
          break;
        }
      }
      if (!has_ret_set) continue;
      bool p_ends_jump = false;
      if (!pblk.instructions.empty()) {
        auto plast = ParsePatternAndNotes(pblk.instructions.back());
        p_ends_jump = plast.ok() && IsAnyControlTransferPattern(plast->pattern);
      }
      if (p_ends_jump) {
        pblk.instructions.insert(pblk.instructions.end() - 1, use_sexpr);
      } else {
        pblk.instructions.push_back(use_sexpr);
      }
      pblk.SyncRtlInsnsFromInstructions();
      inserted_use = true;
    }
  }
  if (!inserted_use) {
    bool last_blk_is_bare_return = ends_with_ret_jump && !ends_with_ret_seq;
    if (last_blk_is_bare_return) {
      for (size_t k = 0; k + 1 < last_blk.instructions.size(); ++k) {
        auto pk = ParsePatternAndNotes(last_blk.instructions[k]);
        if (!pk.ok() || pk->pattern.op != RtlOp::kNote) {
          last_blk_is_bare_return = false;
          break;
        }
      }
    }
    if (last_blk_is_bare_return && last_blk.has_label &&
        !all_jumpers_to_last_are_annulled_non_t1_steals) {
      if (n_blocks >= 2) {
        RtlBasicBlock& prev_blk = cfg->rpo_blocks[n_blocks - 2];
        const bool has_edge_to_last =
            std::find(prev_blk.successors.begin(), prev_blk.successors.end(), n_blocks - 1) !=
            prev_blk.successors.end();
        bool prev_ends_with_jump = false;
        if (!prev_blk.instructions.empty()) {
          auto prev_last = ParsePatternAndNotes(prev_blk.instructions.back());
          prev_ends_with_jump = prev_last.ok() && IsAnyControlTransferPattern(prev_last->pattern);
        }
        if (has_edge_to_last && prev_blk.successors.size() == 1 && !prev_ends_with_jump) {
          prev_blk.instructions.push_back(std::move(use_sexpr));
          prev_blk.SyncRtlInsnsFromInstructions();
          inserted_use = true;
        } else if (has_edge_to_last && prev_blk.addr_vec_targets.empty() &&
                   prev_blk.successors.size() >= 2 &&
                   (prev_blk.successors.size() != 2 ||
                    prev_blk.successors[0] != prev_blk.successors[1])) {
          const size_t insert_idx = n_blocks - 1;
          RtlBasicBlock use_blk;
          use_blk.id = static_cast<uint32_t>(insert_idx);
          use_blk.has_label = false;
          use_blk.instructions = {std::move(use_sexpr)};
          use_blk.successors = {insert_idx + 1};
          use_blk.SyncRtlInsnsFromInstructions();
          InsertBlockAt(cfg, insert_idx, std::move(use_blk));
          auto& cond_succs = cfg->rpo_blocks[insert_idx - 1].successors;
          if (!cond_succs.empty()) {
            if (cond_succs[0] == insert_idx + 1 && cond_succs.back() != insert_idx + 1) {
              cond_succs[0] = insert_idx;
            } else {
              cond_succs.back() = insert_idx;
            }
          }
          inserted_use = true;
        }
      }
    } else if (ends_with_ret_jump) {
      last_blk.instructions.insert(last_blk.instructions.end() - 1, std::move(use_sexpr));
      last_blk.SyncRtlInsnsFromInstructions();
      inserted_use = true;
    } else {
      bool last_ends_with_jump = false;
      if (!last_blk.instructions.empty()) {
        auto last_parsed = ParsePatternAndNotes(last_blk.instructions.back());
        last_ends_with_jump = last_parsed.ok() && IsAnyControlTransferPattern(last_parsed->pattern);
      }
      if (last_ends_with_jump) {
        const size_t end_idx = cfg->rpo_blocks.size();
        RtlBasicBlock use_blk;
        use_blk.id = static_cast<uint32_t>(end_idx);
        use_blk.has_label = false;
        use_blk.instructions = {std::move(use_sexpr)};
        use_blk.SyncRtlInsnsFromInstructions();
        last_blk.successors.push_back(end_idx);
        cfg->rpo_blocks.push_back(std::move(use_blk));
      } else {
        last_blk.instructions.push_back(std::move(use_sexpr));
        last_blk.SyncRtlInsnsFromInstructions();
      }
      inserted_use = true;
    }
  }

  if (inserted_use && attach_notes) {
    const HardRegDataflowResult updated_df = RunHardRegDataflow(*cfg, &profile);
    WriteLiveInToSideband(updated_df, cfg);
  }
}

RegMask ComputeGlobalExplicitRegMaskForAtFix(const RtlControlFlowGraph& cfg,
                                             const HardRegDataflowResult& df, RegMask exit_ret_mask,
                                             bool has_at_fix_clobber) {
  RegMask global_explicit_reg_mask =
      exit_ret_mask | df.epilogue_delay.defs | df.epilogue_delay.uses;
  if (!has_at_fix_clobber) return global_explicit_reg_mask;
  const size_t n_blocks = cfg.rpo_blocks.size();
  auto is_sp_based_mem = [](const RtlExpr& m) {
    if (!m.IsMem() || m.children.empty()) return false;
    const RtlExpr& a = m.children[0];
    if (a.IsReg() && a.RegNo() == 29) return true;
    return a.op == RtlOp::kPlus && a.children.size() == 2 && a.children[0].IsReg() &&
           a.children[0].RegNo() == 29 && a.children[1].IsConstInt();
  };
  auto is_sp_decrement = [](const RtlExpr& pat) {
    return pat.IsSet() && pat.SetDest().IsReg() && pat.SetDest().RegNo() == 29 &&
           pat.SetSrc().op == RtlOp::kPlus && pat.SetSrc().children.size() == 2 &&
           pat.SetSrc().children[0].IsReg() && pat.SetSrc().children[0].RegNo() == 29 &&
           pat.SetSrc().children[1].IsConstInt() && pat.SetSrc().children[1].int_val < 0;
  };
  bool b0_has_sp_dec = false;
  if (n_blocks > 0) {
    for (const HardRegInsnSummary& isum : df.block_summaries[0]) {
      if (!isum.valid) continue;
      if (isum.is_sequence) {
        if (is_sp_decrement(isum.head_pn.pattern) || is_sp_decrement(isum.slot_pn.pattern)) {
          b0_has_sp_dec = true;
          break;
        }
      } else if (is_sp_decrement(isum.top_pn.pattern)) {
        b0_has_sp_dec = true;
        break;
      }
    }
  }
  auto is_di_earlyclobber_op = [](RtlOp op) -> bool {
    return op == RtlOp::kPlus || op == RtlOp::kMinus || op == RtlOp::kNeg || op == RtlOp::kAshift ||
           op == RtlOp::kAshiftrt || op == RtlOp::kLshiftrt;
  };
  auto is_di_scratch_pair = [](const RtlExpr& e) -> bool {
    const int r = e.IsHardReg() ? e.RegNo() : -1;
    return r >= 2 && r <= 24 && (r % 2) == 0 && e.mode == RtlMachineMode::kDi && !e.flags.volatil &&
           !e.flags.integrated;
  };
  auto is_dead_di_mem_store = [](const RtlExpr& p, int r, RegMask live_after_p) -> bool {
    return p.IsSet() && p.SetDest().IsMem() && p.SetDest().mode == RtlMachineMode::kDi &&
           p.SetSrc().IsHardReg() && p.SetSrc().mode == RtlMachineMode::kDi &&
           p.SetSrc().RegNo() == r && !p.SetDest().ContainsReg(r) &&
           !p.SetDest().ContainsReg(r + 1) && (live_after_p & (RegMask{3} << r)) == 0;
  };
  auto collect_non_clobber_reg_mask = [&](const RtlExpr& pat) -> RegMask {
    RegMask m = 0;
    for (const RtlExpr& ch : pat.children) {
      if (ch.op == RtlOp::kClobber) continue;
      ch.Visit([&](const RtlExpr& n) {
        if (!n.IsHardReg() || n.IsArgPointerReg() || n.RegNo() < 0 || n.RegNo() >= 64) return;
        const int r = n.RegNo();
        const int nw = std::max(1, MipsHardRegNregs(r, n.mode, df.gp64, df.fp64));
        for (int k = 0; k < nw && r + k < 64; ++k) m |= (RegMask{1} << (r + k));
      });
    }
    return m;
  };
  auto is_match_scratch_parallel = [&](const RtlExpr& pat) -> bool {
    if (pat.op != RtlOp::kParallel || pat.children.size() < 2 || !pat.children[0].IsSet()) {
      return false;
    }
    bool has_asm = false;
    pat.Visit([&](const RtlExpr& n) {
      if (n.op == RtlOp::kAsmOperands || n.op == RtlOp::kAsmInput) has_asm = true;
    });
    const RtlExpr& s = pat.children[0];
    return !has_asm &&
           !(s.SetDest().mode == RtlMachineMode::kDi && s.SetSrc().mode == RtlMachineMode::kDi &&
             is_di_earlyclobber_op(s.SetSrc().op));
  };
  for (size_t b = 0; b < n_blocks; ++b) {
    const auto& sums = df.block_summaries[b];
    // Precompute post-liveness to exclude post-reload-only GPR scratch pairs
    // (`reload1.c:3606-3700` `order_regs_for_reload` runs on pre-reload `hard_reg_n_uses`).
    std::vector<RegMask> live_after(sums.size(), 0);
    std::vector<RegMask> ignore_mask(sums.size(), 0);
    if (!df.gp64) {
      RegMask cur_live = df.live_out[b];
      for (size_t rev = sums.size(); rev > 0; --rev) {
        const size_t i = rev - 1;
        live_after[i] = cur_live;
        const HardRegInsnSummary& s = sums[i];
        if (!s.valid) continue;
        if (!s.is_sequence) {
          cur_live = (cur_live & ~s.single.defs) | s.single.uses;
        } else if (s.is_call_seq) {
          cur_live = (((cur_live & ~s.head.defs) | s.head.uses) & ~s.slot.defs) | s.slot.uses;
        } else {
          const RegMask bs = (cur_live & ~s.slot.defs) | s.slot.uses;
          cur_live =
              (((s.is_annulled_target_seq ? (cur_live | bs) : bs) & ~s.head.defs) | s.head.uses);
        }
      }
      for (size_t i = 0; i + 1 < sums.size(); ++i) {
        if (!sums[i].valid || sums[i].is_sequence || !sums[i + 1].valid ||
            sums[i + 1].is_sequence) {
          continue;
        }
        const RtlExpr& p0 = sums[i].top_pn.pattern;
        const RtlExpr& p1 = sums[i + 1].top_pn.pattern;
        // 1) 32-bit `DImode` zero-to-`MEM` reload pair.
        if (p0.IsSet() && is_di_scratch_pair(p0.SetDest()) && p0.SetSrc().IsConstInt() &&
            p0.SetSrc().int_val == 0) {
          const int r = p0.SetDest().RegNo();
          if (is_dead_di_mem_store(p1, r, live_after[i + 1])) {
            ignore_mask[i] |= (RegMask{3} << r);
            ignore_mask[i + 1] |= (RegMask{3} << r);
          }
        }
        // 2) `mulsidi3`/`umulsidi3` `HI:LO` -> GPR -> `MEM` output-reload copy.
        if (i + 2 < sums.size() && sums[i + 2].valid && !sums[i + 2].is_sequence &&
            p0.op == RtlOp::kParallel && !p0.children.empty() && p0.children[0].IsSet() &&
            p0.children[0].SetDest().IsHardReg() && p0.children[0].SetDest().RegNo() == 64 &&
            p0.children[0].SetDest().mode == RtlMachineMode::kDi &&
            p0.children[0].SetSrc().op == RtlOp::kMult && p1.IsSet() &&
            is_di_scratch_pair(p1.SetDest()) && p1.SetSrc().IsHardReg() &&
            p1.SetSrc().RegNo() == 64 && p1.SetSrc().mode == RtlMachineMode::kDi) {
          const int r = p1.SetDest().RegNo();
          if (is_dead_di_mem_store(sums[i + 2].top_pn.pattern, r, live_after[i + 2])) {
            ignore_mask[i + 1] |= (RegMask{3} << r);
            ignore_mask[i + 2] |= (RegMask{3} << r);
          }
        }
        // 2b) `smulsi3_highpart`/`umulsi3_highpart`/`mulsi3_internal` `SImode`
        // `HI`/`LO` (`64`/`65`) secondary output reload (`64/65 -> GPR -> $fp
        // spill_stack_slot`) and matching dead-after-consumer input reload
        // (`reload1.c:3442-3500, 3606-3700`).
        auto extract_fp_si_mem_off = [](const RtlExpr& mem, int64_t* out_off) -> bool {
          if (!mem.IsMem() || mem.mode != RtlMachineMode::kSi || mem.flags.volatil ||
              mem.children.size() != 1) {
            return false;
          }
          const RtlExpr& a = mem.children[0];
          if (a.op == RtlOp::kReg && a.RegNo() == 30) {
            *out_off = 0;
            return true;
          }
          if (a.op == RtlOp::kPlus && a.children.size() == 2 && a.children[0].op == RtlOp::kReg &&
              a.children[0].RegNo() == 30 && a.children[1].IsConstInt() &&
              a.children[1].int_val >= 0) {
            *out_off = a.children[1].int_val;
            return true;
          }
          return false;
        };
        if (i + 2 < sums.size() && sums[i + 2].valid && !sums[i + 2].is_sequence &&
            p0.op == RtlOp::kParallel && !p0.children.empty() && p0.children[0].IsSet() &&
            p0.children[0].SetDest().IsHardReg() &&
            (p0.children[0].SetDest().RegNo() == 64 || p0.children[0].SetDest().RegNo() == 65) &&
            p0.children[0].SetDest().mode == RtlMachineMode::kSi && p1.IsSet() &&
            p1.SetDest().IsHardReg() && !p1.SetDest().IsArgPointerReg() &&
            p1.SetDest().mode == RtlMachineMode::kSi && !p1.SetDest().flags.volatil &&
            !p1.SetDest().flags.integrated && p1.SetSrc().IsHardReg() &&
            p1.SetSrc().mode == RtlMachineMode::kSi &&
            p1.SetSrc().RegNo() == p0.children[0].SetDest().RegNo()) {
          const int r = p1.SetDest().RegNo();
          const RtlExpr& p2 = sums[i + 2].top_pn.pattern;
          int64_t fp_off = -1;
          if (r >= 2 && r <= 25 && p2.IsSet() && extract_fp_si_mem_off(p2.SetDest(), &fp_off) &&
              p2.SetSrc().IsHardReg() && p2.SetSrc().mode == RtlMachineMode::kSi &&
              p2.SetSrc().RegNo() == r && (live_after[i + 2] & (RegMask{1} << r)) == 0) {
            ignore_mask[i + 1] |= (RegMask{1} << r);
            ignore_mask[i + 2] |= (RegMask{1} << r);
            for (size_t k = i + 3; k + 1 < sums.size(); ++k) {
              if (!sums[k].valid || sums[k].is_sequence || !sums[k + 1].valid ||
                  sums[k + 1].is_sequence) {
                continue;
              }
              const RtlExpr& pk = sums[k].top_pn.pattern;
              int64_t load_off = -1;
              if (pk.IsSet() && pk.SetDest().IsHardReg() && !pk.SetDest().IsArgPointerReg() &&
                  pk.SetDest().mode == RtlMachineMode::kSi && !pk.SetDest().flags.volatil &&
                  !pk.SetDest().flags.integrated && extract_fp_si_mem_off(pk.SetSrc(), &load_off) &&
                  load_off == fp_off) {
                const int lr = pk.SetDest().RegNo();
                if (lr >= 2 && lr <= 25 && (sums[k + 1].single.uses & (RegMask{1} << lr)) != 0 &&
                    (live_after[k + 1] & (RegMask{1} << lr)) == 0) {
                  ignore_mask[k] |= (RegMask{1} << lr);
                  ignore_mask[k + 1] |= (RegMask{1} << lr);
                }
                break;
              }
              if (pk.IsSet() && extract_fp_si_mem_off(pk.SetDest(), &load_off) &&
                  load_off == fp_off) {
                break;
              }
            }
          }
        }
        // 3) Earlyclobber `DImode` arithmetic/shift output-reload copy.
        if (p0.op == RtlOp::kParallel && p0.children.size() >= 2 && p0.children[0].IsSet() &&
            is_di_scratch_pair(p0.children[0].SetDest()) &&
            p0.children[0].SetSrc().mode == RtlMachineMode::kDi &&
            is_di_earlyclobber_op(p0.children[0].SetSrc().op) && p1.IsSet() &&
            p1.SetDest().IsHardReg() && p1.SetDest().mode == RtlMachineMode::kDi &&
            p1.SetSrc().IsHardReg() && p1.SetSrc().mode == RtlMachineMode::kDi) {
          const int r = p0.children[0].SetDest().RegNo();
          const int dst = p1.SetDest().RegNo();
          if (p1.SetSrc().RegNo() == r && dst >= 0 && dst < 64 && dst != r &&
              !p0.children[0].SetSrc().ContainsReg(r) &&
              !p0.children[0].SetSrc().ContainsReg(r + 1) &&
              (p0.children[0].SetSrc().ContainsReg(dst) ||
               p0.children[0].SetSrc().ContainsReg(dst + 1)) &&
              (live_after[i + 1] & (RegMask{3} << r)) == 0) {
            ignore_mask[i] |= (RegMask{3} << r);
            ignore_mask[i + 1] |= (RegMask{3} << r);
          }
        }
      }
    }
    bool saw_b0_sp_dec = !b0_has_sp_dec;
    bool in_b0_prologue = (b == 0 && b0_has_sp_dec);
    for (size_t i = 0; i < sums.size(); ++i) {
      const HardRegInsnSummary& isum = sums[i];
      if (!isum.valid) continue;
      auto add_elem_explicit = [&](const HardRegElemSummary& e, const RtlExpr& pat,
                                   RegMask skip_mask) {
        if (b == 0 && !saw_b0_sp_dec) {
          if (is_sp_decrement(pat)) {
            saw_b0_sp_dec = true;
            return;
          }
          if (pat.IsSet() && is_sp_based_mem(pat.SetDest()) && pat.SetSrc().IsReg()) return;
        }
        if (in_b0_prologue && (e.is_call || IsAnyControlTransferPattern(pat))) {
          in_b0_prologue = false;
        }
        if (in_b0_prologue && pat.IsSet() && is_sp_based_mem(pat.SetDest()) &&
            pat.SetSrc().IsReg()) {
          const int sr = pat.SetSrc().RegNo();
          if ((sr >= 16 && sr <= 23) || sr == 30 || sr == 31 || (sr >= 52 && sr <= 63)) return;
        }
        const RegMask elem_mask =
            (!e.is_call && is_match_scratch_parallel(pat))
                ? collect_non_clobber_reg_mask(pat)
                : (e.is_call ? (e.uses | e.explicit_sets) : (e.uses | e.defs));
        global_explicit_reg_mask |= (elem_mask & ~skip_mask);
      };
      if (isum.is_sequence) {
        add_elem_explicit(isum.head, isum.head_pn.pattern, 0);
        add_elem_explicit(isum.slot, isum.slot_pn.pattern, 0);
      } else {
        add_elem_explicit(isum.single, isum.top_pn.pattern, ignore_mask[i]);
      }
    }
  }
  return global_explicit_reg_mask;
}

bool IsAtClobberFixParallel(const RtlExpr& pat) {
  return pat.op == RtlOp::kParallel && pat.children.size() == 3 &&
         pat.children[0].op == RtlOp::kSet && pat.children[0].children.size() == 2 &&
         pat.children[0].children[1].op == RtlOp::kFix && pat.children[1].op == RtlOp::kClobber &&
         pat.children[1].children.size() == 1 && pat.children[1].children[0].IsReg() &&
         pat.children[1].children[0].RegNo() == 1;
}

bool IsDisassembledMips1HighpartMul(const RtlExpr& pat, bool* is_unsigned = nullptr) {
  if (pat.op != RtlOp::kParallel || pat.children.size() != 3 || !pat.children[0].IsSet()) {
    return false;
  }
  const RtlExpr& dst = pat.children[0].SetDest();
  const RtlExpr& src = pat.children[0].SetSrc();
  if (!dst.IsReg() || dst.RegNo() != 64 || dst.mode != RtlMachineMode::kSi || dst.flags.Any() ||
      src.op != RtlOp::kTruncate || src.children.size() != 1 ||
      pat.children[1].op != RtlOp::kClobber || pat.children[1].children.size() != 1 ||
      !pat.children[1].children[0].IsReg() || pat.children[1].children[0].RegNo() != 65 ||
      pat.children[2].op != RtlOp::kClobber || pat.children[2].children.size() != 1 ||
      !pat.children[2].children[0].IsReg() || pat.children[2].children[0].RegNo() != 66) {
    return false;
  }
  const RtlExpr& lsh = src.children[0];
  if (lsh.op != RtlOp::kLshiftrt || lsh.children.size() != 2 || !lsh.children[1].IsConstInt() ||
      lsh.children[1].int_val != 32 || lsh.children[0].op != RtlOp::kMult ||
      lsh.children[0].children.size() != 2) {
    return false;
  }
  const RtlExpr& ext0 = lsh.children[0].children[0];
  const RtlExpr& ext1 = lsh.children[0].children[1];
  const bool both_sign = ext0.op == RtlOp::kSignExtend && ext1.op == RtlOp::kSignExtend;
  const bool both_zero = ext0.op == RtlOp::kZeroExtend && ext1.op == RtlOp::kZeroExtend;
  if ((!both_sign && !both_zero) || ext0.children.size() != 1 || ext1.children.size() != 1 ||
      ext0.children[0].mode != RtlMachineMode::kSi ||
      ext1.children[0].mode != RtlMachineMode::kSi) {
    return false;
  }
  if (is_unsigned != nullptr) *is_unsigned = both_zero;
  return true;
}

bool IsDemotedParallelHardSetDest(const HardRegDataflowResult& df,
                                  const CompilationProfile& profile, size_t b, size_t i,
                                  const RtlPatternAndNotes& pn, const HardRegElemSummary& esum,
                                  RegMask live_after) {
  if (IsUnoptimizedProfile(&profile) || !pn.pattern.IsParallel() ||
      pn.pattern.children.size() < 3 || !pn.pattern.children[0].IsSet()) {
    return false;
  }
  const RtlExpr& dst = pn.pattern.children[0].SetDest();
  if (!dst.IsHardReg() || dst.IsArgPointerReg() || dst.flags.Any() ||
      dst.mode != RtlMachineMode::kSi) {
    return false;
  }
  const int sr = dst.RegNo();
  const RegMask sr_bit = RegMask{1} << sr;
  if (sr < 3 || sr > 25 || (esum.uses & sr_bit) != 0 || (df.live_in[b] & sr_bit) != 0 ||
      (live_after & sr_bit) == 0) {
    return false;
  }
  int clobber_count = 0;
  for (size_t ci = 1; ci < pn.pattern.children.size(); ++ci) {
    const RtlExpr& ch = pn.pattern.children[ci];
    if (ch.op == RtlOp::kClobber && ch.children.size() == 1 && ch.children[0].IsReg()) {
      ++clobber_count;
    }
  }
  if (clobber_count < 2) return false;
  for (size_t ob = 0; ob < df.block_summaries.size(); ++ob) {
    for (size_t oi = 0; oi < df.block_summaries[ob].size(); ++oi) {
      if (ob == b && oi == i) continue;
      const HardRegInsnSummary& os = df.block_summaries[ob][oi];
      if (!os.valid) continue;
      const RegMask defs = os.is_sequence ? (os.head.defs | os.slot.defs) : os.single.defs;
      const RegMask uses = os.is_sequence ? (os.head.uses | os.slot.uses) : os.single.uses;
      if ((defs & sr_bit) != 0 || (ob != b && (uses & sr_bit) != 0) ||
          (ob == b && oi < i && (uses & sr_bit) != 0)) {
        return false;
      }
    }
  }
  size_t use_j = df.block_summaries[b].size();
  RegMask touched_between = 0;
  for (size_t k = i + 1; k < df.block_summaries[b].size(); ++k) {
    const HardRegInsnSummary& ks = df.block_summaries[b][k];
    if (!ks.valid || ks.single.is_note_or_pseudo) continue;
    if (ks.is_sequence || ks.single.is_call) {
      if (use_j >= df.block_summaries[b].size()) return false;
      break;
    }
    if ((ks.single.uses & sr_bit) != 0) {
      if (use_j < df.block_summaries[b].size()) return false;
      if (!ks.top_pn.pattern.IsSet() || ks.top_pn.pattern.SetSrc().op == RtlOp::kReg ||
          !ks.top_pn.pattern.SetDest().IsHardReg() || ks.top_pn.pattern.SetDest().RegNo() == sr) {
        return false;
      }
      use_j = k;
      touched_between |= (ks.single.defs | ks.single.uses);
    } else if (use_j >= df.block_summaries[b].size()) {
      touched_between |= (ks.single.defs | ks.single.uses);
    }
  }
  if (use_j >= df.block_summaries[b].size()) return false;
  const int limit_h = std::min(sr, 16);
  for (int h = 2; h < limit_h; ++h) {
    if (((live_after | touched_between) & (RegMask{1} << h)) == 0) return true;
  }
  return false;
}

bool IsFallthroughStolenCondBranchDelaySlot(const RtlControlFlowGraph& cfg,
                                            const HardRegDataflowResult& df,
                                            const std::vector<std::vector<size_t>>& preds, size_t b,
                                            const HardRegInsnSummary& isum, RegMask taken_live) {
  const size_t n_blocks = cfg.rpo_blocks.size();
  const size_t ft_b = b + 1;
  if (ft_b >= n_blocks || isum.seq_slot_wrap.flags.in_struct ||
      isum.seq_head_wrap.flags.unchanging || cfg.rpo_blocks[b].successors.size() != 2 ||
      cfg.rpo_blocks[ft_b].has_label || preds[ft_b].size() != 1 || preds[ft_b][0] != b) {
    return false;
  }
  const RegMask slot_defs = isum.slot.explicit_sets;
  if (slot_defs == 0 || (taken_live & slot_defs) != 0 || (df.live_in[ft_b] & slot_defs) == 0) {
    return false;
  }
  if ((isum.head.uses & slot_defs) != 0) return true;
  const auto& succs = cfg.rpo_blocks[b].successors;
  const size_t target_b = (succs[0] == ft_b) ? succs[1] : succs[0];
  if (target_b <= b || target_b >= n_blocks) return false;
  // Delegate verbatim to `reorg_model::MostlyTrueJumpScore` (`reorg.c:1287-1474`).
  if (MostlyTrueJumpScore(cfg, b, isum.head_pn.pattern, target_b) > 0) return false;
  // Mirrors `rtl.h:499, 538` and `rtlanal.c:1563-1634` (`may_trap_p`): `/v` on
  // `SYMBOL_REF`/`REG` is not volatility; reject only `MEM`, `UNSPEC_VOLATILE`,
  // volatile `ASM_OPERANDS`, or trapping patterns.
  bool slot_has_mem_or_vol = PatternMayTrapForReorg(isum.slot_pn.pattern);
  isum.slot_pn.pattern.Visit([&](const RtlExpr& n) {
    if (n.op == RtlOp::kMem || n.op == RtlOp::kUnknown || n.op == RtlOp::kUnspecVolatile ||
        (n.op == RtlOp::kAsmOperands && n.flags.volatil)) {
      slot_has_mem_or_vol = true;
    }
  });
  if (slot_has_mem_or_vol) return false;
  for (const HardRegInsnSummary& ft_sum : df.block_summaries[ft_b]) {
    if (!ft_sum.valid || (!ft_sum.is_sequence && ft_sum.single.is_note_or_pseudo)) continue;
    const RegMask ft_uses =
        ft_sum.is_sequence ? (ft_sum.head.uses | ft_sum.slot.uses) : ft_sum.single.uses;
    return (ft_uses & slot_defs) != 0;
  }
  return false;
}

bool MaybeRewriteMulsi3Internal(const HardRegDataflowResult& df, const CompilationProfile& profile,
                                bool has_smulsi3_highpart, RtlPatternAndNotes* pn,
                                HardRegElemSummary* elem, RegMask live_after) {
  bool is_unsigned = false;
  if (!has_smulsi3_highpart || !IsDisassembledMips1HighpartMul(pn->pattern, &is_unsigned) ||
      (is_unsigned && df.gp64) || (live_after & (RegMask{1} << 64)) != 0 ||
      (live_after & (RegMask{1} << 65)) == 0) {
    return false;
  }
  const RtlExpr& lsh = pn->pattern.children[0].SetSrc().children[0];
  RtlExpr op0 = lsh.children[0].children[0].children[0];
  RtlExpr op1 = lsh.children[0].children[1].children[0];
  if (is_unsigned) {
    pn->pattern = RtlExpr::MakeParallel({
        RtlExpr::MakeSet(
            MakeGccHardReg(RtlMachineMode::kDi, 64),
            RtlExpr::MakeBinary(
                RtlOp::kMult, RtlMachineMode::kDi,
                RtlExpr::MakeUnary(RtlOp::kZeroExtend, RtlMachineMode::kDi, std::move(op0)),
                RtlExpr::MakeUnary(RtlOp::kZeroExtend, RtlMachineMode::kDi, std::move(op1)))),
        RtlExpr::MakeClobber(MakeGccHardReg(RtlMachineMode::kSi, 66)),
    });
  } else {
    pn->pattern = RtlExpr::MakeParallel({
        RtlExpr::MakeSet(
            MakeGccHardReg(RtlMachineMode::kSi, 65),
            RtlExpr::MakeBinary(RtlOp::kMult, RtlMachineMode::kSi, std::move(op0), std::move(op1))),
        RtlExpr::MakeClobber(MakeGccHardReg(RtlMachineMode::kSi, 64)),
        RtlExpr::MakeClobber(MakeGccHardReg(RtlMachineMode::kSi, 66)),
    });
  }
  pn->reg_notes.erase(std::remove_if(pn->reg_notes.begin(), pn->reg_notes.end(),
                                     [](const RtlRegNote& n) {
                                       return n.kind == RtlMachineMode::kRegUnused &&
                                              n.datum.IsReg() &&
                                              (n.datum.RegNo() == 64 || n.datum.RegNo() == 65 ||
                                               n.datum.RegNo() == 66);
                                     }),
                      pn->reg_notes.end());
  RegMask dummy_args = 0;
  const absl::btree_set<std::string> empty_jt_labels;
  *elem = SummarizeHardRegSingleElem(*pn, /*force_call=*/false, df.gp64, df.fp64,
                                     IsUnoptimizedProfile(&profile), empty_jt_labels, &dummy_args);
  return true;
}

// Mirrors `local-alloc.c:376-388, 1317-1352, 1855-1881` (`alloc_qty_for_scratch`,
// `block_alloc`, `combine_regs`): when `fix_trunc*` defines an even `-mgp32`
// `SImode` register `dh` that directly feeds a self-overlapping `REG_NO_CONFLICT`
// `(clobber (reg:DI dh)) (REG_LIBCALL)` block, `combine_regs` upgrades
// `qty_size[sqty]` from 1 to 2 words while keeping `qty_birth[sqty]` at the
// `fix_trunc*` insn, so `dh + 1` is also occupied against the insn's `SCRATCH`.
RegMask NoConflictCombinedDiSiblingBusyMask(const HardRegDataflowResult& df,
                                            const CompilationProfile& profile, size_t b,
                                            size_t insn_idx, const RtlExpr& fix_pat) {
  if (IsUnoptimizedProfile(&profile) || df.gp64) return 0;
  const RtlExpr& dst = fix_pat.children[0].SetDest();
  if (!dst.IsHardReg() || dst.IsArgPointerReg() || dst.mode != RtlMachineMode::kSi) return 0;
  const int dh = dst.RegNo();
  if (dh < 2 || dh > 24 || (dh & 1) != 0) return 0;

  auto is_si_reg = [](const RtlExpr& e, int r) -> bool {
    return e.IsHardReg() && !e.IsArgPointerReg() && e.mode == RtlMachineMode::kSi && e.RegNo() == r;
  };
  auto is_di_subreg_word = [](const RtlExpr& e, int reg_hi, int word) -> bool {
    return e.op == RtlOp::kSubreg && e.mode == RtlMachineMode::kSi && e.int_val == word &&
           e.children.size() == 1 && e.children[0].IsHardReg() &&
           !e.children[0].IsArgPointerReg() && e.children[0].mode == RtlMachineMode::kDi &&
           e.children[0].RegNo() == reg_hi;
  };

  const auto& sums = df.block_summaries[b];
  for (size_t j = insn_idx + 1; j < sums.size(); ++j) {
    const HardRegInsnSummary& sj = sums[j];
    if (!sj.valid) continue;
    if (sj.is_sequence || sj.single.is_call) break;
    const RtlPatternAndNotes& pn = sj.top_pn;
    const RtlExpr& pat = pn.pattern;
    if (pat.op == RtlOp::kClobber && pat.children.size() == 1 && pat.children[0].IsHardReg() &&
        !pat.children[0].IsArgPointerReg() && pat.children[0].mode == RtlMachineMode::kDi &&
        pat.children[0].RegNo() == dh &&
        std::any_of(pn.reg_notes.begin(), pn.reg_notes.end(),
                    [](const RtlRegNote& n) { return n.kind == RtlMachineMode::kRegLibcall; })) {
      for (size_t k = j + 1; k < sums.size(); ++k) {
        const HardRegInsnSummary& sk = sums[k];
        if (!sk.valid || (!sk.is_sequence && sk.single.is_note_or_pseudo)) continue;
        if (sk.is_sequence || sk.single.is_call) break;
        const RtlPatternAndNotes& kpn = sk.top_pn;
        if (std::any_of(kpn.reg_notes.begin(), kpn.reg_notes.end(), [&](const RtlRegNote& n) {
              return n.kind == RtlMachineMode::kRegNoConflict && is_si_reg(n.datum, dh);
            })) {
          return RegMask{1} << (dh + 1);
        }
        if (kpn.pattern.IsSet() && is_di_subreg_word(kpn.pattern.SetDest(), dh, 1) &&
            is_si_reg(kpn.pattern.SetSrc(), dh)) {
          return RegMask{1} << (dh + 1);
        }
        if ((sk.single.defs & (RegMask{1} << dh)) != 0) break;
      }
      break;
    }
    if (sj.single.is_note_or_pseudo) continue;
    if ((sj.single.defs & (RegMask{3} << dh)) != 0) break;
    if ((sj.single.uses & (RegMask{1} << (dh + 1))) != 0) break;
  }
  return 0;
}

bool MaybeRewriteAtFixScratchClobber(const RtlControlFlowGraph& cfg,
                                     const HardRegDataflowResult& df,
                                     const CompilationProfile& profile, size_t b, size_t insn_idx,
                                     RegMask cur_live, RegMask fixed_mask,
                                     RegMask global_explicit_reg_mask, bool replace_unused_in_place,
                                     HardRegInsnSummary* isum) {
  if (!IsAtClobberFixParallel(isum->top_pn.pattern)) return false;
  // Query natural MIPS `GR_REGS` allocation order (`config/mips/mips.h:1186-1210,
  // 1421-1432`; `local-alloc.c:2158-2182` `find_free_reg` scans `0..N-1`).
  const MipsTargetConfig target_cfg = ExtractMipsTargetConfig(ParseProfileFlags(profile));
  const HardRegSet gr_regs = RegClassContents(MipsRegClass::kGrRegs);
  const HardRegSet fixed_regs = FixedRegSet(target_cfg);
  const HardRegSet call_used_regs = CallUsedRegSet(target_cfg);
  const RegMask combined_di_busy =
      NoConflictCombinedDiSiblingBusyMask(df, profile, b, insn_idx, isum->top_pn.pattern);
  const RegMask busy =
      cur_live | isum->single.defs | isum->single.uses | fixed_mask | combined_di_busy;
  auto pick_first_gpr = [&](bool call_used_only, RegMask extra_busy, bool require_saved) -> int {
    for (int r = 0; r < kMipsNaturalAllocOrderCount; ++r) {
      if (!gr_regs.TestBit(r) || fixed_regs.TestBit(r)) continue;
      if (call_used_only && !call_used_regs.TestBit(r)) continue;
      if (!call_used_only && call_used_regs.TestBit(r)) continue;
      if (((busy | extra_busy) & (RegMask{1} << r)) != 0) continue;
      if (require_saved &&
          std::find(cfg.sideband.saved_gpr_regnos.begin(), cfg.sideband.saved_gpr_regnos.end(),
                    r) == cfg.sideband.saved_gpr_regnos.end()) {
        continue;
      }
      return r;
    }
    return -1;
  };
  int chosen_gpr = -1;
  if (IsUnoptimizedProfile(&profile)) {
    chosen_gpr = pick_first_gpr(/*call_used_only=*/true, global_explicit_reg_mask,
                                /*require_saved=*/false);
  }
  if (chosen_gpr < 0) {
    chosen_gpr = pick_first_gpr(/*call_used_only=*/true, /*extra_busy=*/0, /*require_saved=*/false);
  }
  if (chosen_gpr < 0) {
    chosen_gpr = pick_first_gpr(/*call_used_only=*/false, /*extra_busy=*/0, /*require_saved=*/true);
  }
  if (chosen_gpr < 0) return false;
  const RtlMachineMode scratch_mode = isum->top_pn.pattern.children[1].children[0].mode;
  isum->top_pn.pattern.children[1].children[0] = MakeGccHardReg(scratch_mode, chosen_gpr);
  if (replace_unused_in_place) {
    for (RtlRegNote& n : isum->top_pn.reg_notes) {
      if (n.kind == RtlMachineMode::kRegUnused && n.datum.IsReg() && n.datum.RegNo() == 1) {
        n.datum = MakeGccHardReg(scratch_mode, chosen_gpr);
      }
    }
  } else {
    isum->top_pn.reg_notes.erase(
        std::remove_if(isum->top_pn.reg_notes.begin(), isum->top_pn.reg_notes.end(),
                       [](const RtlRegNote& n) {
                         return n.kind == RtlMachineMode::kRegUnused && n.datum.IsReg() &&
                                n.datum.RegNo() == 1;
                       }),
        isum->top_pn.reg_notes.end());
  }
  RegMask dummy_args = 0;
  const absl::btree_set<std::string> empty_jt_labels;
  isum->single =
      SummarizeHardRegSingleElem(isum->top_pn, /*force_call=*/false, df.gp64, df.fp64,
                                 IsUnoptimizedProfile(&profile), empty_jt_labels, &dummy_args);
  return true;
}

void AttachPostDbrBlockRegNotesAndFixupScratches(
    RtlControlFlowGraph* cfg, HardRegDataflowResult* df, const CompilationProfile& profile,
    RegMask exit_ret_mask, RegMask fixed_mask, RegMask global_explicit_reg_mask, bool attach_notes,
    bool rewrite_at_fix_clobbers, bool has_smulsi3_highpart,
    const std::vector<RegMask>& ret_need_in, const std::vector<RegMask>& ret_need_out) {
  const size_t n_blocks = cfg->rpo_blocks.size();
  const bool runs_sched2 = ParseProfileFlags(profile).RunsSched2();
  auto has_fallthrough_edge = [&](size_t b) -> bool {
    if (b + 1 >= n_blocks) return false;
    const auto& succs = cfg->rpo_blocks[b].successors;
    return std::find(succs.begin(), succs.end(), b + 1) != succs.end();
  };
  auto taken_also_goes_to_ft = [&](size_t b) -> bool {
    if (b + 1 >= n_blocks) return false;
    const auto& succs = cfg->rpo_blocks[b].successors;
    return !succs.empty() &&
           std::all_of(succs.begin(), succs.end(), [b](size_t s) { return s == b + 1; });
  };
  auto exit_live_for_block = [&](size_t b) -> RegMask {
    if (!df->can_exit[b]) return 0;
    return df->uses_epilogue_delay_at_exit[b]
               ? ((df->live_at_exit & ~df->epilogue_delay.defs) | df->epilogue_delay.uses)
               : df->live_at_exit;
  };
  constexpr RegMask kOutgoingCallArgMask = RegMask{0xF0} | (RegMask{0xF} << 44);
  auto step_pinned_lo_copy = [](const RtlPatternAndNotes& pn, const HardRegElemSummary& es,
                                RegMask* pinned_need) {
    bool copies_lo_to_pinned = false;
    if (pn.pattern.IsSet() && pn.pattern.SetDest().IsHardReg() &&
        !pn.pattern.SetDest().IsArgPointerReg() && pn.pattern.SetSrc().IsHardReg() &&
        pn.pattern.SetSrc().RegNo() == 65) {
      const int dr = pn.pattern.SetDest().RegNo();
      if (dr >= 0 && dr < 64 &&
          (pn.pattern.SetDest().flags.integrated || ((*pinned_need & (RegMask{1} << dr)) != 0))) {
        copies_lo_to_pinned = true;
      }
    }
    *pinned_need &= ~es.defs;
    if (copies_lo_to_pinned) *pinned_need |= (RegMask{1} << 65);
  };
  std::vector<std::vector<size_t>> preds(n_blocks);
  for (size_t b = 0; b < n_blocks; ++b) {
    ForEachCfgSucc(cfg->rpo_blocks[b], n_blocks, [&](size_t succ) {
      if (std::find(preds[succ].begin(), preds[succ].end(), b) == preds[succ].end()) {
        preds[succ].push_back(b);
      }
    });
  }
  for (size_t b = 0; b < n_blocks; ++b) {
    bool block_changed = false;
    RegMask cur_live = df->live_out[b];
    uint32_t cur_di_pairs = (b < df->live_di_pairs_out.size()) ? df->live_di_pairs_out[b] : 0;
    RegMask cur_ret_need = ret_need_out[b];
    RegMask cur_call_arg_need = 0;
    if ((cur_live & (RegMask{1} << 65)) != 0) {
      ForEachCfgSucc(cfg->rpo_blocks[b], n_blocks, [&](size_t succ) {
        if ((cur_call_arg_need & (RegMask{1} << 65)) != 0 ||
            (df->live_in[succ] & (RegMask{1} << 65)) == 0) {
          return;
        }
        for (size_t si = 0; si < df->block_summaries[succ].size(); ++si) {
          const HardRegInsnSummary& s_sum = df->block_summaries[succ][si];
          if (!s_sum.valid || (!s_sum.is_sequence && s_sum.single.is_note_or_pseudo)) continue;
          if (!s_sum.is_sequence && s_sum.top_pn.pattern.IsSet() &&
              s_sum.top_pn.pattern.SetDest().IsHardReg() &&
              !s_sum.top_pn.pattern.SetDest().IsArgPointerReg() &&
              s_sum.top_pn.pattern.SetSrc().IsHardReg() &&
              s_sum.top_pn.pattern.SetSrc().RegNo() == 65) {
            const int dr = s_sum.top_pn.pattern.SetDest().RegNo();
            if (dr >= 0 && dr < 64) {
              bool dr_reaches_ret = s_sum.top_pn.pattern.SetDest().flags.integrated;
              if (!dr_reaches_ret && (ret_need_out[succ] & (RegMask{1} << dr)) != 0) {
                bool killed_later = false;
                for (size_t sj = si + 1; sj < df->block_summaries[succ].size(); ++sj) {
                  const HardRegInsnSummary& later = df->block_summaries[succ][sj];
                  if (!later.valid) continue;
                  const RegMask ldefs =
                      later.is_sequence ? (later.head.defs | later.slot.defs) : later.single.defs;
                  if ((ldefs & (RegMask{1} << dr)) != 0) {
                    killed_later = true;
                    break;
                  }
                }
                dr_reaches_ret = !killed_later;
              }
              if (dr_reaches_ret) cur_call_arg_need |= (RegMask{1} << 65);
            }
          }
          break;
        }
      });
    }
    bool is_early_return_cond_block = false;
    if (attach_notes && cur_ret_need != 0 && b + 1 < n_blocks &&
        cfg->rpo_blocks[b].successors.size() == 2) {
      const size_t exit_b = n_blocks - 1;
      if (df->can_exit[exit_b] && cfg->rpo_blocks[exit_b].successors.empty() &&
          cfg->rpo_blocks[exit_b].addr_vec_targets.empty()) {
        const size_t s0 = static_cast<size_t>(cfg->rpo_blocks[b].successors[0]);
        const size_t s1 = static_cast<size_t>(cfg->rpo_blocks[b].successors[1]);
        const size_t other_b = (s0 == exit_b) ? s1 : (s1 == exit_b ? s0 : n_blocks);
        if (other_b < n_blocks && other_b != exit_b && (df->live_in[other_b] & cur_ret_need) == 0) {
          bool jump_reads_ret = false;
          for (auto it = df->block_summaries[b].rbegin(); it != df->block_summaries[b].rend();
               ++it) {
            if (!it->valid) continue;
            const RtlExpr& jpat = it->is_sequence ? it->head_pn.pattern : it->top_pn.pattern;
            if (IsConditionalJumpPattern(jpat)) {
              const RegMask juses = it->is_sequence ? it->head.uses : it->single.uses;
              jump_reads_ret = (juses & cur_ret_need) != 0;
            }
            break;
          }
          is_early_return_cond_block = !jump_reads_ret;
        }
      }
    }

    for (size_t rev_i = df->block_summaries[b].size(); rev_i > 0; --rev_i) {
      const size_t i = rev_i - 1;
      HardRegInsnSummary& isum = df->block_summaries[b][i];
      if (!isum.valid) continue;
      bool insn_changed = false;
      if (isum.is_sequence) {
        if (isum.is_call_seq) {
          if (MarkExitReachingReturnSetsInExpr(&isum.head_pn.pattern, cur_ret_need, df->gp64,
                                               df->fp64)) {
            insn_changed = true;
          }
          cur_ret_need &= ~isum.head.defs;
          cur_call_arg_need = isum.head.uses & kOutgoingCallArgMask;
          if (MarkExitReachingReturnSetsInExpr(&isum.slot_pn.pattern, cur_ret_need, df->gp64,
                                               df->fp64)) {
            insn_changed = true;
          }
          cur_ret_need &= ~isum.slot.defs;
          const RegMask before_call = (cur_live & ~isum.head.defs) | isum.head.uses;
          if (MaybeRewriteMulsi3Internal(*df, profile, has_smulsi3_highpart, &isum.slot_pn,
                                         &isum.slot, before_call)) {
            insn_changed = true;
          }
          if (attach_notes &&
              AttachHardRegNotesToElem(&isum.slot_pn, isum.slot, before_call, fixed_mask, df->gp64,
                                       df->fp64, /*in_delay_slot=*/true, cur_call_arg_need,
                                       /*force_reverse_clobbers=*/false, runs_sched2)) {
            insn_changed = true;
          }
          step_pinned_lo_copy(isum.slot_pn, isum.slot, &cur_call_arg_need);
          const uint32_t di_before_call = StepDiPairsBackward(
              isum.head_pn, df->gp64, isum.head.defs, before_call, cur_di_pairs);
          const RegMask call_slot_defs =
              isum.slot.defs & ~NonKillPartialMultiWordWriteMask(isum.slot_pn, df->gp64, df->fp64,
                                                                 di_before_call, before_call);
          cur_live = (before_call & ~call_slot_defs) | isum.slot.uses;
          cur_di_pairs =
              StepDiPairsBackward(isum.slot_pn, df->gp64, call_slot_defs, cur_live, di_before_call);
        } else {
          cur_call_arg_need = 0;
          RegMask slot_after_live = cur_live;
          const RegMask slot_defs_cur =
              isum.slot.defs & ~NonKillPartialMultiWordWriteMask(isum.slot_pn, df->gp64, df->fp64,
                                                                 cur_di_pairs, cur_live);
          RegMask before_slot = (cur_live & ~slot_defs_cur) | isum.slot.uses;
          uint32_t di_before_slot =
              StepDiPairsBackward(isum.slot_pn, df->gp64, slot_defs_cur, before_slot, cur_di_pairs);
          RegMask slot_ret_need = cur_ret_need;
          bool is_ft_stolen_slot = false;
          if (isum.seq_slot_wrap.flags.in_struct && has_fallthrough_edge(b)) {
            RegMask taken_live = exit_live_for_block(b);
            uint32_t taken_di_pairs =
                (!df->gp64 && (taken_live & (RegMask{3} << 2)) == (RegMask{3} << 2))
                    ? (uint32_t{1} << 1)
                    : 0;
            RegMask taken_ret_need = df->can_exit[b] ? exit_ret_mask : 0;
            for (size_t sb : cfg->rpo_blocks[b].successors) {
              if ((sb != b + 1 || taken_also_goes_to_ft(b)) && sb < n_blocks) {
                taken_live |= df->live_in[sb];
                if (sb < df->live_di_pairs_in.size()) {
                  taken_di_pairs |= df->live_di_pairs_in[sb];
                }
                taken_ret_need |= ret_need_in[sb];
              }
            }
            slot_after_live = taken_live;
            slot_ret_need = taken_ret_need;
            if (isum.is_annulled_target_seq) {
              const RegMask slot_defs_taken = isum.slot.defs & ~NonKillPartialMultiWordWriteMask(
                                                                   isum.slot_pn, df->gp64, df->fp64,
                                                                   taken_di_pairs, taken_live);
              const RegMask before_slot_taken = (taken_live & ~slot_defs_taken) | isum.slot.uses;
              before_slot = before_slot_taken | df->live_in[b + 1];
              di_before_slot =
                  StepDiPairsBackward(isum.slot_pn, df->gp64, slot_defs_taken, before_slot_taken,
                                      taken_di_pairs) |
                  ((b + 1 < df->live_di_pairs_in.size()) ? df->live_di_pairs_in[b + 1] : 0u);
              cur_ret_need = (taken_ret_need & ~(isum.slot.defs | isum.slot.explicit_sets)) |
                             ret_need_in[b + 1];
            } else {
              cur_ret_need &= ~(isum.slot.defs | isum.slot.explicit_sets);
            }
          } else {
            if (!isum.seq_slot_wrap.flags.in_struct && has_fallthrough_edge(b)) {
              RegMask taken_live = exit_live_for_block(b);
              for (size_t sb : cfg->rpo_blocks[b].successors) {
                if ((sb != b + 1 || taken_also_goes_to_ft(b)) && sb < n_blocks) {
                  taken_live |= df->live_in[sb];
                }
              }
              if (IsFallthroughStolenCondBranchDelaySlot(*cfg, *df, preds, b, isum, taken_live)) {
                is_ft_stolen_slot = true;
                slot_after_live = df->live_in[b + 1];
              }
            }
            cur_ret_need &= ~(isum.slot.defs | isum.slot.explicit_sets);
          }
          if (MaybeRewriteMulsi3Internal(*df, profile, has_smulsi3_highpart, &isum.slot_pn,
                                         &isum.slot, slot_after_live)) {
            insn_changed = true;
          }
          if (MarkExitReachingReturnSetsInExpr(&isum.slot_pn.pattern, slot_ret_need, df->gp64,
                                               df->fp64)) {
            insn_changed = true;
          }
          if (MarkExitReachingReturnSetsInExpr(&isum.head_pn.pattern, cur_ret_need, df->gp64,
                                               df->fp64)) {
            insn_changed = true;
          }
          cur_ret_need &= ~(isum.head.defs | isum.head.explicit_sets);
          if (attach_notes) {
            const RegMask shared_head_slot_dead =
                (!isum.seq_slot_wrap.flags.in_struct && !is_ft_stolen_slot)
                    ? (isum.head.uses & isum.slot.uses & ~isum.head.defs & ~isum.slot.defs &
                       ~slot_after_live & ~fixed_mask)
                    : RegMask{0};
            if (AttachHardRegNotesToElem(
                    &isum.slot_pn, isum.slot, slot_after_live | shared_head_slot_dead, fixed_mask,
                    df->gp64, df->fp64, /*in_delay_slot=*/true, cur_call_arg_need,
                    /*force_reverse_clobbers=*/false, runs_sched2)) {
              insn_changed = true;
            }
            step_pinned_lo_copy(isum.slot_pn, isum.slot, &cur_call_arg_need);
            if (AttachHardRegNotesToElem(&isum.head_pn, isum.head,
                                         before_slot & ~shared_head_slot_dead, fixed_mask, df->gp64,
                                         df->fp64, /*in_delay_slot=*/false, cur_call_arg_need,
                                         /*force_reverse_clobbers=*/false, runs_sched2)) {
              insn_changed = true;
            }
            step_pinned_lo_copy(isum.head_pn, isum.head, &cur_call_arg_need);
          } else {
            step_pinned_lo_copy(isum.slot_pn, isum.slot, &cur_call_arg_need);
            step_pinned_lo_copy(isum.head_pn, isum.head, &cur_call_arg_need);
          }
          const RegMask head_defs_to_kill =
              isum.head.defs & ~NonKillPartialMultiWordWriteMask(isum.head_pn, df->gp64, df->fp64,
                                                                 di_before_slot, before_slot);
          cur_live = (before_slot & ~head_defs_to_kill) | isum.head.uses;
          cur_di_pairs = StepDiPairsBackward(isum.head_pn, df->gp64, head_defs_to_kill, cur_live,
                                             di_before_slot);
        }
        if (insn_changed) {
          RtlPatternAndNotes seq_head_pn = isum.head_pn;
          if (isum.seq_head_wrap.op == RtlOp::kCallInsn) {
            seq_head_pn.reg_notes.clear();
            seq_head_pn.has_explicit_call_fusage = false;
            seq_head_pn.call_fusage.clear();
          }
          cfg->rpo_blocks[b].instructions[i] =
              RtlExpr::MakeSequence(
                  {
                      RtlExpr::MakeInsnWrapper(isum.seq_head_wrap.op, isum.seq_head_wrap.flags,
                                               seq_head_pn),
                      RtlExpr::MakeInsnWrapper(isum.seq_slot_wrap.op, isum.seq_slot_wrap.flags,
                                               isum.slot_pn),
                  })
                  .ToGccPrintRtlString();
          block_changed = true;
        }
      } else {
        if (MaybeRewriteMulsi3Internal(*df, profile, has_smulsi3_highpart, &isum.top_pn,
                                       &isum.single, cur_live)) {
          insn_changed = true;
        }
        if (MarkExitReachingReturnSetsInExpr(&isum.top_pn.pattern, cur_ret_need, df->gp64,
                                             df->fp64)) {
          insn_changed = true;
        }
        cur_ret_need &= ~(isum.single.defs | isum.single.explicit_sets);
        if (is_early_return_cond_block && isum.top_pn.pattern.op != RtlOp::kUse) {
          cur_ret_need &= ~isum.single.uses;
        }
        if (rewrite_at_fix_clobbers &&
            MaybeRewriteAtFixScratchClobber(*cfg, *df, profile, b, i, cur_live, fixed_mask,
                                            global_explicit_reg_mask,
                                            /*replace_unused_in_place=*/false, &isum)) {
          insn_changed = true;
        }
        const bool force_rev =
            attach_notes &&
            IsDemotedParallelHardSetDest(*df, profile, b, i, isum.top_pn, isum.single, cur_live);
        if (attach_notes &&
            AttachHardRegNotesToElem(&isum.top_pn, isum.single, cur_live, fixed_mask, df->gp64,
                                     df->fp64, /*in_delay_slot=*/false, cur_call_arg_need,
                                     force_rev, runs_sched2)) {
          insn_changed = true;
        }
        if (isum.single.is_call) {
          cur_call_arg_need = isum.single.uses & kOutgoingCallArgMask;
        } else {
          step_pinned_lo_copy(isum.top_pn, isum.single, &cur_call_arg_need);
        }
        if (isum.top_pn.pattern.op == RtlOp::kUse && i + 1 < df->block_summaries[b].size() &&
            df->block_summaries[b][i + 1].valid && df->block_summaries[b][i + 1].is_sequence &&
            IsReturnJumpPattern(df->block_summaries[b][i + 1].top_pn.pattern)) {
          // Mirrors `hard_reg_dataflow.cc` + `reorg.c:2800-2910`: when
          // liveness is re-run on a block that already carries the return
          // `(use (reg/i ...))` ahead of a return `SEQUENCE` whose delay slot
          // defines the return register, mask out `slot.defs` so the `USE`
          // does not resurrect the return register across earlier insns.
          cur_live = (cur_live & ~isum.single.defs) |
                     (isum.single.uses & ~df->block_summaries[b][i + 1].slot.defs);
          cur_di_pairs =
              StepDiPairsBackward(isum.top_pn, df->gp64, isum.single.defs, cur_live, cur_di_pairs) &
              DiPairMaskFromLiveHardRegs(cur_live);
        } else {
          const RegMask defs_to_kill =
              isum.single.defs & ~NonKillPartialMultiWordWriteMask(isum.top_pn, df->gp64, df->fp64,
                                                                   cur_di_pairs, cur_live);
          cur_live = (cur_live & ~defs_to_kill) | isum.single.uses;
          cur_di_pairs =
              StepDiPairsBackward(isum.top_pn, df->gp64, defs_to_kill, cur_live, cur_di_pairs);
        }
        if (insn_changed) {
          cfg->rpo_blocks[b].instructions[i] = FormatInsnWithoutCallFusage(isum.top_pn);
          block_changed = true;
        }
      }
    }
    if (block_changed) {
      cfg->rpo_blocks[b].SyncRtlInsnsFromInstructions();
      for (size_t k = 0;
           k < df->block_summaries[b].size() && k < cfg->rpo_blocks[b].rtl_insns.size(); ++k) {
        const HardRegInsnSummary& ks = df->block_summaries[b][k];
        const RtlPatternAndNotes& src_pn = ks.is_sequence ? ks.head_pn : ks.top_pn;
        if (src_pn.has_explicit_call_fusage &&
            !cfg->rpo_blocks[b].rtl_insns[k].has_explicit_call_fusage) {
          cfg->rpo_blocks[b].rtl_insns[k].has_explicit_call_fusage = true;
          cfg->rpo_blocks[b].rtl_insns[k].call_fusage = src_pn.call_fusage;
        }
      }
    }
  }
}

}  // namespace

void ReconstructPostDbrHardRegLivenessAndReturnUse(RtlControlFlowGraph* cfg,
                                                   const CompilationProfile& profile,
                                                   bool strip_jump2_consumed_deaths,
                                                   bool rewrite_at_fix_clobbers) {
  if (cfg == nullptr || cfg->rpo_blocks.empty()) return;

  HardRegDataflowResult df = RunHardRegDataflow(*cfg, &profile);
  const bool attach_notes = (profile.optimize_level > 0);
  if (attach_notes && sched_model::MaybeInsertStage0DeadLoopCombineUse(cfg, df, profile)) {
    df = RunHardRegDataflow(*cfg, &profile);
  }
  if (attach_notes) {
    WriteLiveInToSideband(df, cfg);
  } else {
    cfg->sideband.basic_block_live_at_start.clear();
  }

  const RegMask exit_ret_mask = df.live_at_exit & kRetCandMask;
  const size_t n_blocks = cfg->rpo_blocks.size();
  std::vector<RegMask> ret_need_in;
  std::vector<RegMask> ret_need_out;
  PropagateExitReturnNeedMasks(cfg, df, profile, exit_ret_mask, attach_notes, &ret_need_in,
                               &ret_need_out);

  bool has_at_fix_clobber = false;
  bool has_smulsi3_highpart = false;
  for (size_t b = 0; b < n_blocks && !(has_at_fix_clobber && has_smulsi3_highpart); ++b) {
    for (const HardRegInsnSummary& isum : df.block_summaries[b]) {
      if (!isum.valid) continue;
      if (!isum.is_sequence) {
        if (IsAtClobberFixParallel(isum.top_pn.pattern)) has_at_fix_clobber = true;
        if (IsDisassembledMips1HighpartMul(isum.top_pn.pattern)) has_smulsi3_highpart = true;
      } else if (IsDisassembledMips1HighpartMul(isum.slot_pn.pattern)) {
        has_smulsi3_highpart = true;
      }
    }
  }
  if (exit_ret_mask == 0 && !attach_notes && !has_at_fix_clobber && !has_smulsi3_highpart) {
    ApplyMissingCallFusageFromDataflow(df, cfg);
    return;
  }

  if (attach_notes) {
    std::vector<RegMask> exit_live(n_blocks, 0);
    for (size_t b = 0; b < n_blocks; ++b) {
      if (!df.can_exit[b]) continue;
      exit_live[b] = df.uses_epilogue_delay_at_exit[b]
                         ? ((df.live_at_exit & ~df.epilogue_delay.defs) | df.epilogue_delay.uses)
                         : df.live_at_exit;
    }
    for (size_t b :
         RecoverStage0TargetStealInStructFlags(cfg, df.live_in, exit_live, df.gp64, df.fp64)) {
      if (b < n_blocks && !df.block_summaries[b].empty()) {
        HardRegInsnSummary& last = df.block_summaries[b].back();
        if (last.valid && last.is_sequence) {
          last.seq_slot_wrap.flags.in_struct = true;
        }
      }
    }
  }

  bool pre_reconstruct_ret_seq_has_zero_const_dead = false;
  if (attach_notes && !IsUnoptimizedProfile(&profile) && !cfg->rpo_blocks.empty() &&
      !cfg->rpo_blocks.back().instructions.empty()) {
    auto last_parsed = ParsePatternAndNotes(cfg->rpo_blocks.back().instructions.back());
    if (last_parsed.ok() && last_parsed->pattern.op == RtlOp::kSequence &&
        IsReturnJumpPattern(last_parsed->pattern) && last_parsed->pattern.children.size() >= 2) {
      auto slot_pn = RtlPatternAndNotes::FromSequenceSubInsn(last_parsed->pattern.children[1]);
      if (slot_pn.ok() && CountConstZeroRegDeadNotes(slot_pn->reg_notes) == 0) {
        pre_reconstruct_ret_seq_has_zero_const_dead = true;
      }
    }
  }

  const RegMask fixed_mask = (RegMask{1} << 0) | (RegMask{1} << 28) | (RegMask{1} << 29) |
                             (cfg->sideband.frame_pointer_needed ? (RegMask{1} << 30) : RegMask{0});
  const RegMask global_explicit_reg_mask =
      ComputeGlobalExplicitRegMaskForAtFix(*cfg, df, exit_ret_mask, has_at_fix_clobber);
  AttachPostDbrBlockRegNotesAndFixupScratches(
      cfg, &df, profile, exit_ret_mask, fixed_mask, global_explicit_reg_mask, attach_notes,
      rewrite_at_fix_clobbers, has_smulsi3_highpart, ret_need_in, ret_need_out);
  ApplyMissingCallFusageFromDataflow(df, cfg);
  bool stolen_by_ret_seq = false;
  InsertTrailingReturnValueUseIfNeeded(cfg, df, exit_ret_mask, attach_notes, profile,
                                       &stolen_by_ret_seq);
  // If a prior `StripRegDeadAndUnusedNotesOnCfg` cleared `SEQUENCE` / `USE`
  // notes while preserving an already-inserted `(use (reg/i:M ret_reg))`:
  // - before a `ret_reg`-referencing `(return)` `SEQUENCE`, re-arm
  //   `stolen_by_ret_seq` (`reorg.c:2283-2306`);
  // - otherwise (when `attach_notes && !O0`), re-attach `(REG_DEAD (reg/i:M ret_reg))`
  //   (`flow.c:2505-2534`).
  if (attach_notes && !IsUnoptimizedProfile(&profile) && !cfg->rpo_blocks.empty()) {
    RtlBasicBlock& last_blk = cfg->rpo_blocks.back();
    const size_t n_insns = last_blk.instructions.size();
    for (size_t idx = 0; idx < n_insns; ++idx) {
      auto use_pn = ParsePatternAndNotes(last_blk.instructions[idx]);
      if (!use_pn.ok() || use_pn->pattern.op != RtlOp::kUse ||
          use_pn->pattern.children.size() != 1 || !use_pn->pattern.children[0].IsHardReg() ||
          !use_pn->pattern.children[0].flags.integrated || !use_pn->reg_notes.empty()) {
        continue;
      }
      bool followed_by_stealing_ret_seq = false;
      if (idx + 1 < n_insns) {
        auto seq_pn = ParsePatternAndNotes(last_blk.instructions[idx + 1]);
        if (seq_pn.ok() && seq_pn->pattern.op == RtlOp::kSequence &&
            IsReturnJumpPattern(seq_pn->pattern) && seq_pn->pattern.children.size() >= 2) {
          auto slot_pn = RtlPatternAndNotes::FromSequenceSubInsn(seq_pn->pattern.children[1]);
          if (slot_pn.ok() && RegReferencedInBody(use_pn->pattern.children[0], slot_pn->pattern,
                                                  df.gp64, df.fp64)) {
            followed_by_stealing_ret_seq = true;
          }
        }
      }
      if (followed_by_stealing_ret_seq) {
        if (pre_reconstruct_ret_seq_has_zero_const_dead) {
          stolen_by_ret_seq = true;
        }
      } else {
        const RtlExpr& ret_reg = use_pn->pattern.children[0];
        use_pn->reg_notes.push_back(RtlRegNote{
            .kind = RtlMachineMode::kRegDead,
            .list_op = RtlOp::kExprList,
            .datum = ret_reg,
        });
        last_blk.instructions[idx] = FormatInsnWithoutCallFusage(*use_pn);
        last_blk.SyncRtlInsnsFromInstructions();
      }
    }
  }
  if (attach_notes && !IsUnoptimizedProfile(&profile)) {
    if (cfg->rpo_blocks.size() != df.live_in.size()) {
      df = RunHardRegDataflow(*cfg, &profile);
    }
    sched_model::NormalizeStage0PostReloadRegNotes(cfg, df, profile, strip_jump2_consumed_deaths);
    if (stolen_by_ret_seq && !cfg->rpo_blocks.empty() &&
        !cfg->rpo_blocks.back().instructions.empty()) {
      RtlBasicBlock& last_blk = cfg->rpo_blocks.back();
      auto seq_pn = ParsePatternAndNotes(last_blk.instructions.back());
      if (seq_pn.ok() && seq_pn->pattern.op == RtlOp::kSequence &&
          seq_pn->pattern.children.size() == 2) {
        auto head_pn = RtlPatternAndNotes::FromSequenceSubInsn(seq_pn->pattern.children[0]);
        auto slot_pn = RtlPatternAndNotes::FromSequenceSubInsn(seq_pn->pattern.children[1]);
        if (head_pn.ok() && slot_pn.ok()) {
          slot_pn->reg_notes.push_back(RtlRegNote{
              .kind = RtlMachineMode::kRegDead,
              .list_op = RtlOp::kExprList,
              .datum = RtlExpr::MakeConstInt(0),
          });
          last_blk.instructions.back() =
              RtlExpr::MakeSequence(
                  {
                      RtlExpr::MakeInsnWrapper(seq_pn->pattern.children[0].op,
                                               seq_pn->pattern.children[0].flags, *head_pn),
                      RtlExpr::MakeInsnWrapper(seq_pn->pattern.children[1].op,
                                               seq_pn->pattern.children[1].flags, *slot_pn),
                  })
                  .ToGccPrintRtlString();
          last_blk.SyncRtlInsnsFromInstructions();
        }
      }
    }
  }
}

void RewriteStage0AtFixScratchClobbers(RtlControlFlowGraph* cfg,
                                       const CompilationProfile& profile) {
  if (cfg == nullptr || cfg->rpo_blocks.empty()) return;
  bool any_at_fix = false;
  for (const RtlBasicBlock& blk : cfg->rpo_blocks) {
    for (const std::string& insn : blk.instructions) {
      const absl::StatusOr<RtlPatternAndNotes> pn = ParsePatternAndNotes(insn);
      if (pn.ok() && IsAtClobberFixParallel(pn->pattern)) {
        any_at_fix = true;
        break;
      }
    }
    if (any_at_fix) break;
  }
  if (!any_at_fix) return;

  HardRegDataflowResult df = RunHardRegDataflow(*cfg, &profile);
  const RegMask exit_ret_mask = df.live_at_exit & kRetCandMask;
  const RegMask fixed_mask = (RegMask{1} << 0) | (RegMask{1} << 28) | (RegMask{1} << 29) |
                             (cfg->sideband.frame_pointer_needed ? (RegMask{1} << 30) : RegMask{0});
  const RegMask global_explicit_reg_mask =
      ComputeGlobalExplicitRegMaskForAtFix(*cfg, df, exit_ret_mask, /*has_at_fix_clobber=*/true);
  const size_t n_blocks = cfg->rpo_blocks.size();
  for (size_t b = 0; b < n_blocks; ++b) {
    bool block_changed = false;
    RegMask cur_live = df.live_out[b];
    for (size_t rev_i = df.block_summaries[b].size(); rev_i > 0; --rev_i) {
      const size_t i = rev_i - 1;
      HardRegInsnSummary& isum = df.block_summaries[b][i];
      if (!isum.valid) continue;
      if (isum.is_sequence) {
        if (isum.is_call_seq) {
          const RegMask before_call = (cur_live & ~isum.head.defs) | isum.head.uses;
          cur_live = (before_call & ~isum.slot.defs) | isum.slot.uses;
        } else if (isum.is_annulled_target_seq) {
          const RegMask before_slot = cur_live | ((cur_live & ~isum.slot.defs) | isum.slot.uses);
          cur_live = (before_slot & ~isum.head.defs) | isum.head.uses;
        } else {
          const RegMask before_slot = (cur_live & ~isum.slot.defs) | isum.slot.uses;
          cur_live = (before_slot & ~isum.head.defs) | isum.head.uses;
        }
        continue;
      }
      if (MaybeRewriteAtFixScratchClobber(*cfg, df, profile, b, i, cur_live, fixed_mask,
                                          global_explicit_reg_mask,
                                          /*replace_unused_in_place=*/true, &isum)) {
        std::string updated = FormatInsnWithoutCallFusage(isum.top_pn);
        if (cfg->rpo_blocks[b].rtl_insns.size() == cfg->rpo_blocks[b].instructions.size()) {
          cfg->rpo_blocks[b].rtl_insns[i].canonical_pattern = updated;
        }
        cfg->rpo_blocks[b].instructions[i] = std::move(updated);
        block_changed = true;
      }
      cur_live = (cur_live & ~isum.single.defs) | isum.single.uses;
    }
    if (block_changed &&
        cfg->rpo_blocks[b].rtl_insns.size() != cfg->rpo_blocks[b].instructions.size()) {
      cfg->rpo_blocks[b].SyncRtlInsnsFromInstructions();
    }
  }
}

void NormalizePostReloadHardRegNotes(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                                     bool strip_jump2_consumed_deaths) {
  if (cfg == nullptr || cfg->rpo_blocks.empty() || IsUnoptimizedProfile(&profile)) return;
  const HardRegDataflowResult df = RunHardRegDataflow(*cfg, &profile);
  sched_model::NormalizeStage0PostReloadRegNotes(cfg, df, profile, strip_jump2_consumed_deaths);
}

void StripJump2NoopMoveConsumedDeaths(RtlControlFlowGraph* cfg, const CompilationProfile& profile) {
  if (cfg == nullptr || cfg->rpo_blocks.empty() || IsUnoptimizedProfile(&profile)) return;
  const HardRegDataflowResult df = RunHardRegDataflow(*cfg, &profile);
  sched_model::StripStage0Jump2NoopMoveConsumedDeaths(cfg, df, profile);
}

void SynthesizePostReloadMemRegEquivNotes(RtlControlFlowGraph* cfg,
                                          const CompilationProfile& profile) {
  if (cfg == nullptr || cfg->rpo_blocks.empty() || IsUnoptimizedProfile(&profile)) return;
  const HardRegDataflowResult df = RunHardRegDataflow(*cfg, &profile);
  sched_model::SynthesizeStage0PostReloadMemRegEquivNotes(cfg, df, profile);
}

bool HasDeletedSharedReturnMoveWitness(const RtlControlFlowGraph& cfg,
                                       const CompilationProfile& profile, int ret_hr,
                                       RtlMachineMode ret_mode) {
  return sched_model::HasStage0DeletedSharedReturnMoveWitness(cfg, profile, ret_hr, ret_mode);
}

}  // namespace rom_nom_nom::lifter
