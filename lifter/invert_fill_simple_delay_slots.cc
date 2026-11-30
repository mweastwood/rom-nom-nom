#include "lifter/invert_fill_simple_delay_slots.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "core/compiler_flags.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/mips_idiom_utils.h"
#include "lifter/post_reload_noop_move_model.h"
#include "lifter/reconstruct_hard_reg_liveness.h"
#include "lifter/reorg_model.h"
#include "lifter/rtl_cfg_utils.h"
#include "lifter/rtl_liveness.h"
#include "lifter/sched_model.h"
#include "lifter/sched_post_reload_projection.h"
#include "lifter/sched_stage0_attribution.h"

namespace rom_nom_nom::lifter {
namespace {

void PrependInsnToBlockAfterLeadingLoopNotes(RtlBasicBlock* blk, std::string insn_str) {
  size_t insert_pos = 0;
  while (insert_pos < blk->instructions.size()) {
    auto parsed = ParsePatternAndNotes(blk->instructions[insert_pos]);
    if (parsed.ok() && IsLoopHeaderNote(parsed->pattern)) {
      ++insert_pos;
    } else {
      break;
    }
  }
  const bool sync_rtl = (blk->rtl_insns.size() == blk->instructions.size());
  blk->instructions.insert(blk->instructions.begin() + static_cast<ptrdiff_t>(insert_pos),
                           std::move(insn_str));
  if (sync_rtl) {
    blk->rtl_insns.insert(blk->rtl_insns.begin() + static_cast<ptrdiff_t>(insert_pos), RtlInsn{});
  }
}

bool RegNotesConflictWithExpr(const std::vector<RtlRegNote>& notes, const RtlExpr& expr) {
  for (const RtlRegNote& note : notes) {
    if (note.kind == RtlMachineMode::kRegDead && note.datum.IsReg() &&
        expr.ContainsReg(note.datum.RegNo())) {
      return true;
    }
  }
  return false;
}

bool IsMipsFcmpExpr(const RtlExpr& pat) {
  return pat.IsSet() && pat.SetDest().IsReg() && pat.SetDest().RegNo() == 67;
}

bool IsPureBranchCondChainSetSrc(const RtlExpr& src) {
  if (src.IsComparison() || src.op == RtlOp::kAnd || src.op == RtlOp::kIor) {
    return true;
  }
  return src.op == RtlOp::kXor && src.children.size() == 2 && src.children[1].IsConstInt() &&
         src.children[1].int_val == 1;
}

bool ElemReadsRegBeforeKill(const RtlExpr& elem, int regno, bool* killed) {
  if (elem.op == RtlOp::kNote) {
    return false;
  }
  if (elem.op == RtlOp::kParallel) {
    bool reads = false;
    bool sub_killed = false;
    for (const RtlExpr& child : elem.children) {
      bool ck = false;
      if (ElemReadsRegBeforeKill(child, regno, &ck)) {
        reads = true;
      }
      if (ck) {
        sub_killed = true;
      }
    }
    if (reads) {
      return true;
    }
    if (sub_killed) {
      *killed = true;
    }
    return false;
  }
  const bool has_call = ContainsCallInExpr(elem);
  if (elem.IsSet()) {
    const RtlExpr& dst = elem.SetDest();
    const RtlExpr& src = elem.SetSrc();
    if (src.ContainsReg(regno)) {
      return true;
    }
    const bool pure_reg_dst = dst.IsReg() || (dst.IsSubreg() && !dst.children.empty() &&
                                              dst.children[0].IsReg() && dst.int_val == 0);
    if (!pure_reg_dst && dst.ContainsReg(regno)) {
      return true;
    }
    if (dst.IsReg()) {
      const int dr = dst.RegNo();
      if (dr == regno || ((dst.mode == RtlMachineMode::kDi || dst.mode == RtlMachineMode::kDf) &&
                          dr + 1 == regno)) {
        *killed = true;
      }
    } else if (dst.IsSubreg() && !dst.children.empty() && dst.children[0].IsReg() &&
               dst.children[0].RegNo() + static_cast<int>(dst.int_val) == regno) {
      *killed = true;
    }
  } else if (elem.op == RtlOp::kClobber && !elem.children.empty()) {
    if (elem.children[0].IsMem() && elem.children[0].ContainsReg(regno)) {
      return true;
    }
    if (elem.children[0].IsReg() && elem.children[0].RegNo() == regno) {
      *killed = true;
    }
  } else if (elem.ContainsReg(regno)) {
    return true;
  }
  if (has_call && (regno < 16 || regno == 24 || regno == 25 || regno == 31)) {
    *killed = true;
  }
  return false;
}

bool IsRegLiveInAnySucc(const RtlControlFlowGraph& cfg, size_t b, int regno) {
  const size_t n_blocks = cfg.rpo_blocks.size();
  std::vector<bool> visited(n_blocks, false);
  std::vector<size_t> worklist;
  for (size_t succ : cfg.rpo_blocks[b].successors) {
    if (succ < n_blocks && !visited[succ]) {
      visited[succ] = true;
      worklist.push_back(succ);
    }
  }
  while (!worklist.empty()) {
    const size_t cur = worklist.back();
    worklist.pop_back();
    const RtlBasicBlock& blk = cfg.rpo_blocks[cur];
    bool killed = false;
    auto check_pn = [&](const RtlPatternAndNotes& pn) -> bool {
      for (const RtlExpr& fu : pn.call_fusage) {
        if (fu.op == RtlOp::kUse && fu.ContainsReg(regno)) {
          return true;
        }
      }
      if (pn.pattern.op == RtlOp::kSequence) {
        for (const RtlExpr& sub : pn.pattern.children) {
          if (!sub.children.empty()) {
            if (ElemReadsRegBeforeKill(sub.children[0], regno, &killed)) {
              return true;
            }
            if (killed) {
              return false;
            }
          }
        }
        return false;
      }
      return ElemReadsRegBeforeKill(pn.pattern, regno, &killed);
    };
    const bool has_epilogue_delay = blk.successors.empty() &&
                                    cfg.sideband.epilogue_delay_pattern.has_value() &&
                                    !cfg.sideband.epilogue_delay_pattern->empty();
    bool has_trailing_return_seq = false;
    if (blk.successors.empty() && !blk.instructions.empty()) {
      auto back_p = ParsePatternAndNotes(blk.instructions.back());
      if (back_p.ok() && back_p->pattern.op == RtlOp::kSequence &&
          back_p->pattern.children.size() >= 2 &&
          back_p->pattern.children[0].op == RtlOp::kJumpInsn &&
          !back_p->pattern.children[0].flags.unchanging) {
        has_trailing_return_seq = true;
      }
    }
    const bool defer_exit_return_use = has_epilogue_delay || has_trailing_return_seq;
    auto is_exit_return_use = [](const RtlPatternAndNotes& pn) {
      if (pn.pattern.op != RtlOp::kUse || pn.pattern.children.size() != 1 ||
          !pn.pattern.children[0].IsReg()) {
        return false;
      }
      const RtlExpr& reg = pn.pattern.children[0];
      const int r = reg.RegNo();
      return reg.flags.integrated || r == 2 || r == 3 || r == 32 || r == 33;
    };
    for (const std::string& s : blk.instructions) {
      auto parsed = ParsePatternAndNotes(s);
      if (!parsed.ok() || (defer_exit_return_use && is_exit_return_use(*parsed))) {
        continue;
      }
      if (check_pn(*parsed)) {
        return true;
      }
      if (killed) {
        break;
      }
    }
    if (!killed && has_epilogue_delay) {
      auto ep = ParsePatternAndNotes(*cfg.sideband.epilogue_delay_pattern);
      if (ep.ok() && check_pn(*ep)) {
        return true;
      }
    }
    if (!killed && defer_exit_return_use) {
      for (const std::string& s : blk.instructions) {
        auto parsed = ParsePatternAndNotes(s);
        if (!parsed.ok() || !is_exit_return_use(*parsed)) {
          continue;
        }
        if (check_pn(*parsed)) {
          return true;
        }
        if (killed) {
          break;
        }
      }
    }
    if (!killed) {
      for (size_t s_blk : blk.successors) {
        if (s_blk < n_blocks && !visited[s_blk]) {
          visited[s_blk] = true;
          worklist.push_back(s_blk);
        }
      }
    }
  }
  return false;
}

void CollectReadRegs(const RtlExpr& expr, std::vector<int>* out) {
  auto add_reg = [out](const RtlExpr& node) {
    if (node.IsReg()) {
      const int r = node.RegNo();
      out->push_back(r);
      if (node.mode == RtlMachineMode::kDi || node.mode == RtlMachineMode::kDf) {
        out->push_back(r + 1);
      }
    } else if (node.IsSubreg() && !node.children.empty() && node.children[0].IsReg()) {
      out->push_back(node.children[0].RegNo() + static_cast<int>(node.int_val));
    }
  };
  if (expr.op == RtlOp::kParallel) {
    for (const RtlExpr& child : expr.children) {
      CollectReadRegs(child, out);
    }
    return;
  }
  if (expr.op == RtlOp::kClobber || expr.op == RtlOp::kNote) {
    return;
  }
  if (expr.IsSet()) {
    if (expr.SetDest().IsMem()) {
      expr.SetDest().Visit([&add_reg](const RtlExpr& n) { add_reg(n); });
    }
    expr.SetSrc().Visit([&add_reg](const RtlExpr& n) { add_reg(n); });
    return;
  }
  expr.Visit([&add_reg](const RtlExpr& n) { add_reg(n); });
}

// Mirrors `sched.c:1382` (`result_ready_cost`) and `config/mips/mips.md:153-307`:
// returns true if placing `slot_pat` at `cand_pos` would land within the
// unsatisfied multi-cycle latency window of an in-block producer of one of its
// source registers.
bool SlotConsumesUnsatisfiedProducerLatency(const std::vector<std::string>& new_insns,
                                            size_t limit_pos, size_t cand_pos,
                                            const RtlExpr& slot_pat,
                                            const sched_model::MachineModel& mm) {
  std::vector<int> read_regs;
  CollectReadRegs(slot_pat, &read_regs);
  for (int r : read_regs) {
    if (r <= 0 || r == 29 || r >= 67) {
      continue;
    }
    for (size_t k = std::min(limit_pos, new_insns.size()); k > 0; --k) {
      auto pk = ParsePatternAndNotes(new_insns[k - 1]);
      if (!pk.ok()) {
        continue;
      }
      std::vector<int> defs;
      CollectDefinedRegs(pk->pattern, &defs);
      if (std::find(defs.begin(), defs.end(), r) == defs.end()) {
        continue;
      }
      const int ready_cost = mm.ResultReadyCost(*pk, sched_model::Phase::kSched2);
      if (ready_cost > 1) {
        const size_t p_idx = k - 1;
        size_t active_between = 0;
        for (size_t u = p_idx + 1; u < cand_pos && u < new_insns.size(); ++u) {
          auto pu = ParsePatternAndNotes(new_insns[u]);
          if (pu.ok() && pu->pattern.op != RtlOp::kNote && pu->pattern.op != RtlOp::kUse &&
              pu->pattern.op != RtlOp::kClobber) {
            ++active_between;
          }
        }
        if (active_between + 1 < static_cast<size_t>(ready_cost)) {
          return true;
        }
      }
      break;
    }
  }
  return false;
}

size_t FindConditionChainInsertPos(const RtlControlFlowGraph& cfg, size_t b,
                                   const std::vector<std::string>& new_insns,
                                   size_t orig_insert_pos, const RtlPatternAndNotes& slot_pat,
                                   const RtlExpr& head_expr, bool runs_sched2,
                                   const MipsDelaySlotOptions& delay_opts,
                                   const sched_model::MachineModel& mm) {
  const RtlExpr* ite = GetCondJumpIfThenElse(head_expr);
  if (ite == nullptr || orig_insert_pos == 0) {
    return orig_insert_pos;
  }
  size_t best_pos = orig_insert_pos;
  auto prev_parsed = ParsePatternAndNotes(new_insns[orig_insert_pos - 1]);
  if (prev_parsed.ok() && prev_parsed->pattern.IsSet() && prev_parsed->pattern.SetDest().IsReg() &&
      !(runs_sched2 && IsMipsFcmpExpr(prev_parsed->pattern)) &&
      (prev_parsed->pattern.SetSrc().IsComparison() ||
       (runs_sched2 && prev_parsed->pattern.SetSrc().IsConstInt() &&
        prev_parsed->pattern.SetDest().RegNo() >= 1 &&
        prev_parsed->pattern.SetDest().RegNo() < 32 &&
        !IsRegLiveInAnySucc(cfg, b, prev_parsed->pattern.SetDest().RegNo()))) &&
      ite->children[0].ContainsReg(prev_parsed->pattern.SetDest().RegNo()) &&
      !ExprHasMem(prev_parsed->pattern) &&
      !PatternsConflictForReorg(prev_parsed->pattern, slot_pat.pattern) &&
      !RegNotesConflictWithExpr(slot_pat.reg_notes, prev_parsed->pattern) &&
      !RegNotesConflictWithExpr(prev_parsed->reg_notes, slot_pat.pattern)) {
    best_pos = orig_insert_pos - 1;
  }

  const int slot_dst_reg = (slot_pat.pattern.IsSet() && slot_pat.pattern.SetDest().IsReg())
                               ? slot_pat.pattern.SetDest().RegNo()
                               : -1;
  auto prior_sets_slot_dst_before = [&](size_t limit) -> bool {
    if (b == 0 || slot_dst_reg < 1 || slot_dst_reg >= 32) {
      return false;
    }
    for (size_t pi = 0; pi < limit; ++pi) {
      auto pp = ParsePatternAndNotes(new_insns[pi]);
      if (pp.ok() && pp->pattern.IsSet() && pp->pattern.SetDest().IsReg() &&
          pp->pattern.SetDest().RegNo() == slot_dst_reg) {
        return true;
      }
    }
    return false;
  };

  const bool has_prior_slot_dst_def = prior_sets_slot_dst_before(orig_insert_pos);
  absl::btree_set<int> cond_chain_regs;
  ite->children[0].Visit([&](const RtlExpr& n) {
    if (n.IsReg() && n.RegNo() >= 1 && n.RegNo() < 32 &&
        (has_prior_slot_dst_def || !IsRegLiveInAnySucc(cfg, b, n.RegNo()))) {
      cond_chain_regs.insert(n.RegNo());
    }
  });
  if (!cond_chain_regs.empty()) {
    size_t scan_pos = orig_insert_pos;
    while (scan_pos > 0) {
      auto cand = ParsePatternAndNotes(new_insns[scan_pos - 1]);
      if (!cand.ok() || !cand->pattern.IsSet() || !cand->pattern.SetDest().IsReg()) {
        break;
      }
      // Without `sched2`, `reload` (`reload1.c:6239`) emits stack input reloads
      // immediately before the comparison insn that consumes them; do not split
      // an adjacent `[sp/fp+off]` input reload from its condition-chain consumer.
      bool is_non_sched2_stack_input_reload = false;
      if (!runs_sched2 && cand->pattern.SetSrc().IsMem() && !cand->pattern.SetSrc().flags.volatil &&
          cand->pattern.SetSrc().children.size() == 1) {
        const RtlExpr& addr = cand->pattern.SetSrc().children[0];
        is_non_sched2_stack_input_reload =
            (addr.IsReg() && (addr.RegNo() == 29 || addr.RegNo() == 30)) ||
            (addr.op == RtlOp::kPlus && addr.children.size() == 2 && addr.children[0].IsReg() &&
             (addr.children[0].RegNo() == 29 || addr.children[0].RegNo() == 30) &&
             addr.children[1].IsConstInt());
      }
      // `reorg.c:2704-2705, 2739, 2745-2747`: when an earlier insn in `b` sets
      // `slot_dst_reg`, leaving `slot` immediately before the branch causes
      // `update_block`'s `(use (insn slot))` to pollute `mark_target_live_regs`
      // with `slot_dst_reg` because `reorg.c:2739` breaks on the `SEQUENCE`
      // before `reorg.c:2747` can re-clear `set.regs & ~needed.regs`. Hoist
      // across non-volatile condition-chain loads and address copies as well so
      // `reorg.c:2747` runs after `(use (insn slot))`.
      const bool prior_def_before_cand = prior_sets_slot_dst_before(scan_pos - 1);
      const bool is_live_in_reset_cond_mem_load = prior_def_before_cand &&
                                                  cand->pattern.SetSrc().IsMem() &&
                                                  !cand->pattern.SetSrc().flags.volatil;
      const bool is_live_in_reset_cond_reg_copy =
          prior_def_before_cand && cand->pattern.SetSrc().IsReg();
      if ((runs_sched2 && IsMipsFcmpExpr(cand->pattern)) ||
          (ExprHasMem(cand->pattern) && !is_non_sched2_stack_input_reload &&
           !is_live_in_reset_cond_mem_load) ||
          !(IsPureBranchCondChainSetSrc(cand->pattern.SetSrc()) ||
            is_non_sched2_stack_input_reload || is_live_in_reset_cond_mem_load ||
            is_live_in_reset_cond_reg_copy ||
            (runs_sched2 && cand->pattern.SetSrc().IsConstInt()))) {
        break;
      }
      const int def_r = cand->pattern.SetDest().RegNo();
      if (def_r < 1 || def_r >= 32 || def_r == slot_dst_reg || !cond_chain_regs.contains(def_r) ||
          (!prior_def_before_cand && IsRegLiveInAnySucc(cfg, b, def_r))) {
        break;
      }
      if (!CanBackwardSimpleDelayScanPickSlotAt(new_insns, scan_pos - 1, orig_insert_pos, slot_pat,
                                                head_expr, delay_opts,
                                                /*allow_update_reg_dead_notes=*/false)) {
        break;
      }
      --scan_pos;
      best_pos = scan_pos;
      cand->pattern.SetSrc().Visit([&](const RtlExpr& n) {
        if (n.IsReg() && n.RegNo() >= 1 && n.RegNo() < 32 &&
            (prior_def_before_cand || !IsRegLiveInAnySucc(cfg, b, n.RegNo()))) {
          cond_chain_regs.insert(n.RegNo());
        }
      });
    }
  }
  if (runs_sched2 && best_pos < orig_insert_pos && !prior_sets_slot_dst_before(best_pos) &&
      SlotConsumesUnsatisfiedProducerLatency(new_insns, orig_insert_pos, best_pos, slot_pat.pattern,
                                             mm)) {
    return orig_insert_pos;
  }
  return best_pos;
}

bool TargetFallthroughPredEndsWithSlotPat(const RtlControlFlowGraph& cfg, size_t jumper_b,
                                          size_t target_b, const RtlExpr& slot_pat) {
  if (target_b == 0 || target_b >= cfg.rpo_blocks.size() || target_b - 1 == jumper_b) {
    return false;
  }
  const auto& pred_blk = cfg.rpo_blocks[target_b - 1];
  bool has_ft_edge = false;
  for (size_t s : pred_blk.successors) {
    if (s == target_b) {
      has_ft_edge = true;
      break;
    }
  }
  if (!has_ft_edge || pred_blk.instructions.empty()) {
    return false;
  }
  for (size_t idx = pred_blk.instructions.size(); idx > 0; --idx) {
    auto p = ParsePatternAndNotes(pred_blk.instructions[idx - 1]);
    if (!p.ok()) {
      return false;
    }
    if (p->pattern.op == RtlOp::kNote || p->pattern.op == RtlOp::kUse ||
        p->pattern.op == RtlOp::kClobber) {
      continue;
    }
    if (IsUncondJumpOrReturnOrTableJumpTopExpr(p->pattern)) {
      return false;
    }
    return p->pattern == slot_pat;
  }
  return false;
}

void StripNewlyFoldedEarlyclobberDiOutputReloadDeadNotes(
    const std::vector<std::vector<bool>>& is_newly_folded, RtlControlFlowGraph* cfg) {
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    RtlBasicBlock& blk = cfg->rpo_blocks[b];
    if (b >= is_newly_folded.size() || blk.instructions.size() != is_newly_folded[b].size()) {
      continue;
    }
    std::vector<RtlPatternAndNotes> pns(blk.instructions.size());
    bool all_ok = true;
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      auto parsed = ParsePatternAndNotes(blk.instructions[i]);
      if (!parsed.ok()) {
        all_ok = false;
        break;
      }
      if (i < blk.rtl_insns.size() && blk.rtl_insns[i].has_explicit_call_fusage &&
          !parsed->has_explicit_call_fusage) {
        parsed->has_explicit_call_fusage = true;
        parsed->call_fusage = blk.rtl_insns[i].call_fusage;
      }
      pns[i] = std::move(*parsed);
    }
    if (!all_ok) {
      continue;
    }

    auto collect_di_gpr_uses_defs = [](const RtlPatternAndNotes& pn, uint64_t* uses, uint64_t* defs,
                                       bool* is_call, bool* is_ctrl) {
      *uses = 0;
      *defs = 0;
      *is_call = false;
      *is_ctrl = false;
      const RtlExpr& pat = pn.pattern;
      pat.Visit([&](const RtlExpr& n) {
        if (n.op == RtlOp::kCall) {
          *is_call = true;
        }
        if (n.op == RtlOp::kReturn || (n.IsSet() && n.SetDest().op == RtlOp::kPc)) {
          *is_ctrl = true;
        }
      });
      auto mark_reg = [](const RtlExpr& r, uint64_t* mask) {
        if (!r.IsHardReg()) {
          return;
        }
        const int rn = r.RegNo();
        const int nw = MipsHardRegNregs(rn, r.mode, /*gp64=*/false, /*fp64=*/false);
        for (int w = 0; w < nw; ++w) {
          if (rn + w >= 0 && rn + w < 64) {
            *mask |= (uint64_t{1} << (rn + w));
          }
        }
      };
      auto walk = [&](const auto& self, const RtlExpr& e, bool in_dst) -> void {
        if (e.op == RtlOp::kMem) {
          for (const RtlExpr& ch : e.children) {
            self(self, ch, false);
          }
          return;
        }
        if (e.op == RtlOp::kSet) {
          self(self, e.SetSrc(), false);
          self(self, e.SetDest(), true);
          return;
        }
        if (e.op == RtlOp::kClobber) {
          if (!e.children.empty()) {
            mark_reg(e.children[0], defs);
          }
          return;
        }
        if (e.IsHardReg()) {
          mark_reg(e, in_dst ? defs : uses);
          return;
        }
        for (const RtlExpr& ch : e.children) {
          self(self, ch, in_dst);
        }
      };
      walk(walk, pat, false);
      if (*is_call) {
        for (int r : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 31}) {
          *defs |= (uint64_t{1} << r);
        }
        for (const RtlExpr& fu : pn.call_fusage) {
          walk(walk, fu, false);
        }
      }
    };

    const size_t n = pns.size();
    std::vector<uint64_t> uses_v(n, 0), defs_v(n, 0);
    std::vector<bool> call_v(n, false), ctrl_v(n, false);
    for (size_t i = 0; i < n; ++i) {
      bool is_call = false;
      bool is_ctrl = false;
      collect_di_gpr_uses_defs(pns[i], &uses_v[i], &defs_v[i], &is_call, &is_ctrl);
      call_v[i] = is_call;
      ctrl_v[i] = is_ctrl;
    }
    uint64_t live_out = 0;
    for (size_t succ : blk.successors) {
      const auto it = cfg->sideband.basic_block_live_at_start.find(static_cast<int>(succ));
      if (it != cfg->sideband.basic_block_live_at_start.end()) {
        for (int r : it->second) {
          if (r >= 0 && r < 64) {
            live_out |= (uint64_t{1} << r);
          }
        }
      }
    }
    std::vector<uint64_t> live_after(n, 0);
    uint64_t cur = live_out;
    for (size_t rev = n; rev > 0; --rev) {
      const size_t i = rev - 1;
      live_after[i] = cur;
      cur = (cur & ~defs_v[i]) | uses_v[i];
    }

    bool blk_modified = false;
    for (size_t s = 1; s < n; ++s) {
      const RtlExpr& mv = pns[s].pattern;
      if (!mv.IsSet() || !mv.SetDest().IsHardReg() || mv.SetDest().mode != RtlMachineMode::kDi ||
          !mv.SetSrc().IsHardReg() || mv.SetSrc().mode != RtlMachineMode::kDi) {
        continue;
      }
      const int dst_hr = mv.SetDest().RegNo();
      const int scr_hr = mv.SetSrc().RegNo();
      if (dst_hr < 2 || dst_hr > 24 || scr_hr < 2 || scr_hr > 24 || dst_hr == scr_hr) {
        continue;
      }
      const uint64_t scr_m = (uint64_t{3} << scr_hr);
      if ((live_after[s] & scr_m) != 0) {
        continue;
      }
      for (size_t rev = s; rev > 0; --rev) {
        const size_t p = rev - 1;
        if ((defs_v[p] & scr_m) != 0) {
          const RtlExpr& pp = pns[p].pattern;
          if (pp.op == RtlOp::kParallel && pp.children.size() >= 2 && pp.children[0].IsSet() &&
              pp.children[1].op == RtlOp::kClobber && pp.children[0].SetDest().IsHardReg() &&
              pp.children[0].SetDest().mode == RtlMachineMode::kDi &&
              pp.children[0].SetDest().RegNo() == scr_hr && (uses_v[p] & scr_m) == 0) {
            bool clobber_overlaps_dst = false;
            for (size_t c = 1; c < pp.children.size(); ++c) {
              if (pp.children[c].op == RtlOp::kClobber && !pp.children[c].children.empty() &&
                  pp.children[c].children[0].IsHardReg()) {
                const int chr = pp.children[c].children[0].RegNo();
                const int cnw =
                    MipsHardRegNregs(chr, pp.children[c].children[0].mode, false, false);
                if (std::max(dst_hr, chr) < std::min(dst_hr + 2, chr + cnw)) {
                  clobber_overlaps_dst = true;
                }
              }
            }
            const RtlExpr& rhs = pp.children[0].SetSrc();
            const bool plus_imm_same_dst =
                rhs.op == RtlOp::kPlus && rhs.children.size() == 2 && rhs.children[0].IsHardReg() &&
                rhs.children[0].RegNo() == dst_hr && rhs.children[1].IsConstInt();
            const uint64_t dst_m = (uint64_t{3} << dst_hr);
            if (!clobber_overlaps_dst &&
                ((rhs.op == RtlOp::kPlus && !plus_imm_same_dst) || rhs.op == RtlOp::kMinus ||
                 rhs.op == RtlOp::kAshift || rhs.op == RtlOp::kAshiftrt ||
                 rhs.op == RtlOp::kLshiftrt) &&
                (uses_v[p] & dst_m) != 0) {
              auto& notes = pns[s].reg_notes;
              const size_t before = notes.size();
              notes.erase(std::remove_if(notes.begin(), notes.end(),
                                         [scr_hr](const RtlRegNote& rn) {
                                           return rn.kind == RtlMachineMode::kRegDead &&
                                                  rn.datum.IsReg() && rn.datum.RegNo() == scr_hr;
                                         }),
                          notes.end());
              if (notes.size() != before) {
                blk.instructions[s] = FormatGccPrintRtlPatternAndNotes(
                    pns[s].pattern, pns[s].reg_notes, pns[s].bracketed_notes, /*call_fusage=*/{});
                blk_modified = true;
              }
            }
          }
          break;
        }
        if ((uses_v[p] & scr_m) != 0 || call_v[p] || ctrl_v[p]) {
          break;
        }
      }
    }
    if (blk_modified) {
      blk.SyncRtlInsnsFromInstructions();
      for (size_t i = 0; i < blk.rtl_insns.size() && i < pns.size(); ++i) {
        if (pns[i].has_explicit_call_fusage && !blk.rtl_insns[i].has_explicit_call_fusage) {
          blk.rtl_insns[i].has_explicit_call_fusage = true;
          blk.rtl_insns[i].call_fusage = pns[i].call_fusage;
        }
      }
    }
  }
}

void RecombineReorgSplitIdioms(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                               std::optional<size_t> unpacked_epilogue_delay_idx) {
  const ParsedCompilerFlags flags = ParseCompilationProfileFlags(profile);
  if (flags.opt_level <= 0 || cfg->rpo_blocks.empty()) {
    return;
  }
  bool gp64 = false;
  bool fp64 = false;
  DetectMipsRegisterWidthFlags(*cfg, &profile, &gp64, &fp64);

  std::vector<std::vector<RtlPatternAndNotes>> parsed_blocks(cfg->rpo_blocks.size());
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    parsed_blocks[b].reserve(cfg->rpo_blocks[b].instructions.size());
    for (size_t i = 0; i < cfg->rpo_blocks[b].instructions.size(); ++i) {
      auto parsed = ParsePatternAndNotes(cfg->rpo_blocks[b].instructions[i]);
      if (!parsed.ok()) {
        return;
      }
      if (i < cfg->rpo_blocks[b].rtl_insns.size() &&
          cfg->rpo_blocks[b].rtl_insns[i].has_explicit_call_fusage &&
          !parsed->has_explicit_call_fusage) {
        parsed->has_explicit_call_fusage = true;
        parsed->call_fusage = cfg->rpo_blocks[b].rtl_insns[i].call_fusage;
      }
      parsed_blocks[b].push_back(std::move(*parsed));
    }
  }
  bool has_unpacked_epilogue_delay = false;
  if (unpacked_epilogue_delay_idx.has_value() &&
      *unpacked_epilogue_delay_idx < parsed_blocks.back().size() &&
      parsed_blocks.back()[*unpacked_epilogue_delay_idx].reg_notes.empty()) {
    parsed_blocks.back()[*unpacked_epilogue_delay_idx].reg_notes.push_back(
        RtlRegNote{.kind = RtlMachineMode::kVoid, .datum = RtlExpr::MakeConstInt(0)});
    has_unpacked_epilogue_delay = true;
  }

  bool recombined_split_movstrsi = false;
  for (size_t b = 0; b < parsed_blocks.size(); ++b) {
    if (TryRecombineAdjacentSplitMovstrsiInBlock(&parsed_blocks[b],
                                                 /*mark_newly_folded_sentinel=*/true, gp64)) {
      recombined_split_movstrsi = true;
    }
  }

  bool folded_multi_insn = false;
  absl::btree_set<int> compare_di_pairs;
  absl::btree_set<int> existing_di_regs;
  bool has_di_witness = false;
  if (!gp64) {
    for (size_t b = 0; b < parsed_blocks.size(); ++b) {
      if (TryFoldGp32DiMultiInsnIdiomsInBlock(*cfg, b, /*mark_newly_folded_sentinel=*/true,
                                              &parsed_blocks[b])) {
        folded_multi_insn = true;
      }
    }
    CollectCompareDiamondDiPairs(parsed_blocks, &compare_di_pairs);
    bool has_any_di = false;
    CollectExistingDiEvenRegs(parsed_blocks, &existing_di_regs, &has_any_di);
    has_di_witness = has_any_di || !compare_di_pairs.empty();
  }
  const MipsMovstrsiFoldOptions movstrsi_opts{
      .gp64 = gp64,
      .fp64 = fp64,
      .has_di_witness = has_di_witness,
      .skip_unfilled_dbr_jump_tail = false,
      .allow_delay_slot_split_movstrsi = false,
      .mark_newly_folded_sentinel = true,
  };
  for (size_t b = 0; b < parsed_blocks.size(); ++b) {
    if (TryFoldMovstrsiBlockMovesInBlock(*cfg, b, movstrsi_opts, &parsed_blocks[b])) {
      folded_multi_insn = true;
    }
  }
  if (has_di_witness) {
    const int frame_size = DetectStackFrameSize(*cfg);
    const MipsWitnessedDiFoldOptions witnessed_opts{
        .allow_noncontiguous_reg_move = true,
        .mark_newly_folded_sentinel = true,
    };
    if (TryFoldGp32DiWitnessedIdioms(*cfg, frame_size, compare_di_pairs, existing_di_regs,
                                     witnessed_opts, &parsed_blocks)) {
      folded_multi_insn = true;
    }
  }

  if (!recombined_split_movstrsi && !folded_multi_insn && !has_unpacked_epilogue_delay) {
    return;
  }

  bool has_remaining_sequence = false;
  for (const auto& blk : parsed_blocks) {
    for (const auto& pn : blk) {
      if (pn.pattern.op == RtlOp::kSequence) {
        has_remaining_sequence = true;
        break;
      }
    }
  }

  std::vector<std::vector<bool>> is_newly_folded(cfg->rpo_blocks.size());
  std::vector<std::vector<std::string>> preserved_insns(cfg->rpo_blocks.size());
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    is_newly_folded[b].resize(parsed_blocks[b].size(), false);
    preserved_insns[b].reserve(parsed_blocks[b].size());
    cfg->rpo_blocks[b].instructions.clear();
    cfg->rpo_blocks[b].instructions.reserve(parsed_blocks[b].size());
    for (size_t i = 0; i < parsed_blocks[b].size(); ++i) {
      RtlPatternAndNotes& pn = parsed_blocks[b][i];
      if (!pn.reg_notes.empty() && pn.reg_notes.front().kind == RtlMachineMode::kVoid) {
        pn.reg_notes.clear();
        is_newly_folded[b][i] = true;
      }
      std::string rendered = FormatGccPrintRtlPatternAndNotes(
          pn.pattern, pn.reg_notes, pn.bracketed_notes, /*call_fusage=*/{});
      preserved_insns[b].push_back(rendered);
      cfg->rpo_blocks[b].instructions.push_back(std::move(rendered));
    }
    cfg->rpo_blocks[b].SyncRtlInsnsFromInstructions();
    for (size_t i = 0; i < cfg->rpo_blocks[b].rtl_insns.size() && i < parsed_blocks[b].size();
         ++i) {
      if (parsed_blocks[b][i].has_explicit_call_fusage &&
          !cfg->rpo_blocks[b].rtl_insns[i].has_explicit_call_fusage) {
        cfg->rpo_blocks[b].rtl_insns[i].has_explicit_call_fusage = true;
        cfg->rpo_blocks[b].rtl_insns[i].call_fusage = parsed_blocks[b][i].call_fusage;
      }
    }
  }

  if (has_remaining_sequence) {
    RecomputePostReloadLiveAtStart(cfg, profile);
    return;
  }

  const auto saved_max_regno = cfg->sideband.max_regno;
  const auto saved_n_refs = cfg->sideband.reg_n_refs;
  const auto saved_n_sets = cfg->sideband.reg_n_sets;
  const auto saved_n_deaths = cfg->sideband.reg_n_deaths;
  const auto saved_live_length = cfg->sideband.reg_live_length;
  const auto saved_calls_crossed = cfg->sideband.reg_n_calls_crossed;

  ReconstructRtlLiveness(cfg, profile, {.reload_completed = true, .update_reg_notes = true});

  if (folded_multi_insn && !gp64) {
    StripNewlyFoldedEarlyclobberDiOutputReloadDeadNotes(is_newly_folded, cfg);
  }
  NormalizePostReloadHardRegNotes(cfg, profile,
                                  /*strip_jump2_consumed_deaths=*/!folded_multi_insn);
  if (folded_multi_insn) {
    if (flags.opt_level > 0) {
      RestoreNoConflictExtendClobbers(cfg, gp64, fp64, flags.RunsSched2(), &profile);
    }
    SynthesizePostReloadMemRegEquivNotes(cfg, profile);
    // `toplev.c:3028-3034, 3105-3118`, `sched.c:2779-3018, 3415-3611`:
    // `ReconstructRtlLiveness` above rebuilt `REG_DEAD` after folding
    // delay-slot-split multi-insn idioms (such as a trailing `adddi3` split
    // across `j $31`); re-run `sched2` pure-reader / `combine_regs` `REG_DEAD`
    // attribution and `sched` note ordering just like Stage 0
    // (`InvertFinalScanInsnLinesToCfg`).
    if (flags.RunsSched1()) {
      if (flags.RunsSched2()) {
        sched_model::AttributeSched2PureReaderRegDeadNotes(cfg, profile);
      }
      // Mirrors `toplev.c:3117` -> `toplev.c:3140-3142`: run `jump2` death
      // stripping (`jump.c:427-463`) strictly once after `sched2` attribution.
      StripJump2NoopMoveConsumedDeaths(cfg, profile);
      CanonicalizeCfgLivenessNoteOrder(cfg, profile, /*sched_note_order=*/true,
                                       /*reload_completed=*/true);
    } else {
      StripJump2NoopMoveConsumedDeaths(cfg, profile);
    }
  }

  if (!folded_multi_insn) {
    for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
      if (cfg->rpo_blocks[b].instructions.size() != preserved_insns[b].size()) {
        continue;
      }
      bool restored_any = false;
      for (size_t i = 0; i < preserved_insns[b].size(); ++i) {
        if (!is_newly_folded[b][i] && cfg->rpo_blocks[b].instructions[i] != preserved_insns[b][i]) {
          cfg->rpo_blocks[b].instructions[i] = std::move(preserved_insns[b][i]);
          restored_any = true;
        }
      }
      if (restored_any) {
        cfg->rpo_blocks[b].SyncRtlInsnsFromInstructions();
        for (size_t i = 0; i < cfg->rpo_blocks[b].rtl_insns.size() && i < parsed_blocks[b].size();
             ++i) {
          if (parsed_blocks[b][i].has_explicit_call_fusage &&
              !cfg->rpo_blocks[b].rtl_insns[i].has_explicit_call_fusage) {
            cfg->rpo_blocks[b].rtl_insns[i].has_explicit_call_fusage = true;
            cfg->rpo_blocks[b].rtl_insns[i].call_fusage = parsed_blocks[b][i].call_fusage;
          }
        }
      }
    }
  }

  cfg->sideband.max_regno = saved_max_regno;
  cfg->sideband.reg_n_refs = saved_n_refs;
  cfg->sideband.reg_n_sets = saved_n_sets;
  cfg->sideband.reg_n_deaths = saved_n_deaths;
  cfg->sideband.reg_live_length = saved_live_length;
  cfg->sideband.reg_n_calls_crossed = saved_calls_crossed;
}

struct PreservedFallthroughZeroDead {
  size_t block_idx = 0;
  RtlExpr pattern;
  std::string insn_str;
};

std::vector<PreservedFallthroughZeroDead> CollectFallthroughRelaxedZeroDeadInsns(
    const RtlControlFlowGraph& cfg) {
  std::vector<PreservedFallthroughZeroDead> saved;
  for (size_t b = 0; b < cfg.rpo_blocks.size(); ++b) {
    const RtlBasicBlock& blk = cfg.rpo_blocks[b];
    if (blk.successors.empty()) {
      continue;
    }
    size_t real_insn_count = 0;
    std::optional<size_t> last_real_idx;
    RtlPatternAndNotes last_real_pn;
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      auto parsed = ParsePatternAndNotes(blk.instructions[i]);
      if (!parsed.ok()) {
        real_insn_count = 0;
        break;
      }
      if (parsed->pattern.op == RtlOp::kNote || parsed->pattern.op == RtlOp::kUse ||
          parsed->pattern.op == RtlOp::kClobber) {
        continue;
      }
      ++real_insn_count;
      last_real_idx = i;
      last_real_pn = std::move(*parsed);
    }
    if (real_insn_count >= 2 && last_real_idx.has_value() &&
        !IsAnyJumpOrReturnTopExpr(last_real_pn.pattern) && HasRegDeadConstZeroNote(last_real_pn)) {
      saved.push_back(PreservedFallthroughZeroDead{
          .block_idx = b,
          .pattern = std::move(last_real_pn.pattern),
          .insn_str = blk.instructions[*last_real_idx],
      });
    }
  }
  return saved;
}

void RestoreFallthroughRelaxedZeroDeadInsns(
    RtlControlFlowGraph* cfg, const std::vector<PreservedFallthroughZeroDead>& saved) {
  for (const PreservedFallthroughZeroDead& entry : saved) {
    if (entry.block_idx >= cfg->rpo_blocks.size()) {
      continue;
    }
    RtlBasicBlock& blk = cfg->rpo_blocks[entry.block_idx];
    std::optional<size_t> last_real_idx;
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      auto parsed = ParsePatternAndNotes(blk.instructions[i]);
      if (!parsed.ok()) {
        last_real_idx.reset();
        break;
      }
      if (parsed->pattern.op == RtlOp::kNote || parsed->pattern.op == RtlOp::kUse ||
          parsed->pattern.op == RtlOp::kClobber) {
        continue;
      }
      last_real_idx = i;
    }
    if (!last_real_idx.has_value()) {
      continue;
    }
    auto cur_parsed = ParsePatternAndNotes(blk.instructions[*last_real_idx]);
    if (cur_parsed.ok() && cur_parsed->pattern == entry.pattern &&
        blk.instructions[*last_real_idx] != entry.insn_str) {
      blk.instructions[*last_real_idx] = entry.insn_str;
      blk.SyncRtlInsnsFromInstructions();
    }
  }
}

MipsDelaySlotKind DelaySlotKindForHeadSub(const RtlExpr& head_sub, const RtlExpr& head_pat) {
  if (head_sub.op == RtlOp::kCallInsn) {
    return MipsDelaySlotKind::kCall;
  }
  if (IsCondJumpExpr(head_pat)) {
    return MipsDelaySlotKind::kBranch;
  }
  return MipsDelaySlotKind::kJump;
}

// Mirrors `reload1.c:6475-6493` (`emit_reload_insns`): without `sched2` (`-O1`),
// restores argument-setup order for multi-word `DImode`/`DFmode` call args
// without splitting an adjacent FPR/HI/LO output reload from its producer.
size_t ComputeO1CallDelaySlotUnpackPos(const std::vector<std::string>& new_insns,
                                       size_t slot_insert_pos, const RtlPatternAndNotes& slot_pat,
                                       bool gp64, bool fp64) {
  auto call_arg_slot_rank = [](const RtlExpr& pat) -> int {
    if (!pat.IsSet() || !pat.SetDest().IsReg() || pat.SetDest().flags.integrated) {
      return -1;
    }
    switch (pat.SetDest().RegNo()) {
      case 4:
      case 44:
        return 0;
      case 5:
      case 46:
        return 1;
      case 6:
        return 2;
      case 7:
        return 3;
      default:
        return -1;
    }
  };
  auto is_multi_insn_arg_move = [&](const RtlExpr& pat) -> bool {
    if (!pat.IsSet() || !pat.SetDest().IsReg()) {
      return false;
    }
    const RtlMachineMode dm = pat.SetDest().mode;
    const int dr = pat.SetDest().RegNo();
    if (!gp64 && dm == RtlMachineMode::kDi && dr < 32) {
      return true;
    }
    if (!fp64 && dm == RtlMachineMode::kDf &&
        (dr < 32 || (pat.SetSrc().IsReg() && pat.SetSrc().RegNo() < 32))) {
      return true;
    }
    return false;
  };
  auto is_adjacent_output_reload_of_prev = [&](size_t idx, const RtlPatternAndNotes& mv) -> bool {
    if (idx == 0 || !mv.pattern.IsSet() || !mv.pattern.SetDest().IsReg() ||
        !mv.pattern.SetSrc().IsReg()) {
      return false;
    }
    const int dst_hr = mv.pattern.SetDest().RegNo();
    const int src_hr = mv.pattern.SetSrc().RegNo();
    const bool is_fp_or_md_src = (src_hr >= 32 && src_hr < 64) || src_hr == 64 || src_hr == 65;
    if (dst_hr >= 32 || !is_fp_or_md_src) {
      return false;
    }
    for (const RtlRegNote& note : mv.reg_notes) {
      if (note.kind == RtlMachineMode::kRegDead && note.datum.IsReg() &&
          note.datum.RegNo() == src_hr) {
        return false;
      }
    }
    auto prev2_p = ParsePatternAndNotes(new_insns[idx - 1]);
    if (!prev2_p.ok()) {
      return false;
    }
    const RtlExpr* pset = nullptr;
    if (prev2_p->pattern.IsSet()) {
      pset = &prev2_p->pattern;
    } else if (prev2_p->pattern.op == RtlOp::kParallel && !prev2_p->pattern.children.empty() &&
               prev2_p->pattern.children[0].IsSet()) {
      pset = &prev2_p->pattern.children[0];
    }
    return pset != nullptr && pset->SetDest().IsReg() && pset->SetDest().RegNo() == src_hr &&
           !pset->SetSrc().IsReg();
  };

  const int slot_rank = call_arg_slot_rank(slot_pat.pattern);
  while (slot_rank >= 0 && slot_insert_pos > 0) {
    auto prev_p = ParsePatternAndNotes(new_insns[slot_insert_pos - 1]);
    if (!prev_p.ok() || !is_multi_insn_arg_move(prev_p->pattern) ||
        call_arg_slot_rank(prev_p->pattern) <= slot_rank ||
        is_adjacent_output_reload_of_prev(slot_insert_pos - 1, *prev_p) ||
        PatternsConflictForReorg(prev_p->pattern, slot_pat.pattern) ||
        RegNotesConflictWithExpr(slot_pat.reg_notes, prev_p->pattern) ||
        RegNotesConflictWithExpr(prev_p->reg_notes, slot_pat.pattern)) {
      break;
    }
    --slot_insert_pos;
  }
  return slot_insert_pos;
}

// Computes the initial unpack position for `slot_pat` ahead of `head_pat`
// (`reorg.c:2901-2955`): skips trailing `USE`/`CLOBBER` markers (`reorg.c:2917-2918`),
// preserves `jump.c:1978` cross-jump ordering and branch condition-chain
// contiguity, and leaves `-O2` `sched2`/`sched1` preimage placement to the
// forward-verified `SelectSchedAchievableDelaySlotPositions` pass.
size_t ComputeSimpleDelaySlotUnpackPos(const RtlControlFlowGraph& out, size_t b, bool is_last_insn,
                                       const RtlExpr& head_sub, const RtlPatternAndNotes& head_pat,
                                       const RtlPatternAndNotes& slot_pat,
                                       const std::vector<std::string>& new_insns,
                                       const CompilationProfile& profile,
                                       const ParsedCompilerFlags& flags,
                                       const sched_model::MachineModel& mm, bool gp64, bool fp64) {
  const bool runs_sched2 = flags.RunsSched2();
  size_t slot_insert_pos = new_insns.size();
  while (slot_insert_pos > 0) {
    auto prev_parsed = ParsePatternAndNotes(new_insns[slot_insert_pos - 1]);
    if (prev_parsed.ok() &&
        (prev_parsed->pattern.op == RtlOp::kUse || prev_parsed->pattern.op == RtlOp::kClobber)) {
      --slot_insert_pos;
    } else {
      break;
    }
  }
  const size_t orig_insert_pos = slot_insert_pos;
  const MipsDelaySlotOptions delay_opts =
      MakeMipsDelaySlotOptions(profile, DelaySlotKindForHeadSub(head_sub, head_pat.pattern),
                               MipsDelaySlotAnnulMode::kNormal, gp64, fp64);
  if (!IsEligibleForMipsDelaySlot(slot_pat.pattern, delay_opts)) {
    return orig_insert_pos;
  }

  // `jump.c:1978` (`find_cross_jump`): if a simple unconditional jump's
  // fallthrough sibling already ends with `slot_pat`, `slot_pat` must have sat
  // ahead of an ineligible load rather than at the tail of block `b` before
  // `jump2` ran.
  if (is_last_insn && head_sub.op == RtlOp::kJumpInsn && IsSimpleUncondJumpExpr(head_pat.pattern) &&
      out.rpo_blocks[b].successors.size() == 1 && slot_insert_pos > 0 &&
      !ExprHasMem(slot_pat.pattern)) {
    if (TargetFallthroughPredEndsWithSlotPat(out, b, out.rpo_blocks[b].successors[0],
                                             slot_pat.pattern)) {
      auto prev_parsed = ParsePatternAndNotes(new_insns[slot_insert_pos - 1]);
      if (prev_parsed.ok() && prev_parsed->pattern.IsSet() &&
          prev_parsed->pattern.SetDest().IsReg() && ExprHasMem(prev_parsed->pattern.SetSrc()) &&
          !PatternsConflictForReorg(prev_parsed->pattern, slot_pat.pattern)) {
        --slot_insert_pos;
      }
    }
    return slot_insert_pos;
  }

  if (is_last_insn && head_sub.op == RtlOp::kJumpInsn && IsCondJumpExpr(head_pat.pattern) &&
      slot_insert_pos > 0 && !ExprHasMem(slot_pat.pattern) &&
      !PatternsConflictForReorg(head_pat.pattern, slot_pat.pattern)) {
    return FindConditionChainInsertPos(out, b, new_insns, slot_insert_pos, slot_pat,
                                       head_pat.pattern, runs_sched2, delay_opts, mm);
  }

  if (head_sub.op == RtlOp::kCallInsn && !runs_sched2 && slot_insert_pos > 0) {
    return ComputeO1CallDelaySlotUnpackPos(new_insns, slot_insert_pos, slot_pat, gp64, fp64);
  }
  return slot_insert_pos;
}

struct UnpackedDelaySlotSite {
  size_t block_idx = 0;
  size_t slot_idx = 0;
  size_t head_idx = 0;
  size_t orig_block_size = 0;
  bool head_is_call = false;
};

// Per `reorg.c:2901-2955` (`fill_simple_delay_slots`), `mips.md:453-480`
// (`adddi3_internal_1` big-endian `define_split`), and `mips.md:679-704`
// (`subdi3_internal` big-endian `define_split`), when `reorg` scans backwards
// past delay-slot-ineligible `length > 1` insns (e.g. `xor:DI`, `sw:DI`),
// splits a `DImode` add/sub `PARALLEL` in place, and moves its final word
// (`addu dH, dH, tmp` or `subu dH, dH, tmp`) into the delay slot, hoist the
// unpacked delay-slot insn back behind those intervening insns so
// `RecombineReorgSplitIdioms` can fold all 4 split words back into the
// pre-`reorg` `DImode` `PARALLEL`.
void HoistDelaySlotSplitDiAddSubInsns(RtlControlFlowGraph* cfg,
                                      std::vector<UnpackedDelaySlotSite>* sites,
                                      const CompilationProfile& profile,
                                      const ParsedCompilerFlags& flags, bool gp64, bool fp64) {
  if (cfg == nullptr || sites == nullptr || gp64 || flags.opt_level <= 0 || sites->empty()) {
    return;
  }
  auto plain_si_gpr = [](const RtlExpr& e, int* out_reg) -> bool {
    if (!e.IsHardReg() || e.mode != RtlMachineMode::kSi) {
      return false;
    }
    const int r = e.RegNo();
    if (r < 2 || r > 25) {
      return false;
    }
    *out_reg = r;
    return true;
  };
  auto is_even_pair = [](int hi) { return hi >= 2 && hi <= 24 && (hi % 2) == 0; };

  std::vector<bool> consumed(sites->size(), false);
  for (size_t si = 0; si < sites->size(); ++si) {
    const UnpackedDelaySlotSite& site = (*sites)[si];
    if (site.block_idx >= cfg->rpo_blocks.size()) {
      continue;
    }
    RtlBasicBlock& blk = cfg->rpo_blocks[site.block_idx];
    if (site.slot_idx >= blk.instructions.size() || site.head_idx >= blk.instructions.size() ||
        site.slot_idx >= site.head_idx) {
      continue;
    }
    auto slot_pn = ParsePatternAndNotes(blk.instructions[site.slot_idx]);
    auto head_pn = ParsePatternAndNotes(blk.instructions[site.head_idx]);
    if (!slot_pn.ok() || !head_pn.ok() || !slot_pn->pattern.IsSet()) {
      continue;
    }
    int d_hi = -1;
    if (!plain_si_gpr(slot_pn->pattern.SetDest(), &d_hi) || !is_even_pair(d_hi)) {
      continue;
    }
    const RtlExpr& rhs = slot_pn->pattern.SetSrc();
    if ((rhs.op != RtlOp::kPlus && rhs.op != RtlOp::kMinus) || rhs.children.size() != 2) {
      continue;
    }
    int c0 = -1;
    int c1 = -1;
    if (!plain_si_gpr(rhs.children[0], &c0) || !plain_si_gpr(rhs.children[1], &c1)) {
      continue;
    }
    const bool is_add = (rhs.op == RtlOp::kPlus);
    int tmp = -1;
    if (c0 == d_hi) {
      tmp = c1;
    } else if (is_add && c1 == d_hi) {
      tmp = c0;
    } else {
      continue;
    }
    const int d_lo = d_hi + 1;
    if (tmp == d_hi || tmp == d_lo) {
      continue;
    }

    const MipsDelaySlotKind slot_kind =
        site.head_is_call ? MipsDelaySlotKind::kCall
                          : (IsCondJumpExpr(head_pn->pattern) ? MipsDelaySlotKind::kBranch
                                                              : MipsDelaySlotKind::kJump);
    const MipsDelaySlotOptions delay_opts =
        MakeMipsDelaySlotOptions(profile, slot_kind, MipsDelaySlotAnnulMode::kNormal, gp64, fp64);

    // Scan backwards for the 3-insn split prefix `[k-2, k-1, k]` (`k + 1 < site.slot_idx`).
    std::optional<size_t> target_insert_pos;
    for (size_t k = site.slot_idx; k >= 3; --k) {
      const size_t p2_idx = k - 1;
      if (p2_idx + 1 >= site.slot_idx) {
        continue;
      }
      auto p0 = ParsePatternAndNotes(blk.instructions[p2_idx - 2]);
      auto p1 = ParsePatternAndNotes(blk.instructions[p2_idx - 1]);
      auto p2 = ParsePatternAndNotes(blk.instructions[p2_idx]);
      if (!p0.ok() || !p1.ok() || !p2.ok() || !p0->pattern.IsSet() || !p1->pattern.IsSet() ||
          !p2->pattern.IsSet()) {
        continue;
      }
      bool matched = false;
      if (is_add) {
        int r0_d = -1, r0_a = -1, r0_b = -1;
        int r1_d = -1, r1_a = -1, r1_b = -1;
        int r2_d = -1, r2_a = -1, r2_b = -1;
        if (plain_si_gpr(p0->pattern.SetDest(), &r0_d) && r0_d == d_lo &&
            p0->pattern.SetSrc().op == RtlOp::kPlus && p0->pattern.SetSrc().children.size() == 2 &&
            plain_si_gpr(p0->pattern.SetSrc().children[0], &r0_a) &&
            plain_si_gpr(p0->pattern.SetSrc().children[1], &r0_b) &&
            plain_si_gpr(p1->pattern.SetDest(), &r1_d) && r1_d == tmp &&
            p1->pattern.SetSrc().op == RtlOp::kLtu && p1->pattern.SetSrc().children.size() == 2 &&
            plain_si_gpr(p1->pattern.SetSrc().children[0], &r1_a) && r1_a == d_lo &&
            plain_si_gpr(p1->pattern.SetSrc().children[1], &r1_b) &&
            (r1_b == r0_a || r1_b == r0_b) && plain_si_gpr(p2->pattern.SetDest(), &r2_d) &&
            r2_d == d_hi && p2->pattern.SetSrc().op == RtlOp::kPlus &&
            p2->pattern.SetSrc().children.size() == 2 &&
            plain_si_gpr(p2->pattern.SetSrc().children[0], &r2_a) &&
            plain_si_gpr(p2->pattern.SetSrc().children[1], &r2_b) && is_even_pair(r2_a) &&
            is_even_pair(r2_b) &&
            ((r0_a == r2_a + 1 && r0_b == r2_b + 1) || (r0_a == r2_b + 1 && r0_b == r2_a + 1))) {
          matched = true;
        }
      } else {
        int r0_d = -1, r0_a = -1, r0_b = -1;
        int r1_d = -1, r1_a = -1, r1_b = -1;
        int r2_d = -1, r2_a = -1, r2_b = -1;
        if (plain_si_gpr(p0->pattern.SetDest(), &r0_d) && r0_d == tmp &&
            p0->pattern.SetSrc().op == RtlOp::kLtu && p0->pattern.SetSrc().children.size() == 2 &&
            plain_si_gpr(p0->pattern.SetSrc().children[0], &r0_a) &&
            plain_si_gpr(p0->pattern.SetSrc().children[1], &r0_b) &&
            plain_si_gpr(p1->pattern.SetDest(), &r1_d) && r1_d == d_lo &&
            p1->pattern.SetSrc().op == RtlOp::kMinus && p1->pattern.SetSrc().children.size() == 2 &&
            plain_si_gpr(p1->pattern.SetSrc().children[0], &r1_a) && r1_a == r0_a &&
            plain_si_gpr(p1->pattern.SetSrc().children[1], &r1_b) && r1_b == r0_b &&
            plain_si_gpr(p2->pattern.SetDest(), &r2_d) && r2_d == d_hi &&
            p2->pattern.SetSrc().op == RtlOp::kMinus && p2->pattern.SetSrc().children.size() == 2 &&
            plain_si_gpr(p2->pattern.SetSrc().children[0], &r2_a) &&
            plain_si_gpr(p2->pattern.SetSrc().children[1], &r2_b) && is_even_pair(r2_a) &&
            is_even_pair(r2_b) && r0_a == r2_a + 1 && r0_b == r2_b + 1) {
          matched = true;
        }
      }
      if (!matched) {
        continue;
      }
      std::vector<std::string> without_slot = blk.instructions;
      without_slot.erase(without_slot.begin() + static_cast<ptrdiff_t>(site.slot_idx));
      if (CanBackwardSimpleDelayScanPickSlotAt(without_slot, /*cand_blk_pos=*/p2_idx + 1,
                                               /*orig_head_blk=*/site.head_idx - 1, *slot_pn,
                                               head_pn->pattern, delay_opts,
                                               /*allow_update_reg_dead_notes=*/true)) {
        target_insert_pos = p2_idx + 1;
        break;
      }
    }
    if (!target_insert_pos.has_value()) {
      continue;
    }
    const size_t dst_pos = *target_insert_pos;
    const size_t src_pos = site.slot_idx;
    std::string moved_str = std::move(blk.instructions[src_pos]);
    blk.instructions.erase(blk.instructions.begin() + static_cast<ptrdiff_t>(src_pos));
    blk.instructions.insert(blk.instructions.begin() + static_cast<ptrdiff_t>(dst_pos),
                            std::move(moved_str));
    if (blk.rtl_insns.size() == blk.instructions.size()) {
      RtlInsn moved_rtl = std::move(blk.rtl_insns[src_pos]);
      blk.rtl_insns.erase(blk.rtl_insns.begin() + static_cast<ptrdiff_t>(src_pos));
      blk.rtl_insns.insert(blk.rtl_insns.begin() + static_cast<ptrdiff_t>(dst_pos),
                           std::move(moved_rtl));
    } else {
      blk.SyncRtlInsnsFromInstructions();
    }
    consumed[si] = true;
    for (size_t oj = si + 1; oj < sites->size(); ++oj) {
      UnpackedDelaySlotSite& other = (*sites)[oj];
      if (other.block_idx != site.block_idx) {
        continue;
      }
      if (other.slot_idx >= dst_pos && other.slot_idx < src_pos) {
        ++other.slot_idx;
      }
      if (other.head_idx >= dst_pos && other.head_idx < src_pos) {
        ++other.head_idx;
      }
    }
  }
  std::vector<UnpackedDelaySlotSite> remaining;
  remaining.reserve(sites->size());
  for (size_t si = 0; si < sites->size(); ++si) {
    if (!consumed[si]) {
      remaining.push_back((*sites)[si]);
    }
  }
  *sites = std::move(remaining);
}

// Per `jump.c:1978` (`find_cross_jump`) and `sched.c:2385-2429` (`rank_for_schedule`), when `jump2`
// cross-jumps a multi-cycle FP arithmetic consumer into the head of a join
// block `b` AFTER `sched1`/`sched2`, the combined block `[prefix, rest_of_b]`
// never existed during `sched1`/`sched2`. Do not let
// `SelectSchedAchievableDelaySlotPositions` push that unpacked delay slot back
// past the join block's branch condition chain before Stage 2
// (`InvertDoCrossJump`) splits the cross-jumped prefix.
bool IsCrossJumpedFpConsumerDelaySlot(const RtlControlFlowGraph& cfg, size_t b,
                                      const RtlPatternAndNotes& slot_pn, size_t slot_idx,
                                      size_t head_idx, const sched_model::MachineModel& mm) {
  if (b == 0 || b >= cfg.rpo_blocks.size() || slot_idx + 1 >= head_idx) {
    return false;
  }
  const RtlExpr& pat = slot_pn.pattern;
  if (!pat.IsSet() || !pat.SetDest().IsHardReg()) {
    return false;
  }
  const int dst_r = pat.SetDest().RegNo();
  if (dst_r < 32 || dst_r >= 64) {
    return false;
  }
  const RtlOp op = pat.SetSrc().op;
  if (op != RtlOp::kPlus && op != RtlOp::kMinus && op != RtlOp::kMult && op != RtlOp::kDiv &&
      op != RtlOp::kSqrt) {
    return false;
  }
  std::vector<int> dead_fprs;
  for (const RtlRegNote& note : slot_pn.reg_notes) {
    if (note.kind == RtlMachineMode::kRegDead && note.datum.IsReg()) {
      const int r = note.datum.RegNo();
      if (r >= 32 && r < 52 && pat.SetSrc().ContainsReg(r)) {
        dead_fprs.push_back(r);
      }
    }
  }
  if (dead_fprs.empty()) {
    return false;
  }
  std::vector<size_t> preds;
  for (size_t p = 0; p < cfg.rpo_blocks.size(); ++p) {
    for (size_t s : cfg.rpo_blocks[p].successors) {
      if (s == b) {
        preds.push_back(p);
        break;
      }
    }
  }
  if (preds.size() < 2) {
    return false;
  }
  bool has_ft = false;
  for (size_t p : preds) {
    if (p >= b || cfg.rpo_blocks[p].successors.size() != 1 ||
        cfg.rpo_blocks[p].instructions.empty()) {
      return false;
    }
    auto last_p = ParsePatternAndNotes(cfg.rpo_blocks[p].instructions.back());
    if (!last_p.ok()) {
      return false;
    }
    if (p + 1 == b && !IsAnyJumpOrReturnTopExpr(last_p->pattern)) {
      has_ft = true;
    } else if (!IsSimpleUncondJumpExpr(last_p->pattern)) {
      return false;
    }
  }
  if (!has_ft) {
    return false;
  }
  for (int dead_fpr : dead_fprs) {
    bool all_preds_def = true;
    for (size_t p : preds) {
      bool pred_def_multicycle = false;
      for (const std::string& s : cfg.rpo_blocks[p].instructions) {
        auto pp = ParsePatternAndNotes(s);
        if (!pp.ok()) {
          continue;
        }
        std::vector<int> defs;
        CollectDefinedRegs(pp->pattern, &defs);
        if (std::find(defs.begin(), defs.end(), dead_fpr) != defs.end()) {
          const sched_model::InsnType ptype = mm.TypeOf(*pp, sched_model::Phase::kSched2);
          pred_def_multicycle = mm.ResultReadyCost(*pp, sched_model::Phase::kSched2) > 1 &&
                                ptype != sched_model::InsnType::kXfer &&
                                ptype != sched_model::InsnType::kHilo &&
                                ptype != sched_model::InsnType::kFcmp;
        }
      }
      if (!pred_def_multicycle) {
        all_preds_def = false;
        break;
      }
    }
    if (all_preds_def) {
      return true;
    }
  }
  return false;
}

bool CheckSched2ReplaysSeq(const std::vector<sched_model::Insn>& cand_in,
                           const std::vector<sched_model::Insn>& target_seq,
                           const sched_model::RegFacts& facts_s2,
                           const sched_model::MachineModel& mm,
                           const absl::btree_set<int>& live_at_end_s2) {
  const sched_model::DepGraph g =
      sched_model::Analyze(cand_in, facts_s2, mm, sched_model::Phase::kSched2);
  const sched_model::ScheduleResult sr =
      sched_model::Schedule(cand_in, g, facts_s2, mm, sched_model::Phase::kSched2, live_at_end_s2);
  if (sr.order.size() != target_seq.size()) {
    return false;
  }
  for (size_t pos = 0; pos < target_seq.size(); ++pos) {
    if (cand_in[static_cast<size_t>(sr.order[pos])].pn.pattern.ToSexprString() !=
        target_seq[pos].pn.pattern.ToSexprString()) {
      return false;
    }
  }
  return true;
}

std::vector<sched_model::Insn> MakeRotatedSchedSeq(const std::vector<sched_model::Insn>& seq,
                                                   int first, int middle, int last) {
  std::vector<sched_model::Insn> out = seq;
  std::rotate(out.begin() + first, out.begin() + middle, out.begin() + last);
  for (int pos = 0; pos < static_cast<int>(out.size()); ++pos) {
    out[static_cast<size_t>(pos)].luid = pos;
  }
  return out;
}

int ExtractCallerSaveRestoreReg(const sched_model::Insn& ki,
                                const sched_model::CfgSched1Context& ctx,
                                const sched_model::MachineModel& mm) {
  if (ki.kind != sched_model::Insn::Kind::kInsn) {
    return -1;
  }
  const RtlExpr& kpat = ki.pn.pattern;
  if (!kpat.IsSet() || !kpat.SetDest().IsHardReg() || kpat.SetDest().flags.integrated ||
      !kpat.SetSrc().IsMem() || kpat.SetSrc().children.empty()) {
    return -1;
  }
  const RtlExpr& addr = kpat.SetSrc().children[0];
  int64_t off = -1;
  if (addr.IsHardReg() && addr.RegNo() == 29) {
    off = 0;
  } else if (addr.op == RtlOp::kPlus && addr.children.size() == 2 && addr.children[0].IsHardReg() &&
             addr.children[0].RegNo() == 29 && addr.children[1].IsConstInt()) {
    off = addr.children[1].int_val;
  } else {
    return -1;
  }
  if (!ctx.stack_layout.caller_save_slot_offsets.contains(off)) {
    return -1;
  }
  const int cs_r = kpat.SetDest().RegNo();
  return (cs_r > 0 && cs_r < kMipsFirstPseudoRegister && mm.CallUsed(cs_r)) ? cs_r : -1;
}

std::vector<sched_model::Insn> MakeCallerSaveAdjacentPreimage(
    const std::vector<sched_model::Insn>& seq, const sched_model::PostReloadBodyBounds& bounds,
    const sched_model::CfgSched1Context& cfg_ctx, const sched_model::MachineModel& mm) {
  std::vector<sched_model::Insn> out = seq;
  const int len = static_cast<int>(out.size());
  for (int i = bounds.prologue_end; i < bounds.epilogue_begin && i < len; ++i) {
    const int cs_r = ExtractCallerSaveRestoreReg(out[static_cast<size_t>(i)], cfg_ctx, mm);
    if (cs_r < 0) {
      continue;
    }
    int user = -1;
    for (int m = i + 1; m < bounds.epilogue_begin && m < len; ++m) {
      if (out[static_cast<size_t>(m)].kind == sched_model::Insn::Kind::kCall ||
          out[static_cast<size_t>(m)].kind == sched_model::Insn::Kind::kJump) {
        break;
      }
      if (out[static_cast<size_t>(m)].pn.pattern.ContainsReg(cs_r)) {
        user = m;
        break;
      }
    }
    if (user > i + 1 && out[static_cast<size_t>(user)].kind == sched_model::Insn::Kind::kInsn) {
      std::rotate(out.begin() + i + 1, out.begin() + user, out.begin() + user + 1);
    }
  }
  for (int pos = 0; pos < len; ++pos) {
    out[static_cast<size_t>(pos)].luid = pos;
  }
  return out;
}

// Mirrors `caller-save.c:573-628, 646-770` (`restore_referenced_regs`,
// `insert_save_restore`) + `reorg.c:2901-2955`:
// returns the index of a separated caller-save restore `cs_idx` when `slot_s`
// is its first post-call user and neither sinking `cs_idx` to `slot_s` nor
// hoisting `slot_s` to `cs_idx + 1` replays `sched_block` under `kSched2`.
int FindCallerSaveRestoreRequiringReadjoin(const std::vector<sched_model::Insn>& sched_block,
                                           int slot_s,
                                           const sched_model::PostReloadBodyBounds& bounds,
                                           const sched_model::CfgSched1Context& cfg_ctx,
                                           const sched_model::RegFacts& facts_s2,
                                           const sched_model::MachineModel& mm,
                                           const absl::btree_set<int>& live_at_end_s2) {
  if (cfg_ctx.stack_layout.caller_save_slot_offsets.empty() ||
      sched_block[static_cast<size_t>(slot_s)].kind != sched_model::Insn::Kind::kInsn) {
    return -1;
  }
  for (int k = slot_s - 1; k >= bounds.prologue_end; --k) {
    const sched_model::Insn& ki = sched_block[static_cast<size_t>(k)];
    if (ki.kind == sched_model::Insn::Kind::kCall || ki.kind == sched_model::Insn::Kind::kJump) {
      break;
    }
    const int cs_r = ExtractCallerSaveRestoreReg(ki, cfg_ctx, mm);
    if (cs_r < 0 || !sched_block[static_cast<size_t>(slot_s)].pn.pattern.ContainsReg(cs_r)) {
      continue;
    }
    bool touched_between = false;
    for (int m = k + 1; m < slot_s; ++m) {
      if (sched_block[static_cast<size_t>(m)].pn.pattern.ContainsReg(cs_r)) {
        touched_between = true;
        break;
      }
    }
    if (!touched_between && k + 1 < slot_s) {
      const bool sink_ok = CheckSched2ReplaysSeq(MakeRotatedSchedSeq(sched_block, k, k + 1, slot_s),
                                                 sched_block, facts_s2, mm, live_at_end_s2);
      const bool hoist_all_ok =
          CheckSched2ReplaysSeq(MakeCallerSaveAdjacentPreimage(sched_block, bounds, cfg_ctx, mm),
                                sched_block, facts_s2, mm, live_at_end_s2);
      if (!sink_ok && !hoist_all_ok) {
        return k;
      }
      break;
    }
  }
  return -1;
}

struct ReorgDeadTransfer {
  size_t slot_note_idx = 0;
  int target_sched_idx = -1;
  size_t target_blk_idx = 0;
  RtlRegNote note;
};

// Inverse of `reorg.c:2283-2306` (`update_reg_dead_notes`): when moving
// `slot_pn` back before `[cand_s .. slot_s - 1]`, restores each `REG_DEAD r`
// onto the last intervening pure reader `p` in `[cand_s .. slot_s - 1]`.
void BuildReorgDeadTransfersForCandidate(const sched_model::ParsedSchedRegion& region,
                                         const UnpackedDelaySlotSite& site, int slot_s, int cand_s,
                                         const RtlPatternAndNotes& slot_pn,
                                         std::vector<sched_model::Insn>* trial_base,
                                         RtlPatternAndNotes* trial_slot_pn,
                                         std::vector<std::string>* trial_without_slot,
                                         std::vector<ReorgDeadTransfer>* trial_transfers) {
  if (cand_s >= slot_s) {
    return;
  }
  for (size_t ni = 0; ni < slot_pn.reg_notes.size(); ++ni) {
    const RtlRegNote& note = slot_pn.reg_notes[ni];
    if (note.kind != RtlMachineMode::kRegDead || !note.datum.IsReg()) {
      continue;
    }
    const int dead_r = note.datum.RegNo();
    if (dead_r < 0 || dead_r >= kMipsFirstPseudoRegister) {
      continue;
    }
    int last_reader_s = -1;
    for (int k = cand_s; k < slot_s; ++k) {
      const sched_model::Insn& k_insn = region.sched_block[static_cast<size_t>(k)];
      if (k_insn.kind != sched_model::Insn::Kind::kInsn || k_insn.pn.pattern.op == RtlOp::kUse ||
          k_insn.pn.pattern.op == RtlOp::kClobber || k_insn.pn.pattern.op == RtlOp::kNote) {
        continue;
      }
      if (k_insn.pn.pattern.ContainsReg(dead_r)) {
        last_reader_s = k;
      }
    }
    if (last_reader_s >= 0) {
      trial_transfers->push_back(ReorgDeadTransfer{
          .slot_note_idx = ni,
          .target_sched_idx = last_reader_s,
          .target_blk_idx = region.sched_orig_indices[static_cast<size_t>(last_reader_s)],
          .note = note,
      });
    }
  }
  if (trial_transfers->empty()) {
    return;
  }
  absl::btree_set<size_t> erased_ni;
  absl::btree_map<int, std::vector<RtlRegNote>> added_by_sched;
  for (const ReorgDeadTransfer& tr : *trial_transfers) {
    erased_ni.insert(tr.slot_note_idx);
    added_by_sched[tr.target_sched_idx].push_back(tr.note);
  }
  std::vector<RtlRegNote> kept_slot_notes;
  kept_slot_notes.reserve(slot_pn.reg_notes.size());
  for (size_t ni = 0; ni < slot_pn.reg_notes.size(); ++ni) {
    if (!erased_ni.contains(ni)) {
      kept_slot_notes.push_back(slot_pn.reg_notes[ni]);
    }
  }
  trial_slot_pn->reg_notes = kept_slot_notes;
  (*trial_base)[static_cast<size_t>(slot_s)].pn.reg_notes = std::move(kept_slot_notes);
  for (const auto& [ts, notes] : added_by_sched) {
    auto& dst_notes = (*trial_base)[static_cast<size_t>(ts)].pn.reg_notes;
    dst_notes.insert(dst_notes.end(), notes.begin(), notes.end());
    const size_t orig_idx = region.sched_orig_indices[static_cast<size_t>(ts)];
    const size_t ws_idx = (orig_idx < site.slot_idx) ? orig_idx : (orig_idx - 1);
    if (ws_idx < trial_without_slot->size()) {
      (*trial_without_slot)[ws_idx] = FormatGccPrintRtlPatternAndNotes(
          (*trial_base)[static_cast<size_t>(ts)].pn.pattern,
          (*trial_base)[static_cast<size_t>(ts)].pn.reg_notes,
          (*trial_base)[static_cast<size_t>(ts)].pn.bracketed_notes, /*call_fusage=*/{});
    }
  }
}

void ApplySelectedDelaySlotPosition(RtlBasicBlock* blk, const UnpackedDelaySlotSite& site,
                                    size_t chosen_blk_pos,
                                    const std::vector<ReorgDeadTransfer>& chosen_transfers) {
  if (!chosen_transfers.empty()) {
    absl::btree_set<size_t> erased_ni;
    absl::btree_map<size_t, std::vector<RtlRegNote>> added_by_blk;
    for (const ReorgDeadTransfer& tr : chosen_transfers) {
      erased_ni.insert(tr.slot_note_idx);
      added_by_blk[tr.target_blk_idx].push_back(tr.note);
    }
    if (auto parsed_slot = ParsePatternAndNotes(blk->instructions[site.slot_idx]);
        parsed_slot.ok()) {
      std::vector<RtlRegNote> kept;
      kept.reserve(parsed_slot->reg_notes.size());
      for (size_t ni = 0; ni < parsed_slot->reg_notes.size(); ++ni) {
        if (!erased_ni.contains(ni)) {
          kept.push_back(std::move(parsed_slot->reg_notes[ni]));
        }
      }
      parsed_slot->reg_notes = std::move(kept);
      blk->instructions[site.slot_idx] = FormatGccPrintRtlPatternAndNotes(
          parsed_slot->pattern, parsed_slot->reg_notes, parsed_slot->bracketed_notes,
          /*call_fusage=*/{});
    }
    for (const auto& [target_blk_idx, notes] : added_by_blk) {
      if (target_blk_idx >= blk->instructions.size()) {
        continue;
      }
      if (auto parsed_target = ParsePatternAndNotes(blk->instructions[target_blk_idx]);
          parsed_target.ok()) {
        parsed_target->reg_notes.insert(parsed_target->reg_notes.end(), notes.begin(), notes.end());
        blk->instructions[target_blk_idx] = FormatGccPrintRtlPatternAndNotes(
            parsed_target->pattern, parsed_target->reg_notes, parsed_target->bracketed_notes,
            /*call_fusage=*/{});
      }
    }
  }

  const bool has_synced_rtl =
      chosen_transfers.empty() && (blk->rtl_insns.size() == blk->instructions.size());
  std::string moved_str = std::move(blk->instructions[site.slot_idx]);
  blk->instructions.erase(blk->instructions.begin() + static_cast<ptrdiff_t>(site.slot_idx));
  blk->instructions.insert(blk->instructions.begin() + static_cast<ptrdiff_t>(chosen_blk_pos),
                           std::move(moved_str));
  if (has_synced_rtl) {
    RtlInsn moved_rtl = std::move(blk->rtl_insns[site.slot_idx]);
    blk->rtl_insns.erase(blk->rtl_insns.begin() + static_cast<ptrdiff_t>(site.slot_idx));
    blk->rtl_insns.insert(blk->rtl_insns.begin() + static_cast<ptrdiff_t>(chosen_blk_pos),
                          std::move(moved_rtl));
    return;
  }
  const std::vector<RtlInsn> prev_rtl = blk->rtl_insns;
  blk->SyncRtlInsnsFromInstructions();
  for (size_t old_i = 0; old_i < prev_rtl.size(); ++old_i) {
    if (!prev_rtl[old_i].has_explicit_call_fusage) {
      continue;
    }
    size_t new_i = old_i;
    if (old_i == site.slot_idx) {
      new_i = chosen_blk_pos;
    } else {
      if (old_i > site.slot_idx) {
        --new_i;
      }
      if (new_i >= chosen_blk_pos) {
        ++new_i;
      }
    }
    if (new_i < blk->rtl_insns.size() && !blk->rtl_insns[new_i].has_explicit_call_fusage) {
      blk->rtl_insns[new_i].has_explicit_call_fusage = true;
      blk->rtl_insns[new_i].call_fusage = prev_rtl[old_i].call_fusage;
    }
  }
}

bool IsSpPrologueRegSaveExpr(const RtlExpr& pat) {
  if (!pat.IsSet() || !pat.SetDest().IsMem() || pat.SetDest().children.size() != 1 ||
      !pat.SetSrc().IsHardReg()) {
    return false;
  }
  const int sr = pat.SetSrc().RegNo();
  const bool is_saved =
      (sr == 31) || (sr >= 16 && sr <= 23) || (sr == 30) || (sr >= 52 && sr <= 63);
  if (!is_saved) {
    return false;
  }
  const RtlExpr& addr = pat.SetDest().children[0];
  return (addr.IsHardReg() && addr.RegNo() == 29) ||
         (addr.op == RtlOp::kPlus && addr.children.size() == 2 && addr.children[0].IsHardReg() &&
          addr.children[0].RegNo() == 29 && addr.children[1].IsConstInt());
}

// Verifies that permuting `trial_base` by `cand_in_base` preserves every
// `Phase::kSched2` dependence edge (`sched.c:1658-2273` `LOG_LINKS`).
bool PreservesSched2DepOrder(absl::Span<const sched_model::Insn> trial_base,
                             absl::Span<const int> cand_in_base,
                             const sched_model::RegFacts& facts_s2,
                             const sched_model::MachineModel& mm) {
  const int n = static_cast<int>(trial_base.size());
  if (static_cast<int>(cand_in_base.size()) != n) {
    return false;
  }
  std::vector<int> pos_of_base(static_cast<size_t>(n), -1);
  for (int pos = 0; pos < n; ++pos) {
    const int base_idx = cand_in_base[static_cast<size_t>(pos)];
    if (base_idx < 0 || base_idx >= n) {
      return false;
    }
    pos_of_base[static_cast<size_t>(base_idx)] = pos;
  }
  const sched_model::DepGraph dep =
      sched_model::Analyze(trial_base, facts_s2, mm, sched_model::Phase::kSched2);
  for (int v = 0; v < n; ++v) {
    for (const sched_model::Link& link : dep.log_links[static_cast<size_t>(v)]) {
      if (link.target >= 0 && link.target < n &&
          pos_of_base[static_cast<size_t>(link.target)] >= pos_of_base[static_cast<size_t>(v)]) {
        return false;
      }
    }
  }
  return true;
}

bool IsPrologueSpDecrementExpr(const RtlExpr& pat) {
  return pat.IsSet() && pat.SetDest().IsHardReg() && pat.SetDest().RegNo() == 29 &&
         pat.SetSrc().op == RtlOp::kPlus && pat.SetSrc().children.size() == 2 &&
         pat.SetSrc().children[0].IsHardReg() && pat.SetSrc().children[0].RegNo() == 29 &&
         pat.SetSrc().children[1].IsConstInt() && pat.SetSrc().children[1].IntVal() < 0;
}

bool IsPrologueFpSetupExpr(const RtlExpr& pat) {
  return pat.IsSet() && pat.SetDest().IsHardReg() && pat.SetDest().RegNo() == 30 &&
         pat.SetSrc().IsHardReg() && pat.SetSrc().RegNo() == 29;
}

bool IsZeroFrameLeafReturnInternalPattern(const RtlExpr& pat) {
  return pat.op == RtlOp::kParallel && pat.children.size() == 2 &&
         pat.children[0].op == RtlOp::kReturn && pat.children[1].op == RtlOp::kUse &&
         pat.children[1].children.size() == 1 && pat.children[1].children[0].IsHardReg() &&
         pat.children[1].children[0].RegNo() == 31;
}

// Mirrors `toplev.c:3103` (`thread_prologue_and_epilogue_insns`) and
// `config/mips/mips.c:4614-4821` (`save_restore_insns` / `mips_expand_prologue`):
// on block 0, GCC emits all prologue saves immediately after `sp -= N` (GP saves
// descending by SP offset, then FP saves descending) ahead of all body insns.
// Rejects false-positive `IsAchievable(kSched2)` results that only replay `seq`
// by leaving an interleaved prologue save inside the body before `sched2`.
bool IsSched2AchievableWithCanonicalPrologue(absl::Span<const sched_model::Insn> seq,
                                             size_t block_idx,
                                             const sched_model::RegFacts& facts_s2,
                                             const sched_model::MachineModel& mm,
                                             const absl::btree_set<int>& live_at_end_s2) {
  if (block_idx != 0) {
    return sched_model::IsAchievable(seq, facts_s2, mm, sched_model::Phase::kSched2,
                                     live_at_end_s2);
  }
  const int n = static_cast<int>(seq.size());
  const sched_model::PostReloadBodyBounds bounds =
      sched_model::FindPostReloadBodyBounds(seq, /*block_idx=*/0);
  const absl::btree_set<int> interleaved =
      sched_model::FindInterleavedPrologueSaveBodyIndices(seq, bounds, /*block_idx=*/0, mm);
  if (interleaved.empty()) {
    return sched_model::IsAchievable(seq, facts_s2, mm, sched_model::Phase::kSched2,
                                     live_at_end_s2);
  }

  struct ProlSaveEntry {
    bool is_fpr = false;
    int64_t offset = 0;
    int idx = -1;
  };
  int sp_dec_leading = -1;
  int sp_dec_interleaved = -1;
  std::vector<ProlSaveEntry> prol_saves;
  absl::btree_set<int> hoisted_prol;
  for (int i = 0; i < bounds.prologue_end; ++i) {
    const RtlExpr& pat = seq[static_cast<size_t>(i)].pn.pattern;
    if (IsPrologueSpDecrementExpr(pat)) {
      sp_dec_leading = i;
      continue;
    }
    int saved_reg = -1;
    int64_t off = 0;
    if (sp_dec_leading >= 0 && IsSpPrologueRegSaveExpr(pat) &&
        IsPrologueStackRegSave(pat, &saved_reg, &off)) {
      prol_saves.push_back(ProlSaveEntry{.is_fpr = saved_reg >= 32, .offset = off, .idx = i});
      hoisted_prol.insert(i);
    }
  }
  for (int rel : interleaved) {
    const int idx = bounds.prologue_end + rel;
    if (idx < 0 || idx >= n) {
      continue;
    }
    const RtlExpr& pat = seq[static_cast<size_t>(idx)].pn.pattern;
    if (IsPrologueSpDecrementExpr(pat)) {
      sp_dec_interleaved = idx;
      hoisted_prol.insert(idx);
      continue;
    }
    int saved_reg = -1;
    int64_t off = 0;
    if (IsPrologueStackRegSave(pat, &saved_reg, &off)) {
      prol_saves.push_back(ProlSaveEntry{.is_fpr = saved_reg >= 32, .offset = off, .idx = idx});
      hoisted_prol.insert(idx);
    }
  }
  if (hoisted_prol.empty()) {
    return sched_model::IsAchievable(seq, facts_s2, mm, sched_model::Phase::kSched2,
                                     live_at_end_s2);
  }

  std::stable_sort(prol_saves.begin(), prol_saves.end(),
                   [](const ProlSaveEntry& a, const ProlSaveEntry& b) {
                     if (a.is_fpr != b.is_fpr) {
                       return !a.is_fpr && b.is_fpr;
                     }
                     return a.offset > b.offset;
                   });
  std::vector<int> prol_order;
  if (sp_dec_interleaved >= 0) {
    prol_order.push_back(sp_dec_interleaved);
  }
  for (const ProlSaveEntry& entry : prol_saves) {
    prol_order.push_back(entry.idx);
  }
  for (int i = bounds.prologue_end; i < bounds.epilogue_begin; ++i) {
    if (IsPrologueFpSetupExpr(seq[static_cast<size_t>(i)].pn.pattern)) {
      prol_order.push_back(i);
      hoisted_prol.insert(i);
    }
  }

  auto check_hoisted_order = [&](absl::Span<const int> prol_seq) -> bool {
    std::vector<int> preferred_order;
    preferred_order.reserve(static_cast<size_t>(n));
    const int insert_pos = (sp_dec_leading >= 0) ? (sp_dec_leading + 1) : bounds.prologue_end;
    for (int i = 0; i < insert_pos; ++i) {
      if (!hoisted_prol.contains(i)) {
        preferred_order.push_back(i);
      }
    }
    preferred_order.insert(preferred_order.end(), prol_seq.begin(), prol_seq.end());
    for (int i = insert_pos; i < n; ++i) {
      if (!hoisted_prol.contains(i)) {
        preferred_order.push_back(i);
      }
    }
    const std::optional<std::vector<int>> pre = sched_model::InvertBlockOrder(
        seq, facts_s2, mm, sched_model::Phase::kSched2, live_at_end_s2, preferred_order);
    if (!pre.has_value()) {
      return false;
    }
    bool saw_non_prol_body = false;
    for (int idx : *pre) {
      if (hoisted_prol.contains(idx)) {
        if (saw_non_prol_body) {
          return false;
        }
      } else if (idx >= bounds.prologue_end && idx < bounds.epilogue_begin) {
        saw_non_prol_body = true;
      }
    }
    return true;
  };

  if (check_hoisted_order(prol_order)) {
    return true;
  }
  // If equal-priority prologue saves (e.g. multiple FP saves) tied in observed
  // order, re-probe with all prologue saves still strictly hoisted ahead of all
  // body insns in their observed order.
  std::vector<int> observed_prol_order;
  if (sp_dec_interleaved >= 0) {
    observed_prol_order.push_back(sp_dec_interleaved);
  }
  for (int i = 0; i < bounds.epilogue_begin; ++i) {
    if (hoisted_prol.contains(i) && i != sp_dec_interleaved) {
      observed_prol_order.push_back(i);
    }
  }
  return observed_prol_order != prol_order && check_hoisted_order(observed_prol_order);
}

// Checks `Phase::kSched2` achievability of `seq`, accounting on block 0 for
// canonical prologue save placement (`toplev.c:3103`, `mips.c:4614-4821`) and
// pre-call entry-parameter copies `(set arg_r saved_r)` deleted by
// `jump.c:427-464` (`jump_optimize` `noop_moves = 1`) and restored by Stage 2
// before `Pass03` (`sched2`) runs. Never mutates `cfg`.
bool IsSched2AchievableWithPredictedB0ArgCopies(absl::Span<const sched_model::Insn> seq,
                                                size_t block_idx,
                                                const sched_model::RegFacts& facts_s2,
                                                const sched_model::MachineModel& mm,
                                                const absl::btree_set<int>& live_at_end_s2,
                                                bool gp64, bool fp64) {
  if (block_idx != 0) {
    return sched_model::IsAchievable(seq, facts_s2, mm, sched_model::Phase::kSched2,
                                     live_at_end_s2);
  }
  int first_call_s = -1;
  for (int i = 0; i < static_cast<int>(seq.size()); ++i) {
    if (seq[static_cast<size_t>(i)].kind == sched_model::Insn::Kind::kCall) {
      first_call_s = i;
      break;
    }
  }
  if (first_call_s <= 0) {
    return IsSched2AchievableWithCanonicalPrologue(seq, block_idx, facts_s2, mm, live_at_end_s2);
  }
  const sched_model::Insn& call_insn = seq[static_cast<size_t>(first_call_s)];
  const bool has_explicit_fusage = call_insn.pn.has_explicit_call_fusage;
  absl::btree_set<int> fusage_regs;
  if (has_explicit_fusage) {
    for (const RtlExpr& fu : call_insn.pn.call_fusage) {
      if (fu.op == RtlOp::kUse && !fu.children.empty() && fu.children[0].IsHardReg()) {
        const int r = fu.children[0].RegNo();
        const int span = std::max(1, mm.HardRegNRegs(r, fu.children[0].mode));
        for (int off = 0; off < span; ++off) {
          fusage_regs.insert(r + off);
        }
      }
    }
  }
  auto is_callee_saved = [](int r) {
    return (r >= 16 && r <= 23) || r == 30 || (r >= 52 && r <= 63);
  };
  auto is_o32_arg = [](int r) { return (r >= 4 && r <= 7) || (r >= 44 && r <= 47); };

  // Collect per-insn defs/uses before `first_call_s`, plus regs used after `first_call_s`.
  std::vector<MipsHardRegSet> defs(static_cast<size_t>(first_call_s));
  std::vector<MipsHardRegSet> uses(static_cast<size_t>(first_call_s));
  for (int i = 0; i < first_call_s; ++i) {
    CollectHardRegDefsAndUses(seq[static_cast<size_t>(i)].pn.pattern, gp64, fp64,
                              &defs[static_cast<size_t>(i)], &uses[static_cast<size_t>(i)]);
  }
  MipsHardRegSet used_after_call;
  for (int r : live_at_end_s2) {
    if (r >= 0 && r < kMipsFirstPseudoRegister) {
      used_after_call.Set(r);
    }
  }
  for (int i = first_call_s + 1; i < static_cast<int>(seq.size()); ++i) {
    MipsHardRegSet d, u;
    CollectHardRegDefsAndUses(seq[static_cast<size_t>(i)].pn.pattern, gp64, fp64, &d, &u);
    used_after_call.Or(u);
  }

  // Locate `sw $ra, off($sp)` and per-callee-saved-reg prologue stack saves
  // (`config/mips/mips.c:4614-4821`) before `first_call_s`.
  int ra_save_s = -1;
  absl::btree_map<int, int> callee_save_s;
  for (int i = 0; i < first_call_s; ++i) {
    const RtlExpr& pat = seq[static_cast<size_t>(i)].pn.pattern;
    if (!IsSpPrologueRegSaveExpr(pat)) {
      continue;
    }
    const int sr = pat.SetSrc().RegNo();
    const int span = std::max(1, mm.HardRegNRegs(sr, pat.SetSrc().mode));
    if (sr == 31) {
      ra_save_s = i;
    } else if (is_callee_saved(sr)) {
      for (int k = 0; k < span; ++k) {
        callee_save_s.try_emplace(sr + k, i);
      }
    }
  }
  MipsHardRegSet arg_gpr_written;
  MipsHardRegSet arg_word_fpr;
  for (int i = 0; i < first_call_s; ++i) {
    for (int r = 4; r <= 7; ++r) {
      if (defs[static_cast<size_t>(i)].Test(r)) {
        arg_gpr_written.Set(r);
      }
    }
    const RtlExpr& pat = seq[static_cast<size_t>(i)].pn.pattern;
    if (pat.IsSet() && pat.SetDest().IsHardReg()) {
      const int dr = pat.SetDest().RegNo();
      const RtlMachineMode dm = pat.SetDest().mode;
      if (dr == 44) {  // `$f12`
        arg_word_fpr.Set(4);
        if (dm == RtlMachineMode::kDf) {
          arg_word_fpr.Set(5);
        }
      } else if (dr == 46) {  // `$f14`
        if (arg_word_fpr.Test(5)) {
          arg_word_fpr.Set(6);
          if (dm == RtlMachineMode::kDf) {
            arg_word_fpr.Set(7);
          }
        } else {
          arg_word_fpr.Set(5);
          if (dm == RtlMachineMode::kDf) {
            arg_word_fpr.Set(6);
            arg_word_fpr.Set(7);
          }
        }
      }
    }
  }

  struct PredictedCopy {
    int copy_s = -1;
    int saved_reg = -1;
    int arg_reg = -1;
    int arg_span = 1;
    RtlMachineMode mode = RtlMachineMode::kSi;
    bool witnessed = false;
  };
  std::vector<PredictedCopy> raw_copies;
  absl::btree_set<int> claimed_args;
  for (int i = 0; i < first_call_s; ++i) {
    const RtlPatternAndNotes& pn = seq[static_cast<size_t>(i)].pn;
    const RtlExpr& pat = pn.pattern;
    if (!pat.IsSet() || !pat.SetDest().IsHardReg() || !pat.SetSrc().IsHardReg() ||
        pat.SetDest().mode != pat.SetSrc().mode) {
      continue;
    }
    const RtlMachineMode mode = pat.SetDest().mode;
    if (mode != RtlMachineMode::kSi && mode != RtlMachineMode::kSf && mode != RtlMachineMode::kDi &&
        mode != RtlMachineMode::kDf) {
      continue;
    }
    const int saved_r = pat.SetDest().RegNo();
    const int arg_r = pat.SetSrc().RegNo();
    const int saved_span = std::max(1, mm.HardRegNRegs(saved_r, mode));
    const int arg_span = std::max(1, mm.HardRegNRegs(arg_r, mode));
    if (!is_callee_saved(saved_r) || (saved_span == 2 && !is_callee_saved(saved_r + 1)) ||
        !is_o32_arg(arg_r)) {
      continue;
    }
    bool already_dead = false;
    for (const RtlRegNote& note : pn.reg_notes) {
      if (note.kind == RtlMachineMode::kRegDead && note.datum.IsHardReg() &&
          note.datum.RegNo() == arg_r) {
        already_dead = true;
        break;
      }
    }
    if (already_dead) {
      continue;
    }
    bool valid = true;
    for (int off = 0; off < arg_span && valid; ++off) {
      const int ar = arg_r + off;
      if (claimed_args.contains(ar) || (has_explicit_fusage && !fusage_regs.contains(ar)) ||
          (ar >= 4 && ar <= 7 && arg_word_fpr.Test(ar))) {
        valid = false;
        break;
      }
      for (int k = 0; k < i; ++k) {
        if (defs[static_cast<size_t>(k)].Test(ar)) {
          valid = false;
          break;
        }
      }
      for (int k = i + 1; k < first_call_s && valid; ++k) {
        if (defs[static_cast<size_t>(k)].Test(ar) || uses[static_cast<size_t>(k)].Test(ar)) {
          valid = false;
        }
      }
    }
    bool saved_read_before_call = false;
    for (int off = 0; off < saved_span && valid; ++off) {
      const int sr = saved_r + off;
      if (!used_after_call.Test(sr)) {
        valid = false;
        break;
      }
      for (int k = i + 1; k < first_call_s; ++k) {
        if (defs[static_cast<size_t>(k)].Test(sr)) {
          valid = false;
          break;
        }
        if (uses[static_cast<size_t>(k)].Test(sr)) {
          saved_read_before_call = true;
        }
      }
    }
    if (!valid || !has_explicit_fusage) {
      continue;
    }
    // `config/mips/mips.c:4614-4821` + `sched.c:1488`: canonical prologue emits
    // `sw $ra` before GP/FP callee-saved saves, so hoisting `saved_r`'s save
    // ahead of `sw $ra` (without any pre-call read of `saved_r`) or writing a
    // higher O32 argument register witnesses a `jump.c:427-464` deleted
    // `(set arg_r saved_r)` that Stage 2 will restore.
    bool save_hoisted_before_ra = false;
    if (ra_save_s >= 0 && !saved_read_before_call) {
      for (int off = 0; off < saved_span; ++off) {
        if (const auto it = callee_save_s.find(saved_r + off);
            it != callee_save_s.end() && it->second < ra_save_s && it->second < i) {
          save_hoisted_before_ra = true;
          break;
        }
      }
    }
    bool higher_arg_written = false;
    if (arg_r >= 4 && arg_r <= 7) {
      for (int r = arg_r + arg_span; r <= 7; ++r) {
        if (arg_gpr_written.Test(r)) {
          higher_arg_written = true;
          break;
        }
      }
    }
    raw_copies.push_back(PredictedCopy{i, saved_r, arg_r, arg_span, mode,
                                       save_hoisted_before_ra || higher_arg_written});
    for (int off = 0; off < arg_span; ++off) {
      claimed_args.insert(arg_r + off);
    }
  }

  // `config/mips/mips.c:2869-2943`: O32 argument slots `$a0..$a3` are packed
  // contiguously from `$a0`; reject any candidate with an empty lower slot.
  std::vector<PredictedCopy> copies;
  for (const PredictedCopy& c : raw_copies) {
    bool lower_slots_ok = true;
    if (c.arg_reg >= 4 && c.arg_reg <= 7) {
      for (int r = 4; r < c.arg_reg; ++r) {
        if (c.arg_span == 2 && c.arg_reg == 6 && r == 5) {
          continue;
        }
        if (!arg_gpr_written.Test(r) && !claimed_args.contains(r) && !arg_word_fpr.Test(r)) {
          lower_slots_ok = false;
          break;
        }
      }
    }
    if (lower_slots_ok) {
      copies.push_back(c);
    }
  }

  std::vector<PredictedCopy> witnessed_copies;
  for (const PredictedCopy& c : copies) {
    if (c.witnessed) {
      witnessed_copies.push_back(c);
    }
  }

  auto check_with_copies = [&](absl::Span<const PredictedCopy> active_copies) -> bool {
    auto build_and_check = [&](absl::Span<const int> insert_positions) -> bool {
      std::vector<sched_model::Insn> aug(seq.begin(), seq.end());
      for (const PredictedCopy& c : active_copies) {
        aug[static_cast<size_t>(c.copy_s)].pn.reg_notes.insert(
            aug[static_cast<size_t>(c.copy_s)].pn.reg_notes.begin(),
            RtlRegNote{
                .kind = RtlMachineMode::kRegDead,
                .list_op = RtlOp::kExprList,
                .datum = RtlExpr::MakeReg(c.mode, c.arg_reg),
            });
      }
      std::vector<size_t> order(active_copies.size());
      for (size_t idx = 0; idx < active_copies.size(); ++idx) {
        order[idx] = idx;
      }
      std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return (insert_positions[a] != insert_positions[b])
                   ? (insert_positions[a] > insert_positions[b])
                   : (a > b);
      });
      for (size_t idx : order) {
        const PredictedCopy& c = active_copies[idx];
        sched_model::Insn mv;
        mv.kind = sched_model::Insn::Kind::kInsn;
        mv.pn.pattern = RtlExpr::MakeSet(RtlExpr::MakeReg(c.mode, c.arg_reg),
                                         RtlExpr::MakeReg(c.mode, c.saved_reg));
        aug.insert(aug.begin() + static_cast<ptrdiff_t>(insert_positions[idx]), std::move(mv));
      }
      for (int i = 0; i < static_cast<int>(aug.size()); ++i) {
        aug[static_cast<size_t>(i)].luid = i;
      }
      return IsSched2AchievableWithCanonicalPrologue(aug, block_idx, facts_s2, mm, live_at_end_s2);
    };

    std::vector<int> immediate_pos;
    immediate_pos.reserve(active_copies.size());
    int max_copy_s = -1;
    for (const PredictedCopy& c : active_copies) {
      immediate_pos.push_back(c.copy_s + 1);
      max_copy_s = std::max(max_copy_s, c.copy_s);
    }
    if (build_and_check(immediate_pos)) {
      return true;
    }
    // Probe inserting all copies together as a contiguous group at each position
    // in `(max_copy_s, first_call_s]` (matching Stage 2 group restoration).
    if (active_copies.size() > 1) {
      for (int pos = first_call_s; pos > max_copy_s; --pos) {
        std::vector<int> group_pos(active_copies.size(), pos);
        if (build_and_check(group_pos)) {
          return true;
        }
      }
    }
    // Also probe inserting each predicted copy at any position in `(copy_s, first_call_s]`.
    for (size_t idx = 0; idx < active_copies.size(); ++idx) {
      for (int pos = first_call_s; pos > active_copies[idx].copy_s; --pos) {
        if (pos == immediate_pos[idx]) {
          continue;
        }
        std::vector<int> probe = immediate_pos;
        probe[idx] = pos;
        if (build_and_check(probe)) {
          return true;
        }
      }
    }
    return false;
  };

  if (!witnessed_copies.empty()) {
    if (check_with_copies(witnessed_copies)) {
      return true;
    }
    if (witnessed_copies.size() < copies.size() && check_with_copies(copies)) {
      return true;
    }
    return false;
  }

  if (IsSched2AchievableWithCanonicalPrologue(seq, block_idx, facts_s2, mm, live_at_end_s2)) {
    return true;
  }
  if (copies.empty()) {
    return false;
  }
  return check_with_copies(copies);
}

// Forward-verified Stage 1 delay-slot preimage selector for `RunsSched1() || RunsSched2()`:
// when the unpacked position of a `(sequence [head, slot])` leaves its block
// outside `Im(F_sched2)` (when `RunsSched2`) or `Im(F_sched1)` (when `RunsSched1`),
// searches alternative legal `reorg.c:2901-2955` preimage positions within the
// same basic block, strictly gated on:
//   (1) exact `reorg.c:2901-2955` backward-scan uniqueness
//       (`CanBackwardSimpleDelayScanPickSlotAt`),
//   (2) `Phase::kSched2` DAG order safety (and full `PreservesPostReloadOrderSafety`
//       when `!RunsSched2` or when `base_s2_ach` holds on non-prologue moves),
//   (3) `Pass03` `sched2` achievability (`IsAchievable(kSched2)` when `RunsSched2`,
//       accounting for `toplev.c:3103` canonical prologue saves, `jump.c:427-464`
//       deleted pre-call entry-arg copies on block 0, and `jump.c:289-306`
//       zero-frame leaf `return_internal` insertion),
//   (4) `Pass06` `sched1` achievability (`IsAchievable(kSched1)` or
//       `HasSched1AchievablePreimageForSched2Block` when `RunsSched1`).
void SelectSchedAchievableDelaySlotPositions(RtlControlFlowGraph* cfg,
                                             absl::Span<const UnpackedDelaySlotSite> sites,
                                             const CompilationProfile& profile,
                                             const ParsedCompilerFlags& flags,
                                             const sched_model::MachineModel& mm, bool gp64,
                                             bool fp64) {
  if (sites.empty()) {
    return;
  }
  const sched_model::RegFacts facts_s2 =
      sched_model::RegFacts::FromCfg(*cfg, profile, sched_model::Phase::kSched2);
  const std::vector<int> restored_b0_args =
      post_reload_noop_model::PredictRestoredEntryArgSelfMoveRegs(*cfg, profile);
  const sched_model::CfgSched1Context cfg_ctx =
      sched_model::ComputeCfgSched1Context(*cfg, *cfg, mm, restored_b0_args);
  const bool zero_frame_leaf =
      (cfg->sideband.frame_size_bytes == 0 && !cfg->sideband.frame_pointer_needed &&
       cfg->sideband.outgoing_args_size == 0);

  for (const UnpackedDelaySlotSite& site : sites) {
    if (site.block_idx >= cfg->rpo_blocks.size()) {
      continue;
    }
    RtlBasicBlock& blk = cfg->rpo_blocks[site.block_idx];
    if (blk.instructions.size() != site.orig_block_size || site.slot_idx >= site.head_idx ||
        site.head_idx >= blk.instructions.size()) {
      continue;
    }
    const sched_model::ParsedSchedRegion region =
        sched_model::ParseBlockForSchedModel(blk, site.block_idx, sched_model::Phase::kSched2);
    if (!region.valid || region.has_mid_block_loop_barrier || region.sched_block.size() <= 2) {
      continue;
    }

    const int n = static_cast<int>(region.sched_block.size());
    int slot_s = -1;
    int head_s = -1;
    for (int i = 0; i < n; ++i) {
      if (region.sched_orig_indices[static_cast<size_t>(i)] == site.slot_idx) {
        slot_s = i;
      } else if (region.sched_orig_indices[static_cast<size_t>(i)] == site.head_idx) {
        head_s = i;
      }
    }
    if (slot_s < 0 || head_s < 0 || slot_s >= head_s) {
      continue;
    }
    if (IsCrossJumpedFpConsumerDelaySlot(*cfg, site.block_idx,
                                         region.sched_block[static_cast<size_t>(slot_s)].pn,
                                         site.slot_idx, site.head_idx, mm)) {
      continue;
    }

    const sched_model::PostReloadBodyBounds bounds =
        sched_model::FindPostReloadBodyBounds(region.sched_block, site.block_idx);
    // On block 0 with `sched2` (`toplev.c:3103`, `sched.c:2779-3018`), body
    // instructions may interleave ahead of trailing prologue saves after `sp -= N`.
    int search_begin = bounds.prologue_end;
    if (flags.RunsSched2() && site.block_idx == 0) {
      while (search_begin > 0 &&
             IsSpPrologueRegSaveExpr(
                 region.sched_block[static_cast<size_t>(search_begin - 1)].pn.pattern)) {
        --search_begin;
      }
    }
    // For return delay slots, `(use (reg/i ...))` return-value markers sit at
    // `[bounds.epilogue_begin, head_s)` (`reorg.c:2917-2918` skips `USE` insns).
    bool head_after_return_uses = (head_s > bounds.epilogue_begin);
    for (int k = bounds.epilogue_begin; head_after_return_uses && k < head_s; ++k) {
      if (region.sched_block[static_cast<size_t>(k)].pn.pattern.op != RtlOp::kUse) {
        head_after_return_uses = false;
      }
    }
    if (slot_s < search_begin || slot_s >= bounds.epilogue_begin ||
        (head_s > bounds.epilogue_begin && !head_after_return_uses)) {
      continue;
    }
    const int body_len = bounds.epilogue_begin - bounds.prologue_end;
    if (bounds.epilogue_begin - search_begin <= 1) {
      continue;
    }

    // Per `toplev.c:3117, 3142` and `jump.c:289-306, 2065-2082`: on a zero-frame
    // leaf function, trailing `(parallel [(return) (use ra)])` is emitted by
    // `jump2` AFTER `sched2`, so evaluate `kSched2` without it.
    const bool strip_jump2_trailing_return =
        zero_frame_leaf && blk.successors.empty() && !region.sched_block.empty() &&
        region.sched_block.back().pn.reg_notes.empty() &&
        IsZeroFrameLeafReturnInternalPattern(region.sched_block.back().pn.pattern);
    auto sched2_eval_span = [strip_jump2_trailing_return](absl::Span<const sched_model::Insn> seq) {
      return (strip_jump2_trailing_return && seq.size() > 1) ? seq.subspan(0, seq.size() - 1) : seq;
    };

    absl::btree_set<int> live_at_end_s2;
    for (size_t succ : blk.successors) {
      if (const auto it = cfg->sideband.basic_block_live_at_start.find(static_cast<int>(succ));
          it != cfg->sideband.basic_block_live_at_start.end()) {
        live_at_end_s2.insert(it->second.begin(), it->second.end());
      }
    }

    std::vector<sched_model::Insn> base_body;
    base_body.reserve(static_cast<size_t>(std::max(0, body_len)));
    for (int i = bounds.prologue_end; i < bounds.epilogue_begin; ++i) {
      sched_model::Insn insn = region.sched_block[static_cast<size_t>(i)];
      insn.luid = i - bounds.prologue_end;
      base_body.push_back(std::move(insn));
    }
    sched_model::Sched1ProjectionContext proj_ctx =
        sched_model::BuildSched1ProjectionContextForBlock(site.block_idx, cfg_ctx);
    proj_ctx.excluded_prologue_body_indices = sched_model::FindInterleavedPrologueSaveBodyIndices(
        region.sched_block, bounds, site.block_idx, mm);
    const sched_model::Sched1ProjectionView base_view =
        sched_model::ProjectPostReloadBlockToSched1View(base_body, mm, live_at_end_s2, proj_ctx);
    const bool base_s2_ach =
        !flags.RunsSched2() || IsSched2AchievableWithPredictedB0ArgCopies(
                                   sched2_eval_span(region.sched_block), site.block_idx, facts_s2,
                                   mm, live_at_end_s2, gp64, fp64);
    const bool base_s1_direct =
        !flags.RunsSched1() || base_view.core_insns.size() <= 1 ||
        sched_model::IsAchievable(base_view.core_insns, base_view.facts_s1, mm,
                                  sched_model::Phase::kSched1, base_view.live_at_end_s1);
    const int cs_restore_s =
        (flags.RunsSched2() && base_s2_ach)
            ? FindCallerSaveRestoreRequiringReadjoin(region.sched_block, slot_s, bounds, cfg_ctx,
                                                     facts_s2, mm, live_at_end_s2)
            : -1;
    const bool base_needs_cs_readjoin = (cs_restore_s >= 0);

    const bool base_ok =
        !base_needs_cs_readjoin && base_s2_ach &&
        (!flags.RunsSched1() || base_s1_direct ||
         (flags.RunsSched2() &&
          sched_model::HasSched1AchievablePreimageForSched2Block(
              region.sched_block, site.block_idx, bounds, base_view, proj_ctx, cfg_ctx, facts_s2,
              mm, live_at_end_s2, /*allow_pure_reader_reg_dead_transfer=*/false)));
    if (base_ok) {
      continue;
    }

    std::vector<std::string> without_slot_strs = blk.instructions;
    without_slot_strs.erase(without_slot_strs.begin() + static_cast<ptrdiff_t>(site.slot_idx));
    const size_t orig_head_blk = site.head_idx - 1;
    const RtlPatternAndNotes& slot_pn = region.sched_block[static_cast<size_t>(slot_s)].pn;
    const RtlExpr& head_pat = region.sched_block[static_cast<size_t>(head_s)].pn.pattern;
    const MipsDelaySlotKind slot_kind =
        site.head_is_call
            ? MipsDelaySlotKind::kCall
            : (IsCondJumpExpr(head_pat) ? MipsDelaySlotKind::kBranch : MipsDelaySlotKind::kJump);
    const MipsDelaySlotOptions delay_opts =
        MakeMipsDelaySlotOptions(profile, slot_kind, MipsDelaySlotAnnulMode::kNormal, gp64, fp64);

    // `reorg.c:2704-2705, 2739, 2745-2747`: when `slot_s < head_s - 1` on a
    // conditional branch in `block > 0` and an earlier insn before `slot_s`
    // already sets `slot_dst_reg`, moving `slot` to `head_s - 1` would place
    // `update_block`'s `(use (insn slot))` immediately before the `SEQUENCE`
    // where `reorg.c:2739` breaks before `reorg.c:2747` can re-clear
    // `slot_dst_reg`, polluting `mark_target_live_regs`.
    bool forbid_immediate_pre_branch_slot = false;
    if (site.block_idx > 0 && slot_s < head_s - 1 && IsCondJumpExpr(head_pat) &&
        slot_pn.pattern.IsSet() && slot_pn.pattern.SetDest().IsReg()) {
      const int slot_dst_reg = slot_pn.pattern.SetDest().RegNo();
      if (slot_dst_reg >= 1 && slot_dst_reg < 32) {
        for (size_t pi = 0; pi < site.slot_idx; ++pi) {
          auto pp = ParsePatternAndNotes(blk.instructions[pi]);
          if (pp.ok() && pp->pattern.IsSet() && pp->pattern.SetDest().IsReg() &&
              pp->pattern.SetDest().RegNo() == slot_dst_reg) {
            forbid_immediate_pre_branch_slot = true;
            break;
          }
        }
      }
    }

    // Order candidate positions by minimal displacement from `slot_s` (earlier on ties).
    const int cand_limit = std::min(head_s, bounds.epilogue_begin);
    std::vector<int> candidates;
    for (int c = search_begin; c < cand_limit; ++c) {
      if (c != slot_s && (!forbid_immediate_pre_branch_slot || c != head_s - 1)) {
        candidates.push_back(c);
      }
    }
    std::sort(candidates.begin(), candidates.end(), [slot_s](int a, int b) {
      const int da = std::abs(a - slot_s);
      const int db = std::abs(b - slot_s);
      return (da != db) ? (da < db) : (a < b);
    });

    std::optional<size_t> chosen_blk_pos;
    std::vector<ReorgDeadTransfer> chosen_transfers;
    std::optional<size_t> tier2_blk_pos;
    std::vector<ReorgDeadTransfer> tier2_transfers;
    std::optional<size_t> tier3_blk_pos;
    std::vector<ReorgDeadTransfer> tier3_transfers;
    int tier2_checks = 0;
    constexpr int kMaxTier2Checks = 6;
    for (int cand_s : candidates) {
      size_t cand_blk_pos = orig_head_blk;
      if (cand_s < slot_s) {
        cand_blk_pos = region.sched_orig_indices[static_cast<size_t>(cand_s)];
      } else if (cand_s < head_s - 1) {
        cand_blk_pos = region.sched_orig_indices[static_cast<size_t>(cand_s + 1)] - 1;
      }

      // Under `RunsSched2`, `sched.c:3532-3610` (`if (reload_completed == 0)`)
      // never recomputes `REG_DEAD` notes, so a pure reader moved earlier by
      // `sched2` retains its `REG_DEAD` notes even ahead of another reader
      // (`reorg.c:2922-2924` checks only resource conflicts). Probe keeping
      // `slot_pn`'s `REG_DEAD` notes untouched first, then fall back to
      // `reorg.c:2283-2306` `REG_DEAD` transfer.
      bool found_exact = false;
      for (int transfer_pass = 0; transfer_pass < 2 && !found_exact; ++transfer_pass) {
        std::vector<sched_model::Insn> trial_base = region.sched_block;
        RtlPatternAndNotes trial_slot_pn = slot_pn;
        std::vector<std::string> trial_without_slot = without_slot_strs;
        std::vector<ReorgDeadTransfer> trial_transfers;
        const bool try_transfer = (transfer_pass == 1);
        if (try_transfer) {
          BuildReorgDeadTransfersForCandidate(region, site, slot_s, cand_s, slot_pn, &trial_base,
                                              &trial_slot_pn, &trial_without_slot,
                                              &trial_transfers);
          if (trial_transfers.empty()) {
            break;
          }
        } else if (!flags.RunsSched2()) {
          // Without `sched2`, `REG_DEAD` notes must always lie on the last reader.
          BuildReorgDeadTransfersForCandidate(region, site, slot_s, cand_s, slot_pn, &trial_base,
                                              &trial_slot_pn, &trial_without_slot,
                                              &trial_transfers);
          transfer_pass = 1;  // Skip second pass.
        }

        // Gate 1: exact `reorg.c:2901-2955` backward-scan uniqueness.
        const bool allow_dead_overlap = !trial_transfers.empty() || flags.RunsSched2();
        if (!CanBackwardSimpleDelayScanPickSlotAt(trial_without_slot, cand_blk_pos, orig_head_blk,
                                                  trial_slot_pn, head_pat, delay_opts,
                                                  allow_dead_overlap)) {
          continue;
        }

        std::vector<int> cand_in_base;
        cand_in_base.reserve(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
          if (i != slot_s) {
            cand_in_base.push_back(i);
          }
        }
        cand_in_base.insert(cand_in_base.begin() + cand_s, slot_s);

        // Gate 2: post-reload DAG order safety. When `!RunsSched2()`, `cand_sched`
        // is already pre-`sched2` so full `PreservesPostReloadOrderSafety` applies.
        // When `RunsSched2()`, `cand_sched` is a POST-`sched2` (`.10.sched2`) block
        // where `sched2` may legally interleave body insns with prologue saves or
        // move insns into a `REG_EQUIV` live range; enforce exact `kSched2` DAG
        // order here and let Gate 4 verify pre-`sched2` safety on the `sched1`
        // preimage (and when `base_s2_ach` holds without crossing prologue saves,
        // keep full `PreservesPostReloadOrderSafety`).
        const bool strict_post_reload_safe =
            (cand_s >= bounds.prologue_end && slot_s >= bounds.prologue_end) &&
            sched_model::PreservesPostReloadOrderSafety(
                trial_base, cand_in_base, bounds.prologue_end, bounds.epilogue_begin,
                live_at_end_s2, cfg_ctx.cfg_copy_pairs, facts_s2, mm,
                /*allow_pure_reader_reg_dead_transfer=*/false, cfg_ctx.stack_layout,
                proj_ctx.excluded_prologue_body_indices);
        if (!strict_post_reload_safe) {
          if (!flags.RunsSched2() ||
              !PreservesSched2DepOrder(trial_base, cand_in_base, facts_s2, mm)) {
            continue;
          }
          if (base_s2_ach && !base_needs_cs_readjoin) {
            // When `base` is already in `Im(F_sched2)`, only relax
            // `PreservesPostReloadOrderSafety` on block 0 when `cand_s` crosses
            // prologue saves (where `toplev.c:3103` re-interleaves them), and
            // verify that the non-prologue body instructions remain post-reload safe.
            bool crosses_prologue_save = (site.block_idx == 0 && cand_s < bounds.prologue_end);
            if (site.block_idx == 0 && !crosses_prologue_save) {
              const int lo_s = std::min(slot_s, cand_s);
              const int hi_s = std::max(slot_s, cand_s);
              for (int rel : proj_ctx.excluded_prologue_body_indices) {
                const int p_s = bounds.prologue_end + rel;
                if (p_s >= lo_s && p_s <= hi_s) {
                  crosses_prologue_save = true;
                  break;
                }
              }
            }
            if (!crosses_prologue_save) {
              continue;
            }
            // Strip prologue saves to verify body-only `PreservesPostReloadOrderSafety`.
            absl::btree_set<int> prologue_save_s;
            for (int k = search_begin; k < bounds.prologue_end; ++k) {
              prologue_save_s.insert(k);
            }
            for (int rel : proj_ctx.excluded_prologue_body_indices) {
              prologue_save_s.insert(bounds.prologue_end + rel);
            }
            std::vector<sched_model::Insn> non_pro_base;
            std::vector<int> old_to_new(static_cast<size_t>(n), -1);
            for (int i = 0; i < n; ++i) {
              if (prologue_save_s.contains(i)) {
                continue;
              }
              old_to_new[static_cast<size_t>(i)] = static_cast<int>(non_pro_base.size());
              sched_model::Insn insn = trial_base[static_cast<size_t>(i)];
              insn.luid = old_to_new[static_cast<size_t>(i)];
              non_pro_base.push_back(std::move(insn));
            }
            std::vector<int> non_pro_cand;
            non_pro_cand.reserve(non_pro_base.size());
            for (int base_i : cand_in_base) {
              if (old_to_new[static_cast<size_t>(base_i)] >= 0) {
                non_pro_cand.push_back(old_to_new[static_cast<size_t>(base_i)]);
              }
            }
            const int np_pro_end =
                (search_begin < n && old_to_new[static_cast<size_t>(search_begin)] >= 0)
                    ? old_to_new[static_cast<size_t>(search_begin)]
                    : std::min(search_begin, static_cast<int>(non_pro_base.size()));
            int np_epi_begin = static_cast<int>(non_pro_base.size());
            for (int i = bounds.epilogue_begin; i < n; ++i) {
              if (old_to_new[static_cast<size_t>(i)] >= 0) {
                np_epi_begin = old_to_new[static_cast<size_t>(i)];
                break;
              }
            }
            if (!sched_model::PreservesPostReloadOrderSafety(
                    non_pro_base, non_pro_cand, np_pro_end, np_epi_begin, live_at_end_s2,
                    cfg_ctx.cfg_copy_pairs, facts_s2, mm,
                    /*allow_pure_reader_reg_dead_transfer=*/false, cfg_ctx.stack_layout, {})) {
              continue;
            }
          }
        }

        std::vector<sched_model::Insn> cand_sched;
        cand_sched.reserve(static_cast<size_t>(n));
        for (int pos = 0; pos < n; ++pos) {
          sched_model::Insn insn =
              trial_base[static_cast<size_t>(cand_in_base[static_cast<size_t>(pos)])];
          insn.luid = pos;
          cand_sched.push_back(std::move(insn));
        }

        // Gate 3: `Pass03` `sched2` achievability.
        if (flags.RunsSched2() && !IsSched2AchievableWithPredictedB0ArgCopies(
                                      sched2_eval_span(cand_sched), site.block_idx, facts_s2, mm,
                                      live_at_end_s2, gp64, fp64)) {
          continue;
        }
        if (base_needs_cs_readjoin) {
          if (cand_s <= cs_restore_s) {
            continue;
          }
          const bool cand_hoist_all_ok =
              CheckSched2ReplaysSeq(MakeCallerSaveAdjacentPreimage(cand_sched, bounds, cfg_ctx, mm),
                                    cand_sched, facts_s2, mm, live_at_end_s2);
          const bool cand_sink_ok =
              (cand_s == cs_restore_s + 1) ||
              CheckSched2ReplaysSeq(
                  MakeRotatedSchedSeq(cand_sched, cs_restore_s, cs_restore_s + 1, cand_s),
                  cand_sched, facts_s2, mm, live_at_end_s2);
          if (!cand_hoist_all_ok && !cand_sink_ok) {
            continue;
          }
        }

        if (!flags.RunsSched1()) {
          chosen_blk_pos = cand_blk_pos;
          chosen_transfers = std::move(trial_transfers);
          found_exact = true;
          break;
        }

        if ((!base_s2_ach || base_needs_cs_readjoin) && !tier3_blk_pos.has_value()) {
          tier3_blk_pos = cand_blk_pos;
          tier3_transfers = trial_transfers;
        }

        // Gate 4: `Pass06` `sched1` achievability (recomputing `cand_bounds` in
        // case `cand_s` moved a body insn ahead of trailing block-0 prologue saves).
        const sched_model::PostReloadBodyBounds cand_bounds =
            sched_model::FindPostReloadBodyBounds(cand_sched, site.block_idx);
        const int cand_body_len = cand_bounds.epilogue_begin - cand_bounds.prologue_end;
        std::vector<sched_model::Insn> cand_body;
        cand_body.reserve(static_cast<size_t>(std::max(0, cand_body_len)));
        for (int pos = cand_bounds.prologue_end; pos < cand_bounds.epilogue_begin; ++pos) {
          sched_model::Insn insn = cand_sched[static_cast<size_t>(pos)];
          insn.luid = pos - cand_bounds.prologue_end;
          cand_body.push_back(std::move(insn));
        }
        sched_model::Sched1ProjectionContext cand_ctx = proj_ctx;
        cand_ctx.excluded_prologue_body_indices =
            sched_model::FindInterleavedPrologueSaveBodyIndices(cand_sched, cand_bounds,
                                                                site.block_idx, mm);
        const sched_model::Sched1ProjectionView cand_view =
            sched_model::ProjectPostReloadBlockToSched1View(cand_body, mm, live_at_end_s2,
                                                            cand_ctx);
        if (cand_view.core_insns.size() <= 1 ||
            sched_model::IsAchievable(cand_view.core_insns, cand_view.facts_s1, mm,
                                      sched_model::Phase::kSched1, cand_view.live_at_end_s1)) {
          chosen_blk_pos = cand_blk_pos;
          chosen_transfers = std::move(trial_transfers);
          found_exact = true;
          break;
        }
        if (flags.RunsSched2() && !tier2_blk_pos.has_value() && tier2_checks < kMaxTier2Checks) {
          ++tier2_checks;
          if (sched_model::HasSched1AchievablePreimageForSched2Block(
                  cand_sched, site.block_idx, cand_bounds, cand_view, cand_ctx, cfg_ctx, facts_s2,
                  mm, live_at_end_s2)) {
            tier2_blk_pos = cand_blk_pos;
            tier2_transfers = std::move(trial_transfers);
          }
        }
      }
      if (found_exact) {
        break;
      }
    }

    if (!chosen_blk_pos.has_value() && tier2_blk_pos.has_value()) {
      chosen_blk_pos = tier2_blk_pos;
      chosen_transfers = std::move(tier2_transfers);
    } else if (!chosen_blk_pos.has_value() && tier3_blk_pos.has_value()) {
      chosen_blk_pos = tier3_blk_pos;
      chosen_transfers = std::move(tier3_transfers);
    }
    if (chosen_blk_pos.has_value()) {
      ApplySelectedDelaySlotPosition(&blk, site, *chosen_blk_pos, chosen_transfers);
    }
  }
}

// Inverse of `reorg.c:2998-3081` (`fill_simple_delay_slots` forward-scan
// `try_split` for a `CALL_INSN`): when a `CALL_INSN` has no eligible backward
// delay-slot candidate (`reorg.c:2901-2955`) and its delay-slot insn `slot_pat`
// is a non-trapping, memory-free, callee-saved first split piece (`try_split(..., 0)`)
// matching a MIPS `define_split` (`config/mips/mips.md:3050-3059` `movdi`,
// `3208-3221` `movsi` `large_int`) immediately after the call, sinks `slot_pat`
// after the call (or directly recombines `large_int`) so `reorg.c:3066` replays
// the exact split.
struct ForwardSplitCallAction {
  size_t target_orig_idx = 0;
  std::string insn_str;
  bool replace_target = false;
};

bool ExprTouchesOnlyCalleeSavedNonMemRegs(const RtlExpr& pat, const sched_model::MachineModel& mm,
                                          bool gp64, bool fp64) {
  if (ExprHasMem(pat) || PatternMayTrapForReorg(pat)) {
    return false;
  }
  MipsHardRegSet defs;
  MipsHardRegSet uses;
  CollectHardRegDefsAndUses(pat, gp64, fp64, &defs, &uses);
  MipsHardRegSet all = defs;
  all.Or(uses);
  for (int r = 0; r < kMipsFirstPseudoRegister; ++r) {
    if (all.Test(r) && (mm.CallUsed(r) || r == 29)) {
      return false;
    }
  }
  return true;
}

bool ExtractDiSubregPairHalf(const RtlExpr& pat, int expected_word, int* out_dst, int* out_src) {
  if (!pat.IsSet() || !pat.SetDest().IsSubreg() || !pat.SetSrc().IsSubreg()) {
    return false;
  }
  const RtlExpr& dst = pat.SetDest();
  const RtlExpr& src = pat.SetSrc();
  if (dst.mode != RtlMachineMode::kSi || src.mode != RtlMachineMode::kSi ||
      dst.int_val != expected_word || src.int_val != expected_word || dst.children.empty() ||
      src.children.empty() || !dst.children[0].IsHardReg() || !src.children[0].IsHardReg() ||
      dst.children[0].mode != RtlMachineMode::kDi || src.children[0].mode != RtlMachineMode::kDi) {
    return false;
  }
  const int d = dst.children[0].RegNo();
  const int s = src.children[0].RegNo();
  if (!IsValidGp32DiPair(d) || !IsValidGp32DiPair(s) || d == s) {
    return false;
  }
  *out_dst = d;
  *out_src = s;
  return true;
}

std::optional<ForwardSplitCallAction> TryMatchForwardSplitCallDelaySlot(
    const RtlBasicBlock& blk, size_t call_orig_idx, const std::vector<std::string>& prefix_insns,
    const RtlPatternAndNotes& head_pat, const RtlPatternAndNotes& slot_pat,
    const CompilationProfile& profile, const sched_model::MachineModel& mm, bool gp64, bool fp64) {
  const MipsDelaySlotOptions call_opts = MakeMipsDelaySlotOptions(
      profile, MipsDelaySlotKind::kCall, MipsDelaySlotAnnulMode::kNormal, gp64, fp64);
  RtlBasicBlock prefix_blk;
  prefix_blk.instructions = prefix_insns;
  if (HasBackwardSimpleDelaySlotCandidateBefore(prefix_blk, prefix_insns.size(), head_pat.pattern,
                                                call_opts)) {
    return std::nullopt;
  }
  if (!ExprTouchesOnlyCalleeSavedNonMemRegs(slot_pat.pattern, mm, gp64, fp64)) {
    return std::nullopt;
  }

  std::vector<RtlExpr> fwd_intervening;
  for (size_t j = call_orig_idx + 1; j < blk.instructions.size(); ++j) {
    auto post_pn = ParsePatternAndNotes(blk.instructions[j]);
    if (!post_pn.ok()) {
      break;
    }
    const RtlExpr& ppat = post_pn->pattern;
    if (ppat.op == RtlOp::kNote || ppat.op == RtlOp::kUse || ppat.op == RtlOp::kClobber) {
      continue;
    }
    if (IsReorgStopSearchPattern(ppat) || ContainsCallInExpr(ppat)) {
      break;
    }
    bool conflicts_intervening = false;
    for (const RtlExpr& iv : fwd_intervening) {
      if (PatternsConflictForReorg(slot_pat.pattern, iv) || PatternsConflictForReorg(ppat, iv)) {
        conflicts_intervening = true;
        break;
      }
    }
    if (!conflicts_intervening && ExprTouchesOnlyCalleeSavedNonMemRegs(ppat, mm, gp64, fp64)) {
      // Case 1: `config/mips/mips.md:3050-3059` (`movdi` split into 2 `subreg:SI` copies).
      int d0 = -1, s0 = -1, d1 = -1, s1 = -1;
      if (!gp64 && ExtractDiSubregPairHalf(slot_pat.pattern, 0, &d0, &s0) &&
          ExtractDiSubregPairHalf(ppat, 1, &d1, &s1) && d0 == d1 && s0 == s1) {
        return ForwardSplitCallAction{
            .target_orig_idx = j,
            .insn_str = FormatGccPrintRtlPatternAndNotes(
                slot_pat.pattern, slot_pat.reg_notes, slot_pat.bracketed_notes, /*call_fusage=*/{}),
            .replace_target = false,
        };
      }
      // Case 2: `config/mips/mips.md:3208-3221` (`movsi` `large_int` `lui` + `ori` split).
      if (slot_pat.pattern.IsSet() && slot_pat.pattern.SetDest().IsHardReg() &&
          slot_pat.pattern.SetDest().mode == RtlMachineMode::kSi &&
          slot_pat.pattern.SetSrc().IsConstInt() && ppat.IsSet() && ppat.SetDest().IsHardReg() &&
          ppat.SetDest().mode == RtlMachineMode::kSi &&
          ppat.SetDest().RegNo() == slot_pat.pattern.SetDest().RegNo() &&
          ppat.SetSrc().op == RtlOp::kIor && ppat.SetSrc().children.size() == 2 &&
          ppat.SetSrc().children[0].IsHardReg() &&
          ppat.SetSrc().children[0].RegNo() == slot_pat.pattern.SetDest().RegNo() &&
          ppat.SetSrc().children[1].IsConstInt()) {
        const int64_t hi16 = slot_pat.pattern.SetSrc().int_val;
        const int64_t lo16 = ppat.SetSrc().children[1].int_val;
        if ((hi16 & 0xffff) == 0 && hi16 != 0 && lo16 > 0 && lo16 <= 0xffff) {
          const int64_t combined = static_cast<int64_t>(
              static_cast<int32_t>(static_cast<uint32_t>(hi16) | static_cast<uint32_t>(lo16)));
          RtlPatternAndNotes merged = *post_pn;
          merged.pattern = RtlExpr::MakeSet(ppat.SetDest(), RtlExpr::MakeConstInt(combined));
          return ForwardSplitCallAction{
              .target_orig_idx = j,
              .insn_str = FormatGccPrintRtlPatternAndNotes(merged.pattern, merged.reg_notes,
                                                           merged.bracketed_notes,
                                                           /*call_fusage=*/{}),
              .replace_target = true,
          };
        }
      }
    }
    // If an earlier post-call insn is itself eligible and non-conflicting,
    // `reorg.c:3066` would have picked it instead of scanning past it.
    bool post_blocked = !ExprTouchesOnlyCalleeSavedNonMemRegs(ppat, mm, gp64, fp64);
    for (const RtlExpr& iv : fwd_intervening) {
      if (PatternsConflictForReorg(ppat, iv)) {
        post_blocked = true;
        break;
      }
    }
    if (!post_blocked && IsEligibleForMipsDelaySlot(ppat, call_opts)) {
      break;
    }
    fwd_intervening.push_back(ppat);
  }
  return std::nullopt;
}

// Inverse of `reorg.c:3674-3697, 3258-3620` (`fill_eager_delay_slots` /
// `fill_slots_from_thread` unconditional-jump target-thread stealing): when a
// simple unconditional jump `pred_b -> target_b` has no eligible delay-slot
// insn in `pred_b` (`reorg.c:2901-2955`), GCC copies the first insn `S` of
// `target_b` into the jump's delay slot and redirects the jump past `S`,
// leaving the original `S` at the tail of the fallthrough predecessor
// `ft_b = target_b - 1`. Restores `S` to the head of `target_b` and drops the
// stolen delay-slot copy from every jumping predecessor.
void InvertSimpleJumpTargetStolenDelaySlots(RtlControlFlowGraph* cfg,
                                            const CompilationProfile& profile, bool gp64,
                                            bool fp64) {
  const size_t num_blocks = cfg->rpo_blocks.size();
  if (num_blocks < 2) {
    return;
  }
  const MipsDelaySlotOptions jump_opts = MakeMipsDelaySlotOptions(
      profile, MipsDelaySlotKind::kJump, MipsDelaySlotAnnulMode::kNormal, gp64, fp64);
  std::vector<std::vector<size_t>> preds(num_blocks);
  for (size_t b = 0; b < num_blocks; ++b) {
    for (size_t succ : cfg->rpo_blocks[b].successors) {
      if (succ < num_blocks) {
        preds[succ].push_back(b);
      }
    }
  }

  for (size_t target_b = 1; target_b < num_blocks; ++target_b) {
    if (preds[target_b].size() < 2) {
      continue;
    }
    const size_t ft_b = target_b - 1;
    if (ft_b > 0 && preds[ft_b].empty()) {
      continue;
    }
    const RtlBasicBlock& ft_blk = cfg->rpo_blocks[ft_b];
    if (ft_blk.successors.size() != 1 || ft_blk.successors[0] != target_b) {
      continue;
    }
    std::optional<size_t> ft_last_idx;
    size_t ft_real_insns = 0;
    bool ft_falls_through = true;
    for (size_t i = 0; i < ft_blk.instructions.size(); ++i) {
      auto pn = ParsePatternAndNotes(ft_blk.instructions[i]);
      if (!pn.ok()) {
        ft_falls_through = false;
        break;
      }
      if (pn->pattern.op == RtlOp::kNote || pn->pattern.op == RtlOp::kUse ||
          pn->pattern.op == RtlOp::kClobber) {
        continue;
      }
      if (pn->pattern.op == RtlOp::kBarrier || IsAnyJumpOrReturnTopExpr(pn->pattern)) {
        ft_falls_through = false;
        break;
      }
      ft_last_idx = i;
      ++ft_real_insns;
    }
    if (!ft_falls_through || !ft_last_idx.has_value() || ft_real_insns < 2) {
      continue;
    }
    auto ft_last_pn = ParsePatternAndNotes(ft_blk.instructions[*ft_last_idx]);
    if (!ft_last_pn.ok() || ft_last_pn->pattern.op == RtlOp::kSequence ||
        ft_last_pn->pattern.op == RtlOp::kCall || IsCallPattern(ft_last_pn->pattern) ||
        !IsEligibleForMipsDelaySlot(ft_last_pn->pattern, jump_opts)) {
      continue;
    }
    // `toplev.c:3142` (`jump_optimize (insns, 1, 1, 0)`): if `S` had been at the
    // head of `target_b` before `reorg.c:3674-3697, 3258-3620`, any identical predecessor
    // tail `prev_pred == prev_ft` would already have been cross-jumped.
    std::optional<RtlExpr> ft_prev_pat;
    for (size_t i = *ft_last_idx; i-- > 0;) {
      auto pn = ParsePatternAndNotes(ft_blk.instructions[i]);
      if (!pn.ok()) {
        break;
      }
      if (pn->pattern.op == RtlOp::kNote || pn->pattern.op == RtlOp::kUse ||
          pn->pattern.op == RtlOp::kClobber) {
        continue;
      }
      ft_prev_pat = pn->pattern;
      break;
    }

    struct JumpPredMatch {
      size_t pred_b = 0;
      size_t seq_idx = 0;
      std::string unwrapped_head;
    };
    std::vector<JumpPredMatch> jump_matches;
    bool all_preds_match = true;
    for (size_t pred_b : preds[target_b]) {
      if (pred_b == ft_b) {
        continue;
      }
      const RtlBasicBlock& pblk = cfg->rpo_blocks[pred_b];
      if (pblk.successors.size() != 1 || pblk.successors[0] != target_b) {
        all_preds_match = false;
        break;
      }
      std::optional<size_t> seq_idx;
      for (size_t i = pblk.instructions.size(); i-- > 0;) {
        auto pn = ParsePatternAndNotes(pblk.instructions[i]);
        if (!pn.ok()) {
          break;
        }
        if (pn->pattern.op == RtlOp::kNote || pn->pattern.op == RtlOp::kBarrier) {
          continue;
        }
        seq_idx = i;
        break;
      }
      if (!seq_idx.has_value()) {
        all_preds_match = false;
        break;
      }
      auto spn = ParsePatternAndNotes(pblk.instructions[*seq_idx]);
      if (!spn.ok() || spn->pattern.op != RtlOp::kSequence || spn->pattern.children.size() != 2) {
        all_preds_match = false;
        break;
      }
      const RtlExpr& head_sub = spn->pattern.children[0];
      const RtlExpr& slot_sub = spn->pattern.children[1];
      if (head_sub.op != RtlOp::kJumpInsn || slot_sub.op != RtlOp::kInsn ||
          head_sub.flags.unchanging || slot_sub.flags.unchanging) {
        all_preds_match = false;
        break;
      }
      auto head_pn = RtlPatternAndNotes::FromSequenceSubInsn(head_sub);
      auto slot_pn = RtlPatternAndNotes::FromSequenceSubInsn(slot_sub);
      if (!head_pn.ok() || !slot_pn.ok() || !head_pn->pattern.IsSet() ||
          head_pn->pattern.SetDest().op != RtlOp::kPc ||
          head_pn->pattern.SetSrc().op != RtlOp::kLabelRef ||
          !(slot_pn->pattern == ft_last_pn->pattern) ||
          HasBackwardSimpleDelaySlotCandidateBefore(pblk, *seq_idx, head_pn->pattern, jump_opts)) {
        all_preds_match = false;
        break;
      }
      if (ft_prev_pat.has_value()) {
        std::optional<RtlExpr> pred_prev_pat;
        for (size_t i = *seq_idx; i-- > 0;) {
          auto pn = ParsePatternAndNotes(pblk.instructions[i]);
          if (!pn.ok()) {
            break;
          }
          if (pn->pattern.op == RtlOp::kNote || pn->pattern.op == RtlOp::kUse ||
              pn->pattern.op == RtlOp::kClobber) {
            continue;
          }
          pred_prev_pat = pn->pattern;
          break;
        }
        if (pred_prev_pat.has_value() && *pred_prev_pat == *ft_prev_pat) {
          all_preds_match = false;
          break;
        }
      }
      jump_matches.push_back(JumpPredMatch{
          .pred_b = pred_b,
          .seq_idx = *seq_idx,
          .unwrapped_head = FormatGccPrintRtlPatternAndNotes(
              head_pn->pattern, head_pn->reg_notes, head_pn->bracketed_notes, /*call_fusage=*/{}),
      });
    }
    if (!all_preds_match || jump_matches.empty()) {
      continue;
    }

    // Move `ft_last` from the tail of `ft_b` to the head of `target_b` and drop
    // the stolen copy from every jumping predecessor's delay slot.
    RtlBasicBlock& mut_ft = cfg->rpo_blocks[ft_b];
    std::string moved_insn = mut_ft.instructions[*ft_last_idx];
    const std::vector<RtlInsn> prev_ft_rtl = mut_ft.rtl_insns;
    mut_ft.instructions.erase(mut_ft.instructions.begin() + static_cast<ptrdiff_t>(*ft_last_idx));
    mut_ft.SyncRtlInsnsFromInstructions();
    for (size_t i = 0; i < prev_ft_rtl.size(); ++i) {
      if (i == *ft_last_idx || !prev_ft_rtl[i].has_explicit_call_fusage) {
        continue;
      }
      const size_t ni = (i < *ft_last_idx) ? i : (i - 1);
      if (ni < mut_ft.rtl_insns.size() && !mut_ft.rtl_insns[ni].has_explicit_call_fusage) {
        mut_ft.rtl_insns[ni].has_explicit_call_fusage = true;
        mut_ft.rtl_insns[ni].call_fusage = prev_ft_rtl[i].call_fusage;
      }
    }

    PrependInsnToBlockAfterLeadingLoopNotes(&cfg->rpo_blocks[target_b], std::move(moved_insn));
    for (const JumpPredMatch& jm : jump_matches) {
      RtlBasicBlock& pblk = cfg->rpo_blocks[jm.pred_b];
      const std::vector<RtlInsn> prev_p_rtl = pblk.rtl_insns;
      pblk.instructions[jm.seq_idx] = jm.unwrapped_head;
      pblk.SyncRtlInsnsFromInstructions();
      for (size_t i = 0; i < prev_p_rtl.size() && i < pblk.rtl_insns.size(); ++i) {
        if (prev_p_rtl[i].has_explicit_call_fusage && !pblk.rtl_insns[i].has_explicit_call_fusage) {
          pblk.rtl_insns[i].has_explicit_call_fusage = true;
          pblk.rtl_insns[i].call_fusage = prev_p_rtl[i].call_fusage;
        }
      }
    }
  }
}

// Mirrors `reload1.c:6475-6485` (`emit_reload_insns`) + `reorg.c:2901-2955`:
// at `-O1` (where neither `sched1` nor `sched2` runs), re-adjoins a conditional
// jump's stack-slot input reload `(set (reg r) (mem [sp/fp+off]))` immediately
// ahead of the jump when `reorg.c`'s backward scan uniquely re-selects the
// unpacked delay-slot insn from before the reload.
void ReorderO1JumpInputReloads(RtlControlFlowGraph* cfg,
                               absl::Span<const UnpackedDelaySlotSite> sites,
                               const CompilationProfile& profile, bool gp64, bool fp64) {
  const MipsDelaySlotOptions branch_opts = MakeMipsDelaySlotOptions(
      profile, MipsDelaySlotKind::kBranch, MipsDelaySlotAnnulMode::kNormal, gp64, fp64);
  for (const UnpackedDelaySlotSite& site : sites) {
    if (site.head_is_call || site.block_idx >= cfg->rpo_blocks.size()) {
      continue;
    }
    RtlBasicBlock& blk = cfg->rpo_blocks[site.block_idx];
    if (blk.instructions.size() != site.orig_block_size || site.slot_idx == 0 ||
        site.slot_idx + 1 != site.head_idx || site.head_idx >= blk.instructions.size()) {
      continue;
    }
    auto prev_pn = ParsePatternAndNotes(blk.instructions[site.slot_idx - 1]);
    auto slot_pn = ParsePatternAndNotes(blk.instructions[site.slot_idx]);
    auto head_pn = ParsePatternAndNotes(blk.instructions[site.head_idx]);
    if (!prev_pn.ok() || !slot_pn.ok() || !head_pn.ok() || !IsCondJumpExpr(head_pn->pattern)) {
      continue;
    }
    const RtlExpr& ppat = prev_pn->pattern;
    if (!ppat.IsSet() || !ppat.SetDest().IsHardReg() || ppat.SetDest().flags.integrated ||
        !ppat.SetSrc().IsMem() || ppat.SetSrc().flags.volatil || ppat.SetSrc().flags.in_struct ||
        ppat.SetSrc().children.empty()) {
      continue;
    }
    bool prev_has_equiv = false;
    for (const RtlRegNote& n : prev_pn->reg_notes) {
      if (n.kind == RtlMachineMode::kRegEquiv || n.kind == RtlMachineMode::kRegEqual) {
        prev_has_equiv = true;
        break;
      }
    }
    if (prev_has_equiv) {
      continue;
    }
    const RtlExpr& paddr = ppat.SetSrc().children[0];
    const bool prev_is_stack_load =
        (paddr.IsHardReg() && (paddr.RegNo() == 29 || paddr.RegNo() == 30)) ||
        (paddr.op == RtlOp::kPlus && paddr.children.size() == 2 && paddr.children[0].IsHardReg() &&
         (paddr.children[0].RegNo() == 29 || paddr.children[0].RegNo() == 30) &&
         paddr.children[1].IsConstInt());
    const int reload_r = ppat.SetDest().RegNo();
    if (!prev_is_stack_load || reload_r < 2 || reload_r >= 64 ||
        !head_pn->pattern.ContainsReg(reload_r)) {
      continue;
    }
    bool reload_live_out = false;
    for (size_t succ : blk.successors) {
      if (const auto lit = cfg->sideband.basic_block_live_at_start.find(static_cast<int>(succ));
          lit != cfg->sideband.basic_block_live_at_start.end() && lit->second.contains(reload_r)) {
        reload_live_out = true;
        break;
      }
    }
    if (reload_live_out) {
      continue;
    }
    const RtlExpr& spat = slot_pn->pattern;
    if (!spat.IsSet() || !spat.SetDest().IsHardReg() || spat.SetDest().RegNo() == reload_r ||
        spat.SetDest().RegNo() == 29 || spat.SetDest().RegNo() == 30 ||
        spat.ContainsReg(reload_r) || (!spat.SetSrc().IsConstInt() && !spat.SetSrc().IsHardReg())) {
      continue;
    }
    std::vector<std::string> without_slot = blk.instructions;
    without_slot.erase(without_slot.begin() + static_cast<ptrdiff_t>(site.slot_idx));
    if (!CanBackwardSimpleDelayScanPickSlotAt(without_slot, site.slot_idx - 1, site.head_idx - 1,
                                              *slot_pn, head_pn->pattern, branch_opts,
                                              /*allow_update_reg_dead_notes=*/false)) {
      continue;
    }
    std::swap(blk.instructions[site.slot_idx - 1], blk.instructions[site.slot_idx]);
    if (blk.rtl_insns.size() == blk.instructions.size()) {
      std::swap(blk.rtl_insns[site.slot_idx - 1], blk.rtl_insns[site.slot_idx]);
    }
  }
}

}  // namespace

RtlControlFlowGraph InvertFillSimpleDelaySlots(const RtlControlFlowGraph& dbr_simple_cfg_x,
                                               const CompilationProfile& profile) {
  if (!IsValidCfg(dbr_simple_cfg_x)) {
    return {};
  }

  const ParsedCompilerFlags flags = ParseCompilationProfileFlags(profile);
  const sched_model::MachineModel mm = sched_model::MachineModel::FromProfile(profile);
  bool gp64 = false;
  bool fp64 = false;
  DetectMipsRegisterWidthFlags(dbr_simple_cfg_x, &profile, &gp64, &fp64);

  RtlControlFlowGraph out = dbr_simple_cfg_x;
  out.pass = RtlPassKind::kJump2;
  InvertSimpleJumpTargetStolenDelaySlots(&out, profile, gp64, fp64);
  std::vector<UnpackedDelaySlotSite> unpacked_sites;

  for (size_t b = 0; b < out.rpo_blocks.size(); ++b) {
    std::vector<std::string> new_insns;
    std::vector<std::pair<bool, std::vector<RtlExpr>>> new_fusage;
    std::vector<UnpackedDelaySlotSite> block_sites;
    absl::btree_map<size_t, std::vector<ForwardSplitCallAction>> pending_fwd_splits;
    new_insns.reserve(out.rpo_blocks[b].instructions.size() + 2);
    new_fusage.reserve(out.rpo_blocks[b].instructions.size() + 2);
    bool inserted_optimize_skip_block = false;
    auto push_orig_fusage = [&](size_t idx) {
      if (idx < out.rpo_blocks[b].rtl_insns.size() &&
          out.rpo_blocks[b].rtl_insns[idx].has_explicit_call_fusage) {
        new_fusage.emplace_back(true, out.rpo_blocks[b].rtl_insns[idx].call_fusage);
      } else {
        new_fusage.emplace_back(false, std::vector<RtlExpr>{});
      }
    };
    auto apply_fusage_to_block = [&](RtlBasicBlock* blk) {
      blk->SyncRtlInsnsFromInstructions();
      for (size_t k = 0; k < new_fusage.size() && k < blk->rtl_insns.size(); ++k) {
        if (new_fusage[k].first && !blk->rtl_insns[k].has_explicit_call_fusage) {
          blk->rtl_insns[k].has_explicit_call_fusage = true;
          blk->rtl_insns[k].call_fusage = new_fusage[k].second;
        }
      }
    };

    for (size_t i = 0; i < out.rpo_blocks[b].instructions.size(); ++i) {
      bool replaced_by_fwd_split = false;
      if (const auto pit = pending_fwd_splits.find(i); pit != pending_fwd_splits.end()) {
        for (const ForwardSplitCallAction& act : pit->second) {
          new_insns.push_back(act.insn_str);
          new_fusage.emplace_back(false, std::vector<RtlExpr>{});
          if (act.replace_target) {
            replaced_by_fwd_split = true;
          }
        }
      }
      if (replaced_by_fwd_split) {
        continue;
      }

      const std::string& insn_str = out.rpo_blocks[b].instructions[i];
      auto parsed = ParsePatternAndNotes(insn_str);
      if (!parsed.ok() || parsed->pattern.op != RtlOp::kSequence ||
          parsed->pattern.children.size() < 2) {
        new_insns.push_back(insn_str);
        push_orig_fusage(i);
        continue;
      }

      const RtlExpr& head_sub = parsed->pattern.children[0];
      const RtlExpr& slot_sub = parsed->pattern.children[1];
      auto head_pat = RtlPatternAndNotes::FromSequenceSubInsn(head_sub);
      auto slot_pat = RtlPatternAndNotes::FromSequenceSubInsn(slot_sub);
      if (!head_pat.ok() || !slot_pat.ok()) {
        new_insns.push_back(insn_str);
        push_orig_fusage(i);
        continue;
      }

      // Check for `reorg.c:optimize_skip` (`jump_insn/u` + `insn/s` on a conditional branch).
      const bool is_last_insn = (i + 1 == out.rpo_blocks[b].instructions.size());
      if (is_last_insn && head_sub.op == RtlOp::kJumpInsn && head_sub.flags.unchanging &&
          slot_sub.flags.in_struct && IsCondJumpExpr(head_pat->pattern) &&
          out.rpo_blocks[b].successors.size() == 2) {
        RtlPatternAndNotes uninverted_jump = *head_pat;
        if (TryInvertCondJumpExpr(&uninverted_jump.pattern)) {
          new_insns.push_back(uninverted_jump.ToGccPrintRtlString());
          new_fusage.emplace_back(false, std::vector<RtlExpr>{});
          if (out.rpo_blocks[b].successors[0] == out.rpo_blocks[b].successors[1] &&
              b + 1 < out.rpo_blocks.size()) {
            out.rpo_blocks[b].instructions = std::move(new_insns);
            apply_fusage_to_block(&out.rpo_blocks[b]);
            RtlBasicBlock ft_blk;
            ft_blk.id = static_cast<uint32_t>(b + 1);
            ft_blk.has_label = false;
            ft_blk.instructions = {slot_pat->ToGccPrintRtlString()};
            ft_blk.SyncRtlInsnsFromInstructions();
            ft_blk.successors = {b + 2};
            InsertBlockAt(&out, b + 1, std::move(ft_blk));
            out.rpo_blocks[b + 2].has_label = true;
            out.rpo_blocks[b].successors = {b + 2, b + 1};
            inserted_optimize_skip_block = true;
            break;
          }
          if (out.rpo_blocks[b].successors[0] != out.rpo_blocks[b].successors[1] &&
              b + 1 < out.rpo_blocks.size()) {
            PrependInsnToBlockAfterLeadingLoopNotes(&out.rpo_blocks[b + 1],
                                                    slot_pat->ToGccPrintRtlString());
            continue;
          }
        }
      }

      // Check for `reorg.c:2998-3081` forward-scan `try_split` into a `CALL_INSN` delay slot.
      if (head_sub.op == RtlOp::kCallInsn) {
        if (auto fwd_act = TryMatchForwardSplitCallDelaySlot(
                out.rpo_blocks[b], i, new_insns, *head_pat, *slot_pat, profile, mm, gp64, fp64);
            fwd_act.has_value()) {
          new_insns.push_back(FormatGccPrintRtlPatternAndNotes(
              head_pat->pattern, head_pat->reg_notes, head_pat->bracketed_notes,
              /*call_fusage=*/{}));
          if (head_pat->has_explicit_call_fusage) {
            new_fusage.emplace_back(true, head_pat->call_fusage);
          } else {
            push_orig_fusage(i);
          }
          pending_fwd_splits[fwd_act->target_orig_idx].push_back(std::move(*fwd_act));
          continue;
        }
      }

      const size_t slot_insert_pos =
          ComputeSimpleDelaySlotUnpackPos(out, b, is_last_insn, head_sub, *head_pat, *slot_pat,
                                          new_insns, profile, flags, mm, gp64, fp64);
      for (UnpackedDelaySlotSite& prev_site : block_sites) {
        if (prev_site.slot_idx >= slot_insert_pos) {
          ++prev_site.slot_idx;
        }
        if (prev_site.head_idx >= slot_insert_pos) {
          ++prev_site.head_idx;
        }
      }
      new_insns.insert(new_insns.begin() + static_cast<ptrdiff_t>(slot_insert_pos),
                       FormatGccPrintRtlPatternAndNotes(slot_pat->pattern, slot_pat->reg_notes,
                                                        slot_pat->bracketed_notes,
                                                        /*call_fusage=*/{}));
      new_fusage.insert(new_fusage.begin() + static_cast<ptrdiff_t>(slot_insert_pos),
                        {false, std::vector<RtlExpr>{}});
      const size_t head_insert_pos = new_insns.size();
      new_insns.push_back(FormatGccPrintRtlPatternAndNotes(head_pat->pattern, head_pat->reg_notes,
                                                           head_pat->bracketed_notes,
                                                           /*call_fusage=*/{}));
      if (head_pat->has_explicit_call_fusage) {
        new_fusage.emplace_back(true, head_pat->call_fusage);
      } else {
        push_orig_fusage(i);
      }
      if (head_sub.op == RtlOp::kJumpInsn || head_sub.op == RtlOp::kCallInsn) {
        block_sites.push_back(UnpackedDelaySlotSite{
            .block_idx = b,
            .slot_idx = slot_insert_pos,
            .head_idx = head_insert_pos,
            .orig_block_size = 0,
            .head_is_call = (head_sub.op == RtlOp::kCallInsn),
        });
      }
    }

    if (inserted_optimize_skip_block) {
      const size_t final_block_size = out.rpo_blocks[b].instructions.size();
      for (UnpackedDelaySlotSite& site : block_sites) {
        site.orig_block_size = final_block_size;
        unpacked_sites.push_back(site);
      }
      ++b;
    } else {
      const size_t final_block_size = new_insns.size();
      for (UnpackedDelaySlotSite& site : block_sites) {
        site.orig_block_size = final_block_size;
        unpacked_sites.push_back(site);
      }
      out.rpo_blocks[b].instructions = std::move(new_insns);
      apply_fusage_to_block(&out.rpo_blocks[b]);
    }
  }

  std::optional<size_t> unpacked_epilogue_delay_idx;
  if (out.sideband.epilogue_delay_pattern.has_value() &&
      !out.sideband.epilogue_delay_pattern->empty() && !out.rpo_blocks.empty()) {
    auto ep_pn = ParsePatternAndNotes(*out.sideband.epilogue_delay_pattern);
    bool eligible_epilogue_delay =
        ep_pn.ok() && ep_pn->pattern.op != RtlOp::kSequence && ep_pn->pattern.op != RtlOp::kNote &&
        ep_pn->pattern.op != RtlOp::kUse && ep_pn->pattern.op != RtlOp::kClobber &&
        !IsAnyJumpOrReturnTopExpr(ep_pn->pattern) && !IsCallPattern(ep_pn->pattern);
    if (eligible_epilogue_delay) {
      if (ep_pn->pattern.IsSet() && ep_pn->pattern.SetSrc().op == RtlOp::kMem) {
        eligible_epilogue_delay = false;
      }
      const absl::btree_set<int> saved_gprs(out.sideband.saved_gpr_regnos.begin(),
                                            out.sideband.saved_gpr_regnos.end());
      const absl::btree_set<int> saved_fprs(out.sideband.saved_fpr_regnos.begin(),
                                            out.sideband.saved_fpr_regnos.end());
      ep_pn->pattern.Visit([&](const RtlExpr& n) {
        if (!eligible_epilogue_delay || !n.IsHardReg() || n.IsArgPointerReg()) {
          return;
        }
        const int r = n.RegNo();
        const int span = std::max(1, MipsHardRegNregs(r, n.mode, gp64, fp64));
        for (int w = r; w < r + span && w < kMipsFirstPseudoRegister; ++w) {
          if (w == 29 || w == 31 || (w == 30 && out.sideband.frame_pointer_needed) ||
              saved_gprs.contains(w) || saved_fprs.contains(w)) {
            eligible_epilogue_delay = false;
            return;
          }
        }
      });
    }
    if (eligible_epilogue_delay) {
      const size_t exit_block_idx = out.rpo_blocks.size() - 1;
      RtlBasicBlock& exit_blk = out.rpo_blocks.back();
      size_t insert_pos = exit_blk.instructions.size();
      while (insert_pos > 0) {
        auto tail_pn = ParsePatternAndNotes(exit_blk.instructions[insert_pos - 1]);
        if (!tail_pn.ok() ||
            (tail_pn->pattern.op != RtlOp::kUse && tail_pn->pattern.op != RtlOp::kClobber &&
             tail_pn->pattern.op != RtlOp::kNote)) {
          break;
        }
        --insert_pos;
      }
      const std::vector<RtlInsn> prev_exit_rtl = exit_blk.rtl_insns;
      exit_blk.instructions.insert(
          exit_blk.instructions.begin() + static_cast<ptrdiff_t>(insert_pos),
          *out.sideband.epilogue_delay_pattern);
      for (UnpackedDelaySlotSite& site : unpacked_sites) {
        if (site.block_idx == exit_block_idx) {
          if (site.slot_idx >= insert_pos) {
            ++site.slot_idx;
          }
          if (site.head_idx >= insert_pos) {
            ++site.head_idx;
          }
          ++site.orig_block_size;
        }
      }
      exit_blk.SyncRtlInsnsFromInstructions();
      for (size_t k = 0; k < prev_exit_rtl.size(); ++k) {
        const size_t dst_k = (k < insert_pos) ? k : (k + 1);
        if (dst_k < exit_blk.rtl_insns.size() && prev_exit_rtl[k].has_explicit_call_fusage &&
            !exit_blk.rtl_insns[dst_k].has_explicit_call_fusage) {
          exit_blk.rtl_insns[dst_k].has_explicit_call_fusage = true;
          exit_blk.rtl_insns[dst_k].call_fusage = prev_exit_rtl[k].call_fusage;
        }
      }
      out.sideband.epilogue_delay_pattern.reset();
      unpacked_epilogue_delay_idx = insert_pos;
    }
  }

  SynchronizeCanonicalLabels(
      &out, CanonicalLabelSyncOptions{.normalize_cond_branch_successor_order = true});

  for (size_t b = 0; b < out.rpo_blocks.size(); ++b) {
    out.rpo_blocks[b].id = static_cast<uint32_t>(b);
    const std::vector<RtlInsn> prev_rtl = out.rpo_blocks[b].rtl_insns;
    const bool folded_di_subreg =
        !gp64 && TryFoldAdjacentDiSubregCopyPairInBlock(&out.rpo_blocks[b].instructions);
    out.rpo_blocks[b].SyncRtlInsnsFromInstructions();
    if (!folded_di_subreg) {
      for (size_t k = 0; k < prev_rtl.size() && k < out.rpo_blocks[b].rtl_insns.size(); ++k) {
        if (prev_rtl[k].has_explicit_call_fusage &&
            !out.rpo_blocks[b].rtl_insns[k].has_explicit_call_fusage) {
          out.rpo_blocks[b].rtl_insns[k].has_explicit_call_fusage = true;
          out.rpo_blocks[b].rtl_insns[k].call_fusage = prev_rtl[k].call_fusage;
        }
      }
    } else {
      // Preserve explicit `call_fusage` by matching canonical patterns when a
      // `movdi` subreg pair shrank the block by 1 instruction.
      size_t prev_k = 0;
      for (size_t k = 0; k < out.rpo_blocks[b].rtl_insns.size(); ++k) {
        while (prev_k < prev_rtl.size() && prev_rtl[prev_k].canonical_pattern !=
                                               out.rpo_blocks[b].rtl_insns[k].canonical_pattern) {
          ++prev_k;
        }
        if (prev_k < prev_rtl.size()) {
          if (prev_rtl[prev_k].has_explicit_call_fusage &&
              !out.rpo_blocks[b].rtl_insns[k].has_explicit_call_fusage) {
            out.rpo_blocks[b].rtl_insns[k].has_explicit_call_fusage = true;
            out.rpo_blocks[b].rtl_insns[k].call_fusage = prev_rtl[prev_k].call_fusage;
          }
          ++prev_k;
        }
      }
    }
  }
  const std::vector<PreservedFallthroughZeroDead> preserved_ft_zero_dead =
      CollectFallthroughRelaxedZeroDeadInsns(out);
  RecomputePostReloadLiveAtStart(&out, profile);
  HoistDelaySlotSplitDiAddSubInsns(&out, &unpacked_sites, profile, flags, gp64, fp64);
  RecombineReorgSplitIdioms(&out, profile, unpacked_epilogue_delay_idx);
  ResolvePostReloadConstZeroRegDeadNotes(&out, profile);
  RestoreFallthroughRelaxedZeroDeadInsns(&out, preserved_ft_zero_dead);
  if (flags.RunsSched1() || flags.RunsSched2()) {
    SelectSchedAchievableDelaySlotPositions(&out, unpacked_sites, profile, flags, mm, gp64, fp64);
    if (flags.RunsSched1()) {
      // Re-canonicalize `REG_DEAD`/`REG_UNUSED` order after resolving delay-slot
      // `(const_int 0)` datums when `sched1` (`sched.c:2779-3018, 3573`) produced
      // the pre-reload `REG_DEAD` notes.
      CanonicalizeCfgLivenessNoteOrder(&out, profile, /*sched_note_order=*/true,
                                       /*reload_completed=*/true);
    }
  } else if (flags.opt_level > 0) {
    ReorderO1JumpInputReloads(&out, unpacked_sites, profile, gp64, fp64);
  }

  const auto final_preds = BuildPredecessors(out);
  for (size_t b = 0; b < out.rpo_blocks.size(); ++b) {
    out.rpo_blocks[b].id = static_cast<uint32_t>(b);
    out.rpo_blocks[b].predecessors = final_preds[b];
  }
  return out;
}

RtlControlFlowGraph InvertFillSimpleDelaySlots(const RtlControlFlowGraph& dbr_simple_cfg_x) {
  const CompilationProfile default_profile{.optimize_level = 2};
  return InvertFillSimpleDelaySlots(dbr_simple_cfg_x, default_profile);
}

}  // namespace rom_nom_nom::lifter
