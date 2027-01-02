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
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "core/compiler_flags.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/invert_final_scan_insn.h"
#include "lifter/mips_idiom_utils.h"
#include "lifter/pipeline_search.h"
#include "lifter/reconstruct_hard_reg_liveness.h"
#include "lifter/reorg_model.h"
#include "lifter/rtl_cfg_utils.h"
#include "lifter/rtl_liveness.h"
#include "lifter/sched_model.h"
#include "lifter/sched_post_reload_bounds.h"
#include "lifter/stack_frame_slot_classifier.h"

namespace rom_nom_nom::lifter {
namespace {

void PrependInsnToBlockAfterLeadingLoopNotes(RtlBasicBlock* blk, std::string insn_str) {
  size_t insert_pos = 0;
  while (insert_pos < blk->instructions.size()) {
    auto parsed = ParsePatternAndNotes(blk->instructions[insert_pos]);
    if (parsed.ok() && parsed->pattern.op == RtlOp::kNote) {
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

// Mirrors `jump.c:1224-1295` (`emit_insns_before (seq, before)` placing the
// store-flag remainder immediately before the `JUMP_INSN` after the comparison
// insn) + `local-alloc.c:2101-2182` (`find_free_reg` allocating call-used GPRs
// in ascending order `2..15, 24, 25`): when `!runs_sched2` and `cand_pat` is a
// pure local comparison defining a call-used GPR `def_r >= 3` without reusing
// `def_r` from its source, do not hoist `slot_pat` above `cand_pat` if
// Mirrors `jump.c:1225-1231` + `local-alloc.c:2103-2104, 2158-2182`: without
// `sched2`, do not hoist `slot_pat` above a pure comparison `cand_pat` defining
// a single-word non-fixed GPR `def_r` (`2..25`, without self-reusing `def_r`
// from its source) when `slot_pat` kills a strictly lower single-word non-fixed
// GPR `d_reg < def_r` (`2..25`) not touched by `cand_pat`/`head_expr`, not read
// by any intervening insn in `[cand_pos + 1 .. orig_insert_pos - 1]`, and not
// live-out of `b` (hoisting would free `d_reg` before `cand_pat`'s birth and
// make `find_free_reg` choosing `def_r` impossible).
bool HoistingSlotAboveBlocksLocalAllocOrder(const RtlControlFlowGraph& cfg, size_t b,
                                            const std::vector<std::string>& new_insns,
                                            size_t cand_pos, size_t orig_insert_pos,
                                            const RtlPatternAndNotes& slot_pat,
                                            const RtlPatternAndNotes& cand_pat,
                                            const RtlExpr& head_expr,
                                            const sched_model::MachineModel& mm) {
  auto is_local_alloc_gpr = [](int r) { return r >= 2 && r <= 25; };
  if (!cand_pat.pattern.IsSet() || !cand_pat.pattern.SetDest().IsHardReg() ||
      !cand_pat.pattern.SetSrc().IsComparison()) {
    return false;
  }
  const int def_r = cand_pat.pattern.SetDest().RegNo();
  if (!is_local_alloc_gpr(def_r) || def_r <= 2 ||
      mm.HardRegNRegs(def_r, cand_pat.pattern.SetDest().mode) != 1 ||
      cand_pat.pattern.SetSrc().ContainsReg(def_r) || IsRegLiveInAnySucc(cfg, b, def_r)) {
    return false;
  }
  std::vector<int> slot_defs;
  CollectDefinedRegs(slot_pat.pattern, &slot_defs);
  std::vector<int> slot_reads;
  CollectReadRegs(slot_pat.pattern, &slot_reads);
  const auto live_in_it = cfg.sideband.basic_block_live_at_start.find(static_cast<int>(b));
  const bool has_explicit_live_in = !cfg.sideband.basic_block_live_at_start.empty();
  for (int d_reg : slot_reads) {
    if (!is_local_alloc_gpr(d_reg) || d_reg >= def_r) {
      continue;
    }
    bool multiword_use = false;
    slot_pat.pattern.Visit([&](const RtlExpr& n) {
      if (!multiword_use && n.IsHardReg()) {
        const int nr = n.RegNo();
        const int nw = std::max(1, mm.HardRegNRegs(nr, n.mode));
        if (nw > 1 && d_reg >= nr && d_reg < nr + nw) {
          multiword_use = true;
        }
      }
    });
    if (multiword_use || std::find(slot_defs.begin(), slot_defs.end(), d_reg) != slot_defs.end() ||
        cand_pat.pattern.ContainsReg(d_reg) || head_expr.ContainsReg(d_reg) ||
        IsRegLiveInAnySucc(cfg, b, d_reg)) {
      continue;
    }
    // Verify `d_reg` is not read by any intervening insn in
    // `new_insns[cand_pos + 1 .. orig_insert_pos - 1]` (otherwise `d_reg`
    // would still remain live past `cand_pos` even if `slot_pat` were hoisted).
    bool read_between_cand_and_orig = false;
    for (size_t k = cand_pos + 1; k < orig_insert_pos && k < new_insns.size(); ++k) {
      auto pk = ParsePatternAndNotes(new_insns[k]);
      if (!pk.ok()) {
        continue;
      }
      std::vector<int> kreads;
      CollectReadRegs(pk->pattern, &kreads);
      if (std::find(kreads.begin(), kreads.end(), d_reg) != kreads.end()) {
        read_between_cand_and_orig = true;
        break;
      }
    }
    if (read_between_cand_and_orig) {
      continue;
    }
    bool live_before_cand = false;
    if (live_in_it != cfg.sideband.basic_block_live_at_start.end() &&
        live_in_it->second.contains(d_reg)) {
      live_before_cand = true;
    } else if (!has_explicit_live_in && b == 0 && d_reg >= 4 && d_reg <= 7) {
      live_before_cand = true;
    }
    if (!live_before_cand) {
      for (size_t k = 0; k < cand_pos && k < new_insns.size(); ++k) {
        auto pk = ParsePatternAndNotes(new_insns[k]);
        if (!pk.ok()) {
          continue;
        }
        std::vector<int> kdefs;
        CollectDefinedRegs(pk->pattern, &kdefs);
        if (std::find(kdefs.begin(), kdefs.end(), d_reg) != kdefs.end()) {
          live_before_cand = true;
          break;
        }
      }
    }
    if (live_before_cand) {
      return true;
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
      !(!runs_sched2 && HoistingSlotAboveBlocksLocalAllocOrder(
                            cfg, b, new_insns, orig_insert_pos - 1, orig_insert_pos, slot_pat,
                            *prev_parsed, head_expr, mm)) &&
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

  // Mirrors `reload1.c:6239` (`emit_reload_insns`) + `reorg.c:2901-2955`:
  // without `sched2`, `reload` emits cross-bank GPR->FPR `"f"` input reloads
  // immediately ahead of the FP comparison (`c.<cond>.s/d`) that consumes them;
  // do not place an unpacked branch delay slot between an FP compare and its
  // adjacent GPR->FPR input reload(s).
  if (!runs_sched2 && best_pos + 1 == orig_insert_pos && prev_parsed.ok() &&
      IsMipsFcmpExpr(prev_parsed->pattern)) {
    while (best_pos > 0) {
      auto cand = ParsePatternAndNotes(new_insns[best_pos - 1]);
      if (!cand.ok() || !cand->pattern.IsSet()) break;
      const RtlExpr& cdst = cand->pattern.SetDest();
      const RtlExpr& csrc = cand->pattern.SetSrc();
      const bool is_gpr_to_fpr_reload =
          cdst.IsReg() && cdst.RegNo() >= 32 && cdst.RegNo() <= 63 &&
          (cdst.mode == RtlMachineMode::kSf || cdst.mode == RtlMachineMode::kDf) && csrc.IsReg() &&
          csrc.RegNo() >= 1 && csrc.RegNo() < 32 && csrc.mode == cdst.mode &&
          prev_parsed->pattern.SetSrc().ContainsReg(cdst.RegNo());
      if (!is_gpr_to_fpr_reload || PatternsConflictForReorg(cand->pattern, slot_pat.pattern) ||
          RegNotesConflictWithExpr(slot_pat.reg_notes, cand->pattern) ||
          RegNotesConflictWithExpr(cand->reg_notes, slot_pat.pattern) ||
          !CanBackwardSimpleDelayScanPickSlotAt(new_insns, best_pos - 1, orig_insert_pos, slot_pat,
                                                head_expr, delay_opts,
                                                /*allow_update_reg_dead_notes=*/false)) {
        break;
      }
      --best_pos;
    }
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
      const bool is_live_in_reset_cond_shift =
          prior_def_before_cand && (cand->pattern.SetSrc().op == RtlOp::kLshiftrt ||
                                    cand->pattern.SetSrc().op == RtlOp::kAshiftrt ||
                                    cand->pattern.SetSrc().op == RtlOp::kAshift);
      if ((runs_sched2 && IsMipsFcmpExpr(cand->pattern)) ||
          (ExprHasMem(cand->pattern) && !is_non_sched2_stack_input_reload &&
           !is_live_in_reset_cond_mem_load) ||
          !(IsPureBranchCondChainSetSrc(cand->pattern.SetSrc()) ||
            is_non_sched2_stack_input_reload || is_live_in_reset_cond_mem_load ||
            is_live_in_reset_cond_reg_copy || is_live_in_reset_cond_shift ||
            (runs_sched2 && cand->pattern.SetSrc().IsConstInt()))) {
        break;
      }
      const int def_r = cand->pattern.SetDest().RegNo();
      if (def_r < 1 || def_r >= 32 || def_r == slot_dst_reg || !cond_chain_regs.contains(def_r) ||
          (!prior_def_before_cand && IsRegLiveInAnySucc(cfg, b, def_r)) ||
          (!runs_sched2 &&
           HoistingSlotAboveBlocksLocalAllocOrder(cfg, b, new_insns, scan_pos - 1, orig_insert_pos,
                                                  slot_pat, *cand, head_expr, mm))) {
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

bool PatternsEqualForCrossJump(const RtlExpr& a, const RtlExpr& b) {
  // Mirrors `jump.c:3899-4060` (`rtx_renumbered_equal_p`) + `varasm.c:2000-2003,
  // 2065` + `rtl.def:662-665` on post-reload hard-reg patterns: compares
  // opcode, mode, immediates, symbols, and children while ignoring RTL flags
  // (`/s`, `/u`, `/v`, `/i`) and display register names.
  auto extract_reg_or_subreg = [](const RtlExpr& e, int64_t* reg_out, int64_t* word_out,
                                  bool* is_argp_out) -> bool {
    if (e.op == RtlOp::kReg) {
      *reg_out = e.int_val;
      *word_out = 0;
      *is_argp_out = e.IsArgPointerReg();
      return true;
    }
    if (e.op == RtlOp::kSubreg && e.children.size() == 1 && e.children[0].op == RtlOp::kReg) {
      *reg_out = e.children[0].int_val;
      *word_out = e.int_val;
      *is_argp_out = e.children[0].IsArgPointerReg();
      return true;
    }
    return false;
  };
  int64_t reg_a = -1, reg_b = -1, word_a = 0, word_b = 0;
  bool argp_a = false, argp_b = false;
  if (extract_reg_or_subreg(a, &reg_a, &word_a, &argp_a) &&
      extract_reg_or_subreg(b, &reg_b, &word_b, &argp_b)) {
    // Mirrors `jump.c:3909-3963`: on post-reload hard registers
    // (`reg_renumber[hard_reg] == -1`), `(subreg:M (reg ...) 0)` and
    // `(reg:M ...)` with the same mode and register number are equivalent.
    return a.mode == b.mode && argp_a == argp_b && reg_a >= 0 && reg_a == reg_b && word_a == word_b;
  }
  if (a.op != b.op) return false;
  switch (a.op) {
    case RtlOp::kPc:
    case RtlOp::kCc0:
    case RtlOp::kAddrVec:
    case RtlOp::kAddrDiffVec:
      return false;
    case RtlOp::kConstInt:
      return a.int_val == b.int_val;
    case RtlOp::kConstDouble:
      // Mirrors `jump.c:3906` + `varasm.c:2000-2003, 2065`: `CONST_DOUBLE`s
      // are interned by `(mode, word payload)` so identical constants match by
      // pointer equality without recursing into `CONST_DOUBLE_MEM` (`(cc0)`).
      return a.mode == b.mode && a.int_val == b.int_val && a.int_val_high == b.int_val_high &&
             a.extra_ints == b.extra_ints;
    case RtlOp::kLabelRef: {
      if (a.int_val != b.int_val || a.str_val != b.str_val ||
          a.children.size() != b.children.size()) {
        return false;
      }
      for (size_t i = 0; i < a.children.size(); ++i) {
        if (!PatternsEqualForCrossJump(a.children[i], b.children[i])) return false;
      }
      return true;
    }
    case RtlOp::kSymbolRef:
      return a.str_val == b.str_val;
    default:
      break;
  }
  if (a.mode != b.mode || a.int_val != b.int_val || a.int_val_high != b.int_val_high ||
      a.extra_ints != b.extra_ints || a.str_val != b.str_val ||
      a.children.size() != b.children.size()) {
    return false;
  }
  if ((a.op == RtlOp::kEq || a.op == RtlOp::kNe || a.op == RtlOp::kPlus || a.op == RtlOp::kMult ||
       a.op == RtlOp::kAnd || a.op == RtlOp::kIor || a.op == RtlOp::kXor || a.op == RtlOp::kSmin ||
       a.op == RtlOp::kSmax || a.op == RtlOp::kUmin || a.op == RtlOp::kUmax) &&
      a.children.size() == 2) {
    return (PatternsEqualForCrossJump(a.children[0], b.children[0]) &&
            PatternsEqualForCrossJump(a.children[1], b.children[1])) ||
           (PatternsEqualForCrossJump(a.children[0], b.children[1]) &&
            PatternsEqualForCrossJump(a.children[1], b.children[0]));
  }
  for (size_t i = 0; i < a.children.size(); ++i) {
    if (!PatternsEqualForCrossJump(a.children[i], b.children[i])) return false;
  }
  return true;
}

// Mirrors `jump.c:1969-1980, 2371-2534` (`find_cross_jump(e1, JUMP_LABEL(e1), 1)`):
// returns true iff placing `slot_pn` at `cand_blk_pos` in `without_slot` ahead
// of trailing simple unconditional jump `head_pat` (at `orig_head_blk`) in
// block `jumper_b` leaves a cross-jumpable tail instruction matching the
// fallthrough predecessor of `target_b`, which is outside `Im(jump2)`.
bool ExposesCrossJumpableTailBeforeUncondJump(const RtlControlFlowGraph& cfg, size_t jumper_b,
                                              const RtlExpr& head_pat,
                                              const std::vector<std::string>& without_slot,
                                              size_t cand_blk_pos, size_t orig_head_blk,
                                              const RtlPatternAndNotes& slot_pn) {
  if (jumper_b >= cfg.rpo_blocks.size() || !IsSimpleUncondJumpExpr(head_pat) ||
      cfg.rpo_blocks[jumper_b].successors.size() != 1 || orig_head_blk == 0 ||
      cand_blk_pos > orig_head_blk || orig_head_blk + 1 != without_slot.size()) {
    return false;
  }
  const size_t target_b = cfg.rpo_blocks[jumper_b].successors[0];
  if (target_b == 0 || target_b >= cfg.rpo_blocks.size() || target_b - 1 == jumper_b) {
    return false;
  }

  auto block_falls_through_to = [&](size_t pred_b, size_t succ_b) -> bool {
    const auto& pblk = cfg.rpo_blocks[pred_b];
    if (pblk.has_trailing_barrier) {
      return false;
    }
    if (std::find(pblk.successors.begin(), pblk.successors.end(), succ_b) ==
        pblk.successors.end()) {
      return false;
    }
    if (!pblk.instructions.empty()) {
      auto last = ParsePatternAndNotes(pblk.instructions.back());
      if (last.ok() && IsUncondJumpOrReturnOrTableJumpTopExpr(last->pattern)) {
        return false;
      }
    }
    return true;
  };
  if (!block_falls_through_to(target_b - 1, target_b)) {
    return false;
  }

  // Lockstep backward scan (`jump.c:2387-2533`): `i1` walks candidate block
  // `jumper_b` before `orig_head_blk`; `i2` walks fallthrough predecessors
  // before `target_b` (skipping `NOTE` and intervening `CODE_LABEL`s).
  size_t i1_cursor = orig_head_blk + 1;  // 1-past-end of [0 .. orig_head_blk] with slot inserted.
  size_t i2_blk = target_b - 1;
  size_t i2_cursor = cfg.rpo_blocks[i2_blk].instructions.size();

  auto next_i1 = [&](RtlPatternAndNotes* out_pn) -> bool {
    while (i1_cursor > 0) {
      --i1_cursor;
      if (i1_cursor == cand_blk_pos) {
        if (slot_pn.pattern.op == RtlOp::kNote) continue;
        *out_pn = slot_pn;
        return true;
      }
      const size_t src_idx = (i1_cursor < cand_blk_pos) ? i1_cursor : (i1_cursor - 1);
      auto parsed = ParsePatternAndNotes(without_slot[src_idx]);
      if (!parsed.ok()) return false;
      if (parsed->pattern.op == RtlOp::kNote) continue;
      *out_pn = std::move(*parsed);
      return true;
    }
    return false;
  };
  auto next_i2 = [&](RtlPatternAndNotes* out_pn) -> bool {
    while (true) {
      while (i2_cursor > 0) {
        --i2_cursor;
        auto parsed = ParsePatternAndNotes(cfg.rpo_blocks[i2_blk].instructions[i2_cursor]);
        if (!parsed.ok()) return false;
        if (parsed->pattern.op == RtlOp::kNote) continue;
        *out_pn = std::move(*parsed);
        return true;
      }
      if (i2_blk == 0 || i2_blk - 1 == jumper_b || !block_falls_through_to(i2_blk - 1, i2_blk)) {
        return false;
      }
      --i2_blk;
      i2_cursor = cfg.rpo_blocks[i2_blk].instructions.size();
    }
  };

  while (true) {
    RtlPatternAndNotes p1;
    RtlPatternAndNotes p2;
    if (!next_i1(&p1) || !next_i2(&p2)) return false;
    if (IsAnyJumpOrReturnTopExpr(p1.pattern) || IsAnyJumpOrReturnTopExpr(p2.pattern) ||
        IsCallPattern(p1.pattern) || IsCallPattern(p2.pattern) ||
        p1.pattern.op == RtlOp::kSequence || p2.pattern.op == RtlOp::kSequence) {
      return false;
    }
    if (!PatternsEqualForCrossJump(p1.pattern, p2.pattern)) return false;
    if (p1.pattern.op != RtlOp::kUse && p1.pattern.op != RtlOp::kClobber) {
      return true;
    }
  }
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

bool IsDeadMemCombineUseAnchor(const RtlPatternAndNotes& pn) {
  return pn.pattern.op == RtlOp::kUse && pn.pattern.children.size() == 1 &&
         pn.pattern.children[0].IsMem() &&
         std::any_of(pn.reg_notes.begin(), pn.reg_notes.end(), [&](const RtlRegNote& n) {
           return n.kind == RtlMachineMode::kRegDead && n.datum == pn.pattern.children[0];
         });
}

void RestorePreservedDeadMemCombineUseAnchors(
    const std::vector<std::vector<bool>>& is_newly_folded,
    const std::vector<std::vector<std::string>>& preserved_insns, RtlControlFlowGraph* cfg) {
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    if (cfg->rpo_blocks[b].instructions.size() != preserved_insns[b].size()) {
      continue;
    }
    bool restored = false;
    for (size_t i = 0; i < preserved_insns[b].size(); ++i) {
      if (is_newly_folded[b][i] || cfg->rpo_blocks[b].instructions[i] == preserved_insns[b][i]) {
        continue;
      }
      auto old_pn = ParsePatternAndNotes(preserved_insns[b][i]);
      auto new_pn = ParsePatternAndNotes(cfg->rpo_blocks[b].instructions[i]);
      if (old_pn.ok() && new_pn.ok() && old_pn->pattern == new_pn->pattern &&
          IsDeadMemCombineUseAnchor(*old_pn)) {
        cfg->rpo_blocks[b].instructions[i] = preserved_insns[b][i];
        if (i < cfg->rpo_blocks[b].rtl_insns.size()) {
          cfg->rpo_blocks[b].rtl_insns[i].canonical_pattern = cfg->rpo_blocks[b].instructions[i];
        }
        restored = true;
      }
    }
    if (restored && cfg->rpo_blocks[b].rtl_insns.size() != cfg->rpo_blocks[b].instructions.size()) {
      cfg->rpo_blocks[b].SyncRtlInsnsFromInstructions();
    }
  }
}

// Mirrors `reorg.c:2901-2955` + `reload1.c:2362` (keep dead-mem combine anchors).
bool RecombineReorgSplitIdioms(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                               std::optional<size_t> unpacked_epilogue_delay_idx,
                               absl::btree_set<size_t>* touched_blocks) {
  const ParsedCompilerFlags flags = ParseCompilationProfileFlags(profile);
  if (flags.opt_level <= 0 || cfg->rpo_blocks.empty()) {
    return false;
  }
  bool gp64 = false;
  bool fp64 = false;
  DetectMipsRegisterWidthFlags(*cfg, &profile, &gp64, &fp64);

  auto restore_no_conflict_and_record = [&]() {
    std::vector<std::vector<std::string>> before(cfg->rpo_blocks.size());
    for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
      before[b] = cfg->rpo_blocks[b].instructions;
    }
    RestoreNoConflictExtendClobbers(cfg, gp64, fp64, flags.RunsSched2(), &profile);
    for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
      if (cfg->rpo_blocks[b].instructions != before[b]) {
        touched_blocks->insert(b);
      }
    }
  };

  std::vector<std::vector<RtlPatternAndNotes>> parsed_blocks(cfg->rpo_blocks.size());
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    parsed_blocks[b].reserve(cfg->rpo_blocks[b].instructions.size());
    for (size_t i = 0; i < cfg->rpo_blocks[b].instructions.size(); ++i) {
      auto parsed = ParsePatternAndNotes(cfg->rpo_blocks[b].instructions[i]);
      if (!parsed.ok()) {
        return false;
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
      touched_blocks->insert(b);
    }
  }

  bool folded_multi_insn = false;
  bool folded_bare_si_multi_insn = false;
  // Mirrors `reorg.c:2283-2306` (`update_reg_dead_notes`): when `reorg` splits
  // a trailing `DImode` op defining `(reg/i:DI r)` and moves its final piece
  // past `(use (reg/i:DI r))` into `(return)`'s delay slot, `update_reg_dead_notes`
  // steals `REG_DEAD (reg/i:DI r)` from the `use` onto that delay-slot piece
  // (where `emit_delay_sequence` zeros it to `(const_int 0)`). Record such `use`
  // sites before folding so `REG_DEAD (reg/i:DI r)` can be restored once the
  // split op is recombined ahead of the `use`.
  std::vector<absl::btree_set<int>> stolen_return_use_di_regs(parsed_blocks.size());
  absl::btree_set<int> compare_di_pairs;
  absl::btree_set<int> existing_di_regs;
  bool has_di_witness = false;
  if (!gp64) {
    for (size_t b = 0; b < parsed_blocks.size(); ++b) {
      for (size_t u = 1; u < parsed_blocks[b].size(); ++u) {
        const RtlPatternAndNotes& use_pn = parsed_blocks[b][u];
        if (use_pn.pattern.op != RtlOp::kUse || use_pn.pattern.children.size() != 1 ||
            !use_pn.pattern.children[0].IsHardReg() ||
            !use_pn.pattern.children[0].flags.integrated ||
            use_pn.pattern.children[0].mode != RtlMachineMode::kDi || !use_pn.reg_notes.empty()) {
          continue;
        }
        const RtlPatternAndNotes& prev_pn = parsed_blocks[b][u - 1];
        const bool prev_has_zero_dead = std::any_of(
            prev_pn.reg_notes.begin(), prev_pn.reg_notes.end(), [](const RtlRegNote& n) {
              return n.kind == RtlMachineMode::kRegDead && n.datum.IsConstInt() &&
                     n.datum.int_val == 0;
            });
        if (prev_has_zero_dead) {
          stolen_return_use_di_regs[b].insert(use_pn.pattern.children[0].RegNo());
        }
      }
    }
    // Run to fixed point (at most 2 passes): folding a split `adddi3`/`subdi3`
    // in a later block kills its enclosing `DI` register on entry to that block,
    // clearing stale `basic_block_live_at_start` entries that could otherwise
    // keep an earlier block's `adddi3` carry scratch (`match_scratch`) live.
    for (int pass = 0; pass < 2; ++pass) {
      bool pass_folded = false;
      for (size_t b = 0; b < parsed_blocks.size(); ++b) {
        bool folded_bare_si = false;
        if (TryFoldGp32DiMultiInsnIdiomsInBlock(
                *cfg, b, /*mark_newly_folded_sentinel=*/true, &parsed_blocks[b],
                /*compute_live_in_when_sideband_empty=*/false,
                /*require_explicit_di_subreg=*/false, &folded_bare_si)) {
          pass_folded = true;
          folded_multi_insn = true;
          touched_blocks->insert(b);
          if (folded_bare_si) {
            folded_bare_si_multi_insn = true;
          }
        }
      }
      if (!pass_folded || pass == 1) {
        break;
      }
      RtlControlFlowGraph tmp_cfg = *cfg;
      for (size_t b = 0; b < parsed_blocks.size(); ++b) {
        tmp_cfg.rpo_blocks[b].instructions.clear();
        for (const RtlPatternAndNotes& pn : parsed_blocks[b]) {
          tmp_cfg.rpo_blocks[b].instructions.push_back(pn.ToGccPrintRtlString());
        }
        tmp_cfg.rpo_blocks[b].SyncRtlInsnsFromInstructions();
      }
      RecomputePostReloadLiveAtStart(&tmp_cfg, profile);
      cfg->sideband.basic_block_live_at_start =
          std::move(tmp_cfg.sideband.basic_block_live_at_start);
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
      folded_bare_si_multi_insn = true;
      touched_blocks->insert(b);
    }
  }
  if (has_di_witness) {
    const int frame_size = DetectStackFrameSize(*cfg);
    const MipsWitnessedDiFoldOptions witnessed_opts{
        .allow_noncontiguous_reg_move = true,
        .mark_newly_folded_sentinel = true,
    };
    std::vector<size_t> before_sizes(parsed_blocks.size(), 0);
    for (size_t b = 0; b < parsed_blocks.size(); ++b) {
      before_sizes[b] = parsed_blocks[b].size();
    }
    std::vector<bool> witnessed_bare_si;
    if (TryFoldGp32DiWitnessedIdioms(*cfg, frame_size, compare_di_pairs, existing_di_regs,
                                     witnessed_opts, &parsed_blocks, &witnessed_bare_si)) {
      folded_multi_insn = true;
      for (size_t b = 0; b < parsed_blocks.size(); ++b) {
        if (parsed_blocks[b].size() != before_sizes[b]) {
          touched_blocks->insert(b);
        }
        if (b < witnessed_bare_si.size() && witnessed_bare_si[b]) {
          folded_bare_si_multi_insn = true;
        }
      }
    }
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

  if (!recombined_split_movstrsi && !folded_multi_insn && !has_unpacked_epilogue_delay) {
    if (!has_remaining_sequence && !gp64 && flags.opt_level > 0) {
      restore_no_conflict_and_record();
      if (flags.RunsSched2() && !touched_blocks->empty()) {
        RealignNoConflictClobbersForSched2(cfg, gp64, fp64, &profile, touched_blocks);
      }
    }
    return false;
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
    return false;
  }

  // Mirrors `final.c:1928-1946, 2095-2107` (`alter_subreg`) +
  // `reorg.c:2950-3250` (`fill_simple_delay_slots`): once delay-slot unfilling
  // re-folds split `!gp64` `DImode` idioms (`adddi3`/`subdi3`/`xordi3`) back
  // into `DImode` defs/uses, re-run `RestoreAlterSubregNarrowingOperandsOnCfg`
  // so downstream `DImode` comparisons/reads recover `(subreg:SI (reg:DI dh) 0/1)`.
  if (folded_bare_si_multi_insn && !gp64 && flags.opt_level > 0) {
    std::vector<std::vector<std::string>> pre_subreg_insns(cfg->rpo_blocks.size());
    for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
      pre_subreg_insns[b] = cfg->rpo_blocks[b].instructions;
    }
    if (RestoreAlterSubregNarrowingOperandsOnCfg(cfg, profile, /*di_compare_only=*/true)) {
      for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
        if (cfg->rpo_blocks[b].instructions != pre_subreg_insns[b]) {
          touched_blocks->insert(b);
        }
      }
    }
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
                                  /*strip_jump2_consumed_deaths=*/!folded_bare_si_multi_insn);
  if (folded_bare_si_multi_insn) {
    if (flags.opt_level > 0) {
      restore_no_conflict_and_record();
      if (flags.RunsSched2() && !gp64 && !touched_blocks->empty()) {
        RealignNoConflictClobbersForSched2(cfg, gp64, fp64, &profile, touched_blocks);
      }
    }
    SynthesizePostReloadMemRegEquivNotes(cfg, profile);
    // `toplev.c:3028-3034, 3105-3118`, `sched.c:2779-3018`:
    // `ReconstructRtlLiveness` above rebuilt `REG_DEAD` after folding
    // delay-slot-split multi-insn idioms (such as a trailing `adddi3` split
    // across `j $31`); restore `jump2` death stripping and `sched` note
    // ordering (post-`jump2` note attribution is handled by Stage 2).
    StripJump2NoopMoveConsumedDeaths(cfg, profile);
    if (flags.RunsSched1()) {
      CanonicalizeCfgLivenessNoteOrder(cfg, profile, /*sched_note_order=*/true,
                                       /*reload_completed=*/true);
    }
  }

  if (!folded_bare_si_multi_insn) {
    for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
      if (cfg->rpo_blocks[b].instructions.size() != preserved_insns[b].size()) {
        continue;
      }
      bool restored_any = false;
      for (size_t i = 0; i < preserved_insns[b].size(); ++i) {
        if (!is_newly_folded[b][i] && cfg->rpo_blocks[b].instructions[i] != preserved_insns[b][i]) {
          // Mirrors `reorg.c:3668-3780` + `reload1.c:1918, 2362-2371`: when
          // `InvertRelaxDelaySlots` un-threads a branch target and merges a
          // spill-load block with its consumer block, `NormalizePostReloadHardRegNotes`
          // upgrades `(REG_DEAD (reg:M r))` on the consumer to
          // `(REG_DEAD (mem:M [sp+off]))`. Keep that pure spill-note upgrade.
          bool keep_spill_mem_dead_upgrade = false;
          auto old_pn = ParsePatternAndNotes(preserved_insns[b][i]);
          auto new_pn = ParsePatternAndNotes(cfg->rpo_blocks[b].instructions[i]);
          if (old_pn.ok() && new_pn.ok() && old_pn->pattern == new_pn->pattern &&
              old_pn->reg_notes.size() == new_pn->reg_notes.size()) {
            bool all_match_or_spill_upgrade = true;
            int upgrades = 0;
            for (size_t ni = 0; ni < old_pn->reg_notes.size(); ++ni) {
              const RtlRegNote& on = old_pn->reg_notes[ni];
              const RtlRegNote& nn = new_pn->reg_notes[ni];
              if (on.kind == nn.kind && on.list_op == nn.list_op && on.datum == nn.datum) continue;
              if (on.kind == RtlMachineMode::kRegDead && nn.kind == RtlMachineMode::kRegDead &&
                  on.datum.IsHardReg() && nn.datum.IsMem() && !nn.datum.children.empty() &&
                  (ExtractStackBaseOffset(nn.datum.children[0], 29).has_value() ||
                   ExtractStackBaseOffset(nn.datum.children[0], 30).has_value())) {
                ++upgrades;
                continue;
              }
              all_match_or_spill_upgrade = false;
              break;
            }
            keep_spill_mem_dead_upgrade = (all_match_or_spill_upgrade && upgrades > 0);
          }
          if (keep_spill_mem_dead_upgrade) continue;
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
  } else {
    RestorePreservedDeadMemCombineUseAnchors(is_newly_folded, preserved_insns, cfg);
  }
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    if (stolen_return_use_di_regs[b].empty() ||
        cfg->rpo_blocks[b].instructions.size() != is_newly_folded[b].size()) {
      continue;
    }
    bool updated_use = false;
    for (size_t i = 1; i < cfg->rpo_blocks[b].instructions.size(); ++i) {
      if (!is_newly_folded[b][i - 1]) continue;
      auto use_pn = ParsePatternAndNotes(cfg->rpo_blocks[b].instructions[i]);
      if (!use_pn.ok() || use_pn->pattern.op != RtlOp::kUse ||
          use_pn->pattern.children.size() != 1 || !use_pn->pattern.children[0].IsHardReg() ||
          !use_pn->pattern.children[0].flags.integrated ||
          use_pn->pattern.children[0].mode != RtlMachineMode::kDi || !use_pn->reg_notes.empty() ||
          !stolen_return_use_di_regs[b].contains(use_pn->pattern.children[0].RegNo())) {
        continue;
      }
      use_pn->reg_notes.push_back(RtlRegNote{
          .kind = RtlMachineMode::kRegDead,
          .list_op = RtlOp::kExprList,
          .datum = use_pn->pattern.children[0],
      });
      cfg->rpo_blocks[b].instructions[i] = FormatGccPrintRtlPatternAndNotes(
          use_pn->pattern, use_pn->reg_notes, use_pn->bracketed_notes, /*call_fusage=*/{});
      updated_use = true;
    }
    if (updated_use) {
      cfg->rpo_blocks[b].SyncRtlInsnsFromInstructions();
    }
  }
  if (flags.opt_level > 0 && !gp64) {
    if (!folded_bare_si_multi_insn) {
      restore_no_conflict_and_record();
    }
    if (flags.RunsSched2() && !touched_blocks->empty()) {
      RealignNoConflictClobbersForSched2(cfg, gp64, fp64, &profile, touched_blocks);
    }
  }

  cfg->sideband.max_regno = saved_max_regno;
  cfg->sideband.reg_n_refs = saved_n_refs;
  cfg->sideband.reg_n_sets = saved_n_sets;
  cfg->sideband.reg_n_deaths = saved_n_deaths;
  cfg->sideband.reg_live_length = saved_live_length;
  cfg->sideband.reg_n_calls_crossed = saved_calls_crossed;
  return folded_bare_si_multi_insn;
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
                                       const RtlExpr& head_pat,
                                       const MipsDelaySlotOptions& delay_opts, bool gp64,
                                       bool fp64) {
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

  const size_t orig_slot_insert_pos = slot_insert_pos;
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

  // Mirrors `reload1.c:6239` (`emit_reload_insns`) + `reorg.c:2901-2955`:
  // without `sched2`, `reload` emits stack input reloads immediately ahead of
  // the insn that consumes them. When `reorg` steals a call-arg setup insn
  // backward across later multi-insn arg computations (e.g. `add.d` + `DF`
  // move), its stack input reloads remain orphaned earlier in `new_insns`;
  // hoist `slot_pat` back immediately after its latest stranded stack input
  // reload whenever the backward delay-slot scan would pick it there.
  if (slot_pat.pattern.IsSet() && slot_insert_pos > 1) {
    auto is_stack_input_reload_into = [&](const RtlPatternAndNotes& pn, int reg, int r_nw) -> bool {
      if (!pn.reg_notes.empty() || !pn.pattern.IsSet() || !pn.pattern.SetDest().IsHardReg() ||
          pn.pattern.SetDest().flags.integrated || !pn.pattern.SetSrc().IsMem() ||
          pn.pattern.SetSrc().flags.volatil || pn.pattern.SetSrc().children.size() != 1) {
        return false;
      }
      const int dr = pn.pattern.SetDest().RegNo();
      const int d_nw =
          std::max(1, StackSlotHardRegNregs(dr, pn.pattern.SetDest().mode, gp64, fp64));
      if (dr >= reg + r_nw || reg >= dr + d_nw) {
        return false;
      }
      const RtlExpr& addr = pn.pattern.SetSrc().children[0];
      int addr_base = -1;
      if (addr.IsHardReg() && (addr.RegNo() == 29 || addr.RegNo() == 30)) {
        addr_base = addr.RegNo();
      } else if (addr.op == RtlOp::kPlus && addr.children.size() == 2 &&
                 addr.children[0].IsHardReg() &&
                 (addr.children[0].RegNo() == 29 || addr.children[0].RegNo() == 30) &&
                 addr.children[1].IsConstInt()) {
        addr_base = addr.children[0].RegNo();
      }
      // A `$fp`-eliminated frame never reloads `$fp` (`30`) from `[$fp+off]`.
      return addr_base >= 0 && addr_base != dr;
    };
    auto expr_overlaps_hard_reg_span = [&](const RtlExpr& expr, int reg, int r_nw) -> bool {
      bool hit = false;
      expr.Visit([&](const RtlExpr& n) {
        if (hit || !n.IsHardReg() || n.IsArgPointerReg()) {
          return;
        }
        const int nr = n.RegNo();
        const int n_nw = std::max(1, StackSlotHardRegNregs(nr, n.mode, gp64, fp64));
        if (nr < reg + r_nw && reg < nr + n_nw) {
          hit = true;
        }
      });
      return hit;
    };
    absl::btree_map<int, int> read_reg_spans;
    auto collect_reads = [&](const RtlExpr& expr) {
      expr.Visit([&](const RtlExpr& n) {
        if (n.IsHardReg() && !n.IsArgPointerReg()) {
          const int r = n.RegNo();
          if ((r >= 2 && r <= 25) || r == 30 || (r >= 32 && r <= 63)) {
            const int nw = std::max(1, StackSlotHardRegNregs(r, n.mode, gp64, fp64));
            int& span = read_reg_spans[r];
            span = std::max(span, nw);
          }
        }
      });
    };
    collect_reads(slot_pat.pattern.SetSrc());
    if (slot_pat.pattern.SetDest().IsMem() && !slot_pat.pattern.SetDest().children.empty()) {
      collect_reads(slot_pat.pattern.SetDest().children[0]);
    }
    auto pat_has_call = [](const RtlExpr& expr) -> bool {
      bool found = false;
      expr.Visit([&](const RtlExpr& n) {
        if (n.op == RtlOp::kCall) found = true;
      });
      return found;
    };
    std::optional<size_t> max_reload_pos;
    for (const auto& [r, r_nw] : read_reg_spans) {
      for (size_t j = orig_slot_insert_pos; j-- > 0;) {
        auto jp = ParsePatternAndNotes(new_insns[j]);
        if (!jp.ok() || pat_has_call(jp->pattern) || IsCondJumpExpr(jp->pattern) ||
            IsSimpleUncondJumpExpr(jp->pattern)) {
          break;
        }
        if (is_stack_input_reload_into(*jp, r, r_nw)) {
          max_reload_pos = max_reload_pos.has_value() ? std::max(*max_reload_pos, j) : j;
          break;
        }
        if (expr_overlaps_hard_reg_span(jp->pattern, r, r_nw)) {
          break;
        }
      }
    }
    if (max_reload_pos.has_value() && *max_reload_pos + 1 < slot_insert_pos) {
      const size_t cand_pos = *max_reload_pos + 1;
      if (CanBackwardSimpleDelayScanPickSlotAt(new_insns, cand_pos, orig_slot_insert_pos, slot_pat,
                                               head_pat, delay_opts,
                                               /*allow_update_reg_dead_notes=*/false)) {
        slot_insert_pos = cand_pos;
      }
    }
  }
  return slot_insert_pos;
}

// Mirrors `reorg.c:2602-2646, 2704-2705, 3375-3377`: pin an unpacked `REG_UNUSED`
// delay-slot def (hard reg or `SUBREG`, full `DI`/`DF` span excluded from
// `basic_block_live_at_start[b]`) before `first_active` so `update_block`'s
// `(use (insn slot))` clears it in Loop 1 instead of marking it live in Loop 2.
std::optional<size_t> FindPreFirstActiveUnusedSlotPos(
    const RtlControlFlowGraph& out, size_t b, const std::vector<std::string>& new_insns,
    size_t slot_insert_pos, const RtlPatternAndNotes& slot_pat, const RtlExpr& head_pat,
    const MipsDelaySlotOptions& delay_opts, bool gp64, bool fp64) {
  if (b == 0 || !slot_pat.pattern.IsSet()) return std::nullopt;
  const RtlExpr& dst = slot_pat.pattern.SetDest();
  const int dst_r = (dst.IsHardReg() && !dst.IsArgPointerReg())
                        ? dst.RegNo()
                        : ((dst.IsSubreg() && dst.children.size() == 1 &&
                            dst.children[0].IsHardReg() && !dst.children[0].IsArgPointerReg())
                               ? dst.children[0].RegNo() + static_cast<int>(dst.int_val)
                               : -1);
  if (dst_r <= 0) return std::nullopt;
  const auto live_it = out.sideband.basic_block_live_at_start.find(static_cast<int>(b));
  if (live_it == out.sideband.basic_block_live_at_start.end()) return std::nullopt;
  for (int r = dst_r, end = dst_r + MipsHardRegNregs(dst_r, dst.mode, gp64, fp64); r < end; ++r) {
    if (live_it->second.contains(r) ||
        std::none_of(slot_pat.reg_notes.begin(), slot_pat.reg_notes.end(),
                     [&](const RtlRegNote& n) {
                       return n.kind == RtlMachineMode::kRegUnused && n.datum.IsHardReg() &&
                              !n.datum.IsArgPointerReg() && r >= n.datum.RegNo() &&
                              r < n.datum.RegNo() +
                                      MipsHardRegNregs(n.datum.RegNo(), n.datum.mode, gp64, fp64);
                     })) {
      return std::nullopt;
    }
  }
  size_t first_active = 0;
  for (; first_active < slot_insert_pos; ++first_active) {
    auto pn = ParsePatternAndNotes(new_insns[first_active]);
    if (!pn.ok() || (pn->pattern.op != RtlOp::kNote && pn->pattern.op != RtlOp::kUse &&
                     pn->pattern.op != RtlOp::kClobber)) {
      break;
    }
  }
  return (first_active < slot_insert_pos &&
          CanBackwardSimpleDelayScanPickSlotAt(new_insns, first_active, new_insns.size(), slot_pat,
                                               head_pat, delay_opts))
             ? std::optional<size_t>(first_active)
             : std::nullopt;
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
                                       const sched_model::MachineModel& mm, bool gp64, bool fp64,
                                       bool* out_pin_before_first_active = nullptr) {
  const bool runs_sched2 = flags.RunsSched2();
  size_t slot_insert_pos = new_insns.size();
  while (slot_insert_pos > 0) {
    auto prev_parsed = ParsePatternAndNotes(new_insns[slot_insert_pos - 1]);
    if (prev_parsed.ok() &&
        ((prev_parsed->pattern.op == RtlOp::kUse && !IsDeadMemCombineUseAnchor(*prev_parsed)) ||
         prev_parsed->pattern.op == RtlOp::kClobber)) {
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

  // `reorg.c:2602-2646, 2704-2705`: applies to ANY delay-slot bearer
  // (conditional/unconditional/tablejump or call).
  if ((head_sub.op == RtlOp::kJumpInsn || head_sub.op == RtlOp::kCallInsn) && slot_insert_pos > 0 &&
      !ExprHasMem(slot_pat.pattern) &&
      !PatternsConflictWithDelayBearer(slot_pat.pattern, head_pat.pattern)) {
    if (auto pin_pos = FindPreFirstActiveUnusedSlotPos(out, b, new_insns, slot_insert_pos, slot_pat,
                                                       head_pat.pattern, delay_opts, gp64, fp64);
        pin_pos.has_value()) {
      if (out_pin_before_first_active != nullptr) *out_pin_before_first_active = true;
      return *pin_pos;
    }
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
    return ComputeO1CallDelaySlotUnpackPos(new_insns, slot_insert_pos, slot_pat, head_pat.pattern,
                                           delay_opts, gp64, fp64);
  }
  return slot_insert_pos;
}

struct UnpackedDelaySlotSite {
  size_t block_idx = 0;
  size_t slot_idx = 0;
  size_t head_idx = 0;
  size_t orig_block_size = 0;
  bool head_is_call = false;
  bool pin_before_first_active = false;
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
    if (e.IsHardReg() && e.mode == RtlMachineMode::kSi) {
      const int r = e.RegNo();
      if (r < 2 || r > 25) {
        return false;
      }
      *out_reg = r;
      return true;
    }
    if (e.op == RtlOp::kSubreg && e.mode == RtlMachineMode::kSi && e.children.size() == 1 &&
        e.children[0].IsHardReg() && e.children[0].mode == RtlMachineMode::kDi &&
        (e.int_val == 0 || e.int_val == 1)) {
      const int base = e.children[0].RegNo();
      if (base >= 2 && base <= 24 && (base % 2) == 0) {
        *out_reg = base + static_cast<int>(e.int_val);
        return true;
      }
    }
    return false;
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
                                const sched_model::PostReloadStackBounds& stack_bounds,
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
  if (!stack_bounds.caller_save_slot_offsets.contains(off)) {
    return -1;
  }
  const int cs_r = kpat.SetDest().RegNo();
  return (cs_r > 0 && cs_r < kMipsFirstPseudoRegister && mm.CallUsed(cs_r)) ? cs_r : -1;
}

std::vector<sched_model::Insn> MakeCallerSaveAdjacentPreimage(
    const std::vector<sched_model::Insn>& seq, const sched_model::PostReloadBodyBounds& bounds,
    const sched_model::PostReloadStackBounds& stack_bounds, const sched_model::MachineModel& mm) {
  std::vector<sched_model::Insn> out = seq;
  const int len = static_cast<int>(out.size());
  for (int i = bounds.prologue_end; i < bounds.epilogue_begin && i < len; ++i) {
    const int cs_r = ExtractCallerSaveRestoreReg(out[static_cast<size_t>(i)], stack_bounds, mm);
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
                                           const sched_model::PostReloadStackBounds& stack_bounds,
                                           const sched_model::RegFacts& facts_s2,
                                           const sched_model::MachineModel& mm,
                                           const absl::btree_set<int>& live_at_end_s2) {
  if (stack_bounds.caller_save_slot_offsets.empty() ||
      sched_block[static_cast<size_t>(slot_s)].kind != sched_model::Insn::Kind::kInsn) {
    return -1;
  }
  for (int k = slot_s - 1; k >= bounds.prologue_end; --k) {
    const sched_model::Insn& ki = sched_block[static_cast<size_t>(k)];
    if (ki.kind == sched_model::Insn::Kind::kCall || ki.kind == sched_model::Insn::Kind::kJump) {
      break;
    }
    const int cs_r = ExtractCallerSaveRestoreReg(ki, stack_bounds, mm);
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
      const bool hoist_all_ok = CheckSched2ReplaysSeq(
          MakeCallerSaveAdjacentPreimage(sched_block, bounds, stack_bounds, mm), sched_block,
          facts_s2, mm, live_at_end_s2);
      if (!sink_ok && !hoist_all_ok) {
        return k;
      }
      break;
    }
  }
  return -1;
}

// Mirrors `caller-save.c:498-504` (`save_call_clobbered_regs` end-of-block
// restores emitted immediately before a trailing `JUMP_INSN`) +
// `reorg.c:2901-2955` (`fill_simple_delay_slots`):
// if post-call `slot_s` is a non-restore `kInsn` that does not read any
// end-of-block caller-save restore and does not feed `sched_block[epilogue_begin]`
// (`kJump`), and sits after one or more end-of-block caller-save restores whose
// earliest index is `first_eob_cs`, return `first_eob_cs` iff rotating `slot_s`
// ahead of `first_eob_cs` fails to replay `sched_block` under `kSched2` (proving
// `reorg`, not `sched2`, moved `slot_s` past the end-of-block restores).
int FindEndOfBlockCallerSaveRestoreRequiringHoist(
    const std::vector<sched_model::Insn>& sched_block, int slot_s,
    const sched_model::PostReloadBodyBounds& bounds,
    const sched_model::PostReloadStackBounds& stack_bounds, const sched_model::RegFacts& facts_s2,
    const sched_model::MachineModel& mm, const absl::btree_set<int>& live_at_end_s2) {
  const int n = static_cast<int>(sched_block.size());
  const int jump_s = bounds.epilogue_begin - 1;
  if (stack_bounds.caller_save_slot_offsets.empty() || jump_s <= slot_s || jump_s >= n ||
      sched_block[static_cast<size_t>(jump_s)].kind != sched_model::Insn::Kind::kJump ||
      sched_block[static_cast<size_t>(slot_s)].kind != sched_model::Insn::Kind::kInsn) {
    return -1;
  }
  if (ExtractCallerSaveRestoreReg(sched_block[static_cast<size_t>(slot_s)], stack_bounds, mm) >=
      0) {
    return -1;
  }
  auto pat_overlaps_hard_reg = [&](const RtlExpr& pat, int r, RtlMachineMode mode) {
    const int r_end = r + std::max(1, mm.HardRegNRegs(r, mode));
    bool hit = false;
    pat.Visit([&](const RtlExpr& e) {
      if (!hit && e.IsHardReg()) {
        const int er = e.RegNo();
        if (er < r_end && r < er + std::max(1, mm.HardRegNRegs(er, e.mode))) hit = true;
      }
    });
    return hit;
  };
  // Do not hoist a reload that feeds the trailing `JUMP_INSN` itself.
  const RtlExpr& slot_pat = sched_block[static_cast<size_t>(slot_s)].pn.pattern;
  if (slot_pat.IsSet() && slot_pat.SetDest().IsHardReg() &&
      pat_overlaps_hard_reg(sched_block[static_cast<size_t>(jump_s)].pn.pattern,
                            slot_pat.SetDest().RegNo(), slot_pat.SetDest().mode)) {
    return -1;
  }
  int first_eob_cs = -1;
  for (int k = slot_s - 1; k >= bounds.prologue_end; --k) {
    const sched_model::Insn& ki = sched_block[static_cast<size_t>(k)];
    if (ki.kind == sched_model::Insn::Kind::kCall || ki.kind == sched_model::Insn::Kind::kJump) {
      break;
    }
    const int cs_r = ExtractCallerSaveRestoreReg(ki, stack_bounds, mm);
    if (cs_r < 0) continue;
    const RtlMachineMode cs_mode = ki.pn.pattern.SetDest().mode;
    bool touched_in_block = false;
    for (int m = k + 1; m < jump_s; ++m) {
      if (pat_overlaps_hard_reg(sched_block[static_cast<size_t>(m)].pn.pattern, cs_r, cs_mode)) {
        touched_in_block = true;
        break;
      }
    }
    if (!touched_in_block) first_eob_cs = k;
  }
  if (first_eob_cs < 0) {
    return -1;
  }
  if (!CheckSched2ReplaysSeq(MakeRotatedSchedSeq(sched_block, first_eob_cs, slot_s, slot_s + 1),
                             sched_block, facts_s2, mm, live_at_end_s2)) {
    return first_eob_cs;
  }
  return -1;
}

// Mirrors `reload1.c:2928-2934` (`eliminate_regs` `case SUBREG`),
// `sched.c:2385-2429` (`rank_for_schedule`), and `reorg.c:2800`: when two
// synthetic `(use (mem:M [stack_base+off]))` markers `u1 < u2 < slot_s` have
// inverted preceding wide spill stores `st2 < st1` where `st2` reads the hard
// reg set by a constant-init delay-slot `slot_s` (with no intervening call or
// read/write touching `[slot_r, slot_r + slot_nr)` in `(st2, slot_s)`),
// leaving `slot_s` after `u1` prevents `sched2` from scheduling `u2` before
// `u1` in reverse without inverting `u2` ahead of `u1` in `.09.greg`. Require
// hoisting `slot_s` to `<= u1`.
int FindInvertedSpillStoreSubregUseSlotHoist(const std::vector<sched_model::Insn>& sched_block,
                                             int slot_s,
                                             const sched_model::PostReloadBodyBounds& bounds,
                                             int stack_base, const sched_model::MachineModel& mm) {
  if (slot_s <= bounds.prologue_end || slot_s >= bounds.epilogue_begin) return -1;
  const sched_model::Insn& si = sched_block[static_cast<size_t>(slot_s)];
  if (si.kind != sched_model::Insn::Kind::kInsn || !si.pn.pattern.IsSet() ||
      !si.pn.pattern.SetDest().IsHardReg() || si.pn.pattern.SetDest().flags.integrated ||
      si.pn.pattern.SetDest().flags.volatil || !si.pn.pattern.SetSrc().IsConstInt()) {
    return -1;
  }
  const int slot_r = si.pn.pattern.SetDest().RegNo();
  const int slot_nr = std::max(1, mm.HardRegNRegs(slot_r, si.pn.pattern.SetDest().mode));
  auto sp_mem = [&](const RtlExpr& m, int64_t* off, int64_t* sz) -> bool {
    if (!m.IsMem() || m.flags.volatil || m.children.size() != 1) return false;
    const std::optional<int64_t> o = ExtractStackBaseOffset(m.children[0], stack_base);
    const int64_t s = StackSlotModeByteSize(m.mode);
    if (!o.has_value() || s <= 0) return false;
    *off = *o;
    *sz = s;
    return true;
  };
  auto expr_touches_slot_span = [&](const RtlExpr& root) -> bool {
    auto walk = [&](const auto& self, const RtlExpr& e) -> bool {
      if (e.IsSubreg() && !e.children.empty() && e.children[0].IsHardReg()) {
        const int r = e.children[0].RegNo() + static_cast<int>(e.int_val);
        const int nr = std::max(1, mm.HardRegNRegs(r, e.mode));
        return r < slot_r + slot_nr && slot_r < r + nr;
      }
      if (e.IsHardReg()) {
        const int r = e.RegNo();
        const int nr = std::max(1, mm.HardRegNRegs(r, e.mode));
        return r < slot_r + slot_nr && slot_r < r + nr;
      }
      return std::any_of(e.children.begin(), e.children.end(),
                         [&](const RtlExpr& ch) { return self(self, ch); });
    };
    return walk(walk, root);
  };
  struct UseRec {
    int use_idx = -1, st = -1;
    bool st_reads_slot = false;
  };
  std::vector<UseRec> uses;
  for (int k = bounds.prologue_end; k < slot_s; ++k) {
    const sched_model::Insn& ki = sched_block[static_cast<size_t>(k)];
    if (ki.kind == sched_model::Insn::Kind::kCall) {
      uses.clear();
      continue;
    }
    int64_t uoff = 0, usz = 0;
    if (ki.kind != sched_model::Insn::Kind::kInsn || ki.pn.pattern.op != RtlOp::kUse ||
        ki.pn.pattern.children.size() != 1 || !ki.pn.reg_notes.empty() ||
        !sp_mem(ki.pn.pattern.children[0], &uoff, &usz)) {
      continue;
    }
    UseRec rec{.use_idx = k};
    for (int s = k - 1; s >= bounds.prologue_end; --s) {
      const sched_model::Insn& si_prev = sched_block[static_cast<size_t>(s)];
      if (si_prev.kind == sched_model::Insn::Kind::kCall) break;
      const RtlExpr& p = si_prev.pn.pattern;
      int64_t so = 0, ss = 0;
      if (p.IsSet() && sp_mem(p.SetDest(), &so, &ss) && so == uoff && ss == usz) {
        rec.st = s;
        if (p.SetSrc().IsHardReg()) {
          const int sr = p.SetSrc().RegNo();
          const int snr = std::max(1, mm.HardRegNRegs(sr, p.SetSrc().mode));
          rec.st_reads_slot = (sr < slot_r + slot_nr && slot_r < sr + snr);
        }
        break;
      }
    }
    if (rec.st >= 0) uses.push_back(rec);
  }
  for (size_t a = 0; a < uses.size(); ++a) {
    for (size_t b = a + 1; b < uses.size(); ++b) {
      if (uses[b].st >= uses[a].st || !uses[b].st_reads_slot || uses[a].use_idx >= slot_s) {
        continue;
      }
      bool blocked = false;
      for (int m = uses[b].st + 1; m < slot_s; ++m) {
        const sched_model::Insn& mi = sched_block[static_cast<size_t>(m)];
        if (mi.kind == sched_model::Insn::Kind::kCall || expr_touches_slot_span(mi.pn.pattern)) {
          blocked = true;
          break;
        }
      }
      if (!blocked) {
        return uses[a].use_idx;
      }
    }
  }
  return -1;
}

struct ReorgDeadTransfer {
  size_t slot_note_idx = 0;
  int target_sched_idx = -1;
  size_t target_blk_idx = 0;
  RtlRegNote note;
  bool target_to_slot = false;
};

// Mirrors `rtlanal.c:670-721, 780-821` (`reg_overlap_mentioned_p` /
// `refers_to_regno_p`) for hard-register span `[regno, regno + nregs)`.
bool ExprMentionsHardRegSpan(const RtlExpr& expr, int regno, int nregs,
                             const sched_model::MachineModel& mm) {
  if (expr.op == RtlOp::kClobber) {
    return false;
  }
  if (expr.op == RtlOp::kSubreg && !expr.children.empty() && expr.children[0].IsHardReg() &&
      !expr.children[0].IsArgPointerReg()) {
    const int base_r = expr.children[0].RegNo();
    const int base_nr = std::max(1, mm.HardRegNRegs(base_r, expr.children[0].mode));
    const int sub_r = (base_nr > 1) ? (base_r + static_cast<int>(expr.int_val)) : base_r;
    const int sub_nr = std::max(1, mm.HardRegNRegs(sub_r, expr.mode));
    return sub_r < regno + nregs && regno < sub_r + sub_nr;
  }
  if (expr.IsHardReg() && !expr.IsArgPointerReg()) {
    const int r = expr.RegNo();
    const int r_nr = std::max(1, mm.HardRegNRegs(r, expr.mode));
    return r < regno + nregs && regno < r + r_nr;
  }
  for (const RtlExpr& ch : expr.children) {
    if (ExprMentionsHardRegSpan(ch, regno, nregs, mm)) {
      return true;
    }
  }
  return false;
}

// Returns true iff `body` references any hard register overlapping
// `[regno, regno + nregs)`, mirroring `rtlanal.c:332-383` (`reg_referenced_p`)
// / `reorg.c:2298` (excluding `CLOBBER` and pure full-reg `SET_DEST` writes).
bool PatternOverlapsHardRegSpan(const RtlExpr& body, int regno, int nregs,
                                const sched_model::MachineModel& mm) {
  if (body.op == RtlOp::kClobber) {
    return false;
  }
  if (body.IsSet() && body.children.size() == 2) {
    if (ExprMentionsHardRegSpan(body.SetSrc(), regno, nregs, mm)) {
      return true;
    }
    const RtlExpr& dst = body.SetDest();
    if (dst.op == RtlOp::kCc0 || dst.op == RtlOp::kPc || dst.IsReg()) {
      return false;
    }
    if (dst.op == RtlOp::kSubreg && !dst.children.empty() && dst.children[0].IsReg()) {
      if (dst.children[0].IsHardReg() && !dst.children[0].IsArgPointerReg()) {
        const int base_r = dst.children[0].RegNo();
        if (std::max(1, mm.HardRegNRegs(base_r, dst.children[0].mode)) ==
            std::max(1, mm.HardRegNRegs(base_r, dst.mode))) {
          return false;
        }
      }
    }
    return ExprMentionsHardRegSpan(dst, regno, nregs, mm);
  }
  if (body.op == RtlOp::kParallel || body.op == RtlOp::kUnspec ||
      body.op == RtlOp::kUnspecVolatile) {
    for (const RtlExpr& ch : body.children) {
      if (PatternOverlapsHardRegSpan(ch, regno, nregs, mm)) {
        return true;
      }
    }
    return false;
  }
  if (body.op == RtlOp::kCall || body.op == RtlOp::kUse || body.op == RtlOp::kAsmOperands) {
    return ExprMentionsHardRegSpan(body, regno, nregs, mm);
  }
  return false;
}

// Inverse / forward mirror of `reorg.c:2283-2306` (`update_reg_dead_notes`):
// - When moving `slot_pn` earlier (`cand_s < slot_s`), restores each
//   `REG_DEAD r` from `slot_pn` onto the last intervening pure reader `p` in
//   `[cand_s .. slot_s - 1]`.
// - Symmetrically, when moving `slot_pn` later (`cand_s > slot_s`, e.g. back
//   past a condition-chain compare), transfers each `REG_DEAD r` on an
//   intervening insn `k` in `[slot_s + 1 .. cand_s]` whose register span is
//   read (and never overwritten across `[slot_s .. cand_s]`) by `slot_pn`
//   from `k` onto `slot_pn`.
void BuildReorgDeadTransfersForCandidate(
    const sched_model::ParsedSchedRegion& region, const UnpackedDelaySlotSite& site, int slot_s,
    int cand_s, const RtlPatternAndNotes& slot_pn, const sched_model::MachineModel& mm,
    std::vector<sched_model::Insn>* trial_base, RtlPatternAndNotes* trial_slot_pn,
    std::vector<std::string>* trial_without_slot, std::vector<ReorgDeadTransfer>* trial_transfers) {
  if (cand_s == slot_s) {
    return;
  }
  if (cand_s > slot_s) {
    const bool gp64 = mm.Target64Bit();
    const bool fp64 = mm.TargetFloat64();
    auto insn_defines_span = [&](const RtlExpr& pat, int dead_r, int dead_nregs) {
      MipsHardRegSet defs;
      MipsHardRegSet uses;
      CollectHardRegDefsAndUses(pat, gp64, fp64, &defs, &uses);
      for (int r = dead_r; r < dead_r + dead_nregs && r < kMipsFirstPseudoRegister; ++r) {
        if (defs.Test(r)) return true;
      }
      return false;
    };
    absl::btree_map<int, absl::btree_set<size_t>> erased_by_sched;
    for (int k = slot_s + 1; k <= cand_s; ++k) {
      const sched_model::Insn& k_insn = region.sched_block[static_cast<size_t>(k)];
      if (k_insn.kind != sched_model::Insn::Kind::kInsn || k_insn.pn.pattern.op == RtlOp::kUse ||
          k_insn.pn.pattern.op == RtlOp::kClobber || k_insn.pn.pattern.op == RtlOp::kNote) {
        continue;
      }
      for (size_t ni = 0; ni < k_insn.pn.reg_notes.size(); ++ni) {
        const RtlRegNote& note = k_insn.pn.reg_notes[ni];
        if (note.kind != RtlMachineMode::kRegDead || !note.datum.IsHardReg() ||
            note.datum.IsArgPointerReg()) {
          continue;
        }
        const int dead_r = note.datum.RegNo();
        if (dead_r < 0 || dead_r >= kMipsFirstPseudoRegister) {
          continue;
        }
        const int dead_nregs = std::max(1, mm.HardRegNRegs(dead_r, note.datum.mode));
        if (!PatternOverlapsHardRegSpan(slot_pn.pattern, dead_r, dead_nregs, mm) ||
            insn_defines_span(slot_pn.pattern, dead_r, dead_nregs)) {
          continue;
        }
        bool overwritten_in_span = false;
        for (int m = slot_s + 1; m <= cand_s; ++m) {
          if (insn_defines_span(region.sched_block[static_cast<size_t>(m)].pn.pattern, dead_r,
                                dead_nregs)) {
            overwritten_in_span = true;
            break;
          }
        }
        if (overwritten_in_span) continue;
        const bool already_on_slot = std::any_of(
            trial_slot_pn->reg_notes.begin(), trial_slot_pn->reg_notes.end(),
            [&](const RtlRegNote& existing) {
              return existing.kind == RtlMachineMode::kRegDead && existing.datum == note.datum;
            });
        if (already_on_slot) continue;
        trial_transfers->push_back(ReorgDeadTransfer{
            .slot_note_idx = ni,
            .target_sched_idx = k,
            .target_blk_idx = region.sched_orig_indices[static_cast<size_t>(k)],
            .note = note,
            .target_to_slot = true,
        });
        erased_by_sched[k].insert(ni);
        trial_slot_pn->reg_notes.push_back(note);
        (*trial_base)[static_cast<size_t>(slot_s)].pn.reg_notes.push_back(note);
      }
    }
    for (const auto& [ts, erased_set] : erased_by_sched) {
      auto& dst_notes = (*trial_base)[static_cast<size_t>(ts)].pn.reg_notes;
      std::vector<RtlRegNote> kept;
      kept.reserve(dst_notes.size());
      for (size_t ni = 0; ni < dst_notes.size(); ++ni) {
        if (!erased_set.contains(ni)) kept.push_back(std::move(dst_notes[ni]));
      }
      dst_notes = std::move(kept);
      const size_t orig_idx = region.sched_orig_indices[static_cast<size_t>(ts)];
      const size_t ws_idx = (orig_idx < site.slot_idx) ? orig_idx : (orig_idx - 1);
      if (ws_idx < trial_without_slot->size()) {
        (*trial_without_slot)[ws_idx] = FormatGccPrintRtlPatternAndNotes(
            (*trial_base)[static_cast<size_t>(ts)].pn.pattern,
            (*trial_base)[static_cast<size_t>(ts)].pn.reg_notes,
            (*trial_base)[static_cast<size_t>(ts)].pn.bracketed_notes, /*call_fusage=*/{});
      }
    }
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
    const int dead_nregs = std::max(1, mm.HardRegNRegs(dead_r, note.datum.mode));
    int last_reader_s = -1;
    for (int k = cand_s; k < slot_s; ++k) {
      const sched_model::Insn& k_insn = region.sched_block[static_cast<size_t>(k)];
      if (k_insn.kind != sched_model::Insn::Kind::kInsn || k_insn.pn.pattern.op == RtlOp::kUse ||
          k_insn.pn.pattern.op == RtlOp::kClobber || k_insn.pn.pattern.op == RtlOp::kNote) {
        continue;
      }
      if (PatternOverlapsHardRegSpan(k_insn.pn.pattern, dead_r, dead_nregs, mm)) {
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
    absl::btree_set<size_t> erased_slot_ni;
    std::vector<RtlRegNote> added_to_slot;
    absl::btree_map<size_t, std::vector<RtlRegNote>> added_by_blk;
    absl::btree_map<size_t, absl::btree_set<size_t>> erased_by_blk;
    for (const ReorgDeadTransfer& tr : chosen_transfers) {
      if (tr.target_to_slot) {
        erased_by_blk[tr.target_blk_idx].insert(tr.slot_note_idx);
        added_to_slot.push_back(tr.note);
      } else {
        erased_slot_ni.insert(tr.slot_note_idx);
        added_by_blk[tr.target_blk_idx].push_back(tr.note);
      }
    }
    if (auto parsed_slot = ParsePatternAndNotes(blk->instructions[site.slot_idx]);
        parsed_slot.ok()) {
      std::vector<RtlRegNote> kept;
      kept.reserve(parsed_slot->reg_notes.size() + added_to_slot.size());
      for (size_t ni = 0; ni < parsed_slot->reg_notes.size(); ++ni) {
        if (!erased_slot_ni.contains(ni)) {
          kept.push_back(std::move(parsed_slot->reg_notes[ni]));
        }
      }
      kept.insert(kept.end(), added_to_slot.begin(), added_to_slot.end());
      parsed_slot->reg_notes = std::move(kept);
      blk->instructions[site.slot_idx] = FormatGccPrintRtlPatternAndNotes(
          parsed_slot->pattern, parsed_slot->reg_notes, parsed_slot->bracketed_notes,
          /*call_fusage=*/{});
    }
    for (const auto& [target_blk_idx, erased_set] : erased_by_blk) {
      if (target_blk_idx >= blk->instructions.size()) {
        continue;
      }
      if (auto parsed_target = ParsePatternAndNotes(blk->instructions[target_blk_idx]);
          parsed_target.ok()) {
        std::vector<RtlRegNote> kept;
        kept.reserve(parsed_target->reg_notes.size());
        for (size_t ni = 0; ni < parsed_target->reg_notes.size(); ++ni) {
          if (!erased_set.contains(ni)) {
            kept.push_back(std::move(parsed_target->reg_notes[ni]));
          }
        }
        parsed_target->reg_notes = std::move(kept);
        blk->instructions[target_blk_idx] = FormatGccPrintRtlPatternAndNotes(
            parsed_target->pattern, parsed_target->reg_notes, parsed_target->bracketed_notes,
            /*call_fusage=*/{});
      }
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

bool IsZeroFrameLeafReturnInternalPattern(const RtlExpr& pat) {
  return pat.op == RtlOp::kParallel && pat.children.size() == 2 &&
         pat.children[0].op == RtlOp::kReturn && pat.children[1].op == RtlOp::kUse &&
         pat.children[1].children.size() == 1 && pat.children[1].children[0].IsHardReg() &&
         pat.children[1].children[0].RegNo() == 31;
}

// Mirrors `optabs.c:2487-2523`, `final.c:1548-1550`, and `sched.c:2373-2704`:
// evaluates `kSched2` achievability while allowing invisible `(clobber (reg:DI))
// (REG_LIBCALL)` and `(clobber/use (mem ...))` markers (which `RealignNoConflictClobbersForSched2`
// aligns immediately afterward) to move into their `sched2`-achievable slots so
// delay-slot positioning and clobber alignment do not mutually deadlock.
std::vector<sched_model::Insn> BuildPermutedSchedSeq(absl::Span<const sched_model::Insn> base,
                                                     absl::Span<const int> perm) {
  std::vector<sched_model::Insn> out;
  out.reserve(perm.size());
  for (size_t pos = 0; pos < perm.size(); ++pos) {
    sched_model::Insn insn = base[static_cast<size_t>(perm[pos])];
    insn.luid = static_cast<int>(pos);
    out.push_back(std::move(insn));
  }
  return out;
}

std::vector<int> BuildMoveSlotPerm(int n, int slot_s, int cand_s) {
  std::vector<int> perm;
  perm.reserve(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    if (i != slot_s) perm.push_back(i);
  }
  perm.insert(perm.begin() + cand_s, slot_s);
  return perm;
}

size_t ComputeDelaySlotCandBlkPos(const sched_model::ParsedSchedRegion& region, int slot_s,
                                  int head_s, int cand_s, size_t orig_head_blk) {
  if (cand_s < slot_s) return region.sched_orig_indices[static_cast<size_t>(cand_s)];
  if (cand_s < head_s - 1) return region.sched_orig_indices[static_cast<size_t>(cand_s + 1)] - 1;
  return orig_head_blk;
}

enum class Sched2AchieveKind {
  kUnachievable = 0,
  kDirect = 1,
  kViaInvisibleClobberAlign = 2,
};

Sched2AchieveKind CheckSched2AchievableWithInvisibleClobberFallback(
    absl::Span<const sched_model::Insn> seq, size_t block_idx,
    const sched_model::RegFacts& facts_s2, const sched_model::MachineModel& mm,
    const absl::btree_set<int>& live_at_end_s2, bool gp64,
    std::vector<sched_model::Insn>* aligned_out = nullptr) {
  if (sched_model::IsSched2AchievableWithCanonicalPrologue(seq, block_idx, facts_s2, mm,
                                                           live_at_end_s2)) {
    return Sched2AchieveKind::kDirect;
  }
  if (gp64 || seq.size() <= 1) return Sched2AchieveKind::kUnachievable;
  std::vector<uint8_t> is_invisible(seq.size(), 0);
  bool any_invisible = false;
  for (size_t s = 0; s < seq.size(); ++s) {
    const RtlPatternAndNotes& pn = seq[s].pn;
    if (pn.pattern.children.size() != 1) continue;
    const RtlExpr& c0 = pn.pattern.children[0];
    const bool is_reg_libcall =
        pn.pattern.op == RtlOp::kClobber && c0.IsHardReg() && c0.mode == RtlMachineMode::kDi &&
        std::any_of(pn.reg_notes.begin(), pn.reg_notes.end(),
                    [](const RtlRegNote& n) { return n.kind == RtlMachineMode::kRegLibcall; });
    const bool is_mem_invis =
        c0.IsMem() &&
        (pn.pattern.op == RtlOp::kClobber ||
         (pn.pattern.op == RtlOp::kUse &&
          (pn.reg_notes.empty() ||
           (pn.reg_notes.size() == 1 && pn.reg_notes[0].kind == RtlMachineMode::kRegDead &&
            pn.reg_notes[0].datum == c0))));
    if (is_reg_libcall || is_mem_invis) {
      is_invisible[s] = 1;
      any_invisible = true;
    }
  }
  if (!any_invisible) return Sched2AchieveKind::kUnachievable;
  const std::optional<std::vector<int>> perm =
      sched_model::detail::AlignInvisibleNoConflictClobbersForSched2(seq, is_invisible, facts_s2,
                                                                     mm, live_at_end_s2);
  if (!perm.has_value() || perm->size() != seq.size()) return Sched2AchieveKind::kUnachievable;
  if (aligned_out != nullptr) *aligned_out = BuildPermutedSchedSeq(seq, *perm);
  return Sched2AchieveKind::kViaInvisibleClobberAlign;
}

absl::btree_set<int> CollectBlockLiveAtEnd(const RtlControlFlowGraph& cfg,
                                           const RtlBasicBlock& blk) {
  absl::btree_set<int> live;
  for (size_t succ : blk.successors) {
    if (const auto it = cfg.sideband.basic_block_live_at_start.find(static_cast<int>(succ));
        it != cfg.sideband.basic_block_live_at_start.end()) {
      live.insert(it->second.begin(), it->second.end());
    }
  }
  return live;
}

int ComputeDelaySlotSearchBegin(absl::Span<const sched_model::Insn> sched_block,
                                const sched_model::PostReloadBodyBounds& bounds, size_t block_idx,
                                bool runs_sched2, const sched_model::MachineModel& mm) {
  int search_begin = bounds.prologue_end;
  if (runs_sched2 && block_idx == 0) {
    const auto plan = sched_model::AnalyzeBlock0ProloguePlan(sched_block, bounds, mm);
    while (search_begin > 0 && plan.save_or_base_indices.contains(search_begin - 1)) --search_begin;
  }
  return search_begin;
}

MipsDelaySlotOptions MakeDelaySlotOptionsForSite(const CompilationProfile& profile,
                                                 const UnpackedDelaySlotSite& site,
                                                 const RtlExpr& head_pat, bool gp64, bool fp64) {
  const MipsDelaySlotKind kind =
      site.head_is_call
          ? MipsDelaySlotKind::kCall
          : (IsCondJumpExpr(head_pat) ? MipsDelaySlotKind::kBranch : MipsDelaySlotKind::kJump);
  return MakeMipsDelaySlotOptions(profile, kind, MipsDelaySlotAnnulMode::kNormal, gp64, fp64);
}

// Checks whether moving `slot_s` to `cand_s` across block-0 prologue saves
// preserves `PreservesSched2OrderSafety` on the non-prologue body.
bool IsBodyPostReloadSafeCrossingPrologue(
    absl::Span<const sched_model::Insn> trial_base, absl::Span<const int> cand_in_base,
    size_t block_idx, int slot_s, int cand_s, int search_begin,
    const sched_model::PostReloadBodyBounds& bounds,
    const absl::btree_set<int>& excluded_prologue_body_indices,
    const absl::btree_set<int>& live_at_end_s2, const sched_model::RegFacts& facts_s2,
    const sched_model::MachineModel& mm, const sched_model::PostReloadStackBounds& stack_bounds) {
  if (block_idx != 0) {
    return false;
  }
  bool crosses_prologue_save = (cand_s < bounds.prologue_end);
  if (!crosses_prologue_save) {
    const int lo_s = std::min(slot_s, cand_s);
    const int hi_s = std::max(slot_s, cand_s);
    for (int rel : excluded_prologue_body_indices) {
      const int p_s = bounds.prologue_end + rel;
      if (p_s >= lo_s && p_s <= hi_s) {
        crosses_prologue_save = true;
        break;
      }
    }
  }
  if (!crosses_prologue_save) {
    return false;
  }
  const int n = static_cast<int>(trial_base.size());
  absl::btree_set<int> prologue_save_s;
  for (int k = search_begin; k < bounds.prologue_end; ++k) {
    prologue_save_s.insert(k);
  }
  for (int rel : excluded_prologue_body_indices) {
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
  const int np_pro_end = (search_begin < n && old_to_new[static_cast<size_t>(search_begin)] >= 0)
                             ? old_to_new[static_cast<size_t>(search_begin)]
                             : std::min(search_begin, static_cast<int>(non_pro_base.size()));
  int np_epi_begin = static_cast<int>(non_pro_base.size());
  for (int i = bounds.epilogue_begin; i < n; ++i) {
    if (old_to_new[static_cast<size_t>(i)] >= 0) {
      np_epi_begin = old_to_new[static_cast<size_t>(i)];
      break;
    }
  }
  return sched_model::PreservesSched2OrderSafety(
      non_pro_base, non_pro_cand, np_pro_end, np_epi_begin, live_at_end_s2, facts_s2, mm,
      /*allow_pure_reader_reg_dead_transfer=*/false, stack_bounds, {});
}

// Factored Stage 1 delay-slot preimage selector for `RunsSched1() || RunsSched2()`:
// enumerates legal `reorg.c:2901-2955` preimage positions within each basic
// block gated on:
//   (1) exact `reorg.c:2901-2955` backward-scan uniqueness
//       (`CanBackwardSimpleDelayScanPickSlotAt`),
//   (2) post-reload / `Phase::kSched2` DAG order safety,
// ranks them by local `kSched2` achievability and minimal displacement (with zero
// Stage 2 arg-copy prediction and zero Stage 6 `kSched1` lookahead), exposes
// multi-candidate sites as per-block `ChoicePoint`s for `PipelineSolver`, and
// applies the assigned alternative (`0` on the fast path).
bool SelectSchedAchievableDelaySlotPositions(
    RtlControlFlowGraph* cfg, absl::Span<const UnpackedDelaySlotSite> sites,
    const CompilationProfile& profile, const ParsedCompilerFlags& flags,
    const sched_model::MachineModel& mm, bool gp64, bool fp64, const StageAssignments& assignments,
    uint64_t choice_id_prefix, std::vector<ChoicePoint>* out_choices) {
  if (sites.empty()) {
    return false;
  }
  bool moved_any = false;
  const sched_model::RegFacts facts_s2 =
      sched_model::RegFacts::FromCfg(*cfg, profile, sched_model::Phase::kSched2);
  const sched_model::PostReloadStackBounds stack_bounds =
      sched_model::ComputePostReloadStackBounds(*cfg, mm);
  const bool zero_frame_leaf =
      (cfg->sideband.frame_size_bytes == 0 && !cfg->sideband.frame_pointer_needed &&
       cfg->sideband.outgoing_args_size == 0);

  absl::btree_map<size_t, std::vector<UnpackedDelaySlotSite>> sites_by_block;
  for (const UnpackedDelaySlotSite& site : sites) {
    if (site.block_idx < cfg->rpo_blocks.size() && !site.pin_before_first_active) {
      sites_by_block[site.block_idx].push_back(site);
    }
  }

  for (auto& [bidx, blk_sites] : sites_by_block) {
    std::sort(blk_sites.begin(), blk_sites.end(),
              [](const UnpackedDelaySlotSite& a, const UnpackedDelaySlotSite& b) {
                return a.head_idx < b.head_idx;
              });
    RtlBasicBlock& blk = cfg->rpo_blocks[bidx];
    for (size_t site_ord = 0; site_ord < blk_sites.size(); ++site_ord) {
      const UnpackedDelaySlotSite& site = blk_sites[site_ord];
      if (blk.instructions.size() != site.orig_block_size || site.slot_idx >= site.head_idx ||
          site.head_idx >= blk.instructions.size()) {
        continue;
      }
      const sched_model::ParsedSchedRegion region =
          sched_model::ParseBlockForSchedModel(blk, bidx, sched_model::Phase::kSched2);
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
      if (IsCrossJumpedFpConsumerDelaySlot(*cfg, bidx,
                                           region.sched_block[static_cast<size_t>(slot_s)].pn,
                                           site.slot_idx, site.head_idx, mm)) {
        continue;
      }

      const sched_model::PostReloadBodyBounds bounds =
          sched_model::FindPostReloadBodyBounds(region.sched_block, bidx);
      const int search_begin =
          ComputeDelaySlotSearchBegin(region.sched_block, bounds, bidx, flags.RunsSched2(), mm);
      bool head_after_return_uses = (head_s > bounds.epilogue_begin);
      for (int k = bounds.epilogue_begin; head_after_return_uses && k < head_s; ++k) {
        if (region.sched_block[static_cast<size_t>(k)].pn.pattern.op != RtlOp::kUse) {
          head_after_return_uses = false;
        }
      }
      if (slot_s < search_begin || slot_s >= bounds.epilogue_begin ||
          (head_s > bounds.epilogue_begin && !head_after_return_uses) ||
          bounds.epilogue_begin - search_begin <= 1) {
        continue;
      }

      const bool strip_jump2_trailing_return =
          zero_frame_leaf && blk.successors.empty() && !region.sched_block.empty() &&
          region.sched_block.back().pn.reg_notes.empty() &&
          IsZeroFrameLeafReturnInternalPattern(region.sched_block.back().pn.pattern);
      auto sched2_eval_span =
          [strip_jump2_trailing_return](absl::Span<const sched_model::Insn> seq) {
            return (strip_jump2_trailing_return && seq.size() > 1) ? seq.subspan(0, seq.size() - 1)
                                                                   : seq;
          };

      const absl::btree_set<int> live_at_end_s2 = CollectBlockLiveAtEnd(*cfg, blk);
      const absl::btree_set<int> excluded_prologue_body_indices =
          sched_model::FindInterleavedPrologueSaveBodyIndices(region.sched_block, bounds, bidx, mm);

      const Sched2AchieveKind base_s2_kind =
          flags.RunsSched2()
              ? CheckSched2AchievableWithInvisibleClobberFallback(
                    sched2_eval_span(region.sched_block), bidx, facts_s2, mm, live_at_end_s2, gp64)
              : Sched2AchieveKind::kDirect;
      const bool base_s2_direct = (base_s2_kind == Sched2AchieveKind::kDirect);
      const bool base_s2_ach = (base_s2_kind != Sched2AchieveKind::kUnachievable);
      const int cs_restore_s =
          (flags.RunsSched2() && base_s2_ach)
              ? FindCallerSaveRestoreRequiringReadjoin(region.sched_block, slot_s, bounds,
                                                       stack_bounds, facts_s2, mm, live_at_end_s2)
              : -1;
      const bool base_needs_cs_readjoin = (cs_restore_s >= 0);
      const int eob_cs_s =
          (flags.RunsSched2() && !base_needs_cs_readjoin)
              ? FindEndOfBlockCallerSaveRestoreRequiringHoist(
                    region.sched_block, slot_s, bounds, stack_bounds, facts_s2, mm, live_at_end_s2)
              : -1;
      const bool base_needs_eob_cs_hoist = (eob_cs_s >= 0);
      const int stack_base = stack_bounds.frame_pointer_needed ? 30 : 29;
      const int use_hoist_s =
          (flags.RunsSched2() && !base_needs_cs_readjoin && !base_needs_eob_cs_hoist)
              ? FindInvertedSpillStoreSubregUseSlotHoist(region.sched_block, slot_s, bounds,
                                                         stack_base, mm)
              : -1;
      const bool base_needs_use_hoist = (use_hoist_s >= 0);
      const bool base_has_hint =
          base_needs_cs_readjoin || base_needs_eob_cs_hoist || base_needs_use_hoist;

      const uint64_t cid =
          choice_id_prefix | (static_cast<uint64_t>(bidx) << 16) | static_cast<uint64_t>(site_ord);
      const size_t assigned_alt = LookupChoiceAssignment(assignments, cid);

      std::vector<std::string> without_slot_strs = blk.instructions;
      without_slot_strs.erase(without_slot_strs.begin() + static_cast<ptrdiff_t>(site.slot_idx));
      const size_t orig_head_blk = site.head_idx - 1;
      const RtlPatternAndNotes& slot_pn = region.sched_block[static_cast<size_t>(slot_s)].pn;
      const RtlExpr& head_pat = region.sched_block[static_cast<size_t>(head_s)].pn.pattern;
      const bool base_exposes_cross_jump = ExposesCrossJumpableTailBeforeUncondJump(
          *cfg, bidx, head_pat, without_slot_strs, site.slot_idx, orig_head_blk, slot_pn);

      // Fast path when no choices are being exported and base is already clean:
      // skip enumerating alternative placements entirely.
      if (out_choices == nullptr && assigned_alt == 0 && base_s2_direct && !base_has_hint &&
          !base_exposes_cross_jump) {
        continue;
      }

      const MipsDelaySlotOptions delay_opts =
          MakeDelaySlotOptionsForSite(profile, site, head_pat, gp64, fp64);

      bool forbid_immediate_pre_branch_slot = false;
      if (bidx > 0 && slot_s < head_s - 1 && IsCondJumpExpr(head_pat) && slot_pn.pattern.IsSet() &&
          slot_pn.pattern.SetDest().IsReg()) {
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

      struct DelaySlotCandidate {
        int rank_tier = 6;
        int displacement = 0;
        int cand_s = 0;
        int transfer_pass = 0;
        size_t blk_pos = 0;
        std::vector<ReorgDeadTransfer> transfers;
        bool is_base = false;
      };
      std::vector<DelaySlotCandidate> legal_cands;

      int base_tier = 5;
      if (base_exposes_cross_jump) {
        base_tier = 6;
      } else if (base_s2_direct && !base_has_hint) {
        base_tier = 0;
      } else if (base_s2_kind == Sched2AchieveKind::kViaInvisibleClobberAlign && !base_has_hint) {
        base_tier = 3;
      } else if (base_s2_direct) {
        base_tier = 4;
      }
      legal_cands.push_back(DelaySlotCandidate{
          .rank_tier = base_tier,
          .displacement = 0,
          .cand_s = slot_s,
          .transfer_pass = 0,
          .blk_pos = site.slot_idx,
          .transfers = {},
          .is_base = true,
      });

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

      constexpr size_t kMaxSimpleDelaySlotAlternatives = 20;
      const bool fast_count_only =
          (assigned_alt == 0 && base_s2_direct && !base_has_hint && !base_exposes_cross_jump);

      for (int cand_s : candidates) {
        if (fast_count_only && legal_cands.size() >= kMaxSimpleDelaySlotAlternatives) {
          break;
        }
        const size_t cand_blk_pos =
            ComputeDelaySlotCandBlkPos(region, slot_s, head_s, cand_s, orig_head_blk);
        for (int transfer_pass = 0; transfer_pass < 2; ++transfer_pass) {
          if (fast_count_only && legal_cands.size() >= kMaxSimpleDelaySlotAlternatives) {
            break;
          }
          std::vector<sched_model::Insn> trial_base = region.sched_block;
          RtlPatternAndNotes trial_slot_pn = slot_pn;
          std::vector<std::string> trial_without_slot = without_slot_strs;
          std::vector<ReorgDeadTransfer> trial_transfers;
          const bool try_transfer = (transfer_pass == 1);
          if (try_transfer) {
            BuildReorgDeadTransfersForCandidate(region, site, slot_s, cand_s, slot_pn, mm,
                                                &trial_base, &trial_slot_pn, &trial_without_slot,
                                                &trial_transfers);
            if (trial_transfers.empty()) {
              break;
            }
          } else if (!flags.RunsSched2()) {
            BuildReorgDeadTransfersForCandidate(region, site, slot_s, cand_s, slot_pn, mm,
                                                &trial_base, &trial_slot_pn, &trial_without_slot,
                                                &trial_transfers);
            transfer_pass = 1;
          }

          // Gate 1: exact `reorg.c:2901-2955` backward-scan uniqueness.
          const bool allow_dead_overlap = !trial_transfers.empty() || flags.RunsSched2();
          if (!CanBackwardSimpleDelayScanPickSlotAt(trial_without_slot, cand_blk_pos, orig_head_blk,
                                                    trial_slot_pn, head_pat, delay_opts,
                                                    allow_dead_overlap)) {
            continue;
          }
          // Gate 1b (`jump.c:1969-1980, 2371-2534`): reject placements that
          // expose a cross-jumpable tail instruction before a simple
          // unconditional jump (`Im(jump2)` fixed-point invariant).
          if (ExposesCrossJumpableTailBeforeUncondJump(*cfg, bidx, head_pat, trial_without_slot,
                                                       cand_blk_pos, orig_head_blk,
                                                       trial_slot_pn)) {
            continue;
          }

          const std::vector<int> cand_in_base = BuildMoveSlotPerm(n, slot_s, cand_s);

          // Fast path when `base` is already `rank_tier = 0` (`alt = 0`):
          // candidate membership depends strictly on Gate 1 + Gate 2 (never on
          // `kSched2` ranking), so avoid full `IsAchievable(kSched2)` probing
          // until `PipelineSolver` actually backtracks (`assigned_alt > 0`).
          // Keep Gate 2 identical to the `alt > 0` branch: try cheap
          // `PreservesSched2DepOrder` first, falling back to
          // `PreservesSched2OrderSafety` (which exempts `sched.c:1704`
          // post-call artifact and `pending_lists_length > 32` flush-cap edges).
          if (fast_count_only) {
            bool gate2_ok = flags.RunsSched2() &&
                            PreservesSched2DepOrder(trial_base, cand_in_base, facts_s2, mm);
            if (!gate2_ok) {
              gate2_ok = (cand_s >= bounds.prologue_end && slot_s >= bounds.prologue_end) &&
                         sched_model::PreservesSched2OrderSafety(
                             trial_base, cand_in_base, bounds.prologue_end, bounds.epilogue_begin,
                             live_at_end_s2, facts_s2, mm,
                             /*allow_pure_reader_reg_dead_transfer=*/false, stack_bounds,
                             excluded_prologue_body_indices);
            }
            if (gate2_ok) {
              legal_cands.push_back(DelaySlotCandidate{.rank_tier = 1, .is_base = false});
            }
            continue;
          }

          // Gate 2: post-reload / `kSched2` DAG order safety.
          const bool strict_post_reload_safe =
              (cand_s >= bounds.prologue_end && slot_s >= bounds.prologue_end) &&
              sched_model::PreservesSched2OrderSafety(
                  trial_base, cand_in_base, bounds.prologue_end, bounds.epilogue_begin,
                  live_at_end_s2, facts_s2, mm, /*allow_pure_reader_reg_dead_transfer=*/false,
                  stack_bounds, excluded_prologue_body_indices);
          bool safe_or_prologue = strict_post_reload_safe;
          if (!strict_post_reload_safe) {
            if (!flags.RunsSched2() ||
                !PreservesSched2DepOrder(trial_base, cand_in_base, facts_s2, mm)) {
              continue;
            }
            safe_or_prologue = IsBodyPostReloadSafeCrossingPrologue(
                trial_base, cand_in_base, bidx, slot_s, cand_s, search_begin, bounds,
                excluded_prologue_body_indices, live_at_end_s2, facts_s2, mm, stack_bounds);
          }

          const std::vector<sched_model::Insn> cand_sched =
              BuildPermutedSchedSeq(trial_base, cand_in_base);
          const Sched2AchieveKind cand_s2_kind =
              flags.RunsSched2()
                  ? CheckSched2AchievableWithInvisibleClobberFallback(
                        sched2_eval_span(cand_sched), bidx, facts_s2, mm, live_at_end_s2, gp64)
                  : Sched2AchieveKind::kDirect;

          bool hints_ok = true;
          if (base_needs_cs_readjoin) {
            if (cand_s <= cs_restore_s) {
              hints_ok = false;
            } else {
              const bool cand_hoist_all_ok = CheckSched2ReplaysSeq(
                  MakeCallerSaveAdjacentPreimage(cand_sched, bounds, stack_bounds, mm), cand_sched,
                  facts_s2, mm, live_at_end_s2);
              const bool cand_sink_ok =
                  (cand_s == cs_restore_s + 1) ||
                  CheckSched2ReplaysSeq(
                      MakeRotatedSchedSeq(cand_sched, cs_restore_s, cs_restore_s + 1, cand_s),
                      cand_sched, facts_s2, mm, live_at_end_s2);
              hints_ok = cand_hoist_all_ok || cand_sink_ok;
            }
          }
          if (hints_ok && base_needs_eob_cs_hoist && cand_s > eob_cs_s) {
            hints_ok = false;
          }
          if (hints_ok && base_needs_use_hoist && cand_s > use_hoist_s) {
            hints_ok = false;
          }

          int rank_tier = 6;
          if (cand_s2_kind == Sched2AchieveKind::kDirect && hints_ok) {
            rank_tier = safe_or_prologue ? 1 : 2;
          } else if (cand_s2_kind == Sched2AchieveKind::kViaInvisibleClobberAlign && hints_ok) {
            rank_tier = 3;
          } else if (cand_s2_kind != Sched2AchieveKind::kUnachievable) {
            rank_tier = 4;
          } else {
            rank_tier = safe_or_prologue ? 5 : 6;
          }

          legal_cands.push_back(DelaySlotCandidate{
              .rank_tier = rank_tier,
              .displacement = std::abs(cand_s - slot_s),
              .cand_s = cand_s,
              .transfer_pass = try_transfer ? 1 : 0,
              .blk_pos = cand_blk_pos,
              .transfers = std::move(trial_transfers),
              .is_base = false,
          });
        }
      }

      if (!fast_count_only) {
        std::stable_sort(legal_cands.begin(), legal_cands.end(),
                         [](const DelaySlotCandidate& a, const DelaySlotCandidate& b) {
                           if (a.rank_tier != b.rank_tier) return a.rank_tier < b.rank_tier;
                           if (a.displacement != b.displacement) {
                             return a.displacement < b.displacement;
                           }
                           if (a.cand_s != b.cand_s) return a.cand_s < b.cand_s;
                           return a.transfer_pass < b.transfer_pass;
                         });
        if (legal_cands.size() > kMaxSimpleDelaySlotAlternatives) {
          legal_cands.resize(kMaxSimpleDelaySlotAlternatives);
        }
      }

      if (out_choices != nullptr && legal_cands.size() > 1) {
        ChoicePoint cp;
        cp.stage = PipelineStage::kStage1DbrSchedule;
        cp.choice_id = cid;
        cp.scope.block_indices.insert(bidx);
        cp.num_alternatives = legal_cands.size();
        cp.debug_label = absl::StrCat("s1_simple_b", bidx, "_s", site_ord);
        out_choices->push_back(std::move(cp));
      }

      const size_t chosen_idx = std::min(assigned_alt, legal_cands.size() - 1);
      const DelaySlotCandidate& chosen = legal_cands[chosen_idx];
      if (!chosen.is_base) {
        ApplySelectedDelaySlotPosition(&blk, site, chosen.blk_pos, chosen.transfers);
        moved_any = true;
      }
    }
  }
  return moved_any;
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
      // Case 1b: `config/mips/mips.md:1781-1790` (`one_cmpldi2` `not:DI` split
      // across a `CALL_INSN` delay slot by `reorg.c:3057-3081` `try_split`).
      auto extract_di_not_half = [](const RtlExpr& pat, int word, RtlExpr* out_dst,
                                    RtlExpr* out_src) -> bool {
        if (!pat.IsSet() || !pat.SetDest().IsSubreg() ||
            pat.SetDest().mode != RtlMachineMode::kSi || pat.SetDest().int_val != word ||
            pat.SetDest().children.size() != 1 || !pat.SetDest().children[0].IsHardReg() ||
            pat.SetDest().children[0].mode != RtlMachineMode::kDi ||
            pat.SetSrc().op != RtlOp::kNot || pat.SetSrc().mode != RtlMachineMode::kSi ||
            pat.SetSrc().children.size() != 1 || !pat.SetSrc().children[0].IsSubreg() ||
            pat.SetSrc().children[0].mode != RtlMachineMode::kSi ||
            pat.SetSrc().children[0].int_val != word ||
            pat.SetSrc().children[0].children.size() != 1 ||
            !pat.SetSrc().children[0].children[0].IsHardReg() ||
            pat.SetSrc().children[0].children[0].mode != RtlMachineMode::kDi) {
          return false;
        }
        *out_dst = pat.SetDest().children[0];
        *out_src = pat.SetSrc().children[0].children[0];
        return out_dst->RegNo() >= 2 && out_dst->RegNo() < 32 && out_src->RegNo() >= 2 &&
               out_src->RegNo() < 32;
      };
      RtlExpr not_d0, not_s0, not_d1, not_s1;
      if (!gp64 && extract_di_not_half(slot_pat.pattern, 0, &not_d0, &not_s0) &&
          extract_di_not_half(ppat, 1, &not_d1, &not_s1) && not_d0.RegNo() == not_d1.RegNo() &&
          not_s0.RegNo() == not_s1.RegNo()) {
        RtlPatternAndNotes merged = *post_pn;
        merged.pattern =
            RtlExpr::MakeSet(not_d0, RtlExpr::MakeUnary(RtlOp::kNot, RtlMachineMode::kDi, not_s0));
        return ForwardSplitCallAction{
            .target_orig_idx = j,
            .insn_str = FormatGccPrintRtlPatternAndNotes(merged.pattern, merged.reg_notes,
                                                         merged.bracketed_notes,
                                                         /*call_fusage=*/{}),
            .replace_target = true,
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

// Mirrors `reload1.c:6475-6494` (`emit_reload_insns`) + `reorg.c:2901-2955`
// (`fill_simple_delay_slots`): at `-O1` (no `sched1`/`sched2`), re-positions
// unpacked conditional-branch delay slots for (1) jump input reloads immediately
// ahead of the jump and (2) output-reload spill stores hoisted back after their
// defining insn when `reorg.c`'s backward scan re-selects the slot from there.
void ReorderO1JumpDelaySlots(RtlControlFlowGraph* cfg, std::vector<UnpackedDelaySlotSite>* sites,
                             const CompilationProfile& profile, bool gp64, bool fp64) {
  if (cfg == nullptr || sites == nullptr || sites->empty()) return;
  const MipsDelaySlotOptions branch_opts = MakeMipsDelaySlotOptions(
      profile, MipsDelaySlotKind::kBranch, MipsDelaySlotAnnulMode::kNormal, gp64, fp64);
  std::optional<PostReloadFrameSlotClassification> fs;
  auto ensure_frame_slots = [&]() -> const PostReloadFrameSlotClassification& {
    if (!fs.has_value()) {
      std::vector<std::vector<RtlPatternAndNotes>> parsed(cfg->rpo_blocks.size());
      for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
        for (const std::string& s : cfg->rpo_blocks[b].instructions) {
          if (auto pn = ParsePatternAndNotes(s); pn.ok()) parsed[b].push_back(std::move(*pn));
        }
      }
      fs = ClassifyPostReloadFrameSlots(*cfg, parsed, gp64, fp64);
    }
    return *fs;
  };
  auto is_proven_spill_mem = [&](const RtlExpr& m) {
    if (!m.IsMem() || m.flags.volatil || m.flags.in_struct || m.children.size() != 1) return false;
    const auto off = ExtractStackBaseOffset(m.children[0], 29);
    const int sz = StackSlotModeByteSize(m.mode);
    const auto& c = ensure_frame_slots();
    return off.has_value() && sz > 0 && !c.caller_save_offsets.contains(*off) &&
           ResolveProvenBigEndianSpillOffset(*off, sz, c.proven_reload_spill_offsets, gp64)
               .has_value();
  };
  for (size_t si = 0; si < sites->size(); ++si) {
    const UnpackedDelaySlotSite site = (*sites)[si];
    if (site.head_is_call || site.pin_before_first_active ||
        site.block_idx >= cfg->rpo_blocks.size()) {
      continue;
    }
    RtlBasicBlock& blk = cfg->rpo_blocks[site.block_idx];
    if (blk.instructions.size() != site.orig_block_size || site.slot_idx == 0 ||
        site.slot_idx + 1 != site.head_idx || site.head_idx >= blk.instructions.size()) {
      continue;
    }
    auto slot_pn = ParsePatternAndNotes(blk.instructions[site.slot_idx]);
    auto head_pn = ParsePatternAndNotes(blk.instructions[site.head_idx]);
    if (!slot_pn.ok() || !head_pn.ok() || !IsCondJumpExpr(head_pn->pattern) ||
        !slot_pn->pattern.IsSet()) {
      continue;
    }
    const RtlExpr& spat = slot_pn->pattern;
    size_t target_idx = site.slot_idx;
    bool is_output_spill_store_reloc = false;
    if (spat.SetDest().IsHardReg() && (spat.SetSrc().IsConstInt() || spat.SetSrc().IsHardReg())) {
      auto prev_pn = ParsePatternAndNotes(blk.instructions[site.slot_idx - 1]);
      if (prev_pn.ok() && prev_pn->pattern.IsSet() && prev_pn->pattern.SetDest().IsHardReg() &&
          !prev_pn->pattern.SetDest().flags.integrated && prev_pn->pattern.SetSrc().IsMem() &&
          !prev_pn->pattern.SetSrc().flags.volatil && !prev_pn->pattern.SetSrc().flags.in_struct &&
          !prev_pn->pattern.SetSrc().children.empty() &&
          std::none_of(
              prev_pn->reg_notes.begin(), prev_pn->reg_notes.end(), [](const RtlRegNote& n) {
                return n.kind == RtlMachineMode::kRegEquiv || n.kind == RtlMachineMode::kRegEqual;
              })) {
        const RtlExpr& paddr = prev_pn->pattern.SetSrc().children[0];
        const bool prev_is_stack_load = ExtractStackBaseOffset(paddr, 29).has_value() ||
                                        ExtractStackBaseOffset(paddr, 30).has_value();
        const int reload_r = prev_pn->pattern.SetDest().RegNo();
        const bool live_out =
            std::any_of(blk.successors.begin(), blk.successors.end(), [&](size_t s) {
              const auto lit = cfg->sideband.basic_block_live_at_start.find(static_cast<int>(s));
              return lit != cfg->sideband.basic_block_live_at_start.end() &&
                     lit->second.contains(reload_r);
            });
        if (prev_is_stack_load && reload_r >= 2 && reload_r < 64 && !live_out &&
            head_pn->pattern.ContainsReg(reload_r) && spat.SetDest().RegNo() != reload_r &&
            spat.SetDest().RegNo() != 29 && spat.SetDest().RegNo() != 30 &&
            !spat.ContainsReg(reload_r)) {
          target_idx = site.slot_idx - 1;
        }
      }
    } else if (!cfg->sideband.frame_pointer_needed && site.slot_idx >= 2 &&
               slot_pn->reg_notes.empty() && is_proven_spill_mem(spat.SetDest()) &&
               ((spat.SetSrc().IsHardReg() && !spat.SetSrc().flags.integrated) ||
                (spat.SetSrc().IsSubreg() && spat.SetSrc().int_val == 0 &&
                 spat.SetSrc().children.size() == 1 && spat.SetSrc().children[0].IsHardReg() &&
                 !spat.SetSrc().children[0].flags.integrated))) {
      const RtlExpr& src_reg = spat.SetSrc().IsSubreg() ? spat.SetSrc().children[0] : spat.SetSrc();
      const int src_r = src_reg.RegNo();
      const int src_nr = std::max(1, MipsHardRegNregs(src_r, src_reg.mode, gp64, fp64));
      const int64_t dst_off = *ExtractStackBaseOffset(spat.SetDest().children[0], 29);
      const int64_t dst_sz = StackSlotModeByteSize(spat.SetDest().mode);
      auto spans_overlap = [](int r1, int nr1, int r2, int nr2) {
        return r1 < r2 + nr2 && r2 < r1 + nr1;
      };
      auto pattern_touches_dst_slot = [&](const RtlExpr& pat) {
        bool hit = false;
        pat.Visit([&](const RtlExpr& n) {
          if (hit || !n.IsMem() || n.children.size() != 1) return;
          if (const auto mo = ExtractStackBaseOffset(n.children[0], 29); mo.has_value()) {
            const int64_t msz = StackSlotModeByteSize(n.mode);
            if (msz > 0 && *mo < dst_off + dst_sz && dst_off < *mo + msz) hit = true;
          }
        });
        return hit;
      };
      for (size_t k = site.slot_idx; k-- > 0;) {
        auto kp = ParsePatternAndNotes(blk.instructions[k]);
        if (!kp.ok() || IsCallPattern(kp->pattern)) break;
        bool matched_prod = false;
        bool writes_src = false;
        size_t matched_arm_idx = 0;
        const bool is_par = kp->pattern.IsParallel();
        const size_t n_arms = is_par ? kp->pattern.children.size() : 1;
        for (size_t ai = 0; ai < n_arms; ++ai) {
          const RtlExpr& el = is_par ? kp->pattern.children[ai] : kp->pattern;
          if (el.IsSet()) {
            const RtlExpr& ed = el.SetDest().IsSubreg() && !el.SetDest().children.empty()
                                    ? el.SetDest().children[0]
                                    : el.SetDest();
            if (ed.IsHardReg() && !ed.flags.integrated) {
              const int dr = ed.RegNo();
              const int dnr = std::max(1, MipsHardRegNregs(dr, ed.mode, gp64, fp64));
              if (spans_overlap(dr, dnr, src_r, src_nr)) {
                writes_src = true;
                if (dr == src_r && dnr == src_nr && !el.SetSrc().IsReg() &&
                    !is_proven_spill_mem(el.SetSrc())) {
                  matched_prod = true;
                  matched_arm_idx = ai;
                }
              }
            }
          } else if (el.op == RtlOp::kClobber && !el.children.empty() &&
                     el.children[0].IsHardReg()) {
            const int cr = el.children[0].RegNo();
            const int cnr = std::max(1, MipsHardRegNregs(cr, el.children[0].mode, gp64, fp64));
            if (spans_overlap(cr, cnr, src_r, src_nr)) writes_src = true;
          }
        }
        if (matched_prod) {
          // Verify `src_r` is not live-out of `blk` nor read by `head_pn`: a
          // note-free store of a dying hard reg into a proven spill slot is
          // guaranteed to be a `reload`-emitted output-reload store rather than
          // a later user copy (`reload1.c:6475-6494`, `flow.c:2506-2515`).
          auto succ_uses_src = [&](size_t s) {
            const auto lit = cfg->sideband.basic_block_live_at_start.find(static_cast<int>(s));
            if (lit == cfg->sideband.basic_block_live_at_start.end()) return false;
            for (int r = src_r; r < src_r + src_nr; ++r) {
              if (lit->second.contains(r)) return true;
            }
            return false;
          };
          bool src_live_out = false;
          for (int r = src_r; r < src_r + src_nr; ++r) {
            if (head_pn->pattern.ContainsReg(r)) src_live_out = true;
          }
          if (!src_live_out) {
            src_live_out =
                std::any_of(blk.successors.begin(), blk.successors.end(), succ_uses_src) ||
                std::any_of(blk.addr_vec_targets.begin(), blk.addr_vec_targets.end(),
                            succ_uses_src);
          }
          if (src_live_out) break;
          target_idx = k + 1;
          // Mirrors `reload1.c:6475-6494` (`emit_reload_insns`): for multi-`SET`
          // `PARALLEL`s (e.g., `divmodsi4`/`udivmodsi4`), keep output-reload
          // stores in ascending `PARALLEL` operand order after sibling stores.
          if (is_par && matched_arm_idx > 0) {
            absl::btree_set<int> earlier_arm_regs;
            for (size_t ai = 0; ai < matched_arm_idx; ++ai) {
              const RtlExpr& el = kp->pattern.children[ai];
              if (el.IsSet() && el.SetDest().IsHardReg() && !el.SetDest().flags.integrated) {
                earlier_arm_regs.insert(el.SetDest().RegNo());
              }
            }
            while (target_idx < site.slot_idx) {
              auto sp = ParsePatternAndNotes(blk.instructions[target_idx]);
              if (!sp.ok() || !sp->reg_notes.empty() || !sp->pattern.IsSet() ||
                  !is_proven_spill_mem(sp->pattern.SetDest()) ||
                  !sp->pattern.SetSrc().IsHardReg() ||
                  !earlier_arm_regs.contains(sp->pattern.SetSrc().RegNo())) {
                break;
              }
              ++target_idx;
            }
          }
          is_output_spill_store_reloc = true;
          break;
        }
        if (writes_src || pattern_touches_dst_slot(kp->pattern)) break;
      }
    }
    if (target_idx >= site.slot_idx) continue;
    std::vector<std::string> without_slot = blk.instructions;
    without_slot.erase(without_slot.begin() + static_cast<ptrdiff_t>(site.slot_idx));
    bool can_pick = CanBackwardSimpleDelayScanPickSlotAt(
        without_slot, target_idx, site.head_idx - 1, *slot_pn, head_pn->pattern, branch_opts,
        /*allow_update_reg_dead_notes=*/false);
    // Mirrors `reorg.c:316-319, 620-626, 715-716`: at `-O1`, assembly erases
    // `MEM_UNCHANGING_P` (`/u`) on read-only non-stack loads, which do not
    // conflict with a non-`/u` output-reload spill store in `resource_conflicts_p`.
    if (!can_pick && is_output_spill_store_reloc) {
      std::vector<std::string> unch_loads = without_slot;
      bool marked_any = false;
      for (size_t j = target_idx; j + 1 < site.head_idx; ++j) {
        auto jp = ParsePatternAndNotes(unch_loads[j]);
        if (!jp.ok() || !jp->pattern.IsSet() || !jp->pattern.SetDest().IsReg()) continue;
        RtlExpr* src = &jp->pattern.children[1];
        if ((src->op == RtlOp::kZeroExtend || src->op == RtlOp::kSignExtend ||
             src->op == RtlOp::kFloat || src->op == RtlOp::kUnsignedFloat) &&
            src->children.size() == 1) {
          src = &src->children[0];
        }
        if (src->IsMem() && !src->flags.volatil && !src->flags.unchanging &&
            src->children.size() == 1 &&
            !ExtractStackBaseOffset(src->children[0], 29).has_value() &&
            !ExtractStackBaseOffset(src->children[0], 30).has_value()) {
          src->flags.unchanging = true;
          unch_loads[j] =
              FormatGccPrintRtlPatternAndNotes(jp->pattern, jp->reg_notes, jp->bracketed_notes);
          marked_any = true;
        }
      }
      if (marked_any) {
        can_pick = CanBackwardSimpleDelayScanPickSlotAt(unch_loads, target_idx, site.head_idx - 1,
                                                        *slot_pn, head_pn->pattern, branch_opts,
                                                        /*allow_update_reg_dead_notes=*/false);
        if (can_pick) {
          // `reorg.c:2922-2924` could only hoist `slot_pn` past these loads
          // because they carried `MEM_UNCHANGING_P` (`/u`) before assembly;
          // persist those proven `/u` flags so forward `reorg` reproduces the
          // exact delay-slot fill.
          for (size_t j = target_idx; j + 1 < site.head_idx; ++j) {
            if (unch_loads[j] != without_slot[j]) {
              blk.instructions[j] = unch_loads[j];
            }
          }
          blk.SyncRtlInsnsFromInstructions();
        }
      }
    }
    if (!can_pick) {
      continue;
    }
    auto move_back = [&](auto& vec) {
      std::rotate(vec.begin() + static_cast<ptrdiff_t>(target_idx),
                  vec.begin() + static_cast<ptrdiff_t>(site.slot_idx),
                  vec.begin() + static_cast<ptrdiff_t>(site.slot_idx + 1));
    };
    move_back(blk.instructions);
    if (blk.rtl_insns.size() == blk.instructions.size()) move_back(blk.rtl_insns);
    const size_t moved_block = site.block_idx;
    const size_t moved_slot = site.slot_idx;
    auto remap_idx = [target_idx, moved_slot](size_t& idx) {
      if (idx == moved_slot) {
        idx = target_idx;
      } else if (idx >= target_idx && idx < moved_slot) {
        ++idx;
      }
    };
    for (UnpackedDelaySlotSite& s : *sites) {
      if (s.block_idx == moved_block) {
        remap_idx(s.slot_idx);
        remap_idx(s.head_idx);
      }
    }
  }
}

// Mirrors `config/mips/mips.c:416-436` (`large_int`): true iff `val` fits in
// signed 32-bit and does not fit in unsigned 16-bit, signed 16-bit, or a bare
// upper 16-bit `lui` constant.
bool IsMipsLargeIntConst(int64_t val) {
  if (val != static_cast<int32_t>(val)) return false;
  if ((val & ~int64_t{0xffff}) == 0) return false;
  if (val >= -32768 && val <= 32767) return false;
  if ((val & 0xffff) == 0) return false;
  return true;
}

// Inverse of `reorg.c:2932, 3118, 3203, 3300, 3380, 3399` (`try_split` on
// `config/mips/mips.md:3208-3221` `large_int` `movsi`) when neither `sched1`
// nor `sched2` ran (`!flags.SplitsMultiInsnMovesBeforeDbr()`, `toplev.c:3028,
// 3105`). Recombines split `(set (reg:SI r) (const_int hi16))` +
// `(set (reg:SI r) (ior:SI (reg:SI r) (const_int lo16)))` back into
// `(set (reg:SI r) (const_int combined))` at `hi_idx` (adjacent or backward
// delay-slot split `reorg.c:2932`) or `lo_idx` (eager head-of-thread delay-slot
// split `reorg.c:3380, 3399`).
bool RecombineO1ReorgSplitLargeInts(RtlControlFlowGraph* cfg,
                                    absl::Span<const UnpackedDelaySlotSite> sites,
                                    const sched_model::MachineModel& mm) {
  if (cfg == nullptr) return false;
  bool any_changed = false;
  absl::btree_set<std::pair<size_t, size_t>> unpacked_slots;
  for (const UnpackedDelaySlotSite& site : sites) {
    if (site.orig_block_size > 0 && site.block_idx < cfg->rpo_blocks.size() &&
        site.slot_idx < cfg->rpo_blocks[site.block_idx].instructions.size()) {
      unpacked_slots.insert({site.block_idx, site.slot_idx});
    }
  }
  auto has_reg_unused = [](const std::vector<RtlRegNote>& notes) {
    return std::any_of(notes.begin(), notes.end(),
                       [](const RtlRegNote& n) { return n.kind == RtlMachineMode::kRegUnused; });
  };
  // `emit-rtl.c:2006-2075` (`try_split`, invoked by `reorg.c:2932, 3118, 3203,
  // 3300, 3380, 3399`) creates fresh split insns with empty `REG_NOTES` and
  // never copies `REG_EQUAL` (unlike `sched.c:4373-4390, 4828-4835` or earlier
  // passes). A `lui`/`ior` pair carrying `REG_EQUAL` therefore already existed
  // split prior to `reorg` and must not be recombined.
  auto has_reg_equal = [](const std::vector<RtlRegNote>& notes) {
    return std::any_of(notes.begin(), notes.end(),
                       [](const RtlRegNote& n) { return n.kind == RtlMachineMode::kRegEqual; });
  };
  auto is_valid_large_int_gpr = [](const RtlExpr& e) {
    if (!e.IsHardReg() || e.IsArgPointerReg() || e.flags.integrated ||
        e.mode != RtlMachineMode::kSi) {
      return false;
    }
    const int r = e.RegNo();
    return (r >= 2 && r <= 25) || r == 30;
  };
  auto insn_touches_reg = [&](const RtlExpr& expr, int target_r) {
    bool touched = false;
    expr.Visit([&](const RtlExpr& n) {
      if (touched) return;
      if (n.IsHardReg() && !n.IsArgPointerReg()) {
        const int r = n.RegNo();
        const int nr = std::max(1, mm.HardRegNRegs(r, n.mode));
        if (target_r >= r && target_r < r + nr) touched = true;
      }
    });
    return touched;
  };
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    RtlBasicBlock& blk = cfg->rpo_blocks[b];
    if (blk.instructions.size() < 2) continue;
    bool changed = false;
    bool progress = true;
    while (progress) {
      progress = false;
      const size_t n = blk.instructions.size();
      std::vector<std::optional<RtlPatternAndNotes>> parsed(n);
      for (size_t i = 0; i < n; ++i) {
        if (auto pn = ParsePatternAndNotes(blk.instructions[i]); pn.ok()) {
          parsed[i] = std::move(*pn);
        }
      }
      for (size_t hi_idx = 0; hi_idx + 1 < n && !progress; ++hi_idx) {
        if (!parsed[hi_idx].has_value()) continue;
        const RtlPatternAndNotes& hi_pn = *parsed[hi_idx];
        if (!hi_pn.pattern.IsSet() || !is_valid_large_int_gpr(hi_pn.pattern.SetDest()) ||
            !hi_pn.pattern.SetSrc().IsConstInt() || has_reg_unused(hi_pn.reg_notes) ||
            has_reg_equal(hi_pn.reg_notes)) {
          continue;
        }
        const int r = hi_pn.pattern.SetDest().RegNo();
        const int64_t hi16 = hi_pn.pattern.SetSrc().int_val;
        if (hi16 != static_cast<int32_t>(hi16) || (hi16 & 0xffff) != 0 || hi16 == 0) {
          continue;
        }
        for (size_t lo_idx = hi_idx + 1; lo_idx < n; ++lo_idx) {
          if (!parsed[lo_idx].has_value()) break;
          const RtlPatternAndNotes& lo_pn = *parsed[lo_idx];
          const RtlExpr& lp = lo_pn.pattern;
          if (lp.IsSet() && lp.SetDest().IsHardReg() && !lp.SetDest().flags.integrated &&
              lp.SetDest().mode == RtlMachineMode::kSi && lp.SetDest().RegNo() == r &&
              lp.SetSrc().op == RtlOp::kIor && lp.SetSrc().mode == RtlMachineMode::kSi &&
              lp.SetSrc().children.size() == 2 && lp.SetSrc().children[0].IsHardReg() &&
              lp.SetSrc().children[0].mode == RtlMachineMode::kSi &&
              lp.SetSrc().children[0].RegNo() == r && lp.SetSrc().children[1].IsConstInt() &&
              !has_reg_unused(lo_pn.reg_notes) && !has_reg_equal(lo_pn.reg_notes)) {
            const int64_t lo16 = lp.SetSrc().children[1].int_val;
            if (lo16 > 0 && lo16 <= 0xffff) {
              const int64_t combined = static_cast<int64_t>(
                  static_cast<int32_t>(static_cast<uint32_t>(hi16) | static_cast<uint32_t>(lo16)));
              if (IsMipsLargeIntConst(combined)) {
                const bool adjacent = (lo_idx == hi_idx + 1);
                const bool lo_from_own_slot = unpacked_slots.contains({b, lo_idx});
                bool hi_at_block_head = true;
                for (size_t p = 0; p < hi_idx; ++p) {
                  if (!parsed[p].has_value() || (parsed[p]->pattern.op != RtlOp::kNote &&
                                                 parsed[p]->pattern.op != RtlOp::kClobber)) {
                    hi_at_block_head = false;
                    break;
                  }
                }
                if (!adjacent && !lo_from_own_slot && !hi_at_block_head) break;
                const bool place_at_hi = adjacent || lo_from_own_slot;
                const RtlExpr merged_pat =
                    RtlExpr::MakeSet(hi_pn.pattern.SetDest(), RtlExpr::MakeConstInt(combined));
                std::vector<RtlRegNote> merged_notes;
                bool has_equiv_or_libcall = false;
                auto preserve_notes = [&](const std::vector<RtlRegNote>& notes) {
                  for (const RtlRegNote& rn : notes) {
                    if (rn.kind == RtlMachineMode::kRegDead ||
                        rn.kind == RtlMachineMode::kRegUnused) {
                      continue;
                    }
                    if (rn.kind == RtlMachineMode::kRegEquiv ||
                        rn.kind == RtlMachineMode::kRegLibcall) {
                      has_equiv_or_libcall = true;
                    }
                    const bool dup = std::any_of(
                        merged_notes.begin(), merged_notes.end(), [&](const RtlRegNote& ex) {
                          return ex.kind == rn.kind && ex.list_op == rn.list_op &&
                                 ex.datum == rn.datum;
                        });
                    if (!dup) merged_notes.push_back(rn);
                  }
                };
                preserve_notes(hi_pn.reg_notes);
                preserve_notes(lo_pn.reg_notes);
                const bool merged_bracketed = hi_pn.bracketed_notes || lo_pn.bracketed_notes;
                // Mirrors `local-alloc.c:559-563, 990-1000` (`update_equiv_regs`):
                // if the newly recombined single-def constant feeds an immediately
                // following non-volatile store `(set (mem:SI addr) (reg:SI r))`
                // where `r` dies and `addr` does not mention `r`, attach
                // `REG_EQUIV <mem>` locally without disturbing any other block.
                bool attached_mem_equiv = false;
                if (!has_equiv_or_libcall && (adjacent || !place_at_hi)) {
                  for (size_t st_idx = lo_idx + 1; st_idx < n; ++st_idx) {
                    if (!parsed[st_idx].has_value()) break;
                    const RtlExpr& st_pat = parsed[st_idx]->pattern;
                    if (st_pat.op == RtlOp::kNote) continue;
                    if (st_pat.IsSet() && st_pat.SetDest().op == RtlOp::kMem &&
                        st_pat.SetDest().mode == RtlMachineMode::kSi &&
                        !st_pat.SetDest().flags.volatil && st_pat.SetSrc().IsHardReg() &&
                        !st_pat.SetSrc().IsArgPointerReg() &&
                        st_pat.SetSrc().mode == RtlMachineMode::kSi &&
                        st_pat.SetSrc().RegNo() == r && !st_pat.SetDest().ContainsReg(r)) {
                      const bool r_dies = std::any_of(
                          parsed[st_idx]->reg_notes.begin(), parsed[st_idx]->reg_notes.end(),
                          [r](const RtlRegNote& rn) {
                            return rn.kind == RtlMachineMode::kRegDead && rn.datum.IsHardReg() &&
                                   !rn.datum.IsArgPointerReg() && rn.datum.RegNo() == r;
                          });
                      if (r_dies) {
                        merged_notes.push_back(RtlRegNote{
                            .kind = RtlMachineMode::kRegEquiv,
                            .list_op = RtlOp::kExprList,
                            .datum = st_pat.SetDest(),
                        });
                        attached_mem_equiv = true;
                      }
                    }
                    break;
                  }
                }
                // Mirrors `local-alloc.c:1031-1064` (`update_equiv_regs`) +
                // `reorg.c:3380, 3399` (`try_split` strips `REG_NOTES`): when
                // `r` has no other write anywhere in the function, the original
                // single-def large-int pseudo unconditionally carried
                // `REG_EQUIV (const_int combined)` prior to `reorg`.
                if (!has_equiv_or_libcall && !attached_mem_equiv) {
                  bool has_other_def = false;
                  for (size_t ob = 0; ob < cfg->rpo_blocks.size() && !has_other_def; ++ob) {
                    const auto& ob_insns = cfg->rpo_blocks[ob].instructions;
                    for (size_t oi = 0; oi < ob_insns.size() && !has_other_def; ++oi) {
                      if (ob == b && (oi == hi_idx || oi == lo_idx)) continue;
                      const auto opn = ParsePatternAndNotes(ob_insns[oi]);
                      if (!opn.ok()) continue;
                      NoteStores(opn->pattern, [&](const RtlExpr& d, const RtlExpr&) {
                        if (has_other_def) return;
                        const RtlExpr* u = UnwrapNoteStoresDest(d);
                        if (u != nullptr && u->IsHardReg() && !u->IsArgPointerReg()) {
                          const int ur = u->RegNo();
                          const int unr = std::max(1, mm.HardRegNRegs(ur, u->mode));
                          if (r >= ur && r < ur + unr) has_other_def = true;
                        }
                      });
                    }
                  }
                  if (!has_other_def) {
                    merged_notes.push_back(RtlRegNote{
                        .kind = RtlMachineMode::kRegEquiv,
                        .list_op = RtlOp::kExprList,
                        .datum = RtlExpr::MakeConstInt(combined),
                    });
                  }
                }
                const std::string merged_str = FormatGccPrintRtlPatternAndNotes(
                    merged_pat, merged_notes, merged_bracketed, /*call_fusage=*/{});
                const size_t keep_idx = place_at_hi ? hi_idx : lo_idx;
                const size_t erase_idx = place_at_hi ? lo_idx : hi_idx;
                blk.instructions[keep_idx] = merged_str;
                blk.instructions.erase(blk.instructions.begin() +
                                       static_cast<ptrdiff_t>(erase_idx));
                if (blk.rtl_insns.size() == n) {
                  blk.rtl_insns.erase(blk.rtl_insns.begin() + static_cast<ptrdiff_t>(erase_idx));
                }
                // Update remaining unpacked_slots indices for block `b` after erasing `erase_idx`.
                absl::btree_set<std::pair<size_t, size_t>> updated;
                for (const auto& [sb, si] : unpacked_slots) {
                  if (sb != b) {
                    updated.insert({sb, si});
                  } else if (si < erase_idx) {
                    updated.insert({sb, si});
                  } else if (si > erase_idx) {
                    updated.insert({sb, si - 1});
                  }
                }
                unpacked_slots = std::move(updated);
                changed = true;
                progress = true;
                break;
              }
            }
            break;
          }
          if (lp.op == RtlOp::kSequence || lp.op == RtlOp::kCodeLabel || lp.op == RtlOp::kBarrier ||
              lp.op == RtlOp::kReturn || IsCallPattern(lp) ||
              (lp.IsSet() && lp.SetDest().op == RtlOp::kPc) || insn_touches_reg(lp, r)) {
            break;
          }
        }
      }
    }
    if (changed) {
      std::vector<std::optional<std::vector<RtlExpr>>> saved_fusage(blk.instructions.size());
      if (blk.rtl_insns.size() == blk.instructions.size()) {
        for (size_t i = 0; i < blk.rtl_insns.size(); ++i) {
          if (blk.rtl_insns[i].has_explicit_call_fusage) {
            saved_fusage[i] = blk.rtl_insns[i].call_fusage;
          }
        }
      }
      blk.SyncRtlInsnsFromInstructions();
      for (size_t i = 0; i < blk.rtl_insns.size() && i < saved_fusage.size(); ++i) {
        if (saved_fusage[i].has_value() && !blk.rtl_insns[i].has_explicit_call_fusage) {
          blk.rtl_insns[i].has_explicit_call_fusage = true;
          blk.rtl_insns[i].call_fusage = std::move(*saved_fusage[i]);
        }
      }
      any_changed = true;
    }
  }
  return any_changed;
}

// Inverse of `reorg.c:2998-3081` (`fill_simple_delay_slots` forward-scan
// stealing for a `CALL_INSN`): when an unpacked `CALL_INSN` delay slot `slot`
// carries more `(REG_DEAD (const_int 0))` notes than registers read by `slot`
// that can die at `slot_idx` (because a pure-read register of `slot` is still
// read later in the same block), and `slot` touches only callee-saved
// non-memory registers and commutes past `head` and the intervening
// instructions, sink `slot` past those later readers so
// `ResolvePostReloadConstZeroRegDeadNotes` restores every `REG_DEAD` note on
// `slot` rather than shifting it onto an earlier reader.
void SinkForwardStolenCallDelaySlotsForDeadNotes(RtlControlFlowGraph* cfg,
                                                 std::vector<UnpackedDelaySlotSite>* sites,
                                                 const CompilationProfile& profile,
                                                 const sched_model::MachineModel& mm, bool gp64,
                                                 bool fp64) {
  if (cfg == nullptr || sites == nullptr || sites->empty()) {
    return;
  }
  const MipsDelaySlotOptions call_opts = MakeMipsDelaySlotOptions(
      profile, MipsDelaySlotKind::kCall, MipsDelaySlotAnnulMode::kNormal, gp64, fp64);
  auto is_fixed = [&](int r) {
    return r <= 0 || r == 28 || r == 29 || (r == 30 && cfg->sideband.frame_pointer_needed);
  };

  for (size_t si = 0; si < sites->size(); ++si) {
    const UnpackedDelaySlotSite site = (*sites)[si];
    if (!site.head_is_call || site.block_idx >= cfg->rpo_blocks.size()) {
      continue;
    }
    RtlBasicBlock& blk = cfg->rpo_blocks[site.block_idx];
    if (site.slot_idx >= site.head_idx || site.head_idx >= blk.instructions.size()) {
      continue;
    }
    auto slot_pn = ParsePatternAndNotes(blk.instructions[site.slot_idx]);
    auto head_pn = ParsePatternAndNotes(blk.instructions[site.head_idx]);
    if (!slot_pn.ok() || !head_pn.ok()) {
      continue;
    }
    size_t num_zero = 0;
    for (const RtlRegNote& n : slot_pn->reg_notes) {
      if (n.kind == RtlMachineMode::kRegDead && n.datum.IsConstInt() && n.datum.int_val == 0) {
        ++num_zero;
      }
    }
    if (num_zero == 0 || !ExprTouchesOnlyCalleeSavedNonMemRegs(slot_pn->pattern, mm, gp64, fp64)) {
      continue;
    }

    RtlBasicBlock prefix_blk;
    prefix_blk.instructions.reserve(site.head_idx);
    for (size_t k = 0; k < site.head_idx; ++k) {
      if (k != site.slot_idx) {
        prefix_blk.instructions.push_back(blk.instructions[k]);
      }
    }
    if (HasBackwardSimpleDelaySlotCandidateBefore(prefix_blk, prefix_blk.instructions.size(),
                                                  head_pn->pattern, call_opts)) {
      continue;
    }

    MipsHardRegSet slot_defs;
    MipsHardRegSet slot_uses;
    CollectHardRegDefsAndUses(slot_pn->pattern, gp64, fp64, &slot_defs, &slot_uses);
    absl::btree_set<int> non_fixed_uses;
    absl::btree_set<int> pure_read_uses;
    for (int r = 1; r < kMipsFirstPseudoRegister; ++r) {
      if (slot_uses.Test(r) && !is_fixed(r)) {
        non_fixed_uses.insert(r);
        if (!slot_defs.Test(r)) {
          pure_read_uses.insert(r);
        }
      }
    }
    if (pure_read_uses.empty()) {
      continue;
    }

    absl::btree_set<int> still_read_later;
    absl::btree_set<int> redefined_before_read;
    for (size_t j = site.head_idx + 1; j < blk.instructions.size(); ++j) {
      auto jp = ParsePatternAndNotes(blk.instructions[j]);
      if (!jp.ok() || jp->pattern.op == RtlOp::kNote || jp->pattern.op == RtlOp::kClobber) {
        continue;
      }
      MipsHardRegSet jdefs;
      MipsHardRegSet juses;
      CollectHardRegDefsAndUses(jp->pattern, gp64, fp64, &jdefs, &juses);
      for (int r : pure_read_uses) {
        if (!redefined_before_read.contains(r) && juses.Test(r)) {
          still_read_later.insert(r);
        }
        if (jdefs.Test(r)) {
          redefined_before_read.insert(r);
        }
      }
    }
    if (still_read_later.empty() || num_zero <= non_fixed_uses.size() - still_read_later.size()) {
      continue;
    }

    std::optional<size_t> last_needed_reader;
    std::vector<RtlExpr> fwd_seen;
    bool earlier_fwd_steal = false;
    for (size_t j = site.head_idx + 1; j < blk.instructions.size(); ++j) {
      auto jp = ParsePatternAndNotes(blk.instructions[j]);
      if (!jp.ok()) {
        break;
      }
      const RtlExpr& jpat = jp->pattern;
      if (jpat.op == RtlOp::kNote || jpat.op == RtlOp::kUse || jpat.op == RtlOp::kClobber) {
        continue;
      }
      if (IsAnyJumpOrReturnTopExpr(jpat) || jpat.op == RtlOp::kSequence) {
        break;
      }
      const bool j_is_call = IsCallPattern(jpat);
      if (!j_is_call && PatternsConflictForReorg(slot_pn->pattern, jpat)) {
        break;
      }
      if (!j_is_call) {
        MipsHardRegSet jdefs;
        MipsHardRegSet juses;
        CollectHardRegDefsAndUses(jpat, gp64, fp64, &jdefs, &juses);
        for (int r : still_read_later) {
          if (juses.Test(r)) {
            last_needed_reader = j;
            break;
          }
        }
        if (ExprTouchesOnlyCalleeSavedNonMemRegs(jpat, mm, gp64, fp64) &&
            IsEligibleForMipsDelaySlot(jpat, call_opts)) {
          bool blocked = false;
          for (const RtlExpr& prev_e : fwd_seen) {
            if (PatternsConflictForReorg(prev_e, jpat)) {
              blocked = true;
              break;
            }
          }
          if (!blocked) {
            earlier_fwd_steal = true;
            break;
          }
        }
      }
      fwd_seen.push_back(jpat);
    }
    if (earlier_fwd_steal || !last_needed_reader.has_value()) {
      continue;
    }

    size_t insert_after = *last_needed_reader + 1;
    for (const UnpackedDelaySlotSite& other : *sites) {
      if (other.block_idx == site.block_idx && other.slot_idx <= *last_needed_reader &&
          *last_needed_reader < other.head_idx && other.head_idx + 1 > insert_after) {
        insert_after = other.head_idx + 1;
      }
    }
    bool commute_ok = (insert_after <= blk.instructions.size());
    for (size_t j = *last_needed_reader + 1; commute_ok && j < insert_after; ++j) {
      auto jp = ParsePatternAndNotes(blk.instructions[j]);
      if (!jp.ok() || IsAnyJumpOrReturnTopExpr(jp->pattern) ||
          (!IsCallPattern(jp->pattern) &&
           PatternsConflictForReorg(slot_pn->pattern, jp->pattern))) {
        commute_ok = false;
      }
    }
    if (!commute_ok || insert_after <= site.head_idx + 1) {
      continue;
    }

    const size_t old_pos = site.slot_idx;
    const size_t new_pos = insert_after - 1;
    std::string moved_str = std::move(blk.instructions[old_pos]);
    blk.instructions.erase(blk.instructions.begin() + static_cast<ptrdiff_t>(old_pos));
    blk.instructions.insert(blk.instructions.begin() + static_cast<ptrdiff_t>(new_pos),
                            std::move(moved_str));
    if (blk.rtl_insns.size() == blk.instructions.size()) {
      RtlInsn moved_rtl = std::move(blk.rtl_insns[old_pos]);
      blk.rtl_insns.erase(blk.rtl_insns.begin() + static_cast<ptrdiff_t>(old_pos));
      blk.rtl_insns.insert(blk.rtl_insns.begin() + static_cast<ptrdiff_t>(new_pos),
                           std::move(moved_rtl));
    }
    for (size_t oi = 0; oi < sites->size(); ++oi) {
      UnpackedDelaySlotSite& other = (*sites)[oi];
      if (other.block_idx != site.block_idx) {
        continue;
      }
      if (oi == si) {
        other.slot_idx = new_pos;
        if (other.head_idx > old_pos && other.head_idx <= new_pos) {
          --other.head_idx;
        }
        continue;
      }
      if (other.slot_idx > old_pos && other.slot_idx <= new_pos) {
        --other.slot_idx;
      }
      if (other.head_idx > old_pos && other.head_idx <= new_pos) {
        --other.head_idx;
      }
    }
  }
}

}  // namespace

RtlControlFlowGraph InvertFillSimpleDelaySlotsWithChoices(
    const RtlControlFlowGraph& dbr_simple_cfg_x, const CompilationProfile& profile,
    const StageAssignments& assignments, uint64_t choice_id_prefix,
    std::vector<ChoicePoint>* out_choices, BlockProvenance* out_provenance) {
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
  BlockProvenance prov = MakeIdentityBlockProvenance(out.rpo_blocks.size());
  // `core/rtl_sexpr_utils.cc:967-1073` + `flow.c:627-640`: restore implicit
  // unreferenced `CODE_LABEL`s omitted on non-`kRtl` canonical CFGs before
  // unpacking so `SynchronizeCanonicalLabels` and `InjectCfg` preserve empty,
  // straight-line split, and unreachable post-barrier labeled blocks.
  RestoreImplicitUnreferencedBlockLabels(&out,
                                         /*include_unreachable_blocks=*/RunsDbrSchedule(profile));
  InvertSimpleJumpTargetStolenDelaySlots(&out, profile, gp64, fp64);
  absl::btree_set<size_t> touched_blocks;
  if (out.rpo_blocks.size() == dbr_simple_cfg_x.rpo_blocks.size()) {
    for (size_t b = 0; b < out.rpo_blocks.size(); ++b) {
      if (out.rpo_blocks[b].instructions != dbr_simple_cfg_x.rpo_blocks[b].instructions) {
        touched_blocks.insert(b);
      }
    }
  } else {
    for (size_t b = 0; b < out.rpo_blocks.size(); ++b) {
      touched_blocks.insert(b);
    }
  }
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
            InsertBlockAt(&out, b + 1, std::move(ft_blk), &prov, prov[b]);
            out.rpo_blocks[b + 2].has_label = true;
            out.rpo_blocks[b].successors = {b + 2, b + 1};
            absl::btree_set<size_t> shifted_touched;
            for (size_t tb : touched_blocks) {
              shifted_touched.insert(tb > b ? tb + 1 : tb);
            }
            shifted_touched.insert(b);
            shifted_touched.insert(b + 1);
            touched_blocks = std::move(shifted_touched);
            inserted_optimize_skip_block = true;
            break;
          }
          if (out.rpo_blocks[b].successors[0] != out.rpo_blocks[b].successors[1] &&
              b + 1 < out.rpo_blocks.size()) {
            PrependInsnToBlockAfterLeadingLoopNotes(&out.rpo_blocks[b + 1],
                                                    slot_pat->ToGccPrintRtlString());
            if (b + 1 < prov.size()) {
              prov[b + 1].insert(prov[b].begin(), prov[b].end());
            }
            touched_blocks.insert(b);
            touched_blocks.insert(b + 1);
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
          touched_blocks.insert(b);
          continue;
        }
      }

      touched_blocks.insert(b);

      bool pin_before_first_active = false;
      const size_t slot_insert_pos = ComputeSimpleDelaySlotUnpackPos(
          out, b, is_last_insn, head_sub, *head_pat, *slot_pat, new_insns, profile, flags, mm, gp64,
          fp64, &pin_before_first_active);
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
            .pin_before_first_active = pin_before_first_active,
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
    // Exact GCC 2.7.2 `ELIGIBLE_FOR_EPILOGUE_DELAY` (`config/mips/mips.h:2047-2050`,
    // `mips.md:79-82, 130-133`, `mips.c:4328-4363`, `mips.h:1203-1210, 1327-1328`):
    // `get_attr_dslot == DSLOT_NO && get_attr_length == 1 && !epilogue_reg_mentioned_p`.
    const MipsDelaySlotOptions ep_opts = MakeMipsDelaySlotOptions(
        profile, MipsDelaySlotKind::kJump, MipsDelaySlotAnnulMode::kNormal, gp64, fp64);
    bool eligible_epilogue_delay =
        ep_pn.ok() && IsEligibleForMipsDelaySlot(ep_pn->pattern, ep_opts);
    if (eligible_epilogue_delay) {
      ep_pn->pattern.Visit([&](const RtlExpr& n) {
        if (!eligible_epilogue_delay || !n.IsHardReg() || n.IsArgPointerReg()) {
          return;
        }
        const int r = n.RegNo();
        const int span = std::max(1, MipsHardRegNregs(r, n.mode, gp64, fp64));
        for (int w = r; w < r + span && w < kMipsFirstPseudoRegister; ++w) {
          const bool is_callee_saved = (w >= 16 && w <= 23) || w == 30 || (w >= 52 && w <= 63);
          const bool is_large_frame_temp =
              (w == 12 || w == 13) && out.sideband.frame_size_bytes >= 32768;
          if (w == 29 || is_callee_saved || is_large_frame_temp) {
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
      touched_blocks.insert(exit_block_idx);
    }
  }

  SynchronizeCanonicalLabels(
      &out, CanonicalLabelSyncOptions{.normalize_cond_branch_successor_order = true});

  for (size_t b = 0; b < out.rpo_blocks.size(); ++b) {
    out.rpo_blocks[b].id = static_cast<uint32_t>(b);
    const std::vector<RtlInsn> prev_rtl = out.rpo_blocks[b].rtl_insns;
    const bool folded_di_subreg =
        !gp64 && TryFoldAdjacentDiSubregCopyPairInBlock(&out.rpo_blocks[b].instructions);
    if (folded_di_subreg) {
      touched_blocks.insert(b);
    }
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
  std::vector<std::pair<RtlExpr, RtlExpr>> saved_site_patterns(unpacked_sites.size());
  std::vector<bool> has_saved_site_patterns(unpacked_sites.size(), false);
  for (size_t si = 0; si < unpacked_sites.size(); ++si) {
    const UnpackedDelaySlotSite& site = unpacked_sites[si];
    if (site.block_idx < out.rpo_blocks.size() &&
        out.rpo_blocks[site.block_idx].instructions.size() == site.orig_block_size &&
        site.slot_idx < site.head_idx && site.head_idx < site.orig_block_size) {
      auto sp = ParsePatternAndNotes(out.rpo_blocks[site.block_idx].instructions[site.slot_idx]);
      auto hp = ParsePatternAndNotes(out.rpo_blocks[site.block_idx].instructions[site.head_idx]);
      if (sp.ok() && hp.ok()) {
        saved_site_patterns[si] = {std::move(sp->pattern), std::move(hp->pattern)};
        has_saved_site_patterns[si] = true;
      }
    }
  }
  const bool recombined_bare_si =
      RecombineReorgSplitIdioms(&out, profile, unpacked_epilogue_delay_idx, &touched_blocks);
  // `RecombineReorgSplitIdioms` may fold multi-insn idioms or splice invisible
  // `REG_LIBCALL` `(clobber (reg:DI ...))` markers anywhere in a block (before,
  // after, or both sides of an unpacked delay-slot site, including balanced
  // `delta == 0` edits). Remap each site against `saved_site_patterns` in order:
  // unchanged indices, uniform `delta`-shifted indices, or a unique gap-preserving
  // match; invalidate (`orig_block_size = 0`) if no unique match exists.
  for (size_t si = 0; si < unpacked_sites.size(); ++si) {
    if (!has_saved_site_patterns[si]) continue;
    UnpackedDelaySlotSite& site = unpacked_sites[si];
    const auto& blk_insns = out.rpo_blocks[site.block_idx].instructions;
    auto matches_pair = [&](size_t s_idx, size_t h_idx) -> bool {
      if (s_idx >= h_idx || h_idx >= blk_insns.size()) return false;
      auto sp = ParsePatternAndNotes(blk_insns[s_idx]);
      auto hp = ParsePatternAndNotes(blk_insns[h_idx]);
      return sp.ok() && hp.ok() && sp->pattern == saved_site_patterns[si].first &&
             hp->pattern == saved_site_patterns[si].second;
    };
    if (matches_pair(site.slot_idx, site.head_idx)) {
      site.orig_block_size = blk_insns.size();
      continue;
    }
    const ptrdiff_t delta =
        static_cast<ptrdiff_t>(blk_insns.size()) - static_cast<ptrdiff_t>(site.orig_block_size);
    const ptrdiff_t new_slot = static_cast<ptrdiff_t>(site.slot_idx) + delta;
    const ptrdiff_t new_head = static_cast<ptrdiff_t>(site.head_idx) + delta;
    if (new_slot >= 0 && new_head > new_slot &&
        matches_pair(static_cast<size_t>(new_slot), static_cast<size_t>(new_head))) {
      site.slot_idx = static_cast<size_t>(new_slot);
      site.head_idx = static_cast<size_t>(new_head);
      site.orig_block_size = blk_insns.size();
      continue;
    }
    const size_t gap = site.head_idx - site.slot_idx;
    size_t match_count = 0;
    size_t unique_ns = 0;
    for (size_t ns = 0; ns + gap < blk_insns.size(); ++ns) {
      if (matches_pair(ns, ns + gap)) {
        unique_ns = ns;
        if (++match_count > 1) break;
      }
    }
    if (match_count == 1) {
      site.slot_idx = unique_ns;
      site.head_idx = unique_ns + gap;
      site.orig_block_size = blk_insns.size();
    } else {
      site.orig_block_size = 0;
    }
  }
  SinkForwardStolenCallDelaySlotsForDeadNotes(&out, &unpacked_sites, profile, mm, gp64, fp64);
  ResolvePostReloadConstZeroRegDeadNotes(&out, profile);
  RestoreFallthroughRelaxedZeroDeadInsns(&out, preserved_ft_zero_dead);
  if (flags.RunsSched1() || flags.RunsSched2()) {
    const bool moved_delay_slot =
        SelectSchedAchievableDelaySlotPositions(&out, unpacked_sites, profile, flags, mm, gp64,
                                                fp64, assignments, choice_id_prefix, out_choices);
    if (flags.RunsSched2() && !gp64 && !touched_blocks.empty()) {
      // Mirrors `optabs.c:2487-2523`, `final.c:1548-1550`, `sched.c:2373-2704`:
      // align invisible `CLOBBER`/`USE` markers on blocks touched by Stage 1
      // after delay-slot positioning, matching the exact Gate-3 alignment contract.
      RealignNoConflictClobbersForSched2(&out, gp64, fp64, &profile, &touched_blocks);
    }
    if (recombined_bare_si && moved_delay_slot) {
      // `RecombineReorgSplitIdioms` ran `SynthesizePostReloadMemRegEquivNotes`
      // after unpacking `SEQUENCE`s but before `SelectSchedAchievableDelaySlotPositions`
      // repositioned delay slots and transferred `REG_DEAD` onto stores. Re-synthesize
      // now against the finalized post-delay-slot order (`local-alloc.c:990-1000`).
      SynthesizePostReloadMemRegEquivNotes(&out, profile);
    }
    if (flags.RunsSched1()) {
      // Re-canonicalize `REG_DEAD`/`REG_UNUSED` order after resolving delay-slot
      // `(const_int 0)` datums when `sched1` (`sched.c:2779-3018, 3573`) produced
      // the pre-reload `REG_DEAD` notes.
      CanonicalizeCfgLivenessNoteOrder(&out, profile, /*sched_note_order=*/true,
                                       /*reload_completed=*/true);
    }
  } else if (flags.opt_level > 0) {
    ReorderO1JumpDelaySlots(&out, &unpacked_sites, profile, gp64, fp64);
    if (flags.RunsDbrSchedule() && !flags.SplitsMultiInsnMovesBeforeDbr()) {
      (void)RecombineO1ReorgSplitLargeInts(&out, unpacked_sites, mm);
    }
    bool moved_delay_slot = false;
    if (flags.RunsDbrSchedule() && (out_choices != nullptr || !assignments.empty())) {
      moved_delay_slot =
          SelectSchedAchievableDelaySlotPositions(&out, unpacked_sites, profile, flags, mm, gp64,
                                                  fp64, assignments, choice_id_prefix, out_choices);
    }
    if (recombined_bare_si && moved_delay_slot) {
      SynthesizePostReloadMemRegEquivNotes(&out, profile);
    }
  }

  const auto final_preds = BuildPredecessors(out);
  for (size_t b = 0; b < out.rpo_blocks.size(); ++b) {
    out.rpo_blocks[b].id = static_cast<uint32_t>(b);
    out.rpo_blocks[b].predecessors = final_preds[b];
  }
  if (out_provenance != nullptr) {
    *out_provenance = std::move(prov);
  }
  return out;
}

RtlControlFlowGraph InvertFillSimpleDelaySlots(const RtlControlFlowGraph& dbr_simple_cfg_x,
                                               const CompilationProfile& profile) {
  return InvertFillSimpleDelaySlotsWithChoices(dbr_simple_cfg_x, profile, /*assignments=*/{},
                                               /*choice_id_prefix=*/0, /*out_choices=*/nullptr,
                                               /*out_provenance=*/nullptr);
}

RtlControlFlowGraph InvertFillSimpleDelaySlots(const RtlControlFlowGraph& dbr_simple_cfg_x) {
  const CompilationProfile default_profile{.optimize_level = 2};
  return InvertFillSimpleDelaySlots(dbr_simple_cfg_x, default_profile);
}

}  // namespace rom_nom_nom::lifter
