#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/btree_set.h"
#include "absl/strings/str_cat.h"
#include "core/compiler_flags.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/hard_reg_dataflow.h"
#include "lifter/mips_reg_alloc_common.h"
#include "lifter/pipeline_search.h"
#include "lifter/rtl_liveness.h"
#include "lifter/sched_model.h"
#include "lifter/sched_stage0_attribution.h"
#include "lifter/sched_stage0_post_reload_internal.h"

namespace rom_nom_nom::lifter::sched_model::stage0_internal {
namespace {

using RegMask = HardRegMask;

bool IsStage0AnnulledUntakenTailSlot(const RtlControlFlowGraph& cfg,
                                     const std::vector<Stage0BlockParsed>& all_bp, size_t blk_i,
                                     const Stage0StepRef& st) {
  return st.in_slot && st.insn_idx + 1 == cfg.rpo_blocks[blk_i].instructions.size() &&
         cfg.rpo_blocks[blk_i].successors.size() >= 2 &&
         all_bp[blk_i].seq_head_wraps[st.insn_idx].op == RtlOp::kJumpInsn &&
         all_bp[blk_i].seq_head_wraps[st.insn_idx].flags.unchanging &&
         all_bp[blk_i].seq_slot_wraps[st.insn_idx].flags.in_struct;
}

bool IsStage0ReorgOppositeReturnSlotComp(const RtlControlFlowGraph& cfg, size_t b,
                                         const RtlExpr& slot_pat) {
  const size_t nb = cfg.rpo_blocks.size();
  if (b == 0 || b + 1 != nb || cfg.rpo_blocks[b].has_label ||
      !cfg.rpo_blocks[b].successors.empty() || !slot_pat.IsSet() || !slot_pat.SetDest().IsReg()) {
    return false;
  }
  const RtlBasicBlock& prev_blk = cfg.rpo_blocks[b - 1];
  if (prev_blk.instructions.empty() ||
      std::find(prev_blk.successors.begin(), prev_blk.successors.end(), b) ==
          prev_blk.successors.end()) {
    return false;
  }
  auto prev_seq = ParsePatternAndNotes(prev_blk.instructions.back());
  if (!prev_seq.ok() || prev_seq->pattern.op != RtlOp::kSequence ||
      prev_seq->pattern.children.size() != 2 || prev_seq->pattern.children[0].flags.unchanging) {
    return false;
  }
  auto jump_pn = RtlPatternAndNotes::FromSequenceSubInsn(prev_seq->pattern.children[0]);
  auto eager_pn = RtlPatternAndNotes::FromSequenceSubInsn(prev_seq->pattern.children[1]);
  if (!jump_pn.ok() || !eager_pn.ok() || !jump_pn->pattern.IsSet() ||
      jump_pn->pattern.SetDest().op != RtlOp::kPc ||
      jump_pn->pattern.SetSrc().op != RtlOp::kIfThenElse || !eager_pn->pattern.IsSet() ||
      !eager_pn->pattern.SetDest().IsReg()) {
    return false;
  }
  const int hr = slot_pat.SetDest().RegNo();
  if (eager_pn->pattern.SetDest().RegNo() != hr ||
      eager_pn->pattern.SetDest().mode != slot_pat.SetDest().mode) {
    return false;
  }
  const RtlExpr& esrc = eager_pn->pattern.SetSrc();
  const RtlExpr& ssrc = slot_pat.SetSrc();
  if ((esrc.op != RtlOp::kPlus && esrc.op != RtlOp::kMinus) ||
      (ssrc.op != RtlOp::kPlus && ssrc.op != RtlOp::kMinus) || esrc.children.size() != 2 ||
      ssrc.children.size() != 2 || !esrc.children[0].IsReg() || !ssrc.children[0].IsReg() ||
      esrc.children[0].RegNo() != hr || ssrc.children[0].RegNo() != hr) {
    return false;
  }
  if (esrc.children[1].IsConstInt() && ssrc.children[1].IsConstInt()) {
    return (esrc.op == ssrc.op && esrc.children[1].int_val == -ssrc.children[1].int_val) ||
           (esrc.op != ssrc.op && esrc.children[1].int_val == ssrc.children[1].int_val);
  }
  if (esrc.op != ssrc.op) {
    RtlExpr erhs = esrc.children[1];
    RtlExpr srhs = ssrc.children[1];
    auto strip_flags = [](RtlExpr& n) { n.flags = RtlFlags{}; };
    erhs.Mutate(strip_flags);
    srhs.Mutate(strip_flags);
    return erhs == srhs;
  }
  return false;
}

bool HasStage0BlockingLibcallOrRetval(const Stage0StepRef& st, const HardRegDataflowResult& df,
                                      RegMask mask) {
  if (!HasStage0LibcallOrRetvalNote(st)) return false;
  // Mirrors `optabs.c:2441, 2487-2525` (`emit_no_conflict_block`): a standalone
  // `(clobber (reg:DI dh))` with `REG_LIBCALL` is a non-call extend marker that
  // only constrains `dh..dh+1`, never disjoint hard registers.
  if (st.pn->pattern.op != RtlOp::kClobber) return true;
  if (st.pn->pattern.children.empty() || !st.pn->pattern.children[0].IsHardReg()) return true;
  const RtlExpr& cl = st.pn->pattern.children[0];
  return (HardRegBitMask(cl.RegNo(), cl.mode, df.gp64, df.fp64) & mask) != 0;
}

void ComputeStage0EntryAbiArgUnmodifiedReach(const RtlControlFlowGraph& cfg,
                                             const HardRegDataflowResult& df,
                                             const std::vector<Stage0BlockParsed>& all_bp,
                                             const std::vector<std::vector<size_t>>& block_preds,
                                             RegMask hr_m, std::vector<bool>* any_unmod_in,
                                             std::vector<bool>* any_unmod_out,
                                             std::vector<bool>* all_unmod_in) {
  const size_t nb = cfg.rpo_blocks.size();
  std::vector<bool> block_no_def(nb, true);
  for (size_t x = 0; x < nb; ++x) {
    for (const Stage0StepRef& st : all_bp[x].steps) {
      const HardRegElemSummary es = SummarizeStage0Step(st, df);
      if ((es.defs & hr_m) != 0 || HasStage0BlockingLibcallOrRetval(st, df, hr_m)) {
        block_no_def[x] = false;
        break;
      }
    }
  }
  any_unmod_in->assign(nb, false);
  any_unmod_out->assign(nb, false);
  if (nb == 0 || !block_preds[0].empty()) {
    all_unmod_in->assign(nb, false);
    return;
  }
  (*any_unmod_in)[0] = true;
  (*any_unmod_out)[0] = block_no_def[0];
  bool chg = true;
  while (chg) {
    chg = false;
    for (size_t x = 1; x < nb; ++x) {
      bool in_v = false;
      for (size_t pred : block_preds[x]) {
        if ((*any_unmod_out)[pred]) {
          in_v = true;
          break;
        }
      }
      const bool out_v = in_v && block_no_def[x];
      if (in_v != (*any_unmod_in)[x] || out_v != (*any_unmod_out)[x]) {
        (*any_unmod_in)[x] = in_v;
        (*any_unmod_out)[x] = out_v;
        chg = true;
      }
    }
  }
  all_unmod_in->assign(nb, true);
  std::vector<bool> all_unmod_out(nb, false);
  for (size_t x = 0; x < nb; ++x) {
    if (x > 0 && block_preds[x].empty()) (*all_unmod_in)[x] = false;
    all_unmod_out[x] = (*all_unmod_in)[x] && block_no_def[x];
  }
  chg = true;
  while (chg) {
    chg = false;
    for (size_t x = 1; x < nb; ++x) {
      bool in_v = !block_preds[x].empty();
      for (size_t pred : block_preds[x]) {
        if (!all_unmod_out[pred]) {
          in_v = false;
          break;
        }
      }
      const bool out_v = in_v && block_no_def[x];
      if (in_v != (*all_unmod_in)[x] || out_v != all_unmod_out[x]) {
        (*all_unmod_in)[x] = in_v;
        all_unmod_out[x] = out_v;
        chg = true;
      }
    }
  }
}

struct Stage0RmwCtx {
  const RtlControlFlowGraph& cfg;
  const HardRegDataflowResult& df;
  const CompilationProfile& profile;
  size_t b = 0;
  const std::vector<Stage0BlockParsed>& all_bp;
  const std::vector<HardRegElemSummary>& esums;
  const std::vector<RegMask>& live_after_step;
  const absl::btree_set<int64_t>& caller_save_offsets;
  const absl::btree_set<int64_t>& proven_spill_offsets;
  RegMask fixed_mask = 0;
  std::vector<std::vector<size_t>> block_preds;
  Stage0BlockParsed* blk_parsed = nullptr;
  std::vector<RegMask>* attached_rmw_dead = nullptr;
  bool* any_dead_attached = nullptr;

  const std::vector<Stage0StepRef>& StepsOf(size_t blk) const {
    return (blk == b) ? blk_parsed->steps : all_bp[blk].steps;
  }

  HardRegElemSummary SummaryOf(size_t blk, size_t idx) const {
    return (blk == b) ? esums[idx] : SummarizeStage0Step(all_bp[blk].steps[idx], df);
  }

  bool IsSpillOrCsLoadExpr(const RtlExpr& src) const {
    int64_t off = 0, sz = 0;
    return ExtractStage0SpMem(src, &off, &sz) &&
           (caller_save_offsets.contains(off) ||
            ResolveProvenBigEndianSpillOffset(off, sz, proven_spill_offsets, df.gp64).has_value());
  }

  bool IsSpillOutputReloadBeforeStep(size_t def_step, size_t use_step, int hr,
                                     RtlMachineMode mode) const {
    const auto& steps = blk_parsed->steps;
    for (size_t q = def_step + 1; q < use_step; ++q) {
      const RtlExpr& qpat = steps[q].pn->pattern;
      if (qpat.IsSet() && qpat.SetSrc().IsHardReg() && qpat.SetSrc().RegNo() == hr &&
          qpat.SetSrc().mode == mode) {
        int64_t off = 0, sz = 0;
        if (ExtractStage0SpMem(qpat.SetDest(), &off, &sz) &&
            ResolveProvenBigEndianSpillOffset(off, sz, proven_spill_offsets, df.gp64).has_value()) {
          return true;
        }
      }
    }
    return false;
  }

  bool IsUnpackedAnnulledFallthroughTailInDbr(size_t s) const {
    const auto& steps = blk_parsed->steps;
    const size_t ns = steps.size();
    const size_t nb = cfg.rpo_blocks.size();
    if (cfg.pass != RtlPassKind::kDbr || steps[s].in_slot || s + 1 != ns || b == 0 || b + 1 >= nb ||
        cfg.rpo_blocks[b].has_label || cfg.rpo_blocks[b].successors.size() != 1 ||
        cfg.rpo_blocks[b].successors[0] != b + 1) {
      return false;
    }
    const RtlExpr& pat = steps[s].pn->pattern;
    if (!pat.IsSet() || IsAnyControlTransferPattern(pat) || esums[s].is_call) return false;
    bool bad_mem_or_vol = false;
    pat.Visit([&](const RtlExpr& n) {
      if (n.flags.volatil || (n.op == RtlOp::kMem && &n != &pat.SetDest())) bad_mem_or_vol = true;
    });
    if (bad_mem_or_vol) return false;
    const auto& prev_succs = cfg.rpo_blocks[b - 1].successors;
    if (prev_succs.size() != 2 || ((prev_succs[0] != b + 1 || prev_succs[1] != b) &&
                                   (prev_succs[0] != b || prev_succs[1] != b + 1))) {
      return false;
    }
    const Stage0BlockParsed& prev_bp = all_bp[b - 1];
    if (prev_bp.is_seq.empty() || !prev_bp.is_seq.back()) return false;
    return prev_bp.seq_head_wraps.back().op == RtlOp::kJumpInsn &&
           prev_bp.seq_head_wraps.back().flags.unchanging &&
           prev_bp.seq_slot_wraps.back().flags.in_struct;
  }

  void AttachDeadNote(size_t s, int hr, const RtlExpr& datum) const {
    auto& steps = blk_parsed->steps;
    const size_t ns = steps.size();
    const size_t nb = cfg.rpo_blocks.size();
    const RtlExpr& pat = steps[s].pn->pattern;
    if (steps[s].in_slot) {
      const bool has_seq_head = s + 1 < ns && steps[s + 1].insn_idx == steps[s].insn_idx;
      const bool slot_in_struct = blk_parsed->seq_slot_wraps[steps[s].insn_idx].flags.in_struct;
      RegMask after_mask = live_after_step[s];
      if (has_seq_head && esums[s + 1].is_call) {
        const RegMask hr_m = HardRegBitMask(hr, datum.mode, df.gp64, df.fp64);
        after_mask = (live_after_step[s + 1] & ~esums[s + 1].defs) | (esums[s + 1].uses & ~hr_m);
      } else if (slot_in_struct && has_seq_head && cfg.rpo_blocks[b].successors.size() == 2 &&
                 b + 1 < nb) {
        RegMask taken_live = df.can_exit[b] ? df.live_at_exit : RegMask{0};
        for (size_t sb : cfg.rpo_blocks[b].successors) {
          if (sb != b + 1 && sb < nb) taken_live |= df.live_in[sb];
        }
        after_mask = taken_live;
      }
      const RegMask non_set_dying = esums[s].uses & ~esums[s].defs & ~after_mask & ~fixed_mask;
      size_t non_set_dying_notes = 0;
      RegMask rem = non_set_dying;
      while (rem != 0) {
        int r = 0;
        while (((rem >> r) & RegMask{1}) == 0) ++r;
        RtlMachineMode m = RtlMachineMode::kSi;
        pat.Visit([&](const RtlExpr& n) {
          if (n.IsHardReg() && n.RegNo() == r) m = n.mode;
        });
        const RegMask rm = HardRegBitMask(r, m, df.gp64, df.fp64);
        rem &= ~rm;
        if (!IsLiveGprCrossBankFprReloadStep(steps, esums, df, s, r, m, rm, after_mask)) {
          ++non_set_dying_notes;
        }
      }
      if (CountConstZeroRegDeadNotes(steps[s].pn->reg_notes) <= non_set_dying_notes) {
        steps[s].pn->reg_notes.push_back(RtlRegNote{
            .kind = RtlMachineMode::kRegDead,
            .list_op = RtlOp::kExprList,
            .datum = RtlExpr::MakeConstInt(0),
        });
        blk_parsed->dirty[steps[s].insn_idx] = true;
        if (attached_rmw_dead != nullptr && s < attached_rmw_dead->size()) {
          (*attached_rmw_dead)[s] |= HardRegBitMask(hr, datum.mode, df.gp64, df.fp64);
        }
        if (any_dead_attached != nullptr) *any_dead_attached = true;
      }
    } else if (IsUnpackedAnnulledFallthroughTailInDbr(s)) {
      if (CountConstZeroRegDeadNotes(steps[s].pn->reg_notes) == 0) {
        steps[s].pn->reg_notes.push_back(RtlRegNote{
            .kind = RtlMachineMode::kRegDead,
            .list_op = RtlOp::kExprList,
            .datum = RtlExpr::MakeConstInt(0),
        });
        blk_parsed->dirty[steps[s].insn_idx] = true;
        if (attached_rmw_dead != nullptr && s < attached_rmw_dead->size()) {
          (*attached_rmw_dead)[s] |= HardRegBitMask(hr, datum.mode, df.gp64, df.fp64);
        }
        if (any_dead_attached != nullptr) *any_dead_attached = true;
      }
    } else if (!HasRegNote(steps[s].pn->reg_notes, RtlMachineMode::kRegDead, hr)) {
      auto read_preorder_idx = [&](const RtlExpr& note_datum) -> int {
        int cur = 0;
        int hit = -1;
        auto walk_reads = [&](const auto& self, const RtlExpr& e, bool is_set_dst) -> void {
          if (hit >= 0) return;
          if (e.op == RtlOp::kSet && e.children.size() == 2) {
            if (e.children[0].op == RtlOp::kMem) self(self, e.children[0], false);
            self(self, e.children[1], false);
            return;
          }
          if (e.op == RtlOp::kClobber) {
            if (!e.children.empty() && e.children[0].op == RtlOp::kMem) {
              self(self, e.children[0], false);
            }
            return;
          }
          if (!is_set_dst && e.IsHardReg() && !e.IsArgPointerReg()) {
            if (note_datum.IsHardReg() && !note_datum.IsArgPointerReg() &&
                e.RegNo() == note_datum.RegNo()) {
              hit = cur;
              return;
            }
            ++cur;
            return;
          }
          for (const RtlExpr& ch : e.children) self(self, ch, is_set_dst);
        };
        walk_reads(walk_reads, pat, false);
        if (hit >= 0) return hit;
        for (size_t rev = s; rev > 0; --rev) {
          const RtlExpr& ppat = steps[rev - 1].pn->pattern;
          if (ppat.IsSet() && ppat.SetDest().IsHardReg() && !ppat.SetDest().IsArgPointerReg() &&
              ppat.SetSrc() == note_datum) {
            cur = 0;
            hit = -1;
            const RtlExpr proxy = ppat.SetDest();
            auto walk_proxy = [&](const auto& self, const RtlExpr& e) -> void {
              if (hit >= 0) return;
              if (e.op == RtlOp::kSet && e.children.size() == 2) {
                if (e.children[0].op == RtlOp::kMem) self(self, e.children[0]);
                self(self, e.children[1]);
                return;
              }
              if (e.op == RtlOp::kClobber) return;
              if (e.IsHardReg() && !e.IsArgPointerReg()) {
                if (e.RegNo() == proxy.RegNo()) {
                  hit = cur;
                  return;
                }
                ++cur;
                return;
              }
              for (const RtlExpr& ch : e.children) self(self, ch);
            };
            walk_proxy(walk_proxy, pat);
            if (hit >= 0) return hit;
            break;
          }
        }
        return 10000;
      };
      auto& notes = steps[s].pn->reg_notes;
      const int my_ord = read_preorder_idx(datum);
      // Mirrors `flow.c:2100-2134, 2506-2515` (`mark_set_1` `REG_UNUSED` +
      // `mark_used_regs` `REG_DEAD`): keep `REG_DEAD` notes in ascending
      // read-operand preorder even when a `PARALLEL` insn already carries a
      // leading `REG_UNUSED` note ahead of an existing `REG_DEAD` note.
      auto ins_it = notes.begin();
      bool found_gt = false;
      auto last_dead_it = notes.end();
      for (auto it = notes.begin(); it != notes.end(); ++it) {
        if (it->kind == RtlMachineMode::kRegDead) {
          if (read_preorder_idx(it->datum) > my_ord) {
            ins_it = it;
            found_gt = true;
            break;
          }
          last_dead_it = it;
        }
      }
      if (!found_gt && last_dead_it != notes.end()) {
        ins_it = std::next(last_dead_it);
      }
      notes.insert(ins_it, RtlRegNote{
                               .kind = RtlMachineMode::kRegDead,
                               .list_op = RtlOp::kExprList,
                               .datum = datum,
                           });
      blk_parsed->dirty[steps[s].insn_idx] = true;
      if (attached_rmw_dead != nullptr && s < attached_rmw_dead->size()) {
        (*attached_rmw_dead)[s] |= HardRegBitMask(hr, datum.mode, df.gp64, df.fp64);
      }
      if (any_dead_attached != nullptr) *any_dead_attached = true;
    }
  }
};

std::vector<bool> ComputeTransitiveForbidMergeOut(const Stage0RmwCtx& ctx, size_t start_b, int hr,
                                                  RtlMachineMode mode, RegMask hr_m,
                                                  const std::vector<bool>& base_forbid) {
  const size_t nb = ctx.cfg.rpo_blocks.size();
  std::vector<bool> forbid = base_forbid;
  bool changed = true;
  while (changed) {
    changed = false;
    for (size_t u = 0; u < nb; ++u) {
      if (u == start_b || forbid[u] || (ctx.df.live_in[u] & hr_m) == 0 ||
          (ctx.df.live_out[u] & hr_m) == 0) {
        continue;
      }
      bool has_forbid_pred = false;
      for (size_t pred : ctx.block_preds[u]) {
        if (pred != start_b && forbid[pred]) {
          has_forbid_pred = true;
          break;
        }
      }
      if (!has_forbid_pred) continue;
      const auto& u_steps = ctx.StepsOf(u);
      RegMask killed_mask = 0;
      for (size_t si = 0; si < u_steps.size(); ++si) {
        const Stage0StepRef& st = u_steps[si];
        if (IsStage0AnnulledUntakenTailSlot(ctx.cfg, ctx.all_bp, u, st)) continue;
        const HardRegElemSummary ses = ctx.SummaryOf(u, si);
        if ((ses.defs & hr_m) == 0) continue;
        const RtlExpr* ss = ExtractStage0SingleSet(st.pn->pattern);
        int dst_r = -1;
        RtlMachineMode dst_m = RtlMachineMode::kVoid;
        RtlMachineMode inner_m = RtlMachineMode::kVoid;
        bool dst_clean = false;
        if (ss != nullptr) {
          if (ss->SetDest().IsHardReg()) {
            dst_r = ss->SetDest().RegNo();
            dst_m = ss->SetDest().mode;
            dst_clean = !ss->SetDest().flags.volatil && !ss->SetDest().flags.integrated;
          } else if (ss->SetDest().IsSubreg() && !ss->SetDest().children.empty() &&
                     ss->SetDest().children[0].IsHardReg()) {
            const RtlExpr& inner = ss->SetDest().children[0];
            dst_r = inner.RegNo() + static_cast<int>(ss->SetDest().int_val);
            dst_m = ss->SetDest().mode;
            if (ss->SetDest().int_val == 0) {
              inner_m = inner.mode;
            }
            dst_clean = !inner.flags.volatil && !inner.flags.integrated;
          }
        }
        const RegMask def_overlap = ses.defs & hr_m;
        const bool word_in_place = !ses.is_call && def_overlap != 0 &&
                                   (ses.uses & def_overlap) == def_overlap && dst_clean &&
                                   dst_r >= 0 &&
                                   !HasRegNote(st.pn->reg_notes, RtlMachineMode::kRegDead, dst_r) &&
                                   !HasRegNote(st.pn->reg_notes, RtlMachineMode::kRegDead, hr);
        const bool in_place =
            word_in_place &&
            (((def_overlap == hr_m) && dst_r == hr && (dst_m == mode || inner_m == mode)) ||
             (def_overlap != hr_m &&
              (HardRegBitMask(dst_r, dst_m, ctx.df.gp64, ctx.df.fp64) & hr_m) == def_overlap));
        if (!in_place) {
          killed_mask |= def_overlap;
          if ((hr_m & ~killed_mask) == 0) break;
        }
      }
      if ((hr_m & ~killed_mask) != 0) {
        forbid[u] = true;
        changed = true;
      }
    }
  }
  return forbid;
}

bool IsStage0UnpinnedOutWebFromStep(const Stage0RmwCtx& ctx, size_t start_b, size_t s_after, int hr,
                                    RtlMachineMode mode, RegMask hr_m, bool require_global,
                                    const std::vector<bool>* forbid_merge_unmod_out) {
  const size_t nb = ctx.cfg.rpo_blocks.size();
  const auto& start_steps = ctx.StepsOf(start_b);
  bool killed_in_start = false;
  bool saw_read = false;
  for (size_t k = s_after; k < start_steps.size(); ++k) {
    const Stage0StepRef& kst = start_steps[k];
    const HardRegElemSummary kes = ctx.SummaryOf(start_b, k);
    if (HasStage0BlockingLibcallOrRetval(kst, ctx.df, hr_m) ||
        (kes.is_call && (kes.uses & hr_m) != 0)) {
      return false;
    }
    if ((kes.uses & hr_m) != 0) {
      if (!HasStage0OnlyUnpinnedReadsOfMask(kst.pn->pattern, ctx.df, hr, mode, hr_m)) return false;
      saw_read = true;
    }
    if ((kes.defs & hr_m) != 0) {
      if ((kes.defs & hr_m) == hr_m && (kes.uses & hr_m) != 0 &&
          !HasRegNote(kst.pn->reg_notes, RtlMachineMode::kRegDead, hr)) {
        const RtlExpr* ss = ExtractStage0SingleSet(kst.pn->pattern);
        if (ss != nullptr && ss->SetDest().IsHardReg() && ss->SetDest().RegNo() == hr &&
            ss->SetDest().mode == mode && !ss->SetDest().flags.volatil &&
            !ss->SetDest().flags.integrated) {
          continue;
        }
      }
      if (require_global) return false;
      killed_in_start = true;
      break;
    }
  }
  if (killed_in_start) return !require_global && saw_read;
  std::vector<bool> trans_forbid;
  if (forbid_merge_unmod_out != nullptr) {
    trans_forbid =
        ComputeTransitiveForbidMergeOut(ctx, start_b, hr, mode, hr_m, *forbid_merge_unmod_out);
  }
  bool live_at_other_succ = false;
  std::vector<size_t> q;
  std::vector<bool> vis(nb, false);
  ForEachStage0CfgSucc(ctx.cfg.rpo_blocks[start_b], nb, [&](size_t succ) {
    if ((ctx.df.live_in[succ] & hr_m) == 0) return;
    if (succ != start_b) live_at_other_succ = true;
    if (!vis[succ]) {
      vis[succ] = true;
      q.push_back(succ);
    }
  });
  if (require_global && !live_at_other_succ) return false;
  for (size_t qi = 0; qi < q.size(); ++qi) {
    const size_t sb = q[qi];
    if (!trans_forbid.empty()) {
      for (size_t pred : ctx.block_preds[sb]) {
        if (pred != start_b && trans_forbid[pred]) return false;
      }
    }
    const auto& sb_steps = ctx.StepsOf(sb);
    bool killed = false;
    bool killed_taken_only = false;
    for (size_t si = 0; si < sb_steps.size(); ++si) {
      const Stage0StepRef& st = sb_steps[si];
      const HardRegElemSummary ses = ctx.SummaryOf(sb, si);
      const bool annulled_slot = IsStage0AnnulledUntakenTailSlot(ctx.cfg, ctx.all_bp, sb, st);
      if (HasStage0BlockingLibcallOrRetval(st, ctx.df, hr_m) ||
          (ses.is_call && (ses.uses & hr_m) != 0)) {
        return false;
      }
      if ((ses.uses & hr_m) != 0) {
        if (!HasStage0OnlyUnpinnedReadsOfMask(st.pn->pattern, ctx.df, hr, mode, hr_m)) return false;
        saw_read = true;
      }
      if ((ses.defs & hr_m) != 0) {
        if ((ses.defs & hr_m) != hr_m) return false;
        if (annulled_slot) {
          killed_taken_only = true;
          continue;
        }
        if (st.in_slot && ctx.all_bp[sb].seq_slot_wraps[st.insn_idx].flags.in_struct) return false;
        const RtlExpr* ss = ExtractStage0SingleSet(st.pn->pattern);
        const bool in_place_rmw = (ses.uses & hr_m) != 0 && ss != nullptr &&
                                  ss->SetDest().IsHardReg() && ss->SetDest().RegNo() == hr &&
                                  ss->SetDest().mode == mode && !ss->SetDest().flags.volatil &&
                                  !ss->SetDest().flags.integrated;
        if (!in_place_rmw) {
          killed = true;
          break;
        }
      }
    }
    if (!killed) {
      if (ctx.df.can_exit[sb] && (hr == 2 || hr == 32) &&
          HasStage0DeletedSharedReturnMoveWitness(ctx.cfg, ctx.profile, hr, mode)) {
        saw_read = true;
      }
      ForEachStage0CfgSucc(ctx.cfg.rpo_blocks[sb], nb, [&](size_t nx) {
        if (killed_taken_only && nx != sb + 1) return;
        if ((ctx.df.live_in[nx] & hr_m) != 0 && !vis[nx]) {
          vis[nx] = true;
          q.push_back(nx);
        }
      });
    }
  }
  return saw_read;
}

bool Stage0DefReachesPinnedCallArgUse(const Stage0RmwCtx& ctx, size_t def_b, size_t def_step,
                                      RegMask hr_m) {
  const size_t nb = ctx.cfg.rpo_blocks.size();
  const auto& def_steps = ctx.StepsOf(def_b);
  const bool def_is_annulled_slot =
      def_step < def_steps.size() &&
      IsStage0AnnulledUntakenTailSlot(ctx.cfg, ctx.all_bp, def_b, def_steps[def_step]);
  bool killed_in_def_b = false;
  bool killed_taken_only = false;
  for (size_t k = def_step + 1; k < def_steps.size(); ++k) {
    const HardRegElemSummary kes = ctx.SummaryOf(def_b, k);
    if (kes.is_call && (kes.uses & hr_m) != 0) return true;
    if ((kes.defs & hr_m) != 0) {
      if (IsStage0AnnulledUntakenTailSlot(ctx.cfg, ctx.all_bp, def_b, def_steps[k])) {
        killed_taken_only = true;
        continue;
      }
      killed_in_def_b = true;
      break;
    }
  }
  if (killed_in_def_b) return false;
  std::vector<size_t> q;
  std::vector<bool> vis(nb, false);
  ForEachStage0CfgSucc(ctx.cfg.rpo_blocks[def_b], nb, [&](size_t succ) {
    if (def_is_annulled_slot && succ == def_b + 1) return;
    if (killed_taken_only && succ != def_b + 1) return;
    if ((ctx.df.live_in[succ] & hr_m) != 0 && !vis[succ]) {
      vis[succ] = true;
      q.push_back(succ);
    }
  });
  for (size_t qi = 0; qi < q.size(); ++qi) {
    const size_t sb = q[qi];
    const auto& sb_steps = ctx.StepsOf(sb);
    bool killed = false;
    bool sb_killed_taken_only = false;
    for (size_t si = 0; si < sb_steps.size(); ++si) {
      const HardRegElemSummary ses = ctx.SummaryOf(sb, si);
      if (ses.is_call && (ses.uses & hr_m) != 0) return true;
      if ((ses.defs & hr_m) != 0) {
        if (IsStage0AnnulledUntakenTailSlot(ctx.cfg, ctx.all_bp, sb, sb_steps[si])) {
          sb_killed_taken_only = true;
          continue;
        }
        killed = true;
        break;
      }
    }
    if (!killed) {
      ForEachStage0CfgSucc(ctx.cfg.rpo_blocks[sb], nb, [&](size_t nx) {
        if (sb_killed_taken_only && nx != sb + 1) return;
        if ((ctx.df.live_in[nx] & hr_m) != 0 && !vis[nx]) {
          vis[nx] = true;
          q.push_back(nx);
        }
      });
    }
  }
  return false;
}

const RtlExpr& UnwrapParadoxicalSubwordSetDest(const RtlExpr& raw_dst) {
  if (raw_dst.op == RtlOp::kSubreg && raw_dst.int_val == 0 && raw_dst.children.size() == 1 &&
      raw_dst.children[0].IsHardReg() && !raw_dst.children[0].IsArgPointerReg()) {
    const RtlMachineMode inner = raw_dst.children[0].mode;
    if ((raw_dst.mode == RtlMachineMode::kSi &&
         (inner == RtlMachineMode::kQi || inner == RtlMachineMode::kHi)) ||
        (raw_dst.mode == RtlMachineMode::kDi &&
         (inner == RtlMachineMode::kQi || inner == RtlMachineMode::kHi ||
          inner == RtlMachineMode::kSi))) {
      return raw_dst.children[0];
    }
  }
  return raw_dst;
}

bool HasStage0UnpinnedGlobalInWeb(const Stage0RmwCtx& ctx, size_t target_b, int hr,
                                  RtlMachineMode req_mode, RegMask hr_m,
                                  bool* out_all_narrow_mem_loads = nullptr,
                                  std::vector<bool>* out_in_web_blocks = nullptr,
                                  bool* out_all_lui_hi_defs = nullptr) {
  const size_t nb = ctx.cfg.rpo_blocks.size();
  if (out_all_narrow_mem_loads != nullptr) *out_all_narrow_mem_loads = true;
  if (out_in_web_blocks != nullptr) out_in_web_blocks->assign(nb, false);
  if (out_all_lui_hi_defs != nullptr) *out_all_lui_hi_defs = true;
  if (target_b == 0 || ctx.block_preds[target_b].empty() ||
      (ctx.df.live_in[target_b] & hr_m) == 0) {
    return false;
  }
  std::vector<std::pair<size_t, bool>> q;
  std::vector<bool> vis_ft(nb, false);
  std::vector<bool> vis_non_ft(nb, false);
  auto enqueue_pred_edge = [&](size_t pred, size_t succ) {
    if (pred >= nb) return;
    const bool is_ft_only_edge =
        (succ == pred + 1 && ctx.cfg.rpo_blocks[pred].successors.size() >= 2);
    if (is_ft_only_edge) {
      if (!vis_ft[pred] && !vis_non_ft[pred]) {
        vis_ft[pred] = true;
        q.emplace_back(pred, true);
      }
    } else if (!vis_non_ft[pred]) {
      vis_non_ft[pred] = true;
      q.emplace_back(pred, false);
    }
  };
  for (size_t pred : ctx.block_preds[target_b]) enqueue_pred_edge(pred, target_b);
  bool saw_def = false;
  std::optional<int64_t> common_lui_val;
  for (size_t qi = 0; qi < q.size(); ++qi) {
    const auto [pb, ft_only] = q[qi];
    if (out_in_web_blocks != nullptr) (*out_in_web_blocks)[pb] = true;
    const auto& pb_steps = ctx.StepsOf(pb);
    // Scan in reverse execution order: in `ParseStage0Blocks`, a non-call
    // `JUMP_INSN` `SEQUENCE` places the delay slot at `idx - 1` and the jump
    // head at `idx`, so reverse execution visits `idx - 1` (slot) before `idx`
    // (jump head).
    std::vector<size_t> rev_order;
    rev_order.reserve(pb_steps.size());
    for (size_t rev = pb_steps.size(); rev > 0; --rev) {
      const size_t idx = rev - 1;
      if (idx > 0 && !pb_steps[idx].in_slot && pb_steps[idx - 1].in_slot &&
          pb_steps[idx - 1].insn_idx == pb_steps[idx].insn_idx && !ctx.SummaryOf(pb, idx).is_call) {
        rev_order.push_back(idx - 1);
        rev_order.push_back(idx);
        --rev;
        continue;
      }
      rev_order.push_back(idx);
    }
    bool stopped = false;
    for (size_t step_idx : rev_order) {
      const Stage0StepRef& pst = pb_steps[step_idx];
      if (ft_only && IsStage0AnnulledUntakenTailSlot(ctx.cfg, ctx.all_bp, pb, pst)) continue;
      const HardRegElemSummary pes = ctx.SummaryOf(pb, step_idx);
      const RtlExpr& ppat = pst.pn->pattern;
      if (pes.is_call && (pes.uses & hr_m) != 0) return false;
      if ((pes.defs & hr_m) != 0) {
        if (pes.is_call || (ft_only && pst.in_slot &&
                            ctx.all_bp[pb].seq_slot_wraps[pst.insn_idx].flags.in_struct)) {
          return false;
        }
        const RtlExpr* ss = ExtractStage0SingleSet(ppat);
        if (ss == nullptr || IsAnyControlTransferPattern(ppat) ||
            HasStage0LibcallOrRetvalNote(pst)) {
          return false;
        }
        const RtlExpr& sdst = UnwrapParadoxicalSubwordSetDest(ss->SetDest());
        if (!sdst.IsHardReg() || sdst.RegNo() != hr || sdst.mode != req_mode ||
            sdst.flags.volatil || sdst.flags.integrated || ctx.IsSpillOrCsLoadExpr(ss->SetSrc())) {
          return false;
        }
        if (out_all_narrow_mem_loads != nullptr) {
          const RtlExpr& ssrc = ss->SetSrc();
          const bool is_narrow_mem =
              (ssrc.op == RtlOp::kZeroExtend || ssrc.op == RtlOp::kSignExtend) &&
              ssrc.children.size() == 1 && ssrc.children[0].op == RtlOp::kMem &&
              (ssrc.children[0].mode == RtlMachineMode::kQi ||
               ssrc.children[0].mode == RtlMachineMode::kHi);
          if (!is_narrow_mem) *out_all_narrow_mem_loads = false;
        }
        if (out_all_lui_hi_defs != nullptr) {
          const RtlExpr& ssrc = ss->SetSrc();
          const bool is_lui_hi = ssrc.IsConstInt() && ssrc.int_val != 0 &&
                                 ssrc.int_val == static_cast<int32_t>(ssrc.int_val) &&
                                 (ssrc.int_val & 0xffff) == 0;
          if (!is_lui_hi) {
            *out_all_lui_hi_defs = false;
          } else if (!common_lui_val.has_value()) {
            common_lui_val = ssrc.int_val;
          } else if (*common_lui_val != ssrc.int_val) {
            *out_all_lui_hi_defs = false;
          }
        }
        if (Stage0DefReachesPinnedCallArgUse(ctx, pb, step_idx, hr_m)) return false;
        saw_def = true;
        if ((pes.uses & hr_m) == 0) {
          stopped = true;
          break;
        }
        if (!HasStage0OnlyUnpinnedReadsOfMask(ppat, ctx.df, hr, req_mode, hr_m)) return false;
        continue;
      }
      if ((pes.uses & hr_m) != 0 &&
          !HasStage0OnlyUnpinnedReadsOfMask(ppat, ctx.df, hr, req_mode, hr_m)) {
        return false;
      }
    }
    if (!stopped) {
      if (ctx.block_preds[pb].empty()) return false;
      for (size_t nx : ctx.block_preds[pb]) enqueue_pred_edge(nx, pb);
    }
  }
  return saw_def;
}

bool CheckStage0LocalOutTail(const Stage0RmwCtx& ctx, size_t blk_idx, size_t start_k, int hr,
                             RtlMachineMode mode, RtlFlags dst_flags, RegMask hr_m,
                             bool is_callee_saved_hr, const RtlExpr* join_slot_pat) {
  const size_t nb = ctx.cfg.rpo_blocks.size();
  const auto& blk_steps = ctx.StepsOf(blk_idx);
  if (start_k == blk_steps.size() && join_slot_pat != nullptr &&
      ctx.cfg.rpo_blocks[blk_idx].successors.size() == 1) {
    const size_t succ = ctx.cfg.rpo_blocks[blk_idx].successors[0];
    if (succ != blk_idx && succ < nb && (ctx.df.live_in[succ] & hr_m) != 0 &&
        ctx.block_preds[succ].size() >= 2) {
      bool all_other_preds_stole_same = true;
      for (size_t pred : ctx.block_preds[succ]) {
        if (pred == blk_idx) continue;
        const auto& psteps = ctx.StepsOf(pred);
        const bool has_stolen_slot =
            psteps.size() >= 2 && psteps[psteps.size() - 2].in_slot &&
            psteps[psteps.size() - 2].insn_idx == psteps.back().insn_idx &&
            ctx.all_bp[pred].seq_slot_wraps[psteps.back().insn_idx].flags.in_struct &&
            psteps[psteps.size() - 2].pn->pattern == *join_slot_pat;
        if (!has_stolen_slot) {
          all_other_preds_stole_same = false;
          break;
        }
      }
      if (all_other_preds_stole_same) {
        return CheckStage0LocalOutTail(ctx, succ, 0, hr, mode, dst_flags, hr_m, is_callee_saved_hr,
                                       /*join_slot_pat=*/nullptr);
      }
    }
  }
  bool saw_local_use = false;
  bool saw_pinned_ret_use = false;
  bool killed_in_blk = false;
  bool w_crosses_call = false;
  bool call_since_start = false;
  for (size_t k = start_k; k < blk_steps.size(); ++k) {
    const Stage0StepRef& kst = blk_steps[k];
    const HardRegElemSummary kes = ctx.SummaryOf(blk_idx, k);
    const RtlExpr& kpat = kst.pn->pattern;
    if (HasStage0LibcallOrRetvalNote(kst) ||
        (kst.in_slot && ctx.all_bp[blk_idx].seq_slot_wraps[kst.insn_idx].flags.in_struct &&
         ((kes.uses | kes.defs) & hr_m) != 0) ||
        (kes.is_call && (kes.uses & hr_m) != 0)) {
      return false;
    }
    if ((kes.uses & hr_m) != 0) {
      const RtlExpr* kss = ExtractStage0SingleSet(kpat);
      const bool is_ret_copy =
          kss != nullptr && kss->SetDest().IsHardReg() && kss->SetDest().flags.integrated &&
          (kss->SetDest().RegNo() == 2 || kss->SetDest().RegNo() == 32) &&
          HasStage0OnlyUnpinnedReadsOfMask(kss->SetSrc(), ctx.df, hr, mode, hr_m);
      if (!is_ret_copy && !HasStage0OnlyUnpinnedReadsOfMask(kpat, ctx.df, hr, mode, hr_m)) {
        return false;
      }
      saw_local_use = true;
      if (is_ret_copy) saw_pinned_ret_use = true;
      if (call_since_start) w_crosses_call = true;
    }
    if (kes.is_call) call_since_start = true;
    if ((kes.defs & hr_m) != 0) {
      const RtlExpr* kss = ExtractStage0SingleSet(kpat);
      const bool in_place_rmw = !kes.is_call && (kes.uses & hr_m) != 0 && kss != nullptr &&
                                kss->SetDest().IsHardReg() && kss->SetDest().RegNo() == hr &&
                                kss->SetDest().mode == mode && kss->SetDest().flags == dst_flags &&
                                HasStage0OnlyUnpinnedReadsOfMask(kpat, ctx.df, hr, mode, hr_m);
      if (!in_place_rmw) {
        killed_in_blk = true;
        break;
      }
    }
  }
  bool live_at_any_succ = false;
  ForEachStage0CfgSucc(ctx.cfg.rpo_blocks[blk_idx], nb, [&](size_t succ) {
    if ((ctx.df.live_in[succ] & hr_m) != 0) live_at_any_succ = true;
  });
  if (!saw_local_use || (!killed_in_blk && live_at_any_succ)) return false;
  if (is_callee_saved_hr && !w_crosses_call && !saw_pinned_ret_use) return false;

  size_t use_cnt = 0;
  size_t only_use_k = blk_steps.size();
  for (size_t k = start_k; k < blk_steps.size(); ++k) {
    const HardRegElemSummary kes = ctx.SummaryOf(blk_idx, k);
    if ((kes.uses & hr_m) != 0) {
      ++use_cnt;
      only_use_k = k;
    }
    if ((kes.defs & hr_m) != 0) break;
  }
  if (use_cnt == 1 && !blk_steps[only_use_k].in_slot) {
    const RtlExpr& tail_pat = blk_steps[only_use_k].pn->pattern;
    auto pred_stole_tail_pat = [&](size_t pred) {
      const auto& psteps = ctx.StepsOf(pred);
      return psteps.size() >= 2 && psteps[psteps.size() - 2].in_slot &&
             psteps[psteps.size() - 2].insn_idx == psteps.back().insn_idx &&
             ctx.all_bp[pred].seq_slot_wraps[psteps.back().insn_idx].flags.in_struct &&
             psteps[psteps.size() - 2].pn->pattern == tail_pat;
    };
    if (ctx.cfg.rpo_blocks[blk_idx].successors.size() == 1) {
      const size_t succ = ctx.cfg.rpo_blocks[blk_idx].successors[0];
      if (succ != blk_idx && succ < nb && ctx.block_preds[succ].size() >= 2) {
        for (size_t pred : ctx.block_preds[succ]) {
          if (pred != blk_idx && pred_stole_tail_pat(pred)) return false;
        }
      }
    }
    if (ctx.block_preds[blk_idx].size() == 1 && ctx.block_preds[blk_idx][0] != blk_idx &&
        pred_stole_tail_pat(ctx.block_preds[blk_idx][0])) {
      return false;
    }
  }
  return true;
}

// Per `local-alloc.c:1598-1623, 1762-1765, 2106-2182`, and
// `config/mips/mips.h:1186-1210`.
bool HasLowerRegAllocOrderGprFreeAcrossLocalOutTail(const Stage0RmwCtx& ctx, size_t blk_idx,
                                                    size_t def_s, size_t start_k, int hr,
                                                    RtlMachineMode mode, RegMask hr_m,
                                                    bool is_callee_saved_hr) {
  const MipsTargetConfig target_cfg = ExtractMipsTargetConfig(ParseProfileFlags(ctx.profile));
  const RegModeInfo mode_info{.mode = mode};
  const bool is_single_word_int =
      IsIntMode(mode_info) && HardRegnoNregs(hr, mode_info, target_cfg) == 1;
  const auto& blk_steps = ctx.StepsOf(blk_idx);
  if (!is_single_word_int || def_s >= blk_steps.size() || start_k >= blk_steps.size() ||
      blk_idx != ctx.b || def_s >= ctx.live_after_step.size()) {
    return false;
  }
  auto count_reg_occs = [](const RtlExpr& expr, int regno) {
    int count = 0;
    expr.Visit([&](const RtlExpr& node) {
      if (node.IsHardReg() && !node.IsArgPointerReg() && node.RegNo() == regno) {
        ++count;
      }
    });
    return count;
  };
  auto floor_log2_pos = [](int v) {
    int lg = 0;
    while (v > 1) {
      v >>= 1;
      ++lg;
    }
    return lg;
  };

  if (is_callee_saved_hr) {
    HardRegSet callee_saved_gr = RegClassContents(MipsRegClass::kGrRegs);
    callee_saved_gr.AndCompl(FixedRegSet(target_cfg));
    callee_saved_gr.AndCompl(CallUsedRegSet(target_cfg));
    callee_saved_gr.ClearBit(kFramePointerRegnum);
    if (!callee_saved_gr.TestBit(hr)) return false;

    size_t last_use_k = blk_steps.size();
    bool saw_call = false;
    bool tail_crosses_call = false;
    int tail_refs = 1;  // Def of the hypothesized local tail at `def_s`.
    for (size_t k = start_k; k < blk_steps.size(); ++k) {
      const HardRegElemSummary kes = ctx.SummaryOf(blk_idx, k);
      if (kes.is_call) {
        saw_call = true;
        continue;
      }
      if ((kes.uses & hr_m) != 0) {
        last_use_k = k;
        if (saw_call) tail_crosses_call = true;
        tail_refs += count_reg_occs(blk_steps[k].pn->pattern, hr);
      }
      if ((kes.defs & hr_m) != 0 && (kes.uses & hr_m) == 0) {
        break;
      }
    }
    if (!tail_crosses_call || last_use_k >= blk_steps.size() ||
        last_use_k >= ctx.live_after_step.size() || tail_refs < 2) {
      return false;
    }
    const bool last_use_is_simple_set = blk_steps[last_use_k].pn->pattern.IsSet();
    auto is_cand_free = [&](int cand_r) {
      const RegMask cand_m = RegMask{1} << cand_r;
      if ((ctx.live_after_step[def_s] & cand_m) != 0) return false;
      for (size_t k = start_k; k <= last_use_k; ++k) {
        const HardRegElemSummary kes = ctx.SummaryOf(blk_idx, k);
        if ((kes.uses & cand_m) != 0) return false;
        if (k < last_use_k) {
          if ((kes.defs & cand_m) != 0 || (ctx.live_after_step[k] & cand_m) != 0) return false;
        } else if ((kes.defs & cand_m) != 0 && !last_use_is_simple_set) {
          return false;
        }
      }
      return true;
    };
    const int64_t tail_span = static_cast<int64_t>(last_use_k - def_s);
    const int64_t tail_num = static_cast<int64_t>(floor_log2_pos(tail_refs)) * tail_refs;
    for (int cand_r = 0; cand_r < hr; ++cand_r) {
      if (!callee_saved_gr.TestBit(cand_r) || !HardRegnoModeOk(cand_r, mode_info, target_cfg)) {
        continue;
      }
      if (is_cand_free(cand_r)) return true;
      const RegMask cand_m = RegMask{1} << cand_r;
      if ((ctx.df.live_in[blk_idx] & cand_m) != 0 || (ctx.df.live_out[blk_idx] & cand_m) != 0) {
        continue;
      }
      size_t c_def = blk_steps.size();
      size_t c_last_use = blk_steps.size();
      bool c_saw_call = false;
      bool c_crosses_call = false;
      bool c_single_web = true;
      int c_refs = 0;
      for (size_t k = 0; k < blk_steps.size(); ++k) {
        const HardRegElemSummary kes = ctx.SummaryOf(blk_idx, k);
        if (kes.is_call) {
          if (c_def < blk_steps.size()) c_saw_call = true;
          continue;
        }
        const bool uses_c = (kes.uses & cand_m) != 0;
        const bool defs_c = (kes.defs & cand_m) != 0;
        if (!uses_c && !defs_c) continue;
        if (defs_c && !uses_c) {
          if (c_def < blk_steps.size()) {
            c_single_web = false;
            break;
          }
          c_def = k;
        } else if (uses_c) {
          if (c_def >= blk_steps.size()) {
            c_single_web = false;
            break;
          }
          c_last_use = k;
          if (c_saw_call) c_crosses_call = true;
        }
        c_refs += count_reg_occs(blk_steps[k].pn->pattern, cand_r);
      }
      if (c_single_web && c_crosses_call && c_def < c_last_use && c_def <= last_use_k &&
          c_last_use >= def_s && c_refs >= 2 && tail_refs > c_refs) {
        const int64_t c_span = static_cast<int64_t>(c_last_use - c_def);
        const int64_t c_num = static_cast<int64_t>(floor_log2_pos(c_refs)) * c_refs;
        if (tail_num * c_span > c_num * tail_span) {
          return true;
        }
      }
    }
    return false;
  }

  HardRegSet caller_saved_gr = RegClassContents(MipsRegClass::kGrRegs);
  caller_saved_gr.AndCompl(FixedRegSet(target_cfg));
  HardRegSet non_call_used;
  non_call_used.IorCompl(CallUsedRegSet(target_cfg));
  caller_saved_gr.AndCompl(non_call_used);
  if (!caller_saved_gr.TestBit(hr)) {
    return false;
  }
  size_t last_use_k = blk_steps.size();
  for (size_t k = start_k; k < blk_steps.size(); ++k) {
    const HardRegElemSummary kes = ctx.SummaryOf(blk_idx, k);
    if (kes.is_call) return false;
    if ((kes.uses & hr_m) != 0) {
      const RtlExpr* kss = ExtractStage0SingleSet(blk_steps[k].pn->pattern);
      if (kss != nullptr && kss->SetDest().IsHardReg() &&
          (kss->SetSrc().IsHardReg() || kss->SetDest().flags.integrated)) {
        return false;
      }
      last_use_k = k;
    }
    if ((kes.defs & hr_m) != 0) {
      if ((kes.uses & hr_m) != 0) return false;
      break;
    }
  }
  if (last_use_k >= blk_steps.size() || last_use_k >= ctx.live_after_step.size()) return false;
  const bool last_use_is_simple_set = blk_steps[last_use_k].pn->pattern.IsSet();
  auto is_cand_free = [&](int cand_r) {
    const RegMask cand_m = RegMask{1} << cand_r;
    if ((ctx.live_after_step[def_s] & cand_m) != 0) return false;
    for (size_t k = start_k; k <= last_use_k; ++k) {
      const HardRegElemSummary kes = ctx.SummaryOf(blk_idx, k);
      if ((kes.uses & cand_m) != 0) return false;
      if (k < last_use_k) {
        if ((kes.defs & cand_m) != 0 || (ctx.live_after_step[k] & cand_m) != 0) return false;
      } else if ((kes.defs & cand_m) != 0 && !last_use_is_simple_set) {
        return false;
      }
    }
    return true;
  };
  for (int cand_r = 0; cand_r < hr; ++cand_r) {
    if (caller_saved_gr.TestBit(cand_r) && HardRegnoModeOk(cand_r, mode_info, target_cfg) &&
        is_cand_free(cand_r)) {
      return true;
    }
  }
  return false;
}

// Per `local-alloc.c:470-478, 2103-2182` (`local_alloc`, `find_free_reg`,
// `#ifndef REG_ALLOC_ORDER`) and `config/mips/mips.h:1186-1210`: a
// non-call-crossing single-block local pseudo spanning `[def_s .. s]` with no
// prior read of `hr` at `def_s` cannot be assigned `hr` (`GR_REGS` or
// `FP_REGS`) when any lower-numbered caller-saved register `cand_r < hr` in
// the same bank is mode-valid and free across `[def_s .. s]`.
bool HasLowerCallerSavedRegFreeAcrossSpan(const Stage0RmwCtx& ctx, size_t def_s, size_t s, int hr,
                                          RtlMachineMode mode, bool require_unused_at_def = false) {
  const auto& steps = ctx.blk_parsed->steps;
  if (def_s >= s || s >= steps.size() || s >= ctx.live_after_step.size()) {
    return false;
  }
  const MipsTargetConfig target_cfg = ExtractMipsTargetConfig(ParseProfileFlags(ctx.profile));
  MipsRegClass bank_class = MipsRegClass::kNoRegs;
  if (hr >= 2 && hr < 32) {
    bank_class = MipsRegClass::kGrRegs;
  } else if (hr >= 32 && hr < 64) {
    bank_class = MipsRegClass::kFpRegs;
  } else {
    return false;
  }
  HardRegSet caller_saved_bank = RegClassContents(bank_class);
  caller_saved_bank.AndCompl(FixedRegSet(target_cfg));
  HardRegSet non_call_used;
  non_call_used.IorCompl(CallUsedRegSet(target_cfg));
  caller_saved_bank.AndCompl(non_call_used);
  const RegModeInfo mode_info{.mode = mode};
  const bool end_is_simple_set = steps[s].pn->pattern.IsSet();
  for (int cand_r = 0; cand_r < hr; ++cand_r) {
    if (!caller_saved_bank.TestBit(cand_r) || !HardRegnoModeOk(cand_r, mode_info, target_cfg)) {
      continue;
    }
    const int nregs = HardRegnoNregs(cand_r, mode_info, target_cfg);
    if (nregs <= 0 || cand_r + nregs > kMipsFirstPseudoRegister) continue;
    bool all_in_bank = true;
    for (int w = 1; w < nregs; ++w) {
      if (!caller_saved_bank.TestBit(cand_r + w)) {
        all_in_bank = false;
        break;
      }
    }
    if (!all_in_bank) continue;
    const RegMask cand_m = HardRegBitMask(cand_r, mode, ctx.df.gp64, ctx.df.fp64);
    if (((ctx.esums[def_s].defs | ctx.esums[def_s].explicit_sets) & cand_m) != 0 ||
        (ctx.live_after_step[def_s] & cand_m) != 0 ||
        (require_unused_at_def && (ctx.esums[def_s].uses & cand_m) != 0)) {
      continue;
    }
    bool free = true;
    for (size_t k = def_s + 1; k < s; ++k) {
      if ((ctx.esums[k].uses & cand_m) != 0 ||
          ((ctx.esums[k].defs | ctx.esums[k].explicit_sets) & cand_m) != 0 ||
          (ctx.live_after_step[k] & cand_m) != 0) {
        free = false;
        break;
      }
    }
    if (!free || (ctx.esums[s].uses & cand_m) != 0 ||
        (!end_is_simple_set && ((ctx.esums[s].defs | ctx.esums[s].explicit_sets) & cand_m) != 0)) {
      continue;
    }
    return true;
  }
  return false;
}

bool HasValidStage0PreStepInWeb(const Stage0RmwCtx& ctx, size_t s, int hr, RtlMachineMode mode,
                                RegMask hr_m, bool allow_pure_entry_abi_arg) {
  const auto& steps = ctx.blk_parsed->steps;
  for (size_t rev = s; rev > 0; --rev) {
    const size_t p = rev - 1;
    if ((ctx.esums[p].defs & hr_m) != 0) {
      if (ctx.esums[p].is_call) {
        return !steps[p].in_slot && (ctx.esums[p].explicit_sets & hr_m) == hr_m;
      }
      const RtlExpr* pss = ExtractStage0SingleSet(steps[p].pn->pattern);
      if (steps[p].in_slot || pss == nullptr || HasStage0LibcallOrRetvalNote(steps[p])) {
        return false;
      }
      const RtlExpr& pdst = UnwrapParadoxicalSubwordSetDest(pss->SetDest());
      return pdst.IsHardReg() && pdst.RegNo() == hr && pdst.mode == mode && !pdst.flags.volatil &&
             !pdst.flags.integrated && !ctx.IsSpillOrCsLoadExpr(pss->SetSrc()) &&
             !ctx.IsSpillOutputReloadBeforeStep(p, s, hr, mode);
    }
    if ((ctx.esums[p].uses & hr_m) != 0 &&
        !HasStage0OnlyUnpinnedReadsOfMask(steps[p].pn->pattern, ctx.df, hr, mode, hr_m)) {
      return false;
    }
  }
  if (HasStage0UnpinnedGlobalInWeb(ctx, ctx.b, hr, mode, hr_m)) return true;
  if (!allow_pure_entry_abi_arg) return false;
  std::vector<bool> any_unmod_in;
  std::vector<bool> any_unmod_out;
  std::vector<bool> all_unmod_in;
  ComputeStage0EntryAbiArgUnmodifiedReach(ctx.cfg, ctx.df, ctx.all_bp, ctx.block_preds, hr_m,
                                          &any_unmod_in, &any_unmod_out, &all_unmod_in);
  return ctx.b < ctx.cfg.rpo_blocks.size() && all_unmod_in[ctx.b];
}

bool TryAttachStage0MemAddrRmwDeadNote(const Stage0RmwCtx& ctx, size_t s, int hr,
                                       const RtlExpr& dst, const RtlExpr& rhs,
                                       const RtlExpr& read_reg_expr, RegMask hr_m,
                                       bool pure_entry_abi_arg) {
  const auto& steps = ctx.blk_parsed->steps;
  const size_t ns = steps.size();
  const bool is_ext_load = (rhs.op == RtlOp::kZeroExtend || rhs.op == RtlOp::kSignExtend ||
                            dst.mode != read_reg_expr.mode);
  bool computed_by_addr_arith = false;
  for (size_t rev = s; !is_ext_load && rev > 0; --rev) {
    const size_t p = rev - 1;
    if (ctx.esums[p].is_call || IsAnyControlTransferPattern(steps[p].pn->pattern)) break;
    if ((ctx.esums[p].defs & hr_m) != 0) {
      const RtlExpr* pss = ExtractStage0SingleSet(steps[p].pn->pattern);
      if (pss != nullptr && pss->SetDest().IsHardReg() && pss->SetDest().RegNo() == hr &&
          (pss->SetSrc().op == RtlOp::kAshift || pss->SetSrc().op == RtlOp::kPlus)) {
        computed_by_addr_arith = true;
      }
      break;
    }
  }
  bool feeds_indirect_xfer = false;
  auto pat_has_indirect_xfer_on_hr = [&](const RtlExpr& e) {
    bool hit = false;
    e.Visit([&](const RtlExpr& n) {
      if ((n.IsSet() && n.SetDest().op == RtlOp::kPc && n.SetSrc().IsReg() &&
           n.SetSrc().RegNo() == hr) ||
          (n.op == RtlOp::kCall && !n.children.empty() && n.children[0].op == RtlOp::kMem &&
           !n.children[0].children.empty() && n.children[0].children[0].IsReg() &&
           n.children[0].children[0].RegNo() == hr)) {
        hit = true;
      }
    });
    return hit;
  };
  const size_t after_s =
      (steps[s].in_slot && s + 1 < ns && steps[s + 1].insn_idx == steps[s].insn_idx) ? (s + 2)
                                                                                     : (s + 1);
  for (size_t k = after_s; k < ns; ++k) {
    if (pat_has_indirect_xfer_on_hr(steps[k].pn->pattern)) {
      feeds_indirect_xfer = true;
      break;
    }
    if ((ctx.esums[k].defs & hr_m) != 0) break;
  }
  bool entry_arg_never_deref_after = false;
  if (pure_entry_abi_arg && !is_ext_load && !computed_by_addr_arith && !feeds_indirect_xfer) {
    bool saw_mem_base_after = false;
    auto check_mem_base = [&](const auto& self, const RtlExpr& e, bool in_mem) -> void {
      if (e.op == RtlOp::kMem) {
        for (const RtlExpr& ch : e.children) self(self, ch, true);
        return;
      }
      if (in_mem && e.IsReg() && e.RegNo() == hr) {
        saw_mem_base_after = true;
        return;
      }
      for (const RtlExpr& ch : e.children) self(self, ch, in_mem);
    };
    for (size_t k = after_s; k < ns; ++k) {
      check_mem_base(check_mem_base, steps[k].pn->pattern, false);
      if ((ctx.esums[k].defs & hr_m) != 0) break;
    }
    if (!saw_mem_base_after && (ctx.df.live_out[ctx.b] & hr_m) == 0) {
      entry_arg_never_deref_after = true;
    }
  }
  if (!is_ext_load && !computed_by_addr_arith && !feeds_indirect_xfer &&
      !entry_arg_never_deref_after) {
    return false;
  }
  bool pure_entry_arg_feeds_call_arg = false;
  if (pure_entry_abi_arg && ((hr >= 4 && hr <= 7) || (hr >= 44 && hr <= 47))) {
    size_t call_s = ns;
    if (steps[s].in_slot && s + 1 < ns && steps[s + 1].insn_idx == steps[s].insn_idx &&
        ctx.esums[s + 1].is_call) {
      call_s = s + 1;
    } else if (!steps[s].in_slot) {
      for (size_t k = after_s; k < ns; ++k) {
        if (ctx.esums[k].is_call) {
          call_s = k;
          break;
        }
        if (((ctx.esums[k].defs | ctx.esums[k].uses) & hr_m) != 0 ||
            IsAnyControlTransferPattern(steps[k].pn->pattern)) {
          break;
        }
      }
    }
    if (call_s < ns && (ctx.esums[call_s].uses & hr_m) != 0 &&
        (ctx.live_after_step[call_s] & hr_m) == 0) {
      pure_entry_arg_feeds_call_arg = true;
    }
  }
  if (pure_entry_arg_feeds_call_arg) return false;
  ctx.AttachDeadNote(s, hr, read_reg_expr);
  return true;
}

// Mirrors `flow.c:2506-2515` + `config/mips/mips.md:1285-1369`: extracts
// the `SET` arm defining `hr` from a single-`SET` pattern or a multi-`SET`
// `PARALLEL` (`divmodsi4`/`udivmodsi4`) whose `hr` arm is not `REG_UNUSED`.
const RtlExpr* ExtractStage0SetForHardReg(const RtlExpr& pat, const std::vector<RtlRegNote>& notes,
                                          int hr) {
  if (const RtlExpr* single = ExtractStage0SingleSet(pat); single != nullptr) {
    return single;
  }
  if (!pat.IsParallel() || HasRegNote(notes, RtlMachineMode::kRegUnused, hr)) {
    return nullptr;
  }
  for (const RtlExpr& ch : pat.children) {
    if (ch.IsSet() && ch.SetDest().IsHardReg() && ch.SetDest().RegNo() == hr) {
      return &ch;
    }
  }
  return nullptr;
}

// Mirrors `expmed.c:693-707, 1514-1547` (`store_fixed_bit_field`/`mask_rtx`):
// returns true iff `regno` is a non-zero compile-time constant mask
// (`const_int` or `lui+ori`) reaching `(b, step_idx)` along intra-block or
// predecessor paths (e.g. a loop-hoisted constant bitmask).
bool IsStage0ConstMaskRegAtStep(const Stage0RmwCtx& ctx, size_t b, size_t step_idx, int regno) {
  if (regno < 2 || regno >= 32) return false;
  const RegMask rm = RegMask{1} << regno;
  auto scan_block_prefix = [&](size_t bb, size_t end_step, bool* found_def) -> bool {
    const auto& bsteps = ctx.StepsOf(bb);
    bool saw_ior_imm = false;
    for (size_t rev = std::min(end_step, bsteps.size()); rev > 0; --rev) {
      const size_t k = rev - 1;
      const HardRegElemSummary kes = ctx.SummaryOf(bb, k);
      if ((kes.defs & rm) == 0) continue;
      if (kes.is_call) return false;
      const RtlExpr* kss = ExtractStage0SingleSet(bsteps[k].pn->pattern);
      if (kss == nullptr || !kss->SetDest().IsHardReg() || kss->SetDest().RegNo() != regno) {
        return false;
      }
      const RtlExpr& ksrc = kss->SetSrc();
      if (ksrc.IsConstInt()) {
        if (ksrc.int_val == 0 && !saw_ior_imm) return false;
        *found_def = true;
        return true;
      }
      if (ksrc.op == RtlOp::kIor && ksrc.children.size() == 2 && ksrc.children[0].IsHardReg() &&
          ksrc.children[0].RegNo() == regno && ksrc.children[1].IsConstInt()) {
        saw_ior_imm = true;
        continue;
      }
      return false;
    }
    return true;
  };
  bool found_local = false;
  if (!scan_block_prefix(b, step_idx, &found_local)) return false;
  if (found_local) return true;
  // Not defined locally before `step_idx`: inspect predecessor blocks for a
  // loop-hoisted constant mask.
  absl::btree_set<size_t> visited;
  std::vector<size_t> worklist;
  for (size_t pred : ctx.block_preds[b]) {
    if (visited.insert(pred).second) worklist.push_back(pred);
  }
  bool saw_const_def = false;
  while (!worklist.empty()) {
    const size_t cur = worklist.back();
    worklist.pop_back();
    bool found_in_cur = false;
    if (!scan_block_prefix(cur, ctx.StepsOf(cur).size(), &found_in_cur)) {
      return false;
    }
    if (found_in_cur) {
      saw_const_def = true;
      continue;
    }
    if (ctx.block_preds[cur].empty()) {
      return false;
    }
    for (size_t pred : ctx.block_preds[cur]) {
      if (visited.insert(pred).second) worklist.push_back(pred);
    }
  }
  return saw_const_def;
}

// Mirrors `expmed.c:693-707, 1514-1547` (`store_fixed_bit_field` / `mask_rtx`
// with `complement = 1`) and `config/mips/mips.md:1846-1856` (`andsi3`):
// returns true iff `and_expr` is an `and_optab` clear-mask step with a
// compile-time non-zero constant mask operand. `const_int 0` is never a
// bitfield clear mask (clearing all bits skips `and_optab`), and MIPS 16-bit
// immediate `1..65535` masks (`andi`, constraint `"K"`) are excluded to
// distinguish ordinary byte/halfword masking (`0xff`/`0xffff` single-set
// pseudos) from 32-bit `lui`/`lui+ori` bitfield clear masks (even though
// top-aligned bitfields spanning all of bits `16..31` produce a `1..65535`
// complement mask in `expmed.c:693-707`).
bool IsStage0BitfieldMaskAndExpr(const Stage0RmwCtx& ctx, size_t and_b, size_t and_step,
                                 const RtlExpr& and_expr) {
  if (and_expr.op != RtlOp::kAnd || and_expr.children.size() != 2) {
    return false;
  }
  for (size_t ci = 0; ci < 2; ++ci) {
    const RtlExpr& op = and_expr.children[ci];
    if (op.IsConstInt()) {
      return op.int_val != 0 && !(op.int_val > 0 && op.int_val <= 65535);
    }
  }
  for (size_t ci = 0; ci < 2; ++ci) {
    const RtlExpr& op = and_expr.children[ci];
    if (op.IsHardReg() && op.mode == RtlMachineMode::kSi &&
        IsStage0ConstMaskRegAtStep(ctx, and_b, and_step, op.RegNo())) {
      return true;
    }
  }
  return false;
}

// Mirrors `expmed.c:693-707` (`store_fixed_bit_field`): bitfield mask-and-or
// sequences pass `subtarget = temp` from `and_optab` (with a compile-time
// constant clearing mask) into `ior_optab` on the same multi-set `SImode`
// pseudo.
bool IsStage0BitfieldMaskAndIorStep(const Stage0RmwCtx& ctx, size_t pred_b, size_t pred_step,
                                    RtlMachineMode dst_mode, const RtlExpr& pred_src,
                                    const RtlExpr& cur_rhs) {
  return dst_mode == RtlMachineMode::kSi && cur_rhs.op == RtlOp::kIor &&
         IsStage0BitfieldMaskAndExpr(ctx, pred_b, pred_step, pred_src);
}

// Mirrors `fold-const.c:3909-3929` + `expmed.c:1781-1800` (`expand_shift` for
// `LROTATE_EXPR`/`RROTATE_EXPR`): when `target != shifted` and the target
// architecture lacks a rotate insn (`config/mips/mips.md`), GCC expands the
// rotate as `(set target (ashift/lshiftrt shifted c1))`,
// `(set tmp (lshiftrt/ashift shifted (bitsize - c1)))`, and
// `(set target (ior target tmp))`, reusing `target` in place without
// `(REG_DEAD target)` on the `ior` (even under `-fexpensive-optimizations`,
// because `expmed.c:1781` bypasses `preserve_subexpressions_p()`).
bool IsStage0RotateShiftIorStep(const Stage0RmwCtx& ctx, size_t b, size_t def_s, size_t s, int hr,
                                RtlMachineMode dst_mode, const RtlExpr& def_rhs,
                                const RtlExpr& rhs) {
  if (dst_mode != RtlMachineMode::kSi && !(ctx.df.gp64 && dst_mode == RtlMachineMode::kDi)) {
    return false;
  }
  const int64_t bitsize = (dst_mode == RtlMachineMode::kDi) ? 64 : 32;
  if (rhs.op != RtlOp::kIor || rhs.children.size() != 2) return false;
  if ((def_rhs.op != RtlOp::kAshift && def_rhs.op != RtlOp::kLshiftrt) ||
      def_rhs.children.size() != 2 || !def_rhs.children[0].IsHardReg() ||
      def_rhs.children[0].IsArgPointerReg() || def_rhs.children[0].mode != dst_mode ||
      !def_rhs.children[1].IsConstInt()) {
    return false;
  }
  const int x_hr = def_rhs.children[0].RegNo();
  const int64_t c1 = def_rhs.children[1].int_val;
  if (x_hr == hr || c1 <= 0 || c1 >= bitsize) return false;

  int other_hr = -1;
  for (size_t ci = 0; ci < 2; ++ci) {
    const RtlExpr& ch = rhs.children[ci];
    const RtlExpr& peer = rhs.children[1 - ci];
    if (ch.IsHardReg() && !ch.IsArgPointerReg() && ch.RegNo() == hr && ch.mode == dst_mode &&
        peer.IsHardReg() && !peer.IsArgPointerReg() && peer.RegNo() != hr &&
        peer.mode == dst_mode) {
      other_hr = peer.RegNo();
      break;
    }
  }
  if (other_hr < 0) return false;

  const auto& bsteps = ctx.StepsOf(b);
  const RegMask other_m = HardRegBitMask(other_hr, dst_mode, ctx.df.gp64, ctx.df.fp64);
  const RegMask x_m = HardRegBitMask(x_hr, dst_mode, ctx.df.gp64, ctx.df.fp64);
  const RtlOp comp_op = (def_rhs.op == RtlOp::kAshift) ? RtlOp::kLshiftrt : RtlOp::kAshift;
  const int64_t comp_amt = bitsize - c1;

  size_t other_s = bsteps.size();
  for (size_t rev = s; rev > 0; --rev) {
    const size_t q = rev - 1;
    const HardRegElemSummary qes = ctx.SummaryOf(b, q);
    if (qes.is_call || IsAnyControlTransferPattern(bsteps[q].pn->pattern)) return false;
    if ((qes.defs & other_m) == 0) continue;
    if (q == def_s || bsteps[q].in_slot) return false;
    const RtlExpr* qss = ExtractStage0SingleSet(bsteps[q].pn->pattern);
    if (qss == nullptr || !qss->SetDest().IsHardReg() || qss->SetDest().RegNo() != other_hr ||
        qss->SetDest().mode != dst_mode) {
      return false;
    }
    const RtlExpr& qsrc = qss->SetSrc();
    if (qsrc.op != comp_op || qsrc.children.size() != 2 || !qsrc.children[0].IsHardReg() ||
        qsrc.children[0].IsArgPointerReg() || qsrc.children[0].RegNo() != x_hr ||
        qsrc.children[0].mode != dst_mode || !qsrc.children[1].IsConstInt() ||
        qsrc.children[1].int_val != comp_amt) {
      return false;
    }
    other_s = q;
    break;
  }
  if (other_s >= s) return false;
  if (other_s < def_s && (other_m & x_m) != 0) return false;
  const size_t lo = std::min(def_s, other_s);
  const size_t hi = std::max(def_s, other_s);
  for (size_t q = lo + 1; q < hi; ++q) {
    const HardRegElemSummary qes = ctx.SummaryOf(b, q);
    if (qes.is_call || IsAnyControlTransferPattern(bsteps[q].pn->pattern) ||
        (qes.defs & x_m) != 0) {
      return false;
    }
  }
  return true;
}

bool ExtractO32SiWordReg(const RtlExpr& e, int* out_r) {
  if (e.IsHardReg() && e.mode == RtlMachineMode::kSi && !e.flags.integrated && !e.flags.volatil) {
    *out_r = e.RegNo();
    return true;
  }
  if (e.op == RtlOp::kSubreg && e.mode == RtlMachineMode::kSi && e.children.size() == 1 &&
      e.children[0].IsHardReg() && e.children[0].mode == RtlMachineMode::kDi &&
      !e.children[0].flags.integrated && !e.children[0].flags.volatil &&
      (e.int_val == 0 || e.int_val == 1)) {
    *out_r = e.children[0].RegNo() + static_cast<int>(e.int_val);
    return true;
  }
  return false;
}

// Mirrors `config/mips/mips.md:2276-2455` (`extendsidi2`, `extendhidi2`,
// `extendhisi2`, `extendqihi2`, `extendqisi2`, `extendqidi2`): register
// sign-extension allocates a fresh `temp = gen_reg_rtx (SImode|DImode)` for
// `ashlsi3`/`ashldi3` (`{16, 24}` in `SImode`, `{32, 48, 56}` in `TARGET_64BIT`
// `DImode`) before `ashrsi3`/`ashrdi3`, even when `local-alloc` packs `op1`,
// `temp`, and `op0` into the same scratch GPR.
bool IsStage0SignExtendShiftPair(bool gp64, RtlMachineMode dst_mode, const RtlExpr& ashift_src,
                                 const RtlExpr& ashiftrt_rhs) {
  if (ashiftrt_rhs.op != RtlOp::kAshiftrt || ashiftrt_rhs.children.size() != 2 ||
      !ashiftrt_rhs.children[1].IsConstInt() || ashift_src.op != RtlOp::kAshift ||
      ashift_src.children.size() != 2 || !ashift_src.children[1].IsConstInt() ||
      ashift_src.children[1].int_val != ashiftrt_rhs.children[1].int_val) {
    return false;
  }
  const int64_t sh = ashiftrt_rhs.children[1].int_val;
  if (dst_mode == RtlMachineMode::kSi) {
    return sh == 16 || sh == 24;
  }
  return gp64 && dst_mode == RtlMachineMode::kDi && (sh == 32 || sh == 48 || sh == 56);
}

// Mirrors `config/mips/mips.h:1507-1508` (`SMALL_INT_UNSIGNED` = `0..65535`),
// `config/mips/mips.c:364-372` (`uns_arith_operand`),
// `config/mips/mips.md:613-621, 1846-2000` (`subsi3_internal`, `andsi3`,
// `anddi3_internal1`, `iorsi3`, `iordi3`, `xorsi3`, `xordi3_immed`), and
// `optabs.c:expand_binop`: returns true when `def_src` is a non-zero
// `const_int` that MIPS cannot encode as an immediate operand in `rhs`, so GCC
// materializes it into a fresh pseudo that dies (`REG_DEAD`) at the consuming
// op.
bool IsOutOfImmConstOpForMipsRmw(bool gp64, int hr, RtlMachineMode dst_mode, const RtlExpr& def_src,
                                 const RtlExpr& rhs) {
  if (!def_src.IsConstInt() || def_src.int_val == 0) {
    return false;
  }
  const bool is_lhs_minus = rhs.op == RtlOp::kMinus && rhs.children.size() == 2 &&
                            rhs.children[0].IsHardReg() && rhs.children[0].RegNo() == hr &&
                            rhs.children[1].IsHardReg();
  const bool is_di_bitwise =
      dst_mode == RtlMachineMode::kDi &&
      (rhs.op == RtlOp::kAnd || rhs.op == RtlOp::kIor || rhs.op == RtlOp::kXor) &&
      (!gp64 || rhs.op == RtlOp::kIor || def_src.int_val < 0 || def_src.int_val > 65535);
  const bool is_out_of_uns_imm_si_bitwise =
      dst_mode == RtlMachineMode::kSi &&
      (rhs.op == RtlOp::kAnd || rhs.op == RtlOp::kIor || rhs.op == RtlOp::kXor) &&
      rhs.children.size() == 2 && rhs.children[0].IsHardReg() && rhs.children[1].IsHardReg() &&
      (def_src.int_val < 0 || def_src.int_val > 65535);
  return is_lhs_minus || is_di_bitwise || is_out_of_uns_imm_si_bitwise;
}

size_t FindStage0LocalScratchDefStep(const Stage0RmwCtx& ctx, size_t s, int hr, const RtlExpr& dst,
                                     const RtlExpr& rhs, const RtlExpr& read_reg_expr, RegMask hr_m,
                                     bool is_callee_saved_hr, bool is_call_delay_slot) {
  const auto& steps = ctx.blk_parsed->steps;
  const size_t ns = steps.size();
  bool saw_call_between = is_call_delay_slot && is_callee_saved_hr &&
                          ((ctx.esums[s].uses & ctx.esums[s + 1].defs) == 0);
  RegMask defs_since_s = 0;
  bool saw_earlier_call = false;
  RegMask defs_after_earliest_call = 0;
  bool stepped_past_hi_word_add = false;
  for (size_t rev = s; rev > 0; --rev) {
    const size_t p = rev - 1;
    const RtlExpr& ppat = steps[p].pn->pattern;
    if (IsAnyControlTransferPattern(ppat) && !ctx.esums[p].is_call) return ns;
    if (ctx.esums[p].is_call) {
      if ((ctx.esums[p].defs & hr_m) != 0) {
        return (!stepped_past_hi_word_add && !is_callee_saved_hr && !steps[p].in_slot &&
                (ctx.esums[p].explicit_sets & hr_m) == hr_m)
                   ? p
                   : ns;
      }
      if (!is_callee_saved_hr || (ctx.esums[p].uses & hr_m) != 0) return ns;
      saw_call_between = true;
      defs_since_s |= ctx.esums[p].defs;
      saw_earlier_call = true;
      defs_after_earliest_call = defs_since_s;
      continue;
    }
    const RegMask p_writes = ctx.esums[p].defs | ctx.esums[p].explicit_sets;
    defs_since_s |= p_writes;
    if (HasStage0LibcallOrRetvalNote(steps[p])) {
      if (((p_writes | ctx.esums[p].uses) & hr_m) == 0) continue;
      if (!stepped_past_hi_word_add && !is_callee_saved_hr && !steps[p].in_slot &&
          (p_writes & hr_m) != 0 &&
          std::any_of(steps[p].pn->reg_notes.begin(), steps[p].pn->reg_notes.end(),
                      [](const RtlRegNote& n) { return n.kind == RtlMachineMode::kRegRetval; })) {
        return p;
      }
      return ns;
    }
    if ((p_writes & hr_m) == 0) continue;
    const RtlExpr* pss = ExtractStage0SetForHardReg(ppat, steps[p].pn->reg_notes, hr);
    bool is_dead_md_output_reload = false;
    if (pss != nullptr && pss->SetSrc().IsHardReg() &&
        (pss->SetSrc().RegNo() == 64 || pss->SetSrc().RegNo() == 65)) {
      const int md_src_r = pss->SetSrc().RegNo();
      const RegMask md_src_m =
          HardRegBitMask(md_src_r, pss->SetSrc().mode, ctx.df.gp64, ctx.df.fp64);
      if ((ctx.live_after_step[p] & md_src_m) == 0 && p > 0) {
        size_t def_md_s = ns;
        for (size_t rev_q = p; rev_q > 0; --rev_q) {
          const size_t q = rev_q - 1;
          if (ctx.esums[q].is_call || IsAnyControlTransferPattern(steps[q].pn->pattern)) break;
          if ((ctx.esums[q].defs & md_src_m) != 0) {
            def_md_s = q;
            break;
          }
          if ((ctx.esums[q].uses & md_src_m) != 0) break;
        }
        if (def_md_s < p) {
          if (p + 1 < s) {
            is_dead_md_output_reload = true;
          } else {
            const RegMask md_pair = (RegMask{1} << 64) | (RegMask{1} << 65);
            for (size_t m_idx = 0; m_idx < ns; ++m_idx) {
              if (m_idx != def_md_s && m_idx != p && !ctx.esums[m_idx].is_call &&
                  ((ctx.esums[m_idx].defs | ctx.esums[m_idx].uses) & md_pair) != 0) {
                is_dead_md_output_reload = true;
                break;
              }
            }
          }
        }
      }
    }
    if (!ctx.df.gp64 && !is_callee_saved_hr && dst.mode == RtlMachineMode::kDi &&
        read_reg_expr.mode == RtlMachineMode::kDi && (hr % 2) == 0 && !steps[p].in_slot &&
        !ctx.esums[p].is_call && pss != nullptr) {
      int p_word_r = -1;
      if (ExtractO32SiWordReg(pss->SetDest(), &p_word_r)) {
        // Mirrors `optabs.c:1059-1138` (`expand_binop` multiword multiply) +
        // `config/mips/mips.md:1014-1023` (`umulsidi3_internal`): step back
        // past in-place high-word `product_high += cross_term` updates to the
        // underlying `HI:LO` `DImode` product output reload.
        const RegMask lo_m = RegMask{1} << (hr + 1);
        if (p_word_r == hr && ExtractStage0SingleSet(ppat) != nullptr && (p_writes & lo_m) == 0 &&
            pss->SetSrc().op == RtlOp::kPlus && pss->SetSrc().children.size() == 2 &&
            !HasRegNote(steps[p].pn->reg_notes, RtlMachineMode::kRegDead, hr)) {
          int lhs_r = -1, rhs_r = -1;
          const bool lhs_is_hi =
              ExtractO32SiWordReg(pss->SetSrc().children[0], &lhs_r) && lhs_r == hr;
          const bool rhs_is_hi =
              !lhs_is_hi && ExtractO32SiWordReg(pss->SetSrc().children[1], &rhs_r) && rhs_r == hr;
          if (lhs_is_hi || rhs_is_hi) {
            const RtlExpr& other_child = pss->SetSrc().children[lhs_is_hi ? 1 : 0];
            bool other_reads_hr_pair = false;
            other_child.Visit([&](const RtlExpr& e) {
              if (e.IsHardReg() &&
                  (HardRegBitMask(e.RegNo(), e.mode, ctx.df.gp64, ctx.df.fp64) & hr_m) != 0) {
                other_reads_hr_pair = true;
              }
            });
            if (!other_reads_hr_pair) {
              stepped_past_hi_word_add = true;
              continue;
            }
          }
        }
        // Mirrors `optabs.c:2441-2525` (`emit_no_conflict_block`): a 2-insn
        // `sign_extend:DI` or `zero_extend:DI` (or `REG_LIBCALL`-clobbered
        // `DImode` word pair, where `REG_NO_CONFLICT` lets the input share
        // `hr`) builds `(reg:DI hr)` from high word `hr` and low word `hr + 1`,
        // even when `sched2` interleaved unrelated insns between the two word
        // writes or deleted the `(clobber)`.
        if (!stepped_past_hi_word_add && (p_word_r == hr || p_word_r == hr + 1)) {
          const int other_w = (p_word_r == hr) ? (hr + 1) : hr;
          const RegMask pw_m = RegMask{1} << p_word_r;
          const RegMask ow_m = RegMask{1} << other_w;
          size_t p1 = ns;
          const RtlExpr* pss1 = nullptr;
          for (size_t rev1 = p; rev1 > 0; --rev1) {
            const size_t q = rev1 - 1;
            if (ctx.esums[q].is_call || IsAnyControlTransferPattern(steps[q].pn->pattern)) {
              break;
            }
            const RegMask q_writes = ctx.esums[q].defs | ctx.esums[q].explicit_sets;
            if ((q_writes & ow_m) != 0) {
              if (!steps[q].in_slot && (q_writes & pw_m) == 0) {
                const RtlExpr* qss = ExtractStage0SingleSet(steps[q].pn->pattern);
                int q_word_r = -1;
                if (qss != nullptr && ExtractO32SiWordReg(qss->SetDest(), &q_word_r) &&
                    q_word_r == other_w) {
                  p1 = q;
                  pss1 = qss;
                }
              }
              break;
            }
            if (((q_writes | ctx.esums[q].uses) & pw_m) != 0 || (ctx.esums[q].uses & ow_m) != 0) {
              break;
            }
          }
          if (p1 < p && pss1 != nullptr) {
            bool has_libcall_clobber = false;
            for (size_t rev2 = p1; rev2 > 0; --rev2) {
              const size_t c = rev2 - 1;
              if (ctx.esums[c].is_call || IsAnyControlTransferPattern(steps[c].pn->pattern)) break;
              if (!steps[c].in_slot && steps[c].pn->pattern.op == RtlOp::kClobber &&
                  !steps[c].pn->pattern.children.empty() &&
                  steps[c].pn->pattern.children[0].IsHardReg() &&
                  steps[c].pn->pattern.children[0].mode == RtlMachineMode::kDi &&
                  steps[c].pn->pattern.children[0].RegNo() == hr &&
                  std::any_of(
                      steps[c].pn->reg_notes.begin(), steps[c].pn->reg_notes.end(),
                      [](const RtlRegNote& n) { return n.kind == RtlMachineMode::kRegLibcall; })) {
                has_libcall_clobber = true;
                break;
              }
              if (((ctx.esums[c].defs | ctx.esums[c].explicit_sets | ctx.esums[c].uses) & hr_m) !=
                  0) {
                break;
              }
            }
            const bool no_hr_uses = ((ctx.esums[p].uses | ctx.esums[p1].uses) & hr_m) == 0;
            const RtlExpr* hi_ss = (p_word_r == hr) ? pss : pss1;
            const RtlExpr* lo_ss = (p_word_r == hr) ? pss1 : pss;
            const bool is_sign_ext_di_pair = no_hr_uses && hi_ss->SetSrc().op == RtlOp::kAshiftrt &&
                                             hi_ss->SetSrc().children.size() == 2 &&
                                             hi_ss->SetSrc().children[1].IsConstInt() &&
                                             hi_ss->SetSrc().children[1].int_val == 31;
            const bool is_zero_ext_di_pair =
                no_hr_uses && hi_ss->SetSrc().IsConstInt() && hi_ss->SetSrc().int_val == 0 &&
                !lo_ss->SetSrc().IsConstInt() && lo_ss->SetSrc().op != RtlOp::kConstDouble &&
                !ctx.IsSpillOrCsLoadExpr(lo_ss->SetSrc());
            if (has_libcall_clobber || is_sign_ext_di_pair || is_zero_ext_di_pair) {
              return p;
            }
          }
        }
      }
    }
    if (stepped_past_hi_word_add && !is_dead_md_output_reload) {
      return ns;
    }
    // Mirrors `function.c:3680` (`assign_parms`) + `local-alloc.c:1211-1297, 1722`
    // (`block_alloc` / `combine_regs`): in entry block `0`, a same-mode copy from
    // an unmodified incoming ABI argument register (`a0..a3`/`f12..f15`, or
    // `a0..a7`/`f12..f19` on 64-bit) that dies at `p` births a distinct
    // entry-parameter pseudo (`reg_n_sets == 1`) that `combine_regs` may tie to a
    // single-block temporary RMW at `s` (even across an intervening call on a
    // callee-saved hard register).
    bool is_entry_abi_param_copy = false;
    if (ctx.b == 0 && ctx.block_preds[0].empty() && !steps[p].in_slot && pss != nullptr &&
        pss->SetDest().IsHardReg() && pss->SetDest().RegNo() == hr &&
        pss->SetDest().mode == read_reg_expr.mode && !pss->SetDest().flags.volatil &&
        !pss->SetDest().flags.integrated && pss->SetSrc().IsHardReg() &&
        !pss->SetSrc().IsArgPointerReg() && pss->SetSrc().mode == read_reg_expr.mode) {
      const int src_r = pss->SetSrc().RegNo();
      const RegMask src_m = HardRegBitMask(src_r, pss->SetSrc().mode, ctx.df.gp64, ctx.df.fp64);
      const int max_gpr_arg = ctx.df.gp64 ? 11 : 7;
      const int max_fpr_arg = ctx.df.gp64 ? 51 : 47;
      const int src_nregs = MipsHardRegNregs(src_r, pss->SetSrc().mode, ctx.df.gp64, ctx.df.fp64);
      const bool src_is_abi_arg =
          src_nregs > 0 && ((src_r >= 4 && src_r + src_nregs - 1 <= max_gpr_arg) ||
                            (src_r >= 44 && src_r + src_nregs - 1 <= max_fpr_arg));
      if (src_is_abi_arg && (src_m & hr_m) == 0 && (ctx.live_after_step[p] & src_m) == 0 &&
          HasRegNote(steps[p].pn->reg_notes, RtlMachineMode::kRegDead, src_r) &&
          !HasStage0EarlierSameBlockDef(steps, ctx.esums, p, hr_m)) {
        bool src_unmodified_before_p = true;
        for (size_t q = 0; q < p; ++q) {
          if ((ctx.esums[q].defs & src_m) != 0 ||
              HasStage0BlockingLibcallOrRetval(steps[q], ctx.df, src_m)) {
            src_unmodified_before_p = false;
            break;
          }
        }
        // Reject subword writes assembling a wider multi-word register (e.g.
        // `extendsidi2` `v1 = v0; v0 = v0 >> 31` consumed as `(reg:DI 2 v0)`,
        // `local-alloc.c:1303-1350` `REG_NO_CONFLICT`), which are not
        // standalone `combine_regs` single-mode temporaries.
        bool has_wider_post_read = false;
        for (size_t k = s + 1; k < ns && !has_wider_post_read; ++k) {
          if (ctx.esums[k].is_call) {
            if ((ctx.esums[k].defs & hr_m) != 0) break;
            continue;
          }
          if ((ctx.esums[k].uses & hr_m) != 0) {
            steps[k].pn->pattern.Visit([&](const RtlExpr& e) {
              if (!has_wider_post_read && e.IsHardReg() && !e.IsArgPointerReg()) {
                const RegMask em = HardRegBitMask(e.RegNo(), e.mode, ctx.df.gp64, ctx.df.fp64);
                if ((em & hr_m) != 0 && (em & ~hr_m) != 0) {
                  has_wider_post_read = true;
                }
              }
            });
          }
          if (((ctx.esums[k].defs & hr_m) != 0 && (ctx.esums[k].uses & hr_m) == 0) ||
              (ctx.live_after_step[k] & hr_m) == 0) {
            break;
          }
        }
        is_entry_abi_param_copy = src_unmodified_before_p && !has_wider_post_read;
      }
    }
    // Mirrors `reload1.c:2928-2970` + `local-alloc.c:1200-1700, 1722`: a
    // same-size cross-bank FP<->GP copy (`mfc1`/`mtc1`) defining `hr` in `SF`
    // (or `DF`) followed by a mode-punned `SI` (or `DI`) RMW on `hr` (e.g.,
    // `(subreg:SI (reg:SF p) 0)` dying at `s` whose output is reloaded to a
    // spill slot) still defines a distinct single-block pseudo dying at `s`.
    const bool is_cross_bank_mode_pun_copy =
        !is_callee_saved_hr && !steps[p].in_slot && pss != nullptr && pss->SetDest().IsHardReg() &&
        pss->SetDest().RegNo() == hr && !pss->SetDest().flags.volatil &&
        !pss->SetDest().flags.integrated && pss->SetSrc().IsHardReg() &&
        !pss->SetSrc().IsArgPointerReg() && pss->SetSrc().mode == pss->SetDest().mode &&
        ((hr < 32) != (pss->SetSrc().RegNo() < 32)) &&
        HardRegBitMask(hr, pss->SetDest().mode, ctx.df.gp64, ctx.df.fp64) == hr_m &&
        IsSameSizeScalarGpFpModePun(pss->SetDest().mode, read_reg_expr.mode);
    if (steps[p].in_slot || pss == nullptr || !pss->SetDest().IsHardReg() ||
        pss->SetDest().RegNo() != hr ||
        (pss->SetDest().mode != read_reg_expr.mode && !is_cross_bank_mode_pun_copy) ||
        pss->SetDest().flags.volatil || pss->SetDest().flags.integrated ||
        (pss->SetSrc().IsReg() && !is_dead_md_output_reload && !is_entry_abi_param_copy &&
         !is_cross_bank_mode_pun_copy) ||
        ctx.IsSpillOrCsLoadExpr(pss->SetSrc()) ||
        ctx.IsSpillOutputReloadBeforeStep(p, s, hr, read_reg_expr.mode)) {
      return ns;
    }
    if (is_callee_saved_hr && saw_call_between) {
      if (is_entry_abi_param_copy) {
        return p;
      }
      int64_t dummy_off = 0;
      const bool is_invariant_mem =
          pss->SetSrc().op == RtlOp::kMem && !pss->SetSrc().flags.volatil &&
          (pss->SetSrc().flags.unchanging ||
           (!pss->SetSrc().children.empty() && Stage0ConstantAddrBaseP(Stage0UnwrapMemBaseOffset(
                                                   pss->SetSrc().children[0], &dummy_off))));
      if (is_invariant_mem && (ctx.esums[p].uses & hr_m) == 0) {
        return p;
      }
      // Mirrors `local-alloc.c:1855-1870, 2106` + `sched.c:1732`: under `sched2`,
      // a callee-saved FP RMW continuing an existing split-pseudo chain (`p`
      // already carries `(REG_DEAD hr)`) whose other operands were ready before
      // the intervening call can be sunk past that call by `sched2`.
      const bool runs_sched2 = ctx.profile.c_flags.empty()
                                   ? (ctx.profile.optimize_level >= 2)
                                   : ParsedCompilerFlags::Parse(ctx.profile.c_flags).RunsSched2();
      const bool p_has_dead =
          HasRegNote(steps[p].pn->reg_notes, RtlMachineMode::kRegDead, hr) ||
          (ctx.attached_rmw_dead != nullptr && ((*ctx.attached_rmw_dead)[p] & hr_m) != 0);
      if (runs_sched2 && hr >= 32 && p_has_dead && saw_earlier_call &&
          ((ctx.esums[s].uses & ~hr_m) & defs_after_earliest_call) == 0) {
        return p;
      }
      return ns;
    }
    if ((ctx.esums[p].uses & hr_m) == 0 ||
        HasRegNote(steps[p].pn->reg_notes, RtlMachineMode::kRegDead, hr)) {
      bool is_bitfield_rmw_step =
          IsStage0BitfieldMaskAndIorStep(ctx, ctx.b, p, dst.mode, pss->SetSrc(), rhs);
      if (!is_bitfield_rmw_step && dst.mode == RtlMachineMode::kSi &&
          IsStage0BitfieldMaskAndExpr(ctx, ctx.b, s, rhs) &&
          (pss->SetSrc().IsMem() || pss->SetSrc().op == RtlOp::kAnd)) {
        for (size_t k = s + 1; k < ns; ++k) {
          if (ctx.esums[k].is_call || IsAnyControlTransferPattern(steps[k].pn->pattern)) break;
          if ((ctx.esums[k].defs & hr_m) != 0) {
            const RtlExpr* kss = ExtractStage0SingleSet(steps[k].pn->pattern);
            if ((ctx.esums[k].uses & hr_m) == 0 || kss == nullptr || !kss->SetDest().IsHardReg() ||
                kss->SetDest().RegNo() != hr || kss->SetDest().mode != dst.mode) {
              break;
            }
            if (kss->SetSrc().op == RtlOp::kIor) {
              is_bitfield_rmw_step = true;
              break;
            }
          }
        }
      }
      const bool is_fp_const_pool_load =
          pss->SetSrc().op == RtlOp::kConstDouble && hr >= 32 && hr < 64 &&
          (dst.mode == RtlMachineMode::kSf || dst.mode == RtlMachineMode::kDf);
      // Mirrors `optabs.c:expand_binop`, `flow.c:2506-2515`,
      // `config/mips/mips.h:1507-1508` (`SMALL_INT_UNSIGNED`),
      // `config/mips/mips.c:364-372` (`uns_arith_operand`), and
      // `config/mips/mips.md:613-621, 1846-2000`: a non-zero constant forced
      // into a fresh pseudo for `and`/`ashift`, out-of-`SMALL_INT_UNSIGNED`
      // `SImode` `ior`/`xor`, the LHS of `subsi3_internal` (`"dJ"` has no
      // non-zero immediate), or register-only `DImode` bitwise ops (`iordi3`,
      // `!gp64`, or out-of-`'K'` `anddi3`/`xordi3`) dies (`REG_DEAD`) at the
      // consuming op.
      const bool is_non_zero_const_mask_or_shift =
          pss->SetSrc().IsConstInt() && pss->SetSrc().int_val != 0 &&
          (rhs.op == RtlOp::kAnd || rhs.op == RtlOp::kAshift ||
           IsOutOfImmConstOpForMipsRmw(ctx.df.gp64, hr, dst.mode, pss->SetSrc(), rhs));
      const bool is_rotate_rmw_step =
          IsStage0RotateShiftIorStep(ctx, ctx.b, p, s, hr, dst.mode, pss->SetSrc(), rhs);
      if ((IsStage0ConstantReloadSrc(pss->SetSrc()) && !is_fp_const_pool_load &&
           !is_non_zero_const_mask_or_shift) ||
          is_bitfield_rmw_step || is_rotate_rmw_step) {
        return ns;
      }
      return p;
    }
    const bool p_is_lui_ori_second =
        !is_callee_saved_hr && pss->SetSrc().op == RtlOp::kIor &&
        pss->SetSrc().children.size() == 2 && pss->SetSrc().children[1].IsConstInt() &&
        pss->SetSrc().children[1].int_val > 0 && pss->SetSrc().children[1].int_val <= 65535;
    const bool p_is_bitfield_ior_second = !is_callee_saved_hr && dst.mode == RtlMachineMode::kSi &&
                                          pss->SetSrc().op == RtlOp::kIor && rhs.op != RtlOp::kIor;
    const bool p_is_sign_ext_ashift =
        !is_callee_saved_hr &&
        IsStage0SignExtendShiftPair(ctx.df.gp64, dst.mode, pss->SetSrc(), rhs);
    if (p_is_lui_ori_second || p_is_bitfield_ior_second || p_is_sign_ext_ashift) {
      bool matched_pair_head = false;
      bool reached_block_top = true;
      for (size_t rev_q = p; rev_q > 0; --rev_q) {
        const size_t q = rev_q - 1;
        if (ctx.esums[q].is_call || IsAnyControlTransferPattern(steps[q].pn->pattern) ||
            HasStage0LibcallOrRetvalNote(steps[q])) {
          reached_block_top = false;
          break;
        }
        if ((ctx.esums[q].defs & hr_m) != 0) {
          const RtlExpr* qss = ExtractStage0SingleSet(steps[q].pn->pattern);
          if (!steps[q].in_slot && qss != nullptr) {
            const RtlExpr& qdst = UnwrapParadoxicalSubwordSetDest(qss->SetDest());
            const bool qmode_ok =
                qdst.mode == read_reg_expr.mode ||
                (p_is_sign_ext_ashift &&
                 (qdst.mode == RtlMachineMode::kQi || qdst.mode == RtlMachineMode::kHi ||
                  (ctx.df.gp64 && dst.mode == RtlMachineMode::kDi &&
                   qdst.mode == RtlMachineMode::kSi)));
            if (qdst.IsHardReg() && qdst.RegNo() == hr && qmode_ok && !qdst.flags.volatil &&
                !qdst.flags.integrated) {
              if (p_is_lui_ori_second && qss->SetSrc().IsConstInt() &&
                  (qss->SetSrc().int_val & 0xffff) == 0 && (ctx.esums[q].uses & hr_m) == 0) {
                matched_pair_head = true;
              } else if ((p_is_bitfield_ior_second &&
                          IsStage0BitfieldMaskAndExpr(ctx, ctx.b, q, qss->SetSrc())) ||
                         p_is_sign_ext_ashift) {
                if ((ctx.esums[q].uses & hr_m) == 0 ||
                    HasRegNote(steps[q].pn->reg_notes, RtlMachineMode::kRegDead, hr)) {
                  matched_pair_head = true;
                }
              }
            }
          }
          reached_block_top = false;
          break;
        }
        if ((ctx.esums[q].uses & hr_m) != 0) {
          reached_block_top = false;
        }
      }
      // Mirrors `config/mips/mips.md:3208-3221` (`movsi` `large_int` split) +
      // `reorg.c:3508-3620` (`fill_slots_from_thread`): when `reorg` hoisted
      // the `lui` half of a `large_int` load into predecessor delay slot(s) /
      // tails, `ori` at the start of `ctx.b` still completes that same fresh
      // single-block constant pseudo whose lifetime dies at `s`.
      if (!matched_pair_head && p_is_lui_ori_second && reached_block_top &&
          dst.mode == RtlMachineMode::kSi && read_reg_expr.mode == RtlMachineMode::kSi) {
        bool all_lui_hi_defs = false;
        if (HasStage0UnpinnedGlobalInWeb(ctx, ctx.b, hr, read_reg_expr.mode, hr_m,
                                         /*out_all_narrow_loads=*/nullptr,
                                         /*out_in_web_blocks=*/nullptr, &all_lui_hi_defs) &&
            all_lui_hi_defs) {
          matched_pair_head = true;
        }
      }
      if (matched_pair_head) return p;
    }
    return ns;
  }
  return ns;
}

bool VerifyStage0LocalScratchForwardKill(const Stage0RmwCtx& ctx, size_t s, int hr, RegMask hr_m,
                                         bool is_callee_saved_hr, bool is_call_delay_slot,
                                         bool def_is_mem_load, bool def_is_fp_const_pool,
                                         bool def_is_fp_conv_op,
                                         bool def_is_cross_bank_mode_pun_copy,
                                         bool def_is_sign_ext_ashift,
                                         bool def_is_out_of_imm_const_op) {
  const auto& steps = ctx.blk_parsed->steps;
  const size_t ns = steps.size();
  const size_t nb = ctx.cfg.rpo_blocks.size();
  int64_t next_call_arg_bytes = 0;
  for (size_t c = s + 1; c < ns; ++c) {
    if (!ctx.esums[c].is_call) continue;
    steps[c].pn->pattern.Visit([&next_call_arg_bytes](const RtlExpr& n) {
      if (n.op == RtlOp::kCall && n.children.size() >= 2 && n.children[1].op == RtlOp::kConstInt) {
        next_call_arg_bytes = std::max(next_call_arg_bytes, n.children[1].int_val);
      }
    });
    break;
  }
  const int64_t eff_outgoing_args_size =
      std::max<int64_t>(ctx.cfg.sideband.outgoing_args_size, next_call_arg_bytes);
  bool saw_read = false;
  bool killed_in_b = false;
  RegMask pinned_ret_overwrite_mask = 0;
  RegMask annulled_taken_kill_mask = 0;
  auto is_integrated_reg_or_subreg = [](const RtlExpr& d) {
    return (d.IsHardReg() && d.flags.integrated) ||
           (d.IsSubreg() && !d.children.empty() && d.children[0].IsHardReg() &&
            d.children[0].flags.integrated);
  };
  auto is_reorg_bypassed_return_use = [&](size_t use_k) -> bool {
    if (steps[use_k].pn->pattern.op != RtlOp::kUse) return false;
    RegMask slot_ret_mask = pinned_ret_overwrite_mask;
    for (size_t k2 = use_k + 1; k2 < ns; ++k2) {
      if ((ctx.esums[k2].defs & hr_m) == 0) continue;
      if (!steps[k2].in_slot) return false;
      const RtlExpr* k2ss = ExtractStage0SingleSet(steps[k2].pn->pattern);
      if (k2ss != nullptr && is_integrated_reg_or_subreg(k2ss->SetDest())) {
        slot_ret_mask |= (ctx.esums[k2].defs & hr_m);
      }
    }
    return (slot_ret_mask & hr_m) == hr_m;
  };
  auto has_pinned_read_of_mask = [&](const auto& self, const RtlExpr& e, bool in_dst) -> bool {
    if (e.op == RtlOp::kClobber) return false;
    if (e.IsSet()) {
      const bool dst_is_reg_or_subreg =
          e.SetDest().IsReg() || (e.SetDest().IsSubreg() && !e.SetDest().children.empty() &&
                                  e.SetDest().children[0].IsReg());
      return (!dst_is_reg_or_subreg && self(self, e.SetDest(), true)) ||
             self(self, e.SetSrc(), false);
    }
    if (in_dst && e.op == RtlOp::kMem) {
      for (const RtlExpr& ch : e.children) {
        if (self(self, ch, false)) return true;
      }
      return false;
    }
    if (!in_dst && e.IsHardReg() && (e.flags.integrated || e.flags.volatil)) {
      if ((HardRegBitMask(e.RegNo(), e.mode, ctx.df.gp64, ctx.df.fp64) & hr_m) != 0) return true;
    }
    for (const RtlExpr& ch : e.children) {
      if (self(self, ch, in_dst)) return true;
    }
    return false;
  };
  bool saw_mem_store_of_hr = false;
  bool saw_outgoing_arg_store_dead = false;
  bool saw_dying_spill_store_after_rmw = false;
  bool saw_intervening_rmw = false;
  bool saw_pure_reg_dead = false;
  bool saw_pure_non_copy_reg_dead = false;
  for (size_t k = s + 1; k < ns; ++k) {
    const HardRegElemSummary& kes = ctx.esums[k];
    const RtlExpr& kpat = steps[k].pn->pattern;
    if (HasStage0BlockingLibcallOrRetval(steps[k], ctx.df, hr_m)) return false;
    if (kes.is_call) {
      if (is_callee_saved_hr && ((kes.uses | kes.defs) & hr_m) == 0) continue;
      // Mirrors `flow.c:1606-1615` (`propagate_block`) + `local-alloc.c:1200-1700, 1722`
      // (`block_alloc` / `combine_regs`): when `def_s` defined a call-used
      // register `hr`, step `s` modified it in place, and a subsequent pure
      // non-store reader carried `(REG_DEAD hr)` before a `CALL_INSN` that
      // clobbers `hr` (with no memory store of `hr` in between) — or `def_s`
      // loaded an FP `const_double` constant pool entry (`l.s`/`l.d`, folded to
      // `const_double` by Stage 0) whose modified value dies at a pure reader
      // or an outgoing call-arg stack store right before the clobbering
      // `CALL_INSN` with no intervening RMW — or `def_s` was a same-size
      // cross-bank mode-pun copy (`mfc1`/`mtc1`) whose mode-punned RMW result
      // is immediately output-reloaded to a proven spill slot before the call —
      // the call terminates `hr`'s intra-block live range. For non-load GPR ALU
      // RMWs, require a non-copy consumer so a plain copy into a call-arg reg
      // (e.g., `move a0, v0`) does not split an in-place accumulated pseudo.
      if (!is_callee_saved_hr && !saw_mem_store_of_hr &&
          ((def_is_mem_load && saw_pure_reg_dead) || (saw_pure_non_copy_reg_dead && hr < 32) ||
           (!saw_intervening_rmw && (def_is_fp_const_pool || def_is_sign_ext_ashift) &&
            (saw_pure_reg_dead || saw_outgoing_arg_store_dead)) ||
           (!saw_intervening_rmw && def_is_fp_conv_op && saw_pure_non_copy_reg_dead) ||
           (!saw_intervening_rmw &&
            (def_is_cross_bank_mode_pun_copy || def_is_out_of_imm_const_op) &&
            saw_dying_spill_store_after_rmw)) &&
          (kes.uses & hr_m) == 0 && (kes.defs & hr_m) == hr_m) {
        killed_in_b = true;
        break;
      }
      return false;
    }
    if ((kes.uses & hr_m) != 0) {
      if (has_pinned_read_of_mask(has_pinned_read_of_mask, kpat, false)) {
        if (is_reorg_bypassed_return_use(k)) continue;
        return false;
      }
      const RtlExpr* kss_use = ExtractStage0SingleSet(kpat);
      if (kss_use != nullptr && kss_use->SetDest().IsMem()) {
        int64_t off = 0, sz = 0;
        const int64_t outgoing_limit =
            def_is_sign_ext_ashift ? eff_outgoing_args_size : ctx.cfg.sideband.outgoing_args_size;
        const bool is_outgoing_arg_store =
            ExtractStage0SpMem(kss_use->SetDest(), &off, &sz) && off >= 0 &&
            off + sz <= outgoing_limit && kss_use->SetSrc().IsHardReg() &&
            kss_use->SetSrc().RegNo() == hr &&
            HardRegBitMask(kss_use->SetSrc().RegNo(), kss_use->SetSrc().mode, ctx.df.gp64,
                           ctx.df.fp64) == hr_m &&
            (kes.defs & hr_m) == 0 &&
            ((def_is_sign_ext_ashift && (ctx.live_after_step[k] & hr_m) == 0) ||
             HasRegNote(steps[k].pn->reg_notes, RtlMachineMode::kRegDead, hr) ||
             (steps[k].in_slot && k + 1 < ns && steps[k + 1].insn_idx == steps[k].insn_idx &&
              ctx.esums[k + 1].is_call && CountConstZeroRegDeadNotes(steps[k].pn->reg_notes) > 0));
        int64_t spill_off = 0, spill_sz = 0;
        const bool is_proven_spill_dest =
            ExtractStage0SpMem(kss_use->SetDest(), &spill_off, &spill_sz) &&
            !ctx.caller_save_offsets.contains(spill_off) &&
            ResolveProvenBigEndianSpillOffset(spill_off, spill_sz, ctx.proven_spill_offsets,
                                              ctx.df.gp64)
                .has_value();
        const bool is_dying_spill_store =
            !saw_read && !saw_intervening_rmw && kss_use->SetSrc().IsHardReg() &&
            kss_use->SetSrc().RegNo() == hr &&
            HardRegBitMask(kss_use->SetSrc().RegNo(), kss_use->SetSrc().mode, ctx.df.gp64,
                           ctx.df.fp64) == hr_m &&
            (kes.defs & hr_m) == 0 && (ctx.live_after_step[k] & hr_m) == 0 && is_proven_spill_dest;
        if (is_outgoing_arg_store) {
          saw_outgoing_arg_store_dead = true;
        } else if (is_dying_spill_store) {
          saw_dying_spill_store_after_rmw = true;
        } else {
          saw_mem_store_of_hr = true;
        }
      }
      if ((kes.defs & hr_m) != 0) {
        saw_intervening_rmw = true;
      } else {
        const bool k_is_call_slot_dead =
            steps[k].in_slot && k + 1 < ns && steps[k + 1].insn_idx == steps[k].insn_idx &&
            ctx.esums[k + 1].is_call && CountConstZeroRegDeadNotes(steps[k].pn->reg_notes) > 0 &&
            (ctx.esums[k + 1].uses & hr_m) == 0 && (ctx.esums[k + 1].defs & hr_m) == hr_m &&
            (ctx.live_after_step[k] & hr_m) == 0;
        if (HasRegNote(steps[k].pn->reg_notes, RtlMachineMode::kRegDead, hr) ||
            k_is_call_slot_dead) {
          saw_pure_reg_dead = true;
          if (kss_use == nullptr || !kss_use->SetSrc().IsHardReg()) {
            saw_pure_non_copy_reg_dead = true;
          }
        }
      }
      saw_read = true;
    }
    if ((kes.defs & hr_m) != 0) {
      if (steps[k].in_slot && ctx.blk_parsed->seq_slot_wraps[steps[k].insn_idx].flags.in_struct) {
        if ((kes.uses & hr_m) == 0 && k + 1 < ns && steps[k + 1].insn_idx == steps[k].insn_idx &&
            IsConditionalJumpPattern(steps[k + 1].pn->pattern)) {
          annulled_taken_kill_mask |= (kes.defs & hr_m);
        }
        continue;
      }
      const RtlExpr* kss = ExtractStage0SingleSet(kpat);
      const bool is_mem_load_overwrite =
          kss != nullptr &&
          (kss->SetSrc().op == RtlOp::kMem ||
           ((kss->SetSrc().op == RtlOp::kZeroExtend || kss->SetSrc().op == RtlOp::kSignExtend) &&
            !kss->SetSrc().children.empty() && kss->SetSrc().children[0].op == RtlOp::kMem));
      const bool is_pinned_ret_overwrite =
          kss != nullptr && is_integrated_reg_or_subreg(kss->SetDest());
      if (is_pinned_ret_overwrite) pinned_ret_overwrite_mask |= (kes.defs & hr_m);
      const bool is_dead_rmw_overwrite =
          HasRegNote(steps[k].pn->reg_notes, RtlMachineMode::kRegDead, hr) ||
          (ctx.attached_rmw_dead != nullptr && ((*ctx.attached_rmw_dead)[k] & hr_m) != 0);
      if ((kes.uses & hr_m) == 0 || is_mem_load_overwrite || is_dead_rmw_overwrite ||
          (pinned_ret_overwrite_mask & hr_m) == hr_m) {
        if (steps[k].in_slot && k + 1 < ns && steps[k + 1].insn_idx == steps[k].insn_idx &&
            IsConditionalJumpPattern(steps[k + 1].pn->pattern) &&
            (ctx.esums[k + 1].uses & hr_m) != 0) {
          if (has_pinned_read_of_mask(has_pinned_read_of_mask, steps[k + 1].pn->pattern, false)) {
            return false;
          }
          saw_read = true;
        }
        killed_in_b = true;
        break;
      } else if (is_call_delay_slot && is_callee_saved_hr) {
        return false;
      }
    }
  }
  const RegMask exit_live = ctx.b < nb && ctx.df.can_exit[ctx.b] ? ctx.df.live_at_exit : RegMask{0};
  bool dead_at_blk_end = ((ctx.df.live_out[ctx.b] | exit_live) & hr_m) == 0;
  if (!dead_at_blk_end && (annulled_taken_kill_mask & hr_m) == hr_m && (exit_live & hr_m) == 0 &&
      ctx.b + 1 < nb && ctx.cfg.rpo_blocks[ctx.b].successors.size() == 2 &&
      (ctx.df.live_in[ctx.b + 1] & hr_m) == 0) {
    dead_at_blk_end = true;
  }
  if (def_is_cross_bank_mode_pun_copy && (is_callee_saved_hr || !saw_dying_spill_store_after_rmw)) {
    return false;
  }
  return saw_read && (killed_in_b || dead_at_blk_end);
}

bool TryAttachStage0LoadOrLocalScratchDeadNote(const Stage0RmwCtx& ctx, size_t s, int hr,
                                               const RtlExpr& dst, const RtlExpr& rhs,
                                               const RtlExpr& read_reg_expr, RegMask hr_m,
                                               bool direct_non_mem_read, bool mem_addr_read,
                                               bool is_callee_saved_hr, bool pure_entry_abi_arg) {
  if (dst.flags.integrated || (is_callee_saved_hr && !direct_non_mem_read)) return false;
  if (mem_addr_read && !direct_non_mem_read) {
    return TryAttachStage0MemAddrRmwDeadNote(ctx, s, hr, dst, rhs, read_reg_expr, hr_m,
                                             pure_entry_abi_arg);
  }
  const auto& steps = ctx.blk_parsed->steps;
  const size_t ns = steps.size();
  const bool is_call_delay_slot = steps[s].in_slot && s + 1 < ns &&
                                  steps[s + 1].insn_idx == steps[s].insn_idx &&
                                  ctx.esums[s + 1].is_call;
  if (!direct_non_mem_read || (steps[s].in_slot && !is_call_delay_slot)) return false;
  const size_t def_s = FindStage0LocalScratchDefStep(ctx, s, hr, dst, rhs, read_reg_expr, hr_m,
                                                     is_callee_saved_hr, is_call_delay_slot);
  if (def_s >= s) return false;
  const RtlExpr* def_ss = ExtractStage0SingleSet(steps[def_s].pn->pattern);
  const bool def_is_mem_load = def_ss != nullptr && def_ss->SetSrc().IsMem();
  const bool def_is_fp_const_pool =
      def_ss != nullptr && def_ss->SetSrc().op == RtlOp::kConstDouble && hr >= 32 && hr < 64 &&
      (dst.mode == RtlMachineMode::kSf || dst.mode == RtlMachineMode::kDf);
  // Mirrors `optabs.c:3408-3662` (`expand_float`) + `expr.c:547-879`
  // (`convert_move`) + `expr.c:5134-5157, 5480-5491` (`CONVERT_EXPR` /
  // `FLOAT_EXPR`): mode-changing FP conversion ops (`float`, `unsigned_float`,
  // `float_extend`, `float_truncate`) materialize a fresh converted-mode
  // temporary pseudo, whereas same-mode FP ALU ops (`plus`, `neg`, etc.) may
  // update an existing named user variable in place.
  const bool def_is_fp_conv_op =
      def_ss != nullptr && hr >= 32 && hr < 64 &&
      (dst.mode == RtlMachineMode::kSf || dst.mode == RtlMachineMode::kDf) &&
      (def_ss->SetSrc().op == RtlOp::kFloat || def_ss->SetSrc().op == RtlOp::kUnsignedFloat ||
       def_ss->SetSrc().op == RtlOp::kFloatExtend || def_ss->SetSrc().op == RtlOp::kFloatTruncate);
  const bool def_is_cross_bank_mode_pun_copy =
      !is_callee_saved_hr && def_ss != nullptr && def_ss->SetDest().IsHardReg() &&
      def_ss->SetSrc().IsHardReg() && !def_ss->SetSrc().IsArgPointerReg() &&
      ((hr < 32) != (def_ss->SetSrc().RegNo() < 32)) &&
      IsSameSizeScalarGpFpModePun(def_ss->SetDest().mode, read_reg_expr.mode);
  const bool def_is_sign_ext_ashift =
      !is_callee_saved_hr && def_ss != nullptr &&
      IsStage0SignExtendShiftPair(ctx.df.gp64, dst.mode, def_ss->SetSrc(), rhs);
  const bool dst_allows_subword_zero_ext = dst.mode == RtlMachineMode::kSi ||
                                           dst.mode == RtlMachineMode::kHi ||
                                           (ctx.df.gp64 && dst.mode == RtlMachineMode::kDi);
  const bool s_is_subword_zero_ext =
      !is_callee_saved_hr && def_ss != nullptr && dst_allows_subword_zero_ext &&
      rhs.op == RtlOp::kZeroExtend && rhs.children.size() == 1 &&
      rhs.children[0].op == RtlOp::kSubreg && rhs.children[0].int_val == 0 &&
      (rhs.children[0].mode == RtlMachineMode::kQi ||
       (dst.mode != RtlMachineMode::kHi && rhs.children[0].mode == RtlMachineMode::kHi)) &&
      rhs.children[0].children.size() == 1 && rhs.children[0].children[0].IsHardReg() &&
      rhs.children[0].children[0].RegNo() == hr;
  const bool def_is_out_of_imm_const_op =
      !is_callee_saved_hr && def_ss != nullptr &&
      IsOutOfImmConstOpForMipsRmw(ctx.df.gp64, hr, dst.mode, def_ss->SetSrc(), rhs);
  if (!VerifyStage0LocalScratchForwardKill(
          ctx, s, hr, hr_m, is_callee_saved_hr, is_call_delay_slot, def_is_mem_load,
          def_is_fp_const_pool, def_is_fp_conv_op, def_is_cross_bank_mode_pun_copy,
          def_is_sign_ext_ashift || s_is_subword_zero_ext, def_is_out_of_imm_const_op)) {
    return false;
  }
  ctx.AttachDeadNote(s, hr, dst);
  return true;
}

// Mirrors `jump.c:2371-2563` (`do_cross_jump`) + `reorg.c:2195-2260` +
// `local-alloc.c:1266-1300` (`combine_regs`): when a multi-predecessor
// pure-fallthrough store tail has an RMW `(set (reg hr) (op (reg hr) (reg dr)))`
// carrying `(REG_DEAD dr)` either at `s == 0` of the tail itself or stolen into
// every predecessor's delay slot / fallthrough tail ahead of the store block,
// `hr` dies at a store in the tail block, and every predecessor defines both
// `hr` and `dr` before the RMW, restore `(REG_DEAD hr)` on the RMW.
bool TryAttachStage0CrossJumpedStoreTailRmwDeadNote(const Stage0RmwCtx& ctx, size_t s, int hr,
                                                    const RtlExpr& dst, const RtlExpr& rhs,
                                                    RegMask hr_m, bool direct_non_mem_read,
                                                    bool is_callee_saved_hr) {
  const auto& steps = ctx.blk_parsed->steps;
  const size_t ns = steps.size(), nb = ctx.cfg.rpo_blocks.size();
  if (!direct_non_mem_read || is_callee_saved_hr || dst.flags.integrated || rhs.op == RtlOp::kReg ||
      rhs.op == RtlOp::kMem || !((hr >= 2 && hr <= 15) || hr == 24 || hr == 25)) {
    return false;
  }
  int other_dead_r = -1;
  RtlMachineMode other_dead_mode = RtlMachineMode::kSi;
  if (steps[s].in_slot) {
    const RegMask dying = ctx.esums[s].uses & ~hr_m & ~ctx.live_after_step[s];
    for (int dr = 2; dr < 32 && other_dead_r < 0; ++dr) {
      if (dr != 28 && dr != 29 && ((dying >> dr) & RegMask{1}) != 0) other_dead_r = dr;
    }
    if (other_dead_r < 0 || CountConstZeroRegDeadNotes(steps[s].pn->reg_notes) != 1) return false;
    steps[s].pn->pattern.Visit([&](const RtlExpr& n) {
      if (n.IsHardReg() && !n.IsArgPointerReg() && n.RegNo() == other_dead_r) {
        other_dead_mode = n.mode;
      }
    });
  } else {
    for (const RtlRegNote& n : steps[s].pn->reg_notes) {
      if (n.kind == RtlMachineMode::kRegDead && n.datum.IsHardReg() && !n.datum.IsArgPointerReg() &&
          n.datum.RegNo() != hr && n.datum.RegNo() >= 2 && n.datum.RegNo() < 32 &&
          n.datum.RegNo() != 28 && n.datum.RegNo() != 29) {
        other_dead_r = n.datum.RegNo();
        other_dead_mode = n.datum.mode;
        break;
      }
    }
  }
  if (other_dead_r < 0) return false;

  auto pred_tail_step = [&](size_t pb, size_t succ_b) -> size_t {
    const auto& psteps = ctx.StepsOf(pb);
    if (pb + 1 == succ_b && !psteps.empty() && !psteps.back().in_slot &&
        !IsAnyControlTransferPattern(psteps.back().pn->pattern)) {
      return psteps.size() - 1;
    }
    if (psteps.size() >= 2 && psteps[psteps.size() - 2].in_slot &&
        psteps[psteps.size() - 2].insn_idx == psteps.back().insn_idx &&
        IsSimpleUncondJumpSummaryPattern(psteps.back().pn->pattern)) {
      return psteps.size() - 2;
    }
    return psteps.size();
  };

  const auto& blk = ctx.cfg.rpo_blocks[ctx.b];
  size_t store_b = nb, store_scan_start = 0;
  bool stolen_in_preds = false;
  if (s == 0 && !steps[0].in_slot && ns >= 2 && ctx.b > 0 && ctx.b + 1 < nb) {
    store_b = ctx.b;
    store_scan_start = 1;
  } else if (blk.successors.size() == 1 && blk.successors[0] > ctx.b &&
             blk.successors[0] + 1 < nb && s == pred_tail_step(ctx.b, blk.successors[0])) {
    store_b = blk.successors[0];
    stolen_in_preds = true;
  }
  if (store_b >= nb || (ctx.df.live_out[store_b] & hr_m) != 0) return false;
  const auto& store_blk = ctx.cfg.rpo_blocks[store_b];
  if (!store_blk.has_label || !store_blk.addr_vec_targets.empty() ||
      store_blk.successors.size() != 1 || store_blk.successors[0] != store_b + 1 ||
      ctx.block_preds[store_b].size() < 2) {
    return false;
  }
  for (const RtlBasicBlock& b_scan : ctx.cfg.rpo_blocks) {
    if (std::find(b_scan.addr_vec_targets.begin(), b_scan.addr_vec_targets.end(), store_b) !=
        b_scan.addr_vec_targets.end()) {
      return false;
    }
  }
  const auto& ssteps = ctx.StepsOf(store_b);
  bool killed_by_store = false;
  for (size_t k = store_scan_start; k < ssteps.size(); ++k) {
    const HardRegElemSummary kes = ctx.SummaryOf(store_b, k);
    if (kes.is_call || IsAnyControlTransferPattern(ssteps[k].pn->pattern) ||
        (kes.defs & hr_m) != 0) {
      break;
    }
    if (HasRegNote(ssteps[k].pn->reg_notes, RtlMachineMode::kRegDead, hr)) {
      const RtlExpr* kset = ExtractStage0SingleSet(ssteps[k].pn->pattern);
      killed_by_store = (kset != nullptr && kset->SetDest().op == RtlOp::kMem &&
                         kset->SetSrc().IsHardReg() && kset->SetSrc().RegNo() == hr);
      break;
    }
  }
  if (!killed_by_store) return false;

  const RegMask other_m = HardRegBitMask(other_dead_r, other_dead_mode, ctx.df.gp64, ctx.df.fp64);
  for (size_t pb : ctx.block_preds[store_b]) {
    if (pb >= store_b) return false;
    const auto& psteps = ctx.StepsOf(pb);
    size_t scan_end = psteps.size();
    if (stolen_in_preds) {
      scan_end = pred_tail_step(pb, store_b);
      if (scan_end >= psteps.size() || psteps[scan_end].pn->pattern != steps[s].pn->pattern) {
        return false;
      }
    }
    bool defines_hr = false, defines_other = false;
    const RtlExpr* last_hr_def_src = nullptr;
    size_t last_hr_def_step = 0;
    for (size_t pi = 0; pi < scan_end; ++pi) {
      const HardRegElemSummary pes = ctx.SummaryOf(pb, pi);
      if (pes.is_call) {
        const RegMask clob = pes.defs & ~pes.explicit_sets;
        if ((clob & hr_m) != 0) {
          defines_hr = false;
          last_hr_def_src = nullptr;
        }
        if ((clob & other_m) != 0) defines_other = false;
        if ((pes.explicit_sets & hr_m) == hr_m) {
          defines_hr = true;
          last_hr_def_src = nullptr;
        }
        if ((pes.explicit_sets & other_m) == other_m) defines_other = true;
        continue;
      }
      if ((pes.defs & hr_m) == hr_m) {
        defines_hr = true;
        const RtlExpr* pss = ExtractStage0SingleSet(psteps[pi].pn->pattern);
        last_hr_def_src = (pss != nullptr) ? &pss->SetSrc() : nullptr;
        last_hr_def_step = pi;
      }
      if ((pes.defs & other_m) == other_m) defines_other = true;
    }
    if (!defines_hr || !defines_other) return false;
    if (last_hr_def_src != nullptr &&
        IsStage0BitfieldMaskAndIorStep(ctx, pb, last_hr_def_step, dst.mode, *last_hr_def_src,
                                       rhs)) {
      return false;
    }
  }
  ctx.AttachDeadNote(s, hr, dst);
  return true;
}

bool TryAttachStage0CaseCDeadNote(const Stage0RmwCtx& ctx, size_t s, int hr, const RtlExpr& dst,
                                  const RtlExpr& rhs, const RtlExpr& read_reg_expr, RegMask hr_m,
                                  bool direct_non_mem_read, bool is_callee_saved_hr) {
  const auto& steps = ctx.blk_parsed->steps;
  const size_t ns = steps.size();
  const size_t nb = ctx.cfg.rpo_blocks.size();
  bool has_later_in_place_rmw_only = false;
  bool all_later_in_place_rmws_are_ior = true;
  for (size_t k = s + 1; k < ns; ++k) {
    if (ctx.esums[k].is_call && (ctx.esums[k].uses & hr_m) != 0) {
      return false;
    }
    if ((ctx.esums[k].defs & hr_m) != 0) {
      if (!ctx.esums[k].is_call && (ctx.esums[k].uses & hr_m) == hr_m &&
          !HasRegNote(steps[k].pn->reg_notes, RtlMachineMode::kRegDead, hr)) {
        has_later_in_place_rmw_only = true;
        const RtlExpr* kss = ExtractStage0SingleSet(steps[k].pn->pattern);
        if (kss == nullptr || !kss->SetDest().IsHardReg() || kss->SetDest().RegNo() != hr ||
            kss->SetDest().mode != dst.mode || kss->SetSrc().op != RtlOp::kIor) {
          all_later_in_place_rmws_are_ior = false;
        }
        continue;
      }
      return false;
    }
  }
  bool live_at_other_succ = false;
  ForEachStage0CfgSucc(ctx.cfg.rpo_blocks[ctx.b], nb, [&](size_t succ) {
    if (succ != ctx.b && (ctx.df.live_in[succ] & hr_m) != 0) live_at_other_succ = true;
  });
  if (!live_at_other_succ) return false;
  size_t def_s = ns;
  size_t in_place_rmw_steps = 0;
  bool saw_only_lui_ori_rmw = true;
  bool matched_bitfield_const_mask_and_before_ior = false;
  bool saw_intermediate_read = false;
  bool crosses_call_between_def_and_s = false;
  bool valid_def = false;
  for (size_t rev = s; rev > 0; --rev) {
    const size_t p = rev - 1;
    const RtlExpr& ppat = steps[p].pn->pattern;
    if ((ctx.esums[p].defs & hr_m) != 0) {
      if (!steps[p].in_slot && !ctx.esums[p].is_call && !IsAnyControlTransferPattern(ppat) &&
          !HasStage0LibcallOrRetvalNote(steps[p])) {
        const RtlExpr* pss = ExtractStage0SingleSet(ppat);
        if (pss != nullptr && pss->SetDest().IsHardReg() && pss->SetDest().RegNo() == hr &&
            pss->SetDest().mode == read_reg_expr.mode &&
            pss->SetDest().raw_mode == read_reg_expr.raw_mode &&
            pss->SetDest().flags == read_reg_expr.flags && !pss->SetSrc().IsReg()) {
          // Mirrors `stmt.c:2435-2451` (`preserve_subexpressions_p`),
          // `expr.c:4066-4067`, and `local-alloc.c:2103-2182`: when
          // `-fexpensive-optimizations` is enabled, `subtarget` is cleared so a
          // single-`SET` `PARALLEL` producer writes a fresh pseudo that dies at
          // `s`. Even without `-fexpensive-optimizations` (`-O1`), if a
          // non-call-crossing single-insn clobber/def strictly inside `(p, s)`
          // (dead immediately before `m`, unread at `m`, and dead immediately
          // after `m`) spills into a callee-saved GPR (`16..23`), `local_alloc`
          // (which scans `2..15` before `16..23`) proves `hr` in `2..15` was
          // occupied by a distinct block-local pseudo over `[p .. s]`.
          bool inner_local_spilled_to_callee_saved_gpr = false;
          if (ppat.IsParallel() && !is_callee_saved_hr && hr >= 2 && hr < 16 &&
              !crosses_call_between_def_and_s) {
            for (size_t m = p + 1; m < s && !inner_local_spilled_to_callee_saved_gpr; ++m) {
              const RegMask live_before_m = ctx.live_after_step[m - 1];
              for (const RtlRegNote& note : steps[m].pn->reg_notes) {
                if (note.kind == RtlMachineMode::kRegUnused && note.datum.IsHardReg() &&
                    !note.datum.IsArgPointerReg() && note.datum.RegNo() >= 16 &&
                    note.datum.RegNo() <= 23) {
                  const RegMask cs_m =
                      HardRegBitMask(note.datum.RegNo(), note.datum.mode, ctx.df.gp64, ctx.df.fp64);
                  if ((ctx.esums[m].defs & cs_m) != 0 && (ctx.esums[m].uses & cs_m) == 0 &&
                      (live_before_m & cs_m) == 0 && (ctx.live_after_step[m] & cs_m) == 0) {
                    inner_local_spilled_to_callee_saved_gpr = true;
                    break;
                  }
                }
              }
            }
          }
          const bool allow_single_set_parallel_def =
              ppat.IsParallel() &&
              (ParseCompilationProfileFlags(ctx.profile).flag_expensive_optimizations ||
               inner_local_spilled_to_callee_saved_gpr);
          // Mirrors `expmed.c:691-709` (`store_fixed_bit_field`): bitfield
          // clear+insert emits `temp = expand_binop(and_optab, op0, mask_rtx)`
          // (where the constant / `lui+ori` mask register `hr` dies at `and`),
          // followed by in-place `temp = expand_binop(ior_optab, temp, value,
          // temp)` (`subtarget = temp`, no `REG_DEAD` on `ior`). Allow `and`
          // to attach `(REG_DEAD hr)` despite the subsequent in-place `ior`
          // RMW on `hr` (which is itself kept deathless by `is_and_ior_init`).
          const bool is_bitfield_const_mask_and_before_ior =
              has_later_in_place_rmw_only && all_later_in_place_rmws_are_ior &&
              dst.mode == RtlMachineMode::kSi && rhs.op == RtlOp::kAnd &&
              ((in_place_rmw_steps == 0 && pss->SetSrc().IsConstInt()) ||
               (in_place_rmw_steps == 1 && saw_only_lui_ori_rmw && pss->SetSrc().IsConstInt() &&
                (pss->SetSrc().int_val & 0xffff) == 0));
          if (((ctx.esums[p].uses & hr_m) == 0 ||
               HasRegNote(steps[p].pn->reg_notes, RtlMachineMode::kRegDead, hr)) &&
              (ppat.IsSet() || allow_single_set_parallel_def) &&
              (!has_later_in_place_rmw_only ||
               (in_place_rmw_steps == 0 && inner_local_spilled_to_callee_saved_gpr) ||
               is_bitfield_const_mask_and_before_ior)) {
            if (!ctx.IsSpillOrCsLoadExpr(pss->SetSrc()) &&
                !ctx.IsSpillOutputReloadBeforeStep(p, s, hr, read_reg_expr.mode)) {
              def_s = p;
              valid_def = true;
              matched_bitfield_const_mask_and_before_ior = is_bitfield_const_mask_and_before_ior;
            }
            break;
          }
          bool p_direct_read = false;
          auto check_p_rhs = [&](const auto& self, const RtlExpr& e) -> void {
            if (e.op == RtlOp::kMem) return;
            if (e.IsHardReg() && e.RegNo() == hr && e.mode == read_reg_expr.mode &&
                e.raw_mode == read_reg_expr.raw_mode && e.flags == read_reg_expr.flags) {
              p_direct_read = true;
              return;
            }
            for (const RtlExpr& ch : e.children) self(self, ch);
          };
          check_p_rhs(check_p_rhs, pss->SetSrc());
          if ((ctx.esums[p].uses & hr_m) != 0 && p_direct_read &&
              !HasRegNote(steps[p].pn->reg_notes, RtlMachineMode::kRegDead, hr) &&
              HasStage0OnlyUnpinnedReadsOfMask(ppat, ctx.df, hr, read_reg_expr.mode, hr_m)) {
            const RtlExpr& prhs = pss->SetSrc();
            const bool is_ori_lo16_rmw = prhs.op == RtlOp::kIor && prhs.children.size() == 2 &&
                                         prhs.children[1].IsConstInt() &&
                                         prhs.children[1].int_val > 0 &&
                                         prhs.children[1].int_val <= 65535;
            if (!is_ori_lo16_rmw) {
              saw_only_lui_ori_rmw = false;
            }
            ++in_place_rmw_steps;
            continue;
          }
        }
      }
      break;
    }
    if (ctx.esums[p].is_call) {
      if ((ctx.esums[p].uses & hr_m) != 0) break;
      crosses_call_between_def_and_s = true;
    }
    if (IsAnyControlTransferPattern(ppat)) break;
    if ((ctx.esums[p].uses & hr_m) != 0) {
      if (!HasStage0OnlyUnpinnedReadsOfMask(ppat, ctx.df, hr, read_reg_expr.mode, hr_m)) break;
      saw_intermediate_read = true;
    }
  }
  if (!valid_def || def_s >= s) return false;
  // Mirrors `local-alloc.c:470-478, 2103-2182` (`#ifndef REG_ALLOC_ORDER`) +
  // `toplev.c:3092-3120`: when `sched2` does not run (`!RunsSched2()`), post-
  // reload instruction order preserves `.08.lreg` register lifetimes, so any
  // lower caller-saved register free across `[def_s .. s]` (for both callee-
  // saved and higher caller-saved `hr`) proves `def_s..s` cannot be a separate
  // single-block local pseudo. Under `sched2`, keep the guard restricted to
  // callee-saved `hr` because `sched2` can move a single lower caller-saved
  // register's lifetime out of `[def_s .. s]` after `local_alloc`.
  const bool check_lower_caller_saved_free =
      is_callee_saved_hr || !ParseCompilationProfileFlags(ctx.profile).RunsSched2();
  if (check_lower_caller_saved_free && !crosses_call_between_def_and_s &&
      (ctx.esums[def_s].uses & hr_m) == 0 &&
      HasLowerCallerSavedRegFreeAcrossSpan(ctx, def_s, s, hr, read_reg_expr.mode,
                                           /*require_unused_at_def=*/!is_callee_saved_hr)) {
    return false;
  }
  if ((ctx.df.live_in[ctx.b] & hr_m) != 0) {
    if (is_callee_saved_hr && !crosses_call_between_def_and_s) return false;
    for (int tmp_r = 2; tmp_r < kMipsFirstPseudoRegister; ++tmp_r) {
      const RegMask tmp_m = RegMask{1} << tmp_r;
      if (tmp_r == hr || (ctx.esums[def_s].uses & tmp_m) == 0 ||
          (ctx.live_after_step[def_s] & tmp_m) != 0) {
        continue;
      }
      for (size_t rev_q = def_s; rev_q > 0; --rev_q) {
        const size_t q = rev_q - 1;
        if ((ctx.esums[q].defs & tmp_m) != 0) {
          if ((ctx.esums[q].uses & hr_m) != 0 && (ctx.live_after_step[q] & hr_m) == 0) return false;
          break;
        }
      }
    }
  } else if (def_s == 0 && ctx.b > 0 && ctx.block_preds[ctx.b].size() == 1 &&
             ctx.block_preds[ctx.b][0] + 1 == ctx.b && (ctx.df.live_in[ctx.b - 1] & hr_m) != 0) {
    const size_t pred = ctx.b - 1;
    const auto& psteps = ctx.StepsOf(pred);
    for (int tmp_r = 2; tmp_r < kMipsFirstPseudoRegister; ++tmp_r) {
      const RegMask tmp_m = RegMask{1} << tmp_r;
      if (tmp_r == hr || (ctx.esums[def_s].uses & tmp_m) == 0 ||
          (ctx.live_after_step[def_s] & tmp_m) != 0) {
        continue;
      }
      for (size_t rev_q = psteps.size(); rev_q > 0; --rev_q) {
        const size_t q = rev_q - 1;
        const HardRegElemSummary qes = ctx.SummaryOf(pred, q);
        if ((qes.defs & hr_m) != 0) break;
        if ((qes.defs & tmp_m) != 0) {
          if (psteps[q].in_slot && (qes.uses & hr_m) != 0) return false;
          break;
        }
      }
    }
  }
  if ((!direct_non_mem_read || in_place_rmw_steps > 0 || saw_intermediate_read ||
       steps[s].in_slot) &&
      !IsStage0UnpinnedOutWebFromStep(ctx, ctx.b, s + 1, hr, dst.mode, hr_m,
                                      /*require_global=*/true,
                                      /*forbid_merge_unmod_out=*/nullptr)) {
    return false;
  }
  const RtlExpr* def_ss = ExtractStage0SingleSet(steps[def_s].pn->pattern);
  if (def_ss == nullptr) return false;
  const RtlExpr& def_rhs = def_ss->SetSrc();
  if (in_place_rmw_steps >= 1 && def_rhs.op == RtlOp::kMem) {
    for (size_t k = s + 1; k < ns; ++k) {
      if (steps[k].pn->pattern.IsSet() && steps[k].pn->pattern.SetDest() == def_rhs &&
          (ctx.esums[k].uses & hr_m) != 0) {
        return false;
      }
      if (ctx.esums[k].is_call || IsAnyControlTransferPattern(steps[k].pn->pattern)) break;
    }
  }
  bool earlier_def_in_b = false;
  for (size_t e = 0; e < def_s; ++e) {
    if ((ctx.esums[e].defs & hr_m) != 0) {
      earlier_def_in_b = true;
      break;
    }
  }
  const bool is_const_init = ctx.b == 0 && !earlier_def_in_b && !saw_intermediate_read &&
                             (def_rhs.IsConstInt() || def_rhs.op == RtlOp::kConstDouble ||
                              def_rhs.op == RtlOp::kSymbolRef || def_rhs.op == RtlOp::kLabelRef ||
                              def_rhs.op == RtlOp::kConst);
  const bool is_lui_ori_const_init = def_rhs.IsConstInt() && (def_rhs.int_val & 0xffff) == 0 &&
                                     rhs.op == RtlOp::kIor && rhs.children.size() == 2 &&
                                     rhs.children[1].IsConstInt() && rhs.children[1].int_val > 0 &&
                                     rhs.children[1].int_val <= 65535;
  const bool is_high_lo_init =
      !earlier_def_in_b && def_rhs.op == RtlOp::kHigh &&
      (rhs.op == RtlOp::kIor || rhs.op == RtlOp::kPlus || rhs.op == RtlOp::kLoSum);
  const bool is_and_ior_init = def_rhs.op == RtlOp::kAnd && rhs.op == RtlOp::kIor;
  const bool is_rotate_shift_ior_init =
      IsStage0RotateShiftIorStep(ctx, ctx.b, def_s, s, hr, dst.mode, def_rhs, rhs);
  if (direct_non_mem_read && in_place_rmw_steps == 0 &&
      ((is_const_init && !matched_bitfield_const_mask_and_before_ior) || is_lui_ori_const_init ||
       is_high_lo_init || is_and_ior_init || is_rotate_shift_ior_init)) {
    return false;
  }
  ctx.AttachDeadNote(s, hr, direct_non_mem_read ? dst : read_reg_expr);
  return true;
}

bool TryHandleStage0CaseAReturnRmw(const Stage0RmwCtx& ctx, size_t s, int hr, const RtlExpr& pat,
                                   const RtlExpr& rhs, const RtlExpr& read_reg_expr, RegMask hr_m,
                                   RegMask read_m, bool direct_non_mem_read, bool mem_addr_read,
                                   bool has_seq_head, bool slot_in_struct) {
  const auto& steps = ctx.blk_parsed->steps;
  const size_t ns = steps.size();
  const size_t nb = ctx.cfg.rpo_blocks.size();
  if ((!direct_non_mem_read && !mem_addr_read) || (hr != 2 && (!direct_non_mem_read || hr != 32))) {
    return true;
  }
  if (steps[s].in_slot && IsStage0ReorgOppositeReturnSlotComp(ctx.cfg, ctx.b, pat)) return true;
  const RtlMachineMode req_mode = read_reg_expr.mode;
  const std::string& req_raw_mode = read_reg_expr.raw_mode;
  const RegMask req_m = read_m;
  auto expr_has_mem = [](const RtlExpr& e) {
    bool found = false;
    e.Visit([&](const RtlExpr& n) {
      if (n.op == RtlOp::kMem) found = true;
    });
    return found;
  };
  bool valid_ret_def = false;
  bool saw_prior_write_or_bad = false;
  bool saw_unpinned_rmw = false;
  bool chain_reads_external = ((ctx.esums[s].uses & ~req_m) != 0) || expr_has_mem(rhs);
  for (size_t rev = s; rev > 0; --rev) {
    const size_t p = rev - 1;
    const RtlExpr& ppat = steps[p].pn->pattern;
    if (steps[s].in_slot && ppat.op == RtlOp::kUse) continue;
    if (steps[p].in_slot || (!ctx.esums[p].is_call && IsAnyControlTransferPattern(ppat))) {
      saw_prior_write_or_bad = true;
      break;
    }
    if (ctx.esums[p].is_call && (ctx.esums[p].defs & req_m) == 0 &&
        (ctx.esums[p].uses & req_m) != 0) {
      saw_prior_write_or_bad = true;
      break;
    }
    if (HasStage0LibcallOrRetvalNote(steps[p])) {
      if (((ctx.esums[p].defs | ctx.esums[p].uses) & req_m) == 0) continue;
      if (saw_unpinned_rmw && (ctx.esums[p].defs & req_m) != 0 &&
          std::any_of(steps[p].pn->reg_notes.begin(), steps[p].pn->reg_notes.end(),
                      [](const RtlRegNote& n) { return n.kind == RtlMachineMode::kRegRetval; })) {
        valid_ret_def = true;
        break;
      }
      saw_prior_write_or_bad = true;
      break;
    }
    if ((ctx.esums[p].defs & req_m) != 0) {
      saw_prior_write_or_bad = true;
      if (saw_unpinned_rmw && ctx.esums[p].is_call &&
          (ctx.esums[p].explicit_sets & req_m) == req_m) {
        valid_ret_def = true;
        break;
      }
      const RtlExpr* pss = ExtractStage0SetForHardReg(ppat, steps[p].pn->reg_notes, hr);
      if (!ctx.esums[p].is_call && pss != nullptr && pss->SetDest().IsHardReg() &&
          pss->SetDest().RegNo() == hr && pss->SetDest().mode == req_mode &&
          pss->SetDest().raw_mode == req_raw_mode && !pss->SetDest().flags.volatil &&
          !pss->SetDest().flags.integrated && !ctx.IsSpillOrCsLoadExpr(pss->SetSrc()) &&
          (!pss->SetSrc().IsConstInt() || chain_reads_external)) {
        auto all_mask_reads_are_uservar = [&]() {
          bool ok = true;
          bool saw_uservar = false;
          auto walk = [&](const auto& self, const RtlExpr& e, bool in_dst) -> void {
            if (!ok) return;
            if (e.op == RtlOp::kClobber) return;
            if (e.IsSet()) {
              if (!e.SetDest().IsReg()) self(self, e.SetDest(), /*in_dst=*/true);
              self(self, e.SetSrc(), /*in_dst=*/false);
              return;
            }
            if (in_dst && e.op == RtlOp::kMem) {
              for (const RtlExpr& ch : e.children) self(self, ch, /*in_dst=*/false);
              return;
            }
            if (e.IsHardReg() && !e.IsArgPointerReg() && e.RegNo() >= 0 && e.RegNo() < 64) {
              const RegMask em = HardRegBitMask(e.RegNo(), e.mode, ctx.df.gp64, ctx.df.fp64);
              if ((em & req_m) != 0) {
                if (!in_dst && e.flags.volatil) {
                  saw_uservar = true;
                } else {
                  ok = false;
                }
              }
              return;
            }
            for (const RtlExpr& ch : e.children) self(self, ch, in_dst);
          };
          walk(walk, ppat, /*in_dst=*/false);
          return ok && saw_uservar;
        };
        // Mirrors `emit-rtl.c` + `reload1.c:alter_reg`: a `REG_USERVAR_P`
        // (`flags.volatil`) operand cannot alias a non-`REG_USERVAR_P`
        // compiler-temporary destination (`pss->SetDest()`), so overwriting
        // `req_m` freshly defines the temporary even when `ReconstructRtlLiveness`
        // dropped the killed user-variable `REG_DEAD` note before normalization.
        if ((ctx.esums[p].uses & req_m) == 0 ||
            HasRegNote(steps[p].pn->reg_notes, RtlMachineMode::kRegDead, hr) ||
            all_mask_reads_are_uservar()) {
          valid_ret_def = true;
          break;
        }
        if (!pss->SetSrc().IsReg() &&
            HasStage0OnlyUnpinnedReadsOfMask(ppat, ctx.df, hr, req_mode, req_m)) {
          saw_unpinned_rmw = true;
          chain_reads_external = chain_reads_external || ((ctx.esums[p].uses & ~req_m) != 0) ||
                                 expr_has_mem(pss->SetSrc());
          continue;
        }
      }
      if (!ctx.df.gp64 && saw_unpinned_rmw && hr == 2 && req_mode == RtlMachineMode::kDi &&
          !ctx.esums[p].is_call && p > 0 && !ctx.esums[p - 1].is_call && !steps[p - 1].in_slot) {
        const RtlExpr* pss0 = ExtractStage0SingleSet(ppat);
        const RtlExpr* pss1 = ExtractStage0SingleSet(steps[p - 1].pn->pattern);
        if (pss0 != nullptr && pss1 != nullptr && pss0->SetDest().IsHardReg() &&
            pss0->SetDest().mode == RtlMachineMode::kSi && !pss0->SetDest().flags.integrated &&
            pss1->SetDest().IsHardReg() && pss1->SetDest().mode == RtlMachineMode::kSi &&
            !pss1->SetDest().flags.integrated &&
            ((pss0->SetDest().RegNo() == 2 && pss1->SetDest().RegNo() == 3) ||
             (pss0->SetDest().RegNo() == 3 && pss1->SetDest().RegNo() == 2))) {
          valid_ret_def = true;
          break;
        }
      }
      break;
    }
    if ((ctx.esums[p].uses & req_m) != 0 &&
        !HasStage0OnlyUnpinnedReadsOfMask(ppat, ctx.df, hr, req_mode, req_m)) {
      saw_prior_write_or_bad = true;
      break;
    }
  }
  if (!valid_ret_def && !saw_prior_write_or_bad) {
    valid_ret_def = HasStage0UnpinnedGlobalInWeb(ctx, ctx.b, hr, req_mode, req_m);
  }
  if (!valid_ret_def) return true;

  bool is_loop_carried_ret_acc = false;
  const size_t after_s = has_seq_head ? (s + 2) : (s + 1);
  bool killed_after_in_b = false;
  for (size_t k = after_s; k < ns; ++k) {
    if ((ctx.esums[k].defs & hr_m) == hr_m) {
      killed_after_in_b = true;
      break;
    }
  }
  bool killed_before_in_b = false;
  for (size_t k = 0; k < s; ++k) {
    if ((ctx.esums[k].defs & hr_m) == hr_m) {
      killed_before_in_b = true;
      break;
    }
  }
  auto block_in_hr_live_cycle = [&](size_t start_b) -> bool {
    if ((ctx.df.live_out[start_b] & hr_m) == 0) return false;
    std::vector<bool> cvis(nb, false);
    std::vector<size_t> cq;
    ForEachStage0CfgSucc(ctx.cfg.rpo_blocks[start_b], nb, [&](size_t succ) {
      if (succ == start_b) {
        cvis[start_b] = true;
        return;
      }
      if (!cvis[succ] && (ctx.df.live_in[succ] & hr_m) != 0) {
        cvis[succ] = true;
        cq.push_back(succ);
      }
    });
    if (cvis[start_b]) return true;
    for (size_t ci = 0; ci < cq.size(); ++ci) {
      const size_t cb = cq[ci];
      if ((ctx.df.live_out[cb] & hr_m) == 0) continue;
      ForEachStage0CfgSucc(ctx.cfg.rpo_blocks[cb], nb, [&](size_t succ) {
        if (succ == start_b) {
          cvis[start_b] = true;
          return;
        }
        if (!cvis[succ] && (ctx.df.live_in[succ] & hr_m) != 0) {
          cvis[succ] = true;
          cq.push_back(succ);
        }
      });
      if (cvis[start_b]) return true;
    }
    return false;
  };
  if (!killed_after_in_b && (ctx.df.live_out[ctx.b] & hr_m) != 0) {
    std::vector<bool> vis(nb, false);
    std::vector<size_t> q;
    const auto& b_succs = ctx.cfg.rpo_blocks[ctx.b].successors;
    const bool slot_only_taken =
        slot_in_struct && has_seq_head && ctx.b + 1 < nb &&
        std::any_of(b_succs.begin(), b_succs.end(), [b = ctx.b](size_t sb) { return sb != b + 1; });
    ForEachStage0CfgSucc(ctx.cfg.rpo_blocks[ctx.b], nb, [&](size_t succ) {
      if (slot_only_taken && succ == ctx.b + 1) return;
      if (succ == ctx.b && !killed_before_in_b) {
        is_loop_carried_ret_acc = true;
        return;
      }
      if (!vis[succ] && (ctx.df.live_in[succ] & hr_m) != 0) {
        vis[succ] = true;
        q.push_back(succ);
      }
    });
    for (size_t qi = 0; qi < q.size() && !is_loop_carried_ret_acc; ++qi) {
      const size_t cur_b = q[qi];
      const auto& cur_steps = ctx.StepsOf(cur_b);
      bool reads_hr_here = false;
      bool killed_here = false;
      for (size_t k = 0; k < cur_steps.size(); ++k) {
        const HardRegElemSummary kes = ctx.SummaryOf(cur_b, k);
        if ((kes.uses & hr_m) != 0 && cur_steps[k].pn->pattern.op != RtlOp::kUse) {
          reads_hr_here = true;
          break;
        }
        if ((kes.defs & hr_m) == hr_m) {
          killed_here = true;
          break;
        }
      }
      if (reads_hr_here && block_in_hr_live_cycle(cur_b)) {
        is_loop_carried_ret_acc = true;
        break;
      }
      if (!killed_here && (ctx.df.live_out[cur_b] & hr_m) != 0) {
        ForEachStage0CfgSucc(ctx.cfg.rpo_blocks[cur_b], nb, [&](size_t succ) {
          if (succ == ctx.b && !killed_before_in_b) {
            is_loop_carried_ret_acc = true;
            return;
          }
          if (!vis[succ] && (ctx.df.live_in[succ] & hr_m) != 0) {
            vis[succ] = true;
            q.push_back(succ);
          }
        });
      }
    }
  }
  if (!is_loop_carried_ret_acc) ctx.AttachDeadNote(s, hr, read_reg_expr);
  return true;
}

bool TryHandleStage0DelaySlotOrCallArgRmw(const Stage0RmwCtx& ctx, size_t s, int hr,
                                          const RtlExpr& dst, const RtlExpr& read_reg_expr,
                                          RegMask hr_m, RegMask read_m, bool direct_non_mem_read,
                                          bool mem_addr_read, bool is_callee_saved_hr,
                                          bool is_abi_arg_hr, bool has_seq_head,
                                          bool slot_in_struct) {
  const auto& steps = ctx.blk_parsed->steps;
  const size_t ns = steps.size();
  const size_t nb = ctx.cfg.rpo_blocks.size();
  const RegMask mask_union = hr_m | read_m;
  auto check_pure_entry = [&](RegMask arg_m, std::vector<bool>* out_any_unmod_out) {
    if (!is_abi_arg_hr) return false;
    for (size_t p = 0; p < s; ++p) {
      if ((ctx.esums[p].defs & arg_m) != 0 ||
          HasStage0BlockingLibcallOrRetval(steps[p], ctx.df, arg_m)) {
        return false;
      }
    }
    std::vector<bool> any_unmod_in;
    std::vector<bool> all_unmod_in;
    ComputeStage0EntryAbiArgUnmodifiedReach(ctx.cfg, ctx.df, ctx.all_bp, ctx.block_preds, arg_m,
                                            &any_unmod_in, out_any_unmod_out, &all_unmod_in);
    return ctx.b < nb && all_unmod_in[ctx.b];
  };

  if (has_seq_head && !ctx.esums[s + 1].is_call && !dst.flags.integrated &&
      (slot_in_struct || ((ctx.esums[s + 1].uses | ctx.esums[s + 1].defs) & mask_union) != 0)) {
    if ((ctx.esums[s + 1].defs & mask_union) != 0) return true;
    const RtlExpr& hpat = steps[s + 1].pn->pattern;
    if (!hpat.IsSet() || hpat.SetDest().op != RtlOp::kPc ||
        hpat.SetSrc().op != RtlOp::kIfThenElse ||
        ctx.cfg.rpo_blocks[ctx.b].successors.size() != 2) {
      return true;
    }
    size_t succ_owner = nb;
    if (slot_in_struct) {
      for (size_t succ : ctx.cfg.rpo_blocks[ctx.b].successors) {
        if (succ != ctx.b + 1 && succ < nb) {
          succ_owner = succ;
          break;
        }
      }
    } else {
      size_t live_succ_cnt = 0;
      for (size_t succ : ctx.cfg.rpo_blocks[ctx.b].successors) {
        if (succ < nb && (ctx.df.live_in[succ] & hr_m) != 0) {
          succ_owner = succ;
          ++live_succ_cnt;
        }
      }
      if (live_succ_cnt != 1) succ_owner = nb;
    }
    if (succ_owner >= nb || succ_owner == ctx.b) return true;
    std::vector<bool> any_unmod_out;
    if (check_pure_entry(read_m, &any_unmod_out)) {
      if (IsStage0UnpinnedOutWebFromStep(ctx, succ_owner, 0, hr, dst.mode, hr_m,
                                         /*require_global=*/false, &any_unmod_out)) {
        ctx.AttachDeadNote(s, hr, read_reg_expr);
      }
      return true;
    }
    // Mirrors `reorg.c:3607-3620` (`fill_slots_from_thread`) and `flow.c:2506`:
    // when an annulled delay slot (`slot_in_struct`) updates `hr` on entry to
    // `succ_owner` and another predecessor also delivers `hr` live into
    // `succ_owner`, the value at `succ_owner` is a multi-predecessor join value
    // rather than a dedicated local tail of `s`.
    bool other_pred_live_in_succ = false;
    bool only_ft_diamond_pred_live = slot_in_struct && succ_owner == ctx.b + 2 && ctx.b + 1 < nb &&
                                     (ctx.df.live_in[ctx.b + 1] & hr_m) == 0 &&
                                     ctx.block_preds[ctx.b + 1].size() == 1 &&
                                     ctx.block_preds[ctx.b + 1][0] == ctx.b &&
                                     ctx.cfg.rpo_blocks[ctx.b + 1].successors.size() == 1 &&
                                     ctx.cfg.rpo_blocks[ctx.b + 1].successors[0] == succ_owner &&
                                     ctx.cfg.rpo_blocks[ctx.b + 1].addr_vec_targets.empty();
    if (slot_in_struct) {
      for (size_t pred : ctx.block_preds[succ_owner]) {
        if (pred != ctx.b && (ctx.df.live_out[pred] & hr_m) != 0) {
          other_pred_live_in_succ = true;
          if (pred != ctx.b + 1) {
            only_ft_diamond_pred_live = false;
          }
        }
      }
    }
    // Mirrors `flow.c:2506` + `reorg.c:3508-3586, 3989-4035`: when `hr` was
    // freshly copied from a different same-bank register inside `ctx.b`, is
    // dead on the sole other live predecessor `ctx.b + 1` (which overwrites
    // `hr` independently before joining at `ctx.b + 2`), the pre-slot copy in
    // `ctx.b` is a distinct pseudo killed by `s` (leaving `(REG_DEAD 0)` in
    // `.dbr`).
    bool local_same_bank_copy_pre_def = false;
    if (only_ft_diamond_pred_live && other_pred_live_in_succ) {
      for (size_t rev = s; rev > 0; --rev) {
        const size_t p = rev - 1;
        if ((ctx.esums[p].defs & hr_m) == 0) continue;
        const RtlExpr* pss = ExtractStage0SingleSet(steps[p].pn->pattern);
        auto extract_hr = [](const RtlExpr& e) -> int {
          if (e.IsHardReg() && !e.IsArgPointerReg()) return e.RegNo();
          if (e.IsSubreg() && e.children.size() == 1 && e.children[0].IsHardReg() &&
              !e.children[0].IsArgPointerReg()) {
            return e.children[0].RegNo();
          }
          return -1;
        };
        if (!steps[p].in_slot && !ctx.esums[p].is_call && pss != nullptr &&
            (ctx.esums[p].explicit_sets & hr_m) == hr_m && (ctx.esums[p].uses & hr_m) == 0) {
          const int dr = extract_hr(pss->SetDest());
          const int sr = extract_hr(pss->SetSrc());
          const bool same_gpr = dr >= 1 && dr < 32 && sr >= 1 && sr < 32;
          const bool same_fpr = dr >= 32 && dr < 64 && sr >= 32 && sr < 64;
          local_same_bank_copy_pre_def = dr == hr && (same_gpr || same_fpr) && dr != sr;
        }
        break;
      }
    }
    if (HasValidStage0PreStepInWeb(ctx, s, hr, read_reg_expr.mode, read_m,
                                   /*allow_pure_entry_abi_arg=*/false) &&
        (read_reg_expr.mode != dst.mode || local_same_bank_copy_pre_def ||
         (!other_pred_live_in_succ &&
          CheckStage0LocalOutTail(ctx, succ_owner, 0, hr, dst.mode, dst.flags, hr_m,
                                  is_callee_saved_hr, /*join_slot_pat=*/nullptr)))) {
      ctx.AttachDeadNote(s, hr, read_reg_expr);
    }
    return true;
  }

  if (slot_in_struct && !dst.flags.integrated) return true;

  if (!dst.flags.integrated && (direct_non_mem_read || mem_addr_read) && is_abi_arg_hr) {
    size_t call_s = ns;
    if (has_seq_head && ctx.esums[s + 1].is_call) {
      call_s = s + 1;
    } else if (!steps[s].in_slot) {
      for (size_t k = s + 1; k < ns; ++k) {
        if (ctx.esums[k].is_call) {
          call_s = k;
          break;
        }
        if (((ctx.esums[k].defs | ctx.esums[k].uses) & mask_union) != 0 ||
            IsAnyControlTransferPattern(steps[k].pn->pattern)) {
          break;
        }
      }
    }
    bool feeds_call_arg = call_s < ns && (ctx.esums[call_s].uses & hr_m) != 0 &&
                          (ctx.live_after_step[call_s] & mask_union) == 0;
    if (!feeds_call_arg && call_s >= ns && ctx.cfg.rpo_blocks[ctx.b].successors.size() == 1) {
      bool reaches_end_untouched = true;
      for (size_t k = has_seq_head ? (s + 2) : (s + 1); k < ns; ++k) {
        if (ctx.esums[k].is_call || ((ctx.esums[k].defs | ctx.esums[k].uses) & mask_union) != 0) {
          reaches_end_untouched = false;
          break;
        }
      }
      const size_t succ_b = ctx.cfg.rpo_blocks[ctx.b].successors[0];
      if (reaches_end_untouched && succ_b < nb && succ_b != ctx.b) {
        const auto& succ_steps = ctx.StepsOf(succ_b);
        for (size_t sk = 0; sk < succ_steps.size(); ++sk) {
          const HardRegElemSummary ses = ctx.SummaryOf(succ_b, sk);
          if (ses.is_call) {
            if ((ses.uses & hr_m) != 0) {
              RegMask live_after_sk = ctx.df.live_out[succ_b];
              for (size_t rev = succ_steps.size(); rev > sk + 1; --rev) {
                const HardRegElemSummary tail = ctx.SummaryOf(succ_b, rev - 1);
                live_after_sk = (live_after_sk & ~tail.defs) | tail.uses;
              }
              if ((live_after_sk & mask_union) == 0) feeds_call_arg = true;
            }
            break;
          }
          if (((ses.defs | ses.uses) & mask_union) != 0 ||
              IsAnyControlTransferPattern(succ_steps[sk].pn->pattern)) {
            break;
          }
        }
      }
    }
    if (feeds_call_arg) {
      if (HasValidStage0PreStepInWeb(ctx, s, hr, read_reg_expr.mode, read_m,
                                     /*allow_pure_entry_abi_arg=*/false)) {
        ctx.AttachDeadNote(s, hr, read_reg_expr);
      }
      return true;
    }
  }
  return false;
}

bool CheckStage0AcyclicGlobalOutWebReach(const Stage0RmwCtx& ctx, RegMask hr_m,
                                         bool* out_has_independent_join_pred = nullptr) {
  const size_t nb = ctx.cfg.rpo_blocks.size();
  std::vector<bool> vis(nb, false);
  std::vector<size_t> q;
  bool reaches_self = false;
  auto enqueue_succs = [&](size_t src) {
    ForEachStage0CfgSucc(ctx.cfg.rpo_blocks[src], nb, [&](size_t succ) {
      if (succ == ctx.b) {
        reaches_self = true;
      } else if (succ < nb && (ctx.df.live_in[succ] & hr_m) != 0 && !vis[succ]) {
        vis[succ] = true;
        q.push_back(succ);
      }
    });
  };
  enqueue_succs(ctx.b);
  for (size_t qi = 0; qi < q.size() && !reaches_self; ++qi) {
    if ((ctx.df.live_out[q[qi]] & hr_m) != 0) enqueue_succs(q[qi]);
  }
  if (reaches_self) return false;
  if (out_has_independent_join_pred != nullptr) {
    *out_has_independent_join_pred = false;
    for (size_t u : q) {
      for (size_t pred : ctx.block_preds[u]) {
        if (pred != ctx.b && pred < nb && !vis[pred] && (ctx.df.live_out[pred] & hr_m) != 0) {
          *out_has_independent_join_pred = true;
          return true;
        }
      }
    }
  }
  return true;
}

ParsedCompilerFlags ParseStage0EffectiveFlags(const CompilationProfile& profile) {
  std::vector<std::string> eff = {absl::StrCat("-O", profile.optimize_level)};
  eff.insert(eff.end(), profile.c_flags.begin(), profile.c_flags.end());
  return ParsedCompilerFlags::Parse(eff);
}

// Mirrors `global.c:950-1120` (`find_reg`) + `flow.c:2506-2515` + `sched.c:2469-2501`
// (`birthing_insn_p`): returns the unique defining block `b_def != ctx.b` in
// `in_web_blocks` where `hr_m` is freshly defined (`live_in` clear, `live_out`
// set) and `b_def` has `>= 2` non-trivial steps, or `std::nullopt` otherwise.
std::optional<size_t> FindUniqueFreshInWebDefBlock(const Stage0RmwCtx& ctx, RegMask hr_m,
                                                   const std::vector<bool>& in_web_blocks) {
  const size_t nb = ctx.cfg.rpo_blocks.size();
  size_t b_def = nb;
  for (size_t u = 0; u < nb; ++u) {
    if (u == ctx.b || !in_web_blocks[u]) continue;
    const bool defs_hr = std::any_of(ctx.all_bp[u].steps.begin(), ctx.all_bp[u].steps.end(),
                                     [&](const Stage0StepRef& st) {
                                       return (SummarizeStage0Step(st, ctx.df).defs & hr_m) != 0;
                                     });
    if (!defs_hr) continue;
    if (b_def != nb) return std::nullopt;
    b_def = u;
  }
  if (b_def == nb || (ctx.df.live_in[b_def] & hr_m) != 0 || (ctx.df.live_out[b_def] & hr_m) == 0 ||
      ctx.all_bp[b_def].steps.size() < 2) {
    return std::nullopt;
  }
  return b_def;
}

bool TryHandleStage0ModeChangeOrEntryOrCaseDRmw(
    const Stage0RmwCtx& ctx, size_t s, int hr, const RtlExpr& pat, const RtlExpr& dst,
    const RtlExpr& rhs, const RtlExpr& read_reg_expr, RegMask hr_m, RegMask read_m,
    bool direct_non_mem_read, bool read_from_subreg, bool is_callee_saved_hr, bool is_abi_arg_hr,
    bool has_seq_head, bool slot_in_struct, bool is_multi_set_parallel,
    bool dst_is_paradoxical_subword, bool* out_is_pure_entry_arg) {
  const auto& steps = ctx.blk_parsed->steps;
  const size_t ns = steps.size();
  const size_t nb = ctx.cfg.rpo_blocks.size();
  auto check_pure_entry = [&](RegMask arg_m, std::vector<bool>* out_any_unmod_out) {
    if (!is_abi_arg_hr) return false;
    for (size_t p = 0; p < s; ++p) {
      if ((ctx.esums[p].defs & arg_m) != 0 ||
          HasStage0BlockingLibcallOrRetval(steps[p], ctx.df, arg_m)) {
        return false;
      }
    }
    std::vector<bool> any_unmod_in;
    std::vector<bool> all_unmod_in;
    ComputeStage0EntryAbiArgUnmodifiedReach(ctx.cfg, ctx.df, ctx.all_bp, ctx.block_preds, arg_m,
                                            &any_unmod_in, out_any_unmod_out, &all_unmod_in);
    return ctx.b < nb && all_unmod_in[ctx.b];
  };

  if (direct_non_mem_read && read_reg_expr.mode != dst.mode) {
    const int read_hr = read_reg_expr.RegNo();
    const size_t after_s = has_seq_head ? (s + 2) : (s + 1);
    const size_t live_check_s = has_seq_head ? (s + 1) : s;
    if ((ctx.live_after_step[live_check_s] & (read_m & ~hr_m)) != 0) return true;
    if (read_from_subreg) {
      // Mirrors `flow.c:2506-2515` + `reload1.c:2309-2326` + `sched.c:2872-2907`:
      // distinguish an in-place subreg update of a still-live wide pseudo
      // `(set (subreg:M (reg:W P) w) (... (subreg:M (reg:W P) w) ...))` from a
      // distinct narrower output pseudo `Q` reusing one word of a dying wide
      // pseudo `P` (whose `(REG_DEAD (reg:W P))` `sched2` stripped).
      for (size_t k = after_s; k < ns; ++k) {
        if ((ctx.esums[k].uses & hr_m) != 0) {
          bool reads_wide = false;
          steps[k].pn->pattern.Visit([&](const RtlExpr& n) {
            if (n.IsHardReg() && n.RegNo() == read_hr && n.mode == read_reg_expr.mode) {
              reads_wide = true;
            }
          });
          if (reads_wide) return true;
        }
        if ((ctx.esums[k].defs & hr_m) != 0 || ctx.esums[k].is_call ||
            IsAnyControlTransferPattern(steps[k].pn->pattern)) {
          break;
        }
      }
    }
    bool is_cross_class_reload = false;
    bool saw_call_between = false;
    for (size_t rev = s; rev > 0; --rev) {
      const size_t p = rev - 1;
      if (ctx.esums[p].is_call) saw_call_between = true;
      if ((ctx.esums[p].defs & read_m) != 0) {
        const RtlExpr* pss = ExtractStage0SingleSet(steps[p].pn->pattern);
        if (!saw_call_between && !is_callee_saved_hr && pss != nullptr &&
            pss->SetDest().IsHardReg() && pss->SetDest().RegNo() == read_hr &&
            pss->SetSrc().IsHardReg() && !pss->SetSrc().IsArgPointerReg() &&
            ((read_hr < 32) != (pss->SetSrc().RegNo() < 32))) {
          is_cross_class_reload = true;
        }
        break;
      }
      if ((ctx.esums[p].uses & read_m) != 0) {
        // Mirrors `reload1.c:5186-5258, 6582-6636` (`choose_reload_regs` /
        // `emit_reload_insns`): when `sched2` does not run (`!RunsSched2()`),
        // an inherited cross-bank FP output-reload spill register
        // `(set (reg:SF/DF read_hr) <fp_op>) ; (set (reg:SF/DF r_gpr) (reg:SF/DF
        // read_hr))` never carries `REG_DEAD read_hr` at a later consumer while
        // the backing GPR `r_gpr` remains live.
        if (!saw_call_between && !is_callee_saved_hr && p > 0 && read_hr >= 32 && read_hr < 52 &&
            (read_reg_expr.mode == RtlMachineMode::kSf ||
             read_reg_expr.mode == RtlMachineMode::kDf) &&
            !ParseStage0EffectiveFlags(ctx.profile).RunsSched2()) {
          const RtlExpr* pss = ExtractStage0SingleSet(steps[p].pn->pattern);
          const RtlExpr* prod = ExtractStage0SingleSet(steps[p - 1].pn->pattern);
          if (pss != nullptr && prod != nullptr && !ctx.esums[p - 1].is_call &&
              pss->SetSrc().IsHardReg() && pss->SetSrc().RegNo() == read_hr &&
              pss->SetSrc().mode == read_reg_expr.mode && pss->SetDest().IsHardReg() &&
              !pss->SetDest().IsArgPointerReg() && pss->SetDest().mode == read_reg_expr.mode &&
              pss->SetDest().RegNo() >= 2 && pss->SetDest().RegNo() < 32 &&
              prod->SetDest().IsHardReg() && prod->SetDest().RegNo() == read_hr &&
              !prod->SetSrc().IsReg() && !prod->SetSrc().IsMem() &&
              prod->SetSrc().op != RtlOp::kConstDouble) {
            const RegMask gpr_m = HardRegBitMask(pss->SetDest().RegNo(), pss->SetDest().mode,
                                                 ctx.df.gp64, ctx.df.fp64);
            bool gpr_clobbered = false;
            for (size_t k = p + 1; k < s; ++k) {
              if ((ctx.esums[k].defs & gpr_m) != 0) {
                gpr_clobbered = true;
                break;
              }
            }
            if (!gpr_clobbered && (ctx.live_after_step[live_check_s] & gpr_m) != 0) {
              is_cross_class_reload = true;
            }
          }
        }
        break;
      }
    }
    if (!is_cross_class_reload) {
      if (HasValidStage0PreStepInWeb(ctx, s, read_hr, read_reg_expr.mode, read_m,
                                     /*allow_pure_entry_abi_arg=*/false)) {
        ctx.AttachDeadNote(s, read_hr, read_reg_expr);
        return true;
      }
      std::vector<bool> any_unmod_out;
      if (read_hr == hr && check_pure_entry(read_m, &any_unmod_out) &&
          (IsStage0UnpinnedOutWebFromStep(ctx, ctx.b, after_s, hr, dst.mode, hr_m,
                                          /*require_global=*/false, &any_unmod_out) ||
           CheckStage0LocalOutTail(ctx, ctx.b, after_s, hr, dst.mode, dst.flags, hr_m,
                                   is_callee_saved_hr, /*join_slot_pat=*/nullptr))) {
        ctx.AttachDeadNote(s, read_hr, read_reg_expr);
        return true;
      }
    }
    return true;
  }

  std::vector<bool> any_unmod_out;
  if (check_pure_entry(hr_m, &any_unmod_out)) {
    *out_is_pure_entry_arg = true;
    const size_t after_s = has_seq_head ? (s + 2) : (s + 1);
    if (IsStage0UnpinnedOutWebFromStep(ctx, ctx.b, after_s, hr, dst.mode, hr_m,
                                       /*require_global=*/false, &any_unmod_out)) {
      ctx.AttachDeadNote(s, hr, read_reg_expr);
      return true;
    }
  }

  if (!slot_in_struct) {
    bool prior_write_or_bad = false;
    bool saw_prior_use_in_b = false;
    for (size_t p = 0; p < s; ++p) {
      if ((ctx.esums[p].defs & hr_m) != 0 ||
          (ctx.esums[p].is_call && (ctx.esums[p].uses & hr_m) != 0) ||
          IsAnyControlTransferPattern(steps[p].pn->pattern) ||
          HasStage0BlockingLibcallOrRetval(steps[p], ctx.df, hr_m)) {
        prior_write_or_bad = true;
        break;
      }
      if ((ctx.esums[p].uses & hr_m) != 0) {
        saw_prior_use_in_b = true;
        if (!HasStage0OnlyUnpinnedReadsOfMask(steps[p].pn->pattern, ctx.df, hr, read_reg_expr.mode,
                                              hr_m)) {
          prior_write_or_bad = true;
          break;
        }
      }
    }
    bool all_narrow_loads = false;
    bool all_lui_hi_defs = false;
    std::vector<bool> in_web_blocks;
    if (!prior_write_or_bad &&
        HasStage0UnpinnedGlobalInWeb(ctx, ctx.b, hr, read_reg_expr.mode, hr_m, &all_narrow_loads,
                                     &in_web_blocks, &all_lui_hi_defs)) {
      // Mirrors `config/mips/mips.md:3208-3221` (`movsi` `large_int` split) +
      // `reorg.c:fill_slots_from_thread`: when `lui` was stolen into predecessor
      // delay slot(s), `ori` in `ctx.b` completes the same single `large_int`
      // pseudo and must not receive a spurious `REG_DEAD hr`.
      if (!saw_prior_use_in_b && all_lui_hi_defs && direct_non_mem_read &&
          dst.mode == RtlMachineMode::kSi && rhs.op == RtlOp::kIor && rhs.children.size() == 2 &&
          rhs.children[0].IsHardReg() && rhs.children[0].RegNo() == hr &&
          rhs.children[1].IsConstInt() && rhs.children[1].int_val > 0 &&
          rhs.children[1].int_val <= 65535) {
        return true;
      }
      const size_t after_s = has_seq_head ? (s + 2) : (s + 1);
      const RtlExpr* join_pat = steps[s].in_slot ? nullptr : &pat;
      const bool narrow_widen_rmw =
          all_narrow_loads && direct_non_mem_read && rhs.op == RtlOp::kAnd &&
          rhs.children.size() == 2 && rhs.children[1].IsConstInt() &&
          (rhs.children[1].int_val == 255 || rhs.children[1].int_val == 65535);
      bool fallthrough_local_tail = false;
      if (!narrow_widen_rmw && after_s == ns && has_seq_head && !ctx.esums[s + 1].is_call &&
          ctx.cfg.rpo_blocks[ctx.b].successors.size() == 2 && ctx.b + 1 < nb &&
          (ctx.df.live_in[ctx.b + 1] & hr_m) != 0) {
        bool live_on_taken = false;
        for (size_t succ : ctx.cfg.rpo_blocks[ctx.b].successors) {
          if (succ != ctx.b + 1 && succ < nb && (ctx.df.live_in[succ] & hr_m) != 0) {
            live_on_taken = true;
          }
        }
        if (!live_on_taken) {
          fallthrough_local_tail =
              CheckStage0LocalOutTail(ctx, ctx.b + 1, 0, hr, dst.mode, dst.flags, hr_m,
                                      is_callee_saved_hr, /*join_slot_pat=*/nullptr);
        }
      }
      const ParsedCompilerFlags eff_flags = ParseStage0EffectiveFlags(ctx.profile);
      bool acyclic_global_parallel_divmod_rmw = false;
      if (!narrow_widen_rmw && !fallthrough_local_tail && is_multi_set_parallel &&
          direct_non_mem_read && is_callee_saved_hr && eff_flags.RunsSched1() &&
          IsStage0UnpinnedOutWebFromStep(ctx, ctx.b, after_s, hr, dst.mode, hr_m,
                                         /*require_global=*/true, &in_web_blocks)) {
        // Mirrors `flow.c:2506-2515` + `global.c:950-1120` (`find_reg`) +
        // `expmed.c:expand_divmod` (`divmodsi4`, `config/mips/mips.md:1285-1369`):
        // when `hr` is an acyclic global-to-global callee-saved RMW on a
        // multi-`SET` `PARALLEL` under `sched1`, `global_alloc` coalesced two
        // disjoint non-loop pseudos onto `hr`, so `REG_DEAD hr` survives post-reload.
        acyclic_global_parallel_divmod_rmw = CheckStage0AcyclicGlobalOutWebReach(ctx, hr_m);
      }
      bool acyclic_global_diamond_rmw = false;
      if (!narrow_widen_rmw && !fallthrough_local_tail && !acyclic_global_parallel_divmod_rmw &&
          direct_non_mem_read && !is_callee_saved_hr && dst_is_paradoxical_subword &&
          IsStage0UnpinnedOutWebFromStep(ctx, ctx.b, after_s, hr, dst.mode, hr_m,
                                         /*require_global=*/true, &in_web_blocks)) {
        // Mirrors `expr.c:expand_expr` (`COND_EXPR`) + `global.c:950-1120` +
        // `flow.c:2506-2515`: split an acyclic global-to-global paradoxical
        // subword `SUBREG` diamond RMW.
        bool has_independent_join_pred = false;
        if (CheckStage0AcyclicGlobalOutWebReach(ctx, hr_m, &has_independent_join_pred) &&
            has_independent_join_pred) {
          acyclic_global_diamond_rmw = true;
        }
      }
      if (narrow_widen_rmw || fallthrough_local_tail || acyclic_global_parallel_divmod_rmw ||
          acyclic_global_diamond_rmw ||
          (CheckStage0LocalOutTail(ctx, ctx.b, after_s, hr, dst.mode, dst.flags, hr_m,
                                   is_callee_saved_hr, join_pat) &&
           !HasLowerRegAllocOrderGprFreeAcrossLocalOutTail(ctx, ctx.b, s, after_s, hr, dst.mode,
                                                           hr_m, is_callee_saved_hr))) {
        ctx.AttachDeadNote(s, hr, read_reg_expr);
        return true;
      }
    }
  }
  return false;
}

}  // namespace

// Mirrors `reload1.c:3445-3508` vs `reload.c:1713-1719` (`find_dummy_reload`):
// collects hard regs loaded from proven non-caller-save spill slots in block
// `b`, excluding `find_dummy_reload` loads whose consumer overwrites `dr` and
// keeps `dr` live as an allocated output pseudo without storing `dr` back to a
// proven spill slot.
HardRegMask CollectStage0NonDummyBlockSpillLoadRegs(
    const HardRegDataflowResult& df, size_t b, bool found_b0_sp, size_t b0_sp_step,
    const absl::btree_set<size_t>& prologue_save_steps, const std::vector<Stage0StepRef>& steps,
    const std::vector<HardRegElemSummary>& esums, const std::vector<HardRegMask>& live_after_step,
    const absl::btree_set<int64_t>& caller_save_offsets,
    const absl::btree_set<int64_t>& proven_spill_offsets) {
  RegMask regs = 0;
  const size_t ns = steps.size();
  for (size_t s = 0; s < ns; ++s) {
    if (b == 0 && ((found_b0_sp && s <= b0_sp_step) || prologue_save_steps.contains(s))) continue;
    const RtlExpr& pat = steps[s].pn->pattern;
    int64_t loff = 0, lsz = 0;
    if (!pat.IsSet() || !pat.SetDest().IsHardReg() || pat.SetDest().flags.integrated ||
        !ExtractStage0SpMem(pat.SetSrc(), &loff, &lsz) || caller_save_offsets.contains(loff) ||
        !ResolveProvenBigEndianSpillOffset(loff, lsz, proven_spill_offsets, df.gp64).has_value()) {
      continue;
    }
    // Mirrors `optabs.c:2441-2525`, `reload1.c:2362-2371`, `final.c:1933`: a
    // load carrying `(REG_DEAD (mem ...))` on the load itself (e.g., collapsed
    // `subreg` sign/zero-extend into an allocated `DImode` pseudo, or a
    // `CALL_INSN_FUNCTION_USAGE` arg load) is NOT a `spill_regs[]` reload.
    bool has_mem_dead_on_load = false;
    for (const RtlRegNote& n : steps[s].pn->reg_notes) {
      if (n.kind == RtlMachineMode::kRegDead && n.datum.op == RtlOp::kMem) {
        has_mem_dead_on_load = true;
        break;
      }
    }
    if (has_mem_dead_on_load) continue;
    const int dr = pat.SetDest().RegNo();
    const RegMask dm = HardRegBitMask(dr, pat.SetDest().mode, df.gp64, df.fp64);
    const RegMask other_pair_word =
        (!df.gp64 && pat.SetDest().mode == RtlMachineMode::kSi && dr >= 2 && dr <= 25)
            ? (RegMask{1} << (dr ^ 1))
            : RegMask{0};
    bool other_word_def_before_use = false;
    bool has_non_call_use = false;
    bool is_dummy_reload = false;
    for (size_t k = s + 1; k < ns; ++k) {
      if (esums[k].is_call) break;
      if ((esums[k].uses & dm) != 0) {
        has_non_call_use = true;
        if (other_word_def_before_use && (esums[k].uses & other_pair_word) != 0) {
          is_dummy_reload = true;
          break;
        }
        if ((esums[k].defs & dm) != 0 && (live_after_step[k] & dm) != 0) {
          bool followed_by_spill_store = false;
          if (k + 1 < ns) {
            const RtlExpr& np = steps[k + 1].pn->pattern;
            int64_t woff = 0, wsz = 0;
            if (np.IsSet() && np.SetSrc().IsHardReg() &&
                HardRegBitMask(np.SetSrc().RegNo(), np.SetSrc().mode, df.gp64, df.fp64) == dm &&
                ExtractStage0SpMem(np.SetDest(), &woff, &wsz) &&
                !caller_save_offsets.contains(woff) &&
                ResolveProvenBigEndianSpillOffset(woff, wsz, proven_spill_offsets, df.gp64)
                    .has_value()) {
              followed_by_spill_store = true;
            }
          }
          if (!followed_by_spill_store) is_dummy_reload = true;
        } else if ((esums[k].defs & dm) == 0 && (live_after_step[k] & dm) != 0) {
          bool killed_in_block = false;
          for (size_t m = k + 1; m < ns; ++m) {
            if ((esums[m].defs & dm) == dm ||
                (esums[m].is_call && (dm & kCallClobberedMask) == dm)) {
              killed_in_block = true;
              break;
            }
          }
          if (!killed_in_block && (df.live_out[b] & dm) != 0) is_dummy_reload = true;
        }
        break;
      }
      if (IsAnyControlTransferPattern(steps[k].pn->pattern) || (esums[k].defs & dm) != 0) break;
      if (other_pair_word != 0 && (esums[k].defs & other_pair_word) != 0) {
        other_word_def_before_use = true;
      }
    }
    if (has_non_call_use && !is_dummy_reload) regs |= dm;
  }
  return regs;
}

bool HasStage0EarlierSameBlockDef(const std::vector<Stage0StepRef>& steps,
                                  const std::vector<HardRegElemSummary>& esums, size_t step_idx,
                                  HardRegMask mask) {
  for (size_t ep = step_idx; ep > 0; --ep) {
    if (esums[ep - 1].is_call || IsAnyControlTransferPattern(steps[ep - 1].pn->pattern)) {
      return false;
    }
    if ((esums[ep - 1].defs & mask) != 0) {
      return (esums[ep - 1].explicit_sets & mask) == mask;
    }
  }
  return false;
}

// Mirrors `reload1.c:3445-3508` (`spill_hard_reg`), `reload1.c:6890-6925`
// (`delete_output_reload`), and `local-alloc.c:2103-2182` (`find_free_reg`
// `#ifndef REG_ALLOC_ORDER`): returns true iff an in-place non-MEM RMW on
// `scr` at `rmw_step` feeding a proven spill store is part of a
// `delete_output_reload` chain rather than overwriting a dying single-block
// pseudo. When `scr` has a non-dummy spill load only in another block
// (`func_non_dummy_spill_load_regs`, never live across any block boundary),
// also verify `scr` is not an ABI hard reg (which could carry `qty_phys_sugg`)
// and a strictly lower caller-saved reg of the same class is free across the
// same-block def chain `[root_def .. rmw_step]`.
bool IsStage0DeleteOutputReloadSpillRmw(
    const RtlControlFlowGraph& cfg, const HardRegDataflowResult& df,
    const std::vector<Stage0StepRef>& steps, const std::vector<HardRegElemSummary>& esums,
    const std::vector<HardRegMask>& live_after_step, size_t rmw_step, int scr, RtlMachineMode mode,
    HardRegMask scr_m, HardRegMask block_non_dummy_spill_load_regs,
    HardRegMask func_non_dummy_spill_load_regs) {
  if (!HasStage0EarlierSameBlockDef(steps, esums, rmw_step, scr_m)) {
    return false;
  }
  if ((block_non_dummy_spill_load_regs & scr_m) == scr_m) {
    return true;
  }
  if ((func_non_dummy_spill_load_regs & scr_m) != scr_m) {
    return false;
  }
  const bool is_abi_hard_reg = (scr >= 2 && scr <= (df.gp64 ? 11 : 7)) || scr == 32 || scr == 34 ||
                               (scr >= 44 && scr <= (df.gp64 ? 51 : 47));
  if (is_abi_hard_reg) {
    return false;
  }
  // Walk back to the non-RMW birth `root_def` of `scr_m` within the block.
  size_t root_def = rmw_step;
  size_t cur = rmw_step;
  while (cur > 0) {
    bool found_prev = false;
    for (size_t ep = cur; ep > 0; --ep) {
      if (esums[ep - 1].is_call || IsAnyControlTransferPattern(steps[ep - 1].pn->pattern)) {
        return false;
      }
      if ((esums[ep - 1].defs & scr_m) != 0) {
        if ((esums[ep - 1].explicit_sets & scr_m) != scr_m) {
          return false;
        }
        root_def = ep - 1;
        cur = root_def;
        found_prev = true;
        break;
      }
    }
    if (!found_prev || (esums[root_def].uses & scr_m) == 0) {
      break;
    }
  }
  if (root_def >= rmw_step) {
    return false;
  }
  const bool end_is_simple_set = steps[rmw_step].pn->pattern.IsSet();
  auto reg_free_over_chain = [&](int cand, RtlMachineMode cand_mode) -> bool {
    const RegMask cm = HardRegBitMask(cand, cand_mode, df.gp64, df.fp64);
    if ((esums[root_def].defs & cm) != 0 || (esums[root_def].uses & cm) != 0 ||
        (live_after_step[root_def] & cm) != 0) {
      return false;
    }
    for (size_t k = root_def + 1; k < rmw_step; ++k) {
      if ((esums[k].uses & cm) != 0 || (esums[k].defs & cm) != 0 ||
          (live_after_step[k] & cm) != 0) {
        return false;
      }
    }
    return (esums[rmw_step].uses & cm) == 0 &&
           (end_is_simple_set || (esums[rmw_step].defs & cm) == 0);
  };
  // Mirrors `local-alloc.c:2103-2104, 2158-2182`: because `[root_def .. rmw_step]`
  // crosses no call (`esums[ep - 1].is_call` returns false above), `find_free_reg`
  // scans all non-fixed registers in natural order (`2..25` for GPRs, `32..63`
  // for FPRs) without skipping callee-saved registers.
  if ((scr >= 2 && scr <= 25) || (scr == 30 && !cfg.sideband.frame_pointer_needed)) {
    const int nw = MipsHardRegNregs(2, mode, df.gp64, df.fp64);
    for (int cand = 2; cand < scr && cand <= 25; ++cand) {
      if (nw == 2 && ((cand % 2) != 0 || cand + nw > 26)) continue;
      if (reg_free_over_chain(cand, mode)) return true;
    }
  } else if (scr >= 32 && scr < 64) {
    const int nw = MipsHardRegNregs(32, mode, df.gp64, df.fp64);
    const int step = (df.fp64 && nw == 1) ? 1 : 2;
    for (int cand = 32; cand < scr && cand + nw <= 64; cand += step) {
      if (reg_free_over_chain(cand, mode)) return true;
    }
  }
  return false;
}

void AttachStage0SplitLocalToGlobalRmwRegDeadNotes(
    const RtlControlFlowGraph& cfg, const HardRegDataflowResult& df,
    const CompilationProfile& profile, size_t b, const std::vector<Stage0BlockParsed>& all_bp,
    const std::vector<HardRegElemSummary>& esums, const std::vector<HardRegMask>& live_after_step,
    const absl::btree_set<int64_t>& caller_save_offsets,
    const absl::btree_set<int64_t>& proven_spill_offsets,
    HardRegMask func_non_dummy_spill_load_regs, Stage0BlockParsed* blk_parsed) {
  auto& steps = blk_parsed->steps;
  const size_t ns = steps.size();
  const size_t nb = cfg.rpo_blocks.size();
  const RegMask fixed_mask = (RegMask{1} << 0) | (RegMask{1} << 28) | (RegMask{1} << 29) |
                             (cfg.sideband.frame_pointer_needed ? (RegMask{1} << 30) : RegMask{0});
  std::vector<std::vector<size_t>> block_preds(nb);
  for (size_t src_b = 0; src_b < nb; ++src_b) {
    ForEachStage0CfgSucc(cfg.rpo_blocks[src_b], nb, [&](size_t succ) {
      if (std::find(block_preds[succ].begin(), block_preds[succ].end(), src_b) ==
          block_preds[succ].end()) {
        block_preds[succ].push_back(src_b);
      }
    });
  }
  std::vector<RegMask> attached_rmw_dead(ns, 0);
  bool any_dead_attached = false;
  const Stage0RmwCtx ctx{
      .cfg = cfg,
      .df = df,
      .profile = profile,
      .b = b,
      .all_bp = all_bp,
      .esums = esums,
      .live_after_step = live_after_step,
      .caller_save_offsets = caller_save_offsets,
      .proven_spill_offsets = proven_spill_offsets,
      .fixed_mask = fixed_mask,
      .block_preds = std::move(block_preds),
      .blk_parsed = blk_parsed,
      .attached_rmw_dead = &attached_rmw_dead,
      .any_dead_attached = &any_dead_attached,
  };

  struct DeferredLocalCand {
    size_t s = 0;
    int hr = -1;
    const RtlExpr* dst = nullptr;
    const RtlExpr* rhs = nullptr;
    RtlExpr read_reg_expr;
    RegMask hr_m = 0;
    bool direct_non_mem_read = false;
    bool mem_addr_read = false;
    bool is_callee_saved_hr = false;
    bool is_pure_entry_arg = false;
  };
  std::vector<DeferredLocalCand> deferred_local_cands;
  const bool runs_sched1 = ParseStage0EffectiveFlags(profile).RunsSched1();

  const absl::btree_set<size_t> no_prol;
  const RegMask block_spill_load_regs = CollectStage0NonDummyBlockSpillLoadRegs(
      df, b, /*found_b0_sp=*/false, /*b0_sp_step=*/0, no_prol, steps, esums, live_after_step,
      caller_save_offsets, proven_spill_offsets);

  const RtlMachineMode ptr_mode = df.gp64 ? RtlMachineMode::kDi : RtlMachineMode::kSi;
  for (size_t s = 0; s < ns; ++s) {
    const RtlExpr& pat = steps[s].pn->pattern;
    if (esums[s].is_call || IsAnyControlTransferPattern(pat) ||
        HasStage0LibcallOrRetvalNote(steps[s])) {
      continue;
    }
    // Mirrors `flow.c:2506-2515` + `local-alloc.c:1320-1393, 1722-1838` + `sched.c:2469-2501`
    // (`birthing_insn_p`): inspect single-`SET` patterns, and when `sched1` runs
    // also inspect each `SET` arm of multi-`SET` `PARALLEL`s (e.g.
    // `divmodsi4`/`udivmodsi4`, `config/mips/mips.md:1285-1369`) so `local-alloc`
    // RMW quotient/remainder tying splits single-set pseudos for `sched1`.
    std::vector<const RtlExpr*> candidate_sets;
    if (const RtlExpr* single_set = ExtractStage0SingleSet(pat); single_set != nullptr) {
      candidate_sets.push_back(single_set);
    } else if (pat.IsParallel() && runs_sched1) {
      for (const RtlExpr& ch : pat.children) {
        if (ch.IsSet()) {
          candidate_sets.push_back(&ch);
        }
      }
    }
    if (candidate_sets.empty()) continue;
    for (const RtlExpr* single_set : candidate_sets) {
      const RtlExpr& raw_dst = single_set->SetDest();
      const RtlExpr& rhs = single_set->SetSrc();
      if (raw_dst.op == RtlOp::kSubreg && raw_dst.int_val == 0 && raw_dst.children.size() == 1 &&
          raw_dst.children[0].IsHardReg() && raw_dst.children[0].mode == RtlMachineMode::kDi &&
          rhs.op == RtlOp::kAshiftrt && rhs.children.size() == 2 && rhs.children[0].IsHardReg() &&
          rhs.children[0].mode == RtlMachineMode::kSi &&
          rhs.children[0].RegNo() == raw_dst.children[0].RegNo() &&
          HasRegNote(steps[s].pn->reg_notes, RtlMachineMode::kRegNoConflict,
                     raw_dst.children[0].RegNo())) {
        const int sr = raw_dst.children[0].RegNo();
        if (!HasRegNote(steps[s].pn->reg_notes, RtlMachineMode::kRegDead, sr)) {
          auto& notes = steps[s].pn->reg_notes;
          auto nc_it = std::find_if(notes.begin(), notes.end(), [&](const RtlRegNote& n) {
            return n.kind == RtlMachineMode::kRegNoConflict && n.datum.IsReg() &&
                   n.datum.RegNo() == sr;
          });
          notes.insert(nc_it, RtlRegNote{.kind = RtlMachineMode::kRegDead,
                                         .list_op = RtlOp::kExprList,
                                         .datum = rhs.children[0]});
          blk_parsed->dirty[steps[s].insn_idx] = true;
        }
        continue;
      }
      const bool dst_is_paradoxical_subword =
          raw_dst.op == RtlOp::kSubreg && raw_dst.int_val == 0 && raw_dst.children.size() == 1 &&
          raw_dst.mode == RtlMachineMode::kSi && raw_dst.children[0].IsHardReg() &&
          !raw_dst.children[0].IsArgPointerReg() && !raw_dst.children[0].flags.volatil &&
          !raw_dst.children[0].flags.integrated &&
          (raw_dst.children[0].mode == RtlMachineMode::kQi ||
           raw_dst.children[0].mode == RtlMachineMode::kHi);
      const RtlExpr& dst = dst_is_paradoxical_subword ? raw_dst.children[0] : raw_dst;
      if (!dst.IsHardReg() || dst.flags.volatil || rhs.IsReg()) continue;
      const int hr = dst.RegNo();
      if (hr < 2 || hr > 63 || hr == 28 || hr == 29 || hr == 31 ||
          (cfg.sideband.frame_pointer_needed && hr == 30)) {
        continue;
      }
      if (HasRegNote(steps[s].pn->reg_notes, RtlMachineMode::kRegDead, hr)) continue;
      const bool is_callee_saved_hr = (hr >= 16 && hr <= 23) || hr == 30 || (hr >= 52 && hr <= 63);
      const int dst_nregs = MipsHardRegNregs(hr, dst.mode, df.gp64, df.fp64);
      const RegMask hr_m = HardRegBitMask(hr, dst.mode, df.gp64, df.fp64);

      if (!dst.flags.integrated && dst_nregs == 2 && rhs.op == RtlOp::kMem &&
          dst.mode != ptr_mode &&
          !HasRegNote(steps[s].pn->reg_notes, RtlMachineMode::kRegDead, hr) &&
          !HasRegNote(steps[s].pn->reg_notes, RtlMachineMode::kRegDead, hr + 1)) {
        RtlExpr ptr_expr;
        rhs.Visit([&](const RtlExpr& n) {
          if (!ptr_expr.IsHardReg() && n.IsHardReg() && n.mode == ptr_mode && !n.flags.volatil &&
              !n.flags.integrated && (n.RegNo() == hr || n.RegNo() == hr + 1)) {
            ptr_expr = n;
          }
        });
        if (ptr_expr.IsHardReg()) {
          const int pr = ptr_expr.RegNo();
          if (pr >= 2 && pr < 32 && pr != 28 && pr != 29 && pr != 31 &&
              (!cfg.sideband.frame_pointer_needed || pr != 30)) {
            ctx.AttachDeadNote(s, pr, ptr_expr);
            continue;
          }
        }
      }

      if (!dst.flags.integrated && dst.mode == RtlMachineMode::kSi && rhs.op == RtlOp::kAnd &&
          rhs.children.size() == 2 && rhs.children[0].op == RtlOp::kSubreg &&
          !rhs.children[0].children.empty() && rhs.children[0].children[0].IsHardReg() &&
          rhs.children[0].children[0].RegNo() == hr &&
          (rhs.children[0].children[0].mode == RtlMachineMode::kQi ||
           rhs.children[0].children[0].mode == RtlMachineMode::kHi) &&
          rhs.children[1].IsConstInt()) {
        ctx.AttachDeadNote(s, hr, rhs.children[0].children[0]);
        continue;
      }

      bool direct_non_mem_read = false;
      bool read_from_subreg = false;
      bool mem_addr_read = false;
      RtlExpr read_reg_expr;
      auto check_rhs = [&](const auto& self, const RtlExpr& e, bool in_mem,
                           bool in_subreg) -> void {
        if (e.op == RtlOp::kMem) {
          for (const RtlExpr& ch : e.children) self(self, ch, /*in_mem=*/true, /*in_subreg=*/false);
          return;
        }
        if (e.op == RtlOp::kSubreg) {
          for (const RtlExpr& ch : e.children) self(self, ch, in_mem, /*in_subreg=*/true);
          return;
        }
        if (!in_mem && e.IsHardReg() && !e.flags.volatil && !e.flags.integrated) {
          const int e_r = e.RegNo();
          const int e_nregs = MipsHardRegNregs(e_r, e.mode, df.gp64, df.fp64);
          const bool exact_match =
              e_r == hr && ((e.mode == dst.mode && e.raw_mode == dst.raw_mode) ||
                            (!in_subreg && e.mode != dst.mode));
          const bool wider_subreg_match = in_subreg && e.mode != dst.mode && e_nregs > dst_nregs &&
                                          e_r <= hr && hr < e_r + e_nregs;
          const bool paradoxical_subreg_match =
              !dst_is_paradoxical_subword && in_subreg && e_r == hr &&
              (e.mode == RtlMachineMode::kQi || e.mode == RtlMachineMode::kHi) &&
              (dst.mode == RtlMachineMode::kSi || dst.mode == RtlMachineMode::kDi);
          if (exact_match || wider_subreg_match || paradoxical_subreg_match) {
            if (!direct_non_mem_read) {
              read_reg_expr = e;
              read_from_subreg = in_subreg;
            }
            direct_non_mem_read = true;
            return;
          }
        }
        if (in_mem &&
            ((!dst.flags.integrated && dst_nregs == 1) || (dst.flags.integrated && hr == 2)) &&
            e.IsHardReg() && e.RegNo() == hr && e.mode == ptr_mode && !e.flags.volatil &&
            !e.flags.integrated) {
          if (!direct_non_mem_read && !mem_addr_read) read_reg_expr = e;
          mem_addr_read = true;
          return;
        }
        for (const RtlExpr& ch : e.children) self(self, ch, in_mem, in_subreg);
      };
      check_rhs(check_rhs, rhs, /*in_mem=*/false, /*in_subreg=*/false);
      if (!direct_non_mem_read && !mem_addr_read) continue;
      const int read_hr = read_reg_expr.RegNo();
      const RegMask read_m = HardRegBitMask(read_hr, read_reg_expr.mode, df.gp64, df.fp64);
      bool has_overlapping_dead_note = false;
      for (const RtlRegNote& n : steps[s].pn->reg_notes) {
        if (n.kind == RtlMachineMode::kRegDead && n.datum.IsHardReg() &&
            (HardRegBitMask(n.datum.RegNo(), n.datum.mode, df.gp64, df.fp64) & read_m) != 0) {
          has_overlapping_dead_note = true;
          break;
        }
      }
      if (has_overlapping_dead_note) continue;
      const RegMask mask_union = hr_m | read_m;
      if (!HasStage0OnlyUnpinnedReadsOfMask(rhs, df, read_hr, read_reg_expr.mode, mask_union)) {
        continue;
      }
      if (direct_non_mem_read && !mem_addr_read && read_hr == hr &&
          read_reg_expr.mode == dst.mode && rhs.op != RtlOp::kMem && s + 1 < ns) {
        const RtlExpr& next_pat = steps[s + 1].pn->pattern;
        int64_t soff = 0, ssz = 0;
        if (next_pat.IsSet() && next_pat.SetSrc().IsHardReg() && next_pat.SetSrc().RegNo() == hr &&
            next_pat.SetSrc().mode == dst.mode &&
            ExtractStage0SpMem(next_pat.SetDest(), &soff, &ssz) &&
            !caller_save_offsets.contains(soff) &&
            ResolveProvenBigEndianSpillOffset(soff, ssz, proven_spill_offsets, df.gp64)
                .has_value() &&
            IsStage0DeleteOutputReloadSpillRmw(cfg, df, steps, esums, live_after_step, s, hr,
                                               dst.mode, hr_m, block_spill_load_regs,
                                               func_non_dummy_spill_load_regs)) {
          continue;
        }
      }

      const bool is_abi_arg_hr =
          (hr >= 4 && hr <= (df.gp64 ? 11 : 7)) || (hr >= 44 && hr <= (df.gp64 ? 51 : 47));
      const bool has_seq_head =
          steps[s].in_slot && s + 1 < ns && steps[s + 1].insn_idx == steps[s].insn_idx;
      const bool slot_in_struct =
          steps[s].in_slot && blk_parsed->seq_slot_wraps[steps[s].insn_idx].flags.in_struct;

      if (read_hr == hr &&
          TryHandleStage0DelaySlotOrCallArgRmw(
              ctx, s, hr, dst, read_reg_expr, hr_m, read_m, direct_non_mem_read, mem_addr_read,
              is_callee_saved_hr, is_abi_arg_hr, has_seq_head, slot_in_struct)) {
        continue;
      }
      if (has_seq_head && esums[s + 1].is_call &&
          ((esums[s + 1].defs | esums[s + 1].uses) & mask_union) != 0) {
        continue;
      }
      if (has_seq_head && !esums[s + 1].is_call && !dst.flags.integrated &&
          ((esums[s + 1].uses | esums[s + 1].defs) & mask_union) != 0) {
        continue;
      }
      if (dst.flags.integrated && read_hr == hr) {
        TryHandleStage0CaseAReturnRmw(ctx, s, hr, pat, rhs, read_reg_expr, hr_m, read_m,
                                      direct_non_mem_read, mem_addr_read, has_seq_head,
                                      slot_in_struct);
        continue;
      }
      bool is_pure_entry_arg = false;
      if (TryHandleStage0ModeChangeOrEntryOrCaseDRmw(
              ctx, s, hr, pat, dst, rhs, read_reg_expr, hr_m, read_m, direct_non_mem_read,
              read_from_subreg, is_callee_saved_hr, is_abi_arg_hr, has_seq_head, slot_in_struct,
              /*is_multi_set_parallel=*/candidate_sets.size() >= 2, dst_is_paradoxical_subword,
              &is_pure_entry_arg)) {
        continue;
      }
      if (read_hr != hr || dst_is_paradoxical_subword) continue;
      if (TryAttachStage0LoadOrLocalScratchDeadNote(ctx, s, hr, dst, rhs, read_reg_expr, hr_m,
                                                    direct_non_mem_read, mem_addr_read,
                                                    is_callee_saved_hr, is_pure_entry_arg)) {
        continue;
      }
      if (TryAttachStage0CrossJumpedStoreTailRmwDeadNote(ctx, s, hr, dst, rhs, hr_m,
                                                         direct_non_mem_read, is_callee_saved_hr)) {
        continue;
      }
      if (!TryAttachStage0CaseCDeadNote(ctx, s, hr, dst, rhs, read_reg_expr, hr_m,
                                        direct_non_mem_read, is_callee_saved_hr) &&
          direct_non_mem_read) {
        deferred_local_cands.push_back(DeferredLocalCand{
            .s = s,
            .hr = hr,
            .dst = &dst,
            .rhs = &rhs,
            .read_reg_expr = read_reg_expr,
            .hr_m = hr_m,
            .direct_non_mem_read = direct_non_mem_read,
            .mem_addr_read = mem_addr_read,
            .is_callee_saved_hr = is_callee_saved_hr,
            .is_pure_entry_arg = is_pure_entry_arg,
        });
      }
    }
  }
  if (any_dead_attached && !deferred_local_cands.empty()) {
    bool progress = true;
    while (progress) {
      progress = false;
      for (size_t rev = deferred_local_cands.size(); rev > 0; --rev) {
        const DeferredLocalCand& cand = deferred_local_cands[rev - 1];
        if (HasRegNote(steps[cand.s].pn->reg_notes, RtlMachineMode::kRegDead, cand.hr) ||
            (attached_rmw_dead[cand.s] & cand.hr_m) != 0) {
          continue;
        }
        if (TryAttachStage0LoadOrLocalScratchDeadNote(
                ctx, cand.s, cand.hr, *cand.dst, *cand.rhs, cand.read_reg_expr, cand.hr_m,
                cand.direct_non_mem_read, cand.mem_addr_read, cand.is_callee_saved_hr,
                cand.is_pure_entry_arg)) {
          progress = true;
        }
      }
    }
  }
}

struct Stage0BirthingSplitSite {
  size_t block_idx = 0;
  size_t b_def = 0;
  size_t step_idx = 0;
  int hr = -1;
  RtlExpr read_reg_expr;
};

struct Stage0IntraBlockBirthingChain {
  size_t block_idx = 0;
  int hr = -1;
  std::vector<size_t> step_indices;
  std::vector<RtlExpr> read_reg_exprs;
};

// Mirrors `local-alloc.c:984-1001, 1240-1300, 1722-1886` (`update_equiv_regs`,
// `block_alloc`, `combine_regs`) + `sched.c:2468-2548` (`birthing_insn_p` /
// `adjust_priority`) + `config/mips/mips.h:1203-1210` (`CALL_USED_REGISTERS`):
// when a block-local call-crossing pseudo is tied via `combine_regs` to one or
// more dying post-call block-local temporaries in the same callee-saved
// quantity that terminate at a memory store (which receives `REG_EQUIV (mem)`),
// the resulting post-reload self-RMW chain is indistinguishable from an in-place
// update of a single user variable (`x ^= y; *p = x;` vs `*p = x ^ y;`). Emit
// bounded intra-block birthing split choices so Stage 6 search can disambiguate.
void CollectStage0IntraBlockCalleeSavedBirthingChainsInBlock(
    const Stage0RmwCtx& ctx, std::vector<Stage0IntraBlockBirthingChain>* out_chains) {
  const auto& steps = ctx.blk_parsed->steps;
  const size_t ns = steps.size();
  const bool has_cfg_pred = !ctx.block_preds[ctx.b].empty();
  const bool has_cfg_succ = !ctx.cfg.rpo_blocks[ctx.b].successors.empty() ||
                            !ctx.cfg.rpo_blocks[ctx.b].addr_vec_targets.empty();
  const HardRegMask block_spill_load_regs = CollectStage0NonDummyBlockSpillLoadRegs(
      ctx.df, ctx.b, /*found_b0_sp=*/false, /*b0_sp_step=*/0, /*prologue_save_steps=*/{}, steps,
      ctx.esums, ctx.live_after_step, ctx.caller_save_offsets, ctx.proven_spill_offsets);

  auto has_pinned_read_of_mask = [&](const RtlExpr& pat, HardRegMask mask) -> bool {
    bool pinned = false;
    pat.Visit([&](const RtlExpr& e) {
      if (!pinned && e.IsHardReg() && (e.flags.volatil || e.flags.integrated) &&
          (HardRegBitMask(e.RegNo(), e.mode, ctx.df.gp64, ctx.df.fp64) & mask) != 0) {
        pinned = true;
      }
    });
    return pinned;
  };

  struct Cand {
    size_t step_idx = 0;
    int hr = -1;
    HardRegMask hr_m = 0;
    RtlExpr read_reg_expr;
  };
  absl::btree_map<int, std::vector<Cand>> cands_by_hr;

  for (size_t s = 0; s < ns; ++s) {
    const RtlExpr& pat = steps[s].pn->pattern;
    if (ctx.esums[s].is_call || IsAnyControlTransferPattern(pat) ||
        HasStage0LibcallOrRetvalNote(steps[s])) {
      continue;
    }
    const bool has_seq_head =
        steps[s].in_slot && s + 1 < ns && steps[s + 1].insn_idx == steps[s].insn_idx;
    const bool slot_in_struct =
        steps[s].in_slot && ctx.blk_parsed->seq_slot_wraps[steps[s].insn_idx].flags.in_struct;
    if (slot_in_struct) continue;

    std::vector<const RtlExpr*> candidate_sets;
    if (const RtlExpr* single_set = ExtractStage0SingleSet(pat); single_set != nullptr) {
      candidate_sets.push_back(single_set);
    } else if (pat.IsParallel()) {
      for (const RtlExpr& ch : pat.children) {
        if (ch.IsSet()) candidate_sets.push_back(&ch);
      }
    }
    for (const RtlExpr* single_set : candidate_sets) {
      const RtlExpr& dst = single_set->SetDest();
      const RtlExpr& rhs = single_set->SetSrc();
      if (!dst.IsHardReg() || dst.flags.volatil || dst.flags.integrated || rhs.IsReg()) continue;
      const int hr = dst.RegNo();
      const bool is_callee_saved_hr = (hr >= 16 && hr <= 23) ||
                                      (!ctx.cfg.sideband.frame_pointer_needed && hr == 30) ||
                                      (hr >= 52 && hr <= 63);
      const bool is_call_used_fp_hr = (hr >= 32 && hr <= 51) && (dst.mode == RtlMachineMode::kSf ||
                                                                 dst.mode == RtlMachineMode::kDf);
      if (!is_callee_saved_hr && !is_call_used_fp_hr) continue;
      if (HasRegNote(steps[s].pn->reg_notes, RtlMachineMode::kRegDead, hr)) continue;
      const HardRegMask hr_m = HardRegBitMask(hr, dst.mode, ctx.df.gp64, ctx.df.fp64);
      if (is_callee_saved_hr) {
        // In entry blocks with no CFG predecessors, callee-saved regs appear in
        // `live_in[b]` solely due to prologue saves; in exit blocks with no CFG
        // successors, they appear in `exit_live` solely due to epilogue restores.
        if (has_cfg_pred && (ctx.df.live_in[ctx.b] & hr_m) != 0) continue;
        const HardRegMask exit_live = (ns > 0) ? ctx.live_after_step[ns - 1] : HardRegMask{0};
        if (has_cfg_succ && (exit_live & hr_m) != 0) continue;
      }

      bool direct_non_mem_read = false;
      RtlExpr read_reg_expr;
      auto check_rhs = [&](const auto& self, const RtlExpr& e, bool in_mem) -> void {
        if (e.op == RtlOp::kMem) {
          for (const RtlExpr& ch : e.children) self(self, ch, true);
          return;
        }
        if (e.op == RtlOp::kSubreg) {
          for (const RtlExpr& ch : e.children) self(self, ch, in_mem);
          return;
        }
        if (!in_mem && e.IsHardReg() && !e.flags.volatil && !e.flags.integrated &&
            e.RegNo() == hr && e.mode == dst.mode && e.raw_mode == dst.raw_mode) {
          if (!direct_non_mem_read) read_reg_expr = e;
          direct_non_mem_read = true;
          return;
        }
        for (const RtlExpr& ch : e.children) self(self, ch, in_mem);
      };
      check_rhs(check_rhs, rhs, false);
      if (!direct_non_mem_read) continue;

      bool has_overlapping_dead = false;
      for (const RtlRegNote& n : steps[s].pn->reg_notes) {
        if (n.kind == RtlMachineMode::kRegDead && n.datum.IsHardReg() &&
            (HardRegBitMask(n.datum.RegNo(), n.datum.mode, ctx.df.gp64, ctx.df.fp64) & hr_m) != 0) {
          has_overlapping_dead = true;
          break;
        }
      }
      if (has_overlapping_dead ||
          !HasStage0OnlyUnpinnedReadsOfMask(rhs, ctx.df, hr, read_reg_expr.mode, hr_m)) {
        continue;
      }
      if (rhs.op != RtlOp::kMem && (block_spill_load_regs & hr_m) == hr_m && s + 1 < ns) {
        const RtlExpr& next_pat = steps[s + 1].pn->pattern;
        int64_t soff = 0;
        int64_t ssz = 0;
        if (next_pat.IsSet() && next_pat.SetSrc().IsHardReg() && next_pat.SetSrc().RegNo() == hr &&
            next_pat.SetSrc().mode == dst.mode &&
            ExtractStage0SpMem(next_pat.SetDest(), &soff, &ssz) &&
            !ctx.caller_save_offsets.contains(soff) &&
            ResolveProvenBigEndianSpillOffset(soff, ssz, ctx.proven_spill_offsets, ctx.df.gp64)
                .has_value() &&
            HasStage0EarlierSameBlockDef(steps, ctx.esums, s, hr_m)) {
          continue;
        }
      }
      if (has_seq_head && ((ctx.esums[s + 1].uses | ctx.esums[s + 1].defs) & hr_m) != 0) continue;

      bool found_birth = false;
      bool saw_call_before_s = false;
      for (size_t rev = s; rev > 0; --rev) {
        const size_t p = rev - 1;
        const RtlExpr& ppat = steps[p].pn->pattern;
        if (IsAnyControlTransferPattern(ppat) ||
            HasStage0BlockingLibcallOrRetval(steps[p], ctx.df, hr_m)) {
          break;
        }
        if (ctx.esums[p].is_call) {
          if (((ctx.esums[p].uses | ctx.esums[p].defs) & hr_m) != 0) break;
          saw_call_before_s = true;
          continue;
        }
        if ((ctx.esums[p].uses & hr_m) != 0 && has_pinned_read_of_mask(ppat, hr_m)) {
          break;
        }
        if ((ctx.esums[p].defs & hr_m) != 0) {
          if ((ctx.esums[p].defs & hr_m) != hr_m) break;
          if ((ctx.esums[p].uses & hr_m) != 0) {
            if (HasRegNote(steps[p].pn->reg_notes, RtlMachineMode::kRegDead, hr)) {
              found_birth = true;
              break;
            }
            continue;
          }
          const RtlExpr* pss = ExtractStage0SingleSet(ppat);
          if (pss != nullptr && ctx.IsSpillOrCsLoadExpr(pss->SetSrc())) break;
          found_birth = true;
          break;
        }
      }
      if (!found_birth) continue;

      const size_t after_s = has_seq_head ? (s + 2) : (s + 1);
      bool saw_read = false;
      bool saw_mem_store = false;
      bool saw_pure_non_copy_reg_dead = false;
      bool saw_call_after_s = false;
      bool killed_ok = false;
      for (size_t k = after_s; k < ns; ++k) {
        const RtlExpr& kpat = steps[k].pn->pattern;
        if (HasStage0BlockingLibcallOrRetval(steps[k], ctx.df, hr_m) ||
            IsAnyControlTransferPattern(kpat)) {
          break;
        }
        if (ctx.esums[k].is_call) {
          if (is_call_used_fp_hr) {
            // Mirrors `flow.c:1606-1615, 2506-2515` + `local-alloc.c:1295, 1722-1870`:
            // pre-call call-used FP ALU self-RMW chain dying at a pure non-copy
            // `(REG_DEAD hr)` reader before a clobbering `CALL_INSN`.
            if (!saw_mem_store && saw_pure_non_copy_reg_dead && (ctx.esums[k].uses & hr_m) == 0 &&
                (ctx.esums[k].defs & hr_m) == hr_m) {
              killed_ok = true;
            }
            break;
          }
          if (((ctx.esums[k].uses | ctx.esums[k].defs) & hr_m) != 0) break;
          saw_call_after_s = true;
          continue;
        }
        if ((ctx.esums[k].uses & hr_m) != 0) {
          if (has_pinned_read_of_mask(kpat, hr_m)) break;
          saw_read = true;
          const RtlExpr* kss = ExtractStage0SingleSet(kpat);
          const bool is_mem_store = kss != nullptr && kss->SetDest().op == RtlOp::kMem &&
                                    kss->SetSrc().IsHardReg() && kss->SetSrc().RegNo() == hr &&
                                    kss->SetSrc().mode == dst.mode;
          if (is_mem_store) {
            saw_mem_store = true;
          }
          if (is_callee_saved_hr) {
            if ((ctx.esums[k].defs & hr_m) == 0 && (ctx.live_after_step[k] & hr_m) == 0) {
              if (is_mem_store || (saw_mem_store && kss != nullptr && !kss->SetSrc().IsReg())) {
                killed_ok = true;
              }
              break;
            }
          } else if ((ctx.esums[k].defs & hr_m) == 0 && !saw_mem_store && kss != nullptr &&
                     kss->SetDest().op != RtlOp::kMem && !kss->SetSrc().IsReg() &&
                     HasRegNote(steps[k].pn->reg_notes, RtlMachineMode::kRegDead, hr)) {
            saw_pure_non_copy_reg_dead = true;
            continue;
          }
          if ((ctx.esums[k].defs & hr_m) != 0) {
            if (HasRegNote(steps[k].pn->reg_notes, RtlMachineMode::kRegDead, hr)) {
              break;
            }
            if ((ctx.esums[k].defs & hr_m) != hr_m) break;
            saw_mem_store = false;
          }
        } else if ((ctx.esums[k].defs & hr_m) != 0) {
          break;
        }
      }
      if (!saw_read || !killed_ok ||
          (is_callee_saved_hr && !saw_call_before_s && !saw_call_after_s)) {
        continue;
      }

      cands_by_hr[hr].push_back(Cand{
          .step_idx = s,
          .hr = hr,
          .hr_m = hr_m,
          .read_reg_expr = read_reg_expr,
      });
    }
  }

  for (const auto& [hr, cands] : cands_by_hr) {
    for (size_t i = 0; i < cands.size();) {
      Stage0IntraBlockBirthingChain chain;
      chain.block_idx = ctx.b;
      chain.hr = hr;
      chain.step_indices.push_back(cands[i].step_idx);
      chain.read_reg_exprs.push_back(cands[i].read_reg_expr);
      size_t j = i + 1;
      while (j < cands.size()) {
        bool separated = false;
        const HardRegMask mask = cands[j - 1].hr_m | cands[j].hr_m;
        for (size_t k = cands[j - 1].step_idx + 1; k < cands[j].step_idx; ++k) {
          if (ctx.esums[k].is_call || (ctx.live_after_step[k] & mask) == 0 ||
              ((ctx.esums[k].defs & mask) != 0 && (ctx.esums[k].uses & mask) == 0)) {
            separated = true;
            break;
          }
        }
        if (separated) break;
        chain.step_indices.push_back(cands[j].step_idx);
        chain.read_reg_exprs.push_back(cands[j].read_reg_expr);
        ++j;
      }
      out_chains->push_back(std::move(chain));
      i = j;
    }
  }
}

void CollectStage0BirthingSitesInBlock(const Stage0RmwCtx& ctx,
                                       std::vector<Stage0BirthingSplitSite>* out_sites) {
  const auto& steps = ctx.blk_parsed->steps;
  const size_t ns = steps.size();
  const HardRegMask block_spill_load_regs = CollectStage0NonDummyBlockSpillLoadRegs(
      ctx.df, ctx.b, /*found_b0_sp=*/false, /*b0_sp_step=*/0, /*prologue_save_steps=*/{}, steps,
      ctx.esums, ctx.live_after_step, ctx.caller_save_offsets, ctx.proven_spill_offsets);

  for (size_t s = 0; s < ns; ++s) {
    const RtlExpr& pat = steps[s].pn->pattern;
    if (ctx.esums[s].is_call || IsAnyControlTransferPattern(pat) ||
        HasStage0LibcallOrRetvalNote(steps[s])) {
      continue;
    }
    const bool has_seq_head =
        steps[s].in_slot && s + 1 < ns && steps[s + 1].insn_idx == steps[s].insn_idx;
    const bool slot_in_struct =
        steps[s].in_slot && ctx.blk_parsed->seq_slot_wraps[steps[s].insn_idx].flags.in_struct;
    if (slot_in_struct) continue;

    std::vector<const RtlExpr*> candidate_sets;
    if (const RtlExpr* single_set = ExtractStage0SingleSet(pat); single_set != nullptr) {
      candidate_sets.push_back(single_set);
    } else if (pat.IsParallel()) {
      for (const RtlExpr& ch : pat.children) {
        if (ch.IsSet()) candidate_sets.push_back(&ch);
      }
    }
    for (const RtlExpr* single_set : candidate_sets) {
      const RtlExpr& dst = single_set->SetDest();
      const RtlExpr& rhs = single_set->SetSrc();
      if (!dst.IsHardReg() || dst.flags.volatil || dst.flags.integrated || rhs.IsReg()) continue;
      const int hr = dst.RegNo();
      if (hr < 2 || hr > 63 || hr == 28 || hr == 29 || hr == 31 ||
          (ctx.cfg.sideband.frame_pointer_needed && hr == 30)) {
        continue;
      }
      if (HasRegNote(steps[s].pn->reg_notes, RtlMachineMode::kRegDead, hr)) continue;
      const HardRegMask hr_m = HardRegBitMask(hr, dst.mode, ctx.df.gp64, ctx.df.fp64);
      if ((ctx.df.live_in[ctx.b] & hr_m) == 0) continue;

      bool direct_non_mem_read = false;
      RtlExpr read_reg_expr;
      auto check_rhs = [&](const auto& self, const RtlExpr& e, bool in_mem,
                           bool in_subreg) -> void {
        if (e.op == RtlOp::kMem) {
          for (const RtlExpr& ch : e.children) self(self, ch, true, false);
          return;
        }
        if (e.op == RtlOp::kSubreg) {
          for (const RtlExpr& ch : e.children) self(self, ch, in_mem, true);
          return;
        }
        if (!in_mem && e.IsHardReg() && !e.flags.volatil && !e.flags.integrated &&
            e.RegNo() == hr && e.mode == dst.mode && e.raw_mode == dst.raw_mode) {
          if (!direct_non_mem_read) read_reg_expr = e;
          direct_non_mem_read = true;
          return;
        }
        for (const RtlExpr& ch : e.children) self(self, ch, in_mem, in_subreg);
      };
      check_rhs(check_rhs, rhs, false, false);
      if (!direct_non_mem_read) continue;

      bool has_overlapping_dead = false;
      for (const RtlRegNote& n : steps[s].pn->reg_notes) {
        if (n.kind == RtlMachineMode::kRegDead && n.datum.IsHardReg() &&
            (HardRegBitMask(n.datum.RegNo(), n.datum.mode, ctx.df.gp64, ctx.df.fp64) & hr_m) != 0) {
          has_overlapping_dead = true;
          break;
        }
      }
      if (has_overlapping_dead ||
          !HasStage0OnlyUnpinnedReadsOfMask(rhs, ctx.df, hr, read_reg_expr.mode, hr_m)) {
        continue;
      }
      if (rhs.op != RtlOp::kMem && (block_spill_load_regs & hr_m) == hr_m && s + 1 < ns) {
        const RtlExpr& next_pat = steps[s + 1].pn->pattern;
        int64_t soff = 0;
        int64_t ssz = 0;
        if (next_pat.IsSet() && next_pat.SetSrc().IsHardReg() && next_pat.SetSrc().RegNo() == hr &&
            next_pat.SetSrc().mode == dst.mode &&
            ExtractStage0SpMem(next_pat.SetDest(), &soff, &ssz) &&
            !ctx.caller_save_offsets.contains(soff) &&
            ResolveProvenBigEndianSpillOffset(soff, ssz, ctx.proven_spill_offsets, ctx.df.gp64)
                .has_value() &&
            HasStage0EarlierSameBlockDef(steps, ctx.esums, s, hr_m)) {
          continue;
        }
      }
      if (has_seq_head && ((ctx.esums[s + 1].uses | ctx.esums[s + 1].defs) & hr_m) != 0) continue;

      bool prior_write_or_bad = false;
      for (size_t p = 0; p < s; ++p) {
        if ((ctx.esums[p].defs & hr_m) != 0 ||
            (ctx.esums[p].is_call && (ctx.esums[p].uses & hr_m) != 0) ||
            IsAnyControlTransferPattern(steps[p].pn->pattern) ||
            HasStage0BlockingLibcallOrRetval(steps[p], ctx.df, hr_m)) {
          prior_write_or_bad = true;
          break;
        }
        if ((ctx.esums[p].uses & hr_m) != 0 &&
            !HasStage0OnlyUnpinnedReadsOfMask(steps[p].pn->pattern, ctx.df, hr, read_reg_expr.mode,
                                              hr_m)) {
          prior_write_or_bad = true;
          break;
        }
      }
      if (prior_write_or_bad) continue;

      bool all_narrow_loads = false;
      std::vector<bool> in_web_blocks;
      if (!HasStage0UnpinnedGlobalInWeb(ctx, ctx.b, hr, read_reg_expr.mode, hr_m, &all_narrow_loads,
                                        &in_web_blocks)) {
        continue;
      }
      const size_t after_s = has_seq_head ? (s + 2) : (s + 1);
      if (!IsStage0UnpinnedOutWebFromStep(ctx, ctx.b, after_s, hr, dst.mode, hr_m,
                                          /*require_global=*/true, &in_web_blocks) ||
          !CheckStage0AcyclicGlobalOutWebReach(ctx, hr_m)) {
        continue;
      }
      const std::optional<size_t> b_def = FindUniqueFreshInWebDefBlock(ctx, hr_m, in_web_blocks);
      if (!b_def.has_value()) continue;
      out_sites->push_back(Stage0BirthingSplitSite{
          .block_idx = ctx.b,
          .b_def = *b_def,
          .step_idx = s,
          .hr = hr,
          .read_reg_expr = read_reg_expr,
      });
    }
  }
}

void ApplyStage0BirthingSplitChoicesImpl(RtlControlFlowGraph* cfg,
                                         const CompilationProfile& profile,
                                         const StageAssignments& assignments,
                                         std::vector<ChoicePoint>* out_choices) {
  if (cfg == nullptr || cfg->rpo_blocks.empty()) return;
  const ParsedCompilerFlags flags = ParseStage0EffectiveFlags(profile);
  if (flags.opt_level <= 0 || !flags.RunsSched1()) return;

  std::vector<Stage0BlockParsed> all_bp;
  ParseStage0Blocks(*cfg, &all_bp);
  const size_t nb = cfg->rpo_blocks.size();

  bool any_possible_rmw = false;
  for (size_t b = 0; b < nb && !any_possible_rmw; ++b) {
    for (const Stage0StepRef& st : all_bp[b].steps) {
      const RtlExpr& pat = st.pn->pattern;
      if (IsAnyControlTransferPattern(pat) || HasStage0LibcallOrRetvalNote(st)) continue;
      auto check_set = [&](const RtlExpr& s_expr) {
        if (!s_expr.IsSet() || !s_expr.SetDest().IsHardReg() || s_expr.SetDest().flags.volatil ||
            s_expr.SetDest().flags.integrated || s_expr.SetSrc().IsReg()) {
          return false;
        }
        const int hr = s_expr.SetDest().RegNo();
        if (hr < 2 || hr > 63 || hr == 28 || hr == 29 || hr == 31) return false;
        return !HasRegNote(st.pn->reg_notes, RtlMachineMode::kRegDead, hr) &&
               s_expr.SetSrc().ContainsReg(hr);
      };
      if (const RtlExpr* ss = ExtractStage0SingleSet(pat); ss != nullptr) {
        if (check_set(*ss)) {
          any_possible_rmw = true;
          break;
        }
      } else if (pat.IsParallel()) {
        for (const RtlExpr& ch : pat.children) {
          if (check_set(ch)) {
            any_possible_rmw = true;
            break;
          }
        }
      }
    }
  }
  if (!any_possible_rmw) return;

  const HardRegDataflowResult df = RunHardRegDataflow(*cfg, &profile);
  const PostReloadFrameSlotClassification frame_slots = ClassifyStage0FrameSlots(*cfg, df, all_bp);
  const HardRegMask fixed_mask =
      (HardRegMask{1} << 0) | (HardRegMask{1} << 28) | (HardRegMask{1} << 29) |
      (cfg->sideband.frame_pointer_needed ? (HardRegMask{1} << 30) : HardRegMask{0});
  std::vector<std::vector<size_t>> block_preds(nb);
  for (size_t src_b = 0; src_b < nb; ++src_b) {
    ForEachStage0CfgSucc(cfg->rpo_blocks[src_b], nb, [&](size_t succ) {
      if (std::find(block_preds[succ].begin(), block_preds[succ].end(), src_b) ==
          block_preds[succ].end()) {
        block_preds[succ].push_back(src_b);
      }
    });
  }

  std::vector<Stage0BirthingSplitSite> sites;
  std::vector<Stage0IntraBlockBirthingChain> intra_chains;
  for (size_t b = 0; b < nb; ++b) {
    std::vector<HardRegElemSummary> esums;
    std::vector<HardRegMask> live_after_step;
    ComputeStage0BlockLiveAfterSteps(*cfg, df, b, all_bp[b], &esums, &live_after_step);
    std::vector<HardRegMask> attached_rmw_dead(all_bp[b].steps.size(), 0);
    bool any_dead_attached = false;
    const Stage0RmwCtx ctx{
        .cfg = *cfg,
        .df = df,
        .profile = profile,
        .b = b,
        .all_bp = all_bp,
        .esums = esums,
        .live_after_step = live_after_step,
        .caller_save_offsets = frame_slots.caller_save_offsets,
        .proven_spill_offsets = frame_slots.proven_reload_spill_offsets,
        .fixed_mask = fixed_mask,
        .block_preds = block_preds,
        .blk_parsed = &all_bp[b],
        .attached_rmw_dead = &attached_rmw_dead,
        .any_dead_attached = &any_dead_attached,
    };
    if (nb > 1) {
      CollectStage0BirthingSitesInBlock(ctx, &sites);
    }
    CollectStage0IntraBlockCalleeSavedBirthingChainsInBlock(ctx, &intra_chains);
  }
  if (sites.empty() && intra_chains.empty()) return;

  // Higher prefix than `kStage2UnifiedAttrChoicePrefix` (`0x53320700`) so CBJ
  // tries RMW birthing splits before per-block Stage 2 attr alts while keeping
  // `ApplyStage2Sched2AttributionChoices` input invariant.
  constexpr uint64_t kStage2BirthingRmwChoicePrefix = uint64_t{0x53320800u} << 32;
  constexpr uint64_t kStage2IntraBirthingRmwChoicePrefix = uint64_t{0x53320880u} << 32;
  absl::btree_set<size_t> dirty_blocks;
  absl::btree_set<size_t> affected_blocks;
  for (const Stage0BirthingSplitSite& site : sites) {
    const uint64_t cid = kStage2BirthingRmwChoicePrefix |
                         (static_cast<uint64_t>(site.block_idx) << 20) |
                         (static_cast<uint64_t>(site.step_idx & 0xFFFu) << 8) |
                         static_cast<uint64_t>(site.hr & 0xFF);
    if (out_choices != nullptr) {
      ChoicePoint cp;
      cp.stage = PipelineStage::kStage2Jump2CrossJump;
      cp.choice_id = cid;
      cp.scope.block_indices = {site.block_idx, site.b_def};
      cp.num_alternatives = 2;
      cp.debug_label =
          absl::StrCat("s2_birthing_rmw_b", site.block_idx, "_s", site.step_idx, "_r", site.hr);
      out_choices->push_back(std::move(cp));
    }
    if (LookupChoiceAssignment(assignments, cid) == 1) {
      Stage0BlockParsed& bp = all_bp[site.block_idx];
      Stage0StepRef& st = bp.steps[site.step_idx];
      if (!HasRegNote(st.pn->reg_notes, RtlMachineMode::kRegDead, site.hr)) {
        st.pn->reg_notes.push_back(RtlRegNote{
            .kind = RtlMachineMode::kRegDead,
            .list_op = RtlOp::kExprList,
            .datum = site.read_reg_expr,
        });
        bp.dirty[st.insn_idx] = true;
        dirty_blocks.insert(site.block_idx);
        affected_blocks.insert(site.block_idx);
        affected_blocks.insert(site.b_def);
      }
    }
  }
  absl::btree_map<size_t, std::vector<Stage0IntraBlockBirthingChain>> intra_chains_by_block;
  for (Stage0IntraBlockBirthingChain& chain : intra_chains) {
    intra_chains_by_block[chain.block_idx].push_back(std::move(chain));
  }
  for (auto& [b, chains_b] : intra_chains_by_block) {
    std::sort(chains_b.begin(), chains_b.end(),
              [](const Stage0IntraBlockBirthingChain& a, const Stage0IntraBlockBirthingChain& c) {
                if (a.step_indices.front() != c.step_indices.front()) {
                  return a.step_indices.front() < c.step_indices.front();
                }
                return a.hr < c.hr;
              });
    using StepSel = std::vector<std::pair<size_t, size_t>>;  // (chain_idx, pos_in_chain)
    std::vector<StepSel> alts;
    absl::btree_set<StepSel> seen_alts;
    constexpr size_t kMaxIntraBirthingAlts = 16;
    auto push_alt = [&](StepSel sel) {
      std::sort(sel.begin(), sel.end());
      sel.erase(std::unique(sel.begin(), sel.end()), sel.end());
      if (alts.size() < kMaxIntraBirthingAlts && seen_alts.insert(sel).second) {
        alts.push_back(std::move(sel));
      }
    };
    // Alt 0: baseline (all in-place user variable updates, no `REG_DEAD` added).
    push_alt({});
    // Alt 1: all post-call dying callee-saved RMW chains in block `b` split as
    // fresh expression temporaries (`combine_regs`, `local-alloc.c:1855-1870`).
    StepSel all_steps;
    for (size_t ci = 0; ci < chains_b.size(); ++ci) {
      for (size_t pi = 0; pi < chains_b[ci].step_indices.size(); ++pi) {
        all_steps.emplace_back(ci, pi);
      }
    }
    push_alt(all_steps);
    const size_t m = chains_b.size();
    if (m > 1) {
      for (size_t ci = 0; ci < m; ++ci) {
        StepSel single_chain;
        for (size_t pi = 0; pi < chains_b[ci].step_indices.size(); ++pi) {
          single_chain.emplace_back(ci, pi);
        }
        push_alt(std::move(single_chain));
      }
      if (m >= 3 && m <= 4) {
        for (size_t skip = 0; skip < m; ++skip) {
          StepSel leave_one;
          for (size_t ci = 0; ci < m; ++ci) {
            if (ci == skip) continue;
            for (size_t pi = 0; pi < chains_b[ci].step_indices.size(); ++pi) {
              leave_one.emplace_back(ci, pi);
            }
          }
          push_alt(std::move(leave_one));
        }
      }
    }
    for (size_t ci = 0; ci < m; ++ci) {
      const size_t k = chains_b[ci].step_indices.size();
      if (k < 2) continue;
      std::vector<std::vector<size_t>> sub_variants;
      for (size_t start = 1; start < k; ++start) {
        std::vector<size_t> suf;
        for (size_t pi = start; pi < k; ++pi) suf.push_back(pi);
        sub_variants.push_back(std::move(suf));
      }
      if (k == 2) {
        sub_variants.push_back({0});
      }
      for (const std::vector<size_t>& sub : sub_variants) {
        if (m > 1) {
          StepSel with_others;
          for (size_t cj = 0; cj < m; ++cj) {
            if (cj == ci) {
              for (size_t pi : sub) with_others.emplace_back(cj, pi);
            } else {
              for (size_t pi = 0; pi < chains_b[cj].step_indices.size(); ++pi) {
                with_others.emplace_back(cj, pi);
              }
            }
          }
          push_alt(std::move(with_others));
        }
        StepSel alone;
        for (size_t pi : sub) alone.emplace_back(ci, pi);
        push_alt(std::move(alone));
      }
    }
    if (alts.size() <= 1) continue;

    const uint64_t cid = kStage2IntraBirthingRmwChoicePrefix | (static_cast<uint64_t>(b) << 20);
    if (out_choices != nullptr) {
      ChoicePoint cp;
      cp.stage = PipelineStage::kStage2Jump2CrossJump;
      cp.choice_id = cid;
      cp.scope.block_indices = {b};
      cp.num_alternatives = alts.size();
      cp.debug_label = absl::StrCat("s2_intra_birthing_rmw_b", b);
      out_choices->push_back(std::move(cp));
    }
    const size_t alt = LookupChoiceAssignment(assignments, cid);
    if (alt == 0 || alt >= alts.size()) continue;
    Stage0BlockParsed& bp = all_bp[b];
    for (const auto& [ci, pi] : alts[alt]) {
      const Stage0IntraBlockBirthingChain& chain = chains_b[ci];
      Stage0StepRef& st = bp.steps[chain.step_indices[pi]];
      if (!HasRegNote(st.pn->reg_notes, RtlMachineMode::kRegDead, chain.hr)) {
        st.pn->reg_notes.push_back(RtlRegNote{
            .kind = RtlMachineMode::kRegDead,
            .list_op = RtlOp::kExprList,
            .datum = chain.read_reg_exprs[pi],
        });
        bp.dirty[st.insn_idx] = true;
        dirty_blocks.insert(b);
        affected_blocks.insert(b);
      }
    }
  }

  if (!dirty_blocks.empty()) {
    for (size_t b : dirty_blocks) {
      FlushNormalizedStage0BlockInsns(b, all_bp[b], cfg);
    }
    // Re-synthesize `REG_EQUIV (mem ...)` and note order only onto blocks
    // covered by the applied birthing choice scopes (`{site.block_idx,
    // site.b_def}`), preserving disjoint blocks' `stage2_attr_b*` edits.
    RtlControlFlowGraph refreshed = *cfg;
    SynthesizeStage0PostReloadMemRegEquivNotes(&refreshed, df, profile);
    CanonicalizeCfgLivenessNoteOrder(&refreshed, profile, /*sched_note_order=*/true,
                                     /*reload_completed=*/true);
    for (size_t b : affected_blocks) {
      if (b < cfg->rpo_blocks.size() && b < refreshed.rpo_blocks.size()) {
        cfg->rpo_blocks[b] = std::move(refreshed.rpo_blocks[b]);
      }
    }
  }
}

}  // namespace rom_nom_nom::lifter::sched_model::stage0_internal

namespace rom_nom_nom::lifter::sched_model {

void ApplyStage2BirthingSplitChoices(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                                     const StageAssignments& assignments,
                                     std::vector<ChoicePoint>* out_choices) {
  stage0_internal::ApplyStage0BirthingSplitChoicesImpl(cfg, profile, assignments, out_choices);
}

}  // namespace rom_nom_nom::lifter::sched_model
