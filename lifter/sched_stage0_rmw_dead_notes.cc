#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/btree_set.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/hard_reg_dataflow.h"
#include "lifter/mips_reg_alloc_common.h"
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
      if ((es.defs & hr_m) != 0 || HasStage0LibcallOrRetvalNote(st)) {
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

  const std::vector<Stage0StepRef>& StepsOf(size_t blk) const {
    return (blk == b) ? blk_parsed->steps : all_bp[blk].steps;
  }

  HardRegElemSummary SummaryOf(size_t blk, size_t idx) const {
    return (blk == b) ? esums[idx] : SummarizeStage0Step(all_bp[blk].steps[idx], df);
  }

  bool IsSpillOrCsLoadExpr(const RtlExpr& src) const {
    int64_t off = 0, sz = 0;
    return ExtractStage0SpMem(src, &off, &sz) &&
           (caller_save_offsets.contains(off) || proven_spill_offsets.contains(off));
  }

  bool IsSpillOutputReloadBeforeStep(size_t def_step, size_t use_step, int hr,
                                     RtlMachineMode mode) const {
    const auto& steps = blk_parsed->steps;
    for (size_t q = def_step + 1; q < use_step; ++q) {
      const RtlExpr& qpat = steps[q].pn->pattern;
      if (qpat.IsSet() && qpat.SetSrc().IsHardReg() && qpat.SetSrc().RegNo() == hr &&
          qpat.SetSrc().mode == mode) {
        int64_t off = 0, sz = 0;
        if (ExtractStage0SpMem(qpat.SetDest(), &off, &sz) && proven_spill_offsets.contains(off)) {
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
      }
    } else if (IsUnpackedAnnulledFallthroughTailInDbr(s)) {
      if (CountConstZeroRegDeadNotes(steps[s].pn->reg_notes) == 0) {
        steps[s].pn->reg_notes.push_back(RtlRegNote{
            .kind = RtlMachineMode::kRegDead,
            .list_op = RtlOp::kExprList,
            .datum = RtlExpr::MakeConstInt(0),
        });
        blk_parsed->dirty[steps[s].insn_idx] = true;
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
      auto ins_it = std::find_if(notes.begin(), notes.end(), [&](const RtlRegNote& ex) {
        if (ex.kind != RtlMachineMode::kRegDead) return true;
        return read_preorder_idx(ex.datum) > my_ord;
      });
      notes.insert(ins_it, RtlRegNote{
                               .kind = RtlMachineMode::kRegDead,
                               .list_op = RtlOp::kExprList,
                               .datum = datum,
                           });
      blk_parsed->dirty[steps[s].insn_idx] = true;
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
      bool survives_in_place = true;
      for (size_t si = 0; si < u_steps.size(); ++si) {
        const Stage0StepRef& st = u_steps[si];
        if (IsStage0AnnulledUntakenTailSlot(ctx.cfg, ctx.all_bp, u, st)) continue;
        const HardRegElemSummary ses = ctx.SummaryOf(u, si);
        if ((ses.defs & hr_m) == 0) continue;
        const RtlExpr* ss = ExtractStage0SingleSet(st.pn->pattern);
        const bool in_place = !ses.is_call && (ses.defs & hr_m) == hr_m && (ses.uses & hr_m) != 0 &&
                              ss != nullptr && ss->SetDest().IsHardReg() &&
                              ss->SetDest().RegNo() == hr && ss->SetDest().mode == mode &&
                              !ss->SetDest().flags.volatil && !ss->SetDest().flags.integrated &&
                              !HasRegNote(st.pn->reg_notes, RtlMachineMode::kRegDead, hr);
        if (!in_place) {
          survives_in_place = false;
          break;
        }
      }
      if (survives_in_place) {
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
    if (HasStage0LibcallOrRetvalNote(kst) || (kes.is_call && (kes.uses & hr_m) != 0)) return false;
    if ((kes.uses & hr_m) != 0) {
      if (!HasStage0OnlyUnpinnedReadsOfMask(kst.pn->pattern, ctx.df, hr, mode, hr_m)) return false;
      saw_read = true;
    }
    if ((kes.defs & hr_m) != 0) {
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
      if (HasStage0LibcallOrRetvalNote(st) || (ses.is_call && (ses.uses & hr_m) != 0)) return false;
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

bool HasStage0UnpinnedGlobalInWeb(const Stage0RmwCtx& ctx, size_t target_b, int hr,
                                  RtlMachineMode req_mode, RegMask hr_m,
                                  bool* out_all_narrow_mem_loads = nullptr) {
  const size_t nb = ctx.cfg.rpo_blocks.size();
  if (out_all_narrow_mem_loads != nullptr) *out_all_narrow_mem_loads = true;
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
  for (size_t qi = 0; qi < q.size(); ++qi) {
    const auto [pb, ft_only] = q[qi];
    const auto& pb_steps = ctx.StepsOf(pb);
    bool stopped = false;
    for (size_t rev = pb_steps.size(); rev > 0; --rev) {
      const Stage0StepRef& pst = pb_steps[rev - 1];
      if (ft_only && IsStage0AnnulledUntakenTailSlot(ctx.cfg, ctx.all_bp, pb, pst)) continue;
      const HardRegElemSummary pes = ctx.SummaryOf(pb, rev - 1);
      const RtlExpr& ppat = pst.pn->pattern;
      if (pes.is_call && (pes.uses & hr_m) != 0) return false;
      if ((pes.defs & hr_m) != 0) {
        if (pes.is_call || (ft_only && pst.in_slot &&
                            ctx.all_bp[pb].seq_slot_wraps[pst.insn_idx].flags.in_struct)) {
          return false;
        }
        const RtlExpr* ss = ExtractStage0SingleSet(ppat);
        if (ss == nullptr || IsAnyControlTransferPattern(ppat) ||
            HasStage0LibcallOrRetvalNote(pst) || !ss->SetDest().IsHardReg() ||
            ss->SetDest().RegNo() != hr || ss->SetDest().mode != req_mode ||
            ss->SetDest().flags.volatil || ss->SetDest().flags.integrated ||
            ctx.IsSpillOrCsLoadExpr(ss->SetSrc())) {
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
        if (Stage0DefReachesPinnedCallArgUse(ctx, pb, rev - 1, hr_m)) return false;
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
        (kst.in_slot && ctx.all_bp[blk_idx].seq_slot_wraps[kst.insn_idx].flags.in_struct) ||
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

// Per `local-alloc.c:1762-1765`, `local-alloc.c:2106-2182`, and
// `config/mips/mips.h:1186-1210`.
bool HasLowerRegAllocOrderGprFreeAcrossLocalOutTail(const Stage0RmwCtx& ctx, size_t blk_idx,
                                                    size_t def_s, size_t start_k, int hr,
                                                    RtlMachineMode mode, RegMask hr_m,
                                                    bool is_callee_saved_hr) {
  const MipsTargetConfig target_cfg = ExtractMipsTargetConfig(ParseProfileFlags(ctx.profile));
  HardRegSet caller_saved_gr = RegClassContents(MipsRegClass::kGrRegs);
  caller_saved_gr.AndCompl(FixedRegSet(target_cfg));
  HardRegSet non_call_used;
  non_call_used.IorCompl(CallUsedRegSet(target_cfg));
  caller_saved_gr.AndCompl(non_call_used);
  const RegModeInfo mode_info{.mode = mode};
  const bool is_single_word_int =
      IsIntMode(mode_info) && HardRegnoNregs(hr, mode_info, target_cfg) == 1;
  const auto& blk_steps = ctx.StepsOf(blk_idx);
  if (is_callee_saved_hr || !caller_saved_gr.TestBit(hr) || !is_single_word_int ||
      def_s >= blk_steps.size() || start_k >= blk_steps.size() || blk_idx != ctx.b ||
      def_s >= ctx.live_after_step.size()) {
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
      return !steps[p].in_slot && pss != nullptr && !HasStage0LibcallOrRetvalNote(steps[p]) &&
             pss->SetDest().IsHardReg() && pss->SetDest().RegNo() == hr &&
             pss->SetDest().mode == mode && !pss->SetDest().flags.volatil &&
             !pss->SetDest().flags.integrated && !ctx.IsSpillOrCsLoadExpr(pss->SetSrc()) &&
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

size_t FindStage0LocalScratchDefStep(const Stage0RmwCtx& ctx, size_t s, int hr, const RtlExpr& dst,
                                     const RtlExpr& rhs, const RtlExpr& read_reg_expr, RegMask hr_m,
                                     bool is_callee_saved_hr, bool is_call_delay_slot) {
  const auto& steps = ctx.blk_parsed->steps;
  const size_t ns = steps.size();
  bool saw_call_between = is_call_delay_slot && is_callee_saved_hr &&
                          ((ctx.esums[s].uses & ctx.esums[s + 1].defs) == 0);
  for (size_t rev = s; rev > 0; --rev) {
    const size_t p = rev - 1;
    const RtlExpr& ppat = steps[p].pn->pattern;
    if (IsAnyControlTransferPattern(ppat) && !ctx.esums[p].is_call) return ns;
    if (ctx.esums[p].is_call) {
      if ((ctx.esums[p].defs & hr_m) != 0) {
        return (!is_callee_saved_hr && !steps[p].in_slot &&
                (ctx.esums[p].explicit_sets & hr_m) == hr_m)
                   ? p
                   : ns;
      }
      if (!is_callee_saved_hr || (ctx.esums[p].uses & hr_m) != 0) return ns;
      saw_call_between = true;
      continue;
    }
    if (HasStage0LibcallOrRetvalNote(steps[p])) {
      if (((ctx.esums[p].defs | ctx.esums[p].uses) & hr_m) == 0) continue;
      if (!is_callee_saved_hr && !steps[p].in_slot && (ctx.esums[p].defs & hr_m) != 0 &&
          std::any_of(steps[p].pn->reg_notes.begin(), steps[p].pn->reg_notes.end(),
                      [](const RtlRegNote& n) { return n.kind == RtlMachineMode::kRegRetval; })) {
        return p;
      }
      return ns;
    }
    if ((ctx.esums[p].defs & hr_m) == 0) continue;
    const RtlExpr* pss = ExtractStage0SingleSet(ppat);
    bool is_dead_md_output_reload = false;
    if (pss != nullptr && pss->SetSrc().IsHardReg() &&
        (pss->SetSrc().RegNo() == 64 || pss->SetSrc().RegNo() == 65) &&
        (ctx.live_after_step[p] & (RegMask{1} << pss->SetSrc().RegNo())) == 0 && p > 0) {
      const int md_src_r = pss->SetSrc().RegNo();
      const RegMask md_src_m = RegMask{1} << md_src_r;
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
    if (!ctx.df.gp64 && !is_callee_saved_hr && dst.mode == RtlMachineMode::kDi &&
        read_reg_expr.mode == RtlMachineMode::kDi && (hr % 2) == 0 && p >= 2 && !steps[p].in_slot &&
        !steps[p - 1].in_slot && !steps[p - 2].in_slot && !ctx.esums[p].is_call &&
        !ctx.esums[p - 1].is_call) {
      const RtlExpr& cpat = steps[p - 2].pn->pattern;
      const RtlExpr* pss1 = ExtractStage0SingleSet(steps[p - 1].pn->pattern);
      const bool has_libcall_clobber =
          cpat.op == RtlOp::kClobber && !cpat.children.empty() && cpat.children[0].IsHardReg() &&
          cpat.children[0].mode == RtlMachineMode::kDi && cpat.children[0].RegNo() == hr &&
          std::any_of(steps[p - 2].pn->reg_notes.begin(), steps[p - 2].pn->reg_notes.end(),
                      [](const RtlRegNote& n) { return n.kind == RtlMachineMode::kRegLibcall; });
      if (has_libcall_clobber && pss != nullptr && pss1 != nullptr && pss->SetDest().IsHardReg() &&
          pss->SetDest().mode == RtlMachineMode::kSi && !pss->SetDest().flags.integrated &&
          pss1->SetDest().IsHardReg() && pss1->SetDest().mode == RtlMachineMode::kSi &&
          !pss1->SetDest().flags.integrated &&
          ((pss->SetDest().RegNo() == hr && pss1->SetDest().RegNo() == hr + 1) ||
           (pss->SetDest().RegNo() == hr + 1 && pss1->SetDest().RegNo() == hr))) {
        return p;
      }
    }
    if (steps[p].in_slot || pss == nullptr || !pss->SetDest().IsHardReg() ||
        pss->SetDest().RegNo() != hr || pss->SetDest().mode != read_reg_expr.mode ||
        pss->SetDest().flags.volatil || pss->SetDest().flags.integrated ||
        (pss->SetSrc().IsReg() && !is_dead_md_output_reload) ||
        ctx.IsSpillOrCsLoadExpr(pss->SetSrc()) ||
        ctx.IsSpillOutputReloadBeforeStep(p, s, hr, read_reg_expr.mode)) {
      return ns;
    }
    if (is_callee_saved_hr && saw_call_between) {
      int64_t dummy_off = 0;
      const bool is_invariant_mem =
          pss->SetSrc().op == RtlOp::kMem && !pss->SetSrc().flags.volatil &&
          (pss->SetSrc().flags.unchanging ||
           (!pss->SetSrc().children.empty() && Stage0ConstantAddrBaseP(Stage0UnwrapMemBaseOffset(
                                                   pss->SetSrc().children[0], &dummy_off))));
      return (is_invariant_mem && (ctx.esums[p].uses & hr_m) == 0) ? p : ns;
    }
    if ((ctx.esums[p].uses & hr_m) == 0 ||
        HasRegNote(steps[p].pn->reg_notes, RtlMachineMode::kRegDead, hr)) {
      const bool pss_is_narrow_const_and =
          pss->SetSrc().op == RtlOp::kAnd && pss->SetSrc().children.size() == 2 &&
          pss->SetSrc().children[1].IsConstInt() && pss->SetSrc().children[1].int_val > 0 &&
          pss->SetSrc().children[1].int_val <= 65535;
      bool is_bitfield_rmw_step =
          (dst.mode == RtlMachineMode::kSi && pss->SetSrc().op == RtlOp::kAnd &&
           !pss_is_narrow_const_and && rhs.op == RtlOp::kIor);
      if (!is_bitfield_rmw_step && dst.mode == RtlMachineMode::kSi && rhs.op == RtlOp::kAnd &&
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
      const bool is_non_zero_const_mask_or_shift =
          pss->SetSrc().IsConstInt() && pss->SetSrc().int_val != 0 &&
          (rhs.op == RtlOp::kAnd || rhs.op == RtlOp::kAshift);
      if ((IsStage0ConstantReloadSrc(pss->SetSrc()) && !is_fp_const_pool_load &&
           !is_non_zero_const_mask_or_shift) ||
          is_bitfield_rmw_step) {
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
    if (p_is_lui_ori_second || p_is_bitfield_ior_second) {
      bool matched_pair_head = false;
      for (size_t rev_q = p; rev_q > 0; --rev_q) {
        const size_t q = rev_q - 1;
        if (ctx.esums[q].is_call || IsAnyControlTransferPattern(steps[q].pn->pattern) ||
            HasStage0LibcallOrRetvalNote(steps[q])) {
          break;
        }
        if ((ctx.esums[q].defs & hr_m) != 0) {
          const RtlExpr* qss = ExtractStage0SingleSet(steps[q].pn->pattern);
          if (!steps[q].in_slot && qss != nullptr && qss->SetDest().IsHardReg() &&
              qss->SetDest().RegNo() == hr && qss->SetDest().mode == read_reg_expr.mode &&
              !qss->SetDest().flags.volatil && !qss->SetDest().flags.integrated) {
            if (p_is_lui_ori_second && qss->SetSrc().IsConstInt() &&
                (qss->SetSrc().int_val & 0xffff) == 0 && (ctx.esums[q].uses & hr_m) == 0) {
              matched_pair_head = true;
            } else if (p_is_bitfield_ior_second && qss->SetSrc().op == RtlOp::kAnd) {
              matched_pair_head = true;
            }
          }
          break;
        }
      }
      if (matched_pair_head) return p;
    }
    return ns;
  }
  return ns;
}

bool VerifyStage0LocalScratchForwardKill(const Stage0RmwCtx& ctx, size_t s, int hr, RegMask hr_m,
                                         bool is_callee_saved_hr, bool is_call_delay_slot) {
  const auto& steps = ctx.blk_parsed->steps;
  const size_t ns = steps.size();
  const size_t nb = ctx.cfg.rpo_blocks.size();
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
  for (size_t k = s + 1; k < ns; ++k) {
    const HardRegElemSummary& kes = ctx.esums[k];
    const RtlExpr& kpat = steps[k].pn->pattern;
    if (HasStage0LibcallOrRetvalNote(steps[k])) return false;
    if (kes.is_call) {
      if (is_callee_saved_hr && ((kes.uses | kes.defs) & hr_m) == 0) continue;
      return false;
    }
    if ((kes.uses & hr_m) != 0) {
      if (has_pinned_read_of_mask(has_pinned_read_of_mask, kpat, false)) {
        if (is_reorg_bypassed_return_use(k)) continue;
        return false;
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
          HasRegNote(steps[k].pn->reg_notes, RtlMachineMode::kRegDead, hr);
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
  if (!VerifyStage0LocalScratchForwardKill(ctx, s, hr, hr_m, is_callee_saved_hr,
                                           is_call_delay_slot)) {
    return false;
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
  for (size_t k = s + 1; k < ns; ++k) {
    if ((ctx.esums[k].defs & hr_m) != 0 ||
        (ctx.esums[k].is_call && (ctx.esums[k].uses & hr_m) != 0)) {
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
          if (((ctx.esums[p].uses & hr_m) == 0 ||
               HasRegNote(steps[p].pn->reg_notes, RtlMachineMode::kRegDead, hr)) &&
              ppat.IsSet()) {
            if (!ctx.IsSpillOrCsLoadExpr(pss->SetSrc()) &&
                !ctx.IsSpillOutputReloadBeforeStep(p, s, hr, read_reg_expr.mode)) {
              def_s = p;
              valid_def = true;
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
  const RtlExpr& def_rhs = steps[def_s].pn->pattern.SetSrc();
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
  if (direct_non_mem_read && in_place_rmw_steps == 0 &&
      (is_const_init || is_lui_ori_const_init || is_high_lo_init || is_and_ior_init)) {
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
      const RtlExpr* pss = ExtractStage0SingleSet(ppat);
      if (!ctx.esums[p].is_call && pss != nullptr && pss->SetDest().IsHardReg() &&
          pss->SetDest().RegNo() == hr && pss->SetDest().mode == req_mode &&
          pss->SetDest().raw_mode == req_raw_mode && !pss->SetDest().flags.volatil &&
          !pss->SetDest().flags.integrated && !ctx.IsSpillOrCsLoadExpr(pss->SetSrc()) &&
          (!pss->SetSrc().IsConstInt() || chain_reads_external)) {
        if ((ctx.esums[p].uses & req_m) == 0 ||
            HasRegNote(steps[p].pn->reg_notes, RtlMachineMode::kRegDead, hr)) {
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
      if ((ctx.esums[p].defs & arg_m) != 0 || HasStage0LibcallOrRetvalNote(steps[p])) return false;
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
    if (HasValidStage0PreStepInWeb(ctx, s, hr, read_reg_expr.mode, read_m,
                                   /*allow_pure_entry_abi_arg=*/false) &&
        (read_reg_expr.mode != dst.mode ||
         CheckStage0LocalOutTail(ctx, succ_owner, 0, hr, dst.mode, dst.flags, hr_m,
                                 is_callee_saved_hr, /*join_slot_pat=*/nullptr))) {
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

bool TryHandleStage0ModeChangeOrEntryOrCaseDRmw(const Stage0RmwCtx& ctx, size_t s, int hr,
                                                const RtlExpr& pat, const RtlExpr& dst,
                                                const RtlExpr& rhs, const RtlExpr& read_reg_expr,
                                                RegMask hr_m, RegMask read_m,
                                                bool direct_non_mem_read, bool is_callee_saved_hr,
                                                bool is_abi_arg_hr, bool has_seq_head,
                                                bool slot_in_struct, bool* out_is_pure_entry_arg) {
  const auto& steps = ctx.blk_parsed->steps;
  const size_t ns = steps.size();
  const size_t nb = ctx.cfg.rpo_blocks.size();
  auto check_pure_entry = [&](RegMask arg_m, std::vector<bool>* out_any_unmod_out) {
    if (!is_abi_arg_hr) return false;
    for (size_t p = 0; p < s; ++p) {
      if ((ctx.esums[p].defs & arg_m) != 0 || HasStage0LibcallOrRetvalNote(steps[p])) return false;
    }
    std::vector<bool> any_unmod_in;
    std::vector<bool> all_unmod_in;
    ComputeStage0EntryAbiArgUnmodifiedReach(ctx.cfg, ctx.df, ctx.all_bp, ctx.block_preds, arg_m,
                                            &any_unmod_in, out_any_unmod_out, &all_unmod_in);
    return ctx.b < nb && all_unmod_in[ctx.b];
  };

  if (direct_non_mem_read && read_reg_expr.mode != dst.mode) {
    const size_t after_s = has_seq_head ? (s + 2) : (s + 1);
    const size_t live_check_s = has_seq_head ? (s + 1) : s;
    if ((ctx.live_after_step[live_check_s] & (read_m & ~hr_m)) != 0) return true;
    bool is_cross_class_reload = false;
    bool saw_call_between = false;
    for (size_t rev = s; rev > 0; --rev) {
      const size_t p = rev - 1;
      if (ctx.esums[p].is_call) saw_call_between = true;
      if ((ctx.esums[p].defs & read_m) != 0) {
        const RtlExpr* pss = ExtractStage0SingleSet(steps[p].pn->pattern);
        if (!saw_call_between && !is_callee_saved_hr && pss != nullptr &&
            pss->SetDest().IsHardReg() && pss->SetDest().RegNo() == hr &&
            pss->SetSrc().IsHardReg() && !pss->SetSrc().IsArgPointerReg() &&
            ((hr < 32) != (pss->SetSrc().RegNo() < 32))) {
          is_cross_class_reload = true;
        }
        break;
      }
      if ((ctx.esums[p].uses & read_m) != 0) break;
    }
    if (!is_cross_class_reload) {
      if (HasValidStage0PreStepInWeb(ctx, s, hr, read_reg_expr.mode, read_m,
                                     /*allow_pure_entry_abi_arg=*/false)) {
        ctx.AttachDeadNote(s, hr, read_reg_expr);
        return true;
      }
      std::vector<bool> any_unmod_out;
      if (check_pure_entry(read_m, &any_unmod_out) &&
          (IsStage0UnpinnedOutWebFromStep(ctx, ctx.b, after_s, hr, dst.mode, hr_m,
                                          /*require_global=*/false, &any_unmod_out) ||
           CheckStage0LocalOutTail(ctx, ctx.b, after_s, hr, dst.mode, dst.flags, hr_m,
                                   is_callee_saved_hr, /*join_slot_pat=*/nullptr))) {
        ctx.AttachDeadNote(s, hr, read_reg_expr);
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
    for (size_t p = 0; p < s; ++p) {
      if ((ctx.esums[p].defs & hr_m) != 0 ||
          (ctx.esums[p].is_call && (ctx.esums[p].uses & hr_m) != 0) ||
          IsAnyControlTransferPattern(steps[p].pn->pattern) ||
          HasStage0LibcallOrRetvalNote(steps[p])) {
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
    bool all_narrow_loads = false;
    if (!prior_write_or_bad &&
        HasStage0UnpinnedGlobalInWeb(ctx, ctx.b, hr, read_reg_expr.mode, hr_m, &all_narrow_loads)) {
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
      if (narrow_widen_rmw || fallthrough_local_tail ||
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

void AttachStage0SplitLocalToGlobalRmwRegDeadNotes(
    const RtlControlFlowGraph& cfg, const HardRegDataflowResult& df,
    const CompilationProfile& profile, size_t b, const std::vector<Stage0BlockParsed>& all_bp,
    const std::vector<HardRegElemSummary>& esums, const std::vector<HardRegMask>& live_after_step,
    const absl::btree_set<int64_t>& caller_save_offsets,
    const absl::btree_set<int64_t>& proven_spill_offsets, Stage0BlockParsed* blk_parsed) {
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
  bool any_case_c_attached = false;

  const RtlMachineMode ptr_mode = df.gp64 ? RtlMachineMode::kDi : RtlMachineMode::kSi;
  for (size_t s = 0; s < ns; ++s) {
    const RtlExpr& pat = steps[s].pn->pattern;
    if (esums[s].is_call || IsAnyControlTransferPattern(pat) ||
        HasStage0LibcallOrRetvalNote(steps[s])) {
      continue;
    }
    const RtlExpr* single_set = ExtractStage0SingleSet(pat);
    if (single_set == nullptr) continue;
    const RtlExpr& dst = single_set->SetDest();
    const RtlExpr& rhs = single_set->SetSrc();
    if (dst.op == RtlOp::kSubreg && dst.int_val == 0 && dst.children.size() == 1 &&
        dst.children[0].IsHardReg() && dst.children[0].mode == RtlMachineMode::kDi &&
        rhs.op == RtlOp::kAshiftrt && rhs.children.size() == 2 && rhs.children[0].IsHardReg() &&
        rhs.children[0].mode == RtlMachineMode::kSi &&
        rhs.children[0].RegNo() == dst.children[0].RegNo() &&
        HasRegNote(steps[s].pn->reg_notes, RtlMachineMode::kRegNoConflict,
                   dst.children[0].RegNo())) {
      const int sr = dst.children[0].RegNo();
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
    if (!dst.IsHardReg() || dst.flags.volatil || rhs.IsReg()) continue;
    const int hr = dst.RegNo();
    if (hr < 2 || hr > 63 || hr == 28 || hr == 29 || hr == 31 ||
        (cfg.sideband.frame_pointer_needed && hr == 30)) {
      continue;
    }
    const bool is_callee_saved_hr = (hr >= 16 && hr <= 23) || hr == 30 || (hr >= 52 && hr <= 63);
    const int dst_nregs = MipsHardRegNregs(hr, dst.mode, df.gp64, df.fp64);
    const RegMask hr_m = HardRegBitMask(hr, dst.mode, df.gp64, df.fp64);

    if (!dst.flags.integrated && dst_nregs == 2 && rhs.op == RtlOp::kMem && dst.mode != ptr_mode &&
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
    bool mem_addr_read = false;
    RtlExpr read_reg_expr;
    auto check_rhs = [&](const auto& self, const RtlExpr& e, bool in_mem, bool in_subreg) -> void {
      if (e.op == RtlOp::kMem) {
        for (const RtlExpr& ch : e.children) self(self, ch, /*in_mem=*/true, /*in_subreg=*/false);
        return;
      }
      if (e.op == RtlOp::kSubreg) {
        for (const RtlExpr& ch : e.children) self(self, ch, in_mem, /*in_subreg=*/true);
        return;
      }
      if (!in_mem && e.IsHardReg() && e.RegNo() == hr && !e.flags.volatil && !e.flags.integrated &&
          ((e.mode == dst.mode && e.raw_mode == dst.raw_mode) ||
           (!in_subreg && e.mode != dst.mode))) {
        if (!direct_non_mem_read) read_reg_expr = e;
        direct_non_mem_read = true;
        return;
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
    const RegMask read_m = HardRegBitMask(hr, read_reg_expr.mode, df.gp64, df.fp64);
    const RegMask mask_union = hr_m | read_m;
    if (!HasStage0OnlyUnpinnedReadsOfMask(rhs, df, hr, read_reg_expr.mode, mask_union)) continue;

    const bool is_abi_arg_hr =
        (hr >= 4 && hr <= (df.gp64 ? 11 : 7)) || (hr >= 44 && hr <= (df.gp64 ? 51 : 47));
    const bool has_seq_head =
        steps[s].in_slot && s + 1 < ns && steps[s + 1].insn_idx == steps[s].insn_idx;
    const bool slot_in_struct =
        steps[s].in_slot && blk_parsed->seq_slot_wraps[steps[s].insn_idx].flags.in_struct;

    if (TryHandleStage0DelaySlotOrCallArgRmw(ctx, s, hr, dst, read_reg_expr, hr_m, read_m,
                                             direct_non_mem_read, mem_addr_read, is_callee_saved_hr,
                                             is_abi_arg_hr, has_seq_head, slot_in_struct)) {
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
    if (dst.flags.integrated) {
      TryHandleStage0CaseAReturnRmw(ctx, s, hr, pat, rhs, read_reg_expr, hr_m, read_m,
                                    direct_non_mem_read, mem_addr_read, has_seq_head,
                                    slot_in_struct);
      continue;
    }
    bool is_pure_entry_arg = false;
    if (TryHandleStage0ModeChangeOrEntryOrCaseDRmw(
            ctx, s, hr, pat, dst, rhs, read_reg_expr, hr_m, read_m, direct_non_mem_read,
            is_callee_saved_hr, is_abi_arg_hr, has_seq_head, slot_in_struct, &is_pure_entry_arg)) {
      continue;
    }
    if (TryAttachStage0LoadOrLocalScratchDeadNote(ctx, s, hr, dst, rhs, read_reg_expr, hr_m,
                                                  direct_non_mem_read, mem_addr_read,
                                                  is_callee_saved_hr, is_pure_entry_arg)) {
      continue;
    }
    if (TryAttachStage0CaseCDeadNote(ctx, s, hr, dst, rhs, read_reg_expr, hr_m, direct_non_mem_read,
                                     is_callee_saved_hr)) {
      any_case_c_attached = true;
    } else if (direct_non_mem_read) {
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
  if (any_case_c_attached && !deferred_local_cands.empty()) {
    for (const DeferredLocalCand& cand : deferred_local_cands) {
      if (HasRegNote(steps[cand.s].pn->reg_notes, RtlMachineMode::kRegDead, cand.hr)) continue;
      TryAttachStage0LoadOrLocalScratchDeadNote(ctx, cand.s, cand.hr, *cand.dst, *cand.rhs,
                                                cand.read_reg_expr, cand.hr_m,
                                                cand.direct_non_mem_read, cand.mem_addr_read,
                                                cand.is_callee_saved_hr, cand.is_pure_entry_arg);
    }
  }
}

}  // namespace rom_nom_nom::lifter::sched_model::stage0_internal
