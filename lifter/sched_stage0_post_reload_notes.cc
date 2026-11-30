#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "core/compiler_flags.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/hard_reg_dataflow.h"
#include "lifter/mips_reg_alloc_common.h"
#include "lifter/post_reload_noop_move_model.h"
#include "lifter/rtl_cfg_utils.h"
#include "lifter/sched_model.h"
#include "lifter/sched_stage0_attribution.h"
#include "lifter/sched_stage0_post_reload_internal.h"
#include "lifter/stack_frame_slot_classifier.h"

namespace rom_nom_nom::lifter::sched_model {
namespace stage0_internal {

namespace {

using RegMask = HardRegMask;

bool IsSingleSetMdProducer(const RtlExpr& p0, int* out_md_r) {
  if (p0.op != RtlOp::kParallel || p0.children.size() != 3 || !p0.children[0].IsSet() ||
      p0.children[1].op != RtlOp::kClobber || p0.children[2].op != RtlOp::kClobber ||
      !p0.children[0].SetDest().IsReg() || p0.children[0].SetDest().mode != RtlMachineMode::kSi) {
    return false;
  }
  const int md_r = p0.children[0].SetDest().RegNo();
  const RtlOp op0 = p0.children[0].SetSrc().op;
  if ((md_r != 64 || op0 != RtlOp::kTruncate) && (md_r != 65 || op0 != RtlOp::kMult)) {
    return false;
  }
  *out_md_r = md_r;
  return true;
}

void NormalizeStage0MdOutputReloadNotes(const RtlControlFlowGraph& cfg,
                                        const HardRegDataflowResult& df, bool is_optimized,
                                        size_t b, const std::vector<HardRegElemSummary>& esums,
                                        const std::vector<RegMask>& live_after_step,
                                        const absl::btree_set<int>& block_use_regs,
                                        std::vector<Stage0BlockParsed>* bp_ptr) {
  auto& bp = *bp_ptr;
  const size_t nb = cfg.rpo_blocks.size();
  auto& steps = bp[b].steps;
  const size_t ns = steps.size();

  struct Stage0MdNotePromo {
    size_t use_s = 0;
    int gpr_r = -1;
    int md_r = -1;
  };
  std::vector<Stage0MdNotePromo> md_note_promos;
  absl::btree_set<size_t> covered_md_steps;

  // `reload1.c:6397-6423` (`emit_reload_insns`) emits `mflo`/`mfhi` output
  // reloads without `REG_DEAD` (MIPS does not define `PRESERVE_DEATH_INFO_REGNO_P`).
  // When `reorg.c:3258-3620` hoists `mult`/`highpart` across a `CODE_LABEL` into
  // every predecessor of `b`, `b` begins with the reload move itself; strip the
  // dataflow-synthesized `REG_DEAD` on `md_r`.
  for (size_t s = 0; s < ns; ++s) {
    const RtlExpr& pk = steps[s].pn->pattern;
    if (pk.op == RtlOp::kNote || pk.op == RtlOp::kUse || pk.op == RtlOp::kClobber) {
      continue;
    }
    if (!steps[s].in_slot && pk.IsSet() && pk.SetDest().IsReg() &&
        pk.SetDest().mode == RtlMachineMode::kSi && pk.SetSrc().IsReg() &&
        pk.SetSrc().mode == RtlMachineMode::kSi &&
        (pk.SetSrc().RegNo() == 64 || pk.SetSrc().RegNo() == 65) && pk.SetDest().RegNo() >= 2 &&
        pk.SetDest().RegNo() <= 25 &&
        (live_after_step[s] & (RegMask{1} << pk.SetSrc().RegNo())) == 0) {
      const int md_r = pk.SetSrc().RegNo();
      bool saw_pred = false;
      bool all_preds_end_with_md_prod = true;
      for (size_t p = 0; p < nb && all_preds_end_with_md_prod; ++p) {
        bool p_reaches_b = false;
        ForEachStage0CfgSucc(cfg.rpo_blocks[p], nb, [&](size_t succ) {
          if (succ == b) p_reaches_b = true;
        });
        if (!p_reaches_b) continue;
        saw_pred = true;
        bool pred_matched = false;
        const Stage0BlockParsed& pbp = bp[p];
        for (size_t pi = pbp.tops.size(); pi > 0; --pi) {
          const size_t idx = pi - 1;
          if (pbp.is_seq[idx]) {
            if (pbp.seq_head_wraps[idx].op == RtlOp::kJumpInsn) {
              int prod_r = -1;
              pred_matched =
                  IsSingleSetMdProducer(pbp.seq_slots[idx].pattern, &prod_r) && prod_r == md_r;
            }
            break;
          }
          const RtlExpr& ppat = pbp.tops[idx].pattern;
          if (ppat.op == RtlOp::kNote || ppat.op == RtlOp::kUse || ppat.op == RtlOp::kClobber ||
              ppat.op == RtlOp::kBarrier || IsAnyControlTransferPattern(ppat)) {
            continue;
          }
          int prod_r = -1;
          pred_matched = IsSingleSetMdProducer(ppat, &prod_r) && prod_r == md_r;
          break;
        }
        if (!pred_matched) {
          all_preds_end_with_md_prod = false;
        }
      }
      if (saw_pred && all_preds_end_with_md_prod) {
        StripStage0RegDeadOnStep(&bp[b], &steps[s], md_r);
      }
    }
    break;
  }

  for (size_t s = 0; s + 1 < ns; ++s) {
    const RtlExpr& p0 = steps[s].pn->pattern;
    if (!df.gp64 && p0.op == RtlOp::kParallel && p0.children.size() == 2 &&
        p0.children[0].IsSet() && p0.children[1].op == RtlOp::kClobber &&
        p0.children[0].SetDest().IsReg() && p0.children[0].SetDest().mode == RtlMachineMode::kDi &&
        p0.children[0].SetDest().RegNo() == 64 && p0.children[0].SetSrc().op == RtlOp::kMult) {
      const RegMask md_pair = (RegMask{1} << 64) | (RegMask{1} << 65);
      size_t mv_s = ns;
      for (size_t k = s + 1; k < ns; ++k) {
        const RtlExpr& pk = steps[k].pn->pattern;
        if (pk.IsSet() && pk.SetDest().IsReg() && pk.SetDest().mode == RtlMachineMode::kDi &&
            pk.SetSrc().IsReg() && pk.SetSrc().mode == RtlMachineMode::kDi &&
            pk.SetSrc().RegNo() == 64 && pk.SetDest().RegNo() >= 2 && pk.SetDest().RegNo() <= 24) {
          mv_s = k;
          break;
        }
        if (esums[k].is_call || IsAnyControlTransferPattern(pk) ||
            ((esums[k].uses | esums[k].defs) & md_pair) != 0) {
          break;
        }
      }
      if (mv_s < ns && (live_after_step[mv_s] & md_pair) == 0) {
        StripStage0RegDeadOnStep(&bp[b], &steps[mv_s], 64);
        const int dst_r = steps[mv_s].pn->pattern.SetDest().RegNo();
        const RegMask dst_m = HardRegBitMask(dst_r, RtlMachineMode::kDi, df.gp64, df.fp64);
        int64_t sp_off = 0, sp_sz = 0;
        if (mv_s + 2 < ns && steps[mv_s + 1].pn->pattern.IsSet() &&
            steps[mv_s + 1].pn->pattern.SetSrc().IsReg() &&
            steps[mv_s + 1].pn->pattern.SetSrc().mode == RtlMachineMode::kDi &&
            steps[mv_s + 1].pn->pattern.SetSrc().RegNo() == dst_r &&
            ExtractStage0SpMem(steps[mv_s + 1].pn->pattern.SetDest(), &sp_off, &sp_sz) &&
            sp_sz == 8 && (esums[mv_s + 2].uses & dst_m) != 0 &&
            (live_after_step[mv_s + 2] & dst_m) == 0) {
          bool slot_ever_read = false;
          for (size_t qb = 0; qb < nb && !slot_ever_read; ++qb) {
            for (const Stage0StepRef& qst : bp[qb].steps) {
              if (Stage0ExprHasCallOp(qst.pn->pattern) &&
                  sp_off < cfg.sideband.outgoing_args_size) {
                slot_ever_read = true;
                break;
              }
              qst.pn->pattern.Visit([&](const RtlExpr& n) {
                int64_t qoff = 0, qsz = 0;
                if (n.op == RtlOp::kMem &&
                    (!qst.pn->pattern.IsSet() || &qst.pn->pattern.SetDest() != &n) &&
                    ExtractStage0SpMem(n, &qoff, &qsz) && qoff < sp_off + 8 &&
                    sp_off < qoff + qsz) {
                  slot_ever_read = true;
                }
              });
              if (slot_ever_read) break;
            }
          }
          if (!slot_ever_read) {
            StripStage0RegDeadOnStep(&bp[b], &steps[mv_s + 1], dst_r);
            for (RtlRegNote& n : steps[mv_s + 2].pn->reg_notes) {
              if (n.kind == RtlMachineMode::kRegDead && n.datum.IsReg() &&
                  n.datum.RegNo() == dst_r) {
                n.datum = steps[mv_s + 1].pn->pattern.SetDest();
                bp[b].dirty[steps[mv_s + 2].insn_idx] = true;
                break;
              }
            }
          }
        }
      }
      continue;
    }
    int md_r = -1;
    if (!IsSingleSetMdProducer(p0, &md_r)) continue;
    size_t mv_s = ns;
    for (size_t k = s + 1; k < ns; ++k) {
      const RtlExpr& pk = steps[k].pn->pattern;
      if (pk.IsSet() && pk.SetDest().IsReg() && pk.SetDest().mode == RtlMachineMode::kSi &&
          pk.SetSrc().IsReg() && pk.SetSrc().mode == RtlMachineMode::kSi &&
          pk.SetSrc().RegNo() == md_r && pk.SetDest().RegNo() >= 2 && pk.SetDest().RegNo() <= 25) {
        mv_s = k;
        break;
      }
      if (esums[k].is_call || IsAnyControlTransferPattern(pk) ||
          ((esums[k].uses | esums[k].defs) & (RegMask{1} << md_r)) != 0) {
        break;
      }
    }
    if (mv_s >= ns || (live_after_step[mv_s] & (RegMask{1} << md_r)) != 0) continue;
    StripStage0RegDeadOnStep(&bp[b], &steps[mv_s], md_r);
    const RtlExpr& gpr_dst = steps[mv_s].pn->pattern.SetDest();
    const int gpr_r = gpr_dst.RegNo();
    bool reaches_block_use = false;
    const bool overwritten_in_epilogue_delay =
        b < df.uses_epilogue_delay_at_exit.size() && df.uses_epilogue_delay_at_exit[b] &&
        (df.epilogue_delay.defs & (RegMask{1} << gpr_r)) != 0;
    if (!gpr_dst.flags.integrated && !overwritten_in_epilogue_delay &&
        block_use_regs.contains(gpr_r)) {
      for (size_t k = mv_s + 1; k < ns; ++k) {
        const RtlExpr& pk = steps[k].pn->pattern;
        if (pk.op == RtlOp::kUse && !pk.children.empty() && pk.children[0].IsReg() &&
            pk.children[0].RegNo() == gpr_r) {
          reaches_block_use = true;
          break;
        }
        if (esums[k].is_call || (esums[k].defs & (RegMask{1} << gpr_r)) != 0) break;
      }
    }
    if (gpr_dst.flags.integrated || reaches_block_use) continue;
    size_t use_s = ns;
    for (size_t k = mv_s + 1; k < ns; ++k) {
      if ((esums[k].uses & (RegMask{1} << gpr_r)) != 0) {
        use_s = k;
        break;
      }
      if (esums[k].is_call || IsAnyControlTransferPattern(steps[k].pn->pattern) ||
          ((esums[k].defs | esums[k].uses) &
           ((RegMask{1} << gpr_r) | (RegMask{1} << 64) | (RegMask{1} << 65))) != 0) {
        break;
      }
    }
    if (use_s < ns && !steps[use_s].in_slot &&
        (live_after_step[use_s] & (RegMask{1} << gpr_r)) == 0 &&
        (live_after_step[use_s] & (RegMask{1} << md_r)) == 0) {
      const RtlExpr& up = steps[use_s].pn->pattern;
      if (up.IsSet() && !esums[use_s].is_call && !IsAnyControlTransferPattern(up)) {
        const RtlOp uop = up.SetSrc().op;
        const bool non_fp =
            up.SetDest().mode != RtlMachineMode::kSf && up.SetDest().mode != RtlMachineMode::kDf &&
            up.SetSrc().mode != RtlMachineMode::kSf && up.SetSrc().mode != RtlMachineMode::kDf;
        const bool elig =
            (uop == RtlOp::kFloat && up.SetDest().IsReg()) ||
            (uop == RtlOp::kReg && non_fp && up.SetDest().op == RtlOp::kMem) ||
            (non_fp && uop != RtlOp::kReg && uop != RtlOp::kMem && uop != RtlOp::kDiv &&
             uop != RtlOp::kUdiv && uop != RtlOp::kMod && uop != RtlOp::kUmod &&
             uop != RtlOp::kMult && uop != RtlOp::kFloat && uop != RtlOp::kUnsignedFloat);
        if (elig) {
          covered_md_steps.insert(s);
          covered_md_steps.insert(mv_s);
          md_note_promos.push_back(Stage0MdNotePromo{.use_s = use_s, .gpr_r = gpr_r, .md_r = md_r});
        }
      }
    }
  }
  if (!md_note_promos.empty()) {
    bool other_md = false;
    if (is_optimized) {
      const RegMask md_pair = (RegMask{1} << 64) | (RegMask{1} << 65);
      for (size_t m = 0; m < ns; ++m) {
        if (!covered_md_steps.contains(m) && !esums[m].is_call &&
            ((esums[m].uses | esums[m].defs) & md_pair) != 0) {
          other_md = true;
          break;
        }
      }
    }
    if (!other_md) {
      for (const Stage0MdNotePromo& pr : md_note_promos) {
        auto& u_notes = steps[pr.use_s].pn->reg_notes;
        const bool is_mem_store = steps[pr.use_s].pn->pattern.IsSet() &&
                                  steps[pr.use_s].pn->pattern.SetDest().op == RtlOp::kMem &&
                                  steps[pr.use_s].pn->pattern.SetSrc().op == RtlOp::kReg;
        for (size_t ni = 0; ni < u_notes.size(); ++ni) {
          if (u_notes[ni].kind == RtlMachineMode::kRegDead && u_notes[ni].datum.IsReg() &&
              u_notes[ni].datum.RegNo() == pr.gpr_r) {
            if (is_mem_store) {
              RtlRegNote moved = std::move(u_notes[ni]);
              moved.datum = MakeGccHardReg(RtlMachineMode::kSi, pr.md_r);
              u_notes.erase(u_notes.begin() + static_cast<ptrdiff_t>(ni));
              u_notes.push_back(std::move(moved));
            } else {
              u_notes[ni].datum = MakeGccHardReg(RtlMachineMode::kSi, pr.md_r);
            }
            bp[b].dirty[steps[pr.use_s].insn_idx] = true;
            break;
          }
        }
      }
    }
  }
}

void NormalizeStage0FprInputReloadNotes(const RtlControlFlowGraph& cfg,
                                        const HardRegDataflowResult& df, size_t b,
                                        const std::vector<HardRegElemSummary>& esums,
                                        const std::vector<RegMask>& live_after_step,
                                        std::vector<Stage0BlockParsed>* bp_ptr,
                                        RegMask* out_proven_fp_spill_regs) {
  auto& bp = *bp_ptr;
  auto& steps = bp[b].steps;
  const size_t ns = steps.size();
  std::vector<std::vector<std::pair<int, int>>> fp_replaced_gpr_ords(ns);
  for (size_t s = 0; s + 1 < ns; ++s) {
    const RtlExpr& pin = steps[s].pn->pattern;
    if (!pin.IsSet() || !pin.SetDest().IsReg() || pin.SetDest().flags.integrated ||
        (pin.SetDest().mode != RtlMachineMode::kSf && pin.SetDest().mode != RtlMachineMode::kDf) ||
        pin.SetDest().RegNo() < 32 || pin.SetDest().RegNo() >= 64 || !pin.SetSrc().IsReg() ||
        pin.SetSrc().mode != pin.SetDest().mode || pin.SetSrc().RegNo() < 2 ||
        pin.SetSrc().RegNo() >= 32) {
      continue;
    }
    const int fpr_r = pin.SetDest().RegNo();
    const int gpr_r = pin.SetSrc().RegNo();
    const RegMask fpr_m = HardRegBitMask(fpr_r, pin.SetDest().mode, df.gp64, df.fp64);
    const RegMask gpr_m = HardRegBitMask(gpr_r, pin.SetSrc().mode, df.gp64, df.fp64);
    size_t fp_s = ns;
    bool gpr_touched = false;
    for (size_t k = s + 1; k < ns; ++k) {
      if ((esums[k].uses & fpr_m) != 0) {
        fp_s = k;
        break;
      }
      if (esums[k].is_call || IsAnyControlTransferPattern(steps[k].pn->pattern) ||
          (esums[k].defs & fpr_m) != 0) {
        break;
      }
      if (((esums[k].uses | esums[k].defs) & gpr_m) != 0) gpr_touched = true;
    }
    if (fp_s >= ns) continue;
    const RtlExpr& pfp = steps[fp_s].pn->pattern;
    bool is_reload_other_out = false;
    int reload_out_dg = -1;
    if ((live_after_step[fp_s] & fpr_m) != 0) {
      if (!steps[fp_s].in_slot && pfp.IsSet() && pfp.SetDest().IsReg() &&
          !pfp.SetDest().flags.integrated && pfp.SetDest().RegNo() == fpr_r &&
          pfp.SetDest().mode == pin.SetDest().mode) {
        const RtlOp rop = pfp.SetSrc().op;
        if (rop != RtlOp::kReg && rop != RtlOp::kMem && rop != RtlOp::kConstDouble &&
            rop != RtlOp::kCall && rop != RtlOp::kSubreg) {
          for (size_t k = fp_s + 1; k < ns; ++k) {
            if ((esums[k].uses & fpr_m) != 0) {
              const RtlExpr& pout = steps[k].pn->pattern;
              const int dg = pout.IsSet() && pout.SetDest().IsReg() ? pout.SetDest().RegNo() : -1;
              const bool valid_dg =
                  (dg >= 2 && dg <= 25) || (dg == 30 && !cfg.sideband.frame_pointer_needed);
              if ((live_after_step[k] & fpr_m) == 0 && pout.IsSet() && pout.SetDest().IsReg() &&
                  !pout.SetDest().flags.integrated && valid_dg &&
                  pout.SetDest().mode == pin.SetDest().mode && pout.SetSrc().IsReg() &&
                  pout.SetSrc().RegNo() == fpr_r) {
                const RegMask dg_m = HardRegBitMask(dg, pout.SetDest().mode, df.gp64, df.fp64);
                bool dg_touched = false;
                for (size_t m = fp_s + 1; m < k; ++m) {
                  if (((esums[m].uses | esums[m].defs) & dg_m) != 0) {
                    dg_touched = true;
                    break;
                  }
                }
                if (!dg_touched) {
                  is_reload_other_out = true;
                  reload_out_dg = dg;
                }
              }
              break;
            }
            if (esums[k].is_call || IsAnyControlTransferPattern(steps[k].pn->pattern) ||
                (esums[k].defs & fpr_m) != 0) {
              break;
            }
          }
        }
      }
      if (!is_reload_other_out) {
        // `reload1.c:5186-5258` (`choose_reload_regs` inheritance): cross-bank
        // GPR->FPR input reload inherited across multiple pure FP consumers.
        auto is_pure_fp_consumer = [&](size_t idx) {
          const RtlExpr& pat = steps[idx].pn->pattern;
          return !esums[idx].is_call && !IsAnyControlTransferPattern(pat) &&
                 pat.op != RtlOp::kUse && pat.op != RtlOp::kClobber &&
                 (!pat.IsSet() || (!pat.SetSrc().IsReg() && pat.SetSrc().op != RtlOp::kMem));
        };
        size_t last_fp_s = ns;
        const bool gpr_is_callee_saved = (gpr_r >= 16 && gpr_r <= 23) || gpr_r == 30;
        if (gpr_is_callee_saved && is_pure_fp_consumer(fp_s) && (esums[fp_s].defs & fpr_m) == 0) {
          bool gpr_touched_ext = gpr_touched;
          for (size_t k = fp_s + 1; k < ns; ++k) {
            if (esums[k].is_call || IsAnyControlTransferPattern(steps[k].pn->pattern)) break;
            if ((esums[k].uses & fpr_m) != 0) {
              if (!is_pure_fp_consumer(k) || (esums[k].defs & fpr_m) != 0) break;
              if ((live_after_step[k] & fpr_m) == 0) {
                last_fp_s = k;
                gpr_touched = gpr_touched_ext;
                break;
              }
            }
            if ((esums[k].defs & fpr_m) != 0) break;
            if (((esums[k].uses | esums[k].defs) & gpr_m) != 0) gpr_touched_ext = true;
          }
        }
        if (last_fp_s >= ns) continue;
        fp_s = last_fp_s;
      }
    }
    const RtlExpr& final_pfp = steps[fp_s].pn->pattern;
    if (esums[fp_s].is_call || IsAnyControlTransferPattern(final_pfp) ||
        final_pfp.op == RtlOp::kUse || final_pfp.op == RtlOp::kClobber ||
        (final_pfp.IsSet() &&
         (final_pfp.SetSrc().IsReg() || final_pfp.SetSrc().op == RtlOp::kMem))) {
      continue;
    }
    if (out_proven_fp_spill_regs != nullptr && ((gpr_r >= 16 && gpr_r <= 23) || gpr_r == 30)) {
      *out_proven_fp_spill_regs |= fpr_m;
    }
    if (steps[fp_s].in_slot) {
      const bool moved_gpr_dead = !gpr_touched && (esums[fp_s].defs & gpr_m) == 0 &&
                                  StripStage0RegDeadOnStep(&bp[b], &steps[s], gpr_r);
      if (moved_gpr_dead) {
        if (CountConstZeroRegDeadNotes(steps[fp_s].pn->reg_notes) == 0) {
          steps[fp_s].pn->reg_notes.push_back(RtlRegNote{
              .kind = RtlMachineMode::kRegDead,
              .list_op = RtlOp::kExprList,
              .datum = RtlExpr::MakeConstInt(0),
          });
          bp[b].dirty[steps[fp_s].insn_idx] = true;
        }
      } else {
        StripStage0RegDeadOnStep(&bp[b], &steps[fp_s], fpr_r);
      }
      continue;
    }
    StripStage0RegDeadOnStep(&bp[b], &steps[fp_s], fpr_r);
    // `flow.c:2506-2513` (`mark_used_regs`): in-place RMW on `gpr_r` carries no
    // `(REG_DEAD gpr_r)`.
    if (!gpr_touched && (esums[fp_s].defs & gpr_m) == 0 &&
        StripStage0RegDeadOnStep(&bp[b], &steps[s], gpr_r) &&
        (!is_reload_other_out || reload_out_dg != gpr_r)) {
      if (!HasRegNote(steps[fp_s].pn->reg_notes, RtlMachineMode::kRegDead, gpr_r)) {
        auto first_read_order = [](const RtlExpr& root, int target_reg) -> int {
          int ord = 0;
          int found = 1000000;
          auto walk = [&](auto& self, const RtlExpr& e, bool in_dst) -> void {
            if (found < 1000000 || e.op == RtlOp::kClobber) return;
            if (e.IsSet()) {
              if (e.SetDest().IsMem()) self(self, e.SetDest(), false);
              self(self, e.SetSrc(), false);
              return;
            }
            if (!in_dst && e.IsReg()) {
              if (e.RegNo() == target_reg) {
                found = ord;
                return;
              }
              ++ord;
              return;
            }
            for (const RtlExpr& ch : e.children) self(self, ch, in_dst);
          };
          walk(walk, root, false);
          return found;
        };
        const int fpr_ord = first_read_order(final_pfp, fpr_r);
        auto effective_read_order = [&](int regno) -> int {
          for (const auto& [mapped_gpr, mapped_ord] : fp_replaced_gpr_ords[fp_s]) {
            if (mapped_gpr == regno) return mapped_ord;
          }
          return first_read_order(final_pfp, regno);
        };
        auto& fp_notes = steps[fp_s].pn->reg_notes;
        auto ins_it = fp_notes.end();
        for (auto it = fp_notes.begin(); it != fp_notes.end(); ++it) {
          if (it->kind == RtlMachineMode::kRegDead && it->datum.IsReg() &&
              effective_read_order(it->datum.RegNo()) > fpr_ord) {
            ins_it = it;
            break;
          }
          if (it->kind == RtlMachineMode::kRegUnused) {
            ins_it = it;
            break;
          }
        }
        fp_notes.insert(ins_it, RtlRegNote{
                                    .kind = RtlMachineMode::kRegDead,
                                    .list_op = RtlOp::kExprList,
                                    .datum = pin.SetSrc(),
                                });
        fp_replaced_gpr_ords[fp_s].emplace_back(gpr_r, fpr_ord);
        bp[b].dirty[steps[fp_s].insn_idx] = true;
      }
    }
  }
}

void NormalizeStage0FprOutputReloadNotes(const RtlControlFlowGraph& cfg,
                                         const HardRegDataflowResult& df, bool runs_sched2,
                                         size_t b, const std::vector<HardRegElemSummary>& esums,
                                         const std::vector<RegMask>& live_after_step,
                                         const absl::btree_set<size_t>& prologue_save_steps,
                                         const absl::btree_set<int64_t>& proven_spill_offsets,
                                         std::vector<Stage0BlockParsed>* bp_ptr,
                                         RegMask* out_proven_fp_spill_regs) {
  auto& bp = *bp_ptr;
  auto& steps = bp[b].steps;
  const size_t ns = steps.size();
  for (size_t s = 0; s + 1 < ns; ++s) {
    if (steps[s].in_slot) continue;
    const RtlExpr& pprod = steps[s].pn->pattern;
    if (!pprod.IsSet() || !pprod.SetDest().IsReg() || pprod.SetDest().flags.integrated ||
        (pprod.SetDest().mode != RtlMachineMode::kSf &&
         pprod.SetDest().mode != RtlMachineMode::kDf) ||
        pprod.SetDest().RegNo() < 32 || pprod.SetDest().RegNo() >= 64) {
      continue;
    }
    const RtlOp sop = pprod.SetSrc().op;
    if (sop == RtlOp::kReg || sop == RtlOp::kMem || sop == RtlOp::kConstDouble ||
        sop == RtlOp::kCall || sop == RtlOp::kSubreg) {
      continue;
    }
    const int fpr_r = pprod.SetDest().RegNo();
    const RegMask fpr_m = HardRegBitMask(fpr_r, pprod.SetDest().mode, df.gp64, df.fp64);
    size_t out_s = ns;
    bool saw_prior_fp_reader = false;
    for (size_t k = s + 1; k < ns; ++k) {
      if ((esums[k].uses & fpr_m) != 0) {
        // `reload1.c:5186-5258, 5641`: under `sched2`, an FP insn inheriting
        // `fpr_r` from the output reload may schedule ahead of `mfc1`.
        if (runs_sched2 && (live_after_step[k] & fpr_m) != 0 && (esums[k].defs & fpr_m) == 0 &&
            !esums[k].is_call && !IsAnyControlTransferPattern(steps[k].pn->pattern)) {
          const RtlExpr& pk = steps[k].pn->pattern;
          const bool is_cross_bank_gpr_move = pk.IsSet() && pk.SetDest().IsReg() &&
                                              pk.SetDest().RegNo() < 32 && pk.SetSrc().IsReg() &&
                                              pk.SetSrc().RegNo() == fpr_r;
          if (!is_cross_bank_gpr_move) {
            saw_prior_fp_reader = true;
            continue;
          }
        }
        out_s = k;
        break;
      }
      if (esums[k].is_call || IsAnyControlTransferPattern(steps[k].pn->pattern) ||
          (esums[k].defs & fpr_m) != 0) {
        break;
      }
    }
    if (out_s >= ns || (!runs_sched2 && out_s != s + 1) || (live_after_step[out_s] & fpr_m) != 0) {
      continue;
    }
    const RtlExpr& pout = steps[out_s].pn->pattern;
    const int dst_gpr = pout.IsSet() && pout.SetDest().IsReg() ? pout.SetDest().RegNo() : -1;
    const bool valid_dst_gpr =
        (dst_gpr >= 2 && dst_gpr <= 25) || (dst_gpr == 30 && !cfg.sideband.frame_pointer_needed);
    if (!pout.IsSet() || !pout.SetDest().IsReg() || pout.SetDest().mode != pprod.SetDest().mode ||
        !valid_dst_gpr || !pout.SetSrc().IsReg() || pout.SetSrc().RegNo() != fpr_r) {
      continue;
    }
    const RegMask dst_gpr_m = HardRegBitMask(dst_gpr, pout.SetDest().mode, df.gp64, df.fp64);
    if (dst_gpr >= 4 && dst_gpr <= 7) {
      // `cse.c:481-486`: non-fixed hard arg regs `$a0..$a3` have `COST == 2 > 1`.
      bool read_by_non_call = saw_prior_fp_reader;
      bool read_by_call = false;
      for (size_t k = out_s + 1; k < ns; ++k) {
        if (esums[k].is_call) {
          if ((esums[k].uses & dst_gpr_m) != 0) read_by_call = true;
          break;
        }
        if ((esums[k].uses & dst_gpr_m) != 0) read_by_non_call = true;
        if (((esums[k].defs & dst_gpr_m) != 0 && !steps[k].in_slot) ||
            (!steps[k].in_slot && IsAnyControlTransferPattern(steps[k].pn->pattern))) {
          break;
        }
      }
      if (read_by_non_call && read_by_call) continue;
    }
    bool dst_touched_between = false;
    for (size_t k = s + 1; k < out_s; ++k) {
      // `toplev.c:3103` (`thread_prologue_and_epilogue_insns`): prologue saves
      // are emitted after `reload`.
      if (b == 0 && prologue_save_steps.contains(k)) continue;
      if (((esums[k].uses | esums[k].defs) & dst_gpr_m) != 0) {
        dst_touched_between = true;
        break;
      }
    }
    if (dst_touched_between) {
      bool s_has_mem = false;
      pprod.Visit([&](const RtlExpr& n) {
        if (n.op == RtlOp::kMem) s_has_mem = true;
      });
      bool can_sink_s = runs_sched2 && !s_has_mem && (esums[s].uses & fpr_m) == 0;
      for (size_t k = s + 1; k < out_s && can_sink_s; ++k) {
        if ((esums[k].defs & esums[s].uses) != 0) can_sink_s = false;
      }
      if (!can_sink_s) continue;
    }
    if (out_proven_fp_spill_regs != nullptr &&
        ((dst_gpr >= 16 && dst_gpr <= 23) || dst_gpr == 30)) {
      *out_proven_fp_spill_regs |= fpr_m;
    }
    StripStage0RegDeadOnStep(&bp[b], &steps[out_s], fpr_r);
    if ((esums[s].uses & fpr_m) != 0) {
      bool is_reload_other_scratch = false;
      for (size_t prev = s; prev > 0; --prev) {
        const size_t pi = prev - 1;
        if ((esums[pi].defs & fpr_m) != 0) {
          const RtlExpr& ppat = steps[pi].pn->pattern;
          int64_t poff = 0, psz = 0;
          if ((esums[pi].uses & fpr_m) == 0 && ppat.IsSet() && ppat.SetDest().IsHardReg() &&
              ppat.SetDest().RegNo() == fpr_r &&
              (ppat.SetSrc().IsHardReg() || (ExtractStage0SpMem(ppat.SetSrc(), &poff, &psz) &&
                                             proven_spill_offsets.contains(poff)))) {
            is_reload_other_scratch = true;
          }
          break;
        }
        if ((esums[pi].uses & fpr_m) != 0 || esums[pi].is_call ||
            IsAnyControlTransferPattern(steps[pi].pn->pattern)) {
          break;
        }
      }
      if (is_reload_other_scratch) {
        StripStage0RegDeadOnStep(&bp[b], &steps[s], fpr_r);
      } else if (!HasRegNote(steps[s].pn->reg_notes, RtlMachineMode::kRegDead, fpr_r)) {
        steps[s].pn->reg_notes.insert(steps[s].pn->reg_notes.begin(),
                                      RtlRegNote{
                                          .kind = RtlMachineMode::kRegDead,
                                          .list_op = RtlOp::kExprList,
                                          .datum = pprod.SetDest(),
                                      });
        bp[b].dirty[steps[s].insn_idx] = true;
      }
    }
  }
}

// Mirrors `reload1.c:5186-5258, 6582-6636` (`choose_reload_regs` /
// `emit_reload_insns`): when `sched2` does not run (`!runs_sched2`, e.g. `-O1`),
// GCC never re-runs `flow` after `reload`, so an inherited cross-bank FP
// output-reload spill register `(set (reg:SF/DF r_fpr) <fp_op>) ; (set
// (reg:SF/DF r_gpr) (reg:SF/DF r_fpr))` does NOT receive `REG_DEAD r_fpr` at a
// later consumer when the backing GPR `r_gpr` is still live after that consumer.
void StripInheritedCrossBankFpReloadDeadNotesImpl(const HardRegDataflowResult& df,
                                                  const std::vector<HardRegElemSummary>& esums,
                                                  const std::vector<RegMask>& live_after_step,
                                                  Stage0BlockParsed* blk_parsed) {
  auto& steps = blk_parsed->steps;
  const size_t ns = steps.size();
  for (size_t i = 1; i < ns; ++i) {
    const RtlExpr& mv = steps[i].pn->pattern;
    if (!mv.IsSet() || !mv.SetDest().IsHardReg() || !mv.SetSrc().IsHardReg() ||
        mv.SetDest().mode != mv.SetSrc().mode ||
        (mv.SetDest().mode != RtlMachineMode::kSf && mv.SetDest().mode != RtlMachineMode::kDf)) {
      continue;
    }
    const int r_gpr = mv.SetDest().RegNo();
    const int r_fpr = mv.SetSrc().RegNo();
    if (r_gpr < 2 || r_gpr >= 32 || r_fpr < 32 || r_fpr >= 52) continue;
    const RtlExpr& prod = steps[i - 1].pn->pattern;
    if (!prod.IsSet() || !prod.SetDest().IsHardReg() || prod.SetDest().RegNo() != r_fpr ||
        prod.SetSrc().IsReg() || prod.SetSrc().IsMem() || prod.SetSrc().op == RtlOp::kConstDouble ||
        esums[i - 1].is_call) {
      continue;
    }
    const RegMask gpr_m = HardRegBitMask(r_gpr, mv.SetDest().mode, df.gp64, df.fp64);
    const RegMask fpr_m = HardRegBitMask(r_fpr, mv.SetSrc().mode, df.gp64, df.fp64);
    for (size_t k = i + 1; k < ns; ++k) {
      if (esums[k].is_call || IsAnyControlTransferPattern(steps[k].pn->pattern)) break;
      if ((esums[k].uses & fpr_m) != 0 && (live_after_step[k] & gpr_m) != 0) {
        StripStage0RegDeadOnStep(blk_parsed, &steps[k], r_fpr);
      }
      if (((esums[k].defs & fpr_m) != 0) || ((esums[k].defs & gpr_m) != 0)) break;
    }
  }
}

// Mirrors `reload1.c:2352, 5186-5258, 6582-6636` (`alter_reg`,
// `choose_reload_regs` inheritance, `emit_reload_insns`): when a `DI`-mode
// `mult:DI` output reload `s1 = (set (reg:DI R) (reg:DI 64 hi))` + secondary
// spill store `s2 = (set (mem:DI [sp/fp+off]) (reg:DI R))` (never read anywhere
// in the CFG) is inherited via `mv = (set (reg:DI R_in) (reg:DI R))` feeding a
// matching-operand consumer `use` (reading and writing `R_in`), move
// `REG_DEAD (reg:DI R)` off `max(s2, mv)` and attach `REG_DEAD (mem:DI ...)` to
// `use`.
void RestoreInheritedMdOutputSpillDeadNotesImpl(
    const HardRegDataflowResult& df, const std::vector<std::vector<HardRegElemSummary>>& all_esums,
    std::vector<Stage0BlockParsed>* bp_ptr) {
  if (df.gp64) return;
  auto& bp = *bp_ptr;
  const size_t n_blocks = bp.size();

  auto extract_stack_disp = [](const RtlExpr& mem, int* out_base, int64_t* out_off,
                               int64_t* out_sz) -> bool {
    if (!mem.IsMem() || mem.children.empty()) return false;
    const int sz = StackSlotModeByteSize(mem.mode);
    if (sz <= 0) return false;
    int base = 29;
    std::optional<int64_t> off = ExtractStackBaseOffset(mem.children[0], /*base_regno=*/29);
    if (!off.has_value()) {
      base = 30;
      off = ExtractStackBaseOffset(mem.children[0], /*base_regno=*/30);
    }
    if (!off.has_value()) return false;
    *out_base = base;
    *out_off = *off;
    *out_sz = sz;
    return true;
  };
  auto is_di_mult_to_hi = [](const RtlExpr& pat) -> bool {
    return pat.op == RtlOp::kParallel && !pat.children.empty() && pat.children[0].IsSet() &&
           pat.children[0].SetDest().IsHardReg() &&
           pat.children[0].SetDest().mode == RtlMachineMode::kDi &&
           pat.children[0].SetDest().RegNo() == 64 && pat.children[0].SetSrc().op == RtlOp::kMult;
  };
  auto expr_reads_stack_slot = [&](const auto& self, const RtlExpr& e, bool is_lhs, int base,
                                   int64_t off, int64_t sz) -> bool {
    if (e.IsSet() && e.children.size() == 2) {
      return self(self, e.children[0], true, base, off, sz) ||
             self(self, e.children[1], false, base, off, sz);
    }
    if (e.IsMem()) {
      int b_reg = -1;
      int64_t o = 0;
      int64_t s = 0;
      if (!is_lhs && extract_stack_disp(e, &b_reg, &o, &s) && b_reg == base && o < off + sz &&
          off < o + s) {
        return true;
      }
    }
    for (const RtlExpr& ch : e.children) {
      if (self(self, ch, false, base, off, sz)) return true;
    }
    return false;
  };

  for (size_t b = 0; b < n_blocks; ++b) {
    auto& steps = bp[b].steps;
    const auto& esums = all_esums[b];
    const size_t ns = steps.size();
    for (size_t s1_idx = 1; s1_idx < ns; ++s1_idx) {
      const RtlExpr& s1 = steps[s1_idx].pn->pattern;
      if (!s1.IsSet() || !s1.SetDest().IsHardReg() || s1.SetDest().mode != RtlMachineMode::kDi ||
          !s1.SetSrc().IsHardReg() || s1.SetSrc().mode != RtlMachineMode::kDi ||
          s1.SetSrc().RegNo() != 64) {
        continue;
      }
      const int src_reg = s1.SetDest().RegNo();
      if (src_reg < 2 || src_reg > 24 || (src_reg % 2) != 0) continue;
      bool has_prior_mult = false;
      for (size_t rev = s1_idx; rev > 0; --rev) {
        const size_t k = rev - 1;
        if (is_di_mult_to_hi(steps[k].pn->pattern)) {
          has_prior_mult = true;
          break;
        }
        if (esums[k].is_call || IsAnyControlTransferPattern(steps[k].pn->pattern) ||
            steps[k].pn->pattern.op == RtlOp::kParallel) {
          if (esums[k].is_call || IsAnyControlTransferPattern(steps[k].pn->pattern)) break;
        }
        bool writes_md = false;
        steps[k].pn->pattern.Visit([&](const RtlExpr& n) {
          if (n.IsSet() && n.SetDest().IsHardReg() &&
              (n.SetDest().RegNo() == 64 || n.SetDest().RegNo() == 65)) {
            writes_md = true;
          } else if (n.op == RtlOp::kClobber && !n.children.empty() && n.children[0].IsHardReg() &&
                     (n.children[0].RegNo() == 64 || n.children[0].RegNo() == 65)) {
            writes_md = true;
          }
        });
        if (writes_md) break;
      }
      if (!has_prior_mult) continue;
      const RegMask src_m = HardRegBitMask(src_reg, RtlMachineMode::kDi, df.gp64, df.fp64);
      size_t s2_idx = ns;
      size_t mv_idx = ns;
      int s2_base = -1;
      int64_t s2_off = 0;
      int64_t s2_sz = 0;
      int r_in = -1;
      for (size_t k = s1_idx + 1; k < ns; ++k) {
        const RtlExpr& kpat = steps[k].pn->pattern;
        int b_tmp = -1;
        int64_t off_tmp = 0;
        int64_t sz_tmp = 0;
        if (s2_idx >= ns && kpat.IsSet() && kpat.SetDest().IsMem() &&
            !kpat.SetDest().flags.in_struct && !kpat.SetDest().flags.volatil &&
            kpat.SetDest().mode == RtlMachineMode::kDi && kpat.SetSrc().IsHardReg() &&
            kpat.SetSrc().mode == RtlMachineMode::kDi && kpat.SetSrc().RegNo() == src_reg &&
            extract_stack_disp(kpat.SetDest(), &b_tmp, &off_tmp, &sz_tmp)) {
          s2_idx = k;
          s2_base = b_tmp;
          s2_off = off_tmp;
          s2_sz = sz_tmp;
          continue;
        }
        if (mv_idx >= ns && kpat.IsSet() && kpat.SetDest().IsHardReg() &&
            kpat.SetDest().mode == RtlMachineMode::kDi && kpat.SetSrc().IsHardReg() &&
            kpat.SetSrc().mode == RtlMachineMode::kDi && kpat.SetSrc().RegNo() == src_reg &&
            kpat.SetDest().RegNo() != src_reg) {
          bool only_dead_notes = true;
          for (const RtlRegNote& note : steps[k].pn->reg_notes) {
            if (note.kind != RtlMachineMode::kRegDead) {
              only_dead_notes = false;
              break;
            }
          }
          if (only_dead_notes) {
            mv_idx = k;
            r_in = kpat.SetDest().RegNo();
            continue;
          }
        }
        if ((esums[k].defs & src_m) != 0 || esums[k].is_call || IsAnyControlTransferPattern(kpat)) {
          break;
        }
      }
      if (s2_idx >= ns || mv_idx >= ns || r_in < 2 || r_in > 24 || (r_in % 2) != 0) continue;
      const size_t last_reader = std::max(s2_idx, mv_idx);
      if (!HasRegNote(steps[last_reader].pn->reg_notes, RtlMachineMode::kRegDead, src_reg)) {
        continue;
      }
      bool slot_read_anywhere = false;
      for (size_t ob = 0; ob < n_blocks && !slot_read_anywhere; ++ob) {
        for (const Stage0StepRef& other : bp[ob].steps) {
          if (expr_reads_stack_slot(expr_reads_stack_slot, other.pn->pattern, false, s2_base,
                                    s2_off, s2_sz)) {
            slot_read_anywhere = true;
            break;
          }
        }
      }
      if (slot_read_anywhere) continue;
      const RegMask rin_m = HardRegBitMask(r_in, RtlMachineMode::kDi, df.gp64, df.fp64);
      size_t use_idx = ns;
      for (size_t j = last_reader + 1; j < ns; ++j) {
        const RtlExpr& jpat = steps[j].pn->pattern;
        if (esums[j].is_call || IsAnyControlTransferPattern(jpat) || jpat.op == RtlOp::kUse) {
          break;
        }
        const bool reads_rin = (esums[j].uses & rin_m) != 0;
        const bool writes_rin = (esums[j].defs & rin_m) != 0;
        if (reads_rin && writes_rin) {
          use_idx = j;
          break;
        }
        if (reads_rin || writes_rin) break;
      }
      if (use_idx >= ns) continue;
      bool already_has_mem_dead = false;
      for (const RtlRegNote& note : steps[use_idx].pn->reg_notes) {
        if (note.kind == RtlMachineMode::kRegDead && note.datum.IsMem()) {
          already_has_mem_dead = true;
          break;
        }
      }
      if (already_has_mem_dead) continue;
      StripStage0RegDeadOnStep(&bp[b], &steps[last_reader], src_reg);
      StripStage0RegDeadOnStep(&bp[b], &steps[last_reader], src_reg + 1);
      auto& use_notes = steps[use_idx].pn->reg_notes;
      auto insert_pos = use_notes.begin();
      while (insert_pos != use_notes.end() && insert_pos->kind == RtlMachineMode::kRegDead) {
        ++insert_pos;
      }
      use_notes.insert(insert_pos, RtlRegNote{
                                       .kind = RtlMachineMode::kRegDead,
                                       .list_op = RtlOp::kExprList,
                                       .datum = steps[s2_idx].pn->pattern.SetDest(),
                                   });
      bp[b].dirty[steps[use_idx].insn_idx] = true;
    }
  }
}

void NormalizeStage0MovstrsiAndCseFprReloadNotes(const HardRegDataflowResult& df,
                                                 bool expensive_opts, size_t b,
                                                 const std::vector<HardRegElemSummary>& esums,
                                                 const std::vector<RegMask>& live_after_step,
                                                 std::vector<Stage0BlockParsed>* bp_ptr) {
  auto& bp = *bp_ptr;
  auto& steps = bp[b].steps;
  const size_t ns = steps.size();

  // `movstrsi` earlyclobber output reload moves.
  for (size_t s = 0; s + 1 < ns; ++s) {
    if (steps[s].in_slot) continue;
    const RtlExpr& p0 = steps[s].pn->pattern;
    if (p0.op != RtlOp::kParallel || p0.children.size() < 5 || !p0.children[0].IsSet() ||
        p0.children[0].SetDest().op != RtlOp::kMem ||
        p0.children[0].SetDest().mode != RtlMachineMode::kBlk ||
        p0.children[0].SetSrc().op != RtlOp::kMem ||
        p0.children[0].SetSrc().mode != RtlMachineMode::kBlk) {
      continue;
    }
    RegMask clob_m = 0;
    for (size_t c = 1; c < p0.children.size(); ++c) {
      if (p0.children[c].op == RtlOp::kClobber && !p0.children[c].children.empty() &&
          p0.children[c].children[0].IsReg()) {
        const int cr = p0.children[c].children[0].RegNo();
        if (cr >= 2 && cr <= 25) clob_m |= (RegMask{1} << cr);
      }
    }
    RegMask addr_m = 0;
    p0.children[0].Visit([&](const RtlExpr& n) {
      if (n.IsReg() && n.RegNo() >= 2 && n.RegNo() <= 25) addr_m |= (RegMask{1} << n.RegNo());
    });
    for (size_t k = s + 1; k < ns && k <= s + 2; ++k) {
      const RtlExpr& pk = steps[k].pn->pattern;
      if (!pk.IsSet() || !pk.SetDest().IsReg() || !pk.SetSrc().IsReg()) break;
      const int dst_r = pk.SetDest().RegNo();
      const int src_r = pk.SetSrc().RegNo();
      if (dst_r < 2 || dst_r > 25 || src_r < 2 || src_r > 25 ||
          (clob_m & (RegMask{1} << src_r)) == 0 || (addr_m & (RegMask{1} << dst_r)) == 0 ||
          (live_after_step[k] & ((RegMask{1} << dst_r) | (RegMask{1} << src_r))) != 0) {
        break;
      }
      StripStage0RegDeadOnStep(&bp[b], &steps[k], src_r);
      auto& notes = steps[k].pn->reg_notes;
      const size_t before_sz = notes.size();
      notes.erase(std::remove_if(notes.begin(), notes.end(),
                                 [dst_r](const RtlRegNote& n) {
                                   return n.kind == RtlMachineMode::kRegUnused && n.datum.IsReg() &&
                                          n.datum.RegNo() == dst_r;
                                 }),
                  notes.end());
      if (notes.size() != before_sz) bp[b].dirty[steps[k].insn_idx] = true;
    }
  }

  // `cse` cross-class call-argument FPR->GPR copy immediately followed by
  // `<fp_arith(..., fpr)>` inherited back to `fpr` by `reload`.
  if (!expensive_opts) return;
  auto is_fp_arith_op = [](RtlOp op) {
    return op == RtlOp::kPlus || op == RtlOp::kMinus || op == RtlOp::kMult || op == RtlOp::kDiv ||
           op == RtlOp::kNeg || op == RtlOp::kAbs;
  };
  for (size_t s = 0; s + 1 < ns; ++s) {
    if (steps[s].in_slot) continue;
    const RtlExpr& p0 = steps[s].pn->pattern;
    if (!p0.IsSet() || !p0.SetDest().IsHardReg() || p0.SetDest().IsArgPointerReg() ||
        !p0.SetSrc().IsHardReg() || p0.SetSrc().IsArgPointerReg()) {
      continue;
    }
    const int d_hr = p0.SetDest().RegNo();
    const int s_fpr = p0.SetSrc().RegNo();
    const RtlMachineMode mode = p0.SetDest().mode;
    if (d_hr < 4 || d_hr > 7 || s_fpr < 32 || s_fpr > 63 || p0.SetSrc().mode != mode ||
        (mode != RtlMachineMode::kSf && mode != RtlMachineMode::kDf)) {
      continue;
    }
    const RegMask d_m = HardRegBitMask(d_hr, mode, df.gp64, df.fp64);
    const RegMask s_m = HardRegBitMask(s_fpr, mode, df.gp64, df.fp64);
    if ((live_after_step[s] & d_m) == 0) continue;
    size_t fp_s = ns;
    for (size_t k = s + 1; k < ns; ++k) {
      const bool is_call_delay_slot = steps[k].in_slot && k + 1 < ns && esums[k + 1].is_call;
      if ((steps[k].in_slot && !is_call_delay_slot) || esums[k].is_call ||
          IsAnyControlTransferPattern(steps[k].pn->pattern) || (esums[k].defs & (d_m | s_m)) != 0) {
        break;
      }
      if ((esums[k].uses & s_m) != 0) {
        fp_s = k;
        break;
      }
      if ((esums[k].uses & d_m) != 0) break;
    }
    if (fp_s >= ns) continue;
    const RtlExpr& p1 = steps[fp_s].pn->pattern;
    if (!p1.IsSet() || !is_fp_arith_op(p1.SetSrc().op) || (live_after_step[fp_s] & s_m) != 0 ||
        (steps[fp_s].in_slot &&
         ((esums[fp_s].uses & ~esums[fp_s].defs & ~live_after_step[fp_s]) & ~s_m) != 0)) {
      continue;
    }
    bool feeds_call_in_b = false;
    for (size_t k = fp_s + 1; k < ns; ++k) {
      if (esums[k].is_call && (esums[k].uses & d_m) != 0) {
        feeds_call_in_b = true;
        break;
      }
      if ((esums[k].defs & d_m) != 0 || IsAnyControlTransferPattern(steps[k].pn->pattern)) break;
    }
    if (feeds_call_in_b && StripStage0RegDeadOnStep(&bp[b], &steps[fp_s], s_fpr) &&
        !HasRegNote(steps[s].pn->reg_notes, RtlMachineMode::kRegDead, s_fpr)) {
      steps[s].pn->reg_notes.push_back(RtlRegNote{
          .kind = RtlMachineMode::kRegDead,
          .list_op = RtlOp::kExprList,
          .datum = p0.SetSrc(),
      });
      bp[b].dirty[steps[s].insn_idx] = true;
    }
  }
}

// Unified `!gp64` `DImode` `"=&d"` earlyclobber output reload dead-note
// stripper (`reload1.c:5222-5321, 6239-6400`, `config/mips/mips.md:407-411,
// 3722-3726`): strips dataflow-synthesized `REG_DEAD scr` on `(set (reg:DI dst)
// (reg:DI scr))` emitted after `flow` by `emit_reload_insns`.
void StripDiEarlyclobberOutputReloadDeadNotes(const HardRegDataflowResult& df, size_t b,
                                              const std::vector<HardRegElemSummary>& esums,
                                              const std::vector<RegMask>& live_after_step,
                                              const absl::btree_set<int>& block_use_regs,
                                              std::vector<Stage0BlockParsed>* bp_ptr) {
  if (df.gp64) return;
  auto& bp = *bp_ptr;
  auto& steps = bp[b].steps;
  const size_t ns = steps.size();
  for (size_t s = 1; s < ns; ++s) {
    if (steps[s].in_slot) continue;
    const RtlExpr& mv = steps[s].pn->pattern;
    if (!mv.IsSet() || !mv.SetDest().IsHardReg() || mv.SetDest().mode != RtlMachineMode::kDi ||
        !mv.SetSrc().IsHardReg() || mv.SetSrc().mode != RtlMachineMode::kDi) {
      continue;
    }
    const int dst_hr = mv.SetDest().RegNo();
    const int scr_hr = mv.SetSrc().RegNo();
    if (dst_hr < 2 || dst_hr > 24 || scr_hr < 2 || scr_hr > 24 || dst_hr == scr_hr) continue;
    const RegMask scr_m = HardRegBitMask(scr_hr, RtlMachineMode::kDi, df.gp64, df.fp64);
    if ((live_after_step[s] & scr_m) != 0) continue;
    for (size_t rev = s; rev > 0; --rev) {
      const size_t p = rev - 1;
      if ((esums[p].defs & scr_m) != 0) {
        const RtlExpr& pp = steps[p].pn->pattern;
        if (!steps[p].in_slot && pp.op == RtlOp::kParallel && pp.children.size() >= 2 &&
            pp.children[0].IsSet() && pp.children[1].op == RtlOp::kClobber &&
            pp.children[0].SetDest().IsHardReg() &&
            pp.children[0].SetDest().mode == RtlMachineMode::kDi &&
            pp.children[0].SetDest().RegNo() == scr_hr) {
          const RtlExpr& rhs = pp.children[0].SetSrc();
          const bool is_di_clobber_op =
              (rhs.op == RtlOp::kPlus || rhs.op == RtlOp::kMinus || rhs.op == RtlOp::kAshift ||
               rhs.op == RtlOp::kAshiftrt || rhs.op == RtlOp::kLshiftrt);
          const RegMask dst_m = HardRegBitMask(dst_hr, RtlMachineMode::kDi, df.gp64, df.fp64);
          if (is_di_clobber_op && (dst_m & (esums[p].uses & ~scr_m)) != 0) {
            bool clobber_overlaps_dst = false;
            for (size_t c = 1; c < pp.children.size(); ++c) {
              if (pp.children[c].op == RtlOp::kClobber && !pp.children[c].children.empty() &&
                  pp.children[c].children[0].IsHardReg()) {
                const int chr = pp.children[c].children[0].RegNo();
                const int cnw =
                    MipsHardRegNregs(chr, pp.children[c].children[0].mode, df.gp64, df.fp64);
                if (std::max(dst_hr, chr) < std::min(dst_hr + 2, chr + cnw)) {
                  clobber_overlaps_dst = true;
                }
              }
            }
            const bool plus_imm_same_dst =
                rhs.op == RtlOp::kPlus && rhs.children.size() == 2 && rhs.children[0].IsHardReg() &&
                rhs.children[0].RegNo() == dst_hr && rhs.children[1].IsConstInt();
            const bool strict_earlyclobber =
                !clobber_overlaps_dst && !plus_imm_same_dst && (esums[p].uses & scr_m) == 0;
            bool un_interleaved_non_integrated =
                !pp.children[0].SetDest().flags.integrated && !block_use_regs.contains(scr_hr);
            for (size_t mid = p + 1; mid < s && un_interleaved_non_integrated; ++mid) {
              if ((esums[mid].defs & (esums[p].uses & ~scr_m)) != 0) {
                un_interleaved_non_integrated = false;
              }
            }
            if (strict_earlyclobber || un_interleaved_non_integrated) {
              StripStage0RegDeadOnStep(&bp[b], &steps[s], scr_hr);
            }
          }
        }
        break;
      }
      if ((esums[p].uses & scr_m) != 0 || esums[p].is_call ||
          IsAnyControlTransferPattern(steps[p].pn->pattern)) {
        break;
      }
    }
  }
}

bool IsStage0DyingPseudoOverwrittenBySpillOutputReload(
    const RtlControlFlowGraph& cfg, const HardRegDataflowResult& df, size_t b, size_t pi, int scr,
    RegMask scr_m, const std::vector<Stage0StepRef>& steps,
    const std::vector<HardRegElemSummary>& esums,
    const absl::btree_set<int64_t>& proven_spill_offsets) {
  if (steps[pi].in_slot || (esums[pi].uses & scr_m) == 0 || scr < 2 || scr > 63 || scr == 28 ||
      scr == 29 || (cfg.sideband.frame_pointer_needed && scr == 30)) {
    return false;
  }
  const bool caller_savable = IsMipsCallerSavableHardReg(scr);
  for (size_t rev = pi; rev > 0; --rev) {
    const size_t ei = rev - 1;
    const RtlExpr& epat = steps[ei].pn->pattern;
    int64_t moff = 0, msz = 0;
    if (epat.IsSet() && epat.SetSrc().IsReg() && epat.SetSrc().RegNo() == scr &&
        ExtractStage0SpMem(epat.SetDest(), &moff, &msz) && proven_spill_offsets.contains(moff)) {
      return false;
    }
    if ((esums[ei].defs & scr_m) != 0) {
      if ((esums[ei].explicit_sets & scr_m) == 0) return false;
      if (epat.IsSet()) {
        if (ExtractStage0SpMem(epat.SetSrc(), &moff, &msz) && proven_spill_offsets.contains(moff)) {
          return false;
        }
        if (IsStage0ConstantReloadSrc(epat.SetSrc()) ||
            (epat.SetSrc().IsHardReg() && ((scr >= 32) != (epat.SetSrc().RegNo() >= 32)))) {
          return false;
        }
      }
      return true;
    }
    if (esums[ei].is_call && caller_savable) return false;
  }
  return (df.live_in[b] & scr_m) != 0;
}

// Mirrors `sched.c:2956-2986` (`attach_deaths` / `attach_deaths_insn`).
void OrderRegDeadNotesInAttachDeathsOrderBeforeSpillUpgrade(RtlPatternAndNotes* pn, bool gp64,
                                                            bool fp64) {
  if (pn == nullptr || pn->reg_notes.size() < 2) return;
  std::vector<int> read_order;
  auto collect_reads = [&](const auto& self, const RtlExpr& x, bool set_p) -> void {
    switch (x.op) {
      case RtlOp::kReg:
        if (!set_p && x.RegNo() >= 0 && x.RegNo() < kMipsFirstPseudoRegister) {
          const int nr = MipsHardRegNregs(x.RegNo(), x.mode, gp64, fp64);
          for (int k = 0; k < nr; ++k) {
            if (std::find(read_order.begin(), read_order.end(), x.RegNo() + k) ==
                read_order.end()) {
              read_order.push_back(x.RegNo() + k);
            }
          }
        }
        return;
      case RtlOp::kMem:
        if (!x.children.empty()) self(self, x.children[0], false);
        return;
      case RtlOp::kSubreg:
      case RtlOp::kStrictLowPart:
        if (!x.children.empty()) self(self, x.children[0], set_p);
        return;
      case RtlOp::kZeroExtract:
      case RtlOp::kSignExtract:
        if (x.children.size() >= 1) self(self, x.children[0], set_p);
        if (x.children.size() >= 2) self(self, x.children[1], false);
        if (x.children.size() >= 3) self(self, x.children[2], false);
        return;
      default:
        for (const RtlExpr& ch : x.children) self(self, ch, false);
        return;
    }
  };
  const RtlExpr& pat = pn->pattern;
  if (pat.IsSet()) {
    collect_reads(collect_reads, pat.SetDest(), true);
    collect_reads(collect_reads, pat.SetSrc(), false);
  } else if (pat.IsParallel()) {
    for (const RtlExpr& ch : pat.children) {
      if (ch.IsSet()) {
        collect_reads(collect_reads, ch.SetDest(), true);
        collect_reads(collect_reads, ch.SetSrc(), false);
      } else if (ch.op != RtlOp::kClobber) {
        collect_reads(collect_reads, ch, false);
      }
    }
  } else {
    collect_reads(collect_reads, pat, false);
  }
  auto rank_note = [&](const RtlRegNote& n) -> size_t {
    if (n.kind == RtlMachineMode::kRegDead && n.datum.IsReg()) {
      const auto it = std::find(read_order.begin(), read_order.end(), n.datum.RegNo());
      if (it != read_order.end()) return static_cast<size_t>(it - read_order.begin());
    }
    return read_order.size();
  };
  std::vector<size_t> dead_slots;
  std::vector<RtlRegNote> dead_notes;
  for (size_t i = 0; i < pn->reg_notes.size(); ++i) {
    if (pn->reg_notes[i].kind == RtlMachineMode::kRegDead && pn->reg_notes[i].datum.IsReg()) {
      dead_slots.push_back(i);
      dead_notes.push_back(pn->reg_notes[i]);
    }
  }
  if (dead_notes.size() < 2) return;
  std::stable_sort(
      dead_notes.begin(), dead_notes.end(),
      [&](const RtlRegNote& a, const RtlRegNote& b) { return rank_note(a) < rank_note(b); });
  for (size_t k = 0; k < dead_slots.size(); ++k) {
    pn->reg_notes[dead_slots[k]] = std::move(dead_notes[k]);
  }
}

void NormalizeStage0SpillAndCallerSaveNotes(
    const RtlControlFlowGraph& cfg, const HardRegDataflowResult& df,
    const ParsedCompilerFlags& flags, size_t b, bool found_b0_sp, size_t b0_sp_step,
    const absl::btree_set<size_t>& prologue_save_steps,
    const absl::btree_set<int64_t>& caller_save_offsets,
    const absl::btree_set<int64_t>& proven_spill_offsets,
    const absl::btree_map<int64_t, std::vector<bool>>& spill_live_out,
    const std::vector<HardRegElemSummary>& esums, const std::vector<RegMask>& live_after_step,
    Stage0BlockParsed* blk_bp, RegMask* block_fp_spill_regs) {
  if (caller_save_offsets.empty() && proven_spill_offsets.empty()) return;
  auto& steps = blk_bp->steps;
  const size_t ns = steps.size();

  absl::btree_map<int64_t, std::vector<bool>> slot_live_after;
  for (int64_t off : proven_spill_offsets) {
    std::vector<bool> la(ns, false);
    bool cur = spill_live_out.at(off)[b];
    for (size_t rev = ns; rev > 0; --rev) {
      const size_t idx = rev - 1;
      la[idx] = cur;
      const RtlExpr& pat = steps[idx].pn->pattern;
      int64_t moff = 0, msz = 0;
      if (pat.IsSet() && ExtractStage0SpMem(pat.SetDest(), &moff, &msz) && moff == off) {
        cur = false;
      } else if (pat.IsSet() && ExtractStage0SpMem(pat.SetSrc(), &moff, &msz) && moff == off) {
        cur = true;
      }
    }
    slot_live_after[off] = std::move(la);
  }

  auto apply_spill_consumer_dead_note = [&](size_t s, int64_t off, int scr, RegMask scr_m,
                                            const RtlExpr& slot_mem, bool order_before_upgrade) {
    size_t last_u = ns;
    bool slot_reloaded_between = false;
    for (size_t k = s + 1; k < ns; ++k) {
      int64_t koff = 0, ksz = 0;
      if (steps[k].pn->pattern.IsSet() &&
          ExtractStage0SpMem(steps[k].pn->pattern.SetSrc(), &koff, &ksz) && koff == off) {
        slot_reloaded_between = true;
      }
      if ((esums[k].uses & scr_m) != 0) {
        last_u = k;
        if ((live_after_step[k] & scr_m) == 0) break;
      }
      if ((esums[k].defs & scr_m) != 0 || esums[k].is_call ||
          IsAnyControlTransferPattern(steps[k].pn->pattern)) {
        break;
      }
    }
    if (last_u >= ns || (live_after_step[last_u] & scr_m) != 0) return;
    const bool slot_dies = !slot_reloaded_between && !slot_live_after.at(off)[s];
    if (steps[last_u].in_slot) {
      if (!slot_dies) StripStage0RegDeadOnStep(blk_bp, &steps[last_u], scr);
      return;
    }
    if (!slot_dies) {
      StripStage0RegDeadOnStep(blk_bp, &steps[last_u], scr);
      return;
    }
    if (order_before_upgrade && flags.RunsSched1()) {
      OrderRegDeadNotesInAttachDeathsOrderBeforeSpillUpgrade(steps[last_u].pn, df.gp64, df.fp64);
    }
    bool replaced_in_place = false;
    for (RtlRegNote& n : steps[last_u].pn->reg_notes) {
      if (n.kind == RtlMachineMode::kRegDead && n.datum.IsReg() && n.datum.RegNo() == scr) {
        n.datum = slot_mem;
        replaced_in_place = true;
        blk_bp->dirty[steps[last_u].insn_idx] = true;
        break;
      }
    }
    if (!replaced_in_place) {
      steps[last_u].pn->reg_notes.insert(steps[last_u].pn->reg_notes.begin(),
                                         RtlRegNote{
                                             .kind = RtlMachineMode::kRegDead,
                                             .list_op = RtlOp::kExprList,
                                             .datum = slot_mem,
                                         });
      blk_bp->dirty[steps[last_u].insn_idx] = true;
    }
  };

  for (size_t s = 0; s < ns; ++s) {
    if (b == 0 && ((found_b0_sp && s <= b0_sp_step) || prologue_save_steps.contains(s))) continue;
    const RtlExpr& pat = steps[s].pn->pattern;
    int64_t off = 0, sz = 0;
    if (pat.IsSet() && pat.SetSrc().IsReg() && ExtractStage0SpMem(pat.SetDest(), &off, &sz)) {
      if (caller_save_offsets.contains(off)) {
        StripStage0RegDeadOnStep(blk_bp, &steps[s], pat.SetSrc().RegNo());
      } else if (proven_spill_offsets.contains(off)) {
        const int scr = pat.SetSrc().RegNo();
        const RegMask scr_m = HardRegBitMask(scr, pat.SetSrc().mode, df.gp64, df.fp64);
        bool pure_output_reload_scratch = false;
        bool saw_read_between = false;
        size_t dying_arg_prod_step = ns;
        for (size_t prev = s; prev > 0; --prev) {
          const size_t pi = prev - 1;
          if ((esums[pi].defs & scr_m) != 0) {
            const RtlExpr& pdef = steps[pi].pn->pattern;
            if (pdef.IsSet() && !pdef.SetSrc().IsReg()) {
              pure_output_reload_scratch = true;
              if (!saw_read_between &&
                  IsStage0DyingPseudoOverwrittenBySpillOutputReload(
                      cfg, df, b, pi, scr, scr_m, steps, esums, proven_spill_offsets)) {
                dying_arg_prod_step = pi;
              }
            }
            break;
          }
          if ((esums[pi].uses & scr_m) != 0) {
            const RtlExpr& ppi = steps[pi].pn->pattern;
            const bool is_reg_copy_from_scr =
                flags.RunsSched2() && ppi.IsSet() && ppi.SetDest().IsReg() &&
                !ppi.SetDest().flags.integrated && ppi.SetSrc().IsReg();
            if (!is_reg_copy_from_scr) saw_read_between = true;
          }
          if (esums[pi].is_call || IsAnyControlTransferPattern(steps[pi].pn->pattern)) break;
        }
        if (pure_output_reload_scratch) {
          StripStage0RegDeadOnStep(blk_bp, &steps[s], scr);
          if ((live_after_step[s] & scr_m) != 0) {
            apply_spill_consumer_dead_note(s, off, scr, scr_m, pat.SetDest(),
                                           /*order_before_upgrade=*/false);
          }
        }
        if (dying_arg_prod_step < ns &&
            !HasRegNote(steps[dying_arg_prod_step].pn->reg_notes, RtlMachineMode::kRegDead, scr)) {
          steps[dying_arg_prod_step].pn->reg_notes.insert(
              steps[dying_arg_prod_step].pn->reg_notes.begin(),
              RtlRegNote{
                  .kind = RtlMachineMode::kRegDead,
                  .list_op = RtlOp::kExprList,
                  .datum = MakeGccHardReg(pat.SetSrc().mode, scr),
              });
          blk_bp->dirty[steps[dying_arg_prod_step].insn_idx] = true;
        }
      }
    } else if (pat.IsSet() && pat.SetDest().IsReg() &&
               ExtractStage0SpMem(pat.SetSrc(), &off, &sz) && proven_spill_offsets.contains(off)) {
      const int scr = pat.SetDest().RegNo();
      const RegMask scr_m = HardRegBitMask(scr, pat.SetDest().mode, df.gp64, df.fp64);
      if (scr >= 32 && scr < 64) *block_fp_spill_regs |= scr_m;
      apply_spill_consumer_dead_note(s, off, scr, scr_m, pat.SetSrc(),
                                     /*order_before_upgrade=*/true);
    }
  }
}

// Mirrors `reload1.c:3445-3506` (`spill_hard_reg`) and `reload1.c:5641-6400`.
void StripProvenFpSpillConstDoubleDeadNotes(const HardRegDataflowResult& df, size_t b,
                                            RegMask block_fp_spill_regs,
                                            const std::vector<HardRegElemSummary>& esums,
                                            const std::vector<RegMask>& live_after_step,
                                            Stage0BlockParsed* blk_parsed) {
  if (block_fp_spill_regs == 0) return;
  auto& steps = blk_parsed->steps;
  const size_t ns = steps.size();
  const RegMask live_boundary = df.live_in[b] | df.live_out[b];
  for (size_t s = 0; s + 1 < ns; ++s) {
    const RtlExpr& pat = steps[s].pn->pattern;
    if (!pat.IsSet() || !pat.SetDest().IsHardReg() || pat.SetDest().flags.integrated ||
        pat.SetSrc().op != RtlOp::kConstDouble) {
      continue;
    }
    const RtlMachineMode mode = pat.SetDest().mode;
    if (mode != RtlMachineMode::kSf && mode != RtlMachineMode::kDf) continue;
    const int fpr_r = pat.SetDest().RegNo();
    if (fpr_r < 32 || fpr_r >= 64) continue;
    const RegMask fpr_m = HardRegBitMask(fpr_r, mode, df.gp64, df.fp64);
    if ((block_fp_spill_regs & fpr_m) == 0 || (live_boundary & fpr_m) != 0) continue;
    size_t last_u = ns;
    bool all_pure_fp_consumers = true;
    for (size_t k = s + 1; k < ns; ++k) {
      const RtlExpr& kpat = steps[k].pn->pattern;
      if (esums[k].is_call || IsAnyControlTransferPattern(kpat)) break;
      if ((esums[k].uses & fpr_m) != 0) {
        if (kpat.op == RtlOp::kUse || kpat.op == RtlOp::kClobber ||
            (kpat.IsSet() && (kpat.SetSrc().IsReg() || kpat.SetSrc().op == RtlOp::kMem))) {
          all_pure_fp_consumers = false;
          break;
        }
        last_u = k;
        if ((esums[k].defs & fpr_m) != 0 || (live_after_step[k] & fpr_m) == 0) break;
      } else if ((esums[k].defs & fpr_m) != 0) {
        break;
      }
    }
    if (all_pure_fp_consumers && last_u < ns &&
        ((esums[last_u].defs & fpr_m) != 0 || (live_after_step[last_u] & fpr_m) == 0)) {
      StripStage0RegDeadOnStep(blk_parsed, &steps[last_u], fpr_r);
    }
  }
}

// Mirrors `toplev.c:3140-3142` -> `jump.c:427-465`, `combine.c:10355-10367`
// (`remove_death`), `flow.c:1599-1604`, `reorg.c:918-920`, and `rtl.h:284-290`.
void StripStage0Jump2NoopMoveConsumedDeathsImpl(
    const RtlControlFlowGraph& cfg, bool gp64, bool fp64,
    const std::vector<std::vector<HardRegElemSummary>>& all_esums,
    const std::vector<std::vector<RegMask>>& all_live_after,
    std::vector<Stage0BlockParsed>* bp_ptr) {
  auto& bp = *bp_ptr;
  const size_t nb = cfg.rpo_blocks.size();
  auto hard_reg_nregs = [&](int regno, RtlMachineMode mode) -> int {
    return MipsHardRegNregs(regno, mode, gp64, fp64);
  };
  auto is_o32_call_arg_reg = [](int regno) -> bool {
    return (regno >= 4 && regno <= 7) || (regno >= 44 && regno <= 47);
  };
  auto true_hard_regnum = [](const RtlExpr& expr) -> int {
    if (expr.IsHardReg() && !expr.IsArgPointerReg()) return expr.RegNo();
    if (expr.op == RtlOp::kSubreg && !expr.children.empty() && expr.children[0].IsHardReg() &&
        !expr.children[0].IsArgPointerReg()) {
      return expr.children[0].RegNo() + static_cast<int>(expr.int_val);
    }
    return -1;
  };

  struct FlatStep {
    size_t b = 0;
    size_t step_idx = 0;
    Stage0StepRef* ref = nullptr;
    bool from_other_block = false;
    bool is_call = false;
    std::vector<std::pair<int, int>> slot_dying_spans;
    std::vector<int> call_arg_dead_regnos;
  };
  const RegMask fixed_slot_mask =
      (RegMask{1} << 0) | (RegMask{1} << 28) | (RegMask{1} << 29) |
      (cfg.sideband.frame_pointer_needed ? (RegMask{1} << 30) : RegMask{0});

  // `reorg.c:3508-3586` (`steal_delay_list_from_target`): unlabeled preheader
  // `b` falling into labeled `b + 1` originally began at `b + 1`'s `CODE_LABEL`.
  std::vector<bool> had_reorg_shifted_label(nb, false);
  if (cfg.pass == RtlPassKind::kDbr) {
    for (size_t b = 1; b + 1 < nb; ++b) {
      if (cfg.rpo_blocks[b].has_label || !cfg.rpo_blocks[b + 1].has_label ||
          cfg.rpo_blocks[b].successors.size() != 1 || cfg.rpo_blocks[b].successors[0] != b + 1 ||
          bp[b].steps.empty()) {
        continue;
      }
      const RtlExpr& head_pat = bp[b].steps[0].pn->pattern;
      for (size_t src_b = 0; src_b < nb && !had_reorg_shifted_label[b]; ++src_b) {
        if (std::find(cfg.rpo_blocks[src_b].successors.begin(),
                      cfg.rpo_blocks[src_b].successors.end(),
                      b + 1) == cfg.rpo_blocks[src_b].successors.end()) {
          continue;
        }
        for (const Stage0StepRef& sst : bp[src_b].steps) {
          if (sst.in_slot && bp[src_b].seq_slot_wraps[sst.insn_idx].flags.in_struct &&
              sst.pn->pattern == head_pat) {
            had_reorg_shifted_label[b] = true;
            break;
          }
        }
      }
    }
  }

  size_t run_start = 0;
  while (run_start < nb) {
    size_t run_end = run_start + 1;
    while (run_end < nb && !cfg.rpo_blocks[run_end].has_label &&
           !had_reorg_shifted_label[run_end] &&
           cfg.rpo_blocks[run_end - 1].addr_vec_targets.empty()) {
      ++run_end;
    }
    std::vector<FlatStep> run_steps;
    for (size_t b = run_start; b < run_end; ++b) {
      for (size_t s = 0; s < bp[b].steps.size(); ++s) {
        Stage0StepRef& st = bp[b].steps[s];
        if (st.pn->pattern.op == RtlOp::kNote || st.pn->pattern.op == RtlOp::kAddrVec ||
            st.pn->pattern.op == RtlOp::kAddrDiffVec) {
          continue;
        }
        const bool from_other_block =
            st.in_slot && (bp[b].seq_slot_wraps[st.insn_idx].flags.in_struct ||
                           bp[b].seq_head_wraps[st.insn_idx].flags.unchanging);
        FlatStep fs;
        fs.b = b;
        fs.step_idx = s;
        fs.ref = &st;
        fs.from_other_block = from_other_block;
        fs.is_call = IsCallPattern(st.pn->pattern);
        if (st.in_slot && !from_other_block && b < all_esums.size() && s < all_esums[b].size() &&
            b < all_live_after.size() && s < all_live_after[b].size()) {
          RegMask direct_mask = all_esums[b][s].uses &
                                (~all_live_after[b][s] | all_esums[b][s].defs) & ~fixed_slot_mask;
          const RtlExpr& spat = st.pn->pattern;
          const bool st_is_plain_move_or_store =
              spat.IsSet() && spat.children.size() == 2 &&
              (spat.SetDest().IsHardReg() || spat.SetDest().IsMem()) && spat.SetSrc().IsHardReg();
          RegMask clobbered_since = 0;
          for (size_t k = s; k > 0;) {
            --k;
            const RtlExpr& kpat = bp[b].steps[k].pn->pattern;
            if (all_esums[b][k].is_call || IsAnyControlTransferPattern(kpat)) break;
            if (kpat.IsSet() && kpat.children.size() == 2 && kpat.SetDest().IsHardReg() &&
                !kpat.SetDest().flags.integrated && kpat.SetSrc().IsHardReg() &&
                !kpat.SetSrc().IsArgPointerReg() && kpat.SetDest().mode == kpat.SetSrc().mode) {
              const int dst = kpat.SetDest().RegNo();
              const int src = kpat.SetSrc().RegNo();
              const RtlMachineMode m = kpat.SetDest().mode;
              const bool is_mtc1 = !st_is_plain_move_or_store &&
                                   (m == RtlMachineMode::kSf || m == RtlMachineMode::kDf) &&
                                   dst >= 32 && dst < 52 && src >= 2 && src < 32;
              const bool is_mfhilo = (m == RtlMachineMode::kSi || m == RtlMachineMode::kDi) &&
                                     dst >= 2 && dst < 32 && (src == 64 || src == 65);
              if (is_mtc1 || is_mfhilo) {
                const RegMask dst_m = HardRegBitMask(dst, m, gp64, fp64);
                const RegMask src_m = HardRegBitMask(src, m, gp64, fp64);
                bool k_has_src_dead_or_equiv = false;
                for (const RtlRegNote& n : bp[b].steps[k].pn->reg_notes) {
                  if (n.kind == RtlMachineMode::kRegEquiv || n.kind == RtlMachineMode::kRegEqual ||
                      (n.kind == RtlMachineMode::kRegDead && n.datum.IsHardReg() &&
                       n.datum.RegNo() == src)) {
                    k_has_src_dead_or_equiv = true;
                    break;
                  }
                }
                if (!k_has_src_dead_or_equiv && (clobbered_since & (dst_m | src_m)) == 0 &&
                    (all_esums[b][s].uses & dst_m) != 0) {
                  direct_mask &= ~dst_m;
                  if ((src_m & (~all_live_after[b][s] | all_esums[b][s].defs) & ~fixed_slot_mask) !=
                      0) {
                    fs.slot_dying_spans.emplace_back(src, hard_reg_nregs(src, m));
                  }
                }
              }
            }
            clobbered_since |= all_esums[b][k].defs;
          }
          for (int r = 0; r < kMipsFirstPseudoRegister; ++r) {
            if ((direct_mask & (RegMask{1} << r)) == 0) continue;
            const int nregs = hard_reg_nregs(r, all_esums[b][s].use_modes[r]);
            fs.slot_dying_spans.emplace_back(r, nregs);
            for (int k = 0; k < nregs && r + k < kMipsFirstPseudoRegister; ++k) {
              direct_mask &= ~(RegMask{1} << (r + k));
            }
          }
        }
        if (fs.is_call && st.pn->has_explicit_call_fusage) {
          for (const RtlExpr& fu : st.pn->call_fusage) {
            if (fu.op == RtlOp::kUse && !fu.children.empty() && fu.children[0].IsHardReg() &&
                !fu.children[0].IsArgPointerReg()) {
              const int arg_r = fu.children[0].RegNo();
              const int nregs = hard_reg_nregs(arg_r, fu.children[0].mode);
              for (int k = 0; k < nregs; ++k) {
                if (is_o32_call_arg_reg(arg_r + k) &&
                    std::find(fs.call_arg_dead_regnos.begin(), fs.call_arg_dead_regnos.end(),
                              arg_r + k) == fs.call_arg_dead_regnos.end()) {
                  fs.call_arg_dead_regnos.push_back(arg_r + k);
                }
              }
            }
          }
        }
        run_steps.push_back(std::move(fs));
      }
    }

    for (size_t idx = 0; idx < run_steps.size(); ++idx) {
      if (!run_steps[idx].is_call) continue;
      for (size_t prev = idx; prev > 0;) {
        --prev;
        if (run_steps[prev].from_other_block) continue;
        const RtlExpr& ppat = run_steps[prev].ref->pn->pattern;
        if (run_steps[prev].is_call || IsAnyControlTransferPattern(ppat)) break;
        if (ppat.IsSet() && ppat.children.size() == 2 && ppat.SetDest().IsHardReg() &&
            !ppat.SetDest().IsArgPointerReg()) {
          const int dst_r = ppat.SetDest().RegNo();
          const int nregs = hard_reg_nregs(dst_r, ppat.SetDest().mode);
          for (int k = 0; k < nregs; ++k) {
            if (is_o32_call_arg_reg(dst_r + k) &&
                std::find(run_steps[idx].call_arg_dead_regnos.begin(),
                          run_steps[idx].call_arg_dead_regnos.end(),
                          dst_r + k) == run_steps[idx].call_arg_dead_regnos.end()) {
              run_steps[idx].call_arg_dead_regnos.push_back(dst_r + k);
            }
          }
        }
      }
    }

    auto try_strip_dead_on_step = [&](size_t step_idx, int dreg) -> bool {
      if (auto it = std::find(run_steps[step_idx].call_arg_dead_regnos.begin(),
                              run_steps[step_idx].call_arg_dead_regnos.end(), dreg);
          it != run_steps[step_idx].call_arg_dead_regnos.end()) {
        run_steps[step_idx].call_arg_dead_regnos.erase(it);
        return true;
      }
      Stage0StepRef& pst = *run_steps[step_idx].ref;
      auto dead_it = std::find_if(pst.pn->reg_notes.begin(), pst.pn->reg_notes.end(),
                                  [&](const RtlRegNote& n) {
                                    if (n.kind != RtlMachineMode::kRegDead ||
                                        !n.datum.IsHardReg() || n.datum.IsArgPointerReg()) {
                                      return false;
                                    }
                                    const int nr = n.datum.RegNo();
                                    const int nregs = hard_reg_nregs(nr, n.datum.mode);
                                    return dreg >= nr && dreg < nr + nregs;
                                  });
      if (dead_it != pst.pn->reg_notes.end()) {
        pst.pn->reg_notes.erase(dead_it);
        bp[run_steps[step_idx].b].dirty[pst.insn_idx] = true;
        return true;
      }
      if (pst.in_slot) {
        auto& spans = run_steps[step_idx].slot_dying_spans;
        auto sp_it = std::find_if(spans.begin(), spans.end(), [&](const std::pair<int, int>& sp) {
          return dreg >= sp.first && dreg < sp.first + sp.second;
        });
        if (sp_it != spans.end()) {
          auto cz_it = std::find_if(pst.pn->reg_notes.begin(), pst.pn->reg_notes.end(),
                                    [](const RtlRegNote& n) {
                                      return n.kind == RtlMachineMode::kRegDead &&
                                             n.datum.IsConstInt() && n.datum.int_val == 0;
                                    });
          if (cz_it != pst.pn->reg_notes.end()) {
            pst.pn->reg_notes.erase(cz_it);
            spans.erase(sp_it);
            bp[run_steps[step_idx].b].dirty[pst.insn_idx] = true;
            return true;
          }
        }
      }
      return false;
    };

    for (size_t idx = 0; idx < run_steps.size(); ++idx) {
      if (run_steps[idx].from_other_block) continue;
      const Stage0StepRef& cur = *run_steps[idx].ref;
      const RtlExpr& pat = cur.pn->pattern;
      if (!pat.IsSet() || pat.children.size() != 2 || IsAnyControlTransferPattern(pat) ||
          run_steps[idx].is_call) {
        continue;
      }
      const int dreg = true_hard_regnum(pat.SetDest());
      const int sreg = true_hard_regnum(pat.SetSrc());
      if (dreg < 0 || dreg >= kMipsFirstPseudoRegister || sreg < 0 ||
          sreg >= kMipsFirstPseudoRegister || dreg == sreg) {
        continue;
      }
      bool stripped = false;
      if (cur.in_slot && idx + 1 < run_steps.size() && run_steps[idx + 1].b == run_steps[idx].b &&
          run_steps[idx + 1].ref->insn_idx == cur.insn_idx && !run_steps[idx + 1].ref->in_slot) {
        const RtlExpr& hpat = run_steps[idx + 1].ref->pn->pattern;
        if (hpat.IsSet() && hpat.SetDest().op == RtlOp::kPc &&
            hpat.SetSrc().op == RtlOp::kIfThenElse && hpat.SetSrc().ContainsReg(dreg)) {
          stripped = try_strip_dead_on_step(idx + 1, dreg);
        }
      }
      if (stripped) continue;
      for (size_t prev = idx; prev > 0;) {
        --prev;
        if (run_steps[prev].from_other_block) continue;
        if (try_strip_dead_on_step(prev, dreg)) break;
      }
    }
    run_start = run_end;
  }
}

}  // namespace

void ParseStage0Blocks(const RtlControlFlowGraph& cfg, std::vector<Stage0BlockParsed>* out_bp) {
  const size_t nb = cfg.rpo_blocks.size();
  out_bp->clear();
  out_bp->resize(nb);
  for (size_t b = 0; b < nb; ++b) {
    const auto& blk = cfg.rpo_blocks[b];
    const size_t ni = blk.instructions.size();
    (*out_bp)[b].tops.resize(ni);
    (*out_bp)[b].seq_head_wraps.resize(ni);
    (*out_bp)[b].seq_slot_wraps.resize(ni);
    (*out_bp)[b].seq_heads.resize(ni);
    (*out_bp)[b].seq_slots.resize(ni);
    (*out_bp)[b].is_seq.assign(ni, false);
    (*out_bp)[b].dirty.assign(ni, false);
    for (size_t i = 0; i < ni; ++i) {
      auto parsed = ParsePatternAndNotes(blk.instructions[i]);
      if (!parsed.ok()) continue;
      (*out_bp)[b].tops[i] = std::move(*parsed);
      if (i < blk.rtl_insns.size() && blk.rtl_insns[i].has_explicit_call_fusage &&
          !(*out_bp)[b].tops[i].has_explicit_call_fusage) {
        (*out_bp)[b].tops[i].has_explicit_call_fusage = true;
        (*out_bp)[b].tops[i].call_fusage = blk.rtl_insns[i].call_fusage;
      }
      if ((*out_bp)[b].tops[i].pattern.op == RtlOp::kSequence &&
          (*out_bp)[b].tops[i].pattern.children.size() == 2) {
        auto h = RtlPatternAndNotes::FromSequenceSubInsn((*out_bp)[b].tops[i].pattern.children[0]);
        auto s = RtlPatternAndNotes::FromSequenceSubInsn((*out_bp)[b].tops[i].pattern.children[1]);
        if (h.ok() && s.ok()) {
          (*out_bp)[b].is_seq[i] = true;
          (*out_bp)[b].seq_head_wraps[i] = (*out_bp)[b].tops[i].pattern.children[0];
          (*out_bp)[b].seq_slot_wraps[i] = (*out_bp)[b].tops[i].pattern.children[1];
          (*out_bp)[b].seq_heads[i] = std::move(*h);
          (*out_bp)[b].seq_slots[i] = std::move(*s);
          if (i < blk.rtl_insns.size() && blk.rtl_insns[i].has_explicit_call_fusage &&
              (*out_bp)[b].seq_head_wraps[i].op == RtlOp::kCallInsn &&
              !(*out_bp)[b].seq_heads[i].has_explicit_call_fusage) {
            (*out_bp)[b].seq_heads[i].has_explicit_call_fusage = true;
            (*out_bp)[b].seq_heads[i].call_fusage = blk.rtl_insns[i].call_fusage;
          }
          (*out_bp)[b].steps.push_back(Stage0StepRef{
              .insn_idx = i, .is_seq = true, .in_slot = true, .pn = &(*out_bp)[b].seq_slots[i]});
          (*out_bp)[b].steps.push_back(Stage0StepRef{
              .insn_idx = i, .is_seq = true, .in_slot = false, .pn = &(*out_bp)[b].seq_heads[i]});
          continue;
        }
      }
      (*out_bp)[b].steps.push_back(Stage0StepRef{
          .insn_idx = i, .is_seq = false, .in_slot = false, .pn = &(*out_bp)[b].tops[i]});
    }
  }
}

void ComputeStage0BlockLiveAfterSteps(const RtlControlFlowGraph& cfg,
                                      const HardRegDataflowResult& df, size_t b,
                                      const Stage0BlockParsed& blk_bp,
                                      std::vector<HardRegElemSummary>* out_esums,
                                      std::vector<HardRegMask>* out_live_after) {
  const size_t nb = cfg.rpo_blocks.size();
  const auto& steps = blk_bp.steps;
  const size_t ns = steps.size();
  out_esums->assign(ns, HardRegElemSummary{});
  out_live_after->assign(ns, 0);
  RegMask cur_l = df.live_out[b];
  for (size_t rev = ns; rev > 0; --rev) {
    const size_t s = rev - 1;
    (*out_esums)[s] = SummarizeStage0Step(steps[s], df);
    if (!steps[s].in_slot && rev >= 2 && steps[s - 1].in_slot &&
        steps[s - 1].insn_idx == steps[s].insn_idx && !(*out_esums)[s].is_call) {
      const size_t slot_s = s - 1;
      (*out_esums)[slot_s] = SummarizeStage0Step(steps[slot_s], df);
      RegMask slot_after = cur_l;
      const bool slot_in_struct = blk_bp.seq_slot_wraps[steps[slot_s].insn_idx].flags.in_struct;
      const auto& succs = cfg.rpo_blocks[b].successors;
      const bool has_ft = b + 1 < nb && std::find(succs.begin(), succs.end(), b + 1) != succs.end();
      const bool taken_also_ft =
          has_ft && !succs.empty() &&
          std::all_of(succs.begin(), succs.end(), [b](size_t sb) { return sb == b + 1; });
      if (slot_in_struct && has_ft) {
        RegMask taken_l =
            df.can_exit[b]
                ? (df.uses_epilogue_delay_at_exit[b]
                       ? ((df.live_at_exit & ~df.epilogue_delay.defs) | df.epilogue_delay.uses)
                       : df.live_at_exit)
                : RegMask{0};
        for (size_t sb : succs) {
          if ((sb != b + 1 || taken_also_ft) && sb < nb) taken_l |= df.live_in[sb];
        }
        slot_after = taken_l;
      }
      RegMask before_slot = (cur_l & ~(*out_esums)[slot_s].defs) | (*out_esums)[slot_s].uses;
      if (slot_in_struct && has_ft && blk_bp.seq_head_wraps[steps[s].insn_idx].flags.unchanging) {
        before_slot = ((slot_after & ~(*out_esums)[slot_s].defs) | (*out_esums)[slot_s].uses) |
                      df.live_in[b + 1];
      }
      (*out_live_after)[slot_s] = slot_after;
      (*out_live_after)[s] = before_slot;
      cur_l = (before_slot & ~(*out_esums)[s].defs) | (*out_esums)[s].uses;
      --rev;
      continue;
    }
    (*out_live_after)[s] = cur_l;
    RegMask step_uses = (*out_esums)[s].uses;
    if (!steps[s].in_slot && steps[s].pn->pattern.op == RtlOp::kUse && s + 2 < ns &&
        steps[s + 1].in_slot && !steps[s + 2].in_slot &&
        steps[s + 1].insn_idx == steps[s + 2].insn_idx &&
        IsReturnJumpPattern(steps[s + 2].pn->pattern)) {
      step_uses &= ~(*out_esums)[s + 1].defs;
    }
    cur_l = (cur_l & ~(*out_esums)[s].defs) | step_uses;
  }
}

void FlushNormalizedStage0BlockInsns(size_t b, const Stage0BlockParsed& bp_b,
                                     RtlControlFlowGraph* cfg) {
  bool any_dirty = false;
  for (size_t i = 0; i < bp_b.tops.size(); ++i) {
    if (!bp_b.dirty[i]) continue;
    any_dirty = true;
    if (bp_b.is_seq[i]) {
      RtlPatternAndNotes h_fmt = bp_b.seq_heads[i];
      if (bp_b.seq_head_wraps[i].op == RtlOp::kCallInsn) {
        h_fmt.reg_notes.clear();
        h_fmt.has_explicit_call_fusage = false;
        h_fmt.call_fusage.clear();
      }
      cfg->rpo_blocks[b].instructions[i] =
          RtlExpr::MakeSequence(
              {
                  RtlExpr::MakeInsnWrapper(bp_b.seq_head_wraps[i].op, bp_b.seq_head_wraps[i].flags,
                                           h_fmt),
                  RtlExpr::MakeInsnWrapper(bp_b.seq_slot_wraps[i].op, bp_b.seq_slot_wraps[i].flags,
                                           bp_b.seq_slots[i]),
              })
              .ToGccPrintRtlString();
    } else {
      cfg->rpo_blocks[b].instructions[i] = FormatInsnWithoutCallFusage(bp_b.tops[i]);
    }
  }
  if (any_dirty) {
    std::vector<std::pair<bool, std::vector<RtlExpr>>> saved_fusage(
        cfg->rpo_blocks[b].rtl_insns.size());
    for (size_t i = 0; i < cfg->rpo_blocks[b].rtl_insns.size(); ++i) {
      saved_fusage[i] = {cfg->rpo_blocks[b].rtl_insns[i].has_explicit_call_fusage,
                         cfg->rpo_blocks[b].rtl_insns[i].call_fusage};
    }
    cfg->rpo_blocks[b].SyncRtlInsnsFromInstructions();
    for (size_t i = 0; i < cfg->rpo_blocks[b].rtl_insns.size() && i < saved_fusage.size(); ++i) {
      if (saved_fusage[i].first && !cfg->rpo_blocks[b].rtl_insns[i].has_explicit_call_fusage) {
        cfg->rpo_blocks[b].rtl_insns[i].has_explicit_call_fusage = true;
        cfg->rpo_blocks[b].rtl_insns[i].call_fusage = std::move(saved_fusage[i].second);
      }
    }
  }
}

bool StripStage0RegDeadOnStep(Stage0BlockParsed* blk_parsed, Stage0StepRef* st, int regno) {
  auto& notes = st->pn->reg_notes;
  if (st->in_slot) {
    for (auto it = notes.begin(); it != notes.end(); ++it) {
      if (it->kind == RtlMachineMode::kRegDead && it->datum.IsConstInt() &&
          it->datum.int_val == 0) {
        notes.erase(it);
        blk_parsed->dirty[st->insn_idx] = true;
        return true;
      }
    }
    return false;
  }
  const size_t before = notes.size();
  notes.erase(std::remove_if(notes.begin(), notes.end(),
                             [regno](const RtlRegNote& n) {
                               return n.kind == RtlMachineMode::kRegDead && n.datum.IsReg() &&
                                      !n.datum.IsArgPointerReg() && n.datum.RegNo() == regno;
                             }),
              notes.end());
  if (notes.size() != before) {
    blk_parsed->dirty[st->insn_idx] = true;
    return true;
  }
  return false;
}

bool ExtractStage0SpMem(const RtlExpr& mem, int64_t* out_off, int64_t* out_sz) {
  if (mem.op != RtlOp::kMem || mem.flags.volatil || mem.children.size() != 1) return false;
  const int sz = MipsModeByteSize(mem.mode);
  if (sz != 1 && sz != 2 && sz != 4 && sz != 8) return false;
  const auto off = ExtractStackBaseOffset(mem.children[0], 29);
  if (!off.has_value() || *off < 0) return false;
  *out_off = *off;
  *out_sz = sz;
  return true;
}

bool Stage0ExprHasCallOp(const RtlExpr& expr) {
  bool found = false;
  expr.Visit([&](const RtlExpr& n) {
    if (n.op == RtlOp::kCall || n.op == RtlOp::kCallInsn) found = true;
  });
  return found;
}

HardRegElemSummary SummarizeStage0Step(const Stage0StepRef& st, const HardRegDataflowResult& df) {
  RegMask dummy = 0;
  const absl::btree_set<std::string> empty_jt;
  const bool force_call = st.is_seq && !st.in_slot && Stage0ExprHasCallOp(st.pn->pattern);
  return SummarizeHardRegSingleElem(*st.pn, force_call, df.gp64, df.fp64,
                                    /*is_unoptimized=*/false, empty_jt, &dummy);
}

const RtlExpr* ExtractStage0SingleSet(const RtlExpr& pat) {
  if (pat.IsSet()) return &pat;
  if (pat.op == RtlOp::kParallel) {
    const RtlExpr* found = nullptr;
    for (const RtlExpr& elem : pat.children) {
      if (elem.IsSet()) {
        if (found != nullptr) return nullptr;
        found = &elem;
      } else if (elem.op != RtlOp::kClobber && elem.op != RtlOp::kUse) {
        return nullptr;
      }
    }
    return found;
  }
  return nullptr;
}

bool HasStage0LibcallOrRetvalNote(const Stage0StepRef& st) {
  for (const RtlRegNote& n : st.pn->reg_notes) {
    if (n.kind == RtlMachineMode::kRegLibcall || n.kind == RtlMachineMode::kRegRetval) return true;
  }
  return false;
}

bool HasStage0OnlyUnpinnedReadsOfMask(const RtlExpr& pat, const HardRegDataflowResult& df, int hr,
                                      RtlMachineMode req_mode, HardRegMask hr_m) {
  if (pat.op == RtlOp::kUse) return false;
  bool ok = true;
  auto walk = [&](const auto& self, const RtlExpr& e, bool in_dst) -> void {
    if (!ok) return;
    if (e.op == RtlOp::kAsmOperands) {
      ok = false;
      return;
    }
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
      const RegMask em = HardRegBitMask(e.RegNo(), e.mode, df.gp64, df.fp64);
      if ((em & hr_m) != 0) {
        const bool compatible_subword_read =
            req_mode == RtlMachineMode::kSi &&
            (e.mode == RtlMachineMode::kQi || e.mode == RtlMachineMode::kHi);
        if (in_dst || e.RegNo() != hr || (e.mode != req_mode && !compatible_subword_read) ||
            e.flags.volatil || e.flags.integrated) {
          ok = false;
        }
      }
      return;
    }
    for (const RtlExpr& ch : e.children) self(self, ch, in_dst);
  };
  walk(walk, pat, /*in_dst=*/false);
  return ok;
}

bool IsSimpleUncondJumpSummaryPattern(const RtlExpr& pat) {
  return pat.IsSet() && pat.SetDest().op == RtlOp::kPc && pat.SetSrc().op == RtlOp::kLabelRef;
}

bool IsStage0ConstantReloadSrc(const RtlExpr& src) {
  return src.IsConstInt() || src.op == RtlOp::kConstDouble || src.op == RtlOp::kSymbolRef ||
         src.op == RtlOp::kLabelRef || src.op == RtlOp::kConst || src.op == RtlOp::kHigh;
}

bool Stage0ConstantAddrBaseP(const RtlExpr& e) {
  return e.op == RtlOp::kConstInt || e.op == RtlOp::kConstDouble || e.op == RtlOp::kSymbolRef ||
         e.op == RtlOp::kLabelRef || e.op == RtlOp::kConst ||
         (e.op == RtlOp::kLoSum && e.children.size() >= 2 && e.children[0].IsReg() &&
          e.children[0].RegNo() == 28);
}

const RtlExpr& Stage0UnwrapMemBaseOffset(const RtlExpr& raw_addr, int64_t* offset_accum) {
  const RtlExpr* cur = &raw_addr;
  while (true) {
    if (cur->op == RtlOp::kLoSum && cur->children.size() >= 2 && cur->children[0].IsReg() &&
        cur->children[0].RegNo() == 28) {
      cur = &cur->children[1];
      continue;
    }
    if ((cur->op == RtlOp::kConst || cur->op == RtlOp::kHigh) && !cur->children.empty()) {
      cur = &cur->children[0];
      continue;
    }
    if (cur->op == RtlOp::kPlus && cur->children.size() == 2 &&
        cur->children[1].op == RtlOp::kConstInt) {
      *offset_accum += cur->children[1].int_val;
      cur = &cur->children[0];
      continue;
    }
    break;
  }
  return *cur;
}

bool IsLiveGprCrossBankFprReloadStep(const std::vector<Stage0StepRef>& steps,
                                     const std::vector<HardRegElemSummary>& esums,
                                     const HardRegDataflowResult& df, size_t s, int r,
                                     RtlMachineMode m, HardRegMask rm, HardRegMask after_mask) {
  if (r < 32 || r >= 64 || (m != RtlMachineMode::kSf && m != RtlMachineMode::kDf) || s == 0) {
    return false;
  }
  for (size_t prev = s; prev > 0; --prev) {
    const size_t pi = prev - 1;
    const RtlExpr& ppat = steps[pi].pn->pattern;
    if (ppat.IsSet() && ppat.SetDest().IsReg() && !ppat.SetDest().flags.integrated &&
        ppat.SetDest().mode == m && ppat.SetDest().RegNo() == r && ppat.SetSrc().IsReg() &&
        ppat.SetSrc().mode == m && ppat.SetSrc().RegNo() >= 2 && ppat.SetSrc().RegNo() < 32) {
      const int gpr_r = ppat.SetSrc().RegNo();
      const RegMask gpr_m = HardRegBitMask(gpr_r, m, df.gp64, df.fp64);
      for (size_t k = pi + 1; k < s; ++k) {
        if (((esums[k].uses | esums[k].defs) & gpr_m) != 0) return false;
      }
      return (after_mask & gpr_m) != 0 &&
             !HasRegNote(steps[pi].pn->reg_notes, RtlMachineMode::kRegDead, gpr_r);
    }
    if (esums[pi].is_call || IsAnyControlTransferPattern(ppat) ||
        ((esums[pi].uses | esums[pi].defs) & rm) != 0) {
      return false;
    }
  }
  return false;
}

int64_t InferStage0EffectiveOutgoingArgsSize(const RtlControlFlowGraph& cfg,
                                             const HardRegDataflowResult& df,
                                             const std::vector<Stage0BlockParsed>& bp,
                                             bool found_b0_sp, int64_t frame_non_save_cap) {
  if (cfg.sideband.outgoing_args_size > 0) return cfg.sideband.outgoing_args_size;
  const int64_t min_reg_parm_bytes = df.gp64 ? 32 : 16;
  bool has_call = false;
  int64_t max_call_arg_bytes = 0;
  auto inspect_pat = [&](const RtlExpr& pat) {
    pat.Visit([&](const RtlExpr& n) {
      if (n.op == RtlOp::kCall) {
        has_call = true;
        if (n.children.size() >= 2 && n.children[1].IsConstInt()) {
          max_call_arg_bytes = std::max<int64_t>(max_call_arg_bytes, n.children[1].int_val);
        }
      }
    });
  };
  for (const Stage0BlockParsed& b : bp) {
    for (const Stage0StepRef& st : b.steps) inspect_pat(st.pn->pattern);
  }
  if (cfg.sideband.epilogue_delay_pattern.has_value() &&
      !cfg.sideband.epilogue_delay_pattern->empty()) {
    if (auto ep = ParsePatternAndNotes(*cfg.sideband.epilogue_delay_pattern); ep.ok()) {
      inspect_pat(ep->pattern);
    }
  }
  if (!has_call) return 0;
  if (max_call_arg_bytes > 0) {
    return std::max<int64_t>(min_reg_parm_bytes, (max_call_arg_bytes + 7) & ~int64_t{7});
  }
  return (!found_b0_sp || frame_non_save_cap >= min_reg_parm_bytes)
             ? min_reg_parm_bytes
             : std::max<int64_t>(0, frame_non_save_cap);
}

PostReloadFrameSlotClassification ClassifyStage0FrameSlots(
    const RtlControlFlowGraph& cfg, const HardRegDataflowResult& df,
    const std::vector<Stage0BlockParsed>& bp) {
  const size_t nb = bp.size();
  std::vector<std::vector<RtlPatternAndNotes>> parsed_blocks(nb);
  std::vector<uint64_t> live_in_masks(nb, 0);
  std::vector<bool> b0_in_slot;
  std::vector<bool> b0_annulled_head;
  for (size_t b = 0; b < nb; ++b) {
    if (b < df.live_in.size()) live_in_masks[b] = static_cast<uint64_t>(df.live_in[b]);
    parsed_blocks[b].reserve(bp[b].steps.size());
    for (const Stage0StepRef& st : bp[b].steps) {
      RtlPatternAndNotes pn = *st.pn;
      if (!pn.has_explicit_call_fusage && b < df.block_summaries.size() &&
          st.insn_idx < df.block_summaries[b].size()) {
        const HardRegInsnSummary& isum = df.block_summaries[b][st.insn_idx];
        const HardRegElemSummary* call_esum = nullptr;
        if (st.is_seq && !st.in_slot && isum.is_call_seq) {
          call_esum = &isum.head;
        } else if (!st.is_seq && isum.single.is_call) {
          call_esum = &isum.single;
        }
        if (call_esum != nullptr && call_esum->arg_fusage_uses != 0) {
          const RtlMachineMode gpr_m = df.gp64 ? RtlMachineMode::kDi : RtlMachineMode::kSi;
          for (int r = 4; r <= 7; ++r) {
            if ((call_esum->arg_fusage_uses & (RegMask{1} << r)) != 0) {
              pn.call_fusage.push_back(RtlExpr::MakeUse(RtlExpr::MakeReg(gpr_m, r)));
            }
          }
          for (int r = 44; r <= 47; ++r) {
            if ((call_esum->arg_fusage_uses & (RegMask{1} << r)) != 0) {
              pn.call_fusage.push_back(RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSf, r)));
            }
          }
        }
      }
      parsed_blocks[b].push_back(std::move(pn));
      if (b == 0) {
        b0_in_slot.push_back(st.in_slot);
        b0_annulled_head.push_back(st.is_seq && !st.in_slot &&
                                   bp[0].seq_head_wraps[st.insn_idx].flags.unchanging);
      }
    }
  }
  // Pre-compute outgoing args floor using `InferStage0EffectiveOutgoingArgsSize`
  // so `ClassifyPostReloadFrameSlots` applies the exact Stage 0 Zone-1 floor.
  PostReloadFrameSlotOptions pre_opts;
  pre_opts.live_in_masks = &live_in_masks;
  if (!b0_in_slot.empty()) {
    pre_opts.b0_step_in_slot = &b0_in_slot;
    pre_opts.b0_step_is_annulled_head = &b0_annulled_head;
  }
  const PostReloadFrameSlotClassification pre =
      ClassifyPostReloadFrameSlots(cfg, parsed_blocks, df.gp64, df.fp64, pre_opts);
  const int64_t eff_out = InferStage0EffectiveOutgoingArgsSize(cfg, df, bp, pre.found_sp_dec,
                                                               pre.min_prologue_save_off);
  if (eff_out == std::max<int64_t>(0, cfg.sideband.outgoing_args_size)) {
    return pre;
  }
  pre_opts.min_outgoing_args_override = eff_out;
  return ClassifyPostReloadFrameSlots(cfg, parsed_blocks, df.gp64, df.fp64, pre_opts);
}

}  // namespace stage0_internal

bool HasStage0DeletedSharedReturnMoveWitness(const RtlControlFlowGraph& cfg,
                                             const CompilationProfile& profile, int ret_hr,
                                             RtlMachineMode ret_mode) {
  const size_t n_blocks = cfg.rpo_blocks.size();
  if (n_blocks < 3) return false;
  const bool valid_gpr_ret =
      (ret_hr == 2 && (ret_mode == RtlMachineMode::kSi || ret_mode == RtlMachineMode::kDi));
  const bool valid_fpr_ret =
      (ret_hr == 32 && (ret_mode == RtlMachineMode::kSf || ret_mode == RtlMachineMode::kDf));
  if (!valid_gpr_ret && !valid_fpr_ret) return false;

  // Unpack Stage 0 `SEQUENCE` delay slots and normalize the exit block to
  // `(use (reg/i:<ret_mode> <ret_hr>))` so the pure-forward `SimulateGlobalAlloc`
  // H0-vs-H1 verifier (`post_reload_noop_model::RequiresSharedReturnNoopMove`,
  // `global.c:781-883, 951-975`) can analyze Stage 0 CFGs directly.
  RtlControlFlowGraph probe = cfg;
  probe.pass = RtlPassKind::kJump2;
  const std::string ret_use_str =
      RtlExpr::MakeUse(MakeGccHardReg(ret_mode, ret_hr, RtlFlags{.integrated = true}))
          .ToGccPrintRtlString();

  auto is_return_or_exit_use = [&](const RtlExpr& pat) -> bool {
    if (pat.op == RtlOp::kReturn) return true;
    if (pat.op == RtlOp::kParallel && !pat.children.empty() &&
        pat.children[0].op == RtlOp::kReturn) {
      return true;
    }
    if (pat.op == RtlOp::kUse && pat.children.size() == 1 && pat.children[0].IsHardReg() &&
        pat.children[0].flags.integrated && pat.children[0].RegNo() == ret_hr &&
        pat.children[0].mode == ret_mode) {
      return true;
    }
    return false;
  };

  for (size_t b = 0; b < n_blocks; ++b) {
    const RtlBasicBlock& src_blk = cfg.rpo_blocks[b];
    RtlBasicBlock& dst_blk = probe.rpo_blocks[b];
    std::vector<std::string> unpacked_insns;
    std::vector<std::pair<bool, std::vector<RtlExpr>>> unpacked_fusage;
    unpacked_insns.reserve(src_blk.instructions.size() + 1);
    unpacked_fusage.reserve(src_blk.instructions.size() + 1);

    for (size_t i = 0; i < src_blk.instructions.size(); ++i) {
      const bool has_fu =
          i < src_blk.rtl_insns.size() && src_blk.rtl_insns[i].has_explicit_call_fusage;
      const std::vector<RtlExpr> fu =
          has_fu ? src_blk.rtl_insns[i].call_fusage : std::vector<RtlExpr>{};
      auto parsed = ParsePatternAndNotes(src_blk.instructions[i]);
      if (!parsed.ok()) {
        unpacked_insns.push_back(src_blk.instructions[i]);
        unpacked_fusage.emplace_back(has_fu, fu);
        continue;
      }
      if (parsed->pattern.op == RtlOp::kSequence && parsed->pattern.children.size() == 2 &&
          !parsed->pattern.children[0].children.empty() &&
          !parsed->pattern.children[1].children.empty()) {
        auto h_pn = RtlPatternAndNotes::FromSequenceSubInsn(parsed->pattern.children[0]);
        auto s_pn = RtlPatternAndNotes::FromSequenceSubInsn(parsed->pattern.children[1]);
        if (h_pn.ok() && s_pn.ok()) {
          const bool annulled_head = parsed->pattern.children[0].flags.unchanging;
          const bool is_call_head = parsed->pattern.children[0].op == RtlOp::kCallInsn;
          if (!annulled_head) {
            unpacked_insns.push_back(s_pn->ToGccPrintRtlString());
            unpacked_fusage.emplace_back(false, std::vector<RtlExpr>{});
          }
          unpacked_insns.push_back(h_pn->ToGccPrintRtlString());
          unpacked_fusage.emplace_back(is_call_head && has_fu,
                                       is_call_head ? fu : std::vector<RtlExpr>{});
          continue;
        }
      }
      unpacked_insns.push_back(src_blk.instructions[i]);
      unpacked_fusage.emplace_back(has_fu, fu);
    }

    if (b + 1 == n_blocks) {
      // Normalize exit block: strip return/return_internal and ensure a single
      // `(use (reg/i:<ret_mode> <ret_hr>))` matches `MatchSharedReturnExitStructure`.
      bool exit_only_return_or_use = true;
      for (const std::string& s : unpacked_insns) {
        auto p = ParsePatternAndNotes(s);
        if (!p.ok()) {
          exit_only_return_or_use = false;
          break;
        }
        if (p->pattern.op == RtlOp::kNote || is_return_or_exit_use(p->pattern)) {
          continue;
        }
        exit_only_return_or_use = false;
        break;
      }
      if (exit_only_return_or_use) {
        unpacked_insns = {ret_use_str};
        unpacked_fusage = {{false, {}}};
      }
    } else if (b + 2 == n_blocks && !unpacked_insns.empty()) {
      // If `ReconstructPostDbrHardRegLivenessAndReturnUse` already placed a
      // `(use (reg/i:<ret_mode> <ret_hr>))` at the tail of `exit_b - 1`, strip
      // it so `MatchSharedReturnExitStructure` sees the return-setting tail.
      while (!unpacked_insns.empty()) {
        auto p = ParsePatternAndNotes(unpacked_insns.back());
        if (p.ok() && p->pattern.op == RtlOp::kUse && p->pattern.children.size() == 1 &&
            p->pattern.children[0].IsHardReg() && p->pattern.children[0].flags.integrated &&
            p->pattern.children[0].RegNo() == ret_hr && p->pattern.children[0].mode == ret_mode) {
          unpacked_insns.pop_back();
          unpacked_fusage.pop_back();
          continue;
        }
        break;
      }
    }

    dst_blk.instructions = std::move(unpacked_insns);
    dst_blk.SyncRtlInsnsFromInstructions();
    for (size_t k = 0; k < unpacked_fusage.size() && k < dst_blk.rtl_insns.size(); ++k) {
      if (unpacked_fusage[k].first) {
        dst_blk.rtl_insns[k].has_explicit_call_fusage = true;
        dst_blk.rtl_insns[k].call_fusage = std::move(unpacked_fusage[k].second);
      }
    }
  }
  return post_reload_noop_model::RequiresSharedReturnNoopMove(probe, profile, ret_hr, ret_mode);
}

bool MaybeInsertStage0DeadLoopCombineUse(RtlControlFlowGraph* cfg, const HardRegDataflowResult& df,
                                         const CompilationProfile& profile) {
  using RegMask = HardRegMask;
  const size_t n_blocks = cfg->rpo_blocks.size();
  if (n_blocks < 2) return false;
  const ParsedCompilerFlags flags = ParseCompilationProfileFlags(profile);
  const MachineModel machine_model = MachineModel::FromProfile(profile);
  // Derive MIPS register allocation classes and call-used sets from
  // `mips_reg_alloc_common` (`config/mips/mips.h:1186-1210, 1421-1432`,
  // `local-alloc.c:2158-2182` natural order `0..kMipsNaturalAllocOrderCount-1`).
  const MipsTargetConfig target_cfg = ExtractMipsTargetConfig(flags);
  const HardRegSet gr_regs = RegClassContents(MipsRegClass::kGrRegs);
  const HardRegSet fp_regs = RegClassContents(MipsRegClass::kFpRegs);
  const HardRegSet fixed_regs = FixedRegSet(target_cfg);
  const HardRegSet call_used_regs = CallUsedRegSet(target_cfg);

  auto build_reg_order = [&](const HardRegSet& cls_regs, bool include_callee_saved) {
    std::vector<int> order;
    for (int hr = 0; hr < kMipsNaturalAllocOrderCount; ++hr) {
      if (cls_regs.TestBit(hr) && !fixed_regs.TestBit(hr) && call_used_regs.TestBit(hr)) {
        order.push_back(hr);
      }
    }
    if (include_callee_saved) {
      for (int hr = 0; hr < kMipsNaturalAllocOrderCount; ++hr) {
        if (cls_regs.TestBit(hr) && !fixed_regs.TestBit(hr) && !call_used_regs.TestBit(hr)) {
          order.push_back(hr);
        }
      }
    }
    return order;
  };
  const std::vector<int> caller_gpr_order =
      build_reg_order(gr_regs, /*include_callee_saved=*/false);
  const std::vector<int> all_gpr_alloc_order =
      build_reg_order(gr_regs, /*include_callee_saved=*/true);
  const std::vector<int> caller_fpr_order =
      build_reg_order(fp_regs, /*include_callee_saved=*/false);
  const std::vector<int> all_fpr_alloc_order =
      build_reg_order(fp_regs, /*include_callee_saved=*/true);

  std::vector<bool> is_natural_loop_header(n_blocks, false);
  for (size_t u = 0; u < n_blocks; ++u) {
    for (size_t h : cfg->rpo_blocks[u].successors) {
      if (h >= 1 && h <= u && h < n_blocks && cfg->rpo_blocks[h].has_label) {
        is_natural_loop_header[h] = true;
      }
    }
  }

  RegMask global_multiblock_mask = 0;
  RegMask global_touched_mask = 0;
  std::vector<RegMask> block_touched(n_blocks, 0);
  for (size_t b = 0; b < n_blocks; ++b) {
    global_multiblock_mask |= df.live_in[b];
    for (const HardRegInsnSummary& isum : df.block_summaries[b]) {
      if (!isum.valid) continue;
      block_touched[b] |= isum.is_sequence
                              ? (isum.head.uses | isum.head.defs | isum.slot.uses | isum.slot.defs)
                              : (isum.single.uses | isum.single.defs);
    }
    global_touched_mask |= block_touched[b];
  }

  auto expr_has_call_or_volatile = [](const RtlExpr& expr) -> bool {
    bool bad = false;
    expr.Visit([&](const RtlExpr& n) {
      if (n.op == RtlOp::kCall || n.op == RtlOp::kCallInsn || n.op == RtlOp::kUnspecVolatile ||
          ((n.op == RtlOp::kMem || n.op == RtlOp::kAsmOperands) && n.flags.volatil)) {
        bad = true;
      }
    });
    return bad;
  };

  bool any_inserted = false;
  for (size_t b = 1; b < n_blocks; ++b) {
    if (!is_natural_loop_header[b]) continue;
    const auto& sums = df.block_summaries[b];
    for (size_t i = 0; i < sums.size(); ++i) {
      const HardRegInsnSummary& isum = sums[i];
      if (!isum.valid || isum.is_sequence || isum.single.is_call || isum.single.is_note_or_pseudo ||
          !isum.top_pn.pattern.IsSet() || !isum.top_pn.pattern.SetDest().IsReg() ||
          isum.top_pn.pattern.SetDest().IsArgPointerReg() ||
          expr_has_call_or_volatile(isum.top_pn.pattern.SetSrc())) {
        continue;
      }
      const int r = isum.top_pn.pattern.SetDest().RegNo();
      const RtlMachineMode r_mode = isum.top_pn.pattern.SetDest().mode;
      const bool is_gpr = gr_regs.TestBit(r) && !fixed_regs.TestBit(r) && call_used_regs.TestBit(r);
      const bool is_fpr = fp_regs.TestBit(r) && !fixed_regs.TestBit(r) && call_used_regs.TestBit(r);
      if (!is_gpr && !is_fpr) continue;
      const std::vector<int>& caller_order = is_gpr ? caller_gpr_order : caller_fpr_order;
      const std::vector<int>& all_order = is_gpr ? all_gpr_alloc_order : all_fpr_alloc_order;
      auto caller_it = std::find(caller_order.begin(), caller_order.end(), r);
      const int caller_idx = (caller_it != caller_order.end())
                                 ? static_cast<int>(caller_it - caller_order.begin())
                                 : -1;
      if (caller_idx <= 0) continue;
      if (!HardRegnoModeOk(r, RegModeInfo{.mode = r_mode}, target_cfg)) continue;
      const int r_span = std::max(1, MipsHardRegNregs(r, r_mode, df.gp64, df.fp64));
      RegMask r_mask = 0;
      for (int w = 0; w < r_span; ++w) r_mask |= (RegMask{1} << (r + w));
      if (((df.live_in[b] | df.live_out[b]) & r_mask) != 0 || (isum.single.uses & r_mask) != 0) {
        continue;
      }
      bool used_before_i = false;
      for (size_t k = 0; k < i; ++k) {
        if (!sums[k].valid) continue;
        const RegMask k_mask =
            sums[k].is_sequence
                ? (sums[k].head.uses | sums[k].head.defs | sums[k].slot.uses | sums[k].slot.defs)
                : (sums[k].single.uses | sums[k].single.defs);
        if ((k_mask & r_mask) != 0) {
          used_before_i = true;
          break;
        }
      }
      if (used_before_i) continue;
      bool read_after_i = false;
      bool crosses_call_in_b = false;
      size_t last_use_k = i;
      for (size_t k = i + 1; k < sums.size(); ++k) {
        if (!sums[k].valid) continue;
        const RegMask k_uses =
            sums[k].is_sequence ? (sums[k].head.uses | sums[k].slot.uses) : sums[k].single.uses;
        const RegMask k_defs =
            sums[k].is_sequence ? (sums[k].head.defs | sums[k].slot.defs) : sums[k].single.defs;
        if ((k_uses & r_mask) != 0) {
          read_after_i = true;
          last_use_k = k;
        }
        if ((k_defs & r_mask) != 0) break;
      }
      if (!read_after_i) continue;
      for (size_t k = i + 1; k < last_use_k; ++k) {
        if (sums[k].valid && ((sums[k].is_sequence && sums[k].is_call_seq) ||
                              (!sums[k].is_sequence && sums[k].single.is_call))) {
          crosses_call_in_b = true;
          break;
        }
      }
      if (crosses_call_in_b) continue;
      bool touched_outside_b = false;
      for (size_t ob = 0; ob < n_blocks; ++ob) {
        if (ob != b && (block_touched[ob] & r_mask) != 0) {
          touched_outside_b = true;
          break;
        }
      }
      if (touched_outside_b) continue;

      const RegMask b_busy = df.live_in[b] | df.live_out[b] | block_touched[b];
      bool has_earlier_free_reg_in_b = false;
      for (int idx = 0; idx < caller_idx; ++idx) {
        const int free_r = caller_order[static_cast<size_t>(idx)];
        if (!HardRegnoModeOk(free_r, RegModeInfo{.mode = r_mode}, target_cfg)) continue;
        RegMask free_mask = 0;
        for (int w = 0; w < r_span; ++w) free_mask |= (RegMask{1} << (free_r + w));
        if ((b_busy & free_mask) == 0 && (global_touched_mask & free_mask) != 0) {
          has_earlier_free_reg_in_b = true;
          break;
        }
      }
      if (!has_earlier_free_reg_in_b) continue;

      bool higher_reg_is_multiblock = false;
      auto all_it = std::find(all_order.begin(), all_order.end(), r);
      for (auto it = (all_it != all_order.end()) ? (all_it + 1) : all_order.end();
           it != all_order.end(); ++it) {
        if (*it == kFramePointerRegnum && cfg->sideband.frame_pointer_needed) continue;
        if ((global_multiblock_mask & (RegMask{1} << *it)) != 0) {
          higher_reg_is_multiblock = true;
          break;
        }
      }
      if (!higher_reg_is_multiblock) continue;

      // Mirrors `combine.c:10831-10846` (`distribute_notes`) and `sched.c:1382`
      // (`result_ready_cost`): under `sched2`, an independent leading insn with
      // `result_ready_cost > 1` (load, FP op, multiply/divide) outranks the
      // 1-cycle `(use (reg:M r))` death marker.
      size_t insert_idx = 0;
      if (flags.RunsSched2() && i >= 1 && !sums.empty() && sums[0].valid && !sums[0].is_sequence &&
          ((sums[0].single.uses | sums[0].single.defs) & r_mask) == 0 &&
          machine_model.ResultReadyCost(sums[0].top_pn, Phase::kSched2) > 1) {
        insert_idx = 1;
      }
      RtlPatternAndNotes dead_use_pn;
      dead_use_pn.pattern = RtlExpr::MakeUse(MakeGccHardReg(r_mode, r));
      // Mirror `flow.c:2507-2550` and `sched.c:2855` (`attach_deaths`).
      if (flags.opt_level > 0) {
        dead_use_pn.reg_notes.push_back(RtlRegNote{
            .kind = RtlMachineMode::kRegDead,
            .list_op = RtlOp::kExprList,
            .datum = MakeGccHardReg(r_mode, r),
        });
      }
      const std::string use_str = FormatInsnWithoutCallFusage(dead_use_pn);
      cfg->rpo_blocks[b].instructions.insert(
          cfg->rpo_blocks[b].instructions.begin() + static_cast<ptrdiff_t>(insert_idx), use_str);
      cfg->rpo_blocks[b].SyncRtlInsnsFromInstructions();
      any_inserted = true;
      break;
    }
  }
  return any_inserted;
}

void NormalizeStage0PostReloadRegNotes(RtlControlFlowGraph* cfg, const HardRegDataflowResult& df,
                                       const CompilationProfile& profile,
                                       bool strip_jump2_consumed_deaths) {
  using RegMask = HardRegMask;
  const ParsedCompilerFlags flags = ParseCompilationProfileFlags(profile);
  const size_t nb = cfg->rpo_blocks.size();
  std::vector<stage0_internal::Stage0BlockParsed> bp;
  stage0_internal::ParseStage0Blocks(*cfg, &bp);

  const PostReloadFrameSlotClassification frame_slots =
      stage0_internal::ClassifyStage0FrameSlots(*cfg, df, bp);
  const bool found_b0_sp = frame_slots.found_sp_dec;
  const size_t b0_sp_step = frame_slots.sp_dec_idx;
  const absl::btree_set<size_t>& prologue_save_steps = frame_slots.prologue_save_indices;
  const absl::btree_set<int64_t>& caller_save_offsets = frame_slots.caller_save_offsets;
  const absl::btree_set<int64_t>& proven_spill_offsets = frame_slots.proven_reload_spill_offsets;

  const stage0_internal::Stage0MemEquivLayout mem_equiv_layout =
      (flags.opt_level > 0) ? stage0_internal::ComputeStage0MemEquivLayout(
                                  *cfg, df, flags, bp, found_b0_sp, b0_sp_step, prologue_save_steps,
                                  caller_save_offsets, proven_spill_offsets)
                            : stage0_internal::Stage0MemEquivLayout{};

  absl::btree_map<int64_t, std::vector<bool>> spill_live_out;
  for (int64_t off : proven_spill_offsets) {
    std::vector<bool> lin(nb, false);
    std::vector<bool> lout(nb, false);
    bool chg = true;
    while (chg) {
      chg = false;
      for (size_t rev_b = nb; rev_b > 0; --rev_b) {
        const size_t b = rev_b - 1;
        bool out_val = false;
        for (size_t succ : cfg->rpo_blocks[b].successors) {
          if (succ < nb && lin[succ]) out_val = true;
        }
        lout[b] = out_val;
        bool cur = out_val;
        for (size_t rev_s = bp[b].steps.size(); rev_s > 0; --rev_s) {
          const RtlExpr& pat = bp[b].steps[rev_s - 1].pn->pattern;
          int64_t moff = 0, msz = 0;
          if (pat.IsSet() && stage0_internal::ExtractStage0SpMem(pat.SetDest(), &moff, &msz) &&
              moff == off) {
            cur = false;
          } else if (pat.IsSet() &&
                     stage0_internal::ExtractStage0SpMem(pat.SetSrc(), &moff, &msz) &&
                     moff == off) {
            cur = true;
          }
        }
        if (cur != lin[b]) {
          lin[b] = cur;
          chg = true;
        }
      }
    }
    spill_live_out[off] = std::move(lout);
  }

  std::vector<std::vector<HardRegElemSummary>> all_esums(nb);
  std::vector<std::vector<RegMask>> all_live_after(nb);
  for (size_t b = 0; b < nb; ++b) {
    stage0_internal::ComputeStage0BlockLiveAfterSteps(*cfg, df, b, bp[b], &all_esums[b],
                                                      &all_live_after[b]);
  }

  for (size_t b = 0; b < nb; ++b) {
    const auto& esums = all_esums[b];
    const auto& live_after_step = all_live_after[b];
    absl::btree_set<int> block_use_regs;
    for (const stage0_internal::Stage0StepRef& st : bp[b].steps) {
      if (st.pn->pattern.op == RtlOp::kUse && st.pn->pattern.children.size() == 1 &&
          st.pn->pattern.children[0].IsReg()) {
        const int ur = st.pn->pattern.children[0].RegNo();
        const int nw = MipsHardRegNregs(ur, st.pn->pattern.children[0].mode, df.gp64, df.fp64);
        for (int w = 0; w < nw; ++w) block_use_regs.insert(ur + w);
      }
    }

    RegMask block_fp_spill_regs = 0;
    stage0_internal::NormalizeStage0MdOutputReloadNotes(*cfg, df, flags.opt_level > 0, b, esums,
                                                        live_after_step, block_use_regs, &bp);
    stage0_internal::NormalizeStage0FprInputReloadNotes(*cfg, df, b, esums, live_after_step, &bp,
                                                        &block_fp_spill_regs);
    stage0_internal::NormalizeStage0FprOutputReloadNotes(
        *cfg, df, flags.RunsSched2(), b, esums, live_after_step, prologue_save_steps,
        proven_spill_offsets, &bp, &block_fp_spill_regs);
    if (flags.opt_level > 0 && !flags.RunsSched2()) {
      stage0_internal::StripInheritedCrossBankFpReloadDeadNotesImpl(df, esums, live_after_step,
                                                                    &bp[b]);
    }
    stage0_internal::NormalizeStage0MovstrsiAndCseFprReloadNotes(
        df, flags.flag_expensive_optimizations, b, esums, live_after_step, &bp);
    stage0_internal::NormalizeStage0SpillAndCallerSaveNotes(
        *cfg, df, flags, b, found_b0_sp, b0_sp_step, prologue_save_steps, caller_save_offsets,
        proven_spill_offsets, spill_live_out, esums, live_after_step, &bp[b], &block_fp_spill_regs);
    stage0_internal::StripDiEarlyclobberOutputReloadDeadNotes(df, b, esums, live_after_step,
                                                              block_use_regs, &bp);

    if (flags.opt_level > 0) {
      stage0_internal::AttachStage0SplitLocalToGlobalRmwRegDeadNotes(
          *cfg, df, profile, b, bp, esums, live_after_step, caller_save_offsets,
          proven_spill_offsets, &bp[b]);
      stage0_internal::StripProvenFpSpillConstDoubleDeadNotes(df, b, block_fp_spill_regs, esums,
                                                              live_after_step, &bp[b]);
    }
  }

  if (flags.opt_level > 0) {
    stage0_internal::RestoreInheritedMdOutputSpillDeadNotesImpl(df, all_esums, &bp);
  }

  if (flags.opt_level > 0 && !bp.empty()) {
    // Mirrors `toplev.c:3096-3103`, `function.c:5516-5537`, and
    // `sched.c:3532-3585`: prologue callee-saved saves never carry `REG_DEAD`.
    for (size_t s : prologue_save_steps) {
      if (s >= bp[0].steps.size()) continue;
      auto& notes = bp[0].steps[s].pn->reg_notes;
      const size_t before = notes.size();
      notes.erase(
          std::remove_if(notes.begin(), notes.end(),
                         [](const RtlRegNote& n) { return n.kind == RtlMachineMode::kRegDead; }),
          notes.end());
      if (notes.size() != before) bp[0].dirty[bp[0].steps[s].insn_idx] = true;
    }
  }

  if (flags.opt_level > 0) {
    const MachineModel mm = MachineModel::FromProfile(profile);
    std::vector<std::vector<size_t>> block_preds(nb);
    for (size_t src_b = 0; src_b < nb; ++src_b) {
      stage0_internal::ForEachStage0CfgSucc(cfg->rpo_blocks[src_b], nb, [&](size_t succ) {
        if (std::find(block_preds[succ].begin(), block_preds[succ].end(), src_b) ==
            block_preds[succ].end()) {
          block_preds[succ].push_back(src_b);
        }
      });
    }
    // Reverse RPO order (`toplev.c:3048-3052` before `toplev.c:3140-3142`).
    for (size_t b = nb; b-- > 0;) {
      stage0_internal::SynthesizeStage0MemRegEquivNotesForBlock(
          *cfg, df, flags, mm, mem_equiv_layout, b, found_b0_sp, b0_sp_step, prologue_save_steps,
          caller_save_offsets, proven_spill_offsets, bp, all_esums, all_live_after, block_preds,
          &bp[b]);
    }
  }

  if (strip_jump2_consumed_deaths && flags.opt_level > 0 &&
      (cfg->pass == RtlPassKind::kDbr || cfg->pass == RtlPassKind::kJump2)) {
    stage0_internal::StripStage0Jump2NoopMoveConsumedDeathsImpl(*cfg, df.gp64, df.fp64, all_esums,
                                                                all_live_after, &bp);
  }

  for (size_t b = 0; b < nb; ++b) {
    stage0_internal::FlushNormalizedStage0BlockInsns(b, bp[b], cfg);
  }
}

void StripStage0Jump2NoopMoveConsumedDeaths(RtlControlFlowGraph* cfg,
                                            const HardRegDataflowResult& df,
                                            const CompilationProfile& profile) {
  if (cfg == nullptr || cfg->rpo_blocks.empty() || IsUnoptimizedProfile(&profile)) return;
  const ParsedCompilerFlags flags = ParseCompilationProfileFlags(profile);
  if (flags.opt_level <= 0 ||
      (cfg->pass != RtlPassKind::kDbr && cfg->pass != RtlPassKind::kJump2)) {
    return;
  }
  const size_t nb = cfg->rpo_blocks.size();
  std::vector<stage0_internal::Stage0BlockParsed> bp;
  stage0_internal::ParseStage0Blocks(*cfg, &bp);
  std::vector<std::vector<HardRegElemSummary>> all_esums(nb);
  std::vector<std::vector<HardRegMask>> all_live_after(nb);
  for (size_t b = 0; b < nb; ++b) {
    stage0_internal::ComputeStage0BlockLiveAfterSteps(*cfg, df, b, bp[b], &all_esums[b],
                                                      &all_live_after[b]);
  }
  stage0_internal::StripStage0Jump2NoopMoveConsumedDeathsImpl(*cfg, df.gp64, df.fp64, all_esums,
                                                              all_live_after, &bp);
  for (size_t b = 0; b < nb; ++b) {
    stage0_internal::FlushNormalizedStage0BlockInsns(b, bp[b], cfg);
  }
}

}  // namespace rom_nom_nom::lifter::sched_model
