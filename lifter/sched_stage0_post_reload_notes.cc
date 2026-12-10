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

// Matches plain `(mem [sp+off])` or `(zero_extend|sign_extend (mem:QI|HI [sp+off]))`
// produced when `reload` substitutes a subword spill slot directly into an
// extending load (`reload1.c:2941-2970`, `config/mips/mips.md`).
const RtlExpr* ExtractStage0SpillReadMem(const RtlExpr& expr, int64_t* out_off, int64_t* out_sz,
                                         bool* out_extended = nullptr) {
  if (out_extended != nullptr) *out_extended = false;
  if (ExtractStage0SpMem(expr, out_off, out_sz)) return &expr;
  if ((expr.op == RtlOp::kZeroExtend || expr.op == RtlOp::kSignExtend) &&
      expr.children.size() == 1 && ExtractStage0SpMem(expr.children[0], out_off, out_sz)) {
    if (out_extended != nullptr) *out_extended = true;
    return &expr.children[0];
  }
  return nullptr;
}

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

// Mirrors `reload1.c:2352, 5186-5356, 6217-6437, 6582-6636` (`alter_reg`,
// `choose_reload_regs` / `find_equiv_reg` inheritance, `emit_reload_insns`) +
// `config/mips/mips.h:1649-1651, 1734-1760` + `config/mips/mips.c:5582-5629`
// (`mips_secondary_reload_class`): when an `SImode` or `DImode` `HI`/`LO`
// multiply/highpart producer's secondary output reload
// `s1 = (set (reg:M R) (reg:M 64|65))` + primary spill store
// `s2 = (set (mem:M [sp/fp+off]) (reg:M R))` (never read anywhere in the CFG)
// is inherited either:
//   (a) via a reload copy `mv = (set (reg:M R_in) (reg:M R))` feeding a
//       matching-operand consumer `use` (reading and writing `R_in`), or
//   (b) directly by a later consumer `use` reading `R` where `R` dies at `use`
//       (including conditional-branch and non-writeback RMW consumers),
// strip `(REG_DEAD R)` off `max(s2, mv)` / `use` and attach/replace with
// `(REG_DEAD (mem:M [sp/fp+off]))` on `use` so `sched.c:2095-2102` preserves
// the `s2 -> use` dependence.
void RestoreInheritedMdOutputSpillDeadNotesImpl(
    const RtlControlFlowGraph& cfg, const HardRegDataflowResult& df,
    const absl::btree_set<size_t>& prologue_save_steps, int64_t eff_outgoing_args,
    int min_prologue_save_off, const std::vector<std::vector<HardRegElemSummary>>& all_esums,
    const std::vector<std::vector<RegMask>>& all_live_after,
    std::vector<Stage0BlockParsed>* bp_ptr) {
  if (min_prologue_save_off <= 0) return;
  auto& bp = *bp_ptr;
  const size_t n_blocks = bp.size();
  const int expected_base = cfg.sideband.frame_pointer_needed ? 30 : 29;

  bool has_any_call = false;
  for (size_t b = 0; b < n_blocks && !has_any_call; ++b) {
    for (const HardRegElemSummary& es : all_esums[b]) {
      if (es.is_call) {
        has_any_call = true;
        break;
      }
    }
  }

  auto extract_stack_disp = [expected_base](const RtlExpr& mem, int* out_base, int64_t* out_off,
                                            int64_t* out_sz) -> bool {
    if (!mem.IsMem() || mem.children.empty()) return false;
    const int sz = StackSlotModeByteSize(mem.mode);
    if (sz <= 0) return false;
    const std::optional<int64_t> off = ExtractStackBaseOffset(mem.children[0], expected_base);
    if (!off.has_value()) return false;
    *out_base = expected_base;
    *out_off = *off;
    *out_sz = sz;
    return true;
  };
  auto is_valid_gpr_for_mode = [&](int r, RtlMachineMode mode) -> bool {
    if (!df.gp64 && mode == RtlMachineMode::kDi) {
      return r >= 2 && r <= 24 && (r % 2) == 0;
    }
    if (cfg.sideband.frame_pointer_needed && r == 30) {
      return false;
    }
    return r >= 2 && r <= 30 && r != 26 && r != 27 && r != 28 && r != 29;
  };
  auto is_matching_md_producer = [&](const RtlExpr& pat, RtlMachineMode mode, int md_r) -> bool {
    if (pat.op != RtlOp::kParallel || pat.children.empty() || !pat.children[0].IsSet()) {
      return false;
    }
    const RtlExpr& dst = pat.children[0].SetDest();
    const RtlExpr& src = pat.children[0].SetSrc();
    if (!dst.IsHardReg() || dst.mode != mode || dst.RegNo() != md_r) {
      return false;
    }
    if (!df.gp64 && mode == RtlMachineMode::kDi) {
      return md_r == 64 && src.op == RtlOp::kMult;
    }
    return (md_r == 65 && src.op == RtlOp::kMult) || (md_r == 64 && src.op == RtlOp::kTruncate);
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
  auto expr_writes_stack_slot = [&](const RtlExpr& pat, int base, int64_t off, int64_t sz) -> bool {
    auto check_set = [&](const RtlExpr& s) -> bool {
      if (!s.IsSet() || !s.SetDest().IsMem()) return false;
      int b_reg = -1;
      int64_t o = 0;
      int64_t w = 0;
      return extract_stack_disp(s.SetDest(), &b_reg, &o, &w) && b_reg == base && o < off + sz &&
             off < o + w;
    };
    if (pat.IsSet()) return check_set(pat);
    if (pat.IsParallel()) {
      for (const RtlExpr& ch : pat.children) {
        if (check_set(ch)) return true;
      }
    }
    return false;
  };
  auto is_pre_use_boundary = [](const RtlExpr& pat) -> bool {
    return pat.op == RtlOp::kCodeLabel || pat.op == RtlOp::kBarrier || pat.op == RtlOp::kReturn ||
           pat.op == RtlOp::kAddrVec || pat.op == RtlOp::kAddrDiffVec;
  };

  for (size_t b = 0; b < n_blocks; ++b) {
    auto& steps = bp[b].steps;
    const auto& esums = all_esums[b];
    const auto& live_after_step = all_live_after[b];
    const size_t ns = steps.size();
    for (size_t s1_idx = 1; s1_idx < ns; ++s1_idx) {
      const RtlExpr& s1 = steps[s1_idx].pn->pattern;
      if (!s1.IsSet() || !s1.SetDest().IsHardReg() || s1.SetDest().flags.integrated ||
          !s1.SetSrc().IsHardReg() || s1.SetDest().mode != s1.SetSrc().mode) {
        continue;
      }
      const RtlMachineMode mode = s1.SetDest().mode;
      if (mode != RtlMachineMode::kSi && mode != RtlMachineMode::kDi) continue;
      const int md_r = s1.SetSrc().RegNo();
      if (md_r != 64 && md_r != 65) continue;
      if (!df.gp64 && mode == RtlMachineMode::kDi && md_r != 64) continue;
      const int src_reg = s1.SetDest().RegNo();
      if (!is_valid_gpr_for_mode(src_reg, mode)) continue;

      const bool is_two_word_di = (!df.gp64 && mode == RtlMachineMode::kDi);
      const RegMask md_mask = HardRegBitMask(md_r, mode, df.gp64, df.fp64);
      bool has_prior_md_prod = false;
      for (size_t rev = s1_idx; rev > 0; --rev) {
        const size_t k = rev - 1;
        if (is_matching_md_producer(steps[k].pn->pattern, mode, md_r)) {
          has_prior_md_prod = true;
          break;
        }
        if (esums[k].is_call || IsAnyControlTransferPattern(steps[k].pn->pattern)) break;
        bool writes_md = false;
        steps[k].pn->pattern.Visit([&](const RtlExpr& n) {
          auto matches_md = [&](const RtlExpr& r) {
            return r.IsHardReg() &&
                   (HardRegBitMask(r.RegNo(), r.mode, df.gp64, df.fp64) & md_mask) != 0;
          };
          if (n.IsSet() && matches_md(n.SetDest())) {
            writes_md = true;
          } else if (n.op == RtlOp::kClobber && !n.children.empty() && matches_md(n.children[0])) {
            writes_md = true;
          }
        });
        if (writes_md) break;
      }
      if (!has_prior_md_prod) continue;

      const RegMask src_m = HardRegBitMask(src_reg, mode, df.gp64, df.fp64);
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
        if (s2_idx >= ns && !(b == 0 && prologue_save_steps.contains(k)) && kpat.IsSet() &&
            kpat.SetDest().IsMem() && !kpat.SetDest().flags.in_struct &&
            !kpat.SetDest().flags.volatil && kpat.SetDest().mode == mode &&
            kpat.SetSrc().IsHardReg() && kpat.SetSrc().mode == mode &&
            kpat.SetSrc().RegNo() == src_reg &&
            extract_stack_disp(kpat.SetDest(), &b_tmp, &off_tmp, &sz_tmp) && off_tmp >= 0 &&
            off_tmp + sz_tmp <= min_prologue_save_off &&
            (off_tmp % kMipsSpillSlotBucketBytes) == (kMipsSpillSlotBucketBytes - sz_tmp) &&
            !(has_any_call && off_tmp < eff_outgoing_args) &&
            !(cfg.sideband.outgoing_args_size > 0 && off_tmp < cfg.sideband.outgoing_args_size)) {
          s2_idx = k;
          s2_base = b_tmp;
          s2_off = off_tmp;
          s2_sz = sz_tmp;
          continue;
        }
        if (mv_idx >= ns && kpat.IsSet() && kpat.SetDest().IsHardReg() &&
            !kpat.SetDest().flags.integrated && kpat.SetDest().mode == mode &&
            kpat.SetSrc().IsHardReg() && kpat.SetSrc().mode == mode &&
            kpat.SetSrc().RegNo() == src_reg && kpat.SetDest().RegNo() != src_reg) {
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
      if (s2_idx >= ns) continue;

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

      // Path (a): copy-inherited via `mv = (set (reg:M r_in) (reg:M src_reg))`
      // feeding a matching-operand RMW consumer of `r_in`.
      bool handled_copy_inherit = false;
      if (mv_idx < ns && is_valid_gpr_for_mode(r_in, mode)) {
        const size_t last_reader = std::max(s2_idx, mv_idx);
        const RegMask rin_m = HardRegBitMask(r_in, mode, df.gp64, df.fp64);
        bool rin_clean_before_store = true;
        for (size_t m = mv_idx + 1; m <= s2_idx; ++m) {
          if (esums[m].is_call || IsAnyControlTransferPattern(steps[m].pn->pattern) ||
              ((esums[m].uses | esums[m].defs) & rin_m) != 0) {
            rin_clean_before_store = false;
            break;
          }
        }
        if (rin_clean_before_store &&
            HasRegNote(steps[last_reader].pn->reg_notes, RtlMachineMode::kRegDead, src_reg)) {
          size_t use_idx = ns;
          for (size_t j = last_reader + 1; j < ns; ++j) {
            const RtlExpr& jpat = steps[j].pn->pattern;
            if (esums[j].is_call || is_pre_use_boundary(jpat) || jpat.op == RtlOp::kUse ||
                expr_writes_stack_slot(jpat, s2_base, s2_off, s2_sz)) {
              break;
            }
            const bool reads_rin = (esums[j].uses & rin_m) != 0;
            const bool writes_rin = (esums[j].defs & rin_m) != 0;
            if (reads_rin && writes_rin) {
              use_idx = j;
              break;
            }
            if (reads_rin || writes_rin || IsAnyControlTransferPattern(jpat)) break;
          }
          if (use_idx < ns) {
            bool already_has_mem_dead = false;
            for (const RtlRegNote& note : steps[use_idx].pn->reg_notes) {
              if (note.kind == RtlMachineMode::kRegDead && note.datum.IsMem()) {
                already_has_mem_dead = true;
                break;
              }
            }
            if (!already_has_mem_dead) {
              StripStage0RegDeadOnStep(&bp[b], &steps[last_reader], src_reg);
              if (is_two_word_di) {
                StripStage0RegDeadOnStep(&bp[b], &steps[last_reader], src_reg + 1);
              }
              auto& use_notes = steps[use_idx].pn->reg_notes;
              auto insert_pos = use_notes.begin();
              while (insert_pos != use_notes.end() &&
                     insert_pos->kind == RtlMachineMode::kRegDead) {
                ++insert_pos;
              }
              use_notes.insert(insert_pos, RtlRegNote{
                                               .kind = RtlMachineMode::kRegDead,
                                               .list_op = RtlOp::kExprList,
                                               .datum = steps[s2_idx].pn->pattern.SetDest(),
                                           });
              bp[b].dirty[steps[use_idx].insn_idx] = true;
              handled_copy_inherit = true;
            }
          }
        }
      }
      if (handled_copy_inherit) continue;

      // Path (b): direct inheritance (`reload1.c:5339-5356`): `src_reg` stays
      // live past `s2_idx` and dies at a later consumer `use_idx` (including
      // conditional-branch and non-writeback RMW consumers); replace
      // `(REG_DEAD src_reg)` or insert `(REG_DEAD (mem:M [sp/fp+off]))`.
      if (HasRegNote(steps[s2_idx].pn->reg_notes, RtlMachineMode::kRegDead, src_reg)) {
        continue;
      }
      size_t use_idx = ns;
      for (size_t j = s2_idx + 1; j < ns; ++j) {
        const RtlExpr& jpat = steps[j].pn->pattern;
        if (esums[j].is_call || is_pre_use_boundary(jpat) ||
            expr_writes_stack_slot(jpat, s2_base, s2_off, s2_sz)) {
          break;
        }
        if ((esums[j].uses & src_m) != 0) {
          use_idx = j;
          if ((live_after_step[j] & src_m) == 0 || (esums[j].defs & src_m) == src_m) break;
        }
        if ((esums[j].defs & src_m) != 0 || IsAnyControlTransferPattern(jpat)) break;
      }
      if (use_idx >= ns || steps[use_idx].in_slot) continue;
      const RtlExpr& upat = steps[use_idx].pn->pattern;
      if (upat.op == RtlOp::kUse || upat.op == RtlOp::kClobber) continue;
      if ((live_after_step[use_idx] & src_m) != 0 && (esums[use_idx].defs & src_m) != src_m) {
        continue;
      }
      const RtlExpr& slot_mem = steps[s2_idx].pn->pattern.SetDest();
      bool already_has_slot_mem_dead = false;
      for (const RtlRegNote& note : steps[use_idx].pn->reg_notes) {
        if (note.kind == RtlMachineMode::kRegDead && note.datum == slot_mem) {
          already_has_slot_mem_dead = true;
          break;
        }
      }
      if (already_has_slot_mem_dead) continue;
      bool replaced = false;
      for (RtlRegNote& note : steps[use_idx].pn->reg_notes) {
        if (note.kind == RtlMachineMode::kRegDead && note.datum.IsReg() &&
            note.datum.RegNo() == src_reg) {
          note.datum = slot_mem;
          replaced = true;
          bp[b].dirty[steps[use_idx].insn_idx] = true;
          break;
        }
      }
      if (replaced && is_two_word_di) {
        StripStage0RegDeadOnStep(&bp[b], &steps[use_idx], src_reg + 1);
      } else if (!replaced && (esums[use_idx].defs & src_m) == src_m) {
        // Mirrors `flow.c:2506-2515` + `reload1.c:2362-2371`: when `use_idx`
        // both reads and overwrites `src_reg`, Stage 0 liveness omits
        // `(REG_DEAD src_reg)`, yet the dying spilled input pseudo still carries
        // `(REG_DEAD slot_mem)` unless a later store in the block writes back
        // to `slot_mem`.
        bool later_slot_write = false;
        for (size_t k = use_idx + 1; k < ns; ++k) {
          const RtlExpr& kpat = steps[k].pn->pattern;
          if (expr_writes_stack_slot(kpat, s2_base, s2_off, s2_sz)) {
            later_slot_write = true;
            break;
          }
          if (esums[k].is_call || IsAnyControlTransferPattern(kpat)) break;
        }
        if (!later_slot_write) {
          steps[use_idx].pn->reg_notes.insert(steps[use_idx].pn->reg_notes.begin(),
                                              RtlRegNote{
                                                  .kind = RtlMachineMode::kRegDead,
                                                  .list_op = RtlOp::kExprList,
                                                  .datum = slot_mem,
                                              });
          bp[b].dirty[steps[use_idx].insn_idx] = true;
        }
      }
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
        ExtractStage0SpMem(epat.SetDest(), &moff, &msz) &&
        ResolveProvenBigEndianSpillOffset(moff, msz, proven_spill_offsets, df.gp64).has_value()) {
      return false;
    }
    if ((esums[ei].defs & scr_m) != 0) {
      if ((esums[ei].explicit_sets & scr_m) == 0) return false;
      if (epat.IsSet()) {
        if (ExtractStage0SpMem(epat.SetSrc(), &moff, &msz) &&
            ResolveProvenBigEndianSpillOffset(moff, msz, proven_spill_offsets, df.gp64)
                .has_value()) {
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

// Mirrors `caller-save.c:455-468` (`save_call_clobbered_regs`): when a
// caller-saved register is restored from its `caller_save_offsets` slot after
// call #1, read (without modification) before call #2, and restored again from
// the same slot after call #2 because `hard_regs_saved` stayed set (skipping a
// redundant save before call #2), the underlying pseudo stays live across call
// #2 and never carries `REG_DEAD` on its pre-call-#2 read.
void StripCleanCallerSavePreCallDeadNotes(const HardRegDataflowResult& df,
                                          const absl::btree_set<int64_t>& caller_save_offsets,
                                          const std::vector<HardRegElemSummary>& esums,
                                          Stage0BlockParsed* blk_bp) {
  if (caller_save_offsets.empty()) return;
  auto& steps = blk_bp->steps;
  const size_t ns = steps.size();
  // Map each call step index to the bitmask of hard regs that remain clean in
  // their caller-save stack slot across that call (restored from `off` before
  // the call with no intervening overwrite, and restored from the same `off`
  // after the call before any store to `off`).
  absl::btree_map<size_t, RegMask> clean_across_call;
  for (size_t s = 0; s < ns; ++s) {
    const RtlExpr& pat = steps[s].pn->pattern;
    int64_t off = 0, sz = 0;
    if (!pat.IsSet() || !pat.SetDest().IsHardReg() || pat.SetDest().flags.integrated ||
        !ExtractStage0SpMem(pat.SetSrc(), &off, &sz) || !caller_save_offsets.contains(off)) {
      continue;
    }
    const int r = pat.SetDest().RegNo();
    const RegMask r_m = HardRegBitMask(r, pat.SetDest().mode, df.gp64, df.fp64);
    size_t call_s = ns;
    for (size_t k = s + 1; k < ns; ++k) {
      if (esums[k].is_call) {
        call_s = k;
        break;
      }
      if ((esums[k].defs & r_m) != 0 || IsAnyControlTransferPattern(steps[k].pn->pattern)) {
        break;
      }
      int64_t woff = 0, wsz = 0;
      if (steps[k].pn->pattern.IsSet() &&
          ExtractStage0SpMem(steps[k].pn->pattern.SetDest(), &woff, &wsz) && woff == off) {
        break;
      }
    }
    if (call_s >= ns) continue;
    bool restored_after_call = false;
    for (size_t k = call_s + 1; k < ns; ++k) {
      const RtlExpr& kp = steps[k].pn->pattern;
      int64_t koff = 0, ksz = 0;
      if (kp.IsSet() && kp.SetDest().IsHardReg() && !kp.SetDest().flags.integrated &&
          kp.SetDest().RegNo() == r && ExtractStage0SpMem(kp.SetSrc(), &koff, &ksz) &&
          koff == off) {
        restored_after_call = true;
        break;
      }
      if ((esums[k].defs & r_m) != 0 || IsAnyControlTransferPattern(kp)) {
        break;
      }
      if (kp.IsSet() && ExtractStage0SpMem(kp.SetDest(), &koff, &ksz) && koff == off) {
        break;
      }
    }
    if (restored_after_call) {
      clean_across_call[call_s] |= r_m;
    }
  }
  for (const auto& entry : clean_across_call) {
    const size_t call_s = entry.first;
    const RegMask clean_mask = entry.second;
    RegMask overwritten_since_step = 0;
    for (size_t rev = call_s; rev > 0; --rev) {
      const size_t k = rev - 1;
      if (esums[k].is_call || IsAnyControlTransferPattern(steps[k].pn->pattern)) {
        break;
      }
      auto& notes = steps[k].pn->reg_notes;
      const size_t before = notes.size();
      notes.erase(std::remove_if(notes.begin(), notes.end(),
                                 [&](const RtlRegNote& n) {
                                   if (n.kind != RtlMachineMode::kRegDead || !n.datum.IsHardReg() ||
                                       n.datum.IsArgPointerReg()) {
                                     return false;
                                   }
                                   const RegMask nm = HardRegBitMask(n.datum.RegNo(), n.datum.mode,
                                                                     df.gp64, df.fp64);
                                   return nm != 0 && (nm & clean_mask) == nm &&
                                          (nm & overwritten_since_step) == 0;
                                 }),
                  notes.end());
      if (notes.size() != before) {
        blk_bp->dirty[steps[k].insn_idx] = true;
      }
      overwritten_since_step |= esums[k].defs;
    }
  }
}

// Mirrors `reload1.c:5227-5238, 5318-5335, 6102-6130` (`choose_reload_regs`
// `reload_override_in`): when an inherited output-reload register `scr`
// overlaps an earlyclobber or explicit `CLOBBER` in consumer `cons_c`, reload
// emits `(set (reg:M rel_r) (reg:M scr))` at `copy_step` into a spill reg
// `rel_r`, with no `REG_DEAD scr` on `copy_step` and no `REG_DEAD rel_r` on
// `cons_c` (only `REG_DEAD slot_mem` on `cons_c` if the spill slot dies).
bool TryFollowClobberForcedReloadOverrideCopy(const RtlControlFlowGraph& cfg,
                                              const HardRegDataflowResult& df, size_t b,
                                              const std::vector<HardRegElemSummary>& esums,
                                              const std::vector<RegMask>& live_after_step,
                                              Stage0BlockParsed* blk_bp, size_t* last_u, int* scr,
                                              RegMask scr_m) {
  auto& steps = blk_bp->steps;
  const size_t ns = steps.size();
  const RtlExpr& lpat = steps[*last_u].pn->pattern;
  if (!lpat.IsSet() || !lpat.SetDest().IsHardReg() || lpat.SetDest().flags.integrated ||
      !lpat.SetSrc().IsHardReg() || lpat.SetSrc().RegNo() != *scr ||
      lpat.SetDest().mode != lpat.SetSrc().mode || lpat.SetDest().RegNo() == *scr) {
    return false;
  }
  const int rel_r = lpat.SetDest().RegNo();
  const bool valid_rel = (rel_r >= 2 && rel_r <= 25) ||
                         (rel_r == 30 && !cfg.sideband.frame_pointer_needed) ||
                         (rel_r >= 32 && rel_r < 64);
  const RegMask rel_m = HardRegBitMask(rel_r, lpat.SetDest().mode, df.gp64, df.fp64);
  if (!valid_rel || ((df.live_in[b] | df.live_out[b]) & rel_m) != 0) return false;
  for (const RtlRegNote& n : steps[*last_u].pn->reg_notes) {
    if (n.kind == RtlMachineMode::kRegEquiv || n.kind == RtlMachineMode::kRegEqual) return false;
  }
  size_t cons_c = ns;
  for (size_t k = *last_u + 1; k < ns; ++k) {
    if ((esums[k].uses & rel_m) != 0) {
      cons_c = k;
      break;
    }
    if ((esums[k].defs & (rel_m | scr_m)) != 0 || esums[k].is_call ||
        IsAnyControlTransferPattern(steps[k].pn->pattern)) {
      break;
    }
  }
  if (cons_c >= ns || steps[cons_c].in_slot || esums[cons_c].is_call ||
      IsAnyControlTransferPattern(steps[cons_c].pn->pattern) || (esums[cons_c].defs & scr_m) == 0 ||
      (live_after_step[cons_c] & rel_m) != 0 || (esums[cons_c].defs & rel_m) != 0) {
    return false;
  }
  StripStage0RegDeadOnStep(blk_bp, &steps[*last_u], *scr);
  *last_u = cons_c;
  *scr = rel_r;
  return true;
}

// Mirrors `reload1.c:5227-5238, 6102-6130` + `sched.c`: when `sched2` hoists
// a clobber-forced reload-override copy `(set rel_r scr)` ahead of the spill
// store `s` (`(set [sp+off] scr)`), follow `copy_step` to the clobbering
// consumer `copy_u > s` and strip or upgrade its `REG_DEAD` note.
void TryNormalizeHoistedReloadOverrideCopyDeadNote(
    const RtlControlFlowGraph& cfg, const HardRegDataflowResult& df, size_t b, size_t s,
    size_t hoisted_copy_step, int scr, RegMask scr_m, const RtlExpr& slot_mem, int64_t wide_off,
    const absl::btree_set<int64_t>& proven_spill_offsets,
    const std::vector<bool>& slot_live_after_off, const std::vector<HardRegElemSummary>& esums,
    const std::vector<RegMask>& live_after_step, Stage0BlockParsed* blk_bp) {
  auto& steps = blk_bp->steps;
  size_t copy_u = hoisted_copy_step;
  int eff_scr = scr;
  if (!TryFollowClobberForcedReloadOverrideCopy(cfg, df, b, esums, live_after_step, blk_bp, &copy_u,
                                                &eff_scr, scr_m) ||
      copy_u <= s) {
    return;
  }
  auto hits_wide_off = [&](const RtlExpr& e) {
    int64_t koff = 0, ksz = 0;
    return ExtractStage0SpMem(e, &koff, &ksz) &&
           ResolveProvenBigEndianSpillOffset(koff, ksz, proven_spill_offsets, df.gp64) == wide_off;
  };
  bool slot_accessed_between = false;
  for (size_t k = s + 1; k < copy_u; ++k) {
    const RtlExpr& kpat = steps[k].pn->pattern;
    if (kpat.IsSet() && (hits_wide_off(kpat.SetSrc()) || hits_wide_off(kpat.SetDest()))) {
      slot_accessed_between = true;
      break;
    }
  }
  if (slot_accessed_between || slot_live_after_off[copy_u]) {
    StripStage0RegDeadOnStep(blk_bp, &steps[copy_u], eff_scr);
    return;
  }
  for (RtlRegNote& n : steps[copy_u].pn->reg_notes) {
    if (n.kind == RtlMachineMode::kRegDead && n.datum.IsReg() && n.datum.RegNo() == eff_scr) {
      n.datum = slot_mem;
      blk_bp->dirty[steps[copy_u].insn_idx] = true;
      return;
    }
  }
  for (const RtlRegNote& n : steps[copy_u].pn->reg_notes) {
    if (n.kind == RtlMachineMode::kRegDead && n.datum == slot_mem) return;
  }
  steps[copy_u].pn->reg_notes.insert(
      steps[copy_u].pn->reg_notes.begin(),
      RtlRegNote{.kind = RtlMachineMode::kRegDead, .list_op = RtlOp::kExprList, .datum = slot_mem});
  blk_bp->dirty[steps[copy_u].insn_idx] = true;
}

absl::btree_map<int64_t, std::vector<bool>> ComputeStage0BlockSpillSlotLiveAfter(
    const HardRegDataflowResult& df, size_t b, const std::vector<Stage0StepRef>& steps,
    const absl::btree_set<int64_t>& proven_spill_offsets,
    const absl::btree_map<int64_t, std::vector<bool>>& spill_live_out) {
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
      } else if (pat.IsSet() && ExtractStage0SpillReadMem(pat.SetSrc(), &moff, &msz) != nullptr &&
                 ResolveProvenBigEndianSpillOffset(moff, msz, proven_spill_offsets, df.gp64) ==
                     off) {
        cur = true;
      }
    }
    slot_live_after[off] = std::move(la);
  }
  return slot_live_after;
}

bool Stage0InsnReadsHardRegDiPair(const RtlExpr& pat, int pair_base) {
  bool reads_pair = false;
  auto visit_read = [&](const RtlExpr& expr) {
    expr.Visit([&](const RtlExpr& n) {
      if (n.IsHardReg() && n.mode == RtlMachineMode::kDi && n.RegNo() == pair_base) {
        reads_pair = true;
      }
    });
  };
  auto inspect_elem = [&](const RtlExpr& elem) {
    if (elem.op == RtlOp::kClobber) return;
    if (elem.IsSet()) {
      visit_read(elem.SetSrc());
      const RtlExpr& dst = elem.SetDest();
      if (dst.op == RtlOp::kMem) {
        visit_read(dst);
      } else if ((dst.op == RtlOp::kSubreg || dst.op == RtlOp::kStrictLowPart) &&
                 !dst.children.empty() && dst.children[0].op == RtlOp::kMem) {
        visit_read(dst.children[0]);
      } else if ((dst.op == RtlOp::kZeroExtract || dst.op == RtlOp::kSignExtract) &&
                 dst.children.size() >= 3) {
        if (dst.children[0].op == RtlOp::kMem) visit_read(dst.children[0]);
        for (size_t k = 1; k < dst.children.size(); ++k) visit_read(dst.children[k]);
      }
      return;
    }
    visit_read(elem);
  };
  if (pat.IsParallel()) {
    for (const RtlExpr& ch : pat.children) inspect_elem(ch);
  } else {
    inspect_elem(pat);
  }
  return reads_pair;
}

// Mirrors `reload1.c:5276-5356, 5733-5751` (`choose_reload_regs` /
// `find_equiv_reg` + `emit_reload_insns`) and `sched.c:2092-2102`: when a
// spill-slot copy store `(set (mem:M [sp+off]) (reg:M scr))` has either a
// reload-inherited input copy `(set (reg:M rel_r) (reg:M scr))` into a proven
// spill register `rel_r` or (for an unmodified `B0` incoming ABI arg `scr`) a
// direct in-place inherited read carrying `(REG_DEAD scr)`, relocate
// `(REG_DEAD scr)` back onto the copy store `s`.
template <typename ApplyDeadFn>
void NormalizeSpillCopyStoreInheritedDeadNotes(
    const HardRegDataflowResult& df, const ParsedCompilerFlags& flags, size_t b, size_t s,
    bool found_b0_sp, size_t b0_sp_step, const absl::btree_set<size_t>& prologue_save_steps,
    const absl::btree_set<int64_t>& proven_spill_offsets,
    const absl::btree_map<int64_t, std::vector<bool>>& slot_live_after,
    const std::vector<HardRegElemSummary>& esums, const std::vector<RegMask>& live_after_step,
    RegMask block_spill_load_regs, int64_t wide_off, int scr, RegMask scr_m, const RtlExpr& pat,
    Stage0BlockParsed* blk_bp, const ApplyDeadFn& apply_spill_consumer_dead_note) {
  auto& steps = blk_bp->steps;
  const size_t ns = steps.size();
  const bool store_has_dead = HasRegNote(steps[s].pn->reg_notes, RtlMachineMode::kRegDead, scr);
  if (block_spill_load_regs != 0) {
    auto match_inherited_copy = [&](size_t k, int* out_rel_r, RegMask* out_rel_m) -> bool {
      const RtlExpr& kp = steps[k].pn->pattern;
      if (!kp.IsSet() || !kp.SetDest().IsHardReg() || kp.SetDest().flags.integrated ||
          !kp.SetSrc().IsHardReg() || kp.SetDest().mode != pat.SetSrc().mode ||
          kp.SetSrc().mode != pat.SetSrc().mode || kp.SetSrc().RegNo() != scr) {
        return false;
      }
      const int rel_r = kp.SetDest().RegNo();
      if (rel_r == scr) return false;
      const RegMask rel_m = HardRegBitMask(rel_r, kp.SetDest().mode, df.gp64, df.fp64);
      if ((block_spill_load_regs & rel_m) != rel_m) return false;
      for (const RtlRegNote& n : steps[k].pn->reg_notes) {
        if (n.kind == RtlMachineMode::kRegEquiv || n.kind == RtlMachineMode::kRegEqual) {
          return false;
        }
      }
      *out_rel_r = rel_r;
      *out_rel_m = rel_m;
      return true;
    };
    if (!store_has_dead) {
      for (size_t k = s + 1; k < ns; ++k) {
        if (esums[k].is_call || IsAnyControlTransferPattern(steps[k].pn->pattern)) break;
        int rel_r = -1;
        RegMask rel_m = 0;
        if (match_inherited_copy(k, &rel_r, &rel_m) &&
            HasRegNote(steps[k].pn->reg_notes, RtlMachineMode::kRegDead, scr) &&
            (live_after_step[k] & scr_m) == 0) {
          StripStage0RegDeadOnStep(blk_bp, &steps[k], scr);
          steps[s].pn->reg_notes.insert(steps[s].pn->reg_notes.begin(),
                                        RtlRegNote{
                                            .kind = RtlMachineMode::kRegDead,
                                            .list_op = RtlOp::kExprList,
                                            .datum = MakeGccHardReg(pat.SetSrc().mode, scr),
                                        });
          blk_bp->dirty[steps[s].insn_idx] = true;
          apply_spill_consumer_dead_note(k, wide_off, rel_r, rel_m, pat.SetDest(),
                                         /*order_before_upgrade=*/true, /*is_spill_load=*/false);
          return;
        }
        int64_t koff = 0, ksz = 0;
        const bool accesses_off =
            steps[k].pn->pattern.IsSet() &&
            ((ExtractStage0SpMem(steps[k].pn->pattern.SetDest(), &koff, &ksz) &&
              ResolveProvenBigEndianSpillOffset(koff, ksz, proven_spill_offsets, df.gp64) ==
                  wide_off) ||
             (ExtractStage0SpMem(steps[k].pn->pattern.SetSrc(), &koff, &ksz) &&
              ResolveProvenBigEndianSpillOffset(koff, ksz, proven_spill_offsets, df.gp64) ==
                  wide_off));
        if (((esums[k].uses | esums[k].defs) & scr_m) != 0 || accesses_off) break;
      }
    } else if (flags.RunsSched2()) {
      for (size_t prev = s; prev > 0; --prev) {
        const size_t k = prev - 1;
        if (b == 0 && prologue_save_steps.contains(k)) continue;
        if (b == 0 && found_b0_sp && k <= b0_sp_step) break;
        if (esums[k].is_call || IsAnyControlTransferPattern(steps[k].pn->pattern)) break;
        int rel_r = -1;
        RegMask rel_m = 0;
        if (match_inherited_copy(k, &rel_r, &rel_m) &&
            !HasRegNote(steps[k].pn->reg_notes, RtlMachineMode::kRegDead, scr)) {
          bool rel_untouched_to_s = true;
          for (size_t j = k + 1; j <= s; ++j) {
            if (((esums[j].uses | esums[j].defs) & rel_m) != 0) {
              rel_untouched_to_s = false;
              break;
            }
          }
          if (rel_untouched_to_s) {
            apply_spill_consumer_dead_note(s, wide_off, rel_r, rel_m, pat.SetDest(),
                                           /*order_before_upgrade=*/true, /*is_spill_load=*/false);
            return;
          }
        }
        int64_t koff = 0, ksz = 0;
        const bool writes_off =
            steps[k].pn->pattern.IsSet() &&
            ExtractStage0SpMem(steps[k].pn->pattern.SetDest(), &koff, &ksz) &&
            ResolveProvenBigEndianSpillOffset(koff, ksz, proven_spill_offsets, df.gp64) == wide_off;
        if (((esums[k].uses | esums[k].defs) & scr_m) != 0 || writes_off) break;
      }
    }
  }
  if (store_has_dead || b != 0 || (df.live_in[0] & scr_m) != scr_m ||
      !((scr >= 4 && scr <= 7) || scr == 44 || scr == 46)) {
    return;
  }
  for (size_t prev = 0; prev < s; ++prev) {
    if ((esums[prev].defs & scr_m) != 0) return;
  }
  for (size_t k = s + 1; k < ns; ++k) {
    const RtlExpr& kpat = steps[k].pn->pattern;
    if (esums[k].is_call || IsAnyControlTransferPattern(kpat)) break;
    int64_t koff = 0, ksz = 0;
    if (kpat.IsSet() && ExtractStage0SpMem(kpat.SetDest(), &koff, &ksz) &&
        ResolveProvenBigEndianSpillOffset(koff, ksz, proven_spill_offsets, df.gp64) == wide_off) {
      break;
    }
    if (kpat.IsSet() && kpat.SetDest().IsHardReg() && kpat.SetSrc().IsHardReg()) {
      if (((esums[k].uses | esums[k].defs) & scr_m) != 0) break;
      continue;
    }
    bool reads_scr_exact_mode = false;
    auto scan_reads = [&](const RtlExpr& sub) {
      sub.Visit([&](const RtlExpr& n) {
        reads_scr_exact_mode |= (n.IsHardReg() && !n.IsArgPointerReg() && n.RegNo() == scr &&
                                 n.mode == pat.SetSrc().mode);
      });
    };
    auto scan_elem = [&](const RtlExpr& el) {
      if (el.IsSet()) {
        if (el.SetDest().IsMem()) scan_reads(el.SetDest());
        scan_reads(el.SetSrc());
      } else if (el.op != RtlOp::kClobber) {
        scan_reads(el);
      }
    };
    if (kpat.IsParallel()) {
      for (const RtlExpr& el : kpat.children) scan_elem(el);
    } else {
      scan_elem(kpat);
    }
    const bool has_exact_mode_dead = std::any_of(
        steps[k].pn->reg_notes.begin(), steps[k].pn->reg_notes.end(), [&](const RtlRegNote& n) {
          return n.kind == RtlMachineMode::kRegDead && n.datum.IsHardReg() &&
                 !n.datum.IsArgPointerReg() && n.datum.RegNo() == scr &&
                 n.datum.mode == pat.SetSrc().mode;
        });
    if (reads_scr_exact_mode && !steps[k].in_slot && has_exact_mode_dead &&
        (live_after_step[k] & scr_m) == 0) {
      StripStage0RegDeadOnStep(blk_bp, &steps[k], scr);
      auto prepend_dead = [&](size_t idx, RtlExpr datum) {
        steps[idx].pn->reg_notes.insert(
            steps[idx].pn->reg_notes.begin(),
            RtlRegNote{RtlMachineMode::kRegDead, RtlOp::kExprList, std::move(datum)});
        blk_bp->dirty[steps[idx].insn_idx] = true;
      };
      prepend_dead(s, MakeGccHardReg(pat.SetSrc().mode, scr));
      if (!slot_live_after.at(wide_off)[k] &&
          std::none_of(steps[k].pn->reg_notes.begin(), steps[k].pn->reg_notes.end(),
                       [&](const RtlRegNote& n) {
                         return n.kind == RtlMachineMode::kRegDead && n.datum == pat.SetDest();
                       })) {
        prepend_dead(k, pat.SetDest());
      }
      return;
    }
    if ((esums[k].defs & scr_m) != 0) break;
  }
}

void NormalizeStage0SpillAndCallerSaveNotes(
    const RtlControlFlowGraph& cfg, const HardRegDataflowResult& df,
    const ParsedCompilerFlags& flags, size_t b, bool found_b0_sp, size_t b0_sp_step,
    const absl::btree_set<size_t>& prologue_save_steps,
    const absl::btree_set<int64_t>& caller_save_offsets,
    const absl::btree_set<int64_t>& strict_proven_spill_offsets,
    const absl::btree_set<int64_t>& proven_spill_offsets,
    const absl::btree_map<int64_t, std::vector<bool>>& spill_live_out,
    const std::vector<HardRegElemSummary>& esums, const std::vector<RegMask>& live_after_step,
    Stage0BlockParsed* blk_bp, RegMask* block_spill_regs) {
  if (caller_save_offsets.empty() && proven_spill_offsets.empty()) return;
  auto& steps = blk_bp->steps;
  const size_t ns = steps.size();

  const absl::btree_map<int64_t, std::vector<bool>> slot_live_after =
      ComputeStage0BlockSpillSlotLiveAfter(df, b, steps, proven_spill_offsets, spill_live_out);

  auto has_mem_dead_note = [](const std::vector<RtlRegNote>& notes, const RtlExpr& slot_mem) {
    for (const RtlRegNote& n : notes) {
      if (n.kind == RtlMachineMode::kRegDead && n.datum == slot_mem) return true;
    }
    return false;
  };
  auto is_call_fusage_only_consumer = [&](size_t call_s, RegMask reg_m) -> bool {
    if (call_s >= ns || !esums[call_s].is_call || (esums[call_s].uses & reg_m) == 0) return false;
    bool pattern_reads_reg = false;
    steps[call_s].pn->pattern.Visit([&](const RtlExpr& n) {
      if (n.IsHardReg() && !n.IsArgPointerReg() &&
          (HardRegBitMask(n.RegNo(), n.mode, df.gp64, df.fp64) & reg_m) != 0) {
        pattern_reads_reg = true;
      }
    });
    return !pattern_reads_reg;
  };
  auto apply_spill_consumer_dead_note = [&](size_t s, int64_t off, int scr, RegMask scr_m,
                                            const RtlExpr& slot_mem, bool order_before_upgrade,
                                            bool is_spill_load) {
    size_t last_u = ns;
    bool slot_reloaded_between = false;
    if (is_spill_load && steps[s].in_slot && s > 0 && is_call_fusage_only_consumer(s - 1, scr_m)) {
      last_u = s - 1;
    } else {
      for (size_t k = s + 1; k < ns; ++k) {
        int64_t koff = 0, ksz = 0;
        if (steps[k].pn->pattern.IsSet() &&
            ExtractStage0SpillReadMem(steps[k].pn->pattern.SetSrc(), &koff, &ksz) != nullptr &&
            ResolveProvenBigEndianSpillOffset(koff, ksz, proven_spill_offsets, df.gp64) == off) {
          slot_reloaded_between = true;
        }
        if ((esums[k].uses & scr_m) != 0) {
          last_u = k;
          if ((live_after_step[k] & scr_m) == 0 || (esums[k].defs & scr_m) == scr_m) break;
        }
        if ((esums[k].defs & scr_m) != 0 || esums[k].is_call ||
            IsAnyControlTransferPattern(steps[k].pn->pattern)) {
          break;
        }
      }
    }
    if (last_u >= ns || ((live_after_step[last_u] & scr_m) != 0 &&
                         (esums[last_u].defs & scr_m) != scr_m && !esums[last_u].is_call)) {
      return;
    }
    bool slot_dies = !slot_reloaded_between && !slot_live_after.at(off)[s];
    // Mirrors `calls.c:1880-1881`, `flow.c:2506-2515`, and `reload1.c:1918,
    // 2362-2371`: a spilled pseudo loaded directly into a call argument
    // register (`CALL_INSN_FUNCTION_USAGE`) carries `(REG_DEAD (mem ...))` on
    // the argument move `s` itself, while the `CALL_INSN` keeps `(REG_DEAD hr)`.
    if (is_spill_load && is_call_fusage_only_consumer(last_u, scr_m)) {
      if (slot_dies && !has_mem_dead_note(steps[s].pn->reg_notes, slot_mem)) {
        steps[s].pn->reg_notes.insert(steps[s].pn->reg_notes.begin(),
                                      RtlRegNote{
                                          .kind = RtlMachineMode::kRegDead,
                                          .list_op = RtlOp::kExprList,
                                          .datum = slot_mem,
                                      });
        blk_bp->dirty[steps[s].insn_idx] = true;
      }
      return;
    }
    // Mirrors `flow.c:2506-2515`: an in-place RMW of a spilled pseudo
    // (`load scr <- [sp+off]`, `set scr (op scr ...)`, `store [sp+off] <- scr`)
    // sets and reads the same pre-reload pseudo, so `last_u` never carries
    // `(REG_DEAD (mem [sp+off]))` even though the writeback kills `slot_live_after`.
    if (slot_dies && (esums[last_u].defs & scr_m) == scr_m) {
      for (size_t k = last_u + 1; k < ns; ++k) {
        int64_t woff = 0, wsz = 0;
        const RtlExpr& kpat = steps[k].pn->pattern;
        if (kpat.IsSet() && ExtractStage0SpMem(kpat.SetDest(), &woff, &wsz) &&
            ResolveProvenBigEndianSpillOffset(woff, wsz, proven_spill_offsets, df.gp64) == off &&
            kpat.SetSrc().IsHardReg() && kpat.SetSrc().RegNo() == scr) {
          slot_dies = false;
          break;
        }
        if ((esums[k].defs & scr_m) != 0 || esums[k].is_call || IsAnyControlTransferPattern(kpat)) {
          break;
        }
      }
    }
    // Mirrors `optabs.c:2441-2525` + `reload1.c:2362-2371` + `final.c:1933`:
    // an in-place `(set (subreg:SI (reg:DI pair) w) (mem:SI [sp+off]))` whose
    // `SUBREG` was collapsed by `alter_subreg` feeds a wider `DImode` read at
    // `last_u` after `pair`'s other word is defined between `s` and `last_u`;
    // its dying `REG_DEAD (mem ...)` stays directly on `s`, not on `last_u`.
    if (is_spill_load && !df.gp64 && steps[s].pn->pattern.IsSet() &&
        steps[s].pn->pattern.SetDest().mode == RtlMachineMode::kSi && scr >= 2 && scr <= 25) {
      const int pair_base = (scr / 2) * 2;
      const int other_word = scr ^ 1;
      const RegMask other_m = RegMask{1} << other_word;
      bool other_written_between = false;
      for (size_t j = s + 1; j < last_u; ++j) {
        if ((esums[j].defs & other_m) != 0) {
          other_written_between = true;
          break;
        }
      }
      const bool last_u_reads_di_pair =
          other_written_between &&
          Stage0InsnReadsHardRegDiPair(steps[last_u].pn->pattern, pair_base);
      if (last_u_reads_di_pair) {
        if (slot_dies && !has_mem_dead_note(steps[s].pn->reg_notes, slot_mem)) {
          steps[s].pn->reg_notes.insert(steps[s].pn->reg_notes.begin(),
                                        RtlRegNote{
                                            .kind = RtlMachineMode::kRegDead,
                                            .list_op = RtlOp::kExprList,
                                            .datum = slot_mem,
                                        });
          blk_bp->dirty[steps[s].insn_idx] = true;
        }
        return;
      }
    }
    if (steps[last_u].in_slot) {
      if (!slot_dies) StripStage0RegDeadOnStep(blk_bp, &steps[last_u], scr);
      return;
    }
    if (!is_spill_load) {
      TryFollowClobberForcedReloadOverrideCopy(cfg, df, b, esums, live_after_step, blk_bp, &last_u,
                                               &scr, scr_m);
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
    if (!replaced_in_place && !has_mem_dead_note(steps[last_u].pn->reg_notes, slot_mem)) {
      steps[last_u].pn->reg_notes.insert(steps[last_u].pn->reg_notes.begin(),
                                         RtlRegNote{
                                             .kind = RtlMachineMode::kRegDead,
                                             .list_op = RtlOp::kExprList,
                                             .datum = slot_mem,
                                         });
      blk_bp->dirty[steps[last_u].insn_idx] = true;
    }
  };

  // Mirrors `reload1.c:1611-1677, 3445-3508` (`forbidden_regs` /
  // `spill_hard_reg`): any hard reg loaded from a proven reload spill slot in
  // this block is a reload spill register, not a live pre-reload pseudo.
  RegMask block_spill_load_regs = 0;
  for (size_t s = 0; s < ns; ++s) {
    if (b == 0 && ((found_b0_sp && s <= b0_sp_step) || prologue_save_steps.contains(s))) continue;
    const RtlExpr& pat = steps[s].pn->pattern;
    int64_t loff = 0, lsz = 0;
    if (pat.IsSet() && pat.SetDest().IsHardReg() && !pat.SetDest().flags.integrated &&
        ExtractStage0SpMem(pat.SetSrc(), &loff, &lsz) &&
        ResolveProvenBigEndianSpillOffset(loff, lsz, proven_spill_offsets, df.gp64).has_value()) {
      const RegMask dm =
          HardRegBitMask(pat.SetDest().RegNo(), pat.SetDest().mode, df.gp64, df.fp64);
      bool call_fusage_only = steps[s].in_slot && s > 0 && is_call_fusage_only_consumer(s - 1, dm);
      if (!call_fusage_only) {
        for (size_t k = s + 1; k < ns; ++k) {
          if ((esums[k].uses & dm) != 0) {
            call_fusage_only = is_call_fusage_only_consumer(k, dm);
            break;
          }
          if ((esums[k].defs & dm) != 0 || esums[k].is_call ||
              IsAnyControlTransferPattern(steps[k].pn->pattern)) {
            break;
          }
        }
      }
      if (!call_fusage_only) {
        block_spill_load_regs |= dm;
        const int dr = pat.SetDest().RegNo();
        const bool is_valid_spill_reg = (dr >= 2 && dr <= 25) ||
                                        (dr == 30 && !cfg.sideband.frame_pointer_needed) ||
                                        (dr >= 32 && dr < 64);
        if (block_spill_regs != nullptr && is_valid_spill_reg &&
            !caller_save_offsets.contains(loff) &&
            ResolveProvenBigEndianSpillOffset(loff, lsz, strict_proven_spill_offsets, df.gp64)
                .has_value()) {
          *block_spill_regs |= dm;
        }
      }
    }
  }

  const RegMask non_dummy_spill_load_regs = CollectStage0NonDummyBlockSpillLoadRegs(
      df, b, found_b0_sp, b0_sp_step, prologue_save_steps, steps, esums, live_after_step,
      caller_save_offsets, proven_spill_offsets);

  for (size_t s = 0; s < ns; ++s) {
    if (b == 0 && ((found_b0_sp && s <= b0_sp_step) || prologue_save_steps.contains(s))) continue;
    const RtlExpr& pat = steps[s].pn->pattern;
    int64_t off = 0, sz = 0;
    if (pat.IsSet() && pat.SetSrc().IsReg() && ExtractStage0SpMem(pat.SetDest(), &off, &sz)) {
      if (caller_save_offsets.contains(off)) {
        StripStage0RegDeadOnStep(blk_bp, &steps[s], pat.SetSrc().RegNo());
      } else if (const std::optional<int64_t> wide_off =
                     ResolveProvenBigEndianSpillOffset(off, sz, proven_spill_offsets, df.gp64);
                 wide_off.has_value()) {
        const int scr = pat.SetSrc().RegNo();
        const RegMask scr_m = HardRegBitMask(scr, pat.SetSrc().mode, df.gp64, df.fp64);
        bool pure_output_reload_scratch = false;
        bool saw_read_between = false;
        size_t dying_arg_prod_step = ns;
        size_t hoisted_override_copy_step = ns;
        for (size_t prev = s; prev > 0; --prev) {
          const size_t pi = prev - 1;
          if ((esums[pi].defs & scr_m) != 0) {
            const RtlExpr& pdef = steps[pi].pn->pattern;
            // Mirrors `reload1.c:6490, 6583` (`emit_reload_insns`): any non-call
            // `SET` (standalone or element of a `PARALLEL`, e.g., `divmodsi4`
            // remainder output) whose RHS is not a bare GPR/FPR `REG` (including
            // primary `HI`/`LO` `64`/`65` MD output reloads feeding a secondary
            // stack spill store) emits its output reload spill store without
            // `REG_DEAD scr`.
            bool is_non_copy_output_def = false;
            if (!esums[pi].is_call && pdef.IsSet()) {
              if (!pdef.SetSrc().IsReg()) {
                is_non_copy_output_def = true;
              } else if (pdef.SetSrc().IsHardReg() &&
                         (pdef.SetSrc().RegNo() == 64 || pdef.SetSrc().RegNo() == 65)) {
                const RegMask md_m =
                    HardRegBitMask(pdef.SetSrc().RegNo(), pdef.SetSrc().mode, df.gp64, df.fp64);
                for (size_t mprev = pi; mprev > 0; --mprev) {
                  const size_t mi = mprev - 1;
                  if (esums[mi].is_call || IsAnyControlTransferPattern(steps[mi].pn->pattern)) {
                    break;
                  }
                  if ((esums[mi].defs & md_m) != 0) {
                    is_non_copy_output_def = true;
                    break;
                  }
                }
              }
            } else if (!esums[pi].is_call && pdef.IsParallel()) {
              for (const RtlExpr& el : pdef.children) {
                if (el.IsSet() && el.SetDest().IsHardReg() && !el.SetDest().flags.integrated &&
                    !el.SetSrc().IsReg() &&
                    (HardRegBitMask(el.SetDest().RegNo(), el.SetDest().mode, df.gp64, df.fp64) &
                     scr_m) == scr_m) {
                  is_non_copy_output_def = true;
                  break;
                }
              }
            }
            if (is_non_copy_output_def) {
              pure_output_reload_scratch = true;
              // Mirrors `reload1.c:3445-3508, 6923-6924`: a non-MEM RMW on a
              // non-dummy spill reg with an earlier same-block def feeds a
              // `delete_output_reload` chain, not a dying pseudo input.
              const bool is_delete_output_rmw =
                  (non_dummy_spill_load_regs & scr_m) == scr_m && pdef.IsSet() &&
                  pdef.SetSrc().op != RtlOp::kMem &&
                  HasStage0EarlierSameBlockDef(steps, esums, pi, scr_m);
              if (!saw_read_between && !is_delete_output_rmw &&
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
            if (is_reg_copy_from_scr && hoisted_override_copy_step == ns &&
                ppi.SetSrc().IsHardReg() && ppi.SetSrc().RegNo() == scr &&
                ppi.SetDest().mode == pat.SetSrc().mode && ppi.SetSrc().mode == pat.SetSrc().mode &&
                ppi.SetDest().RegNo() != scr) {
              hoisted_override_copy_step = pi;
            }
            if (!is_reg_copy_from_scr) saw_read_between = true;
          }
          if (esums[pi].is_call || IsAnyControlTransferPattern(steps[pi].pn->pattern)) break;
        }
        if (pure_output_reload_scratch) {
          StripStage0RegDeadOnStep(blk_bp, &steps[s], scr);
          if ((live_after_step[s] & scr_m) != 0) {
            apply_spill_consumer_dead_note(s, *wide_off, scr, scr_m, pat.SetDest(),
                                           /*order_before_upgrade=*/false,
                                           /*is_spill_load=*/false);
          } else if (hoisted_override_copy_step < s) {
            TryNormalizeHoistedReloadOverrideCopyDeadNote(
                cfg, df, b, s, hoisted_override_copy_step, scr, scr_m, pat.SetDest(), *wide_off,
                proven_spill_offsets, slot_live_after.at(*wide_off), esums, live_after_step,
                blk_bp);
          }
        } else {
          NormalizeSpillCopyStoreInheritedDeadNotes(
              df, flags, b, s, found_b0_sp, b0_sp_step, prologue_save_steps, proven_spill_offsets,
              slot_live_after, esums, live_after_step, block_spill_load_regs, *wide_off, scr, scr_m,
              pat, blk_bp, apply_spill_consumer_dead_note);
        }
        if (dying_arg_prod_step < ns &&
            !HasRegNote(steps[dying_arg_prod_step].pn->reg_notes, RtlMachineMode::kRegDead, scr)) {
          // Mirrors `flow.c:2506-2515`: use the mode of the dying read of `scr`
          // in the producer insn (e.g., `SImode` base address register in
          // `(set (reg:QI r) (mem:QI (plus:SI (reg:SI r) k)))`), not the
          // overwritten `SET_DEST` / spill-store mode.
          RtlMachineMode dead_mode = pat.SetSrc().mode;
          const RtlExpr& ppat = steps[dying_arg_prod_step].pn->pattern;
          if (ppat.IsSet()) {
            ppat.SetSrc().Visit([&](const RtlExpr& n) {
              if (n.IsHardReg() && n.RegNo() == scr) {
                dead_mode = n.mode;
              }
            });
          }
          steps[dying_arg_prod_step].pn->reg_notes.insert(
              steps[dying_arg_prod_step].pn->reg_notes.begin(),
              RtlRegNote{
                  .kind = RtlMachineMode::kRegDead,
                  .list_op = RtlOp::kExprList,
                  .datum = MakeGccHardReg(dead_mode, scr),
              });
          blk_bp->dirty[steps[dying_arg_prod_step].insn_idx] = true;
        }
      }
    } else if (pat.IsSet() && (pat.SetDest().IsReg() ||
                               (pat.SetDest().IsSubreg() && !pat.SetDest().children.empty() &&
                                pat.SetDest().children[0].IsHardReg()))) {
      bool is_extended = false;
      const RtlExpr* read_mem = ExtractStage0SpillReadMem(pat.SetSrc(), &off, &sz, &is_extended);
      if (read_mem != nullptr) {
        if (const std::optional<int64_t> wide_off =
                ResolveProvenBigEndianSpillOffset(off, sz, proven_spill_offsets, df.gp64);
            wide_off.has_value()) {
          if (pat.SetDest().IsReg() && !is_extended) {
            const int scr = pat.SetDest().RegNo();
            const RegMask scr_m = HardRegBitMask(scr, pat.SetDest().mode, df.gp64, df.fp64);
            if (scr >= 32 && scr < 64 && block_spill_regs != nullptr) *block_spill_regs |= scr_m;
            apply_spill_consumer_dead_note(s, *wide_off, scr, scr_m, *read_mem,
                                           /*order_before_upgrade=*/true, /*is_spill_load=*/true);
          } else if (!slot_live_after.at(*wide_off)[s] &&
                     !has_mem_dead_note(steps[s].pn->reg_notes, *read_mem)) {
            // Mirrors `optabs.c:2441-2525` + `reload1.c:2362-2371, 2941-2970`:
            // direct `NO_CONFLICT` subreg loads and direct extending loads from
            // a proven spill slot retain `(REG_DEAD (mem:M [sp+off]))` on the
            // load itself when the slot dies.
            steps[s].pn->reg_notes.insert(steps[s].pn->reg_notes.begin(),
                                          RtlRegNote{
                                              .kind = RtlMachineMode::kRegDead,
                                              .list_op = RtlOp::kExprList,
                                              .datum = *read_mem,
                                          });
            blk_bp->dirty[steps[s].insn_idx] = true;
          }
        }
      }
    }
  }
  StripCleanCallerSavePreCallDeadNotes(df, caller_save_offsets, esums, blk_bp);
}

// Mirrors `reload1.c:657-663, 2204-2240, 2769-2782`: prologue-saved FPR `>= 52`
// never live at any body boundary, with >= 2 note-less `const_double` defs and no
// other body defs, is a rematerialization-only FP spill register.
HardRegMask CollectStage0RematerializedCalleeSavedFpSpillRegs(
    const RtlControlFlowGraph& cfg, const HardRegDataflowResult& df,
    const std::vector<Stage0BlockParsed>& bp,
    const std::vector<std::vector<HardRegElemSummary>>& all_esums) {
  const bool fp_needed = cfg.sideband.frame_pointer_needed;
  const bool large_frame = cfg.sideband.frame_size_bytes > 32767;
  auto update_bases = [&](const RtlExpr& pat, const HardRegElemSummary& es, HardRegMask* bases) {
    if (!large_frame) return;
    *bases &= ~es.defs;
    if (!pat.IsSet() || !pat.SetDest().IsHardReg() || pat.SetSrc().op != RtlOp::kPlus ||
        pat.SetSrc().children.size() != 2) {
      return;
    }
    const int dr = pat.SetDest().RegNo();
    auto is_sp_fp = [&](const RtlExpr& e) {
      return e.IsHardReg() && (e.RegNo() == 29 || (fp_needed && e.RegNo() == 30));
    };
    if (dr >= 2 && dr < 32 && dr != 29 && dr != 30 &&
        (is_sp_fp(pat.SetSrc().children[0]) || is_sp_fp(pat.SetSrc().children[1]))) {
      *bases |= (HardRegMask{1} << dr);
    }
  };
  auto is_stack_frame_mem = [&](const RtlExpr& mem, HardRegMask extra_bases) {
    if (mem.op != RtlOp::kMem || mem.flags.volatil || mem.children.size() != 1) return false;
    int64_t off = 0, sz = 0;
    if (ExtractStage0SpMem(mem, &off, &sz)) return true;
    const HardRegMask bases = extra_bases | (fp_needed ? (HardRegMask{1} << 30) : HardRegMask{0});
    for (int r = 2; r < 32 && bases != 0; ++r) {
      if (((bases >> r) & 1) != 0 && ExtractStackBaseOffset(mem.children[0], r).has_value()) {
        return true;
      }
    }
    return false;
  };
  absl::btree_set<int> cand_fprs;
  auto add = [&](int hr) {
    if (hr >= 52 && hr < 64 && (df.fp64 || (hr % 2) == 0)) cand_fprs.insert(hr);
  };
  for (int hr : cfg.sideband.saved_fpr_regnos) add(hr);
  if (!bp.empty()) {
    HardRegMask b0_bases = 0;
    for (size_t s = 0; s < bp[0].steps.size(); ++s) {
      const RtlExpr& p = bp[0].steps[s].pn->pattern;
      if (p.IsSet() && is_stack_frame_mem(p.SetDest(), b0_bases) && p.SetSrc().IsHardReg()) {
        add(p.SetSrc().RegNo());
      }
      update_bases(p, all_esums[0][s], &b0_bases);
    }
  }
  HardRegMask result = 0;
  for (int hr : cand_fprs) {
    const HardRegMask hr_m =
        HardRegBitMask(hr, df.fp64 ? RtlMachineMode::kSf : RtlMachineMode::kDf, df.gp64, df.fp64);
    HardRegMask remat_mask = 0;
    int cd_defs = 0;
    bool ok = true;
    for (size_t b = 0; b < bp.size() && ok; ++b) {
      const bool boundary_live = ((df.live_in[b] | df.live_out[b]) & hr_m) != 0;
      const bool is_exit =
          cfg.rpo_blocks[b].successors.empty() && cfg.rpo_blocks[b].addr_vec_targets.empty();
      HardRegMask extra_bases = 0;
      for (size_t s = 0; s < bp[b].steps.size() && ok; ++s) {
        const auto& es = all_esums[b][s];
        const RtlExpr& pat = bp[b].steps[s].pn->pattern;
        if (((es.defs | es.uses) & hr_m) == 0) {
          if (b == 0 || is_exit) update_bases(pat, es, &extra_bases);
          continue;
        }
        const bool is_pro = b == 0 && (es.defs & hr_m) == 0 && pat.IsSet() &&
                            is_stack_frame_mem(pat.SetDest(), extra_bases) &&
                            pat.SetSrc().IsHardReg() && pat.SetSrc().RegNo() == hr;
        const bool is_epi = is_exit && (es.uses & hr_m) == 0 && pat.IsSet() &&
                            pat.SetDest().IsHardReg() && pat.SetDest().RegNo() == hr &&
                            is_stack_frame_mem(pat.SetSrc(), extra_bases);
        if (b == 0 || is_exit) update_bases(pat, es, &extra_bases);
        if (is_pro || is_epi) continue;
        if (boundary_live) {
          ok = false;
        } else if ((es.defs & hr_m) != 0) {
          if (pat.IsSet() && pat.SetDest().IsHardReg() && pat.SetDest().RegNo() == hr &&
              !pat.SetDest().flags.integrated && pat.SetSrc().op == RtlOp::kConstDouble &&
              bp[b].steps[s].pn->reg_notes.empty() &&
              (pat.SetDest().mode == RtlMachineMode::kSf ||
               pat.SetDest().mode == RtlMachineMode::kDf)) {
            ++cd_defs;
            remat_mask |= HardRegBitMask(hr, pat.SetDest().mode, df.gp64, df.fp64);
          } else {
            ok = false;
          }
        }
      }
    }
    if (ok && cd_defs >= 2) result |= remat_mask;
  }
  return result;
}

// Mirrors `reload1.c:3445-3508` (`spill_hard_reg`) and `reload1.c:5641-6130`
// (`emit_reload_insns`): proven block spill registers (GPR or FPR, neither
// live-in nor live-out) loaded with a rematerialized constant (`const_int` or
// `const_double`) never receive `REG_DEAD` on their dying consumer on MIPS.
void StripProvenSpillConstDeadNotes(const RtlControlFlowGraph& cfg, const HardRegDataflowResult& df,
                                    size_t b, RegMask block_spill_regs,
                                    const std::vector<HardRegElemSummary>& esums,
                                    const std::vector<RegMask>& live_after_step,
                                    Stage0BlockParsed* blk_parsed) {
  if (block_spill_regs == 0) return;
  auto& steps = blk_parsed->steps;
  const size_t ns = steps.size();
  const RegMask live_boundary = df.live_in[b] | df.live_out[b];
  for (size_t s = 0; s + 1 < ns; ++s) {
    const RtlExpr& pat = steps[s].pn->pattern;
    if (!pat.IsSet() || !pat.SetDest().IsHardReg() || pat.SetDest().flags.integrated) {
      continue;
    }
    const RtlMachineMode mode = pat.SetDest().mode;
    const int regno = pat.SetDest().RegNo();
    const bool is_fp_const = pat.SetSrc().op == RtlOp::kConstDouble &&
                             (mode == RtlMachineMode::kSf || mode == RtlMachineMode::kDf) &&
                             regno >= 32 && regno < 64;
    const bool is_gpr_const =
        pat.SetSrc().op == RtlOp::kConstInt && steps[s].pn->reg_notes.empty() &&
        (mode == RtlMachineMode::kQi || mode == RtlMachineMode::kHi ||
         mode == RtlMachineMode::kSi || mode == RtlMachineMode::kDi) &&
        ((regno >= 2 && regno <= 25) || (regno == 30 && !cfg.sideband.frame_pointer_needed));
    if (!is_fp_const && !is_gpr_const) continue;
    const RegMask reg_m = HardRegBitMask(regno, mode, df.gp64, df.fp64);
    const bool proven_spill =
        is_fp_const ? ((block_spill_regs & reg_m) != 0) : ((block_spill_regs & reg_m) == reg_m);
    if (!proven_spill || (live_boundary & reg_m) != 0) continue;
    size_t last_u = ns;
    bool all_pure_consumers = true;
    for (size_t k = s + 1; k < ns; ++k) {
      const RtlExpr& kpat = steps[k].pn->pattern;
      if (esums[k].is_call || IsAnyControlTransferPattern(kpat)) break;
      if ((esums[k].uses & reg_m) != 0) {
        if (kpat.op == RtlOp::kUse || kpat.op == RtlOp::kClobber ||
            (kpat.IsSet() && (kpat.SetSrc().IsReg() || kpat.SetSrc().op == RtlOp::kMem))) {
          all_pure_consumers = false;
          break;
        }
        last_u = k;
        if ((esums[k].defs & reg_m) != 0 || (live_after_step[k] & reg_m) == 0) break;
      } else if ((esums[k].defs & reg_m) != 0) {
        break;
      }
    }
    if (all_pure_consumers && last_u < ns &&
        ((is_fp_const && (esums[last_u].defs & reg_m) != 0) ||
         ((esums[last_u].defs & reg_m) == 0 && (live_after_step[last_u] & reg_m) == 0))) {
      StripStage0RegDeadOnStep(blk_parsed, &steps[last_u], regno);
    }
  }
}

// Mirrors `config/mips/mips.md:1285-1370` (`divmod{si,di}4` /
// `udivmod{si,di}4`) + `flow.c:2504-2515` (`mark_used_regs`): `expand_divmod`
// allocates a fresh pseudo for an unused quotient/remainder output, so
// pre-reload `flow` attaches both `(REG_DEAD op)` (for the dying input pseudo)
// and `(REG_UNUSED dst)` (for the unused output pseudo). When `local_alloc`
// assigns both to the same hard register `ur`, post-reload `flow` suppresses
// `(REG_DEAD ur)` because `ur` is also set in the same `PARALLEL`, whereas GCC
// retains both notes through `reload` and `sched2`. Restore `(REG_DEAD ur)` in
// operand order.
void RestoreStage0DivModUnusedRegDeadNotes(const RtlControlFlowGraph& cfg,
                                           Stage0BlockParsed* blk_parsed) {
  for (Stage0StepRef& st : blk_parsed->steps) {
    const RtlExpr& pat = st.pn->pattern;
    if (!pat.IsParallel() || pat.children.size() < 2) continue;
    const RtlExpr& p0 = pat.children[0];
    const RtlExpr& p1 = pat.children[1];
    if (!p0.IsSet() || !p1.IsSet() || !p0.SetDest().IsHardReg() || !p1.SetDest().IsHardReg()) {
      continue;
    }
    const RtlOp op0 = p0.SetSrc().op;
    const RtlOp op1 = p1.SetSrc().op;
    const bool is_divmod =
        (op0 == RtlOp::kDiv && op1 == RtlOp::kMod) || (op0 == RtlOp::kUdiv && op1 == RtlOp::kUmod);
    if (!is_divmod || p0.SetSrc().children.size() != 2 || p1.SetSrc().children.size() != 2 ||
        p0.SetSrc().children[0] != p1.SetSrc().children[0] ||
        p0.SetSrc().children[1] != p1.SetSrc().children[1]) {
      continue;
    }
    if (p0.SetDest().RegNo() == p1.SetDest().RegNo()) continue;
    const RtlExpr& in0 = p0.SetSrc().children[0];
    const RtlExpr& in1 = p0.SetSrc().children[1];
    auto& notes = st.pn->reg_notes;
    for (const RtlExpr* dst : {&p0.SetDest(), &p1.SetDest()}) {
      const int ur = dst->RegNo();
      const bool valid_gpr =
          (ur >= 2 && ur <= 25) || (ur == 30 && !cfg.sideband.frame_pointer_needed);
      if (!valid_gpr || !HasRegNote(notes, RtlMachineMode::kRegUnused, ur) ||
          HasRegNote(notes, RtlMachineMode::kRegDead, ur)) {
        continue;
      }
      const bool matches_in0 = in0.IsHardReg() && in0.RegNo() == ur && in0.mode == dst->mode;
      const bool matches_in1 = in1.IsHardReg() && in1.RegNo() == ur && in1.mode == dst->mode;
      if (!matches_in0 && !matches_in1) continue;
      auto ins_it = notes.begin();
      if (!matches_in0) {
        while (ins_it != notes.end() && ins_it->kind == RtlMachineMode::kRegDead) ++ins_it;
      }
      notes.insert(ins_it, RtlRegNote{
                               .kind = RtlMachineMode::kRegDead,
                               .list_op = RtlOp::kExprList,
                               .datum = *dst,
                           });
      blk_parsed->dirty[st.insn_idx] = true;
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
    bool has_explicit_call_fusage = false;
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
          // Mirrors `flow.c:2506-2515` (`mark_used_regs`), `reorg.c:918-920`
          // (`emit_delay_sequence`), and `jump.c:452-459` (`jump_optimize`):
          // RMW self-defs (`uses & defs`) do not normally receive `REG_DEAD`,
          // so only attribute excess `const0_rtx` `REG_DEAD` notes to them
          // after all non-RMW dying operands are accounted for.
          RegMask direct_mask = all_esums[b][s].uses & ~all_esums[b][s].defs &
                                ~all_live_after[b][s] & ~fixed_slot_mask;
          RegMask rmw_self_mask = all_esums[b][s].uses & all_esums[b][s].defs & ~fixed_slot_mask;
          std::vector<std::pair<int, int>> deferred_rmw_spans;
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
                  rmw_self_mask &= ~dst_m;
                  if ((src_m & ~all_esums[b][s].defs & ~all_live_after[b][s] & ~fixed_slot_mask) !=
                      0) {
                    fs.slot_dying_spans.emplace_back(src, hard_reg_nregs(src, m));
                  } else if ((src_m & all_esums[b][s].defs & ~fixed_slot_mask) != 0) {
                    deferred_rmw_spans.emplace_back(src, hard_reg_nregs(src, m));
                  }
                }
              }
            }
            clobbered_since |= all_esums[b][k].defs;
          }
          auto append_mask_spans = [&](RegMask mask) {
            for (int r = 0; r < kMipsFirstPseudoRegister; ++r) {
              if ((mask & (RegMask{1} << r)) == 0) continue;
              int nregs = hard_reg_nregs(r, all_esums[b][s].use_modes[r]);
              if (nregs > 1 && (r & 1) != 0 &&
                  ((r >= 32 && r < 64 && !fp64) || (r < 32 && !gp64))) {
                nregs = 1;
              }
              bool all_in_mask = (nregs >= 1 && r + nregs <= kMipsFirstPseudoRegister);
              for (int k = 0; k < nregs && all_in_mask; ++k) {
                if ((mask & (RegMask{1} << (r + k))) == 0) all_in_mask = false;
              }
              if (!all_in_mask) nregs = 1;
              fs.slot_dying_spans.emplace_back(r, nregs);
              for (int k = 0; k < nregs; ++k) mask &= ~(RegMask{1} << (r + k));
            }
          };
          append_mask_spans(direct_mask);
          if (fs.slot_dying_spans.size() < CountConstZeroRegDeadNotes(st.pn->reg_notes)) {
            fs.slot_dying_spans.insert(fs.slot_dying_spans.end(), deferred_rmw_spans.begin(),
                                       deferred_rmw_spans.end());
            append_mask_spans(rmw_self_mask);
          }
        }
        if (fs.is_call && st.pn->has_explicit_call_fusage) {
          // Mirrors `flow.c:1593-1604` (`propagate_block`): when explicit
          // `CALL_INSN_FUNCTION_USAGE` is recorded, only those `USE` hard
          // registers receive `REG_DEAD` notes on the `CALL_INSN`.
          fs.has_explicit_call_fusage = true;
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
      if (!run_steps[idx].is_call || run_steps[idx].has_explicit_call_fusage) continue;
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
        const bool compatible_di_word_read = !df.gp64 && req_mode == RtlMachineMode::kDi &&
                                             e.mode == RtlMachineMode::kSi &&
                                             (e.RegNo() == hr || e.RegNo() == hr + 1);
        if (in_dst || (!compatible_di_word_read && e.RegNo() != hr) ||
            (e.mode != req_mode && !compatible_subword_read && !compatible_di_word_read) ||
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
    const std::vector<Stage0BlockParsed>& bp, bool allow_write_only_inherited_output_reloads) {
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
  pre_opts.allow_write_only_inherited_output_reloads = allow_write_only_inherited_output_reloads;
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
  std::vector<int> pred_count(n_blocks, 0);
  std::vector<std::vector<size_t>> preds(n_blocks);
  for (size_t u = 0; u < n_blocks; ++u) {
    auto add_edge = [&](size_t h) {
      if (h >= n_blocks) return;
      ++pred_count[h];
      preds[h].push_back(u);
      if (h >= 1 && h <= u && cfg->rpo_blocks[h].has_label) {
        is_natural_loop_header[h] = true;
      }
    };
    for (size_t h : cfg->rpo_blocks[u].successors) add_edge(h);
    for (size_t h : cfg->rpo_blocks[u].addr_vec_targets) add_edge(h);
  }
  for (auto& pl : preds) {
    std::sort(pl.begin(), pl.end());
    pl.erase(std::unique(pl.begin(), pl.end()), pl.end());
  }

  auto insn_uses_defs = [](const HardRegInsnSummary& s, RegMask* u, RegMask* d) {
    *u = s.is_sequence ? (s.head.uses | s.slot.uses) : s.single.uses;
    *d = s.is_sequence ? (s.head.defs | s.slot.defs) : s.single.defs;
  };
  auto insn_is_call = [](const HardRegInsnSummary& s) {
    return (s.is_sequence && s.is_call_seq) || (!s.is_sequence && s.single.is_call);
  };

  auto is_b0_prologue_save = [&](const RtlExpr& pat, RegMask defined_in_b0) -> RegMask {
    if (!pat.IsSet() || !pat.SetDest().IsMem() || pat.SetDest().children.size() != 1 ||
        pat.SetDest().flags.volatil || pat.SetDest().flags.in_struct ||
        pat.SetDest().flags.unchanging || !pat.SetSrc().IsHardReg()) {
      return 0;
    }
    const int sr = pat.SetSrc().RegNo();
    if (fixed_regs.TestBit(sr) || call_used_regs.TestBit(sr)) return 0;
    const RtlExpr& addr = pat.SetDest().children[0];
    const bool sp_or_t5_base =
        (addr.IsHardReg() && (addr.RegNo() == 29 || addr.RegNo() == 13)) ||
        (addr.op == RtlOp::kPlus && addr.children.size() == 2 && addr.children[0].IsHardReg() &&
         (addr.children[0].RegNo() == 29 || addr.children[0].RegNo() == 13) &&
         addr.children[1].IsConstInt());
    if (!sp_or_t5_base) return 0;
    const int span = std::max(1, MipsHardRegNregs(sr, pat.SetSrc().mode, df.gp64, df.fp64));
    RegMask sm = 0;
    for (int w = 0; w < span; ++w) sm |= (RegMask{1} << (sr + w));
    return (defined_in_b0 & sm) == 0 ? sm : RegMask{0};
  };

  RegMask global_multiblock_mask = 0;
  RegMask global_touched_mask = 0;
  std::vector<RegMask> block_touched(n_blocks, 0);
  std::vector<bool> block_has_call(n_blocks, false);
  for (size_t b = 0; b < n_blocks; ++b) {
    global_multiblock_mask |= df.live_in[b];
    RegMask defined_in_b0 = 0;
    for (const HardRegInsnSummary& isum : df.block_summaries[b]) {
      if (!isum.valid) continue;
      if (insn_is_call(isum)) block_has_call[b] = true;
      RegMask t = isum.is_sequence
                      ? (isum.head.uses | isum.head.defs | isum.slot.uses | isum.slot.defs)
                      : (isum.single.uses | isum.single.defs);
      if (b == 0) {
        if (isum.is_sequence) {
          t &= ~is_b0_prologue_save(isum.head_pn.pattern, defined_in_b0);
          defined_in_b0 |= isum.head.defs;
          t &= ~is_b0_prologue_save(isum.slot_pn.pattern, defined_in_b0);
          defined_in_b0 |= isum.slot.defs;
        } else {
          t &= ~is_b0_prologue_save(isum.top_pn.pattern, defined_in_b0);
          defined_in_b0 |= isum.single.defs;
        }
      }
      block_touched[b] |= t;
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
    const bool is_loop_hdr = is_natural_loop_header[b];
    const bool is_labeled_non_loop =
        !is_loop_hdr && cfg->rpo_blocks[b].has_label && pred_count[b] >= 1;
    if (!is_loop_hdr && !is_labeled_non_loop) continue;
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
      if (fixed_regs.TestBit(r) ||
          (r == kFramePointerRegnum && cfg->sideband.frame_pointer_needed)) {
        continue;
      }
      const bool is_gpr = gr_regs.TestBit(r);
      const bool is_fpr = fp_regs.TestBit(r);
      const bool is_call_used = call_used_regs.TestBit(r);
      if ((!is_gpr && !is_fpr) || (is_loop_hdr && !is_call_used)) continue;
      const std::vector<int>& caller_order = is_gpr ? caller_gpr_order : caller_fpr_order;
      const std::vector<int>& all_order = is_gpr ? all_gpr_alloc_order : all_fpr_alloc_order;
      auto caller_it = std::find(caller_order.begin(), caller_order.end(), r);
      const int caller_idx = (caller_it != caller_order.end())
                                 ? static_cast<int>(caller_it - caller_order.begin())
                                 : -1;
      if (is_call_used && caller_idx <= 0) continue;
      if (!HardRegnoModeOk(r, RegModeInfo{.mode = r_mode}, target_cfg)) continue;
      const int r_span = std::max(1, MipsHardRegNregs(r, r_mode, df.gp64, df.fp64));
      RegMask r_mask = 0;
      for (int w = 0; w < r_span; ++w) r_mask |= (RegMask{1} << (r + w));
      if ((df.live_in[b] & r_mask) != 0 || (isum.single.uses & r_mask) != 0) {
        continue;
      }
      const bool escapes_b = (df.live_out[b] & r_mask) != 0;
      if (is_loop_hdr && escapes_b) continue;
      if (is_labeled_non_loop &&
          (!escapes_b || (df.live_out[b] & r_mask) != r_mask || (df.live_at_exit & r_mask) != 0 ||
           isum.top_pn.pattern.SetSrc().IsReg() ||
           isum.top_pn.pattern.SetSrc().op == RtlOp::kMem)) {
        continue;
      }
      bool used_before_i = false;
      RegMask pre_def_in_b_touched = 0;
      for (size_t k = 0; k < i; ++k) {
        if (!sums[k].valid) continue;
        RegMask ku = 0, kd = 0;
        insn_uses_defs(sums[k], &ku, &kd);
        pre_def_in_b_touched |= ku | kd;
        const RegMask k_explicit =
            insn_is_call(sums[k]) ? (ku | (sums[k].is_sequence ? sums[k].slot.defs : RegMask{0}))
                                  : (ku | kd);
        if ((k_explicit & r_mask) != 0) {
          used_before_i = true;
          break;
        }
      }
      if (used_before_i) continue;

      if (is_loop_hdr) {
        bool read_after_i = false;
        size_t last_use_k = i;
        for (size_t k = i + 1; k < sums.size(); ++k) {
          if (!sums[k].valid) continue;
          RegMask ku = 0, kd = 0;
          insn_uses_defs(sums[k], &ku, &kd);
          if ((ku & r_mask) != 0) {
            read_after_i = true;
            last_use_k = k;
          }
          if ((kd & r_mask) != 0) break;
        }
        if (!read_after_i) continue;
        bool crosses_call_in_b = false;
        for (size_t k = i + 1; k < last_use_k; ++k) {
          if (sums[k].valid && insn_is_call(sums[k])) {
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
      } else {
        // Mirrors `combine.c:10831-10846` + `global.c:924-988`: recover dead
        // `(use (reg:M r)) (REG_DEAD (reg:M r))` at any labeled block head for
        // an escaping web (including in-place read-modify-write updates of the
        // same web `r`) whose register class/index is only explained by
        // backwards `flow.c` liveness into strict ancestors of `b`.
        auto is_in_place_rmw = [&](const HardRegInsnSummary& s, RegMask ku, RegMask kd) {
          return !s.is_sequence && s.top_pn.pattern.IsSet() && s.top_pn.pattern.SetDest().IsReg() &&
                 s.top_pn.pattern.SetDest().RegNo() == r && (ku & r_mask) == r_mask &&
                 (kd & r_mask) == r_mask;
        };
        bool web_bad = false;
        RegMask w_busy = df.live_out[b];
        for (size_t k = i + 1; k < sums.size(); ++k) {
          if (!sums[k].valid) continue;
          RegMask ku = 0, kd = 0;
          insn_uses_defs(sums[k], &ku, &kd);
          if (insn_is_call(sums[k]) || ((kd & r_mask) != 0 && !is_in_place_rmw(sums[k], ku, kd))) {
            web_bad = true;
            break;
          }
          w_busy |= ku | kd;
        }
        bool has_remote_read = false;
        for (size_t ob = 0; ob < n_blocks && !web_bad; ++ob) {
          if (ob == b) continue;
          if ((df.live_in[ob] & r_mask) == 0) {
            if ((block_touched[ob] & r_mask) != 0) web_bad = true;
            continue;
          }
          w_busy |= df.live_in[ob];
          const auto& osums = df.block_summaries[ob];
          const bool stays_live_out = (df.live_out[ob] & r_mask) != 0;
          RegMask pending_busy = 0;
          bool pending_call = false;
          for (size_t k = 0; k < osums.size() && !web_bad; ++k) {
            if (!osums[k].valid) continue;
            RegMask ku = 0, kd = 0;
            insn_uses_defs(osums[k], &ku, &kd);
            if ((kd & r_mask) != 0 && !is_in_place_rmw(osums[k], ku, kd)) {
              web_bad = true;
              break;
            }
            pending_busy |= ku | kd;
            pending_call |= insn_is_call(osums[k]);
            if ((ku & r_mask) != 0 || stays_live_out) {
              if ((ku & r_mask) != 0) has_remote_read = true;
              if (pending_call) web_bad = true;
              w_busy |= pending_busy;
              pending_busy = 0;
            }
          }
          if (stays_live_out) w_busy |= df.live_out[ob];
        }
        if (web_bad || !has_remote_read) continue;

        // Compute strict backwards CFG ancestors of `b` (stopping at blocks
        // where `r` is already live-in or touched), matching `flow.c` backward
        // propagation of `(use (reg:M r)) (REG_DEAD (reg:M r))` at head of `b`.
        std::vector<uint8_t> is_strict_anc(n_blocks, 0);
        std::vector<size_t> wl;
        RegMask pre_w_touched = pre_def_in_b_touched;
        bool strict_anc_has_call = false;
        auto visit_pred = [&](size_t p) {
          if (p == b) return;
          if ((df.live_in[p] & r_mask) != 0) {
            // `r` is already live-in at `p` (e.g. an enclosing-loop latch with
            // a post-use `CALL_INSN`): do not recurse past `p`, but propagate
            // `p`'s calls and register pressure into `b`.
            if (block_has_call[p]) strict_anc_has_call = true;
            pre_w_touched |= block_touched[p] | df.live_out[p];
            return;
          }
          if (!is_strict_anc[p] && (block_touched[p] & r_mask) == 0) {
            is_strict_anc[p] = 1;
            wl.push_back(p);
          }
        };
        for (size_t p : preds[b]) visit_pred(p);
        while (!wl.empty()) {
          const size_t u = wl.back();
          wl.pop_back();
          for (size_t p : preds[u]) visit_pred(p);
        }
        for (size_t ob = 0; ob < n_blocks; ++ob) {
          if (!is_strict_anc[ob]) continue;
          pre_w_touched |= df.live_in[ob] | block_touched[ob];
          if (block_has_call[ob]) strict_anc_has_call = true;
        }

        if (is_call_used) {
          if (strict_anc_has_call) continue;
          bool has_free_earlier_reg = false;
          bool all_free_earlier_touched_before = true;
          for (int idx = 0; idx < caller_idx; ++idx) {
            const int free_r = caller_order[static_cast<size_t>(idx)];
            if (!HardRegnoModeOk(free_r, RegModeInfo{.mode = r_mode}, target_cfg)) continue;
            RegMask free_mask = 0;
            for (int w = 0; w < r_span; ++w) free_mask |= (RegMask{1} << (free_r + w));
            if ((w_busy & free_mask) == 0) {
              has_free_earlier_reg = true;
              if ((pre_w_touched & free_mask) == 0) {
                all_free_earlier_touched_before = false;
                break;
              }
            }
          }
          if (!has_free_earlier_reg || !all_free_earlier_touched_before) continue;
        } else {
          if (!strict_anc_has_call) continue;
          bool has_free_caller_reg = false;
          for (int free_r : caller_order) {
            if (!HardRegnoModeOk(free_r, RegModeInfo{.mode = r_mode}, target_cfg)) continue;
            RegMask free_mask = 0;
            for (int w = 0; w < r_span; ++w) free_mask |= (RegMask{1} << (free_r + w));
            if ((w_busy & free_mask) == 0) {
              has_free_caller_reg = true;
              break;
            }
          }
          if (!has_free_caller_reg) continue;
          bool all_earlier_callee_explained = true;
          for (int free_r : all_order) {
            if (free_r == r) break;
            if (call_used_regs.TestBit(free_r)) continue;
            if (free_r == kFramePointerRegnum && cfg->sideband.frame_pointer_needed) continue;
            if (!HardRegnoModeOk(free_r, RegModeInfo{.mode = r_mode}, target_cfg)) continue;
            RegMask free_mask = 0;
            for (int w = 0; w < r_span; ++w) free_mask |= (RegMask{1} << (free_r + w));
            if ((w_busy & free_mask) == 0 && (pre_w_touched & free_mask) == 0) {
              all_earlier_callee_explained = false;
              break;
            }
          }
          if (!all_earlier_callee_explained) continue;
        }
      }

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
      stage0_internal::ClassifyStage0FrameSlots(*cfg, df, bp, flags.opt_level > 0);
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

  absl::btree_set<int64_t> effective_spill_offsets = proven_spill_offsets;
  if (!mem_equiv_layout.frame_pointer_needed && mem_equiv_layout.elim_to_reg == 29) {
    effective_spill_offsets.insert(mem_equiv_layout.spilled_incoming_arg_offsets.begin(),
                                   mem_equiv_layout.spilled_incoming_arg_offsets.end());
  }

  absl::btree_map<int64_t, std::vector<bool>> spill_live_out;
  for (int64_t off : effective_spill_offsets) {
    std::vector<bool> lin(nb, false);
    std::vector<bool> lout(nb, false);
    bool chg = true;
    while (chg) {
      chg = false;
      for (size_t rev_b = nb; rev_b > 0; --rev_b) {
        const size_t b = rev_b - 1;
        bool out_val = false;
        stage0_internal::ForEachStage0CfgSucc(cfg->rpo_blocks[b], nb, [&](size_t succ) {
          if (lin[succ]) out_val = true;
        });
        lout[b] = out_val;
        bool cur = out_val;
        for (size_t rev_s = bp[b].steps.size(); rev_s > 0; --rev_s) {
          const RtlExpr& pat = bp[b].steps[rev_s - 1].pn->pattern;
          int64_t moff = 0, msz = 0;
          if (pat.IsSet() && stage0_internal::ExtractStage0SpMem(pat.SetDest(), &moff, &msz) &&
              moff == off) {
            cur = false;
          } else if (pat.IsSet() &&
                     stage0_internal::ExtractStage0SpillReadMem(pat.SetSrc(), &moff, &msz) !=
                         nullptr &&
                     ResolveProvenBigEndianSpillOffset(moff, msz, effective_spill_offsets,
                                                       df.gp64) == off) {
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
  const RegMask remat_cs_fp_spill_regs =
      (flags.opt_level > 0) ? stage0_internal::CollectStage0RematerializedCalleeSavedFpSpillRegs(
                                  *cfg, df, bp, all_esums)
                            : RegMask{0};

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

    RegMask block_spill_regs = 0;
    stage0_internal::NormalizeStage0MdOutputReloadNotes(*cfg, df, flags.opt_level > 0, b, esums,
                                                        live_after_step, block_use_regs, &bp);
    stage0_internal::NormalizeStage0FprInputReloadNotes(*cfg, df, b, esums, live_after_step, &bp,
                                                        &block_spill_regs);
    stage0_internal::NormalizeStage0FprOutputReloadNotes(
        *cfg, df, flags.RunsSched2(), b, esums, live_after_step, prologue_save_steps,
        proven_spill_offsets, &bp, &block_spill_regs);
    if (flags.opt_level > 0 && !flags.RunsSched2()) {
      stage0_internal::StripInheritedCrossBankFpReloadDeadNotesImpl(df, esums, live_after_step,
                                                                    &bp[b]);
    }
    stage0_internal::NormalizeStage0MovstrsiAndCseFprReloadNotes(
        df, flags.flag_expensive_optimizations, b, esums, live_after_step, &bp);
    stage0_internal::NormalizeStage0SpillAndCallerSaveNotes(
        *cfg, df, flags, b, found_b0_sp, b0_sp_step, prologue_save_steps, caller_save_offsets,
        proven_spill_offsets, effective_spill_offsets, spill_live_out, esums, live_after_step,
        &bp[b], &block_spill_regs);
    stage0_internal::StripDiEarlyclobberOutputReloadDeadNotes(df, b, esums, live_after_step,
                                                              block_use_regs, &bp);

    if (flags.opt_level > 0) {
      stage0_internal::AttachStage0SplitLocalToGlobalRmwRegDeadNotes(
          *cfg, df, profile, b, bp, esums, live_after_step, caller_save_offsets,
          proven_spill_offsets, &bp[b]);
      stage0_internal::StripProvenSpillConstDeadNotes(
          *cfg, df, b, block_spill_regs | remat_cs_fp_spill_regs, esums, live_after_step, &bp[b]);
      stage0_internal::RestoreStage0DivModUnusedRegDeadNotes(*cfg, &bp[b]);
    }
  }

  if (flags.opt_level > 0) {
    const int64_t eff_out = stage0_internal::InferStage0EffectiveOutgoingArgsSize(
        *cfg, df, bp, found_b0_sp, frame_slots.min_prologue_save_off);
    stage0_internal::RestoreInheritedMdOutputSpillDeadNotesImpl(
        *cfg, df, prologue_save_steps, eff_out, frame_slots.min_prologue_save_off, all_esums,
        all_live_after, &bp);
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
