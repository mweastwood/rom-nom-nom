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

std::vector<size_t> BuildStage0ForwardExecOrder(const std::vector<Stage0StepRef>& steps,
                                                const std::vector<HardRegElemSummary>& esums);

// Mirrors `stor-layout.c:893-925` (`UNION_TYPE` scalar integer `TYPE_MODE`),
// `flow.c:2387-2405, 2504-2534` (`mark_used_regs` unwraps `SUBREG_REG(x)` and
// attaches `REG_DEAD` on it), and `reload1.c:2309-2326` (`alter_reg`) +
// `final.c:2095-2107` (`alter_subreg`): when a cross-bank `mtc1` input reload
// `(set (reg:SF/DF fpr) (reg:SF/DF gpr))` reads a union-punned GPR pseudo
// `(subreg:SF (reg:SI p) 0)` (or `DF`/`DI`), the transferred `REG_DEAD` note on
// the FP consumer carries the underlying integer pseudo mode (`SImode`/`DImode`)
// rather than the `SUBREG` float mode. Scan backward through the reaching live
// range of `gpr_r` (stopping at any definition/call clobber of `gpr_r`,
// inspecting only written `SET` destination(s) on a defining step) and return
// `SImode`/`DImode` iff `gpr_r` is defined or read in that mode.
RtlMachineMode ResolveStage0FprInputReloadGprDeadMode(
    const RtlControlFlowGraph& cfg, const HardRegDataflowResult& df,
    const std::vector<Stage0BlockParsed>& bp,
    const std::vector<std::vector<HardRegElemSummary>>& all_esums, size_t b, size_t mtc_step,
    int gpr_r, RtlMachineMode src_mode) {
  if (gpr_r < 2 || gpr_r >= 32 ||
      (src_mode != RtlMachineMode::kSf && src_mode != RtlMachineMode::kDf)) {
    return src_mode;
  }
  const RtlMachineMode pun_int_mode =
      (src_mode == RtlMachineMode::kSf) ? RtlMachineMode::kSi : RtlMachineMode::kDi;
  const RegMask gpr_m = HardRegBitMask(gpr_r, src_mode, df.gp64, df.fp64);
  auto sets_pun_int_reg = [&](const RtlExpr& pat) -> bool {
    auto check_elem = [&](const RtlExpr& elem) -> bool {
      if (!elem.IsSet() || elem.children.size() != 2) return false;
      const RtlExpr& dst = elem.SetDest();
      return dst.IsHardReg() && !dst.IsArgPointerReg() && dst.RegNo() == gpr_r &&
             dst.mode == pun_int_mode;
    };
    if (pat.IsParallel()) {
      for (const RtlExpr& ch : pat.children) {
        if (check_elem(ch)) return true;
      }
      return false;
    }
    return check_elem(pat);
  };
  auto mentions_pun_int_reg = [&](const RtlExpr& pat) -> bool {
    bool found = false;
    auto walk = [&](auto& self, const RtlExpr& e) -> void {
      if (found || e.op == RtlOp::kClobber) return;
      if (e.IsHardReg() && !e.IsArgPointerReg() && e.RegNo() == gpr_r && e.mode == pun_int_mode) {
        found = true;
        return;
      }
      for (const RtlExpr& ch : e.children) self(self, ch);
    };
    walk(walk, pat);
    return found;
  };
  auto scan_block_backward = [&](size_t blk_i, std::optional<size_t> before_step,
                                 bool* reached_entry) -> bool {
    *reached_entry = false;
    const std::vector<size_t> fwd = BuildStage0ForwardExecOrder(bp[blk_i].steps, all_esums[blk_i]);
    size_t stop_pos = fwd.size();
    if (before_step.has_value()) {
      for (size_t i = 0; i < fwd.size(); ++i) {
        if (fwd[i] == *before_step) {
          stop_pos = i;
          break;
        }
      }
    }
    for (size_t pos = stop_pos; pos > 0; --pos) {
      const size_t k = fwd[pos - 1];
      const RtlExpr& pat = bp[blk_i].steps[k].pn->pattern;
      if ((all_esums[blk_i][k].defs & gpr_m) != 0) {
        return sets_pun_int_reg(pat);
      }
      if (mentions_pun_int_reg(pat)) {
        return true;
      }
    }
    *reached_entry = true;
    return false;
  };

  bool reached_entry = false;
  if (scan_block_backward(b, mtc_step, &reached_entry)) {
    return pun_int_mode;
  }
  if (!reached_entry || (df.live_in[b] & gpr_m) == 0) {
    return src_mode;
  }
  const size_t nb = cfg.rpo_blocks.size();
  std::vector<std::vector<size_t>> preds(nb);
  for (size_t src_b = 0; src_b < nb; ++src_b) {
    ForEachStage0CfgSucc(cfg.rpo_blocks[src_b], nb, [&](size_t succ) {
      if (std::find(preds[succ].begin(), preds[succ].end(), src_b) == preds[succ].end()) {
        preds[succ].push_back(src_b);
      }
    });
  }
  absl::btree_set<size_t> visited;
  std::vector<size_t> worklist;
  for (size_t p : preds[b]) {
    if (visited.insert(p).second) worklist.push_back(p);
  }
  while (!worklist.empty()) {
    const size_t cur_b = worklist.back();
    worklist.pop_back();
    bool pred_reached_entry = false;
    if (scan_block_backward(cur_b, std::nullopt, &pred_reached_entry)) {
      return pun_int_mode;
    }
    if (pred_reached_entry && (df.live_in[cur_b] & gpr_m) != 0) {
      for (size_t p : preds[cur_b]) {
        if (visited.insert(p).second) worklist.push_back(p);
      }
    }
  }
  return src_mode;
}

void NormalizeStage0FprInputReloadNotes(
    const RtlControlFlowGraph& cfg, const HardRegDataflowResult& df, size_t b,
    const std::vector<std::vector<HardRegElemSummary>>& all_esums,
    const std::vector<RegMask>& live_after_step, std::vector<Stage0BlockParsed>* bp_ptr,
    RegMask* out_proven_fp_spill_regs) {
  const auto& esums = all_esums[b];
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
        RtlExpr gpr_dead_datum = pin.SetSrc();
        gpr_dead_datum.mode = ResolveStage0FprInputReloadGprDeadMode(cfg, df, bp, all_esums, b, s,
                                                                     gpr_r, pin.SetSrc().mode);
        fp_notes.insert(ins_it, RtlRegNote{
                                    .kind = RtlMachineMode::kRegDead,
                                    .list_op = RtlOp::kExprList,
                                    .datum = std::move(gpr_dead_datum),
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

// Cross-block extension of `NormalizeStage0FprOutputReloadNotes` for
// `jump.c:2371-2563` (`do_cross_jump`) + `reload.c:922-972`,
// `reload1.c:6237-6315`, `reorg.c:915-920`: when `jump2` cross-jumps identical
// tails beginning with a reload-emitted cross-bank output reload
// `(set (reg:SF/DF dst_gpr) (reg:SF/DF fpr_r))` while each single-successor
// predecessor arm ends with an FPR-only producer `(set (reg:SF/DF fpr_r) <op>)`
// (including in a jump delay slot), strip the false `REG_DEAD fpr_r` from the
// shared tail move and restore `REG_DEAD` (`fpr_r`, or `(const_int 0)` in a
// delay slot) on each RMW producer arm.
void NormalizeCrossJumpedStage0FprOutputReloadNotes(
    const RtlControlFlowGraph& cfg, const HardRegDataflowResult& df, bool runs_sched2,
    const absl::btree_set<int64_t>& proven_spill_offsets,
    const std::vector<std::vector<HardRegElemSummary>>& all_esums,
    const std::vector<std::vector<RegMask>>& all_live_after,
    std::vector<Stage0BlockParsed>* bp_ptr) {
  auto& bp = *bp_ptr;
  const size_t nb = cfg.rpo_blocks.size();
  if (nb < 2) return;

  std::vector<absl::btree_set<size_t>> preds(nb);
  for (size_t p = 0; p < nb; ++p) {
    for (size_t succ : cfg.rpo_blocks[p].successors) {
      if (succ < nb) preds[succ].insert(p);
    }
    for (size_t target : cfg.rpo_blocks[p].addr_vec_targets) {
      if (target < nb) preds[target].insert(p);
    }
  }

  for (size_t t = 0; t < nb; ++t) {
    if (preds[t].size() < 2 || bp[t].steps.empty()) continue;
    auto& steps_t = bp[t].steps;
    const size_t nst = steps_t.size();
    size_t out_s = 0;
    while (out_s < nst && (steps_t[out_s].pn->pattern.op == RtlOp::kNote ||
                           steps_t[out_s].pn->pattern.op == RtlOp::kCodeLabel)) {
      ++out_s;
    }
    if (out_s >= nst || steps_t[out_s].in_slot) continue;
    const RtlExpr& pout = steps_t[out_s].pn->pattern;
    if (!pout.IsSet() || !pout.SetDest().IsHardReg() || pout.SetDest().IsArgPointerReg() ||
        pout.SetDest().flags.integrated || !pout.SetSrc().IsHardReg() ||
        pout.SetSrc().IsArgPointerReg() || pout.SetDest().mode != pout.SetSrc().mode ||
        (pout.SetDest().mode != RtlMachineMode::kSf &&
         pout.SetDest().mode != RtlMachineMode::kDf)) {
      continue;
    }
    const int dst_gpr = pout.SetDest().RegNo();
    const int fpr_r = pout.SetSrc().RegNo();
    const bool valid_dst_gpr =
        (dst_gpr >= 2 && dst_gpr <= 25) || (dst_gpr == 30 && !cfg.sideband.frame_pointer_needed);
    if (!valid_dst_gpr || fpr_r < 32 || fpr_r >= 64) continue;
    const RtlMachineMode fp_mode = pout.SetDest().mode;
    const RegMask fpr_m = HardRegBitMask(fpr_r, fp_mode, df.gp64, df.fp64);
    const RegMask dst_gpr_m = HardRegBitMask(dst_gpr, fp_mode, df.gp64, df.fp64);
    if ((all_live_after[t][out_s] & fpr_m) != 0) continue;

    if (dst_gpr >= 4 && dst_gpr <= 7) {
      bool read_by_non_call = false;
      bool read_by_call = false;
      for (size_t k = out_s + 1; k < nst; ++k) {
        if (all_esums[t][k].is_call) {
          if ((all_esums[t][k].uses & dst_gpr_m) != 0) read_by_call = true;
          break;
        }
        if ((all_esums[t][k].uses & dst_gpr_m) != 0) read_by_non_call = true;
        if (((all_esums[t][k].defs & dst_gpr_m) != 0 && !steps_t[k].in_slot) ||
            (!steps_t[k].in_slot && IsAnyControlTransferPattern(steps_t[k].pn->pattern))) {
          break;
        }
      }
      if (read_by_non_call && read_by_call) continue;
    }

    std::vector<std::pair<size_t, size_t>> matched_preds;
    bool all_preds_match = true;
    for (size_t p : preds[t]) {
      // Per `reload1.c:3965-3971` (`reload_as_needed`), reload register
      // inheritance is cleared at every `CODE_LABEL`: an FPR live-in across a
      // labeled predecessor `p` is a real cross-block FPR pseudo, never a
      // reload-emitted output-reload scratch register.
      if (p == t || cfg.rpo_blocks[p].successors.size() != 1 ||
          cfg.rpo_blocks[p].successors[0] != t || !cfg.rpo_blocks[p].addr_vec_targets.empty() ||
          bp[p].steps.empty() ||
          (cfg.rpo_blocks[p].has_label && p < df.live_in.size() && (df.live_in[p] & fpr_m) != 0)) {
        all_preds_match = false;
        break;
      }
      const auto& steps_p = bp[p].steps;
      const auto& esums_p = all_esums[p];
      const size_t nsp = steps_p.size();
      std::optional<size_t> prod_s;
      size_t non_jump_after_prod = 0;
      for (size_t rev = nsp; rev > 0; --rev) {
        const size_t k = rev - 1;
        const RtlExpr& pk = steps_p[k].pn->pattern;
        if (esums_p[k].is_call) break;
        if (!steps_p[k].in_slot && IsAnyControlTransferPattern(pk)) continue;
        if ((esums_p[k].defs & fpr_m) != 0) {
          if (pk.IsSet() && pk.SetDest().IsHardReg() && !pk.SetDest().flags.integrated &&
              pk.SetDest().RegNo() == fpr_r && pk.SetDest().mode == fp_mode) {
            const RtlOp sop = pk.SetSrc().op;
            if (sop != RtlOp::kReg && sop != RtlOp::kMem && sop != RtlOp::kConstDouble &&
                sop != RtlOp::kCall && sop != RtlOp::kSubreg &&
                (runs_sched2 || non_jump_after_prod == 0)) {
              prod_s = k;
            }
          }
          break;
        }
        if ((esums_p[k].uses & fpr_m) != 0 ||
            ((esums_p[k].uses | esums_p[k].defs) & dst_gpr_m) != 0) {
          break;
        }
        ++non_jump_after_prod;
      }
      if (!prod_s.has_value()) {
        all_preds_match = false;
        break;
      }
      matched_preds.emplace_back(p, *prod_s);
    }
    if (!all_preds_match) continue;

    StripStage0RegDeadOnStep(&bp[t], &steps_t[out_s], fpr_r);
    for (const auto& [p, prod_s] : matched_preds) {
      auto& steps_p = bp[p].steps;
      const auto& esums_p = all_esums[p];
      if ((esums_p[prod_s].uses & fpr_m) == 0) continue;
      bool is_reload_other_scratch = false;
      for (size_t prev = prod_s; prev > 0; --prev) {
        const size_t pi = prev - 1;
        if ((esums_p[pi].defs & fpr_m) != 0) {
          const RtlExpr& ppat = steps_p[pi].pn->pattern;
          int64_t poff = 0, psz = 0;
          if ((esums_p[pi].uses & fpr_m) == 0 && ppat.IsSet() && ppat.SetDest().IsHardReg() &&
              ppat.SetDest().RegNo() == fpr_r &&
              (ppat.SetSrc().IsHardReg() || (ExtractStage0SpMem(ppat.SetSrc(), &poff, &psz) &&
                                             proven_spill_offsets.contains(poff)))) {
            is_reload_other_scratch = true;
          }
          break;
        }
        if ((esums_p[pi].uses & fpr_m) != 0 || esums_p[pi].is_call ||
            IsAnyControlTransferPattern(steps_p[pi].pn->pattern)) {
          break;
        }
      }
      if (is_reload_other_scratch) {
        if (!steps_p[prod_s].in_slot) {
          StripStage0RegDeadOnStep(&bp[p], &steps_p[prod_s], fpr_r);
        }
      } else if (steps_p[prod_s].in_slot) {
        // Mirrors `flow.c:2506-2515`, `reorg.c:918-920`, and
        // `AttributeStage0PostReloadRegNotes` (`:2631-2704`): a 2-operand RMW
        // delay-slot producer whose non-RMW source also dies needs one
        // `(REG_DEAD (const_int 0))` per dying non-RMW operand PLUS one for the
        // RMW self-def `fpr_r`.
        const RegMask fixed_slot_mask =
            (RegMask{1} << 0) | (RegMask{1} << 28) | (RegMask{1} << 29) |
            (cfg.sideband.frame_pointer_needed ? (RegMask{1} << 30) : RegMask{0});
        RegMask direct_mask = esums_p[prod_s].uses & ~esums_p[prod_s].defs &
                              ~all_live_after[p][prod_s] & ~fixed_slot_mask;
        size_t non_rmw_dying_operands = 0;
        for (int r = 0; r < kMipsFirstPseudoRegister; ++r) {
          if ((direct_mask & (RegMask{1} << r)) == 0) continue;
          int nregs = MipsHardRegNregs(r, esums_p[prod_s].use_modes[r], df.gp64, df.fp64);
          if (nregs > 1 && (r & 1) != 0 &&
              ((r >= 32 && r < 64 && !df.fp64) || (r < 32 && !df.gp64))) {
            nregs = 1;
          }
          bool all_in_mask = (nregs >= 1 && r + nregs <= kMipsFirstPseudoRegister);
          for (int k = 0; k < nregs && all_in_mask; ++k) {
            if ((direct_mask & (RegMask{1} << (r + k))) == 0) all_in_mask = false;
          }
          if (!all_in_mask) nregs = 1;
          ++non_rmw_dying_operands;
          for (int k = 0; k < nregs; ++k) direct_mask &= ~(RegMask{1} << (r + k));
        }
        if (CountConstZeroRegDeadNotes(steps_p[prod_s].pn->reg_notes) <
            non_rmw_dying_operands + 1) {
          steps_p[prod_s].pn->reg_notes.push_back(RtlRegNote{
              .kind = RtlMachineMode::kRegDead,
              .list_op = RtlOp::kExprList,
              .datum = RtlExpr::MakeConstInt(0),
          });
          bp[p].dirty[steps_p[prod_s].insn_idx] = true;
        }
      } else if (!HasRegNote(steps_p[prod_s].pn->reg_notes, RtlMachineMode::kRegDead, fpr_r)) {
        steps_p[prod_s].pn->reg_notes.insert(steps_p[prod_s].pn->reg_notes.begin(),
                                             RtlRegNote{
                                                 .kind = RtlMachineMode::kRegDead,
                                                 .list_op = RtlOp::kExprList,
                                                 .datum = steps_p[prod_s].pn->pattern.SetDest(),
                                             });
        bp[p].dirty[steps_p[prod_s].insn_idx] = true;
      }
    }
  }
}

// Mirrors `reload1.c:6490, 6583` (`emit_reload_insns`) + `reorg.c:3405-3435`
// (`fill_slots_from_thread`): collects proven spill stores
// `(set (mem [sp+off]) (reg scr))` in block `b > 0` whose non-copy output-reload
// producer was stolen (or copied with label split) into a predecessor jump's
// target-thread delay slot `insn/s` (`in_struct == true`). Such stores never
// carry `(REG_DEAD scr)`, and their `scr_m` is only live-in to `b` because of
// `reorg`'s cross-block delay-slot fill (not a pre-reload cross-block pseudo).
struct Stage0TargetStolenSpillStoreSite {
  size_t b = 0;
  size_t s = 0;
  int scr = -1;
  RegMask scr_m = 0;
};

std::vector<Stage0TargetStolenSpillStoreSite> CollectTargetStolenStage0SpillStoreSites(
    const RtlControlFlowGraph& cfg, const HardRegDataflowResult& df,
    const absl::btree_set<int64_t>& caller_save_offsets,
    const absl::btree_set<int64_t>& proven_spill_offsets,
    const std::vector<std::vector<HardRegElemSummary>>& all_esums,
    const std::vector<Stage0BlockParsed>& bp) {
  std::vector<Stage0TargetStolenSpillStoreSite> sites;
  const size_t nb = cfg.rpo_blocks.size();
  if (cfg.pass != RtlPassKind::kDbr || nb < 2 || proven_spill_offsets.empty()) return sites;

  std::vector<absl::btree_set<size_t>> preds(nb);
  std::vector<bool> has_addr_vec_pred(nb, false);
  for (size_t p = 0; p < nb; ++p) {
    for (size_t succ : cfg.rpo_blocks[p].successors) {
      if (succ < nb) preds[succ].insert(p);
    }
    for (size_t target : cfg.rpo_blocks[p].addr_vec_targets) {
      if (target < nb) {
        preds[target].insert(p);
        has_addr_vec_pred[target] = true;
      }
    }
  }

  auto is_non_copy_output_def_of = [&](const RtlExpr& pdef, const HardRegElemSummary& es,
                                       RegMask scr_m) -> bool {
    if (es.is_call || (es.defs & scr_m) == 0) return false;
    if (pdef.IsSet()) {
      return !pdef.SetSrc().IsReg();
    }
    if (pdef.IsParallel()) {
      for (const RtlExpr& el : pdef.children) {
        if (el.IsSet() && el.SetDest().IsHardReg() && !el.SetDest().flags.integrated &&
            !el.SetSrc().IsReg() &&
            (HardRegBitMask(el.SetDest().RegNo(), el.SetDest().mode, df.gp64, df.fp64) & scr_m) ==
                scr_m) {
          return true;
        }
      }
    }
    return false;
  };

  for (size_t b = 1; b < nb; ++b) {
    if (preds[b].empty() || has_addr_vec_pred[b] || bp[b].steps.empty()) continue;
    const auto& steps_b = bp[b].steps;
    const size_t nsb = steps_b.size();
    for (size_t s = 0; s < nsb; ++s) {
      const RtlExpr& pat = steps_b[s].pn->pattern;
      if (pat.op == RtlOp::kNote || pat.op == RtlOp::kCodeLabel) continue;
      int64_t off = 0, sz = 0;
      const RtlExpr* store_src_reg = nullptr;
      if (pat.IsSet() && ExtractStage0SpMem(pat.SetDest(), &off, &sz)) {
        if (pat.SetSrc().IsHardReg()) {
          store_src_reg = &pat.SetSrc();
        } else if (pat.SetSrc().IsSubreg() && pat.SetSrc().int_val == 0 &&
                   !pat.SetSrc().children.empty() && pat.SetSrc().children[0].IsHardReg()) {
          store_src_reg = &pat.SetSrc().children[0];
        }
      }
      if (store_src_reg == nullptr || caller_save_offsets.contains(off) ||
          !ResolveProvenBigEndianSpillOffset(off, sz, proven_spill_offsets, df.gp64).has_value()) {
        continue;
      }
      const int scr = store_src_reg->RegNo();
      const RegMask scr_m = HardRegBitMask(scr, store_src_reg->mode, df.gp64, df.fp64);
      bool clean_prefix = true;
      for (size_t k = 0; k < s; ++k) {
        if ((all_esums[b][k].defs & scr_m) != 0 || (all_esums[b][k].uses & scr_m) != 0 ||
            all_esums[b][k].is_call || IsAnyControlTransferPattern(steps_b[k].pn->pattern)) {
          clean_prefix = false;
          break;
        }
      }
      if (!clean_prefix) continue;

      bool all_preds_match = true;
      bool saw_stolen_slot_pred = false;
      for (size_t p : preds[b]) {
        if (p == b || bp[p].steps.empty()) {
          all_preds_match = false;
          break;
        }
        const auto& steps_p = bp[p].steps;
        size_t last_s = steps_p.size();
        while (last_s > 0 && steps_p[last_s - 1].pn->pattern.op == RtlOp::kNote) --last_s;
        if (last_s == 0) {
          all_preds_match = false;
          break;
        }
        const size_t head_s = last_s - 1;
        const bool is_taken_stolen_slot =
            head_s >= 1 && steps_p[head_s].is_seq && !steps_p[head_s].in_slot &&
            steps_p[head_s - 1].in_slot &&
            steps_p[head_s - 1].insn_idx == steps_p[head_s].insn_idx &&
            bp[p].seq_head_wraps[steps_p[head_s].insn_idx].op == RtlOp::kJumpInsn &&
            bp[p].seq_slot_wraps[steps_p[head_s].insn_idx].flags.in_struct &&
            (p + 1 != b || IsSimpleUncondJumpSummaryPattern(steps_p[head_s].pn->pattern)) &&
            is_non_copy_output_def_of(steps_p[head_s - 1].pn->pattern, all_esums[p][head_s - 1],
                                      scr_m);
        if (is_taken_stolen_slot) {
          saw_stolen_slot_pred = true;
          continue;
        }
        // Mirrors `reorg.c:3120-3435, 3691-3714` (`fill_slots_from_thread` with
        // `thread_if_true == 0`, `own_thread == 1`): `reorg` may steal a spill
        // output-reload def `scr` from the sole fallthrough block `b == p + 1`
        // into a non-annulled conditional branch delay slot (`!in_struct`) when
        // `scr` is dead on the taken edge and dies at the spill store in `b`.
        bool is_fallthrough_stolen_slot = false;
        if (preds[b].size() == 1 && p + 1 == b && head_s >= 1 && steps_p[head_s].is_seq &&
            !steps_p[head_s].in_slot && steps_p[head_s - 1].in_slot &&
            steps_p[head_s - 1].insn_idx == steps_p[head_s].insn_idx &&
            bp[p].seq_head_wraps[steps_p[head_s].insn_idx].op == RtlOp::kJumpInsn &&
            !bp[p].seq_head_wraps[steps_p[head_s].insn_idx].flags.unchanging &&
            !bp[p].seq_slot_wraps[steps_p[head_s].insn_idx].flags.in_struct &&
            IsConditionalJumpPattern(steps_p[head_s].pn->pattern) &&
            cfg.rpo_blocks[p].successors.size() == 2 &&
            is_non_copy_output_def_of(steps_p[head_s - 1].pn->pattern, all_esums[p][head_s - 1],
                                      scr_m)) {
          const size_t taken_succ = (cfg.rpo_blocks[p].successors[0] == b)
                                        ? cfg.rpo_blocks[p].successors[1]
                                        : cfg.rpo_blocks[p].successors[0];
          bool scr_dead_after_store = true;
          bool redefined_after_s = false;
          for (size_t k = s + 1; k < nsb; ++k) {
            if ((all_esums[b][k].uses & scr_m) != 0) {
              scr_dead_after_store = false;
              break;
            }
            if ((all_esums[b][k].defs & scr_m) == scr_m) {
              redefined_after_s = true;
              break;
            }
          }
          if (scr_dead_after_store && !redefined_after_s && (df.live_out[b] & scr_m) != 0) {
            scr_dead_after_store = false;
          }
          if (scr_dead_after_store && taken_succ < nb && (df.live_in[taken_succ] & scr_m) == 0) {
            is_fallthrough_stolen_slot = true;
          }
        }
        if (is_fallthrough_stolen_slot) {
          saw_stolen_slot_pred = true;
          continue;
        }
        // Mirrors `reorg.c:3428-3434` (`!own_thread`): when `reorg` copies
        // `trial` into another predecessor's `insn/s` and redirects to a new
        // label after `trial`, the fall-through predecessor `p == b - 1` ends
        // directly with `trial` (non-copy output-reload def of `scr_m`).
        bool is_split_fallthrough_def = false;
        if (p + 1 == b && !steps_p[head_s].is_seq &&
            !IsAnyControlTransferPattern(steps_p[head_s].pn->pattern)) {
          for (size_t rev = last_s; rev > 0; --rev) {
            const size_t k = rev - 1;
            if ((all_esums[p][k].defs & scr_m) != 0) {
              is_split_fallthrough_def =
                  is_non_copy_output_def_of(steps_p[k].pn->pattern, all_esums[p][k], scr_m);
              break;
            }
            if ((all_esums[p][k].uses & scr_m) != 0 || all_esums[p][k].is_call ||
                IsAnyControlTransferPattern(steps_p[k].pn->pattern)) {
              break;
            }
          }
        }
        if (!is_split_fallthrough_def) {
          all_preds_match = false;
          break;
        }
      }
      if (all_preds_match && saw_stolen_slot_pred) {
        sites.push_back(
            Stage0TargetStolenSpillStoreSite{.b = b, .s = s, .scr = scr, .scr_m = scr_m});
      }
    }
  }
  return sites;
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

// Mirrors `reload.c:1575-1606` (`find_dummy_reload` / `find_reloads`): when an
// FP producer `(set (reg:SF/DF r_fpr) <fp_op>)` followed immediately by a
// cross-bank output reload `(set (reg:SF/DF r_gpr) (reg:SF/DF r_fpr))` reuses a
// dying input FPR `r_fpr` despite another dying input FPR `other_fpr` in the
// same insn, `reload.c:1578` scans `REG_NOTES` sequentially and selects the
// first eligible `REG_DEAD` FPR — proving `(REG_DEAD r_fpr)` precedes
// `(REG_DEAD other_fpr)`.
void PrioritizeReusedFprOutputReloadDeadNotes(const std::vector<HardRegElemSummary>& esums,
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
    if (r_gpr < 2 || r_gpr >= 32 || r_fpr < 32 || r_fpr >= 64) continue;
    const RtlExpr& prod = steps[i - 1].pn->pattern;
    if (esums[i - 1].is_call || !prod.IsSet() || !prod.SetDest().IsHardReg() ||
        prod.SetDest().RegNo() != r_fpr || prod.SetDest().mode != mv.SetSrc().mode ||
        prod.SetSrc().IsReg() || prod.SetSrc().IsMem() || prod.SetSrc().op == RtlOp::kConstDouble) {
      continue;
    }
    auto& notes = steps[i - 1].pn->reg_notes;
    size_t first_dead_fpr_idx = notes.size();
    size_t my_dead_idx = notes.size();
    for (size_t ni = 0; ni < notes.size(); ++ni) {
      if (notes[ni].kind == RtlMachineMode::kRegDead && notes[ni].datum.IsHardReg() &&
          notes[ni].datum.RegNo() >= 32 && notes[ni].datum.RegNo() < 64) {
        if (first_dead_fpr_idx == notes.size()) first_dead_fpr_idx = ni;
        if (notes[ni].datum.RegNo() == r_fpr) {
          my_dead_idx = ni;
          break;
        }
      }
    }
    if (my_dead_idx < notes.size() && first_dead_fpr_idx < my_dead_idx) {
      RtlRegNote saved = std::move(notes[my_dead_idx]);
      notes.erase(notes.begin() + static_cast<ptrdiff_t>(my_dead_idx));
      notes.insert(notes.begin() + static_cast<ptrdiff_t>(first_dead_fpr_idx), std::move(saved));
      blk_parsed->dirty[steps[i - 1].insn_idx] = true;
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

// Build forward execution step order for a block parsed by `ParseStage0Blocks`,
// placing a non-call `JUMP_INSN` `SEQUENCE` branch head (`i + 1`) ahead of its
// delay slot (`i`).
std::vector<size_t> BuildStage0ForwardExecOrder(const std::vector<Stage0StepRef>& steps,
                                                const std::vector<HardRegElemSummary>& esums) {
  std::vector<size_t> order;
  order.reserve(steps.size());
  for (size_t i = 0; i < steps.size(); ++i) {
    if (steps[i].in_slot && i + 1 < steps.size() && !steps[i + 1].in_slot &&
        steps[i + 1].insn_idx == steps[i].insn_idx && !esums[i + 1].is_call) {
      order.push_back(i + 1);
      order.push_back(i);
      ++i;
      continue;
    }
    order.push_back(i);
  }
  return order;
}

absl::btree_map<int64_t, std::vector<bool>> ComputeStage0BlockSpillSlotLiveAfter(
    const HardRegDataflowResult& df, size_t b, const Stage0BlockParsed& blk_bp,
    const absl::btree_set<int64_t>& proven_spill_offsets,
    const absl::btree_map<int64_t, std::vector<bool>>& spill_live_out) {
  const auto& steps = blk_bp.steps;
  const size_t ns = steps.size();
  absl::btree_map<int64_t, std::vector<bool>> slot_live_after;
  for (int64_t off : proven_spill_offsets) {
    std::vector<bool> la(ns, false);
    bool cur = spill_live_out.at(off)[b];
    auto step_spill = [&](size_t idx, bool kill_allowed) {
      la[idx] = cur;
      const RtlExpr& pat = steps[idx].pn->pattern;
      int64_t moff = 0, msz = 0;
      if (pat.IsSet() && ExtractStage0SpMem(pat.SetDest(), &moff, &msz) && moff == off) {
        if (kill_allowed) cur = false;
      } else if (pat.IsSet() && ExtractStage0SpillReadMem(pat.SetSrc(), &moff, &msz) != nullptr &&
                 ResolveProvenBigEndianSpillOffset(moff, msz, proven_spill_offsets, df.gp64) ==
                     off) {
        cur = true;
      }
    };
    for (size_t rev = ns; rev > 0; --rev) {
      const size_t idx = rev - 1;
      // Mirrors `ParseStage0Blocks` + `ComputeStage0BlockLiveAfterSteps`:
      // `steps` stores a `SEQUENCE` delay slot before its head. For a non-call
      // `JUMP_INSN` `SEQUENCE`, the delay slot executes AFTER the branch head,
      // so reverse liveness must visit `slot` (`idx - 1`) before `head` (`idx`).
      const bool is_non_call_seq_head =
          !steps[idx].in_slot && rev >= 2 && steps[idx - 1].in_slot &&
          steps[idx - 1].insn_idx == steps[idx].insn_idx &&
          !IsCallPattern(steps[idx].pn->pattern) &&
          blk_bp.seq_head_wraps[steps[idx].insn_idx].op != RtlOp::kCallInsn;
      if (is_non_call_seq_head) {
        const size_t slot_idx = idx - 1;
        const bool annulled_slot =
            blk_bp.seq_slot_wraps[steps[slot_idx].insn_idx].flags.in_struct &&
            blk_bp.seq_head_wraps[steps[idx].insn_idx].flags.unchanging;
        step_spill(slot_idx, /*kill_allowed=*/!annulled_slot);
        step_spill(idx, /*kill_allowed=*/true);
        --rev;
        continue;
      }
      step_spill(idx, /*kill_allowed=*/true);
    }
    slot_live_after[off] = std::move(la);
  }
  return slot_live_after;
}

// Mirrors `reload1.c:5276-5356, 5733-5751` (`choose_reload_regs` /
// `find_equiv_reg` + `emit_reload_insns`), `calls.c:2169-2195`, and
// `sched.c:2092-2102`: when a spill-slot copy store
// `(set (mem:M [sp+off]) (reg:M scr))` has either a reload-inherited input copy
// `(set (reg:M rel_r) (reg:M scr))` into a proven spill register `rel_r` or
// (for an unmodified `B0` incoming ABI arg `scr`, or an untouched `CALL_INSN`
// return hard register `scr`) a direct in-place inherited read carrying
// `(REG_DEAD scr)`, relocate `(REG_DEAD scr)` back onto the copy store `s`.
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
  if (store_has_dead) return;
  bool is_direct_abi_seed = false;
  if (b == 0 && (df.live_in[0] & scr_m) == scr_m &&
      ((scr >= 4 && scr <= 7) || scr == 44 || scr == 46)) {
    is_direct_abi_seed = true;
    for (size_t prev = 0; prev < s; ++prev) {
      if ((esums[prev].defs & scr_m) != 0) {
        is_direct_abi_seed = false;
        break;
      }
    }
  } else if (scr == 2 || scr == 3 || scr == 32 || scr == 33) {
    auto is_exact_call_return_def = [&](const RtlExpr& cpat) -> bool {
      const RtlExpr* set_el =
          cpat.IsSet() ? &cpat
                       : (cpat.IsParallel() && !cpat.children.empty() && cpat.children[0].IsSet()
                              ? &cpat.children[0]
                              : nullptr);
      return set_el != nullptr && set_el->SetSrc().op == RtlOp::kCall &&
             set_el->SetDest().IsHardReg() && !set_el->SetDest().IsArgPointerReg() &&
             ((set_el->SetDest().RegNo() == scr && set_el->SetDest().mode == pat.SetSrc().mode) ||
              ((HardRegBitMask(set_el->SetDest().RegNo(), set_el->SetDest().mode, df.gp64,
                               df.fp64) &
                scr_m) == scr_m));
    };
    for (size_t prev = s; prev > 0; --prev) {
      const size_t pi = prev - 1;
      const RtlExpr& ppat = steps[pi].pn->pattern;
      if (esums[pi].is_call) {
        is_direct_abi_seed = is_exact_call_return_def(ppat);
        break;
      }
      if (IsAnyControlTransferPattern(ppat) || ((esums[pi].uses | esums[pi].defs) & scr_m) != 0) {
        break;
      }
    }
  }
  if (!is_direct_abi_seed) return;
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

// Mirrors `flow.c:2506-2515` + `reload1.c:2362-2371` (`alter_reg`): maps each
// effective spill slot offset to its canonical `MEM` AST across the CFG
// (widest byte size; on same-size cross-bank `SI <-> SF` / `DI <-> DF` mode
// punning, prefer the defining store's `MEM` mode) so a dying subword or
// cross-bank mode-punned load upgrades its `(REG_DEAD ...)` datum to the
// underlying spilled pseudo's `reg_equiv_mem`.
absl::btree_map<int64_t, RtlExpr> CollectWideSpillMemByOffset(
    const std::vector<Stage0BlockParsed>& bp, const absl::btree_set<int64_t>& spill_offsets) {
  absl::btree_map<int64_t, RtlExpr> wide_mem;
  absl::btree_map<int64_t, int64_t> wide_sz;
  absl::btree_map<int64_t, bool> wide_from_store;
  for (const Stage0BlockParsed& blk : bp) {
    for (const Stage0StepRef& st : blk.steps) {
      auto walk = [&](const auto& self, const RtlExpr& n, bool is_set_dest) -> void {
        if (n.op == RtlOp::kSet && n.children.size() == 2) {
          self(self, n.children[0], true);
          self(self, n.children[1], false);
          return;
        }
        int64_t off = 0, sz = 0;
        if (ExtractStage0SpMem(n, &off, &sz) && spill_offsets.contains(off)) {
          const auto sit = wide_sz.find(off);
          const bool prefer_store =
              sit != wide_sz.end() && sz == sit->second && is_set_dest && !wide_from_store[off];
          if (sit == wide_sz.end() || sz > sit->second || prefer_store) {
            wide_sz[off] = sz;
            wide_mem[off] = n;
            wide_from_store[off] = is_set_dest;
          }
          return;
        }
        for (const RtlExpr& ch : n.children) self(self, ch, false);
      };
      walk(walk, st.pn->pattern, false);
    }
  }
  return wide_mem;
}

const RtlExpr& ResolveWideSpillDeadMem(
    const RtlExpr& read_mem, int64_t wide_off, int64_t read_sz,
    const absl::btree_map<int64_t, RtlExpr>& wide_spill_mem_by_off) {
  if (const auto it = wide_spill_mem_by_off.find(wide_off); it != wide_spill_mem_by_off.end()) {
    int64_t woff = 0, wsz = 0;
    if (ExtractStage0SpMem(it->second, &woff, &wsz) &&
        (wsz > read_sz || (wsz == read_sz && it->second.mode != read_mem.mode))) {
      return it->second;
    }
  }
  return read_mem;
}

// Builds reverse-execution step order along CFG edge `p -> succ`, placing a
// non-call `SEQUENCE` delay slot after its branch head (and omitting an
// annulled branch-likely slot on the pure fallthrough edge).
std::vector<size_t> BuildStage0EdgeReverseSteps(
    const RtlControlFlowGraph& cfg, const std::vector<Stage0BlockParsed>& all_bp,
    const std::vector<std::vector<HardRegElemSummary>>& all_esums, size_t p, size_t succ) {
  const auto& psteps = all_bp[p].steps;
  const size_t nsp = psteps.size();
  const auto& succs = cfg.rpo_blocks[p].successors;
  const bool pure_ft = succ == p + 1 && std::any_of(succs.begin(), succs.end(),
                                                    [p](size_t sb) { return sb != p + 1; });
  std::vector<size_t> order;
  order.reserve(nsp);
  for (size_t rev = nsp; rev > 0; --rev) {
    const size_t s = rev - 1;
    if (!psteps[s].in_slot && rev >= 2 && psteps[s - 1].in_slot &&
        psteps[s - 1].insn_idx == psteps[s].insn_idx && !all_esums[p][s].is_call) {
      const size_t slot_s = s - 1;
      const bool annulled_slot =
          all_bp[p].seq_slot_wraps[psteps[slot_s].insn_idx].flags.in_struct &&
          all_bp[p].seq_head_wraps[psteps[s].insn_idx].flags.unchanging;
      if (!(annulled_slot && pure_ft)) {
        order.push_back(slot_s);
      }
      order.push_back(s);
      --rev;
      continue;
    }
    order.push_back(s);
  }
  return order;
}

// Mirrors `jump.c:2371-2534` (`do_cross_jump`) + `reload1.c:5641-6486`
// (`emit_reload_insns`): returns true when `succ` is a multi-predecessor join
// where `scr` dies within `succ` and every predecessor of `succ` defines `scr`
// via a proven spill-slot load from the same `wide_off`, indicating an input
// reload left behind in each arm when `do_cross_jump` merged the trailing
// consumer into `succ`.
bool IsCrossJumpSplitSpillReloadIntoSucc(
    const RtlControlFlowGraph& cfg, const HardRegDataflowResult& df, size_t succ, int scr,
    RegMask scr_m, int64_t wide_off, const absl::btree_set<int64_t>& proven_spill_offsets,
    const std::vector<Stage0BlockParsed>& all_bp,
    const std::vector<std::vector<HardRegElemSummary>>& all_esums) {
  const size_t nb = cfg.rpo_blocks.size();
  if (succ >= nb || succ >= df.can_exit.size()) return false;
  RegMask live_out_succ = df.can_exit[succ] ? df.live_at_exit : RegMask{0};
  ForEachStage0CfgSucc(cfg.rpo_blocks[succ], nb, [&](size_t s2) {
    if (s2 < df.live_in.size()) live_out_succ |= df.live_in[s2];
  });
  if ((live_out_succ & scr_m) != 0) return false;
  std::vector<size_t> preds;
  for (size_t p = 0; p < nb; ++p) {
    bool is_pred = false;
    ForEachStage0CfgSucc(cfg.rpo_blocks[p], nb, [&](size_t s2) {
      if (s2 == succ) is_pred = true;
    });
    if (is_pred) preds.push_back(p);
  }
  if (preds.size() < 2) return false;
  for (size_t p : preds) {
    if (p >= all_bp.size() || p >= all_esums.size()) return false;
    const auto& psteps = all_bp[p].steps;
    const auto& pesums = all_esums[p];
    const std::vector<size_t> p_rev = BuildStage0EdgeReverseSteps(cfg, all_bp, all_esums, p, succ);
    bool found_spill_load = false;
    for (size_t k : p_rev) {
      if (pesums[k].is_call) return false;
      if ((pesums[k].defs & scr_m) == 0) continue;
      const RtlExpr& pat = psteps[k].pn->pattern;
      int64_t poff = 0, psz = 0;
      bool pext = false;
      if (pat.IsSet() && pat.SetDest().IsReg() && pat.SetDest().RegNo() == scr &&
          ExtractStage0SpillReadMem(pat.SetSrc(), &poff, &psz, &pext) != nullptr && !pext &&
          ResolveProvenBigEndianSpillOffset(poff, psz, proven_spill_offsets, df.gp64) == wide_off) {
        found_spill_load = true;
      }
      break;
    }
    if (!found_spill_load) return false;
  }
  return true;
}

void NormalizeStage0SpillAndCallerSaveNotes(
    const RtlControlFlowGraph& cfg, const HardRegDataflowResult& df,
    const ParsedCompilerFlags& flags, size_t b, bool found_b0_sp, size_t b0_sp_step,
    const absl::btree_set<size_t>& prologue_save_steps,
    const absl::btree_set<int64_t>& caller_save_offsets,
    const absl::btree_set<int64_t>& strict_proven_spill_offsets,
    const absl::btree_set<int64_t>& proven_spill_offsets,
    const absl::btree_map<int64_t, RtlExpr>& wide_spill_mem_by_off,
    const absl::btree_map<int64_t, std::vector<bool>>& spill_live_out,
    const std::vector<Stage0BlockParsed>& all_bp,
    const std::vector<std::vector<HardRegElemSummary>>& all_esums,
    const std::vector<HardRegElemSummary>& esums, const std::vector<RegMask>& live_after_step,
    RegMask func_non_dummy_spill_load_regs, Stage0BlockParsed* blk_bp, RegMask* block_spill_regs) {
  if (caller_save_offsets.empty() && proven_spill_offsets.empty()) return;
  auto& steps = blk_bp->steps;
  const size_t ns = steps.size();

  const absl::btree_map<int64_t, std::vector<bool>> slot_live_after =
      ComputeStage0BlockSpillSlotLiveAfter(df, b, *blk_bp, proven_spill_offsets, spill_live_out);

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
    const bool is_non_call_delay_slot = steps[s].in_slot && s + 1 < ns && !steps[s + 1].in_slot &&
                                        steps[s + 1].insn_idx == steps[s].insn_idx &&
                                        !esums[s + 1].is_call;
    if (is_spill_load && steps[s].in_slot && s > 0 && is_call_fusage_only_consumer(s - 1, scr_m)) {
      last_u = s - 1;
    } else if (!is_non_call_delay_slot) {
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
      // Mirrors `reload1.c:1968-1988, 3965-3971` and `flow.c:2506-2515`: a
      // direct copy `(set (reg:M scr) (mem:M [sp+off]))` of a dying spilled
      // pseudo into a live-out allocated hard register (`scr` live-in at a
      // labeled successor or function exit return reg, never redefined after
      // `s` in `b`) retains `(REG_DEAD slot_mem)` directly on `s`.
      if (is_spill_load && !is_non_call_delay_slot && !slot_reloaded_between &&
          !slot_live_after.at(off)[s] && (live_after_step[s] & scr_m) == scr_m &&
          !has_mem_dead_note(steps[s].pn->reg_notes, slot_mem)) {
        bool redefined_after = false;
        for (size_t k = s + 1; k < ns; ++k) {
          if ((esums[k].defs & scr_m) != 0) {
            redefined_after = true;
            break;
          }
        }
        bool live_into_labeled_succ_or_exit = false;
        const auto& rblk = cfg.rpo_blocks[b];
        if (rblk.successors.empty() && rblk.addr_vec_targets.empty()) {
          const RegMask ret_m =
              (RegMask{1} << 2) | (RegMask{1} << 3) | (RegMask{1} << 32) | (RegMask{1} << 33);
          live_into_labeled_succ_or_exit =
              (df.live_at_exit & scr_m) == scr_m && (scr_m & ret_m) == scr_m;
        } else {
          ForEachStage0CfgSucc(rblk, cfg.rpo_blocks.size(), [&](size_t succ) {
            if (cfg.rpo_blocks[succ].has_label && succ < df.live_in.size() &&
                (df.live_in[succ] & scr_m) == scr_m &&
                !IsCrossJumpSplitSpillReloadIntoSucc(cfg, df, succ, scr, scr_m, off,
                                                     proven_spill_offsets, all_bp, all_esums)) {
              live_into_labeled_succ_or_exit = true;
            }
          });
        }
        if (!redefined_after && live_into_labeled_succ_or_exit) {
          steps[s].pn->reg_notes.insert(steps[s].pn->reg_notes.begin(),
                                        RtlRegNote{
                                            .kind = RtlMachineMode::kRegDead,
                                            .list_op = RtlOp::kExprList,
                                            .datum = slot_mem,
                                        });
          blk_bp->dirty[steps[s].insn_idx] = true;
        }
      }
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
    // Mirrors `optabs.c:2429-2526` (`emit_no_conflict_block`) + `flow.c:2506-2515`:
    // a reload-expanded self-move `(set (reg:M scr) (mem:M [sp+off])) ;
    // (set (mem:M [sp+off]) (reg:M scr))` (`(set (reg:M p) (reg:M p))`) writes
    // the exact same spill slot `off` that `s` loaded; `slot_live_after[s]` is
    // false only because `last_u` overwrites `off`, never because `p` dies.
    if (slot_dies && is_spill_load && steps[last_u].pn->pattern.IsSet()) {
      int64_t woff = 0, wsz = 0;
      const RtlExpr& lpat = steps[last_u].pn->pattern;
      if (ExtractStage0SpMem(lpat.SetDest(), &woff, &wsz) &&
          ResolveProvenBigEndianSpillOffset(woff, wsz, proven_spill_offsets, df.gp64) == off &&
          lpat.SetSrc().IsHardReg() && lpat.SetSrc().RegNo() == scr) {
        slot_dies = false;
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
    // Mirrors `reload1.c:6300-6440` (`emit_reload_insns`): paradoxical subreg
    // output reloads of spilled subword pseudos emit `(set (mem:QI/HI [sp+off])
    // (subreg:QI/HI (reg:SI scr) 0))` alongside direct `(set (mem ...) (reg scr))`.
    const RtlExpr* store_src_reg = nullptr;
    if (pat.IsSet() && ExtractStage0SpMem(pat.SetDest(), &off, &sz)) {
      if (pat.SetSrc().IsReg()) {
        store_src_reg = &pat.SetSrc();
      } else if (pat.SetSrc().IsSubreg() && pat.SetSrc().int_val == 0 &&
                 !pat.SetSrc().children.empty() && pat.SetSrc().children[0].IsHardReg()) {
        store_src_reg = &pat.SetSrc().children[0];
      }
    }
    if (store_src_reg != nullptr) {
      if (caller_save_offsets.contains(off)) {
        StripStage0RegDeadOnStep(blk_bp, &steps[s], store_src_reg->RegNo());
      } else if (const std::optional<int64_t> wide_off =
                     ResolveProvenBigEndianSpillOffset(off, sz, proven_spill_offsets, df.gp64);
                 wide_off.has_value()) {
        const int scr = store_src_reg->RegNo();
        const RegMask scr_m = HardRegBitMask(scr, store_src_reg->mode, df.gp64, df.fp64);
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
              // Mirrors `reload1.c:3445-3508, 6923-6924`: a non-MEM RMW
              // (standalone `SET` or single-`SET` `PARALLEL` such as
              // `adddi3`/`subdi3`/`ashldi3`) on a non-dummy spill reg with an
              // earlier same-block def feeds a `delete_output_reload` chain,
              // not a dying pseudo input.
              const RtlExpr* pdef_ss = ExtractStage0SingleSet(pdef);
              const bool is_delete_output_rmw =
                  pdef_ss != nullptr && pdef_ss->SetSrc().op != RtlOp::kMem &&
                  IsStage0DeleteOutputReloadSpillRmw(
                      cfg, df, steps, esums, live_after_step, pi, scr, store_src_reg->mode, scr_m,
                      non_dummy_spill_load_regs, func_non_dummy_spill_load_regs);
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
                ppi.SetDest().mode == store_src_reg->mode &&
                ppi.SetSrc().mode == store_src_reg->mode && ppi.SetDest().RegNo() != scr) {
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
        } else if (pat.SetSrc().IsReg()) {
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
          RtlMachineMode dead_mode = store_src_reg->mode;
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
          const RtlExpr& dead_mem =
              ResolveWideSpillDeadMem(*read_mem, *wide_off, sz, wide_spill_mem_by_off);
          if (pat.SetDest().IsReg() && !is_extended) {
            const int scr = pat.SetDest().RegNo();
            const RegMask scr_m = HardRegBitMask(scr, pat.SetDest().mode, df.gp64, df.fp64);
            if (scr >= 32 && scr < 64 && block_spill_regs != nullptr) *block_spill_regs |= scr_m;
            apply_spill_consumer_dead_note(s, *wide_off, scr, scr_m, dead_mem,
                                           /*order_before_upgrade=*/true, /*is_spill_load=*/true);
          } else if (!slot_live_after.at(*wide_off)[s] &&
                     !has_mem_dead_note(steps[s].pn->reg_notes, dead_mem)) {
            // Mirrors `optabs.c:2441-2525` + `reload1.c:2362-2371, 2941-2970`:
            // direct `NO_CONFLICT` subreg loads and direct extending loads from
            // a proven spill slot retain `(REG_DEAD (mem:M [sp+off]))` on the
            // load itself when the slot dies.
            steps[s].pn->reg_notes.insert(steps[s].pn->reg_notes.begin(),
                                          RtlRegNote{
                                              .kind = RtlMachineMode::kRegDead,
                                              .list_op = RtlOp::kExprList,
                                              .datum = dead_mem,
                                          });
            blk_bp->dirty[steps[s].insn_idx] = true;
          }
        }
      }
    }
  }
  StripCleanCallerSavePreCallDeadNotes(df, caller_save_offsets, esums, blk_bp);
}

// Mirrors `reload1.c:3965-3981, 5186-5258` (`reload_as_needed` /
// `choose_reload_regs`) + `flow.c:2506-2515`: when a cross-bank GPR->FPR input
// reload `(set (reg:SF/DF fpr_r) (reg:SF/DF gpr_r))` (with callee-saved
// `gpr_r`) is consumed in `b` and then inherited across conditional `JUMP_INSN`
// fallthrough edges into unlabeled single-pred blocks (never live on taken
// edges), strip dataflow-synthesized `(REG_DEAD fpr_r)` on the dying inherited
// FP consumer and attach `(REG_DEAD gpr_r)` if `gpr_r` dies there.
void NormalizeCrossBlockFallthroughFprInputReloadNotes(
    const RtlControlFlowGraph& cfg, const HardRegDataflowResult& df,
    const std::vector<std::vector<HardRegElemSummary>>& all_esums,
    const std::vector<std::vector<RegMask>>& all_live_after,
    std::vector<Stage0BlockParsed>* bp_ptr) {
  auto& bp = *bp_ptr;
  const size_t nb = cfg.rpo_blocks.size();
  std::vector<std::vector<size_t>> preds(nb);
  for (size_t src_b = 0; src_b < nb; ++src_b) {
    ForEachStage0CfgSucc(cfg.rpo_blocks[src_b], nb, [&](size_t succ) {
      if (std::find(preds[succ].begin(), preds[succ].end(), src_b) == preds[succ].end()) {
        preds[succ].push_back(src_b);
      }
    });
  }
  auto is_pure_fp_consumer = [&](size_t blk_i, size_t idx) {
    const RtlExpr& pat = bp[blk_i].steps[idx].pn->pattern;
    return !all_esums[blk_i][idx].is_call && !IsAnyControlTransferPattern(pat) &&
           pat.op != RtlOp::kUse && pat.op != RtlOp::kClobber &&
           (!pat.IsSet() || (!pat.SetSrc().IsReg() && pat.SetSrc().op != RtlOp::kMem));
  };
  for (size_t b = 0; b + 1 < nb; ++b) {
    const auto& steps_b = bp[b].steps;
    const size_t ns_b = steps_b.size();
    if (ns_b < 2) continue;
    for (size_t s = 0; s + 1 < ns_b; ++s) {
      if (steps_b[s].in_slot) continue;
      const RtlExpr& pin = steps_b[s].pn->pattern;
      if (!pin.IsSet() || !pin.SetDest().IsReg() || pin.SetDest().flags.integrated ||
          (pin.SetDest().mode != RtlMachineMode::kSf &&
           pin.SetDest().mode != RtlMachineMode::kDf) ||
          pin.SetDest().RegNo() < 32 || pin.SetDest().RegNo() >= 64 || !pin.SetSrc().IsReg() ||
          pin.SetSrc().mode != pin.SetDest().mode) {
        continue;
      }
      const int fpr_r = pin.SetDest().RegNo();
      const int gpr_r = pin.SetSrc().RegNo();
      const bool gpr_is_callee_saved =
          (gpr_r >= 16 && gpr_r <= 23) || (gpr_r == 30 && !cfg.sideband.frame_pointer_needed);
      if (!gpr_is_callee_saved) continue;
      const RegMask fpr_m = HardRegBitMask(fpr_r, pin.SetDest().mode, df.gp64, df.fp64);
      const RegMask gpr_m = HardRegBitMask(gpr_r, pin.SetSrc().mode, df.gp64, df.fp64);
      if ((all_live_after[b].back() & fpr_m) != fpr_m) continue;
      bool saw_fp_consumer_in_b = false;
      bool ok_in_b = true;
      for (size_t k = s + 1; k < ns_b; ++k) {
        if (all_esums[b][k].is_call || (all_esums[b][k].defs & fpr_m) != 0 ||
            ((all_esums[b][k].uses | all_esums[b][k].defs) & gpr_m) != 0) {
          ok_in_b = false;
          break;
        }
        if ((all_esums[b][k].uses & fpr_m) != 0) {
          if (!is_pure_fp_consumer(b, k)) {
            ok_in_b = false;
            break;
          }
          saw_fp_consumer_in_b = true;
        }
      }
      if (!ok_in_b || !saw_fp_consumer_in_b) continue;
      size_t cur_b = b;
      size_t last_b = nb;
      size_t last_k = 0;
      bool chain_ok = true;
      while (cur_b + 1 < nb && chain_ok) {
        const size_t next_b = cur_b + 1;
        if (cfg.rpo_blocks[next_b].has_label || preds[next_b].size() != 1 ||
            preds[next_b][0] != cur_b || cfg.rpo_blocks[cur_b].has_trailing_barrier) {
          chain_ok = false;
          break;
        }
        bool live_on_taken = false;
        ForEachStage0CfgSucc(cfg.rpo_blocks[cur_b], nb, [&](size_t succ) {
          if (succ != next_b && (df.live_in[succ] & fpr_m) != 0) live_on_taken = true;
        });
        if (live_on_taken) {
          chain_ok = false;
          break;
        }
        const auto& nsteps = bp[next_b].steps;
        const std::vector<size_t> n_fwd = BuildStage0ForwardExecOrder(nsteps, all_esums[next_b]);
        bool died = false;
        for (size_t k : n_fwd) {
          if (all_esums[next_b][k].is_call || (all_esums[next_b][k].defs & fpr_m) != 0 ||
              ((all_esums[next_b][k].uses | all_esums[next_b][k].defs) & gpr_m) != 0) {
            chain_ok = false;
            break;
          }
          if ((all_esums[next_b][k].uses & fpr_m) != 0) {
            if (!is_pure_fp_consumer(next_b, k) || nsteps[k].in_slot) {
              chain_ok = false;
              break;
            }
            last_b = next_b;
            last_k = k;
            if ((all_live_after[next_b][k] & fpr_m) == 0) {
              died = true;
              break;
            }
          }
        }
        if (died) break;
        if (!chain_ok || nsteps.empty() || (all_live_after[next_b].back() & fpr_m) != fpr_m) {
          chain_ok = false;
          break;
        }
        cur_b = next_b;
      }
      if (!chain_ok || last_b >= nb) continue;
      StripStage0RegDeadOnStep(&bp[b], &bp[b].steps[s], gpr_r);
      auto& notes = bp[last_b].steps[last_k].pn->reg_notes;
      const bool can_attach_gpr_dead = (all_live_after[last_b][last_k] & gpr_m) == 0 &&
                                       (all_esums[last_b][last_k].defs & gpr_m) == 0 &&
                                       !HasRegNote(notes, RtlMachineMode::kRegDead, gpr_r);
      // Mirrors `reload1.c:5641-6486`: `reload` substitutes `fpr_r` for the
      // reloaded operand while leaving `(REG_DEAD gpr_r)` in the exact note
      // position of the dying operand (`flow.c:2504-2532`, `sched.c:2840-2890`).
      // Replace `(REG_DEAD fpr_r)` in place when present instead of erasing and
      // prepending at `notes.begin()`.
      bool replaced_in_place = false;
      const RtlMachineMode gpr_dead_mode = ResolveStage0FprInputReloadGprDeadMode(
          cfg, df, bp, all_esums, b, s, gpr_r, pin.SetSrc().mode);
      if (can_attach_gpr_dead) {
        for (RtlRegNote& n : notes) {
          if (n.kind == RtlMachineMode::kRegDead && n.datum.IsHardReg() &&
              !n.datum.IsArgPointerReg() && n.datum.RegNo() == fpr_r) {
            n.datum = MakeGccHardReg(gpr_dead_mode, gpr_r);
            bp[last_b].dirty[bp[last_b].steps[last_k].insn_idx] = true;
            replaced_in_place = true;
            break;
          }
        }
      }
      StripStage0RegDeadOnStep(&bp[last_b], &bp[last_b].steps[last_k], fpr_r);
      if (can_attach_gpr_dead && !replaced_in_place) {
        notes.insert(notes.begin(), RtlRegNote{
                                        .kind = RtlMachineMode::kRegDead,
                                        .list_op = RtlOp::kExprList,
                                        .datum = MakeGccHardReg(gpr_dead_mode, gpr_r),
                                    });
        bp[last_b].dirty[bp[last_b].steps[last_k].insn_idx] = true;
      }
    }
  }
}

void ApplyCrossBlockSpillLoadDeadNote(
    const HardRegDataflowResult& df, size_t last_b, size_t last_k, int scr, RegMask scr_m,
    int64_t wide_off, const RtlExpr& read_mem, int64_t read_sz, bool slot_reloaded_between,
    const absl::btree_set<int64_t>& proven_spill_offsets,
    const absl::btree_map<int64_t, RtlExpr>& wide_spill_mem_by_off,
    const absl::btree_map<int64_t, std::vector<bool>>& spill_live_out,
    const std::vector<std::vector<HardRegElemSummary>>& all_esums,
    std::vector<Stage0BlockParsed>* bp_ptr) {
  auto& bp = *bp_ptr;
  const absl::btree_map<int64_t, std::vector<bool>> slot_live_after_last =
      ComputeStage0BlockSpillSlotLiveAfter(df, last_b, bp[last_b], proven_spill_offsets,
                                           spill_live_out);
  bool slot_dies = !slot_reloaded_between && !slot_live_after_last.at(wide_off)[last_k];
  // Mirrors `flow.c:2506-2515` and `NormalizeStage0SpillAndCallerSaveNotes`:
  // an in-place RMW of a spilled pseudo at `(last_b, last_k)` followed by a
  // writeback store `(set (mem [sp+off]) scr)` sets and reads the same
  // pre-reload pseudo, so `(last_b, last_k)` never carries `(REG_DEAD mem)`.
  if (slot_dies && (all_esums[last_b][last_k].defs & scr_m) == scr_m) {
    const auto& last_steps = bp[last_b].steps;
    for (size_t k = last_k + 1; k < last_steps.size(); ++k) {
      int64_t woff = 0, wsz = 0;
      const RtlExpr& kpat = last_steps[k].pn->pattern;
      const bool stores_scr =
          kpat.IsSet() &&
          ((kpat.SetSrc().IsHardReg() && kpat.SetSrc().RegNo() == scr) ||
           (kpat.SetSrc().IsSubreg() && kpat.SetSrc().int_val == 0 &&
            kpat.SetSrc().children.size() == 1 && kpat.SetSrc().children[0].IsHardReg() &&
            kpat.SetSrc().children[0].RegNo() == scr));
      if (stores_scr && ExtractStage0SpMem(kpat.SetDest(), &woff, &wsz) &&
          ResolveProvenBigEndianSpillOffset(woff, wsz, proven_spill_offsets, df.gp64) == wide_off) {
        slot_dies = false;
        break;
      }
      if ((all_esums[last_b][k].defs & scr_m) != 0 || all_esums[last_b][k].is_call ||
          IsAnyControlTransferPattern(kpat)) {
        break;
      }
    }
  }
  auto note_covered_by_scr = [&](const RtlRegNote& n) -> bool {
    if (n.kind != RtlMachineMode::kRegDead || !n.datum.IsHardReg()) return false;
    const RegMask nm = HardRegBitMask(n.datum.RegNo(), n.datum.mode, df.gp64, df.fp64);
    return nm != 0 && (nm & ~scr_m) == 0;
  };
  auto& notes = bp[last_b].steps[last_k].pn->reg_notes;
  if (!slot_dies) {
    bool erased = false;
    for (auto it = notes.begin(); it != notes.end();) {
      if (note_covered_by_scr(*it)) {
        it = notes.erase(it);
        erased = true;
      } else {
        ++it;
      }
    }
    if (erased) {
      bp[last_b].dirty[bp[last_b].steps[last_k].insn_idx] = true;
    }
  } else {
    const RtlExpr& dead_mem =
        ResolveWideSpillDeadMem(read_mem, wide_off, read_sz, wide_spill_mem_by_off);
    const bool already_has_mem_dead =
        std::any_of(notes.begin(), notes.end(), [&](const RtlRegNote& n) {
          return n.kind == RtlMachineMode::kRegDead && n.datum == dead_mem;
        });
    bool placed_mem_dead = already_has_mem_dead;
    bool mutated = false;
    for (auto it = notes.begin(); it != notes.end();) {
      if (note_covered_by_scr(*it)) {
        if (!placed_mem_dead) {
          it->datum = dead_mem;
          placed_mem_dead = true;
          mutated = true;
          ++it;
        } else {
          it = notes.erase(it);
          mutated = true;
        }
      } else {
        ++it;
      }
    }
    if (!placed_mem_dead) {
      notes.insert(notes.begin(), RtlRegNote{
                                      .kind = RtlMachineMode::kRegDead,
                                      .list_op = RtlOp::kExprList,
                                      .datum = dead_mem,
                                  });
      mutated = true;
    }
    if (mutated) {
      bp[last_b].dirty[bp[last_b].steps[last_k].insn_idx] = true;
    }
  }
}

// Mirrors `reload1.c:3965-3981, 5186-5258` (`reload_as_needed` /
// `choose_reload_regs`): when a non-prologue proven reload spill load
// `(set (reg:M scr) (mem:M [sp+off]))` is consumed in `b` and then inherited
// across conditional `JUMP_INSN` fallthrough edges into unlabeled single-pred
// blocks (never live on taken edges), strip dataflow-synthesized `(REG_DEAD
// scr)` on the dying inherited consumer (or upgrade it to `(REG_DEAD slot_mem)`
// when the spill slot itself dies there).
void NormalizeCrossBlockFallthroughSpillLoadDeadNotes(
    const RtlControlFlowGraph& cfg, const HardRegDataflowResult& df, bool found_b0_sp,
    size_t b0_sp_step, const absl::btree_set<size_t>& prologue_save_steps,
    const absl::btree_set<int64_t>& caller_save_offsets,
    const absl::btree_set<int64_t>& proven_spill_offsets,
    const absl::btree_map<int64_t, RtlExpr>& wide_spill_mem_by_off,
    const absl::btree_map<int64_t, std::vector<bool>>& spill_live_out,
    const std::vector<std::vector<HardRegElemSummary>>& all_esums,
    const std::vector<std::vector<RegMask>>& all_live_after,
    std::vector<Stage0BlockParsed>* bp_ptr) {
  if (proven_spill_offsets.empty()) return;
  auto& bp = *bp_ptr;
  const size_t nb = cfg.rpo_blocks.size();
  std::vector<std::vector<size_t>> preds(nb);
  for (size_t src_b = 0; src_b < nb; ++src_b) {
    ForEachStage0CfgSucc(cfg.rpo_blocks[src_b], nb, [&](size_t succ) {
      if (std::find(preds[succ].begin(), preds[succ].end(), src_b) == preds[succ].end()) {
        preds[succ].push_back(src_b);
      }
    });
  }
  for (size_t b = 0; b + 1 < nb; ++b) {
    const auto& steps_b = bp[b].steps;
    const size_t ns_b = steps_b.size();
    if (ns_b < 2) continue;
    for (size_t s = 0; s + 1 < ns_b; ++s) {
      if (steps_b[s].in_slot) continue;
      if (b == 0 && ((found_b0_sp && s <= b0_sp_step) || prologue_save_steps.contains(s))) continue;
      const RtlExpr& pat = steps_b[s].pn->pattern;
      if (!pat.IsSet() || !pat.SetDest().IsHardReg() || pat.SetDest().flags.integrated) continue;
      int64_t off = 0, sz = 0;
      bool is_extended = false;
      const RtlExpr* read_mem = ExtractStage0SpillReadMem(pat.SetSrc(), &off, &sz, &is_extended);
      if (read_mem == nullptr || is_extended || caller_save_offsets.contains(off)) continue;
      const std::optional<int64_t> wide_off =
          ResolveProvenBigEndianSpillOffset(off, sz, proven_spill_offsets, df.gp64);
      if (!wide_off.has_value()) continue;
      const int scr = pat.SetDest().RegNo();
      const RegMask scr_m = HardRegBitMask(scr, pat.SetDest().mode, df.gp64, df.fp64);
      if ((all_live_after[b].back() & scr_m) != scr_m) continue;
      bool saw_use_in_b = false;
      bool slot_reloaded_between = false;
      bool ok_in_b = true;
      for (size_t k = s + 1; k < ns_b; ++k) {
        const RtlExpr& kpat = steps_b[k].pn->pattern;
        int64_t koff = 0, ksz = 0;
        if (kpat.IsSet() && ExtractStage0SpMem(kpat.SetDest(), &koff, &ksz) &&
            ResolveProvenBigEndianSpillOffset(koff, ksz, proven_spill_offsets, df.gp64) ==
                *wide_off) {
          ok_in_b = false;
          break;
        }
        if (kpat.IsSet() && ExtractStage0SpillReadMem(kpat.SetSrc(), &koff, &ksz) != nullptr &&
            ResolveProvenBigEndianSpillOffset(koff, ksz, proven_spill_offsets, df.gp64) ==
                *wide_off) {
          slot_reloaded_between = true;
        }
        if (all_esums[b][k].is_call || (all_esums[b][k].defs & scr_m) != 0) {
          ok_in_b = false;
          break;
        }
        if ((all_esums[b][k].uses & scr_m) != 0) saw_use_in_b = true;
      }
      if (!ok_in_b || !saw_use_in_b) continue;
      size_t cur_b = b;
      size_t last_b = nb;
      size_t last_k = 0;
      bool chain_ok = true;
      while (cur_b + 1 < nb && chain_ok) {
        const size_t next_b = cur_b + 1;
        if (cfg.rpo_blocks[next_b].has_label || preds[next_b].size() != 1 ||
            preds[next_b][0] != cur_b || cfg.rpo_blocks[cur_b].has_trailing_barrier) {
          chain_ok = false;
          break;
        }
        bool live_on_taken = false;
        ForEachStage0CfgSucc(cfg.rpo_blocks[cur_b], nb, [&](size_t succ) {
          if (succ != next_b && (df.live_in[succ] & scr_m) != 0) live_on_taken = true;
        });
        if (live_on_taken) {
          chain_ok = false;
          break;
        }
        const auto& nsteps = bp[next_b].steps;
        const std::vector<size_t> n_fwd = BuildStage0ForwardExecOrder(nsteps, all_esums[next_b]);
        bool died = false;
        for (size_t k : n_fwd) {
          const RtlExpr& kpat = nsteps[k].pn->pattern;
          int64_t koff = 0, ksz = 0;
          if (kpat.IsSet() && ExtractStage0SpMem(kpat.SetDest(), &koff, &ksz) &&
              ResolveProvenBigEndianSpillOffset(koff, ksz, proven_spill_offsets, df.gp64) ==
                  *wide_off) {
            chain_ok = false;
            break;
          }
          if (kpat.IsSet() && ExtractStage0SpillReadMem(kpat.SetSrc(), &koff, &ksz) != nullptr &&
              ResolveProvenBigEndianSpillOffset(koff, ksz, proven_spill_offsets, df.gp64) ==
                  *wide_off) {
            slot_reloaded_between = true;
          }
          if ((all_esums[next_b][k].uses & scr_m) != 0) {
            last_b = next_b;
            last_k = k;
            if ((all_live_after[next_b][k] & scr_m) == 0 ||
                (all_esums[next_b][k].defs & scr_m) == scr_m) {
              died = true;
              break;
            }
          }
          if (all_esums[next_b][k].is_call || (all_esums[next_b][k].defs & scr_m) != 0) {
            chain_ok = false;
            break;
          }
        }
        if (died) break;
        if (!chain_ok || nsteps.empty() || (all_live_after[next_b].back() & scr_m) != scr_m) {
          chain_ok = false;
          break;
        }
        cur_b = next_b;
      }
      if (!chain_ok || last_b >= nb || bp[last_b].steps[last_k].in_slot) continue;
      ApplyCrossBlockSpillLoadDeadNote(df, last_b, last_k, scr, scr_m, *wide_off, *read_mem, sz,
                                       slot_reloaded_between, proven_spill_offsets,
                                       wide_spill_mem_by_off, spill_live_out, all_esums, bp_ptr);
    }
  }
}

// Mirrors `reload1.c:6480-6685` (`emit_reload_insns`) + `jump.c:2537-2584`
// (`do_cross_jump`) + `reorg.c:3903-3915` (`relax_delay_slots` /
// `redundant_insn`): when a labeled multi-predecessor merge block `b` consumes
// and kills a hard register `scr` that is defined via its own proven spill load
// `(set (reg:M scr) (mem:M [sp+off]))` from the exact same spill slot
// `*wide_off` in every direct predecessor `p in preds[b]` (either because
// `jump2` cross-jumped the common consumer tail across blocks or because
// `reorg` redirected a branch past a redundant spill load at the head of `b`),
// strip dataflow-synthesized `(REG_DEAD scr)` on the dying consumer in `b` (or
// upgrade it to `(REG_DEAD slot_mem)` when the spill slot itself dies there).
void NormalizeCrossBlockMultiPredSpillLoadDeadNotes(
    const RtlControlFlowGraph& cfg, const HardRegDataflowResult& df, bool found_b0_sp,
    size_t b0_sp_step, const absl::btree_set<size_t>& prologue_save_steps,
    const absl::btree_set<int64_t>& caller_save_offsets,
    const absl::btree_set<int64_t>& proven_spill_offsets,
    const absl::btree_map<int64_t, RtlExpr>& wide_spill_mem_by_off,
    const absl::btree_map<int64_t, std::vector<bool>>& spill_live_out,
    const std::vector<std::vector<HardRegElemSummary>>& all_esums,
    const std::vector<std::vector<RegMask>>& all_live_after,
    std::vector<Stage0BlockParsed>* bp_ptr) {
  if (proven_spill_offsets.empty()) return;
  auto& bp = *bp_ptr;
  const size_t nb = cfg.rpo_blocks.size();
  std::vector<std::vector<size_t>> preds(nb);
  for (size_t src_b = 0; src_b < nb; ++src_b) {
    ForEachStage0CfgSucc(cfg.rpo_blocks[src_b], nb, [&](size_t succ) {
      if (std::find(preds[succ].begin(), preds[succ].end(), src_b) == preds[succ].end()) {
        preds[succ].push_back(src_b);
      }
    });
  }

  auto build_edge_reverse_steps = [&](size_t p, size_t succ) -> std::vector<size_t> {
    return BuildStage0EdgeReverseSteps(cfg, bp, all_esums, p, succ);
  };

  struct PredSpillCand {
    int scr = -1;
    RtlMachineMode mode = RtlMachineMode::kVoid;
    RegMask scr_m = 0;
    int64_t wide_off = 0;
    const RtlExpr* read_mem = nullptr;
    int64_t read_sz = 0;
    bool reloaded_after = false;
  };

  for (size_t b = 1; b < nb; ++b) {
    if (!cfg.rpo_blocks[b].has_label || preds[b].size() < 2 || bp[b].steps.empty() ||
        std::find(preds[b].begin(), preds[b].end(), b) != preds[b].end()) {
      continue;
    }
    const size_t p0 = preds[b][0];
    const std::vector<size_t> p0_rev = build_edge_reverse_steps(p0, b);
    std::vector<PredSpillCand> cands;
    RegMask seen_defs = 0;
    absl::btree_set<int64_t> written_wide_offs;
    absl::btree_set<int64_t> reloaded_wide_offs;
    for (size_t s : p0_rev) {
      if (all_esums[p0][s].is_call) break;
      const RtlExpr& pat = bp[p0].steps[s].pn->pattern;
      int64_t off = 0, sz = 0;
      if (pat.IsSet() && ExtractStage0SpMem(pat.SetDest(), &off, &sz)) {
        if (const std::optional<int64_t> woff =
                ResolveProvenBigEndianSpillOffset(off, sz, proven_spill_offsets, df.gp64);
            woff.has_value()) {
          written_wide_offs.insert(*woff);
        }
      }
      if (!(p0 == 0 && ((found_b0_sp && s <= b0_sp_step) || prologue_save_steps.contains(s))) &&
          pat.IsSet() && pat.SetDest().IsHardReg() && !pat.SetDest().flags.integrated) {
        bool is_extended = false;
        const RtlExpr* read_mem = ExtractStage0SpillReadMem(pat.SetSrc(), &off, &sz, &is_extended);
        if (read_mem != nullptr && !is_extended && !caller_save_offsets.contains(off)) {
          if (const std::optional<int64_t> woff =
                  ResolveProvenBigEndianSpillOffset(off, sz, proven_spill_offsets, df.gp64);
              woff.has_value()) {
            const int scr = pat.SetDest().RegNo();
            const RegMask scr_m = HardRegBitMask(scr, pat.SetDest().mode, df.gp64, df.fp64);
            if ((seen_defs & scr_m) == 0 && (df.live_in[b] & scr_m) == scr_m &&
                !written_wide_offs.contains(*woff)) {
              cands.push_back(PredSpillCand{
                  .scr = scr,
                  .mode = pat.SetDest().mode,
                  .scr_m = scr_m,
                  .wide_off = *woff,
                  .read_mem = read_mem,
                  .read_sz = sz,
                  .reloaded_after = reloaded_wide_offs.contains(*woff),
              });
            }
            reloaded_wide_offs.insert(*woff);
          }
        }
      }
      seen_defs |= all_esums[p0][s].defs;
    }

    for (const PredSpillCand& cand : cands) {
      bool all_preds_match = true;
      bool slot_reloaded_between = cand.reloaded_after;
      for (size_t pi = 1; pi < preds[b].size() && all_preds_match; ++pi) {
        const size_t p = preds[b][pi];
        const std::vector<size_t> p_rev = build_edge_reverse_steps(p, b);
        bool found_match = false;
        for (size_t s : p_rev) {
          if (all_esums[p][s].is_call) break;
          const RtlExpr& pat = bp[p].steps[s].pn->pattern;
          int64_t off = 0, sz = 0;
          if (pat.IsSet() && ExtractStage0SpMem(pat.SetDest(), &off, &sz) &&
              ResolveProvenBigEndianSpillOffset(off, sz, proven_spill_offsets, df.gp64) ==
                  cand.wide_off) {
            break;
          }
          if ((all_esums[p][s].defs & cand.scr_m) != 0) {
            bool is_extended = false;
            const RtlExpr* rmem =
                (pat.IsSet() && pat.SetDest().IsHardReg() && !pat.SetDest().flags.integrated &&
                 pat.SetDest().RegNo() == cand.scr && pat.SetDest().mode == cand.mode &&
                 !(p == 0 && ((found_b0_sp && s <= b0_sp_step) || prologue_save_steps.contains(s))))
                    ? ExtractStage0SpillReadMem(pat.SetSrc(), &off, &sz, &is_extended)
                    : nullptr;
            if (rmem != nullptr && !is_extended && !caller_save_offsets.contains(off) &&
                ResolveProvenBigEndianSpillOffset(off, sz, proven_spill_offsets, df.gp64) ==
                    cand.wide_off) {
              found_match = true;
            }
            break;
          }
          if (pat.IsSet() && ExtractStage0SpillReadMem(pat.SetSrc(), &off, &sz) != nullptr &&
              ResolveProvenBigEndianSpillOffset(off, sz, proven_spill_offsets, df.gp64) ==
                  cand.wide_off) {
            slot_reloaded_between = true;
          }
        }
        if (!found_match) all_preds_match = false;
      }
      if (!all_preds_match) continue;

      const auto& bsteps = bp[b].steps;
      const std::vector<size_t> b_fwd = BuildStage0ForwardExecOrder(bsteps, all_esums[b]);
      size_t last_k = bsteps.size();
      bool died = false;
      bool b_ok = true;
      for (size_t k : b_fwd) {
        const RtlExpr& kpat = bsteps[k].pn->pattern;
        int64_t koff = 0, ksz = 0;
        if (kpat.IsSet() && ExtractStage0SpMem(kpat.SetDest(), &koff, &ksz) &&
            ResolveProvenBigEndianSpillOffset(koff, ksz, proven_spill_offsets, df.gp64) ==
                cand.wide_off) {
          b_ok = false;
          break;
        }
        if (kpat.IsSet() && ExtractStage0SpillReadMem(kpat.SetSrc(), &koff, &ksz) != nullptr &&
            ResolveProvenBigEndianSpillOffset(koff, ksz, proven_spill_offsets, df.gp64) ==
                cand.wide_off) {
          slot_reloaded_between = true;
        }
        if ((all_esums[b][k].uses & cand.scr_m) != 0) {
          if (all_esums[b][k].is_call || kpat.op == RtlOp::kUse) {
            b_ok = false;
            break;
          }
          last_k = k;
          if ((all_live_after[b][k] & cand.scr_m) == 0 ||
              (all_esums[b][k].defs & cand.scr_m) == cand.scr_m) {
            died = true;
            break;
          }
        }
        if (all_esums[b][k].is_call || (all_esums[b][k].defs & cand.scr_m) != 0) {
          b_ok = false;
          break;
        }
      }
      if (!b_ok || !died || last_k >= bsteps.size() || bsteps[last_k].in_slot) continue;
      ApplyCrossBlockSpillLoadDeadNote(df, b, last_k, cand.scr, cand.scr_m, cand.wide_off,
                                       *cand.read_mem, cand.read_sz, slot_reloaded_between,
                                       proven_spill_offsets, wide_spill_mem_by_off, spill_live_out,
                                       all_esums, bp_ptr);
    }
  }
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

// Mirrors `reload1.c:3445-3508` (`spill_hard_reg`), `reload1.c:5641-6130`
// (`emit_reload_insns`), `local-alloc.c:2103-2182` (`find_free_reg`), and
// `config/mips/mips.h:1186-1210, 1266-1273` (`FIXED_REGISTERS`,
// `CALL_USED_REGISTERS`, `HARD_REGNO_MODE_OK`):
// proven block spill registers (GPR or FPR, neither live-in nor live-out)
// loaded with a rematerialized constant (`const_int` or `const_double`) never
// receive `REG_DEAD` on their dying consumer on MIPS. When
// `require_free_lower_gpr` is true (function-wide GPR spill register used for a
// note-less `const_int` in a block without local stack spill loads under
// `!RunsSched2()`), verify a strictly lower non-fixed GPR is free across
// `[s .. last_u]`. When `require_free_lower_fpr` is true (function-wide
// non-boundary FPR spill register used for a note-less `const_double` that is
// read-and-dead without being overwritten at `last_u`), verify a strictly lower
// caller-saved FPR is completely untouched across the entire call-free segment
// containing `[s .. last_u]` (invariant under `sched2` reordering) so surviving
// `local_alloc` pseudos (`reload1.c:3471-3490`) are never stripped.
void StripProvenSpillConstDeadNotes(
    const RtlControlFlowGraph& cfg, const HardRegDataflowResult& df, size_t b,
    RegMask block_spill_regs, const std::vector<HardRegElemSummary>& esums,
    const std::vector<RegMask>& live_after_step, Stage0BlockParsed* blk_parsed,
    bool require_free_lower_gpr = false, bool sym_const_only = false,
    bool require_free_lower_fpr = false, bool allow_partial_gpr_overlap = false) {
  if (block_spill_regs == 0) return;
  auto& steps = blk_parsed->steps;
  const size_t ns = steps.size();
  const RegMask live_boundary = df.live_in[b] | df.live_out[b];
  auto has_free_lower_gpr = [&](size_t s_def, size_t s_end, int target_regno, RtlMachineMode mode) {
    // Mirrors `local-alloc.c:2103-2104, 2158-2182` (`#ifndef REG_ALLOC_ORDER`):
    // because `[s_def .. s_end]` crosses no call (`esums[k].is_call` breaks
    // below), `find_free_reg` scans all non-fixed GPRs `2..25` in natural order
    // (`2..15, 16..23, 24..25`) before `target_regno`.
    const int nw = MipsHardRegNregs(2, mode, df.gp64, df.fp64);
    const bool end_is_simple_set = steps[s_end].pn->pattern.IsSet();
    for (int cand = 2; cand < target_regno && cand <= 25; ++cand) {
      if (nw == 2 && ((cand % 2) != 0 || cand + nw > 26)) continue;
      const RegMask cm = HardRegBitMask(cand, mode, df.gp64, df.fp64);
      if ((esums[s_def].defs & cm) != 0 || (live_after_step[s_def] & cm) != 0 ||
          (esums[s_def].uses & cm) != 0) {
        continue;
      }
      bool free = true;
      for (size_t k = s_def + 1; k < s_end; ++k) {
        if ((esums[k].uses & cm) != 0 || (esums[k].defs & cm) != 0 ||
            (live_after_step[k] & cm) != 0) {
          free = false;
          break;
        }
      }
      if (free && (esums[s_end].uses & cm) == 0 &&
          (end_is_simple_set || (esums[s_end].defs & cm) == 0)) {
        return true;
      }
    }
    return false;
  };
  auto has_free_lower_fpr = [&](size_t s_def, size_t s_end, int target_regno, RtlMachineMode mode) {
    // Mirrors `local-alloc.c:2103-2104, 2158-2182` + `config/mips/mips.h:1186-1210,
    // 1266-1273`: check whether a strictly lower caller-saved FPR (`32..51`,
    // even-aligned on `-mfp32`) is completely untouched across the enclosing
    // call-free segment of block `b`, making the proof invariant to `sched2`.
    size_t seg_begin = s_def;
    while (seg_begin > 0 && !esums[seg_begin - 1].is_call) {
      --seg_begin;
    }
    size_t seg_end = s_end;
    while (seg_end + 1 < ns && !esums[seg_end + 1].is_call) {
      ++seg_end;
    }
    const RegMask seg_live_in = (seg_begin == 0) ? df.live_in[b] : live_after_step[seg_begin - 1];
    const RegMask seg_live_out = live_after_step[seg_end];
    const int step = df.fp64 ? 1 : 2;
    const int upper = std::min(target_regno, 52);
    for (int cand = 32; cand < upper; cand += step) {
      const RegMask cm = df.fp64 ? HardRegBitMask(cand, mode, df.gp64, df.fp64)
                                 : HardRegBitMask(cand, RtlMachineMode::kDf, df.gp64, df.fp64);
      if (((seg_live_in | seg_live_out) & cm) != 0) {
        continue;
      }
      bool free = true;
      for (size_t k = seg_begin; k <= seg_end; ++k) {
        if (((esums[k].uses | esums[k].defs | live_after_step[k]) & cm) != 0) {
          free = false;
          break;
        }
      }
      if (free) return true;
    }
    return false;
  };
  for (size_t s = 0; s + 1 < ns; ++s) {
    const RtlExpr& pat = steps[s].pn->pattern;
    if (!pat.IsSet() || !pat.SetDest().IsHardReg() || pat.SetDest().flags.integrated) {
      continue;
    }
    const RtlMachineMode mode = pat.SetDest().mode;
    const int regno = pat.SetDest().RegNo();
    const bool is_fp_const =
        !require_free_lower_gpr && !sym_const_only && pat.SetSrc().op == RtlOp::kConstDouble &&
        (!require_free_lower_fpr || steps[s].pn->reg_notes.empty()) &&
        (mode == RtlMachineMode::kSf || mode == RtlMachineMode::kDf) && regno >= 32 && regno < 64;
    const bool is_sym_or_label_const = pat.SetSrc().op == RtlOp::kSymbolRef ||
                                       pat.SetSrc().op == RtlOp::kLabelRef ||
                                       pat.SetSrc().op == RtlOp::kConst;
    const bool src_is_gpr_const =
        sym_const_only ? is_sym_or_label_const
                       : (pat.SetSrc().op == RtlOp::kConstInt || is_sym_or_label_const);
    const bool is_gpr_const =
        !require_free_lower_fpr && src_is_gpr_const && steps[s].pn->reg_notes.empty() &&
        (mode == RtlMachineMode::kQi || mode == RtlMachineMode::kHi ||
         mode == RtlMachineMode::kSi || mode == RtlMachineMode::kDi) &&
        ((regno >= 2 && regno <= 25) || (regno == 30 && !cfg.sideband.frame_pointer_needed));
    if (!is_fp_const && !is_gpr_const) continue;
    const RegMask reg_m = HardRegBitMask(regno, mode, df.gp64, df.fp64);
    const bool proven_spill = (is_fp_const || allow_partial_gpr_overlap)
                                  ? ((block_spill_regs & reg_m) != 0)
                                  : ((block_spill_regs & reg_m) == reg_m);
    if (!proven_spill || (live_boundary & reg_m) != 0) continue;
    size_t last_u = ns;
    bool all_pure_consumers = true;
    for (size_t k = s + 1; k < ns; ++k) {
      const RtlExpr& kpat = steps[k].pn->pattern;
      const bool is_cond_jump = IsConditionalJumpPattern(kpat);
      if (esums[k].is_call || (IsAnyControlTransferPattern(kpat) && !is_cond_jump)) break;
      if ((esums[k].uses & reg_m) != 0) {
        if (kpat.op == RtlOp::kUse || kpat.op == RtlOp::kClobber ||
            (kpat.IsSet() && (kpat.SetSrc().IsReg() || kpat.SetSrc().op == RtlOp::kMem))) {
          all_pure_consumers = false;
          break;
        }
        last_u = k;
        if (is_cond_jump || (esums[k].defs & reg_m) != 0 || (live_after_step[k] & reg_m) == 0) {
          break;
        }
      } else if (is_cond_jump || (esums[k].defs & reg_m) != 0) {
        break;
      }
    }
    if (all_pure_consumers && last_u < ns &&
        (!require_free_lower_gpr || has_free_lower_gpr(s, last_u, regno, mode)) &&
        (!require_free_lower_fpr || has_free_lower_fpr(s, last_u, regno, mode)) &&
        ((is_fp_const && !require_free_lower_fpr && (esums[last_u].defs & reg_m) != 0) ||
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
      // Mirrors `jump.c:455` + `reorg.c:2908-2946`: in `.11.jump2`, terminal
      // `(use (reg/i:M ret_reg))` always follows any return-register move; only
      // post-`jump2` `reorg` places `(set (reg/i:M ret_reg) src)` into a
      // trailing `(return)` delay slot after the `USE`. Never strip the `USE`'s
      // `REG_DEAD` note.
      if (pst.pn->pattern.op == RtlOp::kUse && pst.pn->pattern.children.size() == 1 &&
          pst.pn->pattern.children[0].IsHardReg() && pst.pn->pattern.children[0].flags.integrated) {
        return false;
      }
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

bool IsStage0UnobservableDiShiftClobber(const RtlExpr& pat) {
  if (pat.op != RtlOp::kParallel || pat.children.size() != 2 || !pat.children[0].IsSet()) {
    return false;
  }
  const RtlExpr& dst = pat.children[0].SetDest();
  const RtlExpr& src = pat.children[0].SetSrc();
  if (!dst.IsHardReg() || dst.IsArgPointerReg() || dst.mode != RtlMachineMode::kDi ||
      dst.RegNo() < 2 || dst.RegNo() > 24 || (dst.RegNo() & 1) != 0) {
    return false;
  }
  if ((src.op != RtlOp::kAshift && src.op != RtlOp::kAshiftrt && src.op != RtlOp::kLshiftrt) ||
      src.mode != RtlMachineMode::kDi || src.children.size() != 2 || !src.children[0].IsHardReg() ||
      src.children[0].IsArgPointerReg() || src.children[0].mode != RtlMachineMode::kDi ||
      !src.children[1].IsConstInt() || (src.children[1].int_val & 32) == 0) {
    return false;
  }
  return pat.children[1].op == RtlOp::kClobber && pat.children[1].children.size() == 1 &&
         pat.children[1].children[0].IsHardReg() &&
         !pat.children[1].children[0].IsArgPointerReg() &&
         pat.children[1].children[0].mode == RtlMachineMode::kSi;
}

// Mirrors `config/mips/mips.md:3756-3770, 3983-3996, 4208-4222`
// (`ashldi3_internal2`, `ashrdi3_internal2`, `lshrdi3_internal2`, `(amt & 32) != 0`),
// `reload1.c:1650-1742` (`DImode` 2-reg spill group), `reload1.c:4758-4766,
// 5186-5258` (`allocate_reload_reg` round-robin + reload inheritance),
// and `reload1.c:6254-6262` (`REG_UNUSED` clobber store elision): when a block
// has a unique 2-register `GR_REGS` `DImode` spill pair `(r_lo, r_hi)` actively
// carrying observable single-register scratch clobbers, reconcile unobservable
// `DI`-shift clobbers on `{r_lo, r_hi}` to the unique strict 2-register
// round-robin parity proven by every observable anchor in the same segment,
// flushing on calls, control transfers, branch delay slots, `DImode` touches,
// multi-reload insns, inherited reloads, or any unmodeled touch of `{r_lo, r_hi}`.
void ReconcileUnobservableDiShiftClobberRoundRobin(
    const HardRegDataflowResult& df, HardRegMask pure_spill_gpr_mask,
    HardRegMask di_spill_pair_mask, const absl::btree_set<int64_t>& caller_save_offsets,
    const absl::btree_set<int64_t>& proven_spill_offsets,
    const std::vector<std::vector<HardRegElemSummary>>& all_esums,
    const std::vector<std::vector<HardRegMask>>& all_live_after, size_t b,
    HardRegMask observable_clobber_mask, std::vector<Stage0BlockParsed>* bp) {
  int r_lo = -1;
  for (int r = 2; r <= 24; r += 2) {
    const HardRegMask pm = (HardRegMask{1} << r) | (HardRegMask{1} << (r + 1));
    if ((di_spill_pair_mask & pm) == pm) {
      if (r_lo >= 0) {
        return;
      }
      r_lo = r;
    }
  }
  if (r_lo < 0) {
    return;
  }
  const int r_hi = r_lo + 1;
  const HardRegMask pair_mask = (HardRegMask{1} << r_lo) | (HardRegMask{1} << r_hi);
  if (pure_spill_gpr_mask != pair_mask || (observable_clobber_mask & pair_mask) == 0 ||
      b >= bp->size() || b >= all_esums.size() || b >= all_live_after.size()) {
    return;
  }

  const auto& steps = (*bp)[b].steps;
  const size_t nsteps = steps.size();
  const std::vector<size_t> fwd_order = BuildStage0ForwardExecOrder(steps, all_esums[b]);
  auto is_branch_delay_slot = [&](size_t idx) -> bool {
    return steps[idx].in_slot && idx + 1 < nsteps && !steps[idx + 1].in_slot &&
           steps[idx + 1].insn_idx == steps[idx].insn_idx && !all_esums[b][idx + 1].is_call;
  };

  // Pre-pass 1: anchor `sched2`-hoisted `SImode` spill loads
  // `(set (reg:SI r_lo|r_hi) (mem:SI spill))` at their unique dying consumer
  // step (`reload1.c:5580-5640`). Inherited or multi-reload consumers are left
  // unpaired so the main pass flushes the segment.
  std::vector<uint8_t> paired_load_step(nsteps, 0);
  std::vector<std::vector<int>> deferred_reload_anchors(nsteps);
  for (size_t pos = 0; pos < fwd_order.size(); ++pos) {
    const size_t s = fwd_order[pos];
    if (is_branch_delay_slot(s) || all_esums[b][s].is_call) {
      continue;
    }
    const RtlExpr& pat = steps[s].pn->pattern;
    if (IsAnyControlTransferPattern(pat) || !pat.IsSet() || !pat.SetDest().IsHardReg() ||
        pat.SetDest().IsArgPointerReg() || pat.SetDest().mode != RtlMachineMode::kSi) {
      continue;
    }
    const int rr = pat.SetDest().RegNo();
    if (rr != r_lo && rr != r_hi) {
      continue;
    }
    int64_t off = 0, sz = 0;
    if (!ExtractStage0SpMem(pat.SetSrc(), &off, &sz) || caller_save_offsets.contains(off) ||
        !ResolveProvenBigEndianSpillOffset(off, sz, proven_spill_offsets, df.gp64).has_value()) {
      continue;
    }
    const HardRegMask rm = HardRegMask{1} << rr;
    for (size_t pos_c = pos + 1; pos_c < fwd_order.size(); ++pos_c) {
      const size_t c = fwd_order[pos_c];
      if (is_branch_delay_slot(c) || all_esums[b][c].is_call ||
          IsAnyControlTransferPattern(steps[c].pn->pattern)) {
        break;
      }
      if ((all_esums[b][c].uses & rm) != 0) {
        if ((all_live_after[b][c] & rm) == 0 && (all_esums[b][c].defs & pair_mask) == 0 &&
            (all_esums[b][c].uses & pair_mask) == rm) {
          paired_load_step[s] = 1;
          deferred_reload_anchors[c].push_back(rr);
        }
        break;
      }
      if ((all_esums[b][c].defs & rm) != 0) {
        break;
      }
    }
  }

  // Pre-pass 2: anchor `sched2`-sunk `SImode` spill stores
  // `(set (mem:SI spill) (reg:SI r_lo|r_hi))` at their clean single-reg
  // `SImode` output-reload producer (`reload1.c:6478-6583`).
  std::vector<uint8_t> paired_store_step(nsteps, 0);
  std::vector<std::vector<int>> output_reload_anchors(nsteps);
  for (size_t pos = 0; pos < fwd_order.size(); ++pos) {
    const size_t s = fwd_order[pos];
    if (is_branch_delay_slot(s) || all_esums[b][s].is_call) {
      continue;
    }
    const RtlExpr& pat = steps[s].pn->pattern;
    int64_t off = 0, sz = 0;
    if (IsAnyControlTransferPattern(pat) || !pat.IsSet() ||
        !ExtractStage0SpMem(pat.SetDest(), &off, &sz) || caller_save_offsets.contains(off) ||
        !ResolveProvenBigEndianSpillOffset(off, sz, proven_spill_offsets, df.gp64).has_value() ||
        !pat.SetSrc().IsHardReg() || pat.SetSrc().IsArgPointerReg() ||
        pat.SetSrc().mode != RtlMachineMode::kSi) {
      continue;
    }
    const int rr = pat.SetSrc().RegNo();
    if (rr != r_lo && rr != r_hi) {
      continue;
    }
    const HardRegMask rm = HardRegMask{1} << rr;
    if ((all_live_after[b][s] & rm) != 0) {
      continue;
    }
    for (size_t pos_p = pos; pos_p > 0; --pos_p) {
      const size_t p = fwd_order[pos_p - 1];
      if (is_branch_delay_slot(p) || all_esums[b][p].is_call ||
          IsAnyControlTransferPattern(steps[p].pn->pattern)) {
        break;
      }
      if ((all_esums[b][p].uses & rm) != 0) {
        break;
      }
      if ((all_esums[b][p].defs & rm) != 0) {
        const RtlExpr* pset = ExtractStage0SingleSet(steps[p].pn->pattern);
        int64_t p_off = 0, p_sz = 0;
        if (!paired_load_step[p] && (all_esums[b][p].defs & pair_mask) == rm &&
            (all_esums[b][p].uses & pair_mask) == 0 && pset != nullptr &&
            pset->SetDest().IsHardReg() && !pset->SetDest().IsArgPointerReg() &&
            pset->SetDest().mode == RtlMachineMode::kSi && pset->SetDest().RegNo() == rr &&
            !ExtractStage0SpMem(pset->SetSrc(), &p_off, &p_sz)) {
          paired_store_step[s] = 1;
          output_reload_anchors[p].push_back(rr);
        }
        break;
      }
    }
  }

  struct RrEvent {
    size_t step_idx = 0;
    bool is_fixed = false;
    int fixed_reg = -1;
  };
  std::vector<RrEvent> seg;
  auto flush_segment = [&]() {
    bool has_fixed = false;
    bool has_unfixed = false;
    for (const RrEvent& ev : seg) {
      has_fixed |= ev.is_fixed;
      has_unfixed |= !ev.is_fixed;
    }
    if (has_fixed && has_unfixed) {
      int valid_parity = -1;
      for (int p = 0; p < 2; ++p) {
        bool ok = true;
        for (size_t idx = 0; idx < seg.size(); ++idx) {
          if (!seg[idx].is_fixed) continue;
          const int want = ((static_cast<int>(idx) & 1) == p) ? r_lo : r_hi;
          if (seg[idx].fixed_reg != want) {
            ok = false;
            break;
          }
        }
        if (ok) {
          valid_parity = (valid_parity < 0) ? p : -2;
        }
      }
      if (valid_parity >= 0) {
        for (size_t idx = 0; idx < seg.size(); ++idx) {
          if (seg[idx].is_fixed) continue;
          const int want = ((static_cast<int>(idx) & 1) == valid_parity) ? r_lo : r_hi;
          RtlPatternAndNotes* pn = (*bp)[b].steps[seg[idx].step_idx].pn;
          const int cur_scr = pn->pattern.children[1].children[0].RegNo();
          if (cur_scr == want) continue;
          const RtlExpr new_scr = MakeGccHardReg(RtlMachineMode::kSi, want);
          pn->pattern.children[1].children[0] = new_scr;
          for (RtlRegNote& note : pn->reg_notes) {
            if (note.kind == RtlMachineMode::kRegUnused && note.datum.IsHardReg() &&
                note.datum.RegNo() == cur_scr && note.datum.mode == RtlMachineMode::kSi) {
              note.datum = new_scr;
            }
          }
          (*bp)[b].dirty[(*bp)[b].steps[seg[idx].step_idx].insn_idx] = true;
        }
      }
    }
    seg.clear();
  };

  for (size_t pos = 0; pos < fwd_order.size(); ++pos) {
    const size_t s = fwd_order[pos];
    const RtlExpr& pat = steps[s].pn->pattern;
    if (is_branch_delay_slot(s) || all_esums[b][s].is_call || IsAnyControlTransferPattern(pat)) {
      flush_segment();
      continue;
    }
    const size_t total_anchors =
        deferred_reload_anchors[s].size() + output_reload_anchors[s].size();
    if (total_anchors > 1) {
      flush_segment();
      continue;
    }
    if (paired_load_step[s] || paired_store_step[s]) {
      if (total_anchors > 0) {
        flush_segment();
      }
      continue;
    }
    if (deferred_reload_anchors[s].size() == 1) {
      seg.push_back(
          RrEvent{.step_idx = s, .is_fixed = true, .fixed_reg = deferred_reload_anchors[s][0]});
      continue;
    }
    if (output_reload_anchors[s].size() == 1) {
      seg.push_back(
          RrEvent{.step_idx = s, .is_fixed = true, .fixed_reg = output_reload_anchors[s][0]});
      continue;
    }
    if (IsStage0UnobservableDiShiftClobber(pat)) {
      const RtlExpr& dst = pat.children[0].SetDest();
      const RtlExpr& src = pat.children[0].SetSrc().children[0];
      const HardRegMask op_mask =
          HardRegBitMask(dst.RegNo(), RtlMachineMode::kDi, df.gp64, df.fp64) |
          HardRegBitMask(src.RegNo(), RtlMachineMode::kDi, df.gp64, df.fp64);
      if ((op_mask & pair_mask) != 0) {
        flush_segment();
        continue;
      }
      const int scr = pat.children[1].children[0].RegNo();
      if (scr != r_lo && scr != r_hi) {
        continue;
      }
      const HardRegMask base_forbidden = all_live_after[b][s] | op_mask;
      const bool lo_ok = (base_forbidden & (HardRegMask{1} << r_lo)) == 0;
      const bool hi_ok = (base_forbidden & (HardRegMask{1} << r_hi)) == 0;
      if (lo_ok && hi_ok) {
        seg.push_back(RrEvent{.step_idx = s, .is_fixed = false, .fixed_reg = -1});
      } else if (lo_ok != hi_ok) {
        seg.push_back(RrEvent{.step_idx = s, .is_fixed = true, .fixed_reg = lo_ok ? r_lo : r_hi});
      } else {
        flush_segment();
      }
      continue;
    }
    if (pat.op == RtlOp::kParallel) {
      const HardRegMask touched = (all_esums[b][s].defs | all_esums[b][s].uses) & pair_mask;
      if (touched == 0) {
        continue;
      }
      int obs_r = -1;
      int clobber_hits = 0;
      for (const RtlExpr& elem : pat.children) {
        if (elem.op == RtlOp::kClobber && elem.children.size() == 1 &&
            elem.children[0].IsHardReg() && !elem.children[0].IsArgPointerReg() &&
            elem.children[0].mode == RtlMachineMode::kSi) {
          const int cr = elem.children[0].RegNo();
          if (cr == r_lo || cr == r_hi) {
            obs_r = cr;
            ++clobber_hits;
          }
        }
      }
      if (clobber_hits == 1 && (all_esums[b][s].uses & pair_mask) == 0 &&
          (all_esums[b][s].defs & pair_mask) == (HardRegMask{1} << obs_r)) {
        seg.push_back(RrEvent{.step_idx = s, .is_fixed = true, .fixed_reg = obs_r});
      } else {
        // Any `PARALLEL` `DImode` touch (e.g. writing `(reg:DI r_lo)`) or
        // multi-operand use/def of `{r_lo, r_hi}` resets round-robin tracking.
        flush_segment();
      }
      continue;
    }
    // Flush on any remaining unmodeled touch (def or use) of `r_lo` or `r_hi`:
    // `DImode` moves/arith, `REG_EQUIV (MEM)`, constant/address/subword reloads,
    // or unpaired/inherited spill reloads (`reload1.c:4758-4766, 5186-5258`).
    if (((all_esums[b][s].defs | all_esums[b][s].uses) & pair_mask) != 0) {
      flush_segment();
    }
  }
  flush_segment();
}

// Mirrors `config/mips/mips.md:3756-3770, 3983-3996, 4208-4222`
// (`ashldi3_internal2`, `ashrdi3_internal2`, `lshrdi3_internal2`, `(amt & 32) != 0`),
// `local-alloc.c:1032-1047, 1300-1410` (`find_free_reg`), and
// `reload1.c:3445-3508` (`spill_hard_reg`): operand 3 `(clobber (reg:SI %3))` is
// unprinted in assembly, so early Stage 0 folding (`mips_idiom_folding.cc`) may pick
// a post-reload dead GPR that is in fact a pure reload spill register whose live
// pre-reload occupant was evicted onto a stack slot. Re-pick such clobbers onto the
// first free non-spill GPR in MIPS ascending `local_alloc` order (`2..15`,
// saved `16..23`, `24..25`).
void RepickUnobservableDiShiftClobbersOffSpillRegs(
    const RtlControlFlowGraph& cfg, const HardRegDataflowResult& df, bool runs_sched2,
    const absl::btree_set<size_t>& prologue_save_steps,
    const absl::btree_set<int64_t>& caller_save_offsets,
    const absl::btree_set<int64_t>& proven_spill_offsets,
    const std::vector<std::vector<HardRegElemSummary>>& all_esums,
    const std::vector<std::vector<HardRegMask>>& all_live_after,
    std::vector<Stage0BlockParsed>* bp) {
  if (df.gp64 || bp == nullptr || bp->empty()) {
    return;
  }
  HardRegMask saved_callee_gpr_mask = 0;
  absl::btree_set<int64_t> prologue_save_offsets;
  for (size_t s : prologue_save_steps) {
    if (s >= (*bp)[0].steps.size()) continue;
    const RtlExpr& pat = (*bp)[0].steps[s].pn->pattern;
    if (!pat.IsSet() || !pat.SetSrc().IsHardReg() || pat.SetSrc().IsArgPointerReg()) continue;
    int64_t off = 0, sz = 0;
    if (ExtractStage0SpMem(pat.SetDest(), &off, &sz)) {
      prologue_save_offsets.insert(off);
    }
    const int r = pat.SetSrc().RegNo();
    if (r >= 16 && r <= 23) {
      saved_callee_gpr_mask |= (HardRegMask{1} << r);
    }
  }
  HardRegMask pure_spill_gpr_mask = 0;
  HardRegMask di_spill_pair_mask = 0;
  const HardRegMask entry_arg_mask = df.live_in.empty() ? HardRegMask{0} : df.live_in[0];
  if (!proven_spill_offsets.empty()) {
    for (size_t b = 0; b < bp->size(); ++b) {
      for (size_t s = 0; s < (*bp)[b].steps.size(); ++s) {
        if (b == 0 && prologue_save_steps.contains(s)) continue;
        const RtlPatternAndNotes& pn = *(*bp)[b].steps[s].pn;
        int64_t off = 0, sz = 0;
        if (pn.pattern.IsSet() && ExtractStage0SpMem(pn.pattern.SetDest(), &off, &sz) &&
            !caller_save_offsets.contains(off) &&
            ResolveProvenBigEndianSpillOffset(off, sz, proven_spill_offsets, df.gp64).has_value() &&
            pn.pattern.SetSrc().IsHardReg() && !pn.pattern.SetSrc().IsArgPointerReg()) {
          const int r = pn.pattern.SetSrc().RegNo();
          if (!((r >= 2 && r <= 25) || (r == 30 && !cfg.sideband.frame_pointer_needed))) continue;
          const HardRegMask r_mask = HardRegBitMask(r, pn.pattern.SetSrc().mode, df.gp64, df.fp64);
          if ((entry_arg_mask & r_mask) != 0) continue;
          bool store_kills_r = false;
          for (const RtlRegNote& note : pn.reg_notes) {
            if (note.kind == RtlMachineMode::kRegDead && note.datum.IsHardReg() &&
                !note.datum.IsArgPointerReg() &&
                (HardRegBitMask(note.datum.RegNo(), note.datum.mode, df.gp64, df.fp64) & r_mask) !=
                    0) {
              store_kills_r = true;
              break;
            }
          }
          if (!store_kills_r) {
            pure_spill_gpr_mask |= r_mask;
            if (pn.pattern.SetSrc().mode == RtlMachineMode::kDi && (r & 1) == 0) {
              di_spill_pair_mask |= r_mask;
            }
          }
        }
      }
    }
  }

  for (size_t b = 0; b < bp->size(); ++b) {
    // Mirrors `reload1.c:3463-3508` (`spill_hard_reg`) ->
    // `global.c:1203-1227` (`retry_global_alloc`) ->
    // `reload.c:3466-3480` (`RELOAD_FOR_OUTPUT`) ->
    // `reload1.c:4706-4870` (`allocate_reload_reg`) ->
    // `reload1.c:6254-6262` (`REG_UNUSED` store elision): if a spill GPR (or
    // either half of a `DImode` spill pair) appears as an *observable*
    // `(clobber (reg:SI r))` in block `b`, `reload` actively allocated scratch
    // clobbers onto that spill register/pair in `b`, so unobservable `DI` shift
    // clobbers in `b` must NOT be moved off it.
    HardRegMask observable_clobber_mask = 0;
    for (size_t s = 0; s < (*bp)[b].steps.size(); ++s) {
      const RtlExpr& pat = (*bp)[b].steps[s].pn->pattern;
      if (pat.op != RtlOp::kParallel || IsStage0UnobservableDiShiftClobber(pat)) {
        continue;
      }
      for (const RtlExpr& elem : pat.children) {
        if (elem.op == RtlOp::kClobber && elem.children.size() == 1 &&
            elem.children[0].IsHardReg() && !elem.children[0].IsArgPointerReg() &&
            elem.children[0].mode == RtlMachineMode::kSi) {
          const int cr = elem.children[0].RegNo();
          if ((cr >= 2 && cr <= 25) || (cr == 30 && !cfg.sideband.frame_pointer_needed)) {
            observable_clobber_mask |= (HardRegMask{1} << cr);
            if ((di_spill_pair_mask & (HardRegMask{1} << cr)) != 0) {
              observable_clobber_mask |= (HardRegMask{1} << (cr ^ 1));
            }
          }
        }
      }
    }
    const HardRegMask block_pure_spill_mask = pure_spill_gpr_mask & ~observable_clobber_mask;
    const std::vector<size_t> fwd_order =
        (runs_sched2 && b < all_esums.size())
            ? BuildStage0ForwardExecOrder((*bp)[b].steps, all_esums[b])
            : std::vector<size_t>{};
    std::vector<size_t> step_fwd_pos((*bp)[b].steps.size(), (*bp)[b].steps.size());
    for (size_t pos = 0; pos < fwd_order.size(); ++pos) {
      step_fwd_pos[fwd_order[pos]] = pos;
    }

    struct StepMemBarrierInfo {
      bool has_mem_read = false;
      bool has_mem_write = false;
      bool has_volatile_or_asm = false;
      bool read_is_sp = false;
      int64_t read_sp_off = 0;
      int64_t read_sp_sz = 0;
      bool write_is_sp = false;
      int64_t write_sp_off = 0;
      int64_t write_sp_sz = 0;
    };
    auto analyze_mem_barrier = [](const RtlExpr& pat) -> StepMemBarrierInfo {
      StepMemBarrierInfo info;
      pat.Visit([&](const RtlExpr& e) {
        if (e.op == RtlOp::kAsmOperands || e.op == RtlOp::kAsmInput ||
            e.op == RtlOp::kUnspecVolatile) {
          info.has_volatile_or_asm = true;
        }
        if (e.op == RtlOp::kMem && e.flags.volatil) {
          info.has_volatile_or_asm = true;
        }
      });
      auto inspect_elem = [&](const RtlExpr& elem) {
        if (elem.op == RtlOp::kSet && elem.children.size() == 2) {
          if (elem.children[0].op == RtlOp::kMem) {
            info.has_mem_write = true;
            int64_t off = 0, sz = 0;
            if (!elem.children[0].flags.volatil &&
                ExtractStage0SpMem(elem.children[0], &off, &sz)) {
              info.write_is_sp = true;
              info.write_sp_off = off;
              info.write_sp_sz = sz;
            }
          }
          elem.children[1].Visit([&](const RtlExpr& e) {
            if (e.op == RtlOp::kMem) {
              if (!info.has_mem_read) {
                int64_t off = 0, sz = 0;
                if (!e.flags.volatil && ExtractStage0SpMem(e, &off, &sz)) {
                  info.read_is_sp = true;
                  info.read_sp_off = off;
                  info.read_sp_sz = sz;
                }
              } else {
                info.read_is_sp = false;
              }
              info.has_mem_read = true;
            }
          });
        } else if (elem.op == RtlOp::kClobber && !elem.children.empty() &&
                   elem.children[0].op == RtlOp::kMem) {
          info.has_mem_write = true;
          info.write_is_sp = false;
        }
      };
      if (pat.op == RtlOp::kParallel) {
        for (const RtlExpr& ch : pat.children) inspect_elem(ch);
      } else {
        inspect_elem(pat);
      }
      return info;
    };
    auto mem_read_may_alias_barrier = [](const StepMemBarrierInfo& read_info,
                                         const StepMemBarrierInfo& barrier) -> bool {
      if (barrier.has_volatile_or_asm) return true;
      if (!barrier.has_mem_write) return false;
      if (!read_info.read_is_sp || !barrier.write_is_sp) return true;
      return read_info.read_sp_off < barrier.write_sp_off + barrier.write_sp_sz &&
             barrier.write_sp_off < read_info.read_sp_off + read_info.read_sp_sz;
    };

    for (size_t s = 0; s < (*bp)[b].steps.size(); ++s) {
      RtlPatternAndNotes* pn = (*bp)[b].steps[s].pn;
      RtlExpr& pat = pn->pattern;
      if (!IsStage0UnobservableDiShiftClobber(pat)) {
        continue;
      }
      const RtlExpr& dst = pat.children[0].SetDest();
      const RtlExpr& src = pat.children[0].SetSrc();
      const int scr = pat.children[1].children[0].RegNo();
      const HardRegMask scr_m = HardRegMask{1} << scr;
      const bool on_pure_spill = (block_pure_spill_mask & scr_m) != 0;

      // Mirrors `local-alloc.c:1400, 2119-2129, 2158-2182` + `sched.c:2385-2429`:
      // when `-fschedule-insns2` ran and `dst` dies at a consumer `k` carrying
      // a higher non-spill observable `(clobber (reg:SI obs_c))` with
      // `obs_c > scr`, any GPR `r < obs_c` that is free across `[s .. k]` in
      // post-`sched2` order yet independently defined after `k` (independent of
      // BOTH `s`, `[s+1..k-1]`, and `k`, hoistable above `s` with no intervening
      // memory barrier or earlier consumer of `r`, and live-out or used past `k`)
      // must have been live across `[s .. k]` at pre-`sched2` allocation.
      HardRegMask sunk_defs_mask = 0;
      bool on_sunk_def = false;
      if (runs_sched2 && b < all_esums.size() && s < all_esums[b].size() &&
          step_fwd_pos[s] < fwd_order.size()) {
        const HardRegMask dst_m =
            HardRegBitMask(dst.RegNo(), RtlMachineMode::kDi, df.gp64, df.fp64);
        HardRegMask between_touched = 0;
        HardRegMask between_defs = 0;
        std::vector<StepMemBarrierInfo> sk_mem_barriers;
        if (const StepMemBarrierInfo s_mem = analyze_mem_barrier(pat);
            s_mem.has_mem_write || s_mem.has_volatile_or_asm) {
          sk_mem_barriers.push_back(s_mem);
        }
        for (size_t pos_k = step_fwd_pos[s] + 1; pos_k < fwd_order.size(); ++pos_k) {
          const size_t k = fwd_order[pos_k];
          if (all_esums[b][k].is_call ||
              IsAnyControlTransferPattern((*bp)[b].steps[k].pn->pattern)) {
            break;
          }
          if ((all_esums[b][k].uses & dst_m) != 0) {
            const RtlExpr& kpat = (*bp)[b].steps[k].pn->pattern;
            if (kpat.op == RtlOp::kParallel && !IsStage0UnobservableDiShiftClobber(kpat) &&
                (all_live_after[b][k] & dst_m) == 0) {
              int obs_c = -1;
              for (const RtlExpr& elem : kpat.children) {
                if (elem.op == RtlOp::kClobber && elem.children.size() == 1 &&
                    elem.children[0].IsHardReg() && !elem.children[0].IsArgPointerReg() &&
                    elem.children[0].mode == RtlMachineMode::kSi) {
                  const int cr = elem.children[0].RegNo();
                  // A reload spill reg `obs_c > scr` (`reload1.c:4758-4766`)
                  // proves nothing about `scr` being busy during `local_alloc`.
                  if (cr > scr && cr <= 25 && (pure_spill_gpr_mask & (HardRegMask{1} << cr)) == 0) {
                    obs_c = std::max(obs_c, cr);
                  }
                }
              }
              if (obs_c > scr) {
                if (const StepMemBarrierInfo k_mem = analyze_mem_barrier(kpat);
                    k_mem.has_mem_write || k_mem.has_volatile_or_asm) {
                  sk_mem_barriers.push_back(k_mem);
                }
                const HardRegMask k_busy =
                    all_live_after[b][k] | all_esums[b][k].uses | all_esums[b][k].defs;
                const HardRegMask busy_s_to_k = all_live_after[b][s] | all_esums[b][s].uses |
                                                (all_esums[b][s].defs & ~scr_m) | between_touched |
                                                k_busy;
                HardRegMask k_clobber_mask = 0;
                for (const RtlExpr& elem : kpat.children) {
                  if (elem.op == RtlOp::kClobber && elem.children.size() == 1 &&
                      elem.children[0].IsHardReg() && !elem.children[0].IsArgPointerReg()) {
                    k_clobber_mask |= HardRegBitMask(elem.children[0].RegNo(),
                                                     elem.children[0].mode, df.gp64, df.fp64);
                  }
                }
                for (const RtlRegNote& note : (*bp)[b].steps[k].pn->reg_notes) {
                  if (note.kind == RtlMachineMode::kRegUnused && note.datum.IsHardReg() &&
                      !note.datum.IsArgPointerReg()) {
                    k_clobber_mask |=
                        HardRegBitMask(note.datum.RegNo(), note.datum.mode, df.gp64, df.fp64);
                  }
                }
                // Track transitive RAW dependence on `s`, every insn strictly
                // between `s` and `k`, `k`'s non-clobber outputs, and any
                // non-hoistable post-`k` insn so defs that originally lived
                // strictly between `s` and `k` are never misattributed above `s`.
                HardRegMask blocked_regs = (all_esums[b][s].defs & ~scr_m) | between_defs |
                                           (all_esums[b][k].defs & ~k_clobber_mask);
                // `sched.c:1681-1708` (`sched_analyze_1`): a post-`k` insn `j`
                // writing `R` only gains `REG_DEP_ANTI`/`REG_DEP_OUTPUT` on
                // earlier insns in `reg_last_uses[R]`/`reg_last_sets[R]`, i.e.
                // on explicit touches of `R` in `[s .. k]` or in an earlier
                // non-hoistable post-`k` insn. Mere liveness of `R` across
                // `[s .. k]` caused solely by `j`'s own read (`R = R op x`) is
                // no such dependence.
                const HardRegMask touched_s_to_k =
                    all_esums[b][s].uses | (all_esums[b][s].defs & ~scr_m) | between_touched |
                    all_esums[b][k].uses | all_esums[b][k].defs;
                HardRegMask blocked_after_k_touched = 0;
                HardRegMask after_k_touched = 0;
                HardRegMask later_defs_after_k = 0;
                for (size_t pos_j = pos_k + 1; pos_j < fwd_order.size(); ++pos_j) {
                  const size_t j = fwd_order[pos_j];
                  const RtlExpr& jpat = (*bp)[b].steps[j].pn->pattern;
                  if (all_esums[b][j].is_call || IsAnyControlTransferPattern(jpat)) {
                    break;
                  }
                  const StepMemBarrierInfo j_mem = analyze_mem_barrier(jpat);
                  bool mem_blocked = j_mem.has_mem_write || j_mem.has_volatile_or_asm;
                  if (!mem_blocked && j_mem.has_mem_read) {
                    for (const StepMemBarrierInfo& bar : sk_mem_barriers) {
                      if (mem_read_may_alias_barrier(j_mem, bar)) {
                        mem_blocked = true;
                        break;
                      }
                    }
                  }
                  bool is_callee_restore = false;
                  if (const RtlExpr* j_set = ExtractStage0SingleSet(jpat);
                      j_set != nullptr && j_set->SetDest().IsHardReg() &&
                      !j_set->SetDest().IsArgPointerReg()) {
                    const int jr = j_set->SetDest().RegNo();
                    const bool is_callee_saved_reg =
                        (jr >= 16 && jr <= 23) || jr == 30 || jr == 31 || (jr >= 52 && jr <= 63);
                    int64_t roff = 0, rsz = 0;
                    if (is_callee_saved_reg && ExtractStage0SpMem(j_set->SetSrc(), &roff, &rsz) &&
                        prologue_save_offsets.contains(roff)) {
                      is_callee_restore = true;
                    }
                  }
                  const bool dep_blocked =
                      (all_esums[b][j].uses & blocked_regs) != 0 ||
                      ((touched_s_to_k | blocked_after_k_touched) & all_esums[b][j].defs) != 0;
                  if (dep_blocked || mem_blocked || is_callee_restore) {
                    blocked_regs |= all_esums[b][j].defs;
                    blocked_after_k_touched |= all_esums[b][j].uses | all_esums[b][j].defs;
                    if (j_mem.has_mem_write || j_mem.has_volatile_or_asm) {
                      sk_mem_barriers.push_back(j_mem);
                    }
                    after_k_touched |= all_esums[b][j].uses | all_esums[b][j].defs;
                    continue;
                  }
                  blocked_regs &= ~all_esums[b][j].defs;
                  // Only count defs of `r` that have no earlier post-`k` touch
                  // and remain live past `j` (live-out or used later).
                  later_defs_after_k |=
                      all_esums[b][j].defs & ~after_k_touched & all_live_after[b][j];
                  after_k_touched |= all_esums[b][j].uses | all_esums[b][j].defs;
                }
                for (int r = 2; r < obs_c; ++r) {
                  const HardRegMask rm = HardRegMask{1} << r;
                  if ((busy_s_to_k & rm) == 0 && (later_defs_after_k & rm) != 0) {
                    sunk_defs_mask |= rm;
                  }
                }
                if ((sunk_defs_mask & scr_m) != 0) {
                  on_sunk_def = true;
                }
              }
            }
            break;
          }
          if ((all_esums[b][k].defs & dst_m) != 0) break;
          between_touched |= all_esums[b][k].uses | all_esums[b][k].defs;
          between_defs |= all_esums[b][k].defs;
          if (const StepMemBarrierInfo m_mem = analyze_mem_barrier((*bp)[b].steps[k].pn->pattern);
              m_mem.has_mem_write || m_mem.has_volatile_or_asm) {
            sk_mem_barriers.push_back(m_mem);
          }
        }
      }
      if (!on_pure_spill && !on_sunk_def) continue;

      HardRegMask forbidden = all_live_after[b][s] | block_pure_spill_mask |
                              (on_sunk_def ? sunk_defs_mask : HardRegMask{0});
      forbidden |= HardRegBitMask(dst.RegNo(), RtlMachineMode::kDi, df.gp64, df.fp64);
      forbidden |= HardRegBitMask(src.children[0].RegNo(), RtlMachineMode::kDi, df.gp64, df.fp64);

      // Mirrors `local-alloc.c:1400, 2119-2129, 2158-2182`: scan candidate
      // scratch GPRs in MIPS ascending `local_alloc` order (`2..15`, saved
      // `16..23`, `24..25`), excluding `$30` (`FRAME_POINTER_REGNUM`).
      int cand = -1;
      for (int r = 2; r <= 25; ++r) {
        if (r >= 16 && r <= 23 && (saved_callee_gpr_mask & (HardRegMask{1} << r)) == 0) {
          continue;
        }
        if ((forbidden & (HardRegMask{1} << r)) == 0) {
          cand = r;
          break;
        }
      }
      if (cand >= 2 && cand != scr) {
        const RtlExpr new_scr = MakeGccHardReg(RtlMachineMode::kSi, cand);
        pat.children[1].children[0] = new_scr;
        for (RtlRegNote& note : pn->reg_notes) {
          if (note.kind == RtlMachineMode::kRegUnused && note.datum.IsHardReg() &&
              note.datum.RegNo() == scr && note.datum.mode == RtlMachineMode::kSi) {
            note.datum = new_scr;
          }
        }
        (*bp)[b].dirty[(*bp)[b].steps[s].insn_idx] = true;
      }
    }
    ReconcileUnobservableDiShiftClobberRoundRobin(
        df, pure_spill_gpr_mask, di_spill_pair_mask, caller_save_offsets, proven_spill_offsets,
        all_esums, all_live_after, b, observable_clobber_mask, bp);
  }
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

struct PreBirthLocalWebResult {
  bool ok = false;
  bool has_prior_local_web = false;
  size_t first_r_touch_k = 0;
};

// Classifies touches of `r` (`r_mask`) in `sums[0..i-1]` prior to candidate
// birth `i` in block `b`. For non-escaping webs, `r` must be completely
// untouched before `i` and not read at `i`. For escaping webs, also allows any
// call-free, block-local pre-birth web of `r` with matching register mode/width
// that does not escape before `i` and is completely overwritten or read-modify-
// written at `i` (`combine.c:10831-10846`, `global.c:660-775`, `final.c:1548-1550`).
PreBirthLocalWebResult ClassifyPreBirthLocalWebInBlock(const std::vector<HardRegInsnSummary>& sums,
                                                       size_t i, int r, RtlMachineMode r_mode,
                                                       HardRegMask r_mask, bool escapes_b) {
  PreBirthLocalWebResult res;
  res.first_r_touch_k = i;
  auto insn_uses_defs = [](const HardRegInsnSummary& s, HardRegMask* u, HardRegMask* d) {
    *u = s.is_sequence ? (s.head.uses | s.slot.uses) : s.single.uses;
    *d = s.is_sequence ? (s.head.defs | s.slot.defs) : s.single.defs;
  };
  auto insn_is_call = [](const HardRegInsnSummary& s) {
    return (s.is_sequence && s.is_call_seq) || (!s.is_sequence && s.single.is_call);
  };

  bool saw_prior_web = false;
  for (size_t k = 0; k < i; ++k) {
    if (!sums[k].valid) continue;
    HardRegMask ku = 0, kd = 0;
    insn_uses_defs(sums[k], &ku, &kd);
    const HardRegMask k_explicit =
        insn_is_call(sums[k]) ? (ku | (sums[k].is_sequence ? sums[k].slot.defs : HardRegMask{0}))
                              : (ku | kd);
    if ((k_explicit & r_mask) == 0) {
      if (saw_prior_web && insn_is_call(sums[k])) return res;
      continue;
    }
    if (!escapes_b) return res;
    if (res.first_r_touch_k == i) res.first_r_touch_k = k;
    if (sums[k].is_sequence || insn_is_call(sums[k])) return res;
    const RtlExpr& kpat = sums[k].top_pn.pattern;
    if (!saw_prior_web) {
      if ((ku & r_mask) != 0 || (kd & r_mask) != r_mask || !kpat.IsSet() ||
          !kpat.SetDest().IsReg() || kpat.SetDest().RegNo() != r || kpat.SetDest().mode != r_mode) {
        return res;
      }
      saw_prior_web = true;
    } else if ((kd & r_mask) != 0) {
      if ((kd & r_mask) != r_mask || !kpat.IsSet() || !kpat.SetDest().IsReg() ||
          kpat.SetDest().RegNo() != r || kpat.SetDest().mode != r_mode) {
        return res;
      }
    }
  }

  const HardRegInsnSummary& isum = sums[i];
  if (!saw_prior_web) {
    if ((isum.single.uses & r_mask) != 0) return res;
    res.ok = true;
    return res;
  }
  const HardRegMask i_r_uses = isum.single.uses & r_mask;
  if ((isum.single.defs & r_mask) != r_mask ||
      (i_r_uses != 0 && (i_r_uses != r_mask || isum.top_pn.pattern.SetSrc().IsConstInt()))) {
    return res;
  }
  res.ok = true;
  res.has_prior_local_web = true;
  return res;
}

// Mirrors `sched.c:1669-1679, 1800-2268` (`sched_analyze_1`, `sched_analyze_2`,
// `sched_analyze_insn`, `sched_analyze`): under `sched2`, returns hard
// registers touched by insns `k < i` that have no transitive RAW/WAR/WAW/MEM
// dependence or full scheduling barrier (`UNSPEC_VOLATILE`, standalone
// `ASM_INPUT`, volatile `ASM_OPERANDS`, `TRAP_IF`, `MEM/v`, `CALL_INSN`,
// `SEQUENCE`, control transfer, or `NOTE_INSN_LOOP_{BEG,END}`) forcing them to
// precede `i`, and thus could have overlapped `i` (`w_busy`) in `global_alloc`
// before `sched2` hoisted `k` ahead of `i`.
HardRegMask ComputeSched2HoistedBeforeBirthMask(const std::vector<HardRegInsnSummary>& sums,
                                                size_t i) {
  auto is_loop_barrier_note = [](const RtlExpr& pat) -> bool {
    if (pat.op != RtlOp::kNote) return false;
    std::optional<RtlLoopNoteKind> nk;
    if (!pat.str_val.empty()) {
      nk = ParseRtlLoopNoteKind(pat.str_val);
    }
    for (const auto& item : pat.generic_items) {
      if (nk.has_value()) break;
      nk = ParseRtlLoopNoteKind(item.text);
    }
    return nk.has_value() && (*nk == RtlLoopNoteKind::kLoopBeg || *nk == RtlLoopNoteKind::kLoopEnd);
  };
  auto analyze_mem_and_barrier = [](const HardRegInsnSummary& s, bool* reads_mem, bool* writes_mem,
                                    bool* is_barrier) {
    *reads_mem = false;
    *writes_mem = false;
    *is_barrier = !s.valid || s.is_sequence || s.single.is_call ||
                  IsAnyControlTransferPattern(s.top_pn.pattern);
    if (*is_barrier) return;
    // Mirrors `sched.c:1669-1679, 2026-2035`: unwrap `STRICT_LOW_PART` /
    // `SUBREG` / `ZERO_EXTRACT` / `SIGN_EXTRACT` on `SET`/`CLOBBER` targets.
    auto walk_dest = [&](const auto& self_walk, const RtlExpr& raw_dest) -> void {
      const RtlExpr* dest = &raw_dest;
      while ((dest->op == RtlOp::kStrictLowPart || dest->op == RtlOp::kSubreg ||
              dest->op == RtlOp::kZeroExtract || dest->op == RtlOp::kSignExtract) &&
             !dest->children.empty()) {
        if (dest->op == RtlOp::kZeroExtract || dest->op == RtlOp::kSignExtract) {
          for (size_t ci = 1; ci < dest->children.size(); ++ci) {
            self_walk(self_walk, dest->children[ci]);
          }
        }
        dest = &dest->children[0];
      }
      if (dest->IsMem()) {
        if (dest->flags.volatil) *is_barrier = true;
        *writes_mem = true;
        for (const RtlExpr& ch : dest->children) self_walk(self_walk, ch);
      }
    };
    auto walk = [&](const auto& self, const RtlExpr& e) -> void {
      if (e.op == RtlOp::kCall || e.op == RtlOp::kCallInsn || e.op == RtlOp::kUnspecVolatile ||
          e.op == RtlOp::kAsmInput || (e.op == RtlOp::kUnknown && e.raw_op == "trap_if")) {
        *is_barrier = true;
        return;
      }
      if (e.op == RtlOp::kAsmOperands) {
        if (e.flags.volatil) {
          *is_barrier = true;
          return;
        }
        // Mirrors `sched.c:1978-1983`: traverse only input operands, skipping
        // nested `ASM_INPUT` constraint vectors.
        for (const RtlExpr& ch : e.children) {
          if (ch.op != RtlOp::kAsmInput) self(self, ch);
        }
        return;
      }
      if (e.IsSet() && e.children.size() >= 2) {
        walk_dest(self, e.SetDest());
        self(self, e.SetSrc());
        return;
      }
      if (e.op == RtlOp::kClobber) {
        if (!e.children.empty()) walk_dest(self, e.children[0]);
        return;
      }
      if (e.IsMem()) {
        if (e.flags.volatil) *is_barrier = true;
        *reads_mem = true;
      }
      for (const RtlExpr& ch : e.children) self(self, ch);
    };
    walk(walk, s.top_pn.pattern);
  };

  HardRegMask req_uses = sums[i].single.uses;
  HardRegMask req_defs = sums[i].single.defs;
  bool req_reads_mem = false;
  bool req_writes_mem = false;
  bool i_barrier = false;
  analyze_mem_and_barrier(sums[i], &req_reads_mem, &req_writes_mem, &i_barrier);
  if (i_barrier) return 0;

  HardRegMask hoisted_mask = 0;
  for (size_t rev = i; rev > 0; --rev) {
    const size_t u = rev - 1;
    if (!sums[u].valid) break;
    if (!sums[u].is_sequence && sums[u].top_pn.pattern.op == RtlOp::kNote) {
      if (is_loop_barrier_note(sums[u].top_pn.pattern)) break;
      continue;
    }
    const HardRegMask uu =
        sums[u].is_sequence ? (sums[u].head.uses | sums[u].slot.uses) : sums[u].single.uses;
    const HardRegMask ud =
        sums[u].is_sequence ? (sums[u].head.defs | sums[u].slot.defs) : sums[u].single.defs;
    bool u_reads_mem = false;
    bool u_writes_mem = false;
    bool u_barrier = false;
    analyze_mem_and_barrier(sums[u], &u_reads_mem, &u_writes_mem, &u_barrier);
    if (u_barrier) break;
    const bool must_precede =
        (ud & req_uses) != 0 || (uu & req_defs) != 0 || (ud & req_defs) != 0 ||
        (u_writes_mem && (req_reads_mem || req_writes_mem)) || (u_reads_mem && req_writes_mem);
    if (must_precede) {
      req_uses |= uu;
      req_defs |= ud;
      req_reads_mem = req_reads_mem || u_reads_mem;
      req_writes_mem = req_writes_mem || u_writes_mem;
    } else {
      hoisted_mask |= uu | ud;
    }
  }
  return hoisted_mask;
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
      if (!is_gpr && !is_fpr) continue;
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
      if ((df.live_in[b] & r_mask) != 0) {
        continue;
      }
      const bool escapes_b = (df.live_out[b] & r_mask) != 0;
      if (!escapes_b) {
        if (!is_loop_hdr || !is_call_used) continue;
      } else {
        if ((df.live_out[b] & r_mask) != r_mask || (df.live_at_exit & r_mask) != 0 ||
            isum.top_pn.pattern.SetSrc().IsReg() ||
            isum.top_pn.pattern.SetSrc().op == RtlOp::kMem) {
          continue;
        }
      }
      const PreBirthLocalWebResult pre_birth =
          ClassifyPreBirthLocalWebInBlock(sums, i, r, r_mode, r_mask, escapes_b);
      if (!pre_birth.ok) continue;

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
      if (pre_birth.has_prior_local_web && pre_birth.first_r_touch_k < insert_idx) {
        continue;
      }

      if (!escapes_b) {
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
        // propagation of `(use (reg:M r)) (REG_DEAD (reg:M r))` at `insert_idx`
        // (`combine.c:10831-10846`, `global.c:660-775`).
        std::vector<uint8_t> is_strict_anc(n_blocks, 0);
        std::vector<size_t> wl;
        RegMask strict_anc_touched = 0;
        bool strict_anc_has_call = false;
        auto visit_pred = [&](size_t p) {
          if (p == b) return;
          if ((df.live_in[p] & r_mask) != 0) {
            // `r` is already live-in at `p` (e.g. an enclosing-loop latch with
            // a post-use `CALL_INSN`): do not recurse past `p`, but propagate
            // `p`'s calls and register pressure into `b`.
            if (block_has_call[p]) strict_anc_has_call = true;
            strict_anc_touched |= block_touched[p] | df.live_out[p];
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
          strict_anc_touched |= df.live_in[ob] | block_touched[ob];
          if (block_has_call[ob]) strict_anc_has_call = true;
        }
        // Per `global.c:660-775`, `(use r) [REG_DEAD r]` at `insert_idx` makes
        // `r` dead across `[insert_idx + 1 .. i - 1]`. Only registers live-in
        // to `b`, touched in strict backwards ancestors, touched in `sums[0]`
        // when `insert_idx == 1`, or touched by `sched2`-hoisted insns `k < i`
        // independent of `i` can genuinely conflict with `r` in `global_alloc`.
        const RegMask sums0_touched =
            (insert_idx == 1) ? (sums[0].single.uses | sums[0].single.defs) : RegMask{0};
        const RegMask true_pre_conflict = df.live_in[b] | strict_anc_touched | sums0_touched;
        const RegMask sched2_hoisted_w_busy =
            flags.RunsSched2() ? ComputeSched2HoistedBeforeBirthMask(sums, i) : RegMask{0};
        const RegMask explained_free_mask = true_pre_conflict | sched2_hoisted_w_busy;

        if (is_call_used) {
          if (strict_anc_has_call) continue;
          bool has_free_earlier_reg = false;
          bool all_free_earlier_explained = true;
          bool any_free_earlier_in_true_pre_conflict = false;
          for (int idx = 0; idx < caller_idx; ++idx) {
            const int free_r = caller_order[static_cast<size_t>(idx)];
            if (!HardRegnoModeOk(free_r, RegModeInfo{.mode = r_mode}, target_cfg)) continue;
            RegMask free_mask = 0;
            for (int w = 0; w < r_span; ++w) free_mask |= (RegMask{1} << (free_r + w));
            if ((w_busy & free_mask) == 0) {
              has_free_earlier_reg = true;
              if ((explained_free_mask & free_mask) == 0) {
                all_free_earlier_explained = false;
                break;
              }
              if ((true_pre_conflict & free_mask) != 0) {
                any_free_earlier_in_true_pre_conflict = true;
              }
            }
          }
          if (!has_free_earlier_reg || !all_free_earlier_explained ||
              !any_free_earlier_in_true_pre_conflict) {
            continue;
          }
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
            if ((w_busy & free_mask) == 0 && (explained_free_mask & free_mask) == 0) {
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

      // Mirrors `combine.c:10831-10846`, `final.c:1548-1550` (`USE` silently
      // dropped in assembly), `flow.c:2507-2550`, and `sched.c:2855`.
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
  const absl::btree_map<int64_t, RtlExpr> wide_spill_mem_by_off =
      stage0_internal::CollectWideSpillMemByOffset(bp, effective_spill_offsets);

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
  const std::vector<stage0_internal::Stage0TargetStolenSpillStoreSite> target_stolen_spill_sites =
      (flags.opt_level > 0)
          ? stage0_internal::CollectTargetStolenStage0SpillStoreSites(
                *cfg, df, caller_save_offsets, effective_spill_offsets, all_esums, bp)
          : std::vector<stage0_internal::Stage0TargetStolenSpillStoreSite>{};
  RegMask func_non_dummy_spill_load_regs = 0;
  std::vector<RegMask> block_non_dummy_spill_load_regs(nb, 0);
  if (flags.opt_level > 0 && !effective_spill_offsets.empty()) {
    std::vector<RegMask> eff_live_in = df.live_in;
    for (const auto& site : target_stolen_spill_sites) {
      if (site.b < eff_live_in.size()) eff_live_in[site.b] &= ~site.scr_m;
    }
    for (size_t b = 0; b < nb; ++b) {
      block_non_dummy_spill_load_regs[b] = stage0_internal::CollectStage0NonDummyBlockSpillLoadRegs(
          df, b, found_b0_sp, b0_sp_step, prologue_save_steps, bp[b].steps, all_esums[b],
          all_live_after[b], caller_save_offsets, effective_spill_offsets);
      func_non_dummy_spill_load_regs |= block_non_dummy_spill_load_regs[b];
    }
    for (size_t b = 0; b < nb; ++b) {
      RegMask eff_live_out = df.can_exit[b] ? df.live_at_exit : RegMask{0};
      stage0_internal::ForEachStage0CfgSucc(cfg->rpo_blocks[b], nb, [&](size_t succ) {
        if (succ < eff_live_in.size()) eff_live_out |= eff_live_in[succ];
      });
      if (b == 0) {
        func_non_dummy_spill_load_regs &= ~eff_live_out;
      } else {
        func_non_dummy_spill_load_regs &= ~(eff_live_in[b] | eff_live_out);
      }
    }
  }

  RegMask func_spill_regs = 0;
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
    stage0_internal::NormalizeStage0FprInputReloadNotes(*cfg, df, b, all_esums, live_after_step,
                                                        &bp, &block_spill_regs);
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
        proven_spill_offsets, effective_spill_offsets, wide_spill_mem_by_off, spill_live_out, bp,
        all_esums, esums, live_after_step, func_non_dummy_spill_load_regs, &bp[b],
        &block_spill_regs);
    stage0_internal::StripDiEarlyclobberOutputReloadDeadNotes(df, b, esums, live_after_step,
                                                              block_use_regs, &bp);
    func_spill_regs |= block_spill_regs;

    if (flags.opt_level > 0) {
      stage0_internal::AttachStage0SplitLocalToGlobalRmwRegDeadNotes(
          *cfg, df, profile, b, bp, esums, live_after_step, caller_save_offsets,
          proven_spill_offsets, func_non_dummy_spill_load_regs, &bp[b]);
      if (!flags.RunsSched2()) {
        stage0_internal::PrioritizeReusedFprOutputReloadDeadNotes(esums, &bp[b]);
      }
      stage0_internal::StripProvenSpillConstDeadNotes(
          *cfg, df, b, block_spill_regs | remat_cs_fp_spill_regs, esums, live_after_step, &bp[b]);
      stage0_internal::RestoreStage0DivModUnusedRegDeadNotes(*cfg, &bp[b]);
    }
  }

  // Mirrors `reload1.c:3445-3508` (`spill_hard_reg`) + `local-alloc.c:2103-2182`:
  // a GPR proven to be a reload spill register anywhere in the function (and
  // never live across non-entry block boundaries) cannot be assigned by
  // `local_alloc` to a non-call-crossing single-block constant load when a
  // strictly lower non-fixed GPR (`2..25`) is free across `[s .. last_u]`
  // (`!RunsSched2()`), and under `RunsSched2()` (`loop.c:660-760` +
  // `local-alloc.c:1051-1065` + `reload1.c:546-585, 5641-6130`) any note-less
  // `(set (reg hr) (symbol_ref|const ...))` inside a loop-cycle block `b > 0`
  // on such a function-wide spill GPR is a reload rematerialization without
  // `REG_DEAD`.
  if (flags.opt_level > 0) {
    RegMask cs_gpr_mask = 0;
    for (int r = 16; r <= 23; ++r) cs_gpr_mask |= (RegMask{1} << r);
    if (!cfg->sideband.frame_pointer_needed) cs_gpr_mask |= (RegMask{1} << 30);
    RegMask caller_gpr_mask = 0;
    for (int r = 2; r <= 15; ++r) caller_gpr_mask |= (RegMask{1} << r);
    caller_gpr_mask |= (RegMask{1} << 24) | (RegMask{1} << 25);
    RegMask func_non_boundary_spill_gprs = func_spill_regs & (cs_gpr_mask | caller_gpr_mask);
    if (func_non_boundary_spill_gprs != 0) {
      for (size_t b = 0; b < nb; ++b) {
        if (b == 0) {
          func_non_boundary_spill_gprs &= ~df.live_out[0];
        } else {
          func_non_boundary_spill_gprs &= ~(df.live_in[b] | df.live_out[b]);
        }
      }
    }
    // Mirrors `reload1.c:3445-3508` (`spill_hard_reg`) + `reload1.c:569,
    // 6105-6130` (`emit_reload_insns`): in any block `b` that already needed a
    // non-dummy GPR reload spill (`basic_block_needs[GR_REGS][b] > 0`),
    // `spill_hard_reg(r)` evicted every pseudo whose register range overlapped
    // any function-wide non-dummy spill GPR `r` (including multi-word `DImode`
    // pairs where only one word was loaded in `b`). Any note-less GPR constant
    // load on a non-boundary register overlapping `func_non_dummy_spill_gprs`
    // in `b` is therefore a reload rematerialization without `REG_DEAD`.
    const RegMask func_non_dummy_spill_gprs =
        func_non_dummy_spill_load_regs & (cs_gpr_mask | caller_gpr_mask);
    if (func_non_dummy_spill_gprs != 0) {
      for (size_t b = 0; b < nb; ++b) {
        if ((block_non_dummy_spill_load_regs[b] & func_non_dummy_spill_gprs) == 0) {
          continue;
        }
        stage0_internal::StripProvenSpillConstDeadNotes(
            *cfg, df, b, func_non_dummy_spill_gprs, all_esums[b], all_live_after[b], &bp[b],
            /*require_free_lower_gpr=*/false, /*sym_const_only=*/false,
            /*require_free_lower_fpr=*/false, /*allow_partial_gpr_overlap=*/true);
      }
    }
    if (!flags.RunsSched2()) {
      const RegMask func_cs_gpr_spill_regs = func_non_boundary_spill_gprs & cs_gpr_mask;
      if (func_cs_gpr_spill_regs != 0) {
        for (size_t b = 0; b < nb; ++b) {
          stage0_internal::StripProvenSpillConstDeadNotes(*cfg, df, b, func_cs_gpr_spill_regs,
                                                          all_esums[b], all_live_after[b], &bp[b],
                                                          /*require_free_lower_gpr=*/true);
        }
      }
      const RegMask func_caller_gpr_spill_regs = func_non_boundary_spill_gprs & caller_gpr_mask;
      if (func_caller_gpr_spill_regs != 0) {
        for (size_t b = 0; b < nb; ++b) {
          stage0_internal::StripProvenSpillConstDeadNotes(*cfg, df, b, func_caller_gpr_spill_regs,
                                                          all_esums[b], all_live_after[b], &bp[b],
                                                          /*require_free_lower_gpr=*/true);
        }
      }
    } else if (func_spill_regs != 0) {
      RegMask func_loop_remat_spill_gprs =
          (func_spill_regs & (cs_gpr_mask | caller_gpr_mask)) & ~df.live_in[0];
      auto last_def_is_eff_spill_load = [&](size_t blk_idx, RegMask bit) -> bool {
        const auto& st_vec = bp[blk_idx].steps;
        const auto& es_vec = all_esums[blk_idx];
        for (size_t rev = st_vec.size(); rev > 0; --rev) {
          const size_t si = rev - 1;
          if ((es_vec[si].defs & bit) == 0) continue;
          if (es_vec[si].is_call) return false;
          int64_t moff = 0, msz = 0;
          const RtlExpr& spat = st_vec[si].pn->pattern;
          return spat.IsSet() && spat.SetDest().IsHardReg() &&
                 stage0_internal::ExtractStage0SpillReadMem(spat.SetSrc(), &moff, &msz) !=
                     nullptr &&
                 ResolveProvenBigEndianSpillOffset(moff, msz, effective_spill_offsets, df.gp64)
                     .has_value();
        }
        return false;
      };
      for (size_t b = 0; b < nb && func_loop_remat_spill_gprs != 0; ++b) {
        RegMask rem = func_loop_remat_spill_gprs & df.live_out[b];
        while (rem != 0) {
          const RegMask bit = rem & (~rem + 1);
          rem &= ~bit;
          if (!last_def_is_eff_spill_load(b, bit)) {
            func_loop_remat_spill_gprs &= ~bit;
          }
        }
      }
      for (size_t b = 1; b < nb && func_loop_remat_spill_gprs != 0; ++b) {
        std::vector<bool> vis(nb, false);
        std::vector<size_t> q;
        stage0_internal::ForEachStage0CfgSucc(cfg->rpo_blocks[b], nb, [&](size_t succ) {
          if (!vis[succ]) {
            vis[succ] = true;
            q.push_back(succ);
          }
        });
        for (size_t qi = 0; qi < q.size() && !vis[b]; ++qi) {
          stage0_internal::ForEachStage0CfgSucc(cfg->rpo_blocks[q[qi]], nb, [&](size_t succ) {
            if (!vis[succ]) {
              vis[succ] = true;
              q.push_back(succ);
            }
          });
        }
        if (!vis[b]) continue;
        stage0_internal::StripProvenSpillConstDeadNotes(*cfg, df, b, func_loop_remat_spill_gprs,
                                                        all_esums[b], all_live_after[b], &bp[b],
                                                        /*require_free_lower_gpr=*/false,
                                                        /*sym_const_only=*/true);
      }
    }
    // Mirrors `reload1.c:3445-3508` (`spill_hard_reg`) + `reload1.c:5641-6130`
    // (`emit_reload_insns`) + `local-alloc.c:2103-2182` (`find_free_reg`):
    // an FPR proven as a function-wide reload spill register (and never live
    // across any non-entry block boundary) holding a note-less `const_double`
    // read-and-dead consumer chain in a call-free segment where a strictly
    // lower caller-saved FPR (`32..51`) is completely untouched is a reload
    // rematerialization without `REG_DEAD`.
    RegMask fpr_mask = 0;
    for (int r = 32; r < 64; ++r) fpr_mask |= (RegMask{1} << r);
    RegMask func_non_boundary_spill_fprs = func_spill_regs & fpr_mask;
    if (func_non_boundary_spill_fprs != 0) {
      for (size_t b = 0; b < nb; ++b) {
        if (b == 0) {
          func_non_boundary_spill_fprs &= ~df.live_out[0];
        } else {
          func_non_boundary_spill_fprs &= ~(df.live_in[b] | df.live_out[b]);
        }
      }
    }
    if (func_non_boundary_spill_fprs != 0) {
      for (size_t b = 0; b < nb; ++b) {
        stage0_internal::StripProvenSpillConstDeadNotes(
            *cfg, df, b, func_non_boundary_spill_fprs, all_esums[b], all_live_after[b], &bp[b],
            /*require_free_lower_gpr=*/false, /*sym_const_only=*/false,
            /*require_free_lower_fpr=*/true);
      }
    }
  }

  if (flags.opt_level > 0) {
    stage0_internal::NormalizeCrossBlockFallthroughFprInputReloadNotes(*cfg, df, all_esums,
                                                                       all_live_after, &bp);
    stage0_internal::NormalizeCrossBlockFallthroughSpillLoadDeadNotes(
        *cfg, df, found_b0_sp, b0_sp_step, prologue_save_steps, caller_save_offsets,
        effective_spill_offsets, wide_spill_mem_by_off, spill_live_out, all_esums, all_live_after,
        &bp);
    stage0_internal::NormalizeCrossBlockMultiPredSpillLoadDeadNotes(
        *cfg, df, found_b0_sp, b0_sp_step, prologue_save_steps, caller_save_offsets,
        effective_spill_offsets, wide_spill_mem_by_off, spill_live_out, all_esums, all_live_after,
        &bp);
    stage0_internal::NormalizeCrossJumpedStage0FprOutputReloadNotes(
        *cfg, df, flags.RunsSched2(), proven_spill_offsets, all_esums, all_live_after, &bp);
    for (const auto& site : target_stolen_spill_sites) {
      stage0_internal::StripStage0RegDeadOnStep(&bp[site.b], &bp[site.b].steps[site.s], site.scr);
    }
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

  if (flags.opt_level > 0) {
    stage0_internal::RepickUnobservableDiShiftClobbersOffSpillRegs(
        *cfg, df, flags.RunsSched2(), prologue_save_steps, caller_save_offsets,
        proven_spill_offsets, all_esums, all_live_after, &bp);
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
