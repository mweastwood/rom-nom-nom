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
#include "lifter/rtl_cfg_utils.h"
#include "lifter/sched_model.h"
#include "lifter/sched_stage0_attribution.h"
#include "lifter/sched_stage0_post_reload_internal.h"
#include "lifter/stack_frame_slot_classifier.h"

namespace rom_nom_nom::lifter::sched_model {
namespace stage0_internal {
namespace {

using RegMask = HardRegMask;

bool ExtractStage0ElimBaseMemOffset(const RtlExpr& mem, int base_reg, int64_t* out_off,
                                    int* out_sz) {
  if (mem.op != RtlOp::kMem || mem.children.size() != 1) return false;
  int sz = 4;
  switch (mem.mode) {
    case RtlMachineMode::kQi:
      sz = 1;
      break;
    case RtlMachineMode::kHi:
      sz = 2;
      break;
    case RtlMachineMode::kSi:
    case RtlMachineMode::kSf:
      sz = 4;
      break;
    case RtlMachineMode::kDi:
    case RtlMachineMode::kDf:
      sz = 8;
      break;
    case RtlMachineMode::kBlk:
      sz = 16;
      break;
    default:
      sz = 4;
      break;
  }
  const auto off = ExtractStackBaseOffset(mem.children[0], base_reg);
  if (!off.has_value()) return false;
  *out_off = *off;
  *out_sz = sz;
  return true;
}

// Rewrites post-reload eliminated stack/frame addresses back to pre-reload
// `local-alloc.c:559-650` bases (`arg_pointer_rtx`, `frame_pointer_rtx`) and
// remaps general-purpose `$30` (when `!layout.frame_pointer_needed`) to a
// synthetic non-FP pseudo so `sched_model::TrueDependence` (`sched.c:817-840`,
// `rtlanal.c:76-183`) matches GCC's pre-reload alias query verbatim.
RtlExpr UnelimStage0MemForAliasQuery(const RtlExpr& mem, const Stage0MemEquivLayout& layout) {
  if (mem.op != RtlOp::kMem || mem.children.empty()) return mem;
  RtlExpr out = mem;
  int64_t off = 0;
  const RtlExpr& base = Stage0UnwrapMemBaseOffset(mem.children[0], &off);
  if (base.IsReg() && !base.IsArgPointerReg() && base.RegNo() == layout.elim_to_reg) {
    RtlExpr new_base;
    int64_t new_off = off;
    bool rewritten = false;
    if (off >= layout.post_reload_tsize) {
      new_base = RtlExpr::MakeArgPointerReg();
      new_off = off - layout.post_reload_tsize;
      rewritten = true;
    } else if (!layout.frame_pointer_needed &&
               ((off >= layout.starting_frame_offset && off < layout.min_spill_base) || off < 0)) {
      new_base = MakeGccHardReg(RtlMachineMode::kSi, 30);
      rewritten = true;
    }
    if (rewritten) {
      if (new_off == 0) {
        out.children[0] = std::move(new_base);
      } else {
        out.children[0] = RtlExpr::MakeBinary(RtlOp::kPlus, base.mode, std::move(new_base),
                                              RtlExpr::MakeConstInt(new_off));
      }
      return out;
    }
  }
  if (!layout.frame_pointer_needed) {
    auto rewrite_s8 = [&](const auto& self, RtlExpr* e) -> void {
      if (e->op == RtlOp::kReg && !e->IsArgPointerReg() && e->RegNo() == 30) {
        e->int_val = kMipsFirstPseudoRegister + 2;
        return;
      }
      for (RtlExpr& ch : e->children) self(self, &ch);
    };
    rewrite_s8(rewrite_s8, &out.children[0]);
  }
  return out;
}

bool Stage0TrueDependence(const RtlExpr& store_mem, const RtlExpr& equiv_mem,
                          const Stage0MemEquivLayout& layout) {
  RegFacts facts;
  facts.frame_pointer_needed = layout.frame_pointer_needed;
  const RtlExpr unelim_store = UnelimStage0MemForAliasQuery(store_mem, layout);
  const RtlExpr unelim_equiv = UnelimStage0MemForAliasQuery(equiv_mem, layout);
  return TrueDependence(unelim_store, unelim_equiv, facts, Phase::kSched1);
}

bool Stage0PatternTriggersReloadElimination(const RtlExpr& pat,
                                            const Stage0MemEquivLayout& layout) {
  if (pat.op == RtlOp::kUse || pat.op == RtlOp::kClobber) return false;
  if (pat.IsSet() && pat.SetDest().IsReg() && !pat.SetDest().IsArgPointerReg() &&
      (pat.SetDest().RegNo() == 29 ||
       (layout.frame_pointer_needed && pat.SetDest().RegNo() == 30))) {
    return false;
  }
  bool triggers = false;
  auto walk = [&](const auto& self, const RtlExpr& expr, bool in_mem) -> void {
    if (triggers) return;
    if (expr.op == RtlOp::kMem && expr.children.size() == 1) {
      self(self, expr.children[0], true);
      return;
    }
    if (expr.op == RtlOp::kPlus && expr.children.size() == 2 && expr.children[0].IsReg() &&
        !expr.children[0].IsArgPointerReg() && expr.children[0].RegNo() == layout.elim_to_reg &&
        expr.children[1].IsConstInt()) {
      const int64_t off = expr.children[1].int_val;
      if (off >= layout.post_reload_tsize) {
        triggers = true;
      } else if (!layout.frame_pointer_needed &&
                 ((off >= layout.starting_frame_offset && off < layout.min_spill_base) ||
                  off < 0)) {
        triggers = true;
      }
      return;
    }
    if (expr.IsReg() && !expr.IsArgPointerReg() && expr.RegNo() == layout.elim_to_reg) {
      if (in_mem && layout.post_reload_tsize == 0) {
        triggers = true;
      } else if (!layout.frame_pointer_needed && layout.starting_frame_offset == 0 &&
                 (!in_mem || layout.min_spill_base > 0)) {
        triggers = true;
      }
      return;
    }
    for (const RtlExpr& ch : expr.children) self(self, ch, in_mem);
  };
  walk(walk, pat, false);
  return triggers;
}

RtlExpr UneliminateStage0MemForNoteIfNeeded(const RtlExpr& mem, const RtlExpr& def_pat,
                                            const Stage0MemEquivLayout& layout) {
  if (Stage0PatternTriggersReloadElimination(def_pat, layout)) return mem;
  int64_t off = 0;
  int sz = 0;
  if (!ExtractStage0ElimBaseMemOffset(mem, layout.elim_to_reg, &off, &sz)) return mem;
  RtlExpr out = mem;
  if (off >= layout.post_reload_tsize) {
    const int64_t arg_off = off - layout.post_reload_tsize;
    out.children[0] = (arg_off == 0) ? RtlExpr::MakeArgPointerReg()
                                     : RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi,
                                                           RtlExpr::MakeArgPointerReg(),
                                                           RtlExpr::MakeConstInt(arg_off));
    return out;
  }
  if (!layout.frame_pointer_needed && (off >= layout.starting_frame_offset || off < 0)) {
    out.children[0] = (off == 0) ? MakeGccHardReg(RtlMachineMode::kSi, 30)
                                 : RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi,
                                                       MakeGccHardReg(RtlMachineMode::kSi, 30),
                                                       RtlExpr::MakeConstInt(off));
    return out;
  }
  return out;
}

bool IsStage0CompatibleEquivStore(const RtlExpr* dead_set, int r, const RtlExpr& dst,
                                  const RtlExpr& init_src) {
  if (dead_set == nullptr || dead_set->SetDest().op != RtlOp::kMem || !dead_set->SetSrc().IsReg() ||
      dead_set->SetSrc().IsArgPointerReg() || dead_set->SetSrc().RegNo() != r) {
    return false;
  }
  const RtlMachineMode sm = dead_set->SetDest().mode;
  if (dead_set->SetSrc().mode != sm) return false;
  if (sm == dst.mode) return true;
  return dst.mode == RtlMachineMode::kSi && init_src.IsConstInt() &&
         (sm == RtlMachineMode::kQi || sm == RtlMachineMode::kHi);
}

bool IsStage0IndirectCallTargetReg(const RtlExpr& pat, int r) {
  if ((r >= 4 && r <= 11) || (r >= 44 && r <= 51)) return false;
  bool hit = false;
  pat.Visit([&](const RtlExpr& n) {
    if (n.op == RtlOp::kCall && !n.children.empty() && n.children[0].op == RtlOp::kMem &&
        !n.children[0].children.empty() && n.children[0].children[0].IsReg() &&
        !n.children[0].children[0].IsArgPointerReg() && n.children[0].children[0].RegNo() == r) {
      hit = true;
    }
  });
  return hit;
}

bool IsStage0Sched2HoistedIndependentLoadKillingAddr(const Stage0BlockParsed& blk_bp,
                                                     const std::vector<HardRegElemSummary>& esums,
                                                     const HardRegDataflowResult& df,
                                                     bool runs_sched2, size_t start_s, size_t k,
                                                     size_t dead_s, RegMask dying_addr_m) {
  if (!runs_sched2 || k <= start_s || k >= dead_s || esums[k].is_call) return false;
  const RtlExpr* kset = ExtractStage0SingleSet(blk_bp.steps[k].pn->pattern);
  if (kset == nullptr || !kset->SetDest().IsReg() || kset->SetDest().IsArgPointerReg() ||
      kset->SetSrc().op != RtlOp::kMem || kset->SetSrc().flags.volatil) {
    return false;
  }
  const int rk = kset->SetDest().RegNo();
  const RegMask rk_m = HardRegBitMask(rk, kset->SetDest().mode, df.gp64, df.fp64);
  if ((rk_m & dying_addr_m) != 0) {
    if (blk_bp.steps[k].in_slot ||
        !HasRegNote(blk_bp.steps[k].pn->reg_notes, RtlMachineMode::kRegDead, rk)) {
      return false;
    }
  }
  for (size_t q = start_s; q <= dead_s; ++q) {
    if (q != k && (esums[q].defs & dying_addr_m) != 0) return false;
  }
  std::vector<bool> in_closure(dead_s - k + 1, false);
  in_closure[0] = true;
  auto has_mem_store = [](const RtlExpr& pat) {
    bool found = false;
    pat.Visit([&](const RtlExpr& n) {
      if (n.IsSet() && n.SetDest().op == RtlOp::kMem) found = true;
    });
    return found;
  };
  for (size_t q = k + 1; q <= dead_s; ++q) {
    if (esums[q].is_call) return false;
    bool depends_on_closure = false;
    for (size_t p = k; p < q; ++p) {
      if (!in_closure[p - k]) continue;
      if ((esums[p].defs & (esums[q].uses | esums[q].defs)) != 0 ||
          (esums[p].uses & esums[q].defs) != 0) {
        depends_on_closure = true;
        break;
      }
    }
    if (!depends_on_closure) continue;
    if (q == dead_s || IsAnyControlTransferPattern(blk_bp.steps[q].pn->pattern) ||
        has_mem_store(blk_bp.steps[q].pn->pattern)) {
      return false;
    }
    in_closure[q - k] = true;
  }
  return true;
}

bool IsMultiBlockIncomingParamLoadEquivCandidate(const RtlControlFlowGraph& cfg,
                                                 const HardRegDataflowResult& df,
                                                 const Stage0MemEquivLayout& layout,
                                                 const std::vector<HardRegElemSummary>& esums,
                                                 size_t s_def, size_t ns, int r, RegMask reg_m,
                                                 const RtlExpr& dst, const RtlExpr& src) {
  if (src.op != RtlOp::kMem || src.mode != dst.mode || (df.live_out[0] & reg_m) != reg_m) {
    return false;
  }
  int64_t ioff = 0;
  int isz = 0;
  if (!ExtractStage0ElimBaseMemOffset(src, layout.elim_to_reg, &ioff, &isz) ||
      ioff < layout.post_reload_tsize + 16 || layout.written_incoming_offsets.contains(ioff) ||
      !layout.incoming_load_counts.contains(ioff) || layout.incoming_load_counts.at(ioff) != 1) {
    return false;
  }
  for (size_t k = s_def + 1; k < ns; ++k) {
    if ((esums[k].defs & reg_m) != 0 || (esums[k].is_call && (esums[k].uses & reg_m) != 0)) {
      return false;
    }
  }
  bool redefined_elsewhere = false;
  for (size_t ob = 1; ob < cfg.rpo_blocks.size() && !redefined_elsewhere; ++ob) {
    if ((df.live_in[ob] & reg_m) == 0) continue;
    const RegMask cur = df.live_in[ob];
    for (const HardRegInsnSummary& ois : df.block_summaries[ob]) {
      if (!ois.valid) continue;
      auto chk = [&](const HardRegElemSummary& oe) {
        if ((cur & reg_m) != 0 && (oe.defs & reg_m) != 0 && !oe.is_call) redefined_elsewhere = true;
        if (oe.is_call && (cur & reg_m) != 0 && (r < 16 || r > 23) && r != 30 &&
            (r < 52 || r > 63)) {
          redefined_elsewhere = true;
        }
      };
      if (ois.is_sequence) {
        if (ois.is_call_seq) {
          chk(ois.slot);
          chk(ois.head);
        } else {
          chk(ois.head);
          chk(ois.slot);
        }
      } else {
        chk(ois.single);
      }
    }
  }
  return !redefined_elsewhere;
}

bool IsStage0FirstFtStepReadsMask(const Stage0BlockParsed& ft_bp,
                                  const std::vector<HardRegElemSummary>& ft_esums, RegMask reg_m) {
  for (size_t k = 0; k < ft_bp.steps.size() && k < ft_esums.size(); ++k) {
    const RtlExpr& kp = ft_bp.steps[k].pn->pattern;
    if (kp.op == RtlOp::kNote || kp.op == RtlOp::kCodeLabel || kp.op == RtlOp::kBarrier ||
        kp.op == RtlOp::kUse || kp.op == RtlOp::kClobber) {
      continue;
    }
    return (ft_esums[k].uses & reg_m) != 0;
  }
  return false;
}

bool HasStage0NonShareableEqualOrEquivNote(const RtlPatternAndNotes& pn) {
  for (const RtlRegNote& note : pn.reg_notes) {
    if (note.kind == RtlMachineMode::kRegEqual || note.kind == RtlMachineMode::kRegEquiv) {
      if (note.datum.op != RtlOp::kConstInt || note.datum.int_val < -kGccMaxSavedConstInt ||
          note.datum.int_val > kGccMaxSavedConstInt) {
        return true;
      }
    }
  }
  return false;
}

bool IsStage0ActiveCrossJumpBodyStep(const Stage0StepRef& st) {
  if (st.is_seq || st.in_slot) return false;
  const RtlExpr& p = st.pn->pattern;
  if (IsAnyControlTransferPattern(p) || p.op == RtlOp::kNote || p.op == RtlOp::kCodeLabel ||
      p.op == RtlOp::kBarrier || p.op == RtlOp::kUse || p.op == RtlOp::kClobber ||
      p.op == RtlOp::kAddrVec || p.op == RtlOp::kAddrDiffVec || p.op == RtlOp::kConstInt ||
      p.op == RtlOp::kAsmInput || p.op == RtlOp::kAsmOperands || p.op == RtlOp::kSequence) {
    return false;
  }
  if (p.IsSet() && p.SetDest().IsHardReg() && p.SetSrc().IsHardReg() &&
      p.SetDest().RegNo() == p.SetSrc().RegNo() && p.SetDest().mode == p.SetSrc().mode) {
    return false;
  }
  bool has_label_ref = false;
  p.Visit([&](const RtlExpr& n) {
    if (n.op == RtlOp::kLabelRef) has_label_ref = true;
  });
  for (const RtlRegNote& note : st.pn->reg_notes) {
    note.datum.Visit([&](const RtlExpr& n) {
      if (n.op == RtlOp::kLabelRef) has_label_ref = true;
    });
  }
  return !has_label_ref;
}

bool IsStage0UnitLatencyIntAluOrStore(const RtlPatternAndNotes& pn, const HardRegElemSummary& esum,
                                      const MachineModel& mm) {
  if (esum.is_call || !mm.IsRecognized(pn)) return false;
  const InsnType type = mm.TypeOf(pn, Phase::kSched2);
  if (type == InsnType::kStore) return esum.defs == 0;
  switch (type) {
    case InsnType::kArith:
    case InsnType::kDarith:
    case InsnType::kIcmp:
    case InsnType::kMove:
    case InsnType::kNop: {
      const RtlMachineMode attr_mode = mm.AttrModeOf(pn);
      return mm.ResultReadyCost(pn, Phase::kSched2) == 1 && attr_mode != RtlMachineMode::kSf &&
             attr_mode != RtlMachineMode::kDf;
    }
    default:
      return false;
  }
}

struct Stage0MemEquivContext {
  const RtlControlFlowGraph& cfg;
  const HardRegDataflowResult& df;
  const ParsedCompilerFlags& flags;
  const MachineModel& mm;
  const Stage0MemEquivLayout& layout;
  size_t b;
  bool found_b0_sp;
  size_t b0_sp_step;
  const absl::btree_set<size_t>& prologue_save_steps;
  const absl::btree_set<int64_t>& caller_save_offsets;
  const absl::btree_set<int64_t>& proven_spill_offsets;
  const std::vector<Stage0BlockParsed>& all_bp;
  const std::vector<std::vector<HardRegElemSummary>>& all_esums;
  const std::vector<std::vector<RegMask>>& all_live_after;
  const std::vector<std::vector<size_t>>& block_preds;
  Stage0BlockParsed* blk_bp;
  RegMask fixed_addr_mask;

  const Stage0BlockParsed& BlockParsed(size_t blk_i) const {
    return (blk_i == b) ? *blk_bp : all_bp[blk_i];
  }

  bool IsStolenSlotIn(size_t blk_i, size_t s) const {
    const Stage0BlockParsed& bpi = BlockParsed(blk_i);
    return bpi.steps[s].is_seq && bpi.steps[s].in_slot &&
           bpi.seq_slot_wraps[bpi.steps[s].insn_idx].flags.in_struct;
  }

  bool IsPrologueStep(size_t s) const {
    return b == 0 && ((found_b0_sp && s == b0_sp_step) || prologue_save_steps.contains(s));
  }

  bool IsSpillOrCsMem(const RtlExpr& mem) const {
    if (mem.op != RtlOp::kMem || mem.flags.volatil || mem.children.size() != 1) return true;
    bool bad_op = false;
    mem.Visit([&](const RtlExpr& n) {
      if (n.op == RtlOp::kUnknown || n.flags.volatil) bad_op = true;
    });
    if (bad_op) return true;
    int64_t off = 0;
    int sz = 0;
    if (ExtractStage0ElimBaseMemOffset(mem, layout.elim_to_reg, &off, &sz)) {
      if (caller_save_offsets.contains(off) || proven_spill_offsets.contains(off) ||
          (off >= layout.min_spill_base && off < layout.post_reload_tsize)) {
        return true;
      }
    }
    return false;
  }

  RegMask CollectMemAddrMask(const RtlExpr& mem) const {
    RegMask mask = 0;
    if (mem.children.empty()) return mask;
    mem.children[0].Visit([&](const RtlExpr& n) {
      if (n.op == RtlOp::kReg && !n.IsArgPointerReg() && n.RegNo() > 0 &&
          n.RegNo() < kMipsFirstPseudoRegister) {
        mask |= HardRegBitMask(n.RegNo(), n.mode, df.gp64, df.fp64);
      }
    });
    return mask;
  }

  bool IsPostUeqFrameStep(size_t blk_i, size_t k) const {
    if (blk_i == 0 && ((found_b0_sp && k == b0_sp_step) || prologue_save_steps.contains(k))) {
      return true;
    }
    const Stage0BlockParsed& bpi = BlockParsed(blk_i);
    const RtlExpr& kp = bpi.steps[k].pn->pattern;
    if (!kp.IsSet()) return false;
    auto is_frame_spill_mem = [&](const RtlExpr& m) {
      int64_t off = 0;
      int sz = 0;
      if (!ExtractStage0ElimBaseMemOffset(m, layout.elim_to_reg, &off, &sz)) return false;
      return caller_save_offsets.contains(off) || proven_spill_offsets.contains(off) ||
             (off >= layout.min_spill_base && off < layout.post_reload_tsize);
    };
    return (kp.SetDest().op == RtlOp::kMem && is_frame_spill_mem(kp.SetDest())) ||
           (kp.SetSrc().op == RtlOp::kMem && is_frame_spill_mem(kp.SetSrc()));
  }

  bool ValidateEquivMemInBlock(size_t blk_i, size_t start_s, size_t dead_s, RegMask target_reg_m,
                               const RtlExpr& memref,
                               bool allow_single_step_at_start = false) const {
    if ((!allow_single_step_at_start && start_s >= dead_s) || IsSpillOrCsMem(memref)) return false;
    const Stage0BlockParsed& bpi = BlockParsed(blk_i);
    const auto& bes = all_esums[blk_i];
    const auto& bla = all_live_after[blk_i];
    const size_t bns = bpi.steps.size();
    const RegMask raw_addr_mask = CollectMemAddrMask(memref);
    if ((raw_addr_mask & target_reg_m) != 0) return false;
    const RegMask var_addr_mask = raw_addr_mask & ~fixed_addr_mask;
    const bool dead_is_noncall_seq_head =
        dead_s < bns && !bpi.steps[dead_s].in_slot && dead_s > 0 && bpi.steps[dead_s - 1].in_slot &&
        bpi.steps[dead_s - 1].insn_idx == bpi.steps[dead_s].insn_idx && !bes[dead_s].is_call;
    for (size_t k = start_s; k < dead_s && k < bns; ++k) {
      if (IsPostUeqFrameStep(blk_i, k) ||
          ((!allow_single_step_at_start || k != start_s) && IsStolenSlotIn(blk_i, k)) ||
          (dead_is_noncall_seq_head && k + 1 == dead_s)) {
        continue;
      }
      const RtlPatternAndNotes& kpn = *bpi.steps[k].pn;
      if (kpn.pattern.op == RtlOp::kNote || kpn.pattern.op == RtlOp::kCodeLabel ||
          kpn.pattern.op == RtlOp::kBarrier) {
        continue;
      }
      if (bes[k].is_call && !memref.flags.unchanging) {
        const bool is_const_call = bpi.steps[k].is_seq
                                       ? bpi.seq_head_wraps[bpi.steps[k].insn_idx].flags.unchanging
                                       : kpn.pattern.flags.unchanging;
        if (!is_const_call) return false;
      }
      if ((bes[k].defs & raw_addr_mask) != 0) {
        const RegMask def_addr_m = bes[k].defs & raw_addr_mask;
        if ((def_addr_m & fixed_addr_mask) != 0 || dead_s >= bns ||
            !IsStage0Sched2HoistedIndependentLoadKillingAddr(bpi, bes, df, flags.RunsSched2(),
                                                             start_s, k, dead_s, def_addr_m)) {
          return false;
        }
      }
      if (bpi.steps[k].in_slot && var_addr_mask != 0 && (bla[k] & var_addr_mask) != var_addr_mask) {
        const RegMask dying_m = var_addr_mask & ~bla[k];
        if (dead_s >= bns || !IsStage0Sched2HoistedIndependentLoadKillingAddr(
                                 bpi, bes, df, flags.RunsSched2(), start_s, k, dead_s, dying_m)) {
          return false;
        }
      }
      for (const RtlRegNote& n : kpn.reg_notes) {
        if ((n.kind == RtlMachineMode::kRegInc || n.kind == RtlMachineMode::kRegDead) &&
            n.datum.IsReg() && !n.datum.IsArgPointerReg() &&
            n.datum.RegNo() < kMipsFirstPseudoRegister) {
          const RegMask nm = HardRegBitMask(n.datum.RegNo(), n.datum.mode, df.gp64, df.fp64);
          if ((nm & raw_addr_mask) != 0) {
            if (n.kind == RtlMachineMode::kRegDead && dead_s < bns &&
                IsStage0Sched2HoistedIndependentLoadKillingAddr(
                    bpi, bes, df, flags.RunsSched2(), start_s, k, dead_s, nm & raw_addr_mask)) {
              continue;
            }
            return false;
          }
        }
      }
      bool store_invalidates = false;
      auto check_elem = [&](const RtlExpr& el) {
        if ((el.op == RtlOp::kSet || el.op == RtlOp::kClobber) && !el.children.empty() &&
            el.children[0].op == RtlOp::kMem &&
            Stage0TrueDependence(el.children[0], memref, layout)) {
          store_invalidates = true;
        }
      };
      if (kpn.pattern.IsParallel()) {
        for (const RtlExpr& el : kpn.pattern.children) check_elem(el);
      } else {
        check_elem(kpn.pattern);
      }
      if (store_invalidates) return false;
    }
    return true;
  }

  bool ValidateEquivMem(size_t start_s, size_t dead_s, RegMask target_reg_m,
                        const RtlExpr& memref) const {
    return ValidateEquivMemInBlock(b, start_s, dead_s, target_reg_m, memref);
  }

  bool ExprReadsMemref(const RtlExpr& memref, const RtlExpr& root) const {
    auto ref_in_expr = [&](const auto& self, const RtlExpr& x) -> bool {
      if (x.op == RtlOp::kSet && x.children.size() == 2) {
        if (x.children[0].op == RtlOp::kMem) {
          if (!x.children[0].children.empty() && self(self, x.children[0].children[0])) return true;
        } else if (self(self, x.children[0])) {
          return true;
        }
        return self(self, x.children[1]);
      }
      if (x.op == RtlOp::kMem && Stage0TrueDependence(memref, x, layout)) return true;
      for (const RtlExpr& ch : x.children) {
        if (self(self, ch)) return true;
      }
      return false;
    };
    return ref_in_expr(ref_in_expr, root);
  }

  bool MemrefUsedInBlockRange(size_t blk_i, const RtlExpr& memref, size_t first_k,
                              size_t end_s) const {
    const Stage0BlockParsed& bpi = BlockParsed(blk_i);
    const auto& bes = all_esums[blk_i];
    const size_t bns = bpi.steps.size();
    const bool end_is_noncall_seq_head =
        end_s < bns && !bpi.steps[end_s].in_slot && end_s > 0 && bpi.steps[end_s - 1].in_slot &&
        bpi.steps[end_s - 1].insn_idx == bpi.steps[end_s].insn_idx && !bes[end_s].is_call;
    for (size_t k = first_k; k <= end_s && k < bns; ++k) {
      if (IsPostUeqFrameStep(blk_i, k) || IsStolenSlotIn(blk_i, k) ||
          (end_is_noncall_seq_head && k + 1 == end_s)) {
        continue;
      }
      const RtlExpr& kp = bpi.steps[k].pn->pattern;
      if (kp.op == RtlOp::kNote || kp.op == RtlOp::kCodeLabel || kp.op == RtlOp::kBarrier) continue;
      if (ExprReadsMemref(memref, kp)) return true;
    }
    return false;
  }

  bool MemrefUsedBetween(const RtlExpr& memref, size_t start_s, size_t end_s) const {
    return MemrefUsedInBlockRange(b, memref, start_s + 1, end_s);
  }

  void PrependRegEquiv(size_t target_s, RtlExpr datum) const {
    auto& steps = blk_bp->steps;
    for (const RtlRegNote& ex : steps[target_s].pn->reg_notes) {
      if ((ex.kind == RtlMachineMode::kRegEquiv || ex.kind == RtlMachineMode::kRegEqual) &&
          ex.datum == datum) {
        return;
      }
    }
    steps[target_s].pn->reg_notes.insert(steps[target_s].pn->reg_notes.begin(),
                                         RtlRegNote{
                                             .kind = RtlMachineMode::kRegEquiv,
                                             .list_op = RtlOp::kExprList,
                                             .datum = std::move(datum),
                                         });
    blk_bp->dirty[steps[target_s].insn_idx] = true;
  }

  bool StepHasExplicitRmwDeadIn(size_t blk_i, size_t idx, int hr, RegMask m) const {
    const Stage0BlockParsed& bpi = BlockParsed(blk_i);
    const auto& bes = all_esums[blk_i];
    const auto& bla = all_live_after[blk_i];
    if ((bes[idx].uses & m) == 0) return false;
    if (!bpi.steps[idx].in_slot) {
      return HasRegNote(bpi.steps[idx].pn->reg_notes, RtlMachineMode::kRegDead, hr);
    }
    const RegMask fixed_m = (RegMask{1} << 0) | fixed_addr_mask;
    RegMask non_set_dying = bes[idx].uses & ~bes[idx].defs & ~bla[idx] & ~fixed_m;
    size_t other_notes = 0;
    while (non_set_dying != 0) {
      int dr = 0;
      while (((non_set_dying >> dr) & RegMask{1}) == 0) ++dr;
      RtlMachineMode dm = RtlMachineMode::kSi;
      bpi.steps[idx].pn->pattern.Visit([&](const RtlExpr& n) {
        if (n.IsHardReg() && n.RegNo() == dr) dm = n.mode;
      });
      const RegMask drm = HardRegBitMask(dr, dm, df.gp64, df.fp64);
      non_set_dying &= ~drm;
      if (!IsLiveGprCrossBankFprReloadStep(bpi.steps, bes, df, idx, dr, dm, drm, bla[idx])) {
        ++other_notes;
      }
    }
    return CountConstZeroRegDeadNotes(bpi.steps[idx].pn->reg_notes) > other_notes;
  }

  bool StepHasExplicitRmwDead(size_t idx, int hr, RegMask m) const {
    return StepHasExplicitRmwDeadIn(b, idx, hr, m);
  }

  bool HasLaterJump2ConsumingRegMove(size_t start_blk, size_t start_step, RegMask reg_m) const {
    if (cfg.pass != RtlPassKind::kDbr && cfg.pass != RtlPassKind::kJump2) return false;
    auto true_hard_regnum = [](const RtlExpr& expr) -> int {
      if (expr.IsHardReg() && !expr.IsArgPointerReg()) return expr.RegNo();
      if (expr.op == RtlOp::kSubreg && !expr.children.empty() && expr.children[0].IsHardReg() &&
          !expr.children[0].IsArgPointerReg()) {
        return expr.children[0].RegNo() + static_cast<int>(expr.int_val);
      }
      return -1;
    };
    const size_t nb = cfg.rpo_blocks.size();
    for (size_t bi = start_blk; bi < nb; ++bi) {
      if (bi > start_blk &&
          (cfg.rpo_blocks[bi].has_label || !cfg.rpo_blocks[bi - 1].addr_vec_targets.empty())) {
        break;
      }
      const Stage0BlockParsed& bpi = BlockParsed(bi);
      const size_t first_s = (bi == start_blk) ? (start_step + 1) : 0;
      for (size_t s = first_s; s < bpi.steps.size(); ++s) {
        const Stage0StepRef& st = bpi.steps[s];
        const RtlExpr& pat = st.pn->pattern;
        if (pat.op == RtlOp::kNote || pat.op == RtlOp::kAddrVec || pat.op == RtlOp::kAddrDiffVec) {
          continue;
        }
        if (st.in_slot && (bpi.seq_slot_wraps[st.insn_idx].flags.in_struct ||
                           bpi.seq_head_wraps[st.insn_idx].flags.unchanging)) {
          continue;
        }
        for (const RtlRegNote& n : st.pn->reg_notes) {
          if (n.kind == RtlMachineMode::kRegDead && n.datum.IsHardReg() &&
              !n.datum.IsArgPointerReg() &&
              (HardRegBitMask(n.datum.RegNo(), n.datum.mode, df.gp64, df.fp64) & reg_m) != 0) {
            return false;
          }
        }
        if (pat.IsSet() && pat.children.size() == 2 && !IsAnyControlTransferPattern(pat) &&
            !IsCallPattern(pat)) {
          const int dreg = true_hard_regnum(pat.SetDest());
          const int sreg = true_hard_regnum(pat.SetSrc());
          if (dreg >= 0 && dreg < kMipsFirstPseudoRegister && sreg >= 0 &&
              sreg < kMipsFirstPseudoRegister && dreg != sreg &&
              (reg_m & (RegMask{1} << dreg)) != 0) {
            return true;
          }
        }
      }
    }
    return false;
  }

  void FindUniqueDeathInBlock(size_t blk_i, size_t scan_start, int r, RegMask reg_m,
                              size_t* out_dead, bool* out_killed_or_arg) const {
    const Stage0BlockParsed& bpi = BlockParsed(blk_i);
    const auto& bes = all_esums[blk_i];
    const auto& bla = all_live_after[blk_i];
    const size_t bns = bpi.steps.size();
    *out_dead = bns;
    *out_killed_or_arg = false;
    for (size_t ord = scan_start; ord < bns; ++ord) {
      size_t k = ord;
      if (ord + 1 < bns && bpi.steps[ord].in_slot && !bpi.steps[ord + 1].in_slot &&
          bpi.steps[ord + 1].insn_idx == bpi.steps[ord].insn_idx && !bes[ord + 1].is_call) {
        k = ord + 1;
      } else if (ord > scan_start && !bpi.steps[ord].in_slot && bpi.steps[ord - 1].in_slot &&
                 bpi.steps[ord - 1].insn_idx == bpi.steps[ord].insn_idx && !bes[ord].is_call) {
        k = ord - 1;
      }
      if (IsStolenSlotIn(blk_i, k)) continue;
      if (bes[k].is_call && (bes[k].uses & reg_m) != 0) {
        if (((bla[k] & reg_m) == 0 || (bes[k].defs & reg_m) != 0) &&
            IsStage0IndirectCallTargetReg(bpi.steps[k].pn->pattern, r)) {
          *out_dead = k;
        } else {
          *out_killed_or_arg = true;
        }
        break;
      }
      if ((bes[k].uses & reg_m) != 0 && (bla[k] & reg_m) == 0 && (bes[k].defs & reg_m) == 0) {
        const bool has_dead =
            bpi.steps[k].in_slot
                ? (CountConstZeroRegDeadNotes(bpi.steps[k].pn->reg_notes) > 0 ||
                   HasLaterJump2ConsumingRegMove(blk_i, k, reg_m))
                : (HasRegNote(bpi.steps[k].pn->reg_notes, RtlMachineMode::kRegDead, r) ||
                   HasLaterJump2ConsumingRegMove(blk_i, k, reg_m));
        if (has_dead) {
          *out_dead = k;
        } else {
          *out_killed_or_arg = true;
        }
        break;
      }
      if ((bes[k].defs & reg_m) != 0) {
        if (StepHasExplicitRmwDeadIn(blk_i, k, r, reg_m)) {
          *out_dead = k;
        } else {
          *out_killed_or_arg = true;
        }
        break;
      }
    }
  }

  bool IsChainedPureFallthroughStoreTail(size_t succ_b, size_t j_dead, int r, const RtlExpr& dst,
                                         RegMask reg_m, const RtlExpr& store_mem) const {
    const size_t nb = cfg.rpo_blocks.size();
    if (j_dead != 0 || succ_b == 0 || succ_b + 1 >= nb) return false;
    const auto& succ_blk = cfg.rpo_blocks[succ_b];
    if (!succ_blk.has_label || !succ_blk.addr_vec_targets.empty() ||
        succ_blk.successors.size() != 1 || succ_blk.successors[0] != succ_b + 1) {
      return false;
    }
    for (size_t blk_i = 0; blk_i < nb; ++blk_i) {
      for (size_t t : cfg.rpo_blocks[blk_i].addr_vec_targets) {
        if (t == succ_b) return false;
      }
    }
    const size_t next_b = succ_b + 1;
    const auto& next_steps = all_bp[next_b].steps;
    if (!cfg.rpo_blocks[next_b].has_label || next_steps.empty()) return false;
    const RtlExpr& next_head = next_steps.front().pn->pattern;
    if (next_head.op == RtlOp::kReturn || IsSimpleUncondJumpSummaryPattern(next_head)) return false;
    const auto& succ_steps = all_bp[succ_b].steps;
    const auto& succ_esums = all_esums[succ_b];
    if (succ_steps.empty()) return false;
    for (size_t k = 0; k < succ_steps.size(); ++k) {
      if (!IsStage0ActiveCrossJumpBodyStep(succ_steps[k]) ||
          !IsStage0UnitLatencyIntAluOrStore(*succ_steps[k].pn, succ_esums[k], mm)) {
        return false;
      }
    }
    if (block_preds[succ_b].size() < 2) return false;
    for (size_t pb : block_preds[succ_b]) {
      const Stage0BlockParsed& pbp = BlockParsed(pb);
      const auto& pes = all_esums[pb];
      const size_t pns = pbp.steps.size();
      if (pns == 0) return false;
      if (pb + 1 == succ_b) {
        if (IsAnyControlTransferPattern(pbp.steps.back().pn->pattern)) return false;
      } else if (!IsSimpleUncondJumpSummaryPattern(pbp.steps.back().pn->pattern)) {
        return false;
      }
      if (flags.RunsSched2()) {
        for (size_t pi = 0; pi < pns; ++pi) {
          const RtlExpr& ppat = pbp.steps[pi].pn->pattern;
          if (ppat.op == RtlOp::kNote || ppat.op == RtlOp::kCodeLabel ||
              ppat.op == RtlOp::kBarrier || IsAnyControlTransferPattern(ppat)) {
            continue;
          }
          if (!IsStage0UnitLatencyIntAluOrStore(*pbp.steps[pi].pn, pes[pi], mm)) return false;
        }
      }
      if (pb == b) continue;
      size_t p_def = pns;
      for (size_t rev = pns; rev > 0; --rev) {
        const size_t pi = rev - 1;
        if (pes[pi].is_call) break;
        if ((pes[pi].defs & reg_m) != 0) {
          p_def = pi;
          break;
        }
      }
      if (p_def >= pns || pes[p_def].is_call) return false;
      const RtlExpr* p_set = ExtractStage0SingleSet(pbp.steps[p_def].pn->pattern);
      if (p_set == nullptr || !p_set->SetDest().IsHardReg() || p_set->SetDest().RegNo() != r ||
          p_set->SetDest().mode != dst.mode ||
          !IsStage0CompatibleEquivStore(ExtractStage0SingleSet(succ_steps[j_dead].pn->pattern), r,
                                        p_set->SetDest(), p_set->SetSrc()) ||
          !ValidateEquivMemInBlock(pb, p_def, pns, reg_m, store_mem)) {
        return false;
      }
    }
    return true;
  }

  bool IsCrossJumpJoinPredSet(size_t succ_b, RegMask reg_m) const {
    const size_t nb = cfg.rpo_blocks.size();
    if (succ_b == 0 || succ_b >= nb || block_preds[succ_b].size() < 2) return false;
    if (std::find(block_preds[succ_b].begin(), block_preds[succ_b].end(), succ_b - 1) ==
        block_preds[succ_b].end()) {
      return false;
    }
    return std::all_of(block_preds[succ_b].begin(), block_preds[succ_b].end(), [&](size_t pb) {
      if (pb >= succ_b || !cfg.rpo_blocks[pb].addr_vec_targets.empty()) return false;
      if (cfg.rpo_blocks[pb].successors.size() == 1) return true;
      if (cfg.rpo_blocks[pb].successors.size() != 2) return false;
      const auto& pb_steps = all_bp[pb].steps;
      if (pb_steps.size() < 2 || !pb_steps[pb_steps.size() - 2].in_slot ||
          pb_steps[pb_steps.size() - 2].insn_idx != pb_steps[pb_steps.size() - 1].insn_idx ||
          all_esums[pb][pb_steps.size() - 1].is_call) {
        return false;
      }
      const auto& pb_succs = cfg.rpo_blocks[pb].successors;
      const size_t pb_other = (pb_succs[0] == succ_b) ? pb_succs[1] : pb_succs[0];
      if (IsStolenSlotIn(pb, pb_steps.size() - 2) ||
          (pb_other < nb && pb_other != succ_b && (df.live_in[pb_other] & reg_m) == 0)) {
        const RtlExpr& stolen_pat = pb_steps[pb_steps.size() - 2].pn->pattern;
        const bool matches_sibling_def = std::any_of(
            block_preds[succ_b].begin(), block_preds[succ_b].end(), [&](size_t other_pb) {
              if (other_pb == pb || cfg.rpo_blocks[other_pb].successors.size() != 1) return false;
              const auto& os = all_bp[other_pb].steps;
              if (os.empty()) return false;
              if (!IsAnyControlTransferPattern(os.back().pn->pattern)) {
                return os.back().pn->pattern == stolen_pat;
              }
              return os.size() >= 2 && os[os.size() - 2].in_slot &&
                     os[os.size() - 2].pn->pattern == stolen_pat;
            });
        if (matches_sibling_def) return true;
      }
      if (pb + 1 != succ_b || IsStolenSlotIn(pb, pb_steps.size() - 2)) return false;
      return pb_other < nb && pb_other != succ_b && (df.live_in[pb_other] & reg_m) == 0 &&
             (all_esums[pb][pb_steps.size() - 2].defs & reg_m) == reg_m;
    });
  }

  bool CanJoinStoreBeCrossJumpedIntoPreds(size_t succ_b, size_t j_dead, int r, const RtlExpr& dst,
                                          RegMask reg_m, const RtlExpr& store_mem,
                                          size_t skip_pred = std::string::npos) const {
    if (IsChainedPureFallthroughStoreTail(succ_b, j_dead, r, dst, reg_m, store_mem)) return true;
    const auto& succ_steps = all_bp[succ_b].steps;
    const auto& succ_esums = all_esums[succ_b];
    const size_t j_ns = succ_steps.size();
    if (j_dead >= j_ns) return false;
    size_t shared_end = 0;
    while (shared_end < j_ns && IsStage0ActiveCrossJumpBodyStep(succ_steps[shared_end]) &&
           !HasStage0NonShareableEqualOrEquivNote(*succ_steps[shared_end].pn)) {
      ++shared_end;
    }
    const bool epilogue_has_active_head =
        block_preds[succ_b].size() == 2 && shared_end < j_ns &&
        IsStage0ActiveCrossJumpBodyStep(succ_steps[shared_end]) &&
        HasStage0NonShareableEqualOrEquivNote(*succ_steps[shared_end].pn);
    const size_t effective_shared_len =
        epilogue_has_active_head ? shared_end : (shared_end >= 2 ? shared_end - 1 : 0);
    if (j_dead >= effective_shared_len || effective_shared_len >= j_ns) return false;
    if (j_dead == 0) {
      for (size_t pb : block_preds[succ_b]) {
        if (pb == b || pb == skip_pred) continue;
        const Stage0BlockParsed& pbp = BlockParsed(pb);
        const auto& pes = all_esums[pb];
        const size_t pns = pbp.steps.size();
        size_t p_def = pns;
        for (size_t rev = pns; rev > 0; --rev) {
          const size_t pi = rev - 1;
          if (!pbp.steps[pi].in_slot && pi > 0 && pbp.steps[pi - 1].in_slot &&
              pbp.steps[pi - 1].insn_idx == pbp.steps[pi].insn_idx && !pes[pi].is_call) {
            continue;
          }
          if ((pes[pi].defs & reg_m) != 0) {
            p_def = pi;
            break;
          }
          if ((pes[pi].uses & reg_m) != 0 || pes[pi].is_call) break;
        }
        if (p_def >= pns) {
          if (pb == 0 || block_preds[pb].size() != 1 || block_preds[pb][0] != pb - 1) return false;
          const size_t pp = pb - 1;
          const auto& pp_succs = cfg.rpo_blocks[pp].successors;
          if (pp_succs.size() != 2) return false;
          const size_t pp_target = (pp_succs[0] == pb) ? pp_succs[1] : pp_succs[0];
          const Stage0BlockParsed& pp_bp = BlockParsed(pp);
          const auto& pp_es = all_esums[pp];
          const size_t pp_ns = pp_bp.steps.size();
          if (pp_ns < 2 || !pp_bp.steps[pp_ns - 2].in_slot || IsStolenSlotIn(pp, pp_ns - 2) ||
              pp_bp.steps[pp_ns - 2].insn_idx != pp_bp.steps[pp_ns - 1].insn_idx ||
              pp_es[pp_ns - 1].is_call || (df.live_in[pp_target] & reg_m) != 0 ||
              (pp_es[pp_ns - 2].defs & reg_m) != reg_m) {
            return false;
          }
          const RtlExpr* pp_set = ExtractStage0SingleSet(pp_bp.steps[pp_ns - 2].pn->pattern);
          if (pp_set == nullptr || !pp_set->SetDest().IsHardReg() ||
              pp_set->SetDest().RegNo() != r || pp_set->SetDest().mode != dst.mode ||
              !IsStage0CompatibleEquivStore(ExtractStage0SingleSet(succ_steps[j_dead].pn->pattern),
                                            r, pp_set->SetDest(), pp_set->SetSrc()) ||
              !ValidateEquivMemInBlock(pp, pp_ns - 2, pp_ns - 1, reg_m, store_mem,
                                       /*allow_single_step_at_start=*/true) ||
              !ValidateEquivMemInBlock(pb, 0, pns, reg_m, store_mem,
                                       /*allow_single_step_at_start=*/true)) {
            return false;
          }
          continue;
        }
        if (pes[p_def].is_call) return false;
        const RtlExpr* p_set = ExtractStage0SingleSet(pbp.steps[p_def].pn->pattern);
        if (p_set == nullptr || !p_set->SetDest().IsHardReg() || p_set->SetDest().RegNo() != r ||
            p_set->SetDest().mode != dst.mode ||
            !IsStage0CompatibleEquivStore(ExtractStage0SingleSet(succ_steps[j_dead].pn->pattern), r,
                                          p_set->SetDest(), p_set->SetSrc()) ||
            !ValidateEquivMemInBlock(pb, p_def, pns, reg_m, store_mem,
                                     /*allow_single_step_at_start=*/pbp.steps[p_def].in_slot)) {
          return false;
        }
      }
      if (flags.RunsSched2()) {
        if (effective_shared_len < 2) return false;
        bool has_call_in_prefix = false;
        for (size_t k = 1; k < effective_shared_len; ++k) {
          if (succ_esums[k].is_call) {
            has_call_in_prefix = true;
            break;
          }
        }
        if (!has_call_in_prefix) {
          size_t alu_k = 0;
          while (alu_k < effective_shared_len) {
            const RtlExpr* ks = ExtractStage0SingleSet(succ_steps[alu_k].pn->pattern);
            if (ks == nullptr || ks->SetDest().op != RtlOp::kMem) break;
            ++alu_k;
          }
          if (alu_k == 0 || alu_k + 1 != effective_shared_len) return false;
          const RtlExpr* alu_set = ExtractStage0SingleSet(succ_steps[alu_k].pn->pattern);
          if (alu_set == nullptr || !alu_set->SetDest().IsHardReg() ||
              alu_set->SetSrc().op == RtlOp::kMem) {
            return false;
          }
        }
      }
    }
    return true;
  }
};

void TrySynthesizeStage0CrossBlockMemRegEquiv(const Stage0MemEquivContext& ctx, size_t s_def,
                                              size_t effective_init_s, RegMask effective_init_m,
                                              int r, RegMask reg_m, const RtlExpr& dst,
                                              const RtlExpr& src, bool def_in_stolen_slot) {
  const auto& steps = ctx.blk_bp->steps;
  const auto& esums = ctx.all_esums[ctx.b];
  const size_t ns = steps.size();
  const size_t nb = ctx.cfg.rpo_blocks.size();
  const RtlPatternAndNotes& def_pn = *steps[s_def].pn;

  // Case 1a: `r` dies in `cfg.sideband.epilogue_delay_pattern` at exit of `b`.
  if (ctx.cfg.rpo_blocks[ctx.b].successors.empty() && ctx.df.can_exit[ctx.b] &&
      ctx.df.uses_epilogue_delay_at_exit[ctx.b] &&
      ctx.cfg.sideband.epilogue_delay_pattern.has_value() &&
      (ctx.df.epilogue_delay.uses & reg_m) != 0 &&
      ((ctx.df.live_at_exit & ~ctx.df.epilogue_delay.defs) & reg_m) == 0) {
    auto ep_pn = ParsePatternAndNotes(*ctx.cfg.sideband.epilogue_delay_pattern);
    if (ep_pn.ok()) {
      const RtlExpr* ep_set = ExtractStage0SingleSet(ep_pn->pattern);
      const bool ep_kills_r =
          (ctx.df.epilogue_delay.defs & reg_m) == 0 ||
          (ep_set != nullptr && ep_set->SetDest().IsHardReg() &&
           ep_set->SetDest().flags.integrated && ep_set->SetDest().RegNo() == r &&
           HasStage0OnlyUnpinnedReadsOfMask(ep_pn->pattern, ctx.df, r, dst.mode, reg_m));
      if (ep_kills_r) {
        if (effective_init_s == s_def && src.op == RtlOp::kMem && src.mode == dst.mode &&
            ctx.ValidateEquivMem(s_def, ns, reg_m, src)) {
          ctx.PrependRegEquiv(s_def, src);
        }
        const RtlExpr& init_src =
            ExtractStage0SingleSet(steps[effective_init_s].pn->pattern)->SetSrc();
        if (IsStage0CompatibleEquivStore(ep_set, r, dst, init_src) &&
            ctx.ValidateEquivMem(effective_init_s, ns, effective_init_m, ep_set->SetDest()) &&
            (effective_init_s + 1 >= ns ||
             !ctx.MemrefUsedBetween(ep_set->SetDest(), effective_init_s, ns - 1)) &&
            !ctx.ExprReadsMemref(ep_set->SetDest(), ep_pn->pattern)) {
          ctx.PrependRegEquiv(
              effective_init_s,
              UneliminateStage0MemForNoteIfNeeded(ep_set->SetDest(),
                                                  steps[effective_init_s].pn->pattern, ctx.layout));
        }
        return;
      }
    }
  }

  // Case 1b: `do_cross_jump` merged store or `fill_eager_delay_slots` split ft.
  if (ctx.cfg.rpo_blocks[ctx.b].successors.size() == 1) {
    const size_t succ_b = ctx.cfg.rpo_blocks[ctx.b].successors[0];
    bool def_can_sink_to_block_end = true;
    for (size_t k = s_def + 1; k < ns; ++k) {
      if (esums[k].is_call || (esums[k].defs & esums[s_def].uses) != 0) {
        def_can_sink_to_block_end = false;
        break;
      }
    }
    const bool is_eager_split_ft =
        def_can_sink_to_block_end && succ_b == ctx.b + 1 && succ_b < nb &&
        ctx.block_preds[succ_b].size() >= 2 &&
        !IsAnyControlTransferPattern(steps.back().pn->pattern) &&
        std::any_of(ctx.block_preds[succ_b].begin(), ctx.block_preds[succ_b].end(), [&](size_t pb) {
          const size_t pns = ctx.all_bp[pb].steps.size();
          return pb != ctx.b && pns >= 2 && ctx.all_bp[pb].steps[pns - 2].in_slot &&
                 ctx.IsStolenSlotIn(pb, pns - 2) &&
                 ctx.all_bp[pb].steps[pns - 2].pn->pattern == def_pn.pattern;
        });
    const bool is_cross_jump_join = succ_b > ctx.b && ctx.IsCrossJumpJoinPredSet(succ_b, reg_m);
    if (is_eager_split_ft || is_cross_jump_join) {
      size_t j_dead = 0;
      bool j_bad = false;
      ctx.FindUniqueDeathInBlock(succ_b, 0, r, reg_m, &j_dead, &j_bad);
      const size_t j_ns = ctx.all_bp[succ_b].steps.size();
      if (!j_bad && j_dead < j_ns) {
        const RtlExpr* j_set = ExtractStage0SingleSet(ctx.all_bp[succ_b].steps[j_dead].pn->pattern);
        const RtlExpr& init_src =
            ExtractStage0SingleSet(steps[effective_init_s].pn->pattern)->SetSrc();
        if (IsStage0CompatibleEquivStore(j_set, r, dst, init_src) &&
            (is_eager_split_ft || ctx.CanJoinStoreBeCrossJumpedIntoPreds(
                                      succ_b, j_dead, r, dst, reg_m, j_set->SetDest())) &&
            ctx.ValidateEquivMem(effective_init_s, ns, effective_init_m, j_set->SetDest()) &&
            ctx.ValidateEquivMemInBlock(succ_b, 0, j_dead, effective_init_m, j_set->SetDest(),
                                        /*allow_single_step_at_start=*/true) &&
            (effective_init_s + 1 >= ns ||
             !ctx.MemrefUsedBetween(j_set->SetDest(), effective_init_s, ns - 1)) &&
            !ctx.MemrefUsedInBlockRange(succ_b, j_set->SetDest(), 0, j_dead)) {
          ctx.PrependRegEquiv(
              effective_init_s,
              UneliminateStage0MemForNoteIfNeeded(j_set->SetDest(),
                                                  steps[effective_init_s].pn->pattern, ctx.layout));
          return;
        }
      }
    }
  }

  // Case 1c: Multi-block `B0` `assign_parms` incoming caller stack-parameter load
  // (`function.c:3817-3833`).
  if (ctx.b == 0 && effective_init_s == s_def && !ctx.IsSpillOrCsMem(src) &&
      IsMultiBlockIncomingParamLoadEquivCandidate(ctx.cfg, ctx.df, ctx.layout, esums, s_def, ns, r,
                                                  reg_m, dst, src)) {
    ctx.PrependRegEquiv(s_def, src);
  }

  // Case 1d: `relax_delay_slots`-shared branch delay slot.
  if (effective_init_s == s_def && steps[s_def].in_slot && !def_in_stolen_slot && s_def + 1 < ns &&
      steps[s_def + 1].insn_idx == steps[s_def].insn_idx && !esums[s_def + 1].is_call &&
      ctx.cfg.rpo_blocks[ctx.b].successors.size() == 2) {
    const auto& b_succs = ctx.cfg.rpo_blocks[ctx.b].successors;
    const bool has_ft =
        ctx.b + 1 < nb && std::find(b_succs.begin(), b_succs.end(), ctx.b + 1) != b_succs.end();
    const size_t target_b = has_ft ? ((b_succs[0] == ctx.b + 1) ? b_succs[1] : b_succs[0]) : nb;
    if (has_ft && target_b < nb && target_b != ctx.b && target_b != ctx.b + 1 &&
        (ctx.df.live_in[target_b] & reg_m) == reg_m) {
      std::vector<size_t> chain_blocks;
      size_t cur_b = ctx.b + 1;
      bool chain_ok = true;
      while (cur_b < nb && cur_b != target_b && (ctx.df.live_in[cur_b] & reg_m) == reg_m) {
        const auto& cs = ctx.cfg.rpo_blocks[cur_b].successors;
        if (cs.size() != 2 || cur_b + 1 >= nb ||
            std::find(cs.begin(), cs.end(), target_b) == cs.end() ||
            std::find(cs.begin(), cs.end(), cur_b + 1) == cs.end()) {
          chain_ok = false;
          break;
        }
        for (size_t q = 0; q < ctx.all_esums[cur_b].size(); ++q) {
          if (((ctx.all_esums[cur_b][q].uses | ctx.all_esums[cur_b][q].defs) & reg_m) != 0 ||
              ctx.all_esums[cur_b][q].is_call) {
            chain_ok = false;
            break;
          }
        }
        if (!chain_ok) break;
        chain_blocks.push_back(cur_b);
        ++cur_b;
      }
      if (chain_ok && !chain_blocks.empty() && cur_b < nb && cur_b != target_b &&
          (ctx.df.live_in[cur_b] & reg_m) == 0) {
        size_t t_dead = 0;
        bool t_bad = false;
        ctx.FindUniqueDeathInBlock(target_b, 0, r, reg_m, &t_dead, &t_bad);
        if (!t_bad && t_dead < ctx.all_bp[target_b].steps.size()) {
          auto chain_validates = [&](const RtlExpr& memref, bool disallow_reads) {
            for (size_t cb : chain_blocks) {
              const size_t cns = ctx.all_bp[cb].steps.size();
              if (!ctx.ValidateEquivMemInBlock(cb, 0, cns, reg_m, memref,
                                               /*allow_single_step_at_start=*/true)) {
                return false;
              }
              if (disallow_reads && cns > 0 && ctx.MemrefUsedInBlockRange(cb, memref, 0, cns - 1)) {
                return false;
              }
            }
            return true;
          };
          if (src.op == RtlOp::kMem && src.mode == dst.mode &&
              ctx.ValidateEquivMemInBlock(ctx.b, s_def, s_def + 1, reg_m, src,
                                          /*allow_single_step_at_start=*/true) &&
              chain_validates(src, /*disallow_reads=*/false) &&
              ctx.ValidateEquivMemInBlock(target_b, 0, t_dead, reg_m, src,
                                          /*allow_single_step_at_start=*/true)) {
            ctx.PrependRegEquiv(s_def, src);
          }
          const RtlExpr* t_set =
              ExtractStage0SingleSet(ctx.all_bp[target_b].steps[t_dead].pn->pattern);
          if (IsStage0CompatibleEquivStore(t_set, r, dst, src) &&
              ctx.ValidateEquivMemInBlock(ctx.b, s_def, s_def + 1, reg_m, t_set->SetDest(),
                                          /*allow_single_step_at_start=*/true) &&
              chain_validates(t_set->SetDest(), /*disallow_reads=*/true) &&
              ctx.ValidateEquivMemInBlock(target_b, 0, t_dead, reg_m, t_set->SetDest(),
                                          /*allow_single_step_at_start=*/true) &&
              !ctx.MemrefUsedInBlockRange(target_b, t_set->SetDest(), 0, t_dead)) {
            ctx.PrependRegEquiv(s_def, UneliminateStage0MemForNoteIfNeeded(
                                           t_set->SetDest(), def_pn.pattern, ctx.layout));
          }
        }
      }
    }
  }
}

bool TrySynthesizeStage0DelaySlotMemRegEquiv(const Stage0MemEquivContext& ctx, size_t s_def, int r,
                                             RegMask reg_m, const RtlExpr& dst, const RtlExpr& src,
                                             bool def_in_stolen_slot) {
  const auto& steps = ctx.blk_bp->steps;
  const auto& esums = ctx.all_esums[ctx.b];
  const size_t ns = steps.size();
  const size_t nb = ctx.cfg.rpo_blocks.size();
  const RtlPatternAndNotes& def_pn = *steps[s_def].pn;

  if (def_in_stolen_slot) {
    size_t target_b = nb;
    const auto& succs = ctx.cfg.rpo_blocks[ctx.b].successors;
    if (succs.size() == 1) {
      target_b = succs[0];
    } else if (succs.size() == 2) {
      target_b = (succs[0] == ctx.b + 1) ? succs[1] : succs[0];
    }
    if (target_b >= nb || target_b == ctx.b || (ctx.df.live_in[target_b] & reg_m) != reg_m) {
      return true;
    }
    size_t t_dead = 0;
    bool t_bad = false;
    ctx.FindUniqueDeathInBlock(target_b, 0, r, reg_m, &t_dead, &t_bad);
    if (!t_bad && t_dead < ctx.all_bp[target_b].steps.size()) {
      if (src.op == RtlOp::kMem && src.mode == dst.mode &&
          ctx.ValidateEquivMemInBlock(ctx.b, s_def, s_def + 1, reg_m, src,
                                      /*allow_single_step_at_start=*/true) &&
          ctx.ValidateEquivMemInBlock(target_b, 0, t_dead, reg_m, src,
                                      /*allow_single_step_at_start=*/true)) {
        ctx.PrependRegEquiv(s_def, src);
      }
      const RtlExpr* t_set = ExtractStage0SingleSet(ctx.all_bp[target_b].steps[t_dead].pn->pattern);
      if (IsStage0CompatibleEquivStore(t_set, r, dst, src) &&
          ctx.ValidateEquivMemInBlock(ctx.b, s_def, s_def + 1, reg_m, t_set->SetDest(),
                                      /*allow_single_step_at_start=*/true) &&
          ctx.ValidateEquivMemInBlock(target_b, 0, t_dead, reg_m, t_set->SetDest(),
                                      /*allow_single_step_at_start=*/true) &&
          !ctx.MemrefUsedInBlockRange(target_b, t_set->SetDest(), 0, t_dead)) {
        ctx.PrependRegEquiv(s_def, UneliminateStage0MemForNoteIfNeeded(t_set->SetDest(),
                                                                       def_pn.pattern, ctx.layout));
      }
    }
    return true;
  }

  if (steps[s_def].in_slot && s_def + 1 < ns &&
      steps[s_def + 1].insn_idx == steps[s_def].insn_idx && !esums[s_def + 1].is_call &&
      ctx.cfg.rpo_blocks[ctx.b].successors.size() == 2) {
    const auto& succs = ctx.cfg.rpo_blocks[ctx.b].successors;
    const bool has_ft =
        ctx.b + 1 < nb && std::find(succs.begin(), succs.end(), ctx.b + 1) != succs.end();
    const size_t target_b = has_ft ? ((succs[0] == ctx.b + 1) ? succs[1] : succs[0]) : nb;
    if (has_ft && target_b < nb && target_b != ctx.b + 1 &&
        (ctx.df.live_in[target_b] & reg_m) == 0 && (ctx.df.live_in[ctx.b + 1] & reg_m) == reg_m) {
      const size_t ft_b = ctx.b + 1;
      if (ctx.block_preds[ft_b].size() == 1 && ctx.block_preds[ft_b][0] == ctx.b) {
        if (IsStage0FirstFtStepReadsMask(ctx.all_bp[ft_b], ctx.all_esums[ft_b], reg_m)) {
          size_t ft_dead = 0;
          bool ft_bad = false;
          ctx.FindUniqueDeathInBlock(ft_b, 0, r, reg_m, &ft_dead, &ft_bad);
          if (!ft_bad && ft_dead < ctx.all_bp[ft_b].steps.size()) {
            if (src.op == RtlOp::kMem && src.mode == dst.mode &&
                ctx.ValidateEquivMemInBlock(ctx.b, s_def, s_def + 1, reg_m, src,
                                            /*allow_single_step_at_start=*/true) &&
                ctx.ValidateEquivMemInBlock(ft_b, 0, ft_dead, reg_m, src,
                                            /*allow_single_step_at_start=*/true)) {
              ctx.PrependRegEquiv(s_def, src);
            }
            const RtlExpr* ft_set =
                ExtractStage0SingleSet(ctx.all_bp[ft_b].steps[ft_dead].pn->pattern);
            if (IsStage0CompatibleEquivStore(ft_set, r, dst, src) &&
                ctx.ValidateEquivMemInBlock(ctx.b, s_def, s_def + 1, reg_m, ft_set->SetDest(),
                                            /*allow_single_step_at_start=*/true) &&
                ctx.ValidateEquivMemInBlock(ft_b, 0, ft_dead, reg_m, ft_set->SetDest(),
                                            /*allow_single_step_at_start=*/true) &&
                !ctx.MemrefUsedInBlockRange(ft_b, ft_set->SetDest(), 0, ft_dead)) {
              ctx.PrependRegEquiv(s_def, UneliminateStage0MemForNoteIfNeeded(
                                             ft_set->SetDest(), def_pn.pattern, ctx.layout));
            }
          }
          return true;
        }
        if (ctx.cfg.rpo_blocks[ft_b].successors.size() == 1 &&
            ctx.cfg.rpo_blocks[ft_b].addr_vec_targets.empty()) {
          const size_t succ_b = ctx.cfg.rpo_blocks[ft_b].successors[0];
          const size_t ft_ns = ctx.all_bp[ft_b].steps.size();
          size_t ft_dead = 0;
          bool ft_bad = false;
          ctx.FindUniqueDeathInBlock(ft_b, 0, r, reg_m, &ft_dead, &ft_bad);
          if (!ft_bad && ft_dead == ft_ns && succ_b == ft_b + 1 &&
              ctx.IsCrossJumpJoinPredSet(succ_b, reg_m)) {
            size_t j_dead = 0;
            bool j_bad = false;
            ctx.FindUniqueDeathInBlock(succ_b, 0, r, reg_m, &j_dead, &j_bad);
            if (!j_bad && j_dead == 0 && j_dead < ctx.all_bp[succ_b].steps.size()) {
              const RtlExpr* j_set =
                  ExtractStage0SingleSet(ctx.all_bp[succ_b].steps[j_dead].pn->pattern);
              if (IsStage0CompatibleEquivStore(j_set, r, dst, src) &&
                  ctx.CanJoinStoreBeCrossJumpedIntoPreds(succ_b, j_dead, r, dst, reg_m,
                                                         j_set->SetDest(), /*skip_pred=*/ft_b) &&
                  ctx.ValidateEquivMemInBlock(ctx.b, s_def, s_def + 1, reg_m, j_set->SetDest(),
                                              /*allow_single_step_at_start=*/true) &&
                  ctx.ValidateEquivMemInBlock(ft_b, 0, ft_ns, reg_m, j_set->SetDest(),
                                              /*allow_single_step_at_start=*/true) &&
                  (ft_ns == 0 ||
                   !ctx.MemrefUsedInBlockRange(ft_b, j_set->SetDest(), 0, ft_ns - 1)) &&
                  !ctx.MemrefUsedInBlockRange(succ_b, j_set->SetDest(), 0, j_dead)) {
                ctx.PrependRegEquiv(s_def, UneliminateStage0MemForNoteIfNeeded(
                                               j_set->SetDest(), def_pn.pattern, ctx.layout));
                return true;
              }
            }
          }
        }
      } else if (ctx.IsCrossJumpJoinPredSet(ft_b, reg_m)) {
        size_t j_dead = 0;
        bool j_bad = false;
        ctx.FindUniqueDeathInBlock(ft_b, 0, r, reg_m, &j_dead, &j_bad);
        if (!j_bad && j_dead == 0 && j_dead < ctx.all_bp[ft_b].steps.size()) {
          const RtlExpr* j_set = ExtractStage0SingleSet(ctx.all_bp[ft_b].steps[j_dead].pn->pattern);
          if (IsStage0CompatibleEquivStore(j_set, r, dst, src) &&
              ctx.CanJoinStoreBeCrossJumpedIntoPreds(ft_b, j_dead, r, dst, reg_m,
                                                     j_set->SetDest()) &&
              ctx.ValidateEquivMemInBlock(ctx.b, s_def, s_def + 1, reg_m, j_set->SetDest(),
                                          /*allow_single_step_at_start=*/true) &&
              !ctx.MemrefUsedInBlockRange(ft_b, j_set->SetDest(), 0, j_dead)) {
            ctx.PrependRegEquiv(s_def, UneliminateStage0MemForNoteIfNeeded(
                                           j_set->SetDest(), def_pn.pattern, ctx.layout));
            return true;
          }
        }
      }
    }
  }
  return false;
}

}  // namespace

Stage0MemEquivLayout ComputeStage0MemEquivLayout(
    const RtlControlFlowGraph& cfg, const HardRegDataflowResult& df,
    const ParsedCompilerFlags& flags, const std::vector<Stage0BlockParsed>& bp, bool found_b0_sp,
    size_t b0_sp_step, const absl::btree_set<size_t>& prologue_save_steps,
    const absl::btree_set<int64_t>& caller_save_offsets,
    const absl::btree_set<int64_t>& proven_spill_offsets) {
  Stage0MemEquivLayout layout;
  layout.frame_pointer_needed = cfg.sideband.frame_pointer_needed;
  layout.elim_to_reg = layout.frame_pointer_needed ? 30 : 29;
  layout.float_store = flags.flag_float_store;
  int64_t local_top = 0;
  if (found_b0_sp && !bp.empty() && b0_sp_step < bp[0].steps.size()) {
    const RtlExpr& sp_pat = bp[0].steps[b0_sp_step].pn->pattern;
    if (sp_pat.IsSet() && sp_pat.SetSrc().op == RtlOp::kPlus &&
        sp_pat.SetSrc().children.size() == 2 && sp_pat.SetSrc().children[1].IsConstInt() &&
        sp_pat.SetSrc().children[1].int_val < 0) {
      layout.post_reload_tsize = -sp_pat.SetSrc().children[1].int_val;
    } else if (sp_pat.IsSet() && sp_pat.SetSrc().op == RtlOp::kMinus &&
               sp_pat.SetSrc().children.size() == 2 && sp_pat.SetSrc().children[1].IsConstInt() &&
               sp_pat.SetSrc().children[1].int_val > 0) {
      layout.post_reload_tsize = sp_pat.SetSrc().children[1].int_val;
    }
    local_top = layout.post_reload_tsize;
    for (size_t s : prologue_save_steps) {
      if (s < bp[0].steps.size()) {
        const RtlExpr& p = bp[0].steps[s].pn->pattern;
        int64_t off = 0;
        int sz = 0;
        if (p.IsSet() &&
            (ExtractStage0ElimBaseMemOffset(p.SetDest(), 29, &off, &sz) ||
             ExtractStage0ElimBaseMemOffset(p.SetDest(), 30, &off, &sz)) &&
            off >= 0 && off < local_top) {
          local_top = off;
        }
      }
    }
    layout.starting_frame_offset =
        InferStage0EffectiveOutgoingArgsSize(cfg, df, bp, found_b0_sp, local_top);
    local_top = std::max(local_top, layout.starting_frame_offset);
  } else {
    layout.starting_frame_offset = InferStage0EffectiveOutgoingArgsSize(
        cfg, df, bp, found_b0_sp, cfg.sideband.outgoing_args_size + cfg.sideband.frame_size_bytes);
    const int64_t units_per_word = df.gp64 ? 8 : 4;
    const int64_t units_per_fpreg = df.fp64 ? 8 : 4;
    const int64_t var_size =
        (std::max<int64_t>(0, cfg.sideband.frame_size_bytes) + 7) & ~int64_t{7};
    bool calls_alloca = layout.frame_pointer_needed && flags.flag_omit_frame_pointer;
    std::array<bool, kMipsFirstPseudoRegister> ever_live{};
    for (int gpr : cfg.sideband.saved_gpr_regnos) {
      if (gpr >= 0 && gpr < 32) ever_live[gpr] = true;
    }
    for (int fpr : cfg.sideband.saved_fpr_regnos) {
      if (fpr >= 32 && fpr < 64) ever_live[fpr] = true;
    }
    auto inspect_pat = [&](const RtlExpr& pat) {
      if (Stage0ExprHasCallOp(pat)) ever_live[31] = true;
      auto mark_elem = [&](const RtlExpr& elem) {
        if ((elem.op == RtlOp::kSet || elem.op == RtlOp::kClobber) && !elem.children.empty()) {
          const RtlExpr* dst = &elem.children[0];
          while (dst->op == RtlOp::kSubreg && !dst->children.empty()) dst = &dst->children[0];
          if (dst->IsHardReg() && !dst->IsArgPointerReg()) {
            const int hr = dst->RegNo();
            const int nw = MipsHardRegNregs(hr, dst->mode, df.gp64, df.fp64);
            for (int k = 0; k < nw && hr + k < kMipsFirstPseudoRegister; ++k) {
              ever_live[hr + k] = true;
            }
          }
        }
      };
      if (pat.op == RtlOp::kParallel) {
        for (const RtlExpr& elem : pat.children) mark_elem(elem);
      } else {
        mark_elem(pat);
      }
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
    int64_t args_size = (std::max<int64_t>(0, layout.starting_frame_offset) + 7) & ~int64_t{7};
    if (args_size == 0 && calls_alloca) args_size = 4 * units_per_word;
    int64_t gp_reg_size = 0;
    for (int r = 0; r < 32; ++r) {
      const bool callee_saved_gpr = (r >= 16 && r <= 23) || r == 30;
      const bool must_save = (ever_live[r] && callee_saved_gpr) ||
                             (r == 30 && layout.frame_pointer_needed) || (r == 31 && ever_live[31]);
      if (must_save) gp_reg_size += units_per_word;
    }
    const int fp_inc = (df.fp64 || flags.flag_single_float) ? 1 : 2;
    int64_t fp_reg_size = 0;
    for (int r = 32; r < 64; r += fp_inc) {
      if (r >= 52 && ever_live[r]) fp_reg_size += int64_t{fp_inc} * units_per_fpreg;
    }
    const int64_t gp_reg_rounded = (gp_reg_size + 7) & ~int64_t{7};
    const int64_t fp_reg_rounded = (fp_reg_size + 7) & ~int64_t{7};
    local_top = var_size + args_size;
    layout.post_reload_tsize = local_top + gp_reg_rounded + fp_reg_rounded;
  }
  for (int64_t cs_off : caller_save_offsets) {
    if (cs_off >= layout.starting_frame_offset && cs_off < local_top) {
      local_top = (cs_off / 8) * 8;
    }
  }
  for (int64_t sp_off : proven_spill_offsets) {
    if (sp_off >= layout.starting_frame_offset && sp_off < local_top) {
      local_top = std::min(local_top, layout.post_reload_tsize);
    }
  }

  const int num_slots = (local_top > layout.starting_frame_offset)
                            ? static_cast<int>((local_top - layout.starting_frame_offset) / 8)
                            : 0;
  struct SlotInfo {
    bool invalidated = false;
    bool has_access = false;
    bool has_store = false;
    bool has_load = false;
    RtlMachineMode mode = RtlMachineMode::kNone;
    int64_t exact_offset = 0;
  };
  std::vector<SlotInfo> slots(num_slots);
  int min_escaped_slot = num_slots;

  for (size_t b = 0; b < bp.size(); ++b) {
    for (size_t s = 0; s < bp[b].steps.size(); ++s) {
      if (b == 0 && ((found_b0_sp && s == b0_sp_step) || prologue_save_steps.contains(s))) continue;
      const RtlExpr& root = bp[b].steps[s].pn->pattern;
      if (root.IsSet() && root.SetDest().op == RtlOp::kReg && !root.SetDest().IsArgPointerReg() &&
          (root.SetDest().RegNo() == 29 ||
           (layout.frame_pointer_needed && root.SetDest().RegNo() == 30))) {
        continue;
      }
      auto walk = [&](const auto& self, const RtlExpr& expr, bool in_mem_addr,
                      bool is_set_dest) -> void {
        if (expr.op == RtlOp::kSet && expr.children.size() == 2) {
          self(self, expr.children[0], false, true);
          self(self, expr.children[1], false, false);
          return;
        }
        if (expr.op == RtlOp::kMem && expr.children.size() == 1) {
          int64_t off = 0;
          int sz = 0;
          if (ExtractStage0ElimBaseMemOffset(expr, layout.elim_to_reg, &off, &sz)) {
            if (off >= layout.post_reload_tsize) {
              if (is_set_dest || expr.flags.volatil) {
                layout.written_incoming_offsets.insert(off);
              } else {
                ++layout.incoming_load_counts[off];
              }
            } else if (num_slots > 0 && off >= layout.starting_frame_offset && off < local_top) {
              const int64_t rel_lo = off - layout.starting_frame_offset;
              const int64_t rel_hi = rel_lo + sz;
              const int first_s = static_cast<int>(rel_lo / 8);
              const int last_s =
                  static_cast<int>(std::min<int64_t>(num_slots - 1, (rel_hi - 1) / 8));
              const bool is_fp_mode =
                  expr.mode == RtlMachineMode::kSf || expr.mode == RtlMachineMode::kDf;
              if (expr.flags.volatil || expr.flags.in_struct || expr.mode == RtlMachineMode::kBlk ||
                  sz > 8 || first_s != last_s || (layout.float_store && is_fp_mode)) {
                for (int k = std::max(0, first_s); k <= last_s; ++k) slots[k].invalidated = true;
                return;
              }
              const int64_t slot_base = layout.starting_frame_offset + 8 * int64_t{first_s};
              if (off != slot_base + (8 - sz) || proven_spill_offsets.contains(off)) {
                if (!proven_spill_offsets.contains(off)) slots[first_s].invalidated = true;
                slots[first_s].has_access = true;
                return;
              }
              SlotInfo& info = slots[first_s];
              if (!info.has_access) {
                info.has_access = true;
                info.mode = expr.mode;
                info.exact_offset = off;
              } else if (info.mode != expr.mode || info.exact_offset != off) {
                info.invalidated = true;
              }
              if (is_set_dest) {
                info.has_store = true;
              } else {
                info.has_load = true;
              }
              return;
            }
          }
          self(self, expr.children[0], true, false);
          return;
        }
        if (!in_mem_addr && expr.op == RtlOp::kPlus && expr.children.size() == 2 &&
            expr.children[0].op == RtlOp::kReg && !expr.children[0].IsArgPointerReg() &&
            expr.children[0].RegNo() == layout.elim_to_reg &&
            expr.children[1].op == RtlOp::kConstInt) {
          const int64_t aoff = expr.children[1].int_val;
          if (aoff >= layout.post_reload_tsize) {
            layout.written_incoming_offsets.insert(aoff);
          } else if (num_slots > 0 && aoff >= layout.starting_frame_offset && aoff < local_top) {
            const int si = static_cast<int>((aoff - layout.starting_frame_offset) / 8);
            if (si >= 0 && si < num_slots) {
              slots[si].invalidated = true;
              min_escaped_slot = std::min(min_escaped_slot, si);
            }
          }
          return;
        }
        for (const RtlExpr& ch : expr.children) self(self, ch, in_mem_addr, false);
      };
      walk(walk, root, false, false);
    }
  }

  for (int si = min_escaped_slot; si < num_slots; ++si) {
    if (slots[si].has_store && !slots[si].has_load) slots[si].invalidated = true;
  }
  int non_inv_begin = num_slots;
  while (non_inv_begin > 0 && !slots[non_inv_begin - 1].invalidated) --non_inv_begin;
  int first_spill_slot = non_inv_begin;
  if (non_inv_begin > 0) {
    while (first_spill_slot < num_slots && !slots[first_spill_slot].has_access) ++first_spill_slot;
  }
  layout.min_spill_base = layout.starting_frame_offset + 8 * int64_t{first_spill_slot};
  return layout;
}

void SynthesizeStage0MemRegEquivNotesForBlock(
    const RtlControlFlowGraph& cfg, const HardRegDataflowResult& df,
    const ParsedCompilerFlags& flags, const MachineModel& mm, const Stage0MemEquivLayout& layout,
    size_t b, bool found_b0_sp, size_t b0_sp_step,
    const absl::btree_set<size_t>& prologue_save_steps,
    const absl::btree_set<int64_t>& caller_save_offsets,
    const absl::btree_set<int64_t>& proven_spill_offsets,
    const std::vector<Stage0BlockParsed>& all_bp,
    const std::vector<std::vector<HardRegElemSummary>>& all_esums,
    const std::vector<std::vector<HardRegMask>>& all_live_after,
    const std::vector<std::vector<size_t>>& block_preds, Stage0BlockParsed* blk_bp) {
  const auto& esums = all_esums[b];
  const auto& live_after_step = all_live_after[b];
  auto& steps = blk_bp->steps;
  const size_t ns = steps.size();
  if (ns == 0) return;

  std::vector<RegMask> live_before_step(ns, 0);
  for (size_t s = 0; s < ns; ++s) {
    live_before_step[s] = (live_after_step[s] & ~esums[s].defs) | esums[s].uses;
  }
  const Stage0MemEquivContext ctx{
      .cfg = cfg,
      .df = df,
      .flags = flags,
      .mm = mm,
      .layout = layout,
      .b = b,
      .found_b0_sp = found_b0_sp,
      .b0_sp_step = b0_sp_step,
      .prologue_save_steps = prologue_save_steps,
      .caller_save_offsets = caller_save_offsets,
      .proven_spill_offsets = proven_spill_offsets,
      .all_bp = all_bp,
      .all_esums = all_esums,
      .all_live_after = all_live_after,
      .block_preds = block_preds,
      .blk_bp = blk_bp,
      .fixed_addr_mask = (RegMask{1} << 28) | (RegMask{1} << 29) |
                         (layout.frame_pointer_needed ? (RegMask{1} << 30) : RegMask{0}),
  };

  for (size_t s_def = 0; s_def < ns; ++s_def) {
    if (ctx.IsPrologueStep(s_def) || esums[s_def].is_call) continue;
    const bool def_in_stolen_slot = ctx.IsStolenSlotIn(b, s_def);
    const RtlPatternAndNotes& def_pn = *steps[s_def].pn;
    const RtlExpr* def_set = ExtractStage0SingleSet(def_pn.pattern);
    if (def_set == nullptr || !def_set->SetDest().IsReg() || def_set->SetDest().IsArgPointerReg() ||
        def_set->SetDest().flags.integrated || def_set->SetDest().flags.frame_related) {
      continue;
    }
    const RtlExpr& dst = def_set->SetDest();
    const RtlExpr& src = def_set->SetSrc();
    const int r = dst.RegNo();
    const bool allocatable_r =
        (r >= 2 && r <= 25) || (r == 30 && !layout.frame_pointer_needed) || (r >= 32 && r <= 63);
    if (!allocatable_r) continue;
    const RegMask reg_m = HardRegBitMask(r, dst.mode, df.gp64, df.fp64);
    if ((live_after_step[s_def] & reg_m) != reg_m) continue;
    if ((live_before_step[s_def] & reg_m) != 0 && (esums[s_def].uses & reg_m) != 0 &&
        !ctx.StepHasExplicitRmwDead(s_def, r, reg_m)) {
      continue;
    }
    bool already_has_equiv = false;
    for (const RtlRegNote& n : def_pn.reg_notes) {
      if (n.kind == RtlMachineMode::kRegEquiv || n.kind == RtlMachineMode::kRegEqual ||
          n.kind == RtlMachineMode::kRegLibcall || n.kind == RtlMachineMode::kRegRetval) {
        already_has_equiv = true;
        break;
      }
    }
    if (already_has_equiv) continue;

    if (TrySynthesizeStage0DelaySlotMemRegEquiv(ctx, s_def, r, reg_m, dst, src,
                                                def_in_stolen_slot)) {
      continue;
    }

    size_t effective_init_s = s_def;
    RegMask effective_init_m = reg_m;
    if (src.IsReg() && !src.IsArgPointerReg() && src.mode == dst.mode &&
        src.RegNo() < kMipsFirstPseudoRegister && !steps[s_def].in_slot) {
      const int r_src = src.RegNo();
      const RegMask src_m = HardRegBitMask(r_src, src.mode, df.gp64, df.fp64);
      if ((live_after_step[s_def] & src_m) == 0 &&
          !HasRegNote(def_pn.reg_notes, RtlMachineMode::kRegDead, r_src)) {
        size_t prod_s = ns;
        for (size_t prev = s_def; prev > 0; --prev) {
          const size_t pi = prev - 1;
          if ((esums[pi].defs & src_m) != 0) {
            prod_s = pi;
            break;
          }
          if ((esums[pi].uses & src_m) != 0 || esums[pi].is_call ||
              IsAnyControlTransferPattern(steps[pi].pn->pattern)) {
            break;
          }
        }
        if (prod_s < ns && !esums[prod_s].is_call) {
          const RtlExpr* pset = ExtractStage0SingleSet(steps[prod_s].pn->pattern);
          if (pset != nullptr && pset->SetDest().IsReg() && pset->SetDest().RegNo() == r_src &&
              pset->SetDest().mode == dst.mode &&
              ((live_before_step[prod_s] & src_m) == 0 || (esums[prod_s].uses & src_m) == 0 ||
               ctx.StepHasExplicitRmwDead(prod_s, r_src, src_m))) {
            effective_init_s = prod_s;
            effective_init_m = src_m | reg_m;
          } else {
            continue;
          }
        } else {
          continue;
        }
      }
    }

    size_t s_dead = ns;
    bool killed_or_call_arg = false;
    const size_t scan_start =
        (steps[s_def].in_slot && s_def + 1 < ns &&
         steps[s_def + 1].insn_idx == steps[s_def].insn_idx && !esums[s_def + 1].is_call)
            ? (s_def + 2)
            : (s_def + 1);
    ctx.FindUniqueDeathInBlock(b, scan_start, r, reg_m, &s_dead, &killed_or_call_arg);
    if (killed_or_call_arg) continue;

    if (s_dead == ns) {
      TrySynthesizeStage0CrossBlockMemRegEquiv(ctx, s_def, effective_init_s, effective_init_m, r,
                                               reg_m, dst, src, def_in_stolen_slot);
      continue;
    }

    size_t validate_end_s = s_dead;
    const RtlExpr& dead_pat = steps[s_dead].pn->pattern;
    if (dead_pat.IsSet() && dead_pat.SetDest().IsReg() && !dead_pat.SetDest().IsArgPointerReg() &&
        dead_pat.SetSrc().IsReg() && !dead_pat.SetSrc().IsArgPointerReg() &&
        dead_pat.SetSrc().RegNo() == r && dead_pat.SetDest().mode == dst.mode &&
        dead_pat.SetDest().RegNo() < 64 && ((r < 32) != (dead_pat.SetDest().RegNo() < 32))) {
      const int r2 = dead_pat.SetDest().RegNo();
      const RegMask r2_m = HardRegBitMask(r2, dst.mode, df.gp64, df.fp64);
      size_t r2_dead = ns;
      for (size_t k = s_dead + 1; k < ns; ++k) {
        if (esums[k].is_call && (esums[k].uses & r2_m) != 0) break;
        if ((esums[k].uses & r2_m) != 0 && (live_after_step[k] & r2_m) == 0 &&
            (esums[k].defs & r2_m) == 0) {
          r2_dead = k;
          break;
        }
        if ((esums[k].defs & r2_m) != 0) break;
      }
      if (r2_dead < ns) validate_end_s = r2_dead;
    }

    // Single-block `B0` `assign_parms` incoming caller stack-parameter load
    // (`function.c:3817-3833` attaches `REG_EQUIV` at expansion time).
    bool added_incoming_param_equiv = false;
    if (b == 0 && effective_init_s == s_def && src.op == RtlOp::kMem && src.mode == dst.mode &&
        !ctx.IsSpillOrCsMem(src)) {
      int64_t ioff = 0;
      int isz = 0;
      if (ExtractStage0ElimBaseMemOffset(src, layout.elim_to_reg, &ioff, &isz) &&
          ioff >= layout.post_reload_tsize + 16 &&
          !layout.written_incoming_offsets.contains(ioff) &&
          layout.incoming_load_counts.contains(ioff) && layout.incoming_load_counts.at(ioff) == 1) {
        ctx.PrependRegEquiv(s_def, src);
        added_incoming_param_equiv = true;
      }
    }

    // Rule B (`local-alloc.c:1051-1055`).
    if (!added_incoming_param_equiv && effective_init_s == s_def && src.op == RtlOp::kMem &&
        src.mode == dst.mode && ctx.ValidateEquivMem(s_def, validate_end_s, reg_m, src)) {
      ctx.PrependRegEquiv(s_def, src);
    }

    // Rule A (`local-alloc.c:990-1000`).
    const RtlExpr* dead_set = ExtractStage0SingleSet(dead_pat);
    const RtlExpr& init_src = ExtractStage0SingleSet(steps[effective_init_s].pn->pattern)->SetSrc();
    if (IsStage0CompatibleEquivStore(dead_set, r, dst, init_src) &&
        ctx.ValidateEquivMem(effective_init_s, s_dead, effective_init_m, dead_set->SetDest()) &&
        !ctx.MemrefUsedBetween(dead_set->SetDest(), effective_init_s, s_dead)) {
      ctx.PrependRegEquiv(effective_init_s,
                          UneliminateStage0MemForNoteIfNeeded(
                              dead_set->SetDest(), steps[effective_init_s].pn->pattern, layout));
    } else if (steps[s_dead].in_slot && !ctx.IsStolenSlotIn(b, s_dead) && s_dead + 1 < ns &&
               steps[s_dead + 1].insn_idx == steps[s_dead].insn_idx && !esums[s_dead + 1].is_call &&
               (esums[s_dead].defs & reg_m) == 0) {
      for (size_t s_store = effective_init_s + 1; s_store < s_dead; ++s_store) {
        if (steps[s_store].in_slot) continue;
        const RtlExpr* st_set = ExtractStage0SingleSet(steps[s_store].pn->pattern);
        if (!IsStage0CompatibleEquivStore(st_set, r, dst, init_src) ||
            st_set->SetDest().children.empty()) {
          continue;
        }
        int64_t sym_off = 0;
        const RtlExpr& st_base = Stage0UnwrapMemBaseOffset(st_set->SetDest().children[0], &sym_off);
        const bool is_gp_lo_sum = st_set->SetDest().children[0].op == RtlOp::kLoSum;
        if (is_gp_lo_sum || !Stage0ConstantAddrBaseP(st_base)) continue;
        if (ctx.ValidateEquivMem(effective_init_s, s_store, effective_init_m, st_set->SetDest()) &&
            ctx.ValidateEquivMem(s_store + 1, s_dead, effective_init_m, st_set->SetDest()) &&
            !ctx.MemrefUsedBetween(st_set->SetDest(), effective_init_s, s_store) &&
            !ctx.MemrefUsedBetween(st_set->SetDest(), s_store, s_dead)) {
          ctx.PrependRegEquiv(effective_init_s,
                              UneliminateStage0MemForNoteIfNeeded(
                                  st_set->SetDest(), steps[effective_init_s].pn->pattern, layout));
          break;
        }
      }
    }
  }
}

}  // namespace stage0_internal

void SynthesizeStage0PostReloadMemRegEquivNotes(RtlControlFlowGraph* cfg,
                                                const HardRegDataflowResult& df,
                                                const CompilationProfile& profile) {
  if (cfg == nullptr || cfg->rpo_blocks.empty() || IsUnoptimizedProfile(&profile)) return;
  const ParsedCompilerFlags flags = ParseCompilationProfileFlags(profile);
  if (flags.opt_level <= 0) return;

  const size_t nb = cfg->rpo_blocks.size();
  std::vector<stage0_internal::Stage0BlockParsed> bp;
  stage0_internal::ParseStage0Blocks(*cfg, &bp);
  for (size_t b = 0; b < nb; ++b) {
    for (stage0_internal::Stage0StepRef& st : bp[b].steps) {
      auto& notes = st.pn->reg_notes;
      const size_t before = notes.size();
      notes.erase(std::remove_if(notes.begin(), notes.end(),
                                 [](const RtlRegNote& n) {
                                   return n.kind == RtlMachineMode::kRegEquiv &&
                                          n.datum.op == RtlOp::kMem;
                                 }),
                  notes.end());
      if (notes.size() != before) bp[b].dirty[st.insn_idx] = true;
    }
  }
  const PostReloadFrameSlotClassification frame_slots =
      stage0_internal::ClassifyStage0FrameSlots(*cfg, df, bp);
  const stage0_internal::Stage0MemEquivLayout layout = stage0_internal::ComputeStage0MemEquivLayout(
      *cfg, df, flags, bp, frame_slots.found_sp_dec, frame_slots.sp_dec_idx,
      frame_slots.prologue_save_indices, frame_slots.caller_save_offsets,
      frame_slots.proven_reload_spill_offsets);
  std::vector<std::vector<HardRegElemSummary>> all_esums(nb);
  std::vector<std::vector<HardRegMask>> all_live_after(nb);
  std::vector<std::vector<size_t>> block_preds(nb);
  for (size_t b = 0; b < nb; ++b) {
    stage0_internal::ComputeStage0BlockLiveAfterSteps(*cfg, df, b, bp[b], &all_esums[b],
                                                      &all_live_after[b]);
    stage0_internal::ForEachStage0CfgSucc(cfg->rpo_blocks[b], nb, [&](size_t succ) {
      if (std::find(block_preds[succ].begin(), block_preds[succ].end(), b) ==
          block_preds[succ].end()) {
        block_preds[succ].push_back(b);
      }
    });
  }
  const MachineModel mm = MachineModel::FromProfile(profile);
  for (size_t b = nb; b-- > 0;) {
    stage0_internal::SynthesizeStage0MemRegEquivNotesForBlock(
        *cfg, df, flags, mm, layout, b, frame_slots.found_sp_dec, frame_slots.sp_dec_idx,
        frame_slots.prologue_save_indices, frame_slots.caller_save_offsets,
        frame_slots.proven_reload_spill_offsets, bp, all_esums, all_live_after, block_preds,
        &bp[b]);
  }
  for (size_t b = 0; b < nb; ++b) {
    stage0_internal::FlushNormalizedStage0BlockInsns(b, bp[b], cfg);
  }
}

}  // namespace rom_nom_nom::lifter::sched_model
