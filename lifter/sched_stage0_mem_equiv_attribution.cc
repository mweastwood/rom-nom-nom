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

// Mirrors `reload1.c:2352, 2941-2970` (`alter_reg`, `eliminate_regs` `case SUBREG`):
// returns true iff `(sub_off, sub_sz)` is a valid narrower big-endian `SUBREG`
// access inside an 8-byte `alter_reg` spill slot `(wide_off, wide_sz)`.
bool IsValidStage0BigEndianSpillSubreg(int64_t wide_off, int wide_sz, int64_t sub_off, int sub_sz,
                                       bool gp64) {
  if (wide_sz <= 1 || wide_sz > 8 || sub_sz <= 0 || sub_sz >= wide_sz) return false;
  const int64_t unit = gp64 ? 8 : 4;
  const int64_t rel = sub_off - wide_off;
  if (rel < 0 || rel + sub_sz > wide_sz) return false;
  const int64_t word_size = std::min<int64_t>(unit, wide_sz);
  const int64_t expected_rem = word_size - std::min<int64_t>(unit, sub_sz);
  return (rel % unit) == expected_rem;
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
  // Mirrors `function.c:3644-3678, 3803-3835` (`assign_parms` `!did_conversion`)
  // and `local-alloc.c:1007` (`update_equiv_regs` skips multi-block pseudos):
  // subword (`QI`/`HI`) incoming stack parameters undergo conversion from word
  // `passed_mode` (`did_conversion = 1`), so a multi-block `QI`/`HI` parameter
  // pseudo never carries `REG_EQUIV (mem ...)`.
  if (src.op != RtlOp::kMem || src.mode != dst.mode || dst.mode == RtlMachineMode::kQi ||
      dst.mode == RtlMachineMode::kHi || (df.live_out[0] & reg_m) != reg_m) {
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
          layout.spilled_incoming_arg_offsets.contains(off) ||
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
    auto is_frame_spill_mem = [&](const RtlExpr& m) {
      int64_t off = 0;
      int sz = 0;
      if (!ExtractStage0ElimBaseMemOffset(m, layout.elim_to_reg, &off, &sz)) return false;
      return caller_save_offsets.contains(off) || proven_spill_offsets.contains(off) ||
             layout.spilled_incoming_arg_offsets.contains(off) ||
             (off >= layout.min_spill_base && off < layout.post_reload_tsize);
    };
    // Mirrors `reload1.c:2928-2934` (`eliminate_regs`): reload inserts
    // `(use (mem ...))` for spilled subreg operands after `update_equiv_regs`,
    // so a frame-spill `USE` is a post-`update_equiv_regs` frame step and must
    // not trip `memref_used_between_p` (`local-alloc.c:996-997`).
    if (kp.op == RtlOp::kUse && kp.children.size() == 1 && kp.children[0].op == RtlOp::kMem) {
      return is_frame_spill_mem(kp.children[0]);
    }
    if (!kp.IsSet()) return false;
    return (kp.SetDest().op == RtlOp::kMem && is_frame_spill_mem(kp.SetDest())) ||
           (kp.SetSrc().op == RtlOp::kMem && is_frame_spill_mem(kp.SetSrc()));
  }

  // Returns true iff `pat` writes or clobbers `slot_mem` (or an overlapping
  // frame offset when `has_slot_off` is true).
  bool StepOverwritesStackSlot(const RtlExpr& pat, const RtlExpr& slot_mem, int64_t soff, int ssz,
                               bool has_slot_off) const {
    bool hit = false;
    auto check_dest = [&](const RtlExpr& raw_dest) {
      const RtlExpr* d = &raw_dest;
      while (!d->children.empty() &&
             (d->op == RtlOp::kSubreg || d->op == RtlOp::kStrictLowPart ||
              d->op == RtlOp::kZeroExtract || d->op == RtlOp::kSignExtract)) {
        d = &d->children[0];
      }
      if (d->op != RtlOp::kMem) return;
      if (*d == slot_mem) {
        hit = true;
        return;
      }
      int64_t woff = 0;
      int wsz = 0;
      if (has_slot_off && ExtractStage0ElimBaseMemOffset(*d, layout.elim_to_reg, &woff, &wsz) &&
          woff < soff + ssz && soff < woff + wsz) {
        hit = true;
      }
    };
    if (pat.IsSet() && pat.children.size() == 2) {
      check_dest(pat.SetDest());
    } else if (pat.op == RtlOp::kClobber && !pat.children.empty()) {
      check_dest(pat.children[0]);
    } else if (pat.op == RtlOp::kParallel) {
      for (const RtlExpr& ch : pat.children) {
        if (ch.IsSet() && ch.children.size() == 2) {
          check_dest(ch.SetDest());
        } else if (ch.op == RtlOp::kClobber && !ch.children.empty()) {
          check_dest(ch.children[0]);
        }
      }
    }
    return hit;
  }

  // Mirrors `local-alloc.c:998-1000, 1054-1055` (`update_equiv_regs`) +
  // `reload1.c:1980-1988` (`reload` mutating `regno_reg_rtx[i]` in place to
  // its spill `MEM` when `reg_renumber[i] < 0`): when a `REG_EQUIV (MEM)`'s
  // base register was loaded before `mem_step_s` from a reload spill slot (not
  // a caller-save slot, whose pseudo has `reg_renumber[i] >= 0`), the
  // post-reload `REG_EQUIV` note carries the nested spill `MEM` as the base.
  RtlExpr SubstituteSpilledBaseInEquivMemNote(size_t blk_i, size_t mem_step_s,
                                              const RtlExpr& mem) const {
    if (mem.op != RtlOp::kMem || mem.children.size() != 1) return mem;
    const RtlExpr& addr = mem.children[0];
    const bool is_bare_reg = addr.IsHardReg() && !addr.IsArgPointerReg();
    const bool is_plus_const = addr.op == RtlOp::kPlus && addr.children.size() == 2 &&
                               addr.children[0].IsHardReg() &&
                               !addr.children[0].IsArgPointerReg() && addr.children[1].IsConstInt();
    if (!is_bare_reg && !is_plus_const) return mem;
    const RtlExpr& base_reg = is_bare_reg ? addr : addr.children[0];
    const int r_base = base_reg.RegNo();
    if (r_base <= 0 || r_base >= kMipsFirstPseudoRegister || r_base == 31) return mem;
    const RegMask base_m = HardRegBitMask(r_base, base_reg.mode, df.gp64, df.fp64);
    if ((base_m & fixed_addr_mask) != 0) return mem;

    const Stage0BlockParsed& bpi = BlockParsed(blk_i);
    const auto& bes = all_esums[blk_i];
    if (mem_step_s > bpi.steps.size()) return mem;
    for (size_t prev = mem_step_s; prev > 0; --prev) {
      const size_t pi = prev - 1;
      if (bes[pi].is_call || IsAnyControlTransferPattern(bpi.steps[pi].pn->pattern)) break;
      if ((bes[pi].defs & base_m) == 0) continue;
      if (!bpi.steps[pi].pn->reg_notes.empty()) break;
      const RtlExpr* pset = ExtractStage0SingleSet(bpi.steps[pi].pn->pattern);
      if (pset == nullptr || !pset->SetDest().IsHardReg() || pset->SetDest().RegNo() != r_base ||
          pset->SetDest().mode != base_reg.mode || pset->SetSrc().op != RtlOp::kMem ||
          pset->SetSrc().flags.volatil || pset->SetSrc().flags.in_struct) {
        break;
      }
      int64_t soff = 0;
      int ssz = 0;
      if (!ExtractStage0ElimBaseMemOffset(pset->SetSrc(), layout.elim_to_reg, &soff, &ssz) ||
          caller_save_offsets.contains(soff)) {
        break;
      }
      const bool is_spill_slot =
          proven_spill_offsets.contains(soff) ||
          layout.spilled_incoming_arg_offsets.contains(soff) ||
          (soff >= layout.min_spill_base && soff < layout.post_reload_tsize && ssz > 0 &&
           ssz <= 8 && ((soff - layout.starting_frame_offset) % 8) == (8 - ssz));
      if (!is_spill_slot) break;
      // Verify the spill slot itself was not overwritten between its reload at
      // `pi` and the memory access at `mem_step_s`.
      bool slot_overwritten = false;
      for (size_t mid = pi + 1; mid < mem_step_s; ++mid) {
        if (IsStolenSlotIn(blk_i, mid)) continue;
        if (StepOverwritesStackSlot(bpi.steps[mid].pn->pattern, pset->SetSrc(), soff, ssz,
                                    /*has_slot_off=*/true)) {
          slot_overwritten = true;
          break;
        }
      }
      if (slot_overwritten) break;
      RtlExpr out = mem;
      if (is_bare_reg) {
        out.children[0] = pset->SetSrc();
      } else {
        out.children[0].children[0] = pset->SetSrc();
      }
      return out;
    }
    return mem;
  }

  // Mirrors `local-alloc.c:990-1000` + `reload1.c:1980-1988` + `jump.c:2371-2563`:
  // when `do_cross_jump` merged a store `(set (mem (reg r_base)) (reg r))` into
  // `succ_b[j_dead]` while `reload` emitted the spilled-base reload
  // `(set (reg r_base) (mem [sp+spill_off]))` in predecessor `pred_b`, resolve
  // `r_base` from `succ_b[0..j_dead)` first and otherwise from `pred_b` (before
  // any trailing control transfer and skipping any annulled/target-stolen
  // conditional delay slot on the fallthrough edge).
  RtlExpr SubstituteSpilledBaseAcrossPredJoin(size_t pred_b, size_t succ_b, size_t j_dead,
                                              const RtlExpr& mem) const {
    if (pred_b == succ_b) return mem;
    if (mem.op != RtlOp::kMem || mem.children.size() != 1) return mem;
    const RtlExpr& addr = mem.children[0];
    const bool is_bare_reg = addr.IsHardReg() && !addr.IsArgPointerReg();
    const bool is_plus_const = addr.op == RtlOp::kPlus && addr.children.size() == 2 &&
                               addr.children[0].IsHardReg() &&
                               !addr.children[0].IsArgPointerReg() && addr.children[1].IsConstInt();
    if (!is_bare_reg && !is_plus_const) return mem;
    const RtlExpr& base_reg = is_bare_reg ? addr : addr.children[0];
    const int r_base = base_reg.RegNo();
    if (r_base <= 0 || r_base >= kMipsFirstPseudoRegister || r_base == 31) return mem;
    const RegMask base_m = HardRegBitMask(r_base, base_reg.mode, df.gp64, df.fp64);
    if ((base_m & fixed_addr_mask) != 0) return mem;

    const Stage0BlockParsed& sbp = BlockParsed(succ_b);
    const auto& ses = all_esums[succ_b];
    const size_t lim = std::min(j_dead, sbp.steps.size());
    for (size_t k = 0; k < lim; ++k) {
      if (ses[k].is_call || IsAnyControlTransferPattern(sbp.steps[k].pn->pattern) ||
          (ses[k].defs & base_m) != 0) {
        return SubstituteSpilledBaseInEquivMemNote(succ_b, j_dead, mem);
      }
    }
    const Stage0BlockParsed& pbp = BlockParsed(pred_b);
    const auto& pes = all_esums[pred_b];
    size_t pred_end = pbp.steps.size();
    if (pred_end > 0 && !pes[pred_end - 1].is_call &&
        IsAnyControlTransferPattern(pbp.steps[pred_end - 1].pn->pattern)) {
      const size_t head_idx = pred_end - 1;
      --pred_end;
      // Mirrors `reorg.c:2850-2970, 3508`: a target-stolen / branch-likely
      // delay slot (`in_struct`) on a conditional branch does not execute along
      // the fallthrough edge `pred_b -> pred_b + 1`.
      if (pred_end > 0 && pbp.steps[pred_end - 1].in_slot &&
          pbp.steps[pred_end - 1].insn_idx == pbp.steps[head_idx].insn_idx &&
          IsStolenSlotIn(pred_b, pred_end - 1) && pred_b + 1 == succ_b &&
          cfg.rpo_blocks[pred_b].successors.size() >= 2) {
        --pred_end;
      }
    }
    const RtlExpr res = SubstituteSpilledBaseInEquivMemNote(pred_b, pred_end, mem);
    if (const RtlExpr* nested = ExtractNestedSpilledBaseMem(res); nested != nullptr) {
      int64_t soff = 0;
      int ssz = 0;
      const bool has_off = ExtractStage0ElimBaseMemOffset(*nested, layout.elim_to_reg, &soff, &ssz);
      for (size_t k = 0; k < lim; ++k) {
        if (IsStolenSlotIn(succ_b, k)) continue;
        if (StepOverwritesStackSlot(sbp.steps[k].pn->pattern, *nested, soff, ssz, has_off)) {
          return mem;
        }
      }
    }
    return res;
  }

  static const RtlExpr* ExtractNestedSpilledBaseMem(const RtlExpr& mem) {
    if (mem.op != RtlOp::kMem || mem.children.size() != 1) return nullptr;
    const RtlExpr& addr = mem.children[0];
    if (addr.op == RtlOp::kMem) return &addr;
    if (addr.op == RtlOp::kPlus && addr.children.size() == 2 &&
        addr.children[0].op == RtlOp::kMem && addr.children[1].IsConstInt()) {
      return &addr.children[0];
    }
    return nullptr;
  }

  bool ValidateEquivMemInBlock(size_t blk_i, size_t start_s, size_t dead_s, RegMask target_reg_m,
                               const RtlExpr& memref,
                               bool allow_single_step_at_start = false) const {
    if ((!allow_single_step_at_start && start_s >= dead_s) || IsSpillOrCsMem(memref)) return false;
    const Stage0BlockParsed& bpi = BlockParsed(blk_i);
    const auto& bes = all_esums[blk_i];
    const auto& bla = all_live_after[blk_i];
    const size_t bns = bpi.steps.size();
    const RtlExpr* nested_base_mem = ExtractNestedSpilledBaseMem(memref);
    int64_t nested_base_off = 0;
    int nested_base_sz = 0;
    const bool has_nested_base_off =
        nested_base_mem != nullptr &&
        ExtractStage0ElimBaseMemOffset(*nested_base_mem, layout.elim_to_reg, &nested_base_off,
                                       &nested_base_sz);
    const RegMask raw_addr_mask = CollectMemAddrMask(memref);
    if ((raw_addr_mask & target_reg_m) != 0) return false;
    const RegMask var_addr_mask = raw_addr_mask & ~fixed_addr_mask;
    const bool dead_is_noncall_seq_head =
        dead_s < bns && !bpi.steps[dead_s].in_slot && dead_s > 0 && bpi.steps[dead_s - 1].in_slot &&
        bpi.steps[dead_s - 1].insn_idx == bpi.steps[dead_s].insn_idx && !bes[dead_s].is_call;
    const bool dead_is_return_seq_slot =
        dead_s < bns && bpi.steps[dead_s].in_slot && dead_s + 1 < bns &&
        bpi.steps[dead_s + 1].insn_idx == bpi.steps[dead_s].insn_idx &&
        IsReturnJumpPattern(bpi.steps[dead_s + 1].pn->pattern);
    for (size_t k = start_s; k < dead_s && k < bns; ++k) {
      const bool is_dead_head_slot = dead_is_noncall_seq_head && k + 1 == dead_s;
      const RtlPatternAndNotes& kpn = *bpi.steps[k].pn;
      if (nested_base_mem != nullptr &&
          StepOverwritesStackSlot(kpn.pattern, *nested_base_mem, nested_base_off, nested_base_sz,
                                  has_nested_base_off)) {
        return false;
      }
      if (IsPostUeqFrameStep(blk_i, k) ||
          ((!allow_single_step_at_start || k != start_s) && IsStolenSlotIn(blk_i, k)) ||
          (is_dead_head_slot && (bes[k].uses & target_reg_m) == 0)) {
        continue;
      }
      if (kpn.pattern.op == RtlOp::kNote || kpn.pattern.op == RtlOp::kCodeLabel ||
          kpn.pattern.op == RtlOp::kBarrier) {
        continue;
      }
      // Mirrors `reorg.c:2908-2946`: a `(return)` `SEQUENCE`'s delay slot
      // (`dead_s`) originally preceded the terminal `(use (reg/i:M ret_reg))`
      // before `reorg` moved it into the `(return)` delay slot, so during
      // `local-alloc.c:update_equiv_regs` that trailing return `USE` (and its
      // `REG_DEAD` note) occurred after `dead_s`.
      if (dead_is_return_seq_slot && kpn.pattern.op == RtlOp::kUse &&
          kpn.pattern.children.size() == 1 && kpn.pattern.children[0].IsHardReg() &&
          kpn.pattern.children[0].flags.integrated) {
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
      if (bpi.steps[k].in_slot && var_addr_mask != 0) {
        const RegMask slot_addr_m =
            is_dead_head_slot ? (var_addr_mask & bes[k].uses) : var_addr_mask;
        const RegMask dying_m = slot_addr_m & ~bla[k];
        if (dying_m != 0 &&
            (dead_s >= bns || !IsStage0Sched2HoistedIndependentLoadKillingAddr(
                                  bpi, bes, df, flags.RunsSched2(), start_s, k, dead_s, dying_m))) {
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
        // Mirrors `local-alloc.c:594-599` (`validate_equiv_mem`) +
        // `reload1.c:658, 5641`: when `reload` spills an address pseudo `p` to
        // stack slot `M` and reloads `M` into a hard reg `r` mentioned in
        // `memref`, `(REG_DEAD p)` becomes `(REG_DEAD M)`. If `r` in
        // `var_addr_mask` was loaded from `n.datum` before `k`, the pre-reload
        // address pseudo died at `k`, invalidating the equivalence.
        if (nested_base_mem != nullptr && n.kind == RtlMachineMode::kRegDead &&
            n.datum == *nested_base_mem) {
          return false;
        }
        if (n.kind == RtlMachineMode::kRegDead && n.datum.IsMem() && var_addr_mask != 0) {
          RegMask rem = var_addr_mask;
          for (size_t prev = k; prev > 0 && rem != 0; --prev) {
            const size_t pi = prev - 1;
            if (bes[pi].is_call || IsAnyControlTransferPattern(bpi.steps[pi].pn->pattern)) break;
            const RegMask pdefs = bes[pi].defs & rem;
            if (pdefs == 0) continue;
            const RtlExpr* pset = ExtractStage0SingleSet(bpi.steps[pi].pn->pattern);
            if (pset != nullptr && pset->SetDest().IsHardReg() && pset->SetSrc() == n.datum) {
              return false;
            }
            rem &= ~pdefs;
          }
        }
      }
      bool store_invalidates = false;
      auto check_elem = [&](const RtlExpr& el) {
        if ((el.op == RtlOp::kSet || el.op == RtlOp::kClobber) && !el.children.empty() &&
            el.children[0].op == RtlOp::kMem) {
          const RtlExpr store_mem =
              (nested_base_mem != nullptr)
                  ? SubstituteSpilledBaseInEquivMemNote(blk_i, k, el.children[0])
                  : el.children[0];
          if (Stage0TrueDependence(store_mem, memref, layout)) {
            store_invalidates = true;
          }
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

  bool ExprReadsMemref(const RtlExpr& memref, const RtlExpr& root,
                       std::optional<std::pair<size_t, size_t>> subst_site = std::nullopt) const {
    auto ref_in_expr = [&](const auto& self, const RtlExpr& x) -> bool {
      if (x.op == RtlOp::kSet && x.children.size() == 2) {
        if (x.children[0].op == RtlOp::kMem) {
          if (!x.children[0].children.empty() && self(self, x.children[0].children[0])) return true;
        } else if (self(self, x.children[0])) {
          return true;
        }
        return self(self, x.children[1]);
      }
      if (x.op == RtlOp::kMem) {
        const RtlExpr cand = subst_site.has_value() ? SubstituteSpilledBaseInEquivMemNote(
                                                          subst_site->first, subst_site->second, x)
                                                    : x;
        if (Stage0TrueDependence(memref, cand, layout)) return true;
      }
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
    const bool has_nested_base = (ExtractNestedSpilledBaseMem(memref) != nullptr);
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
      if (ExprReadsMemref(memref, kp,
                          has_nested_base ? std::optional<std::pair<size_t, size_t>>({blk_i, k})
                                          : std::nullopt)) {
        return true;
      }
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

  // Mirrors `reload1.c:5276-5356, 5641-6639` (`choose_reload_regs` +
  // `emit_reload_insns`): returns true when `use_s` consumes a reload scratch
  // register `r` loaded from a proven spill slot or inherited from a non-copy
  // output-reload computation spilled to a proven spill slot before `use_s`.
  // Such consumers never carried `REG_DEAD r` in `.09.greg` / `.10.sched2`.
  bool IsReloadSpillScratchConsumerIn(size_t blk_i, size_t use_s, RegMask reg_m) const {
    if (proven_spill_offsets.empty()) return false;
    const Stage0BlockParsed& bpi = BlockParsed(blk_i);
    const auto& bes = all_esums[blk_i];
    if (use_s > bpi.steps.size()) return false;
    bool saw_proven_spill_store = false;
    for (size_t prev = use_s; prev > 0; --prev) {
      const size_t pi = prev - 1;
      const RtlExpr& ppat = bpi.steps[pi].pn->pattern;
      if (bes[pi].is_call || IsAnyControlTransferPattern(ppat)) break;
      int64_t soff = 0;
      int ssz = 0;
      if (ppat.IsSet() && ppat.SetSrc().IsHardReg() && !ppat.SetSrc().IsArgPointerReg() &&
          !ppat.SetDest().flags.volatil && !ppat.SetDest().flags.unchanging &&
          ExtractStage0ElimBaseMemOffset(ppat.SetDest(), layout.elim_to_reg, &soff, &ssz) &&
          proven_spill_offsets.contains(soff) &&
          (HardRegBitMask(ppat.SetSrc().RegNo(), ppat.SetSrc().mode, df.gp64, df.fp64) & reg_m) ==
              reg_m) {
        saw_proven_spill_store = true;
      }
      if ((bes[pi].defs & reg_m) == 0) continue;
      if (ppat.IsSet() && ppat.SetDest().IsHardReg() && !ppat.SetDest().flags.integrated &&
          ppat.SetSrc().op == RtlOp::kMem && !ppat.SetSrc().flags.volatil &&
          !ppat.SetSrc().flags.unchanging &&
          ExtractStage0ElimBaseMemOffset(ppat.SetSrc(), layout.elim_to_reg, &soff, &ssz)) {
        const bool matches_spill =
            proven_spill_offsets.contains(soff) ||
            (ssz == 4 && (soff % 8) == 4 && proven_spill_offsets.contains(soff - 4));
        if (matches_spill) {
          const bool has_equiv = std::any_of(
              bpi.steps[pi].pn->reg_notes.begin(), bpi.steps[pi].pn->reg_notes.end(),
              [](const RtlRegNote& n) {
                return n.kind == RtlMachineMode::kRegEquiv || n.kind == RtlMachineMode::kRegEqual;
              });
          if (!has_equiv) return true;
        }
      }
      if (!saw_proven_spill_store) return false;
      if (ppat.IsSet()) return !ppat.SetSrc().IsReg();
      if (ppat.IsParallel()) {
        for (const RtlExpr& el : ppat.children) {
          if (el.IsSet() && el.SetDest().IsHardReg() && !el.SetDest().flags.integrated &&
              !el.SetSrc().IsReg() &&
              (HardRegBitMask(el.SetDest().RegNo(), el.SetDest().mode, df.gp64, df.fp64) & reg_m) ==
                  reg_m) {
            return true;
          }
        }
      }
      return false;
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
        // Reload-inserted output spill/caller-save stores and reload spill
        // scratch consumers are emitted without `REG_DEAD r` (`reload1.c`,
        // `caller-save.c`) and are never `jump2`-stripped pseudo deaths.
        const bool is_frame_step =
            IsPostUeqFrameStep(blk_i, k) || IsReloadSpillScratchConsumerIn(blk_i, k, reg_m);
        // Mirrors `reorg.c:2283-2306` (`update_reg_dead_notes`): when a
        // non-call delay slot `k` and its branch head `k + 1` both read `r`
        // without defining it, the pre-`dbr` `REG_DEAD r` stays on `k + 1`.
        const bool shared_head_dead =
            bpi.steps[k].in_slot && k + 1 < bns && !bpi.steps[k + 1].in_slot &&
            bpi.steps[k + 1].insn_idx == bpi.steps[k].insn_idx && !bes[k + 1].is_call &&
            (bes[k + 1].uses & reg_m) != 0 && (bes[k + 1].defs & reg_m) == 0 &&
            HasRegNote(bpi.steps[k + 1].pn->reg_notes, RtlMachineMode::kRegDead, r);
        const bool has_dead =
            bpi.steps[k].in_slot
                ? (shared_head_dead || CountConstZeroRegDeadNotes(bpi.steps[k].pn->reg_notes) > 0 ||
                   (!is_frame_step && HasLaterJump2ConsumingRegMove(blk_i, k, reg_m)))
                : (HasRegNote(bpi.steps[k].pn->reg_notes, RtlMachineMode::kRegDead, r) ||
                   (!is_frame_step && HasLaterJump2ConsumingRegMove(blk_i, k, reg_m)));
        if (has_dead) {
          *out_dead = shared_head_dead ? (k + 1) : k;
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
                                         RegMask reg_m, const RtlExpr& raw_store_mem,
                                         const RtlExpr& store_mem) const {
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
    // Mirrors `jump.c:2371-2563` (`find_cross_jump` scanning past `CODE_LABEL`s
    // across nested pure-fallthrough join blocks, as inverted by
    // `UnCrossJumpChainedPureFallthroughStoreTails` +
    // `FindNestedJumpChainFallthroughPred`): collect any chained pure-fallthrough
    // join blocks following `succ_b` so the `kSched2` achievability check matches
    // the full un-cross-jumped tail.
    std::vector<size_t> chained_tail_blocks = {succ_b};
    while (chained_tail_blocks.back() + 1 < nb) {
      const size_t cand = chained_tail_blocks.back() + 1;
      if (cand + 1 >= nb) break;
      const auto& cand_blk = cfg.rpo_blocks[cand];
      if (!cand_blk.has_label || !cand_blk.addr_vec_targets.empty() ||
          cand_blk.successors.size() != 1 || cand_blk.successors[0] != cand + 1 ||
          block_preds[cand].size() < 2 || all_bp[cand].steps.empty()) {
        break;
      }
      bool is_cand_addr_vec_target = false;
      for (size_t blk_i = 0; blk_i < nb && !is_cand_addr_vec_target; ++blk_i) {
        for (size_t t : cfg.rpo_blocks[blk_i].addr_vec_targets) {
          if (t == cand) {
            is_cand_addr_vec_target = true;
            break;
          }
        }
      }
      if (is_cand_addr_vec_target) break;
      const auto& after_steps = all_bp[cand + 1].steps;
      if (!cfg.rpo_blocks[cand + 1].has_label || after_steps.empty()) break;
      const RtlExpr& after_head = after_steps.front().pn->pattern;
      if (after_head.op == RtlOp::kReturn || IsSimpleUncondJumpSummaryPattern(after_head)) break;
      bool cand_body_ok = true;
      for (const Stage0StepRef& st : all_bp[cand].steps) {
        if (!IsStage0ActiveCrossJumpBodyStep(st)) {
          cand_body_ok = false;
          break;
        }
      }
      if (!cand_body_ok) break;
      chained_tail_blocks.push_back(cand);
    }
    // Mirrors `jump.c:2371-2563` + `reorg.c:2195-2260`: when `reorg` stole a
    // shared RMW head `(set r (op r ...)) (REG_DEAD r)` out of `succ_b` into
    // each predecessor's delay slot / fallthrough tail, earlier multi-cycle
    // ops in each predecessor remain `sched2`-achievable.
    bool stolen_rmw_head_tail = flags.RunsSched2();
    const RtlExpr* shared_rmw_pat = nullptr;
    for (size_t pb : block_preds[succ_b]) {
      if (!stolen_rmw_head_tail) break;
      const auto& psteps = BlockParsed(pb).steps;
      size_t ts = psteps.size();
      if (pb + 1 == succ_b && !psteps.empty() &&
          !IsAnyControlTransferPattern(psteps.back().pn->pattern)) {
        ts = psteps.size() - 1;
      } else if (psteps.size() >= 2 && psteps[psteps.size() - 2].in_slot &&
                 psteps[psteps.size() - 2].insn_idx == psteps.back().insn_idx &&
                 IsSimpleUncondJumpSummaryPattern(psteps.back().pn->pattern)) {
        ts = psteps.size() - 2;
      }
      const RtlExpr* tset =
          (ts < psteps.size()) ? ExtractStage0SingleSet(psteps[ts].pn->pattern) : nullptr;
      if (tset == nullptr || !tset->SetDest().IsHardReg() || tset->SetDest().RegNo() != r ||
          tset->SetSrc().op == RtlOp::kReg || tset->SetSrc().op == RtlOp::kMem ||
          !tset->SetSrc().ContainsReg(r) || !StepHasExplicitRmwDeadIn(pb, ts, r, reg_m) ||
          (shared_rmw_pat != nullptr && psteps[ts].pn->pattern != *shared_rmw_pat)) {
        stolen_rmw_head_tail = false;
      } else if (shared_rmw_pat == nullptr) {
        shared_rmw_pat = &psteps[ts].pn->pattern;
      }
    }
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
      if (flags.RunsSched2() && !stolen_rmw_head_tail) {
        bool all_unit = true;
        for (size_t pi = 0; pi < pns && all_unit; ++pi) {
          const RtlExpr& ppat = pbp.steps[pi].pn->pattern;
          if (ppat.op == RtlOp::kNote || ppat.op == RtlOp::kCodeLabel ||
              ppat.op == RtlOp::kBarrier || IsAnyControlTransferPattern(ppat)) {
            continue;
          }
          all_unit = IsStage0UnitLatencyIntAluOrStore(*pbp.steps[pi].pn, pes[pi], mm);
        }
        if (!all_unit) {
          // Mirror `UnCrossJumpChainedPureFallthroughStoreTails` exact `kSched2` check.
          auto to_insn = [](const Stage0StepRef& st, const HardRegElemSummary& es, int luid) {
            Insn insn;
            insn.luid = luid;
            insn.pn = *st.pn;
            insn.kind = es.is_call                                    ? Insn::Kind::kCall
                        : IsAnyControlTransferPattern(st.pn->pattern) ? Insn::Kind::kJump
                                                                      : Insn::Kind::kInsn;
            return insn;
          };
          auto check_tail_prefix_achievable = [&](size_t tail_len) {
            std::vector<Insn> trial;
            std::optional<Insn> trailing_jump;
            for (size_t pi = 0; pi < pns; ++pi) {
              const RtlExpr& ppat = pbp.steps[pi].pn->pattern;
              if (ppat.op == RtlOp::kNote || ppat.op == RtlOp::kCodeLabel ||
                  ppat.op == RtlOp::kBarrier) {
                continue;
              }
              if (pi + 1 == pns && IsSimpleUncondJumpSummaryPattern(ppat)) {
                trailing_jump = to_insn(pbp.steps[pi], pes[pi], 0);
              } else {
                trial.push_back(to_insn(pbp.steps[pi], pes[pi], static_cast<int>(trial.size())));
              }
            }
            for (size_t ti = 0; ti < tail_len; ++ti) {
              const size_t tb = chained_tail_blocks[ti];
              const auto& tsteps = all_bp[tb].steps;
              const auto& tes = all_esums[tb];
              for (size_t si = 0; si < tsteps.size(); ++si) {
                trial.push_back(to_insn(tsteps[si], tes[si], static_cast<int>(trial.size())));
              }
            }
            if (trailing_jump.has_value()) {
              trailing_jump->luid = static_cast<int>(trial.size());
              trial.push_back(std::move(*trailing_jump));
            }
            if (trial.size() <= 1) return true;
            RegFacts facts;
            facts.frame_pointer_needed = layout.frame_pointer_needed;
            facts.max_reg_num = kMipsFirstPseudoRegister;
            const size_t last_tb = chained_tail_blocks[tail_len - 1];
            absl::btree_set<int> tail_live_end;
            for (int hr = 0; hr < kMipsFirstPseudoRegister; ++hr) {
              if ((df.live_out[last_tb] & (RegMask{1} << hr)) != 0) tail_live_end.insert(hr);
            }
            return IsAchievable(trial, facts, mm, Phase::kSched2, tail_live_end);
          };
          bool any_tail_achievable = false;
          for (size_t tail_len = 1; tail_len <= chained_tail_blocks.size(); ++tail_len) {
            if (check_tail_prefix_achievable(tail_len)) {
              any_tail_achievable = true;
              break;
            }
          }
          if (!any_tail_achievable) return false;
        }
      }
      if (pb == b) continue;
      size_t p_def = pns;
      for (size_t rev = pns; rev > 0; --rev) {
        const size_t pi = rev - 1;
        if ((pes[pi].defs & reg_m) != 0) {
          p_def = pi;
          break;
        }
        if (pes[pi].is_call) break;
      }
      if (p_def >= pns) return false;
      const RtlExpr pb_store_mem =
          (ExtractNestedSpilledBaseMem(store_mem) != nullptr)
              ? SubstituteSpilledBaseAcrossPredJoin(pb, succ_b, j_dead, raw_store_mem)
              : store_mem;
      if (pes[p_def].is_call) {
        const RtlExpr& cpat = pbp.steps[p_def].pn->pattern;
        const RtlExpr& celem =
            (cpat.IsParallel() && !cpat.children.empty()) ? cpat.children[0] : cpat;
        if (!celem.IsSet() || celem.SetSrc().op != RtlOp::kCall || !celem.SetDest().IsHardReg() ||
            celem.SetDest().RegNo() != r || celem.SetDest().mode != dst.mode ||
            pb_store_mem != store_mem ||
            !ValidateEquivMemInBlock(pb, p_def + 1, pns, reg_m, store_mem,
                                     /*allow_single_step_at_start=*/true)) {
          return false;
        }
        continue;
      }
      const RtlExpr* p_set = ExtractStage0SingleSet(pbp.steps[p_def].pn->pattern);
      if (p_set == nullptr || !p_set->SetDest().IsHardReg() || p_set->SetDest().RegNo() != r ||
          p_set->SetDest().mode != dst.mode || pb_store_mem != store_mem ||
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
                                          RegMask reg_m, const RtlExpr& raw_store_mem,
                                          const RtlExpr& store_mem,
                                          size_t skip_pred = std::string::npos) const {
    if (IsChainedPureFallthroughStoreTail(succ_b, j_dead, r, dst, reg_m, raw_store_mem,
                                          store_mem)) {
      return true;
    }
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
    // Mirrors `jump.c:2371-2534` (`find_cross_jump`) + `sched.c:2385-2428`:
    // under `sched2`, a cross-jumped FP store immediately ahead of a control/use
    // epilogue (or in its unstolen delay slot) is un-cross-jumped back into
    // predecessors when every predecessor defines `r` via a multi-cycle non-MEM
    // FP op and at least one predecessor hoisted a unit-latency GPR ALU past it.
    const bool fp_delay_slot_tail = j_dead == shared_end && j_dead + 1 < j_ns &&
                                    succ_steps[j_dead].in_slot && !IsStolenSlotIn(succ_b, j_dead) &&
                                    succ_steps[j_dead].insn_idx == succ_steps[j_dead + 1].insn_idx;
    const bool fp_cross_jump_tail =
        flags.RunsSched2() && r >= 32 && r < 64 && j_dead + 1 < j_ns &&
        (j_dead < shared_end || fp_delay_slot_tail) &&
        (IsSimpleUncondJumpSummaryPattern(succ_steps[j_dead + 1].pn->pattern) ||
         succ_steps[j_dead + 1].pn->pattern.op == RtlOp::kReturn ||
         succ_steps[j_dead + 1].pn->pattern.op == RtlOp::kUse);
    const size_t base_shared_len =
        epilogue_has_active_head ? shared_end : (shared_end >= 2 ? shared_end - 1 : 0);
    const size_t effective_shared_len = fp_cross_jump_tail ? (j_dead + 1) : base_shared_len;
    if (j_dead >= effective_shared_len || effective_shared_len >= j_ns) return false;
    if (j_dead == 0 || fp_cross_jump_tail) {
      bool any_pred_hoisted_witness = false;
      auto check_mc_fp_pred = [&](size_t pb, size_t def_s, const RtlExpr* p_set) {
        const auto& psteps = BlockParsed(pb).steps;
        const auto& pes = all_esums[pb];
        if (pes[def_s].is_call || p_set == nullptr || !p_set->SetDest().IsHardReg() ||
            p_set->SetDest().RegNo() != r || p_set->SetSrc().op == RtlOp::kMem ||
            mm.ResultReadyCost(*psteps[def_s].pn, Phase::kSched2) <= 1) {
          return false;
        }
        for (size_t u = def_s + 1; u < psteps.size(); ++u) {
          if (pes[u].is_call || (pes[u].uses & reg_m) != 0 ||
              IsAnyControlTransferPattern(psteps[u].pn->pattern)) {
            continue;
          }
          const RtlExpr* us = ExtractStage0SingleSet(psteps[u].pn->pattern);
          if (us != nullptr && us->SetDest().IsHardReg() && us->SetDest().RegNo() < 32 &&
              us->SetSrc().op != RtlOp::kMem &&
              mm.ResultReadyCost(*psteps[u].pn, Phase::kSched2) == 1) {
            any_pred_hoisted_witness = true;
            break;
          }
        }
        return true;
      };
      bool all_preds_mc_fp = fp_cross_jump_tail;
      if (fp_cross_jump_tail) {
        const auto& b_steps = blk_bp->steps;
        size_t b_def = b_steps.size();
        for (size_t rev = b_steps.size(); rev > 0; --rev) {
          if ((all_esums[b][rev - 1].defs & reg_m) != 0) {
            b_def = rev - 1;
            break;
          }
        }
        all_preds_mc_fp =
            b_def < b_steps.size() &&
            check_mc_fp_pred(b, b_def, ExtractStage0SingleSet(b_steps[b_def].pn->pattern));
      }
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
          if (fp_cross_jump_tail && j_dead > 0) return false;
          all_preds_mc_fp = false;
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
          RtlExpr pp_store_mem = store_mem;
          if (ExtractNestedSpilledBaseMem(store_mem) != nullptr) {
            pp_store_mem = SubstituteSpilledBaseAcrossPredJoin(pb, succ_b, j_dead, raw_store_mem);
            if (pp_store_mem == raw_store_mem) {
              // If neither `succ_b[0..j_dead)` nor `pb` defines the base
              // register, allow resolution from `pp` across the unique
              // fallthrough edge `pp -> pb`.
              const RegMask raw_base_m = CollectMemAddrMask(raw_store_mem) & ~fixed_addr_mask;
              bool base_untouched_in_pb_and_succ = (raw_base_m != 0);
              const size_t succ_lim = std::min(j_dead, succ_steps.size());
              for (size_t k = 0; k < succ_lim && base_untouched_in_pb_and_succ; ++k) {
                if (succ_esums[k].is_call ||
                    IsAnyControlTransferPattern(succ_steps[k].pn->pattern) ||
                    (succ_esums[k].defs & raw_base_m) != 0) {
                  base_untouched_in_pb_and_succ = false;
                }
              }
              size_t pb_lim = pns;
              if (pb_lim > 0 && !pes[pb_lim - 1].is_call &&
                  IsAnyControlTransferPattern(pbp.steps[pb_lim - 1].pn->pattern)) {
                --pb_lim;
              }
              for (size_t k = 0; k < pb_lim && base_untouched_in_pb_and_succ; ++k) {
                if (pes[k].is_call || IsAnyControlTransferPattern(pbp.steps[k].pn->pattern) ||
                    (pes[k].defs & raw_base_m) != 0) {
                  base_untouched_in_pb_and_succ = false;
                }
              }
              if (base_untouched_in_pb_and_succ) {
                pp_store_mem = SubstituteSpilledBaseAcrossPredJoin(pp, pb, 0, raw_store_mem);
                if (const RtlExpr* nested = ExtractNestedSpilledBaseMem(pp_store_mem);
                    nested != nullptr) {
                  int64_t soff = 0;
                  int ssz = 0;
                  const bool has_off =
                      ExtractStage0ElimBaseMemOffset(*nested, layout.elim_to_reg, &soff, &ssz);
                  for (size_t k = 0; k < pb_lim; ++k) {
                    if (!IsStolenSlotIn(pb, k) &&
                        StepOverwritesStackSlot(pbp.steps[k].pn->pattern, *nested, soff, ssz,
                                                has_off)) {
                      pp_store_mem = raw_store_mem;
                      break;
                    }
                  }
                  for (size_t k = 0; k < succ_lim && pp_store_mem != raw_store_mem; ++k) {
                    if (!IsStolenSlotIn(succ_b, k) &&
                        StepOverwritesStackSlot(succ_steps[k].pn->pattern, *nested, soff, ssz,
                                                has_off)) {
                      pp_store_mem = raw_store_mem;
                      break;
                    }
                  }
                }
              }
            }
          }
          if (pp_set == nullptr || !pp_set->SetDest().IsHardReg() ||
              pp_set->SetDest().RegNo() != r || pp_set->SetDest().mode != dst.mode ||
              pp_store_mem != store_mem ||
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
        const RtlExpr pb_store_mem =
            (ExtractNestedSpilledBaseMem(store_mem) != nullptr)
                ? SubstituteSpilledBaseAcrossPredJoin(pb, succ_b, j_dead, raw_store_mem)
                : store_mem;
        if (pes[p_def].is_call) {
          all_preds_mc_fp = false;
          const RtlExpr& cpat = pbp.steps[p_def].pn->pattern;
          const RtlExpr& celem =
              (cpat.IsParallel() && !cpat.children.empty()) ? cpat.children[0] : cpat;
          if (!celem.IsSet() || celem.SetSrc().op != RtlOp::kCall || !celem.SetDest().IsHardReg() ||
              celem.SetDest().RegNo() != r || celem.SetDest().mode != dst.mode ||
              pb_store_mem != store_mem ||
              !ValidateEquivMemInBlock(pb, p_def + 1, pns, reg_m, store_mem,
                                       /*allow_single_step_at_start=*/true)) {
            return false;
          }
          continue;
        }
        const RtlExpr* p_set = ExtractStage0SingleSet(pbp.steps[p_def].pn->pattern);
        if (p_set == nullptr || !p_set->SetDest().IsHardReg() || p_set->SetDest().RegNo() != r ||
            p_set->SetDest().mode != dst.mode || pb_store_mem != store_mem ||
            !IsStage0CompatibleEquivStore(ExtractStage0SingleSet(succ_steps[j_dead].pn->pattern), r,
                                          p_set->SetDest(), p_set->SetSrc()) ||
            !ValidateEquivMemInBlock(pb, p_def, pns, reg_m, store_mem,
                                     /*allow_single_step_at_start=*/pbp.steps[p_def].in_slot)) {
          return false;
        }
        if (all_preds_mc_fp && !check_mc_fp_pred(pb, p_def, p_set)) {
          all_preds_mc_fp = false;
        }
      }
      if (fp_cross_jump_tail && all_preds_mc_fp && any_pred_hoisted_witness) {
        return true;
      }
      if (j_dead >= base_shared_len || base_shared_len >= j_ns) return false;
      if (j_dead == 0 && flags.RunsSched2()) {
        if (base_shared_len < 2) return false;
        bool has_call_in_prefix = false;
        for (size_t k = 1; k < base_shared_len; ++k) {
          if (succ_esums[k].is_call) {
            has_call_in_prefix = true;
            break;
          }
        }
        if (!has_call_in_prefix) {
          size_t alu_k = 0;
          while (alu_k < base_shared_len) {
            const RtlExpr* ks = ExtractStage0SingleSet(succ_steps[alu_k].pn->pattern);
            if (ks == nullptr || ks->SetDest().op != RtlOp::kMem) break;
            ++alu_k;
          }
          if (alu_k == 0 || alu_k + 1 != base_shared_len) return false;
          const RtlExpr* alu_set = ExtractStage0SingleSet(succ_steps[alu_k].pn->pattern);
          bool alu_src_has_mem = false;
          if (alu_set != nullptr) {
            alu_set->SetSrc().Visit([&](const RtlExpr& n) {
              if (n.op == RtlOp::kMem) alu_src_has_mem = true;
            });
          }
          if (alu_set == nullptr || !alu_set->SetDest().IsHardReg() || alu_src_has_mem) {
            return false;
          }
        }
      }
    } else if (flags.RunsSched2()) {
      // Mirrors `invert_do_cross_jump.cc` (`SelectSched2SafeSharedPrefixLen` +
      // `SelectSurvivingRegDeadCrossJumpPrefixLen`): a non-call join prefix
      // starting with a `kLoad` that carries no surviving `REG_DEAD` cannot be
      // un-cross-jumped back into predecessors, so `succ_steps[j_dead]` is not
      // a single-block `local-alloc.c:990-1000` death store for `b`.
      bool has_call_in_prefix = false;
      for (size_t k = 0; k < base_shared_len; ++k) {
        if (succ_esums[k].is_call) {
          has_call_in_prefix = true;
          break;
        }
      }
      const bool head_has_reg_dead =
          std::any_of(succ_steps[0].pn->reg_notes.begin(), succ_steps[0].pn->reg_notes.end(),
                      [](const RtlRegNote& n) { return n.kind == RtlMachineMode::kRegDead; });
      if (!has_call_in_prefix && !head_has_reg_dead &&
          mm.TypeOf(*succ_steps[0].pn, Phase::kSched2) == InsnType::kLoad) {
        return false;
      }
    }
    return true;
  }
};

// Mirrors `cse.c:6497-6505, 6923-6935`, `local-alloc.c:1019-1032, 1058-1064`,
// and `reload1.c:517, 569, 3965-3971, 5641-6130`: at `-O1+`, CSE attaches
// `(REG_EQUAL (const_double ...))` on every single-set FP constant load or
// 32-bit `VOIDmode` unsigned-highpart `const_double` load, and
// `update_equiv_regs` promotes single-def pseudos (`reg_n_sets[r] == 1`) to
// `(REG_EQUIV (const_double ...))` and doubles `reg_live_length`, whether the
// pseudo is single-block or cross-block. Requiring a clean single-def reaching
// live component with at least one explicit `(REG_DEAD r)` on a non-frame,
// non-`USE`, non-call consumer distinguishes allocated cross-block pseudos from
// multi-def pseudos, direct hard-reg return/arg defs, and note-less
// `reload`-emitted rematerializations.
// Mirrors `cse.c:6497-6505, 6923-6935` + `local-alloc.c:1019-1082`:
// `cse` attaches `(REG_EQUAL <const>)` on every single-set constant load
// (`const_double`, `symbol_ref`, `const`, or `const_int`), and
// `update_equiv_regs` promotes single-def pseudos (`reg_n_sets[r] == 1`) to
// `(REG_EQUIV <const>)` and doubles `reg_live_length`. Requiring a clean
// single-def reaching live component with at least one explicit `(REG_DEAD r)`
// on a non-frame, non-`USE`, non-call consumer distinguishes allocated
// cross-block pseudos from multi-def pseudos, direct hard-reg return/arg defs,
// and note-less `reload`-emitted rematerializations. For `symbol_ref`/`const`/
// `label_ref`/`const_int`, additionally require either `total_reads >= 2` or at
// least one read inside a live directed cycle (`loop.c:1708-1713`
// `move_movables`, `flow.c:2067` `loop_depth >= 2` -> `reg_n_refs >= 3`) so
// `local-alloc.c:1079` never substitutes and deletes the initializing insn.
bool IsSingleDefCrossBlockConstRegEquiv(const Stage0MemEquivContext& ctx, size_t s_def, int r,
                                        RegMask reg_m, const RtlExpr& dst, const RtlExpr& src,
                                        bool def_in_stolen_slot) {
  if (def_in_stolen_slot) return false;
  const bool is_fp_const_double =
      src.op == RtlOp::kConstDouble && src.mode == dst.mode &&
      (dst.mode == RtlMachineMode::kSf || dst.mode == RtlMachineMode::kDf);
  const bool is_si_void_const_double =
      src.op == RtlOp::kConstDouble && !ctx.df.gp64 && dst.mode == RtlMachineMode::kSi &&
      src.mode == RtlMachineMode::kNone && src.int_val < 0 && src.int_val_high == 0;
  const bool is_sym_or_const =
      (src.op == RtlOp::kSymbolRef || src.op == RtlOp::kConst || src.op == RtlOp::kLabelRef) &&
      (dst.mode == RtlMachineMode::kSi || (ctx.df.gp64 && dst.mode == RtlMachineMode::kDi)) &&
      (src.op == RtlOp::kLabelRef || src.mode == dst.mode);
  const bool is_const_int =
      src.op == RtlOp::kConstInt &&
      (dst.mode == RtlMachineMode::kSi || (ctx.df.gp64 && dst.mode == RtlMachineMode::kDi));
  if (!is_fp_const_double && !is_si_void_const_double && !is_sym_or_const && !is_const_int) {
    return false;
  }
  const bool valid_fpr = r >= 32 && r < 64 && (ctx.df.fp64 || (r & 1) == 0) &&
                         (!ctx.flags.flag_single_float || dst.mode == RtlMachineMode::kSf);
  const bool valid_gpr =
      ((r >= 2 && r <= 25) || (r == 30 && !ctx.layout.frame_pointer_needed)) &&
      (dst.mode != RtlMachineMode::kDf || ctx.df.gp64 || ((r & 1) == 0 && r <= 24));
  if (is_sym_or_const || is_const_int) {
    if (!valid_gpr) return false;
  } else if (!valid_fpr && !valid_gpr) {
    return false;
  }

  const size_t nb = ctx.cfg.rpo_blocks.size();
  const auto& b_steps = ctx.blk_bp->steps;
  const auto& b_esums = ctx.all_esums[ctx.b];
  const size_t ns = b_steps.size();
  if ((ctx.df.live_out[ctx.b] & reg_m) != reg_m) return false;
  if (ctx.cfg.rpo_blocks[ctx.b].successors.empty() &&
      ((ctx.df.live_at_exit & reg_m) != 0 ||
       (ctx.df.uses_epilogue_delay_at_exit[ctx.b] && (ctx.df.epilogue_delay.uses & reg_m) != 0))) {
    return false;
  }
  size_t total_reads = 0;
  bool saw_plain_move_or_call_read = false;
  auto is_plain_reg_copy_or_call = [](const HardRegElemSummary& es, const RtlExpr& pat) {
    if (es.is_call) return true;
    if (!pat.IsSet() || pat.children.size() != 2) return false;
    const RtlExpr& d = pat.SetDest();
    const RtlExpr& s = pat.SetSrc();
    const bool dst_reg_like =
        d.IsReg() || (d.op == RtlOp::kSubreg && !d.children.empty() && d.children[0].IsReg());
    const bool src_reg_like =
        s.IsReg() || (s.op == RtlOp::kSubreg && !s.children.empty() && s.children[0].IsReg());
    return dst_reg_like && src_reg_like;
  };
  for (size_t k = s_def + 1; k < ns; ++k) {
    if (b_steps[k].pn->pattern.op == RtlOp::kUse && (b_esums[k].uses & reg_m) != 0) return false;
    if (!ctx.IsStolenSlotIn(ctx.b, k) && (b_esums[k].uses & reg_m) != 0) {
      ++total_reads;
      if (is_plain_reg_copy_or_call(b_esums[k], b_steps[k].pn->pattern)) {
        saw_plain_move_or_call_read = true;
      }
    }
  }

  absl::btree_set<size_t> visited;
  absl::btree_set<size_t> pass_through;
  std::vector<size_t> queue;
  bool partial_or_back_to_def = false;
  auto enqueue_succs = [&](size_t from_b) {
    ForEachStage0CfgSucc(ctx.cfg.rpo_blocks[from_b], nb, [&](size_t succ) {
      const RegMask in_m = ctx.df.live_in[succ] & reg_m;
      if (in_m == 0) return;
      if (in_m != reg_m || succ == ctx.b) {
        partial_or_back_to_def = true;
        return;
      }
      if (visited.insert(succ).second) {
        queue.push_back(succ);
      }
    });
  };
  enqueue_succs(ctx.b);
  if (partial_or_back_to_def || visited.empty()) return false;

  bool saw_explicit_reg_dead = false;
  bool saw_unannotated_block_death = false;
  absl::btree_map<size_t, size_t> reads_by_block;
  std::vector<std::pair<size_t, size_t>> annulled_slot_read_edges;
  std::vector<size_t> stolen_slot_dup_preds;
  for (size_t qi = 0; qi < queue.size(); ++qi) {
    const size_t u = queue[qi];
    const Stage0BlockParsed& ubp = ctx.BlockParsed(u);
    const auto& ues = ctx.all_esums[u];
    const size_t uns = ubp.steps.size();
    // Record any block `pb` whose stolen delay slot duplicates `u[0]` while
    // reading `reg_m` (`reorg.c:3258-3760`): once Stage 1 un-steals that slot,
    // `pb` feeds `reg_m` into `u`, which violates single-def iff `pb` is
    // outside `{ctx.b} U pass_through`.
    if (!ubp.steps.empty() && ctx.cfg.rpo_blocks[u].successors.size() == 1) {
      const size_t next_b = ctx.cfg.rpo_blocks[u].successors[0];
      if (next_b < nb) {
        const RtlExpr& u_first_pat = ubp.steps[0].pn->pattern;
        for (size_t pb : ctx.block_preds[next_b]) {
          const size_t pns = ctx.all_bp[pb].steps.size();
          if (pb != u && pns >= 2 && ctx.all_bp[pb].steps[pns - 2].in_slot &&
              ctx.IsStolenSlotIn(pb, pns - 2) && (ctx.all_esums[pb][pns - 2].uses & reg_m) != 0 &&
              ctx.all_bp[pb].steps[pns - 2].pn->pattern == u_first_pat) {
            stolen_slot_dup_preds.push_back(pb);
          }
        }
      }
    }

    size_t u_dead = uns;
    bool u_bad = false;
    ctx.FindUniqueDeathInBlock(u, 0, r, reg_m, &u_dead, &u_bad);
    if (u_bad) {
      // Mirrors `reload1.c:5641-6486`: when a GPR-resident FP pseudo (`r < 32`)
      // is input-reloaded into an FPR scratch `(set (reg:M r2) (reg:M r))`,
      // `reload` leaves `(REG_DEAD (reg:M r))` on the subsequent consumer of
      // `r2` rather than on the cross-bank move itself.
      bool cross_bank_dead_ok = false;
      if (r < 32 && (dst.mode == RtlMachineMode::kSf || dst.mode == RtlMachineMode::kDf)) {
        for (size_t k = 0; k < uns; ++k) {
          if (ctx.IsStolenSlotIn(u, k)) continue;
          if (ues[k].is_call && (ues[k].uses & reg_m) != 0) break;
          if ((ues[k].defs & reg_m) != 0) break;
          if (ubp.steps[k].pn->pattern.op == RtlOp::kUse && (ues[k].uses & reg_m) != 0) break;
          if ((ues[k].uses & reg_m) != 0 && (ctx.all_live_after[u][k] & reg_m) == 0) {
            const RtlExpr& kpat = ubp.steps[k].pn->pattern;
            if (kpat.IsSet() && kpat.SetDest().IsHardReg() && !kpat.SetDest().flags.integrated &&
                kpat.SetDest().RegNo() >= 32 && kpat.SetDest().RegNo() < 64 &&
                kpat.SetDest().mode == dst.mode && kpat.SetSrc().IsHardReg() &&
                !kpat.SetSrc().IsArgPointerReg() && kpat.SetSrc().RegNo() == r &&
                kpat.SetSrc().mode == dst.mode) {
              const RegMask r2_m =
                  HardRegBitMask(kpat.SetDest().RegNo(), dst.mode, ctx.df.gp64, ctx.df.fp64);
              for (size_t m = k + 1; m < uns; ++m) {
                if (ctx.IsStolenSlotIn(u, m)) continue;
                if (ues[m].is_call) break;
                if ((ues[m].uses & r2_m) != 0 && !ctx.IsPostUeqFrameStep(u, m) &&
                    ubp.steps[m].pn->pattern.op != RtlOp::kUse &&
                    HasRegNote(ubp.steps[m].pn->reg_notes, RtlMachineMode::kRegDead, r)) {
                  cross_bank_dead_ok = true;
                  saw_explicit_reg_dead = true;
                  break;
                }
                if ((ues[m].defs & (r2_m | reg_m)) != 0) break;
              }
            }
            break;
          }
        }
      }
      if (!cross_bank_dead_ok) return false;
      continue;
    }
    const size_t scan_limit = (u_dead < uns) ? (u_dead + 1) : uns;
    for (size_t k = 0; k < scan_limit; ++k) {
      if (ubp.steps[k].pn->pattern.op == RtlOp::kUse && (ues[k].uses & reg_m) != 0) return false;
      if (ctx.IsStolenSlotIn(u, k) && ubp.seq_head_wraps[ubp.steps[k].insn_idx].flags.unchanging &&
          (ues[k].defs & reg_m) != 0) {
        // Mirrors `reorg.c:1178, 1209, 1522`: an annulled branch-likely delay
        // slot absorbed from the taken target that writes `reg_m` while `reg_m`
        // is live (read-modify-write or live-in to `target_b`) is a second def
        // of the same pseudo (`reg_n_sets >= 2`), never a single-def `REG_EQUIV`.
        const auto& succs = ctx.cfg.rpo_blocks[u].successors;
        const size_t target_b =
            (succs.size() == 1)
                ? succs[0]
                : (succs.size() == 2 ? (succs[0] == u + 1 ? succs[1] : succs[0]) : nb);
        if ((ues[k].uses & reg_m) != 0 ||
            (target_b < nb && (ctx.df.live_in[target_b] & reg_m) != 0)) {
          return false;
        }
      }
      if ((ues[k].uses & reg_m) == 0) continue;
      if (!ctx.IsStolenSlotIn(u, k)) {
        ++total_reads;
        if (is_plain_reg_copy_or_call(ues[k], ubp.steps[k].pn->pattern)) {
          saw_plain_move_or_call_read = true;
        }
        if (!ues[k].is_call) {
          ++reads_by_block[u];
        }
      } else if (!ues[k].is_call && ubp.seq_head_wraps[ubp.steps[k].insn_idx].flags.unchanging) {
        // Mirrors `reorg.c:1178, 1209, 1522` (`INSN_ANNULLED_BRANCH_P` +
        // `INSN_FROM_TARGET_P`): when `fill_slots_from_thread` absorbs the sole
        // instruction of a taken target block into an annulled branch-likely
        // delay slot (not duplicated at `target_b[0]`), that read executes
        // strictly along the taken edge `u -> target_b`.
        const auto& succs = ctx.cfg.rpo_blocks[u].successors;
        size_t target_b = nb;
        if (succs.size() == 1) {
          target_b = succs[0];
        } else if (succs.size() == 2) {
          target_b = (succs[0] == u + 1) ? succs[1] : succs[0];
        }
        if (target_b < nb &&
            (ctx.BlockParsed(target_b).steps.empty() ||
             ctx.BlockParsed(target_b).steps[0].pn->pattern != ubp.steps[k].pn->pattern)) {
          ++total_reads;
          if (is_plain_reg_copy_or_call(ues[k], ubp.steps[k].pn->pattern)) {
            saw_plain_move_or_call_read = true;
          }
          annulled_slot_read_edges.emplace_back(u, target_b);
        }
      }
    }
    if (u_dead < uns) {
      if (ctx.IsPostUeqFrameStep(u, u_dead) || ubp.steps[u_dead].pn->pattern.op == RtlOp::kUse ||
          (ues[u_dead].uses & reg_m) == 0) {
        return false;
      }
      const bool explicit_dead =
          ubp.steps[u_dead].in_slot
              ? (CountConstZeroRegDeadNotes(ubp.steps[u_dead].pn->reg_notes) > 0 ||
                 HasRegNote(ubp.steps[u_dead].pn->reg_notes, RtlMachineMode::kRegDead, r))
              : HasRegNote(ubp.steps[u_dead].pn->reg_notes, RtlMachineMode::kRegDead, r);
      if (explicit_dead) {
        saw_explicit_reg_dead = true;
      } else {
        saw_unannotated_block_death = true;
      }
      continue;
    }
    if (ctx.cfg.rpo_blocks[u].successors.empty() &&
        ((ctx.df.live_at_exit & reg_m) != 0 ||
         (ctx.df.uses_epilogue_delay_at_exit[u] && (ctx.df.epilogue_delay.uses & reg_m) != 0))) {
      return false;
    }
    const RegMask out_m = ctx.df.live_out[u] & reg_m;
    if (out_m == reg_m) {
      pass_through.insert(u);
      enqueue_succs(u);
      if (partial_or_back_to_def) return false;
    } else if (out_m != 0) {
      return false;
    }
  }

  // Mirrors `loop.c:1708-1713` (`move_movables`), `cse.c:6497-6505, 6923-6935`,
  // and `local-alloc.c:1029-1082`: a loop-hoisted constant live around a real
  // directed cycle in `pass_through` dies silently on loop-exit edges (so
  // `saw_explicit_reg_dead` is false) and receives `loop_depth >= 2` ref weight
  // (`reg_n_refs >= 3`) in `flow.c`. Distinguish real directed cycles from
  // acyclic diamond DAGs by requiring exact self-reachability in `pass_through`.
  auto reaches_in_pass_through = [&](size_t from, size_t goal) -> bool {
    if (from == goal) return true;
    absl::btree_set<size_t> seen;
    std::vector<size_t> bfs;
    seen.insert(from);
    bfs.push_back(from);
    for (size_t bi = 0; bi < bfs.size(); ++bi) {
      bool hit = false;
      ForEachStage0CfgSucc(ctx.cfg.rpo_blocks[bfs[bi]], nb, [&](size_t succ) {
        if (succ == goal) {
          hit = true;
        } else if (pass_through.contains(succ) && seen.insert(succ).second) {
          bfs.push_back(succ);
        }
      });
      if (hit) return true;
    }
    return false;
  };
  size_t reads_in_cycle = 0;
  for (size_t start : pass_through) {
    const auto rit = reads_by_block.find(start);
    if (rit == reads_by_block.end() || rit->second == 0) {
      continue;
    }
    bool on_cycle = false;
    ForEachStage0CfgSucc(ctx.cfg.rpo_blocks[start], nb, [&](size_t succ) {
      if (!on_cycle && pass_through.contains(succ) && reaches_in_pass_through(succ, start)) {
        on_cycle = true;
      }
    });
    if (on_cycle) {
      reads_in_cycle += rit->second;
    }
  }
  for (const auto& [edge_u, edge_target] : annulled_slot_read_edges) {
    if (pass_through.contains(edge_u) && pass_through.contains(edge_target) &&
        reaches_in_pass_through(edge_target, edge_u)) {
      ++reads_in_cycle;
    }
  }
  // Mirrors `toplev.c:2857-2905, 3020-3035`, `cse.c:6497-6505, 6923-6935`,
  // `loop.c:1708-1713, 1856` (`move_movables`), `config/mips/mips.c:416-436`
  // (`large_int`), `config/mips/mips.c:696-740` (`arith_operand`), and
  // `local-alloc.c:1024-1105`: at `-O1+`, `cse1` attaches `REG_EQUAL` to every
  // single-set constant load before `loop`, `move_movables` preserves/attaches
  // `REG_EQUAL` when hoisting loop invariants, and `update_equiv_regs` promotes
  // single-def pseudos to `REG_EQUIV`. Furthermore, under `-O1`
  // (`!RunsSched1()`, where `sched1` has not split `large_int` into 2-set
  // `lui+ori`), a cross-block `large_int` (`(val & 0xffff) != 0` and
  // `< -32768 || > 65535`) whose consumer is not a plain register move or call
  // cannot be replaced by `local-alloc.c:1079-1105` (`validate_replace_rtx`)
  // and keeps its `REG_EQUIV` even when `total_reads == 1`.
  const bool loop_carried_const = (reads_in_cycle >= 1 && !saw_unannotated_block_death);
  const bool unreplaceable_large_const_int =
      !ctx.flags.RunsSched1() && is_const_int && (src.int_val & 0xffff) != 0 &&
      (src.int_val < -32768 || src.int_val > 65535) && total_reads >= 1 &&
      !saw_plain_move_or_call_read && saw_explicit_reg_dead;
  if (!saw_explicit_reg_dead && !loop_carried_const) return false;
  if ((is_sym_or_const || is_const_int) && total_reads < 2 && !loop_carried_const &&
      !unreplaceable_large_const_int) {
    return false;
  }
  // Single-def reaching-definition check (`local-alloc.c:1021`): no block
  // outside `{ctx.b} U pass_through` may feed `reg_m` live-out into any block
  // of `visited`, nor via an un-stolen duplicate delay slot.
  for (size_t pb : stolen_slot_dup_preds) {
    if (pb != ctx.b && !pass_through.contains(pb)) {
      return false;
    }
  }
  for (size_t u : visited) {
    for (size_t pred : ctx.block_preds[u]) {
      if ((ctx.df.live_out[pred] & reg_m) != 0 && pred != ctx.b && !pass_through.contains(pred)) {
        return false;
      }
    }
  }
  return true;
}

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
        if (IsStage0CompatibleEquivStore(j_set, r, dst, init_src)) {
          const RtlExpr subst_dest =
              ctx.SubstituteSpilledBaseAcrossPredJoin(ctx.b, succ_b, j_dead, j_set->SetDest());
          if ((is_eager_split_ft ||
               ctx.CanJoinStoreBeCrossJumpedIntoPreds(succ_b, j_dead, r, dst, reg_m,
                                                      j_set->SetDest(), subst_dest)) &&
              ctx.ValidateEquivMem(effective_init_s, ns, effective_init_m, subst_dest) &&
              ctx.ValidateEquivMemInBlock(succ_b, 0, j_dead, effective_init_m, subst_dest,
                                          /*allow_single_step_at_start=*/true) &&
              (effective_init_s + 1 >= ns ||
               !ctx.MemrefUsedBetween(subst_dest, effective_init_s, ns - 1)) &&
              !ctx.MemrefUsedInBlockRange(succ_b, subst_dest, 0, j_dead)) {
            if (effective_init_s == s_def && src.op == RtlOp::kMem && src.mode == dst.mode &&
                !ctx.IsSpillOrCsMem(src) && ctx.ValidateEquivMem(s_def, ns, reg_m, src) &&
                ctx.ValidateEquivMemInBlock(succ_b, 0, j_dead, reg_m, src,
                                            /*allow_single_step_at_start=*/true)) {
              ctx.PrependRegEquiv(s_def,
                                  ctx.SubstituteSpilledBaseInEquivMemNote(ctx.b, s_def, src));
            }
            ctx.PrependRegEquiv(effective_init_s,
                                UneliminateStage0MemForNoteIfNeeded(
                                    subst_dest, steps[effective_init_s].pn->pattern, ctx.layout));
            return;
          }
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
  // Case 1e: Cross-block single-def constant load (`cse.c:6497-6505,
  // 6923-6935`, `local-alloc.c:1019-1082`).
  if (effective_init_s == s_def &&
      IsSingleDefCrossBlockConstRegEquiv(ctx, s_def, r, reg_m, dst, src, def_in_stolen_slot)) {
    ctx.PrependRegEquiv(s_def, src);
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
        // Mirrors `reorg.c:3026-3100, 3508-3645` (`fill_simple_delay_slots` vs
        // `fill_slots_from_thread`): a branch reading `reg_m` (`head_reads_def`)
        // or marked `INSN_ANNULLED_BRANCH_P` (`head_is_annulled`) cannot have
        // pulled `s_def` from before the branch in `ctx.b`; `s_def` was stolen
        // from `ft_b` (possibly past independent instructions like a constant
        // setup or disjoint store), so `s_def` and `ft_dead` share basic block
        // `ft_b` during `local-alloc.c:990-1055` (`update_equiv_regs`).
        const bool head_reads_def = (esums[s_def + 1].uses & reg_m) != 0;
        const bool head_is_annulled =
            ctx.blk_bp->seq_head_wraps[steps[s_def].insn_idx].flags.unchanging;
        // Mirrors `reorg.c:3508-3645, 3674-3697` (`fill_slots_from_thread`,
        // `mostly_true_jump`): on a forward `eq` branch (`mostly_false_fwd`),
        // `fill_eager_delay_slots` scans `ft_b` past ineligible/branch-reading
        // prefix insns (such as a load overwriting the branch condition reg) to
        // steal `s_def` ahead of its `ft_b` consumer.
        bool stolen_past_ft_prefix = false;
        if (!head_reads_def && !head_is_annulled && target_b > ctx.b &&
            !ctx.cfg.rpo_blocks[ft_b].has_label) {
          const RtlExpr& br_pat = steps[s_def + 1].pn->pattern;
          const bool is_eq_branch = br_pat.IsSet() && br_pat.SetDest().op == RtlOp::kPc &&
                                    br_pat.SetSrc().op == RtlOp::kIfThenElse &&
                                    !br_pat.SetSrc().children.empty() &&
                                    br_pat.SetSrc().children[0].op == RtlOp::kEq;
          if (is_eq_branch) {
            const auto& ft_bp = ctx.all_bp[ft_b];
            const auto& ft_esums = ctx.all_esums[ft_b];
            const RegMask br_uses = esums[s_def + 1].uses;
            const RegMask def_regs = esums[s_def].uses | reg_m;
            bool prefix_ok = true;
            for (size_t k = 0; k < ft_bp.steps.size() && k < ft_esums.size(); ++k) {
              const RtlExpr& kp = ft_bp.steps[k].pn->pattern;
              if (kp.op == RtlOp::kNote || kp.op == RtlOp::kCodeLabel || kp.op == RtlOp::kBarrier ||
                  kp.op == RtlOp::kUse || kp.op == RtlOp::kClobber) {
                continue;
              }
              if ((ft_esums[k].uses & reg_m) != 0) {
                stolen_past_ft_prefix = prefix_ok;
                break;
              }
              if (ft_esums[k].is_call || IsAnyControlTransferPattern(kp) ||
                  (ft_esums[k].defs & def_regs) != 0) {
                prefix_ok = false;
                break;
              }
              const bool is_load = kp.IsSet() && kp.children.size() == 2 && kp.SetSrc().IsMem();
              if (!is_load && (ft_esums[k].defs & br_uses) == 0) {
                prefix_ok = false;
                break;
              }
            }
          }
        }
        if (IsStage0FirstFtStepReadsMask(ctx.all_bp[ft_b], ctx.all_esums[ft_b], reg_m) ||
            head_reads_def || head_is_annulled || stolen_past_ft_prefix) {
          size_t ft_dead = 0;
          bool ft_bad = false;
          ctx.FindUniqueDeathInBlock(ft_b, 0, r, reg_m, &ft_dead, &ft_bad);
          if (ft_bad || ft_dead < ctx.all_bp[ft_b].steps.size()) {
            if (!ft_bad) {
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
                                                         j_set->SetDest(), j_set->SetDest(),
                                                         /*skip_pred=*/ft_b) &&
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
              ctx.CanJoinStoreBeCrossJumpedIntoPreds(ft_b, j_dead, r, dst, reg_m, j_set->SetDest(),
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

// Mirrors `function.c:3817-3833` (`assign_parms`), `local-alloc.c:1051-1116,
// 2158-2182` (`update_equiv_regs`, `find_free_reg`), and `reload1.c:658-675,
// 1918, 3445-3508, 3690-3694, 5641` (`order_regs_for_reload`): an unmodified
// incoming caller stack argument (`off >= post_reload_tsize + 16`) whose `B0`
// init insn was deleted (`reload1.c:1918`) and that is only loaded in `b > 0`
// into either (1) a proven reload spill register (`proven_spill_offsets` load
// destination), or (2) a function-wide zero-use call-used GPR (never live
// across block boundaries or defined outside incoming-arg loads) while a
// strictly lower function-used call-used GPR is free across `[s_def .. s_dead]`
// (proving `reload1.c:3690-3694`, not `local-alloc.c:2158-2182`, chose `r`),
// is a spilled `reg_equiv_mem` reload, not a Rule-B `REG_EQUIV` pseudo.
// Mirrors `function.c:3803-3835` (`assign_parms`), `optabs.c:expand_unop`
// (`emit_no_conflict_block`), `combine.c:920-923` (`REG_NO_CONFLICT`),
// `local-alloc.c:1079-1082, 2158-2182` (`update_equiv_regs`, `find_free_reg`),
// and `reload1.c:1917-1929, 3445-3508`: in `B0` on GP32, an unmodified
// `SImode` incoming stack parameter starts as a `REG_EQUIV` pseudo at the top
// of `B0` in ascending `argp` offset order, and neither `combine`
// (`REG_NO_CONFLICT`) nor `update_equiv_regs` (`reg_basic_block == 0`) can
// fold its `MEM` directly into a `zero_extend:DI` low-word subreg copy.
// When the load appears strictly out of `assign_parms` offset order inside
// `(clobber (reg:DI P))[REG_LIBCALL]; (set (subreg:SI (reg:DI P) 1) (mem:SI
// [elim+ioff])); (set (subreg:SI (reg:DI P) 0) (const_int 0))` and the first
// free caller-saved GPR over `[first_b0_arg_step .. s - 1]` is a proven spill
// register, `reload` evicted that `REG_EQUIV` pseudo and left `(REG_DEAD
// (mem:SI ...))` directly on `s`.
bool IsStage0B0SpilledNoConflictZextDiArgLoad(
    const RtlControlFlowGraph& cfg, const HardRegDataflowResult& df,
    const Stage0MemEquivLayout& layout, const Stage0BlockParsed& b0_bp, size_t s, const RtlExpr* ss,
    const RtlExpr& expr, int64_t ioff, size_t first_b0_arg_step, int64_t max_earlier_b0_arg_off,
    RegMask spill_load_regs, const absl::btree_set<int64_t>& proven_spill_offsets,
    const absl::btree_set<int64_t>& addr_taken_incoming_offsets, uint8_t* b0_live_computed,
    std::vector<HardRegElemSummary>* b0_esums, std::vector<HardRegMask>* b0_live_after) {
  if (df.gp64 || proven_spill_offsets.empty() || spill_load_regs == 0 ||
      expr.mode != RtlMachineMode::kSi || layout.written_incoming_offsets.contains(ioff) ||
      expr.flags.in_struct || expr.flags.volatil || addr_taken_incoming_offsets.contains(ioff) ||
      ss == nullptr || &ss->SetSrc() != &expr || first_b0_arg_step >= s ||
      ioff >= max_earlier_b0_arg_off || s == 0 || s + 1 >= b0_bp.steps.size()) {
    return false;
  }
  const RtlExpr& dst = ss->SetDest();
  int pair_hr = -1;
  bool is_zext_pair = false;
  if (dst.IsSubreg() && dst.mode == RtlMachineMode::kSi && dst.int_val == 1 &&
      dst.children.size() == 1 && dst.children[0].IsHardReg() &&
      dst.children[0].mode == RtlMachineMode::kDi && !dst.children[0].flags.integrated && s > 0) {
    pair_hr = dst.children[0].RegNo();
    const RtlPatternAndNotes& prev_pn = *b0_bp.steps[s - 1].pn;
    const bool prev_is_libcall_clobber =
        prev_pn.pattern.op == RtlOp::kClobber && prev_pn.pattern.children.size() == 1 &&
        prev_pn.pattern.children[0].IsHardReg() &&
        prev_pn.pattern.children[0].mode == RtlMachineMode::kDi &&
        prev_pn.pattern.children[0].RegNo() == pair_hr &&
        std::any_of(prev_pn.reg_notes.begin(), prev_pn.reg_notes.end(),
                    [](const RtlRegNote& n) { return n.kind == RtlMachineMode::kRegLibcall; });
    const RtlExpr& next_pat = b0_bp.steps[s + 1].pn->pattern;
    const bool next_is_hi_zero =
        next_pat.IsSet() && next_pat.SetDest().IsSubreg() &&
        next_pat.SetDest().mode == RtlMachineMode::kSi && next_pat.SetDest().int_val == 0 &&
        next_pat.SetDest().children.size() == 1 && next_pat.SetDest().children[0].IsHardReg() &&
        next_pat.SetDest().children[0].mode == RtlMachineMode::kDi &&
        next_pat.SetDest().children[0].RegNo() == pair_hr && next_pat.SetSrc().IsConstInt() &&
        next_pat.SetSrc().int_val == 0;
    is_zext_pair = prev_is_libcall_clobber && next_is_hi_zero;
  } else if (dst.IsHardReg() && !dst.flags.integrated && dst.mode == RtlMachineMode::kSi &&
             dst.RegNo() >= 3 && dst.RegNo() <= 25 && (dst.RegNo() & 1) == 1) {
    pair_hr = dst.RegNo() - 1;
    const RtlExpr& next_pat = b0_bp.steps[s + 1].pn->pattern;
    const bool next_is_hi_zero = next_pat.IsSet() && next_pat.SetDest().IsHardReg() &&
                                 !next_pat.SetDest().flags.integrated &&
                                 next_pat.SetDest().mode == RtlMachineMode::kSi &&
                                 next_pat.SetDest().RegNo() == pair_hr &&
                                 next_pat.SetSrc().IsConstInt() && next_pat.SetSrc().int_val == 0;
    if (next_is_hi_zero) {
      if (*b0_live_computed == 0) {
        ComputeStage0BlockLiveAfterSteps(cfg, df, /*b=*/0, b0_bp, b0_esums, b0_live_after);
        *b0_live_computed = 1;
      }
      const RegMask pair_m = (RegMask{1} << pair_hr) | (RegMask{1} << (pair_hr + 1));
      for (size_t k = s + 2; k < b0_bp.steps.size(); ++k) {
        if (Stage0InsnReadsHardRegDiPair(b0_bp.steps[k].pn->pattern, pair_hr)) {
          is_zext_pair = true;
          break;
        }
        if (((*b0_esums)[k].defs & pair_m) != 0 || (*b0_esums)[k].is_call ||
            IsAnyControlTransferPattern(b0_bp.steps[k].pn->pattern)) {
          break;
        }
      }
    }
  }
  if (!is_zext_pair) return false;
  if (*b0_live_computed == 0) {
    ComputeStage0BlockLiveAfterSteps(cfg, df, /*b=*/0, b0_bp, b0_esums, b0_live_after);
    *b0_live_computed = 1;
  }
  RegMask busy = (first_b0_arg_step > 0) ? (*b0_live_after)[first_b0_arg_step - 1] : df.live_in[0];
  for (size_t k = first_b0_arg_step; k < s; ++k) {
    if ((*b0_esums)[k].is_call) return false;
    busy |= (*b0_esums)[k].uses | (*b0_esums)[k].defs;
  }
  // Mirrors `local-alloc.c:2103-2104, 2119-2129, 2158-2182`: MIPS does not
  // define `REG_ALLOC_ORDER`, so `find_free_reg` scans GPRs in ascending
  // register-number order `2..15`, `16..23`, `24..25`.
  static constexpr int kMipsLocalAllocGprOrder[] = {2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13,
                                                    14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25};
  int first_free_gpr = -1;
  for (int r : kMipsLocalAllocGprOrder) {
    if ((busy & (RegMask{1} << r)) == 0) {
      first_free_gpr = r;
      break;
    }
  }
  return first_free_gpr >= 0 && (spill_load_regs & (RegMask{1} << first_free_gpr)) != 0;
}

absl::btree_set<int64_t> CollectStage0SpilledIncomingArgOffsets(
    const RtlControlFlowGraph& cfg, const HardRegDataflowResult& df,
    const Stage0MemEquivLayout& layout, const std::vector<Stage0BlockParsed>& bp, bool found_b0_sp,
    size_t b0_sp_step, const absl::btree_set<size_t>& prologue_save_steps,
    const absl::btree_set<int64_t>& proven_spill_offsets) {
  absl::btree_set<int64_t> result;
  if (layout.post_reload_tsize <= 0) return result;
  auto is_call_used_gpr = [](int r) { return (r >= 2 && r <= 15) || r == 24 || r == 25; };

  RegMask spill_load_regs = 0;
  RegMask all_boundary_live = 0;
  RegMask func_used_gprs = 0;
  RegMask non_incoming_def_regs = 0;
  absl::btree_set<int64_t> addr_taken_incoming_offsets;
  for (size_t b = 0; b < bp.size(); ++b) {
    if (b < df.live_in.size()) all_boundary_live |= df.live_in[b];
    if (b < df.live_out.size()) all_boundary_live |= df.live_out[b];
  }
  for (size_t b = 0; b < bp.size(); ++b) {
    for (size_t s = 0; s < bp[b].steps.size(); ++s) {
      const RtlExpr& root = bp[b].steps[s].pn->pattern;
      auto walk_addr_taken = [&](const auto& self, const RtlExpr& n, bool in_mem_addr) -> void {
        if (n.op == RtlOp::kMem && n.children.size() == 1) {
          self(self, n.children[0], /*in_mem_addr=*/true);
          return;
        }
        if (!in_mem_addr && n.op == RtlOp::kPlus && n.children.size() == 2 &&
            n.children[0].IsHardReg() && !n.children[0].IsArgPointerReg() &&
            n.children[0].RegNo() == layout.elim_to_reg && n.children[1].IsConstInt() &&
            n.children[1].int_val >= layout.post_reload_tsize + 16) {
          addr_taken_incoming_offsets.insert(n.children[1].int_val);
        }
        for (const RtlExpr& ch : n.children) self(self, ch, in_mem_addr);
      };
      walk_addr_taken(walk_addr_taken, root, /*in_mem_addr=*/false);
      const RtlExpr* ss = ExtractStage0SingleSet(root);
      int64_t off = 0;
      int sz = 0;
      if (!(b == 0 && ((found_b0_sp && s <= b0_sp_step) || prologue_save_steps.contains(s))) &&
          ss != nullptr && ss->SetDest().IsHardReg() && !ss->SetDest().flags.integrated &&
          ExtractStage0ElimBaseMemOffset(ss->SetSrc(), layout.elim_to_reg, &off, &sz) &&
          proven_spill_offsets.contains(off)) {
        spill_load_regs |=
            HardRegBitMask(ss->SetDest().RegNo(), ss->SetDest().mode, df.gp64, df.fp64);
      }
      const bool is_incoming_load =
          ss != nullptr && ss->SetDest().IsHardReg() && !ss->SetDest().flags.integrated &&
          ss->SetSrc().op == RtlOp::kMem && !ss->SetSrc().flags.in_struct &&
          !ss->SetSrc().flags.volatil && ss->SetDest().mode == ss->SetSrc().mode &&
          ExtractStage0ElimBaseMemOffset(ss->SetSrc(), layout.elim_to_reg, &off, &sz) &&
          off >= layout.post_reload_tsize + 16 && !layout.written_incoming_offsets.contains(off) &&
          (b > 0 || (all_boundary_live & HardRegBitMask(ss->SetDest().RegNo(), ss->SetDest().mode,
                                                        df.gp64, df.fp64)) == 0);
      root.Visit([&](const RtlExpr& n) {
        if (n.IsHardReg() && !n.IsArgPointerReg() && is_call_used_gpr(n.RegNo())) {
          func_used_gprs |= HardRegBitMask(n.RegNo(), n.mode, df.gp64, df.fp64);
        }
      });
      if (!is_incoming_load) {
        if (ss != nullptr && ss->SetDest().IsHardReg() && !ss->SetDest().flags.integrated) {
          non_incoming_def_regs |=
              HardRegBitMask(ss->SetDest().RegNo(), ss->SetDest().mode, df.gp64, df.fp64);
        } else if (root.op == RtlOp::kParallel) {
          for (const RtlExpr& ch : root.children) {
            if ((ch.IsSet() || ch.op == RtlOp::kClobber) && !ch.children.empty() &&
                ch.children[0].IsHardReg() && !ch.children[0].IsArgPointerReg()) {
              non_incoming_def_regs |=
                  HardRegBitMask(ch.children[0].RegNo(), ch.children[0].mode, df.gp64, df.fp64);
            }
          }
        }
      }
    }
  }
  func_used_gprs |= all_boundary_live;

  std::vector<uint8_t> block_live_computed(bp.size(), 0);
  std::vector<std::vector<HardRegElemSummary>> block_esums(bp.size());
  std::vector<std::vector<HardRegMask>> block_live_after(bp.size());
  auto is_zero_use_gpr_spill_reload = [&](size_t b, size_t s_def, int r,
                                          RtlMachineMode mode) -> bool {
    if (!is_call_used_gpr(r) || MipsHardRegNregs(r, mode, df.gp64, df.fp64) != 1) return false;
    const RegMask rm = HardRegBitMask(r, mode, df.gp64, df.fp64);
    if ((all_boundary_live & rm) != 0 || (non_incoming_def_regs & rm) != 0) return false;
    if (!block_live_computed[b]) {
      ComputeStage0BlockLiveAfterSteps(cfg, df, b, bp[b], &block_esums[b], &block_live_after[b]);
      block_live_computed[b] = true;
    }
    const auto& esums = block_esums[b];
    const auto& live_after = block_live_after[b];
    const size_t ns = bp[b].steps.size();
    if (s_def + 1 >= ns) return false;
    size_t s_dead = ns;
    for (size_t k = s_def + 1; k < ns; ++k) {
      if (esums[k].is_call) return false;
      if ((esums[k].uses & rm) != 0 && (live_after[k] & rm) == 0) {
        s_dead = k;
        break;
      }
      if ((esums[k].defs & rm) != 0) return false;
    }
    if (s_dead >= ns) return false;
    const RegMask live_before_def = (s_def > 0) ? live_after[s_def - 1] : df.live_in[b];
    for (int lo = 2; lo < r; ++lo) {
      if (!is_call_used_gpr(lo)) continue;
      const RegMask lo_m = RegMask{1} << lo;
      if ((func_used_gprs & lo_m) == 0 || (live_before_def & lo_m) != 0) continue;
      if (std::none_of(esums.begin() + static_cast<ptrdiff_t>(s_def),
                       esums.begin() + static_cast<ptrdiff_t>(s_dead + 1),
                       [&](const HardRegElemSummary& es) {
                         return es.is_call || ((es.uses | es.defs) & lo_m) != 0;
                       })) {
        return true;
      }
    }
    return false;
  };

  // Mirrors `function.c:3803-3835` (`assign_parms`), `combine.c:924-929`,
  // `sched.c:2251-2257`, `local-alloc.c:1079-1082` (`update_equiv_regs`), and
  // `reload1.c:658, 1917-1929`: in `B0`, an unmodified scalar incoming stack
  // parameter starts as a `REG_EQUIV` pseudo before any call, and neither
  // `combine`, `sched1`, nor `update_equiv_regs` (`reg_basic_block[r] == 0`)
  // can relocate its `MEM` load past a `CALL_INSN`. Hence a load referenced in
  // `B0` only after the first `CALL_INSN` (and its pre-call delay slot) is a
  // spilled `reg_equiv_mem` pseudo retaining `(REG_DEAD (mem ...))`.
  size_t first_call_end_in_b0 = bp.empty() ? 0 : bp[0].steps.size();
  if (!bp.empty()) {
    for (size_t s = 0; s < bp[0].steps.size(); ++s) {
      if (IsCallPattern(bp[0].steps[s].pn->pattern)) {
        first_call_end_in_b0 = s + 1;
        if (bp[0].steps[s].is_seq && !bp[0].steps[s].in_slot && s + 1 < bp[0].steps.size() &&
            bp[0].steps[s + 1].is_seq && bp[0].steps[s + 1].in_slot) {
          first_call_end_in_b0 = s + 2;
        }
        break;
      }
    }
  }

  absl::btree_set<int64_t> candidates;
  absl::btree_set<int64_t> disqualified;
  absl::btree_map<int64_t, int> max_access_size;
  size_t first_b0_arg_step = bp.empty() ? 0 : bp[0].steps.size();
  int64_t max_earlier_b0_arg_off = -1;
  for (size_t b = 0; b < bp.size(); ++b) {
    for (size_t s = 0; s < bp[b].steps.size(); ++s) {
      const RtlExpr& root = bp[b].steps[s].pn->pattern;
      const RtlExpr* ss = ExtractStage0SingleSet(root);
      const bool is_b0_post_call = (b == 0 && s >= first_call_end_in_b0);
      auto walk = [&](const auto& self, const RtlExpr& expr) -> void {
        if (expr.op == RtlOp::kMem && expr.children.size() == 1) {
          int64_t ioff = 0;
          int isz = 0;
          if (ExtractStage0ElimBaseMemOffset(expr, layout.elim_to_reg, &ioff, &isz) &&
              ioff >= layout.post_reload_tsize + 16) {
            if (auto sit = max_access_size.find(ioff);
                sit == max_access_size.end() || isz > sit->second) {
              max_access_size[ioff] = isz;
            }
            const bool is_fp_mode =
                expr.mode == RtlMachineMode::kSf || expr.mode == RtlMachineMode::kDf;
            if (b == 0 && IsStage0B0SpilledNoConflictZextDiArgLoad(
                              cfg, df, layout, bp[0], s, ss, expr, ioff, first_b0_arg_step,
                              max_earlier_b0_arg_off, spill_load_regs, proven_spill_offsets,
                              addr_taken_incoming_offsets, &block_live_computed[0], &block_esums[0],
                              &block_live_after[0])) {
              candidates.insert(ioff);
            } else if (layout.written_incoming_offsets.contains(ioff) || expr.flags.in_struct ||
                       expr.flags.volatil || (layout.float_store && is_fp_mode) || ss == nullptr ||
                       &ss->SetSrc() != &expr || !ss->SetDest().IsHardReg() ||
                       ss->SetDest().flags.integrated || ss->SetDest().mode != expr.mode) {
              disqualified.insert(ioff);
            } else if (is_b0_post_call) {
              candidates.insert(ioff);
            } else {
              if (b == 0) {
                first_b0_arg_step = std::min(first_b0_arg_step, s);
                max_earlier_b0_arg_off = std::max(max_earlier_b0_arg_off, ioff);
              }
              const int dr = ss->SetDest().RegNo();
              const RtlMachineMode dm_mode = ss->SetDest().mode;
              const RegMask dm = HardRegBitMask(dr, dm_mode, df.gp64, df.fp64);
              const bool is_spill_reg = (dm != 0 && (dm & spill_load_regs) == dm) ||
                                        is_zero_use_gpr_spill_reload(b, s, dr, dm_mode);
              // Mirrors `reload1.c:5641-6639` + `config/mips/mips.md:3037-3539`:
              // a load from an incoming stack argument into a spill register
              // whose sole consumer is an output-reload store to a proven spill
              // slot (`(set r_spilled (mem argp+off))`) uses `dr` for the
              // destination's output reload, not because `ioff` is a spilled
              // `reg_equiv_mem` incoming-argument pseudo. Treat such a
              // copy-to-spill-slot site as evidence-neutral so another block's
              // genuine spill-register reload of `ioff` is not disqualified.
              bool feeds_only_proven_spill_store = false;
              if (is_spill_reg) {
                if (!block_live_computed[b]) {
                  ComputeStage0BlockLiveAfterSteps(cfg, df, b, bp[b], &block_esums[b],
                                                   &block_live_after[b]);
                  block_live_computed[b] = true;
                }
                const auto& esums = block_esums[b];
                const auto& live_after = block_live_after[b];
                size_t sole_use = bp[b].steps.size();
                bool multi_or_bad = false;
                for (size_t k = s + 1; k < bp[b].steps.size(); ++k) {
                  if (esums[k].is_call) {
                    multi_or_bad = true;
                    break;
                  }
                  if ((esums[k].uses & dm) != 0) {
                    if (sole_use < bp[b].steps.size()) {
                      multi_or_bad = true;
                      break;
                    }
                    sole_use = k;
                    if ((live_after[k] & dm) == 0) break;
                  }
                  if ((esums[k].defs & dm) != 0 ||
                      IsAnyControlTransferPattern(bp[b].steps[k].pn->pattern)) {
                    break;
                  }
                }
                if (!multi_or_bad && sole_use < bp[b].steps.size() &&
                    (live_after[sole_use] & dm) == 0) {
                  const RtlExpr* use_ss = ExtractStage0SingleSet(bp[b].steps[sole_use].pn->pattern);
                  int64_t dst_off = 0;
                  int dst_sz = 0;
                  if (use_ss != nullptr && use_ss->SetSrc().IsHardReg() &&
                      use_ss->SetSrc().RegNo() == dr && use_ss->SetSrc().mode == dm_mode &&
                      ExtractStage0ElimBaseMemOffset(use_ss->SetDest(), layout.elim_to_reg,
                                                     &dst_off, &dst_sz) &&
                      ResolveProvenBigEndianSpillOffset(dst_off, dst_sz, proven_spill_offsets,
                                                        df.gp64)
                          .has_value()) {
                    feeds_only_proven_spill_store = true;
                  }
                }
              }
              if (is_spill_reg) {
                if (!feeds_only_proven_spill_store && b > 0) {
                  candidates.insert(ioff);
                }
              } else {
                disqualified.insert(ioff);
              }
            }
          }
          return;
        }
        for (const RtlExpr& ch : expr.children) self(self, ch);
      };
      walk(walk, root);
    }
  }
  // Mirrors `reload1.c:2362-2371` + `function.c:3803-3835`: an 8-byte spilled
  // `DImode`/`DFmode` incoming argument slot accessed both at `base8` (8B) and
  // via big-endian subword loads (`base8 + 4`, etc.) represents a single
  // `reg_equiv_mem` slot at `base8`. Propagate any sub-offset disqualification
  // to `base8` and suppress emitting sub-offsets separately so
  // `ResolveProvenBigEndianSpillOffset(base8 + 4, 4, ...)` resolves to `base8`.
  std::vector<int64_t> extra_disqualified;
  for (int64_t dq : disqualified) {
    const int64_t base8 = (dq / 8) * 8;
    if (const auto sit = max_access_size.find(base8);
        sit != max_access_size.end() && sit->second == 8) {
      extra_disqualified.push_back(base8);
    }
  }
  for (int64_t base8 : extra_disqualified) {
    disqualified.insert(base8);
  }
  for (int64_t off : candidates) {
    if (disqualified.contains(off)) continue;
    const int64_t base8 = (off / 8) * 8;
    if (off > base8) {
      if (const auto sit = max_access_size.find(base8);
          sit != max_access_size.end() && sit->second == 8) {
        if (!disqualified.contains(base8)) {
          result.insert(base8);
        }
        continue;
      }
    }
    result.insert(off);
  }
  return result;
}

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
    } else if (sp_pat.IsSet() && sp_pat.SetSrc().op == RtlOp::kMinus &&
               sp_pat.SetSrc().children.size() == 2 && sp_pat.SetSrc().children[1].IsHardReg() &&
               sp_pat.SetSrc().children[1].RegNo() == 12) {
      // Large-frame (`tsize > 32767`) prologue (`config/mips/mips.c:5029-5042`,
      // `tc-mips.c:2141-2177`): recover `tsize` from the preceding `$t4` load
      // `(const_int tsize)` or `(ior:SI (reg:SI 0 $0) (const_int tsize))`.
      for (size_t prev = b0_sp_step; prev > 0; --prev) {
        const RtlExpr& pp = bp[0].steps[prev - 1].pn->pattern;
        if (pp.IsSet() && pp.SetDest().IsHardReg() && pp.SetDest().RegNo() == 12) {
          if (pp.SetSrc().IsConstInt() && pp.SetSrc().int_val > 32767) {
            layout.post_reload_tsize = pp.SetSrc().int_val;
          } else if (pp.SetSrc().op == RtlOp::kIor && pp.SetSrc().children.size() == 2 &&
                     pp.SetSrc().children[0].IsHardReg() &&
                     !pp.SetSrc().children[0].IsArgPointerReg() &&
                     pp.SetSrc().children[0].RegNo() == 0 && pp.SetSrc().children[1].IsConstInt() &&
                     pp.SetSrc().children[1].int_val >= 32768 &&
                     pp.SetSrc().children[1].int_val <= 65535) {
            layout.post_reload_tsize = pp.SetSrc().children[1].int_val;
          }
          break;
        }
      }
    }
    local_top = layout.post_reload_tsize;
    bool has_t5_const = false;
    int64_t t5_const = 0;
    bool has_t5_base_off = false;
    int64_t t5_base_off = 0;
    for (size_t s : prologue_save_steps) {
      if (s < bp[0].steps.size()) {
        const RtlExpr& p = bp[0].steps[s].pn->pattern;
        if (layout.post_reload_tsize > 32767 && p.IsSet() && p.SetDest().IsHardReg() &&
            p.SetDest().RegNo() == 13) {
          if (p.SetSrc().IsConstInt() && p.SetSrc().int_val >= 32768) {
            has_t5_const = true;
            t5_const = p.SetSrc().int_val;
            has_t5_base_off = false;
          } else if (p.SetSrc().op == RtlOp::kIor && p.SetSrc().children.size() == 2 &&
                     p.SetSrc().children[0].IsHardReg() &&
                     !p.SetSrc().children[0].IsArgPointerReg() &&
                     p.SetSrc().children[0].RegNo() == 0 && p.SetSrc().children[1].IsConstInt() &&
                     p.SetSrc().children[1].int_val >= 32768 &&
                     p.SetSrc().children[1].int_val <= 65535) {
            has_t5_const = true;
            t5_const = p.SetSrc().children[1].int_val;
            has_t5_base_off = false;
          } else if (p.SetSrc().op == RtlOp::kPlus && p.SetSrc().children.size() == 2 &&
                     p.SetSrc().children[0].IsHardReg() && p.SetSrc().children[1].IsHardReg()) {
            const int r0 = p.SetSrc().children[0].RegNo();
            const int r1 = p.SetSrc().children[1].RegNo();
            if ((r0 == 12 && r1 == 29) || (r0 == 29 && r1 == 12)) {
              has_t5_base_off = true;
              t5_base_off = layout.post_reload_tsize;
              has_t5_const = false;
            } else if (has_t5_const && ((r0 == 13 && r1 == 29) || (r0 == 29 && r1 == 13))) {
              has_t5_base_off = true;
              t5_base_off = t5_const;
              has_t5_const = false;
            }
          }
          continue;
        }
        int64_t off = 0;
        int sz = 0;
        if (p.IsSet() &&
            (ExtractStage0ElimBaseMemOffset(p.SetDest(), 29, &off, &sz) ||
             ExtractStage0ElimBaseMemOffset(p.SetDest(), 30, &off, &sz)) &&
            off >= 0 && off < local_top) {
          local_top = off;
        } else if (has_t5_base_off && p.IsSet() &&
                   ExtractStage0ElimBaseMemOffset(p.SetDest(), 13, &off, &sz)) {
          const int64_t eff_off = t5_base_off + off;
          if (eff_off >= 0 && eff_off < local_top) {
            local_top = eff_off;
          }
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
    bool has_other_bank_reg_access = false;
    bool is_parallel_clobber_output_reload = false;
    bool has_proven_spill = false;
    bool saw_non_bigend_sub_offset = false;
    bool saw_explicit_8b_mem = false;
    RtlMachineMode mode = RtlMachineMode::kNone;
    int64_t exact_offset = 0;
    int max_sz = 0;
  };
  std::vector<SlotInfo> slots(num_slots);
  int min_escaped_slot = num_slots;
  uint64_t used_hard_regs_mask = 0;
  for (int r : cfg.sideband.saved_gpr_regnos) {
    if (r >= 0 && r < 64) used_hard_regs_mask |= (uint64_t{1} << r);
  }
  for (int r : cfg.sideband.saved_fpr_regnos) {
    if (r >= 0 && r < 64) used_hard_regs_mask |= (uint64_t{1} << r);
  }
  bool calls_returns_twice = false;
  auto record_used_regs = [&](const RtlExpr& expr) {
    expr.Visit([&](const RtlExpr& n) {
      if (n.op == RtlOp::kReg && !n.IsArgPointerReg()) {
        const int r = n.RegNo();
        if (r >= 0 && r < 64) {
          const int nw = std::max(1, StackSlotHardRegNregs(r, n.mode, df.gp64, df.fp64));
          for (int w = 0; w < nw && r + w < 64; ++w) {
            used_hard_regs_mask |= (uint64_t{1} << (r + w));
          }
        }
      }
    });
  };

  for (size_t b = 0; b < bp.size(); ++b) {
    for (size_t s = 0; s < bp[b].steps.size(); ++s) {
      const RtlExpr& root = bp[b].steps[s].pn->pattern;
      record_used_regs(root);
      for (const RtlExpr& fu : bp[b].steps[s].pn->call_fusage) {
        record_used_regs(fu);
      }
      if (IsMipsReturnsTwiceCallPattern(root)) {
        calls_returns_twice = true;
      }
      if (b == 0 && ((found_b0_sp && s == b0_sp_step) || prologue_save_steps.contains(s))) continue;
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
              const bool is_proven = proven_spill_offsets.contains(off);
              SlotInfo& info = slots[first_s];
              if (is_proven) info.has_proven_spill = true;
              if (sz == 8) info.saw_explicit_8b_mem = true;
              if (off != slot_base + (8 - sz)) {
                // Mirrors `reload1.c:2959-2969`: big-endian word-0 `SUBREG` of
                // an 8-byte spilled pseudo (`DI`/`DF`) accesses
                // `slot_base + (unit - sz)`.
                if (IsValidStage0BigEndianSpillSubreg(slot_base, 8, off, sz, df.gp64)) {
                  info.saw_non_bigend_sub_offset = true;
                } else if (!is_proven) {
                  info.invalidated = true;
                  info.has_access = true;
                  return;
                }
              }
              if (!info.has_access) {
                info.has_access = true;
                info.mode = expr.mode;
                info.exact_offset = off;
                info.max_sz = sz;
              } else if (info.mode == expr.mode && info.exact_offset == off) {
                // Identical mode and offset within this 8-byte spill slot.
              } else if (info.exact_offset == off && sz == info.max_sz &&
                         IsSameSizeScalarGpFpModePun(info.mode, expr.mode)) {
                // Same-size cross-bank scalar `SUBREG` (`SI <-> SF` / `DI <-> DF`)
                // at the identical big-endian slot offset (`reload1.c:2941-2970`).
                info.has_other_bank_reg_access = true;
              } else if (sz < info.max_sz && info.exact_offset == slot_base + (8 - info.max_sz) &&
                         IsValidStage0BigEndianSpillSubreg(info.exact_offset, info.max_sz, off, sz,
                                                           df.gp64)) {
                // Narrower big-endian `SUBREG` access of a wider spilled slot
                // (`reload1.c:2941-2970`): preserve the wider slot mode/offset.
              } else if (sz > info.max_sz && (off == slot_base + (8 - sz) || is_proven) &&
                         IsValidStage0BigEndianSpillSubreg(off, sz, info.exact_offset, info.max_sz,
                                                           df.gp64)) {
                info.mode = expr.mode;
                info.exact_offset = off;
                info.max_sz = sz;
              } else if (!df.gp64 && info.mode == RtlMachineMode::kSi &&
                         expr.mode == RtlMachineMode::kSi && info.exact_offset != off &&
                         IsValidStage0BigEndianSpillSubreg(slot_base, 8, info.exact_offset, 4,
                                                           df.gp64) &&
                         IsValidStage0BigEndianSpillSubreg(slot_base, 8, off, 4, df.gp64)) {
                // Mirrors `reload1.c:2941-2970` + `optabs.c:2429-2526`: promote
                // two big-endian `SImode` words (`slot_base` and `slot_base + 4`)
                // to `DImode` at `slot_base`, validated post-scan by
                // `saw_explicit_8b_mem`.
                info.mode = RtlMachineMode::kDi;
                info.exact_offset = slot_base;
                info.max_sz = 8;
              } else if (!is_proven) {
                info.invalidated = true;
              }
              if (is_set_dest) {
                info.has_store = true;
              } else {
                info.has_load = true;
              }
              if (root.IsSet() && root.children.size() == 2) {
                const RtlExpr& self_side = is_set_dest ? root.children[0] : root.children[1];
                const RtlExpr& other = is_set_dest ? root.children[1] : root.children[0];
                if (&self_side == &expr && other.op == RtlOp::kReg && !other.IsArgPointerReg()) {
                  const int peer_hr = other.RegNo();
                  const bool peer_in_bank =
                      is_fp_mode ? (peer_hr >= 32 && peer_hr < 64) : (peer_hr >= 0 && peer_hr < 32);
                  if (!peer_in_bank) {
                    info.has_other_bank_reg_access = true;
                  }
                  if (is_set_dest && s > 0 &&
                      bp[b].steps[s - 1].pn->pattern.op == RtlOp::kParallel) {
                    for (const RtlExpr& ch : bp[b].steps[s - 1].pn->pattern.children) {
                      if (ch.op == RtlOp::kClobber && ch.children.size() == 1 &&
                          ch.children[0].op == RtlOp::kReg && !ch.children[0].IsArgPointerReg() &&
                          ch.children[0].RegNo() == peer_hr && ch.children[0].mode == other.mode) {
                        info.is_parallel_clobber_output_reload = true;
                        break;
                      }
                    }
                  }
                }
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
        if (!in_mem_addr && expr.op == RtlOp::kReg && !expr.IsArgPointerReg() &&
            expr.RegNo() == layout.elim_to_reg) {
          if (num_slots > 0 && layout.starting_frame_offset == 0 && local_top > 0) {
            slots[0].invalidated = true;
            min_escaped_slot = 0;
          }
          return;
        }
        for (const RtlExpr& ch : expr.children) self(self, ch, in_mem_addr, false);
      };
      walk(walk, root, false, false);
    }
  }

  for (int si = 0; si < num_slots; ++si) {
    // Mirrors `reload1.c:2928-2970`: a non-big-endian sub-offset without a full
    // 8-byte access, or two bare `SImode` accesses with zero 8-byte mentions,
    // belongs to pre-reload local stack variables rather than one spilled
    // `DImode`/`DFmode` pseudo.
    if ((slots[si].saw_non_bigend_sub_offset && slots[si].max_sz < 8) ||
        (slots[si].mode == RtlMachineMode::kDi && !slots[si].saw_explicit_8b_mem)) {
      slots[si].invalidated = true;
    }
  }
  for (int si = min_escaped_slot; si < num_slots; ++si) {
    if (slots[si].has_store != slots[si].has_load) slots[si].invalidated = true;
  }
  // Mirrors `global.c:917-988` (`find_reg`), `local-alloc.c:2158-2182`
  // (`find_free_reg`), and `reload1.c:658, 3681-3712` (`order_regs_for_reload`):
  // at `-O1+`, a stack slot accessed only in its own register bank cannot be a
  // `reload` spill slot while a callee-saved register in that bank is unused
  // across the entire function.
  if (!calls_returns_twice) {
    for (int si = 0; si < num_slots; ++si) {
      if (slots[si].invalidated || !slots[si].has_access || slots[si].has_other_bank_reg_access ||
          slots[si].is_parallel_clobber_output_reload || slots[si].has_proven_spill ||
          proven_spill_offsets.contains(slots[si].exact_offset)) {
        continue;
      }
      if (HasUnusedMipsCalleeSavedRegForMode(slots[si].mode, df.gp64, df.fp64,
                                             used_hard_regs_mask)) {
        slots[si].invalidated = true;
      }
    }
  }
  int non_inv_begin = num_slots;
  while (non_inv_begin > 0 && !slots[non_inv_begin - 1].invalidated) --non_inv_begin;
  int first_spill_slot = non_inv_begin;
  if (non_inv_begin > 0) {
    while (first_spill_slot < num_slots && !slots[first_spill_slot].has_access) ++first_spill_slot;
  }
  layout.min_spill_base = layout.starting_frame_offset + 8 * int64_t{first_spill_slot};
  layout.spilled_incoming_arg_offsets = CollectStage0SpilledIncomingArgOffsets(
      cfg, df, layout, bp, found_b0_sp, b0_sp_step, prologue_save_steps, proven_spill_offsets);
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
    // Mirrors `local-alloc.c:960-1120` (`update_equiv_regs`): `REG_EQUIV`
    // attribution runs before `reload` and prologue emission, so reload spill
    // loads/stores, caller-save loads/stores, and prologue steps cannot receive
    // pre-reload `REG_EQUIV (MEM)` notes.
    if (ctx.IsPostUeqFrameStep(b, s_def) || esums[s_def].is_call) continue;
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
      if (n.kind == RtlMachineMode::kRegEquiv && src.op == RtlOp::kConstDouble && n.datum == src) {
        // Mirrors `local-alloc.c:990-1000, 1031-1032`: an existing
        // `REG_EQUIV (const_double ...)` (including one synthesized on an
        // earlier Stage 0 pass before `SynthesizeStage0PostReloadMemRegEquivNotes`
        // re-runs after delay-slot recombination) must not suppress Rule A
        // `REG_EQUIV (MEM)` attribution; `PrependRegEquiv` deduplicates `src`.
        continue;
      }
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

    // Rule B (`local-alloc.c:1051-1055`). A reload-inserted output spill or
    // caller-save store (`IsPostUeqFrameStep`) cannot be the pre-reload
    // `REG_DEAD` of a `REG_EQUIV (MEM)` pseudo (`reload1.c:658-675`: a spilled
    // pseudo with `REG_EQUIV (MEM)` uses `reg_equiv_mem` instead of a stack
    // spill slot).
    if (!added_incoming_param_equiv && effective_init_s == s_def && src.op == RtlOp::kMem &&
        src.mode == dst.mode && !ctx.IsPostUeqFrameStep(b, s_dead) &&
        ctx.ValidateEquivMem(s_def, validate_end_s, reg_m, src)) {
      ctx.PrependRegEquiv(s_def, ctx.SubstituteSpilledBaseInEquivMemNote(b, s_def, src));
    }

    // Mirrors `cse.c:6923-6934`, `local-alloc.c:1031-1032, 1058-1064`,
    // `expmed.c:2556-2593`, and `varasm.c:1857-1922`: at `-O1+`, CSE records
    // `(REG_EQUAL (const_double ...))` on every single-set FP constant load or
    // 32-bit `VOIDmode` unsigned-highpart `const_double` load into a pseudo,
    // and `update_equiv_regs` promotes single-def pseudos to
    // `(REG_EQUIV (const_double ...))` and doubles `reg_live_length`.
    // Requiring an explicit `(REG_DEAD r)` on a non-frame, non-`USE` dying
    // consumer distinguishes allocated pseudos from note-less `reload`-emitted
    // spill-register rematerializations (`reload1.c:517-524, 5641-6130`) and
    // direct hard-register return defs.
    const bool is_fp_const_double =
        src.op == RtlOp::kConstDouble && src.mode == dst.mode &&
        (dst.mode == RtlMachineMode::kSf || dst.mode == RtlMachineMode::kDf);
    const bool is_si_void_const_double =
        src.op == RtlOp::kConstDouble && !df.gp64 && dst.mode == RtlMachineMode::kSi &&
        src.mode == RtlMachineMode::kNone && src.int_val < 0 && src.int_val_high == 0;
    // Mirrors `toplev.c:3020-3035` + `config/mips/mips.c:416-436` (`large_int`):
    // only under `-O1` (`!RunsSched1()`) does a 2-insn `large_int` constant
    // (`(val & 0xffff) != 0`) remain unsplit across `local-alloc` (`reg_n_sets == 1`);
    // under `-O2+`, `sched1` splits `large_int` into `lui+ori` (`reg_n_sets == 2`),
    // and `(val & 0xffff) == 0` is a 1-insn `lui` (often a reload large-offset temp).
    const bool is_large_const_int =
        !flags.RunsSched1() && src.op == RtlOp::kConstInt &&
        (dst.mode == RtlMachineMode::kSi || (df.gp64 && dst.mode == RtlMachineMode::kDi)) &&
        (src.int_val & 0xffff) != 0 && (src.int_val < -32768 || src.int_val > 65535);
    if (!added_incoming_param_equiv && effective_init_s == s_def &&
        (is_fp_const_double || is_si_void_const_double || is_large_const_int) &&
        !ctx.IsPostUeqFrameStep(b, s_dead) && steps[s_dead].pn->pattern.op != RtlOp::kUse &&
        !esums[s_dead].is_call &&
        HasRegNote(steps[s_dead].pn->reg_notes, RtlMachineMode::kRegDead, r)) {
      ctx.PrependRegEquiv(s_def, src);
    }

    // Rule A (`local-alloc.c:990-1000`).
    const RtlExpr* dead_set = ExtractStage0SingleSet(dead_pat);
    const RtlExpr& init_src = ExtractStage0SingleSet(steps[effective_init_s].pn->pattern)->SetSrc();
    bool attached_rule_a = false;
    if (!ctx.IsPostUeqFrameStep(b, effective_init_s) &&
        IsStage0CompatibleEquivStore(dead_set, r, dst, init_src)) {
      const RtlExpr subst_dest =
          ctx.SubstituteSpilledBaseInEquivMemNote(b, s_dead, dead_set->SetDest());
      if (ctx.ValidateEquivMem(effective_init_s, s_dead, effective_init_m, subst_dest) &&
          !ctx.MemrefUsedBetween(subst_dest, effective_init_s, s_dead)) {
        ctx.PrependRegEquiv(effective_init_s,
                            UneliminateStage0MemForNoteIfNeeded(
                                subst_dest, steps[effective_init_s].pn->pattern, layout));
        attached_rule_a = true;
      }
    }
    if (!attached_rule_a && !ctx.IsPostUeqFrameStep(b, effective_init_s) && steps[s_dead].in_slot &&
        !ctx.IsStolenSlotIn(b, s_dead) && s_dead + 1 < ns &&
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
        // Mirrors `local-alloc.c:559-603, 990-1000` + `reorg.c:2948`:
        // `validate_equiv_mem` rejects any store to `equiv_mem` while `r` is
        // still live, so `s_store < s_dead` can only hold if `reorg` moved
        // `s_dead` forward past `s_store` into the branch delay slot. Reject
        // whenever a dependency in `[s_store, s_dead)` proves `s_dead` could
        // never have preceded `s_store`.
        bool dead_depends_on_intervening = false;
        const RegMask dead_uses_non_r = esums[s_dead].uses & ~reg_m;
        const RegMask dead_defs = esums[s_dead].defs;
        for (size_t k = s_store; k < s_dead; ++k) {
          if (steps[k].pn->pattern.op == RtlOp::kUse || steps[k].pn->pattern.op == RtlOp::kNote) {
            continue;
          }
          if (esums[k].is_call || (esums[k].defs & dead_uses_non_r) != 0 ||
              ((esums[k].uses | esums[k].defs) & dead_defs) != 0) {
            dead_depends_on_intervening = true;
            break;
          }
        }
        if (dead_depends_on_intervening) continue;
        if (ctx.ValidateEquivMem(effective_init_s, s_store, effective_init_m, st_set->SetDest()) &&
            ctx.ValidateEquivMem(s_store + 1, s_dead, effective_init_m, st_set->SetDest()) &&
            !ctx.MemrefUsedBetween(st_set->SetDest(), effective_init_s, s_store) &&
            !ctx.MemrefUsedBetween(st_set->SetDest(), s_store, s_dead)) {
          ctx.PrependRegEquiv(effective_init_s, UneliminateStage0MemForNoteIfNeeded(
                                                    ctx.SubstituteSpilledBaseInEquivMemNote(
                                                        b, s_store, st_set->SetDest()),
                                                    steps[effective_init_s].pn->pattern, layout));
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
      stage0_internal::ClassifyStage0FrameSlots(*cfg, df, bp, flags.opt_level > 0);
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
  // Mirrors `loop.c:1708-1713` (`move_movables`), `local-alloc.c:1031-1032,
  // 1058-1064` (`update_equiv_regs`), `config/mips/mips.c:3445-3453`, and
  // `config/mips/mips.md:3449-3460, 3497-3509` (`movsf_internal1`,
  // `movdf_internal1`): a loop-hoisted `const_double` load placed in a
  // dedicated preheader block `b` feeding a self-loop `loop_b` carries
  // `(expr_list:REG_EQUIV (const_double ...))` through `reload`, `sched2`, and
  // `dbr` regardless of whether `global_alloc` assigned the pseudo to `FP_REGS`
  // or `GR_REGS`, so `local_alloc` doubles `reg_live_length` uniformly across
  // all loop-hoisted FP constants.
  for (size_t b = 0; b < nb; ++b) {
    const auto& succs = cfg->rpo_blocks[b].successors;
    if (succs.size() != 1) continue;
    const size_t loop_b = succs[0];
    if (loop_b >= nb || loop_b == b) continue;
    const auto& lsuccs = cfg->rpo_blocks[loop_b].successors;
    if (std::find(lsuccs.begin(), lsuccs.end(), loop_b) == lsuccs.end()) continue;
    if (bp[b].steps.empty() || IsAnyControlTransferPattern(bp[b].steps.back().pn->pattern)) {
      continue;
    }
    const size_t ns = bp[b].steps.size();
    for (size_t s = 0; s < ns; ++s) {
      const RtlExpr* ss = stage0_internal::ExtractStage0SingleSet(bp[b].steps[s].pn->pattern);
      if (ss == nullptr || !ss->SetDest().IsHardReg() || ss->SetDest().flags.integrated ||
          ss->SetSrc().op != RtlOp::kConstDouble ||
          (ss->SetDest().mode != RtlMachineMode::kSf &&
           ss->SetDest().mode != RtlMachineMode::kDf)) {
        continue;
      }
      const int dest_r = ss->SetDest().RegNo();
      const bool valid_fpr =
          dest_r >= 32 && dest_r < 64 && (df.fp64 || (dest_r & 1) == 0) &&
          (!flags.flag_single_float || ss->SetDest().mode == RtlMachineMode::kSf);
      const bool valid_gpr = ((dest_r >= 2 && dest_r <= 25) ||
                              (dest_r == 30 && !cfg->sideband.frame_pointer_needed)) &&
                             (ss->SetDest().mode == RtlMachineMode::kSf || df.gp64 ||
                              ((dest_r & 1) == 0 && dest_r <= 24));
      if (!valid_fpr && !valid_gpr) continue;
      const HardRegMask rm =
          HardRegBitMask(ss->SetDest().RegNo(), ss->SetDest().mode, df.gp64, df.fp64);
      if ((df.live_out[b] & rm) == 0) continue;
      bool redefined =
          std::any_of(all_esums[b].begin() + static_cast<ptrdiff_t>(s + 1), all_esums[b].end(),
                      [&](const HardRegElemSummary& es) { return (es.defs & rm) != 0; });
      if (redefined) continue;
      bool used_in_loop = false;
      for (const HardRegElemSummary& es : all_esums[loop_b]) {
        if ((es.defs & rm) != 0) {
          redefined = true;
          break;
        }
        if ((es.uses & rm) != 0) used_in_loop = true;
      }
      if (!used_in_loop || redefined) continue;
      auto& notes = bp[b].steps[s].pn->reg_notes;
      const bool has_note = std::any_of(notes.begin(), notes.end(), [&](const RtlRegNote& ex) {
        return (ex.kind == RtlMachineMode::kRegEquiv || ex.kind == RtlMachineMode::kRegEqual) &&
               ex.datum == ss->SetSrc();
      });
      if (!has_note) {
        notes.insert(notes.begin(),
                     RtlRegNote{RtlMachineMode::kRegEquiv, RtlOp::kExprList, ss->SetSrc()});
        bp[b].dirty[bp[b].steps[s].insn_idx] = true;
      }
    }
  }
  for (size_t b = 0; b < nb; ++b) {
    stage0_internal::FlushNormalizedStage0BlockInsns(b, bp[b], cfg);
  }
}

}  // namespace rom_nom_nom::lifter::sched_model
