#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "core/compiler_flags.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/hard_reg_dataflow.h"
#include "lifter/mips_idiom_utils.h"
#include "lifter/reorg_model.h"
#include "lifter/rtl_cfg_utils.h"
#include "lifter/rtl_liveness.h"
#include "lifter/stack_frame_slot_classifier.h"

namespace rom_nom_nom::lifter {
namespace {

using RegMask = uint64_t;
constexpr int kMaxTrackedHardReg = 68;
constexpr int kFirstHardPseudoReg = 72;
// MIPS ABI scalar return candidate registers: `$2/$3` (`v0/v1`) and `$f0/$f1` (`32/33`).
constexpr RegMask kRetCandMask =
    (RegMask{1} << 2) | (RegMask{1} << 3) | (RegMask{1} << 32) | (RegMask{1} << 33);

ParsedCompilerFlags ParseProfileForConstZero(const CompilationProfile& profile) {
  std::vector<std::string> tokens;
  tokens.reserve(profile.c_flags.size() + 1);
  tokens.push_back("-O" + std::to_string(profile.optimize_level));
  tokens.insert(tokens.end(), profile.c_flags.begin(), profile.c_flags.end());
  return ParsedCompilerFlags::Parse(tokens);
}

void DetectWidthFlags(const RtlControlFlowGraph& cfg, const CompilationProfile& profile, bool* gp64,
                      bool* fp64) {
  const ParsedCompilerFlags flags = ParseProfileForConstZero(profile);
  bool has_msingle_float = false;
  bool has_m4650 = false;
  for (const std::string& tok : flags.raw_tokens) {
    if (tok == "-msingle-float") {
      has_msingle_float = true;
    } else if (tok == "-mdouble-float") {
      has_msingle_float = false;
    } else if (tok == "-m4650") {
      has_m4650 = true;
    } else if (tok == "-mno-4650") {
      has_m4650 = false;
    }
  }
  *gp64 = (flags.mips_isa >= 3);
  *fp64 = (flags.mips_isa >= 3) && !has_msingle_float && !has_m4650;
  for (const std::string& tok : flags.raw_tokens) {
    if (tok == "-mgp32") {
      *gp64 = false;
    } else if (tok == "-mgp64") {
      *gp64 = true;
    } else if (tok == "-mfp32") {
      *fp64 = false;
    } else if (tok == "-mfp64") {
      *fp64 = true;
    }
  }
  if (!*gp64) {
    for (const auto& blk : cfg.rpo_blocks) {
      for (const std::string& s : blk.instructions) {
        auto p = ParsePatternAndNotes(s);
        if (!p.ok()) {
          continue;
        }
        p->pattern.Visit([&](const RtlExpr& n) {
          if (n.IsReg() && n.RegNo() == 29 && n.mode == RtlMachineMode::kDi) {
            *gp64 = true;
          }
        });
      }
    }
  }
}

RegMask RegBitMask(int regno, RtlMachineMode mode, bool gp64, bool fp64) {
  if (regno < 0 || regno >= 64) {
    return 0;
  }
  const int n = HardRegModeSpan(regno, mode, gp64, fp64);
  RegMask mask = 0;
  for (int i = 0; i < n && regno + i < 64; ++i) {
    mask |= (RegMask{1} << (regno + i));
  }
  return mask;
}

RegMask HighRegMask(int regno) {
  return (regno >= 64 && regno < kMaxTrackedHardReg) ? (RegMask{1} << (regno - 64)) : 0;
}

struct HardRegBitSet {
  RegMask lo = 0;  // Hard regs 0..63
  RegMask hi = 0;  // Hard regs 64..67 (hi, lo, hilo, fcc)

  bool Test(int r) const {
    if (r >= 0 && r < 64) {
      return (lo & (RegMask{1} << r)) != 0;
    }
    return (r >= 64 && r < kMaxTrackedHardReg) && ((hi & HighRegMask(r)) != 0);
  }
  void Set(int r) {
    if (r >= 0 && r < 64) {
      lo |= (RegMask{1} << r);
    } else if (r >= 64 && r < kMaxTrackedHardReg) {
      hi |= HighRegMask(r);
    }
  }
  void SetSpan(int r, RtlMachineMode mode, bool gp64, bool fp64) {
    const int n = HardRegModeSpan(r, mode, gp64, fp64);
    for (int i = 0; i < n && r + i < kMaxTrackedHardReg; ++i) {
      Set(r + i);
    }
  }
  bool Intersects(const HardRegBitSet& o) const { return (lo & o.lo) != 0 || (hi & o.hi) != 0; }
  void OrWith(const HardRegBitSet& o) {
    lo |= o.lo;
    hi |= o.hi;
  }
  HardRegBitSet AndNot(const HardRegBitSet& o) const { return {lo & ~o.lo, hi & ~o.hi}; }
  HardRegBitSet And(const HardRegBitSet& o) const { return {lo & o.lo, hi & o.hi}; }
  HardRegBitSet Or(const HardRegBitSet& o) const { return {lo | o.lo, hi | o.hi}; }
  bool operator==(const HardRegBitSet& o) const { return lo == o.lo && hi == o.hi; }
  bool operator!=(const HardRegBitSet& o) const { return !(*this == o); }
};

HardRegBitSet MakeSpanBitSet(int regno, RtlMachineMode mode, bool gp64, bool fp64) {
  HardRegBitSet s;
  s.SetSpan(regno, mode, gp64, fp64);
  return s;
}

HardRegBitSet MakeMipsCallClobberMask() {
  HardRegBitSet s;
  // `config/mips/mips.h:1203-1210` (`CALL_USED_REGISTERS`).
  for (int r : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 31}) {
    s.Set(r);
  }
  for (int r = 32; r <= 51; ++r) {
    s.Set(r);
  }
  for (int r = 64; r <= 67; ++r) {
    s.Set(r);
  }
  return s;
}

bool IsControlTransferPattern(const RtlExpr& pat) {
  return IsAnyJumpOrReturnTopExpr(pat) || IsTableJumpExpr(pat);
}

std::string FormatInsnWithoutCallFusage(const RtlPatternAndNotes& pn) {
  return FormatGccPrintRtlPatternAndNotes(pn.pattern, pn.reg_notes, pn.bracketed_notes,
                                          /*call_fusage=*/{});
}

RtlExpr MakeGccHardReg(RtlMachineMode mode, int regno) {
  RtlExpr r = RtlExpr::MakeReg(mode, regno);
  if (regno == 30) {
    r.str_val = "$fp";
  }
  return r;
}

struct ElemSummary {
  HardRegBitSet uses;
  HardRegBitSet defs;
  std::array<RtlMachineMode, kMaxTrackedHardReg> use_modes{};
  bool is_call = false;
};

struct InsnSummary {
  bool valid = false;
  bool is_sequence = false;
  bool is_call_seq = false;
  RtlPatternAndNotes top_pn;
  ElemSummary single;
  ElemSummary head;
  ElemSummary slot;
};

struct ConstZeroDataflow {
  bool gp64 = false;
  bool fp64 = false;
  std::vector<HardRegBitSet> live_in;
  std::vector<HardRegBitSet> live_out;
  std::vector<std::vector<InsnSummary>> block_summaries;
};

// MIPS O32 argument hard registers: `$a0..$a3` (`4..7`) and `$f12..$f15` (`44..47`).
constexpr RegMask kArgRegMask = (RegMask{1} << 4) | (RegMask{1} << 5) | (RegMask{1} << 6) |
                                (RegMask{1} << 7) | (RegMask{1} << 44) | (RegMask{1} << 45) |
                                (RegMask{1} << 46) | (RegMask{1} << 47);

void SummarizeSingleElem(const RtlPatternAndNotes& pn, bool gp64, bool fp64, ElemSummary* out,
                         RegMask* pending_arg_defs = nullptr) {
  out->use_modes.fill(RtlMachineMode::kSi);
  const RtlExpr& pat = pn.pattern;
  if (pat.op == RtlOp::kNote || pat.op == RtlOp::kBarrier || pat.op == RtlOp::kAddrVec ||
      pat.op == RtlOp::kAddrDiffVec) {
    return;
  }
  bool has_call = false;
  pat.Visit([&](const RtlExpr& n) {
    if (n.op == RtlOp::kCall) {
      has_call = true;
    }
  });
  out->is_call = has_call;

  // `optabs.c:2429-2526` (`emit_no_conflict_block`): post-reload, a
  // `(clobber (reg:DI hr))` carrying `REG_LIBCALL` may share `hr` with the
  // still-live input register of the following `REG_NO_CONFLICT` subreg writes.
  // Do not mark `hr` as killed across the `REG_LIBCALL` clobber.
  bool is_no_conflict_libcall_clobber = false;
  if (pat.op == RtlOp::kClobber) {
    for (const RtlRegNote& note : pn.reg_notes) {
      if (note.kind == RtlMachineMode::kRegLibcall) {
        is_no_conflict_libcall_clobber = true;
        break;
      }
    }
  }

  RegMask explicit_sets_lo = 0;
  auto record_use = [&](const RtlExpr& reg_expr, RtlMachineMode mode, int regno) {
    if (regno < 0 || regno >= kMaxTrackedHardReg || reg_expr.IsArgPointerReg()) {
      return;
    }
    const bool had_reg = out->uses.Test(regno);
    const int new_nregs = HardRegModeSpan(regno, mode, gp64, fp64);
    const int old_nregs =
        had_reg ? HardRegModeSpan(regno, out->use_modes[static_cast<size_t>(regno)], gp64, fp64)
                : 0;
    if (!had_reg || new_nregs >= old_nregs) {
      out->use_modes[static_cast<size_t>(regno)] = mode;
    }
    out->uses.Set(regno);
    // Upper words (`k >= 1`) of a multi-word register (`DFmode`/`DImode`) hold
    // single-word modes rather than the enclosing 2-word mode so high halves
    // (`$f1`, `$f3`, ...) are never misclassified as starting a new 2-word span.
    for (int k = 1; k < new_nregs && regno + k < kMaxTrackedHardReg; ++k) {
      if (!out->uses.Test(regno + k) ||
          out->use_modes[static_cast<size_t>(regno + k)] == RtlMachineMode::kSi) {
        out->use_modes[static_cast<size_t>(regno + k)] =
            (regno + k < 32) ? (gp64 ? RtlMachineMode::kDi : RtlMachineMode::kSi)
                             : (fp64 ? RtlMachineMode::kDf : RtlMachineMode::kSf);
      }
      out->uses.Set(regno + k);
    }
  };
  auto record_def = [&](const RtlExpr& reg_expr, RtlMachineMode mode, int regno,
                        bool is_explicit_set) {
    if (regno < 0 || regno >= kMaxTrackedHardReg || reg_expr.IsArgPointerReg()) {
      return;
    }
    out->defs.SetSpan(regno, mode, gp64, fp64);
    if (is_explicit_set) {
      explicit_sets_lo |= RegBitMask(regno, mode, gp64, fp64);
    }
  };

  auto walk = [&](const auto& self, const RtlExpr& e, bool in_dst, bool is_explicit_set) -> void {
    if (e.op == RtlOp::kNote) {
      return;
    }
    if (e.op == RtlOp::kSet && e.children.size() == 2) {
      self(self, e.SetSrc(), false, false);
      const RtlExpr& dst = e.SetDest();
      if (dst.IsMem()) {
        for (const RtlExpr& ch : dst.children) {
          self(self, ch, false, false);
        }
      } else if (dst.op == RtlOp::kStrictLowPart && !dst.children.empty()) {
        self(self, dst.children[0], false, false);
        self(self, dst.children[0], true, true);
      } else {
        self(self, dst, true, true);
      }
      return;
    }
    if (e.op == RtlOp::kClobber) {
      if (!e.children.empty()) {
        if (e.children[0].IsMem()) {
          for (const RtlExpr& ch : e.children[0].children) {
            self(self, ch, false, false);
          }
        } else {
          self(self, e.children[0], true, false);
        }
      }
      return;
    }
    if (e.op == RtlOp::kSubreg && !e.children.empty() && e.children[0].IsHardReg() &&
        !e.children[0].IsArgPointerReg()) {
      if (in_dst) {
        record_def(e.children[0], e.mode, TrueRegnum(e), is_explicit_set);
      } else {
        // `flow.c:2387-2404` (`mark_used_regs`) and `sched.c:2937-2942`
        // (`attach_deaths`) treat a read of `(subreg:M1 (reg:M2 base) word)` as
        // a read of the inner `(reg:M2 base)`.
        record_use(e.children[0], e.children[0].mode, e.children[0].RegNo());
      }
      return;
    }
    if (e.IsHardReg() && !e.IsArgPointerReg()) {
      if (in_dst) {
        record_def(e, e.mode, e.RegNo(), is_explicit_set);
      } else {
        record_use(e, e.mode, e.RegNo());
      }
      return;
    }
    for (const RtlExpr& ch : e.children) {
      self(self, ch, in_dst, is_explicit_set);
    }
  };
  if (!is_no_conflict_libcall_clobber) {
    walk(walk, pat, false, false);
  }

  if (has_call) {
    out->defs.OrWith(MakeMipsCallClobberMask());
    if (pn.has_explicit_call_fusage) {
      for (const RtlExpr& fu : pn.call_fusage) {
        if (fu.op == RtlOp::kUse && !fu.children.empty()) {
          walk(walk, fu.children[0], false, false);
        } else if (fu.op == RtlOp::kClobber && !fu.children.empty()) {
          walk(walk, fu.children[0], true, false);
        }
      }
    } else {
      RegMask arg_uses = (pending_arg_defs != nullptr) ? *pending_arg_defs : RegMask{0};
      for (const RtlRegNote& note : pn.reg_notes) {
        if (note.kind == RtlMachineMode::kRegDead && note.datum.IsHardReg() &&
            !note.datum.IsArgPointerReg()) {
          arg_uses |= (RegBitMask(note.datum.RegNo(), note.datum.mode, gp64, fp64) & kArgRegMask);
        }
      }
      out->uses.lo |= arg_uses;
    }
    if (pending_arg_defs != nullptr) {
      *pending_arg_defs = 0;
    }
  } else if (pending_arg_defs != nullptr && pat.op != RtlOp::kNote) {
    *pending_arg_defs &= ~(out->defs.lo & ~explicit_sets_lo);
    if (!fp64) {
      for (int even_fpr : {44, 46}) {
        if ((explicit_sets_lo & (RegMask{1} << even_fpr)) != 0 &&
            (explicit_sets_lo & (RegMask{1} << (even_fpr + 1))) == 0) {
          *pending_arg_defs &= ~(RegMask{1} << (even_fpr + 1));
        }
      }
    }
    *pending_arg_defs |= (explicit_sets_lo & kArgRegMask);
  }
}

// Backward fixed-point hard-register liveness (`flow.c:1907, 2337`) over `cfg`.
ConstZeroDataflow ComputeConstZeroDataflow(const RtlControlFlowGraph& cfg,
                                           const CompilationProfile& profile) {
  ConstZeroDataflow df;
  DetectWidthFlags(cfg, profile, &df.gp64, &df.fp64);
  const size_t nb = cfg.rpo_blocks.size();
  df.block_summaries.resize(nb);
  df.live_in.resize(nb);
  df.live_out.resize(nb);

  for (size_t b = 0; b < nb; ++b) {
    const RtlBasicBlock& blk = cfg.rpo_blocks[b];
    df.block_summaries[b].resize(blk.instructions.size());
    RegMask pending_arg_defs = 0;
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      auto parsed = ParsePatternAndNotes(blk.instructions[i]);
      if (!parsed.ok()) {
        continue;
      }
      if (i < blk.rtl_insns.size() && blk.rtl_insns[i].has_explicit_call_fusage &&
          !parsed->has_explicit_call_fusage) {
        parsed->has_explicit_call_fusage = true;
        parsed->call_fusage = blk.rtl_insns[i].call_fusage;
      }
      InsnSummary& isum = df.block_summaries[b][i];
      isum.valid = true;
      isum.top_pn = std::move(*parsed);
      if (isum.top_pn.pattern.op == RtlOp::kSequence && isum.top_pn.pattern.children.size() >= 2) {
        isum.is_sequence = true;
        auto hp = RtlPatternAndNotes::FromSequenceSubInsn(isum.top_pn.pattern.children[0]);
        auto sp = RtlPatternAndNotes::FromSequenceSubInsn(isum.top_pn.pattern.children[1]);
        const bool seq_is_call = (isum.top_pn.pattern.children[0].op == RtlOp::kCallInsn);
        if (seq_is_call && sp.ok()) {
          SummarizeSingleElem(*sp, df.gp64, df.fp64, &isum.slot, &pending_arg_defs);
        }
        if (hp.ok()) {
          if (isum.top_pn.has_explicit_call_fusage && !hp->has_explicit_call_fusage) {
            hp->has_explicit_call_fusage = true;
            hp->call_fusage = isum.top_pn.call_fusage;
          }
          SummarizeSingleElem(*hp, df.gp64, df.fp64, &isum.head, &pending_arg_defs);
          isum.is_call_seq = isum.head.is_call;
        }
        if (!seq_is_call && sp.ok()) {
          SummarizeSingleElem(*sp, df.gp64, df.fp64, &isum.slot, &pending_arg_defs);
        }
      } else {
        SummarizeSingleElem(isum.top_pn, df.gp64, df.fp64, &isum.single, &pending_arg_defs);
      }
    }
  }

  HardRegBitSet exit_seed;
  exit_seed.Set(29);
  exit_seed.Set(31);
  if (cfg.sideband.frame_pointer_needed) {
    exit_seed.Set(30);
  }
  if (cfg.sideband.epilogue_delay_pattern.has_value() &&
      !cfg.sideband.epilogue_delay_pattern->empty()) {
    if (auto ep = ParsePatternAndNotes(*cfg.sideband.epilogue_delay_pattern); ep.ok()) {
      ElemSummary ep_sum;
      SummarizeSingleElem(*ep, df.gp64, df.fp64, &ep_sum);
      exit_seed = exit_seed.AndNot(ep_sum.defs).Or(ep_sum.uses);
    }
  }
  // Preserve `REG_FUNCTION_VALUE_P` (`reg/i`) return registers written on exit
  // blocks even in synthetic blocks without an explicit trailing `(use reg/i)`.
  for (size_t b = 0; b < nb; ++b) {
    if (!cfg.rpo_blocks[b].successors.empty()) {
      continue;
    }
    for (const InsnSummary& isum : df.block_summaries[b]) {
      if (!isum.valid) {
        continue;
      }
      isum.top_pn.pattern.Visit([&](const RtlExpr& n) {
        if (n.IsHardReg() && !n.IsArgPointerReg() && n.flags.integrated && n.RegNo() < 64 &&
            ((RegBitMask(n.RegNo(), n.mode, df.gp64, df.fp64) & kRetCandMask) != 0)) {
          exit_seed.SetSpan(n.RegNo(), n.mode, df.gp64, df.fp64);
        }
      });
    }
  }

  bool changed = true;
  while (changed) {
    changed = false;
    for (size_t rev_b = nb; rev_b > 0; --rev_b) {
      const size_t b = rev_b - 1;
      HardRegBitSet out_live;
      if (cfg.rpo_blocks[b].successors.empty()) {
        out_live = exit_seed;
      } else {
        for (size_t succ : cfg.rpo_blocks[b].successors) {
          if (succ < nb) {
            out_live.OrWith(df.live_in[succ]);
          }
        }
      }
      df.live_out[b] = out_live;
      HardRegBitSet cur = out_live;
      const auto& bsums = df.block_summaries[b];
      for (size_t rev_i = bsums.size(); rev_i > 0; --rev_i) {
        const InsnSummary& isum = bsums[rev_i - 1];
        if (!isum.valid) {
          continue;
        }
        if (isum.is_sequence) {
          if (isum.is_call_seq) {
            cur = cur.AndNot(isum.head.defs).Or(isum.head.uses);
            cur = cur.AndNot(isum.slot.defs).Or(isum.slot.uses);
          } else {
            cur = cur.AndNot(isum.slot.defs).Or(isum.slot.uses);
            cur = cur.AndNot(isum.head.defs).Or(isum.head.uses);
          }
        } else {
          cur = cur.AndNot(isum.single.defs).Or(isum.single.uses);
        }
      }
      if (cur != df.live_in[b]) {
        df.live_in[b] = cur;
        changed = true;
      }
    }
  }
  return df;
}

// Mirrors `jump.c:427-464` (`jump.c:452-458` `remove_death`): returns true if
// `regno` (`mode`) would have had its `REG_DEAD` note consumed by a subsequent
// register-to-register move `(set dreg sreg)` (`sreg != dreg`) in the same
// `CODE_LABEL`-free run before `reorg` ran.
bool IsConstZeroDeadConsumedByLaterJump2Move(const RtlControlFlowGraph& cfg,
                                             const ConstZeroDataflow& df, size_t start_b,
                                             size_t start_i, int regno, RtlMachineMode mode) {
  if (cfg.pass != RtlPassKind::kJump2 || regno < 0 || regno >= kMaxTrackedHardReg) {
    return false;
  }
  const int nregs = HardRegModeSpan(regno, mode, df.gp64, df.fp64);
  const HardRegBitSet reg_mask = MakeSpanBitSet(regno, mode, df.gp64, df.fp64);
  const size_t nb = cfg.rpo_blocks.size();
  // Mirrors `jump.c:452-458` (`remove_death` breaks at the first matching
  // `REG_DEAD` note) + `flow.c:2505-2554`: track intervening pure dying reads
  // of `reg_mask` whose own `REG_DEAD` notes shielded `(start_b, start_i)` from
  // being consumed by a later reg-to-reg move setting `regno`.
  int intervening_shields = 0;
  bool redefined_by_cross_bank_mtc1 = false;
  for (size_t b = start_b; b < nb; ++b) {
    if (b > start_b &&
        (cfg.rpo_blocks[b].has_label || !cfg.rpo_blocks[b - 1].addr_vec_targets.empty())) {
      break;
    }
    const auto& bsums = df.block_summaries[b];
    std::vector<HardRegBitSet> live_after_b(bsums.size());
    HardRegBitSet cur_l = df.live_out[b];
    for (size_t rev = bsums.size(); rev > 0; --rev) {
      const size_t s = rev - 1;
      live_after_b[s] = cur_l;
      const InsnSummary& ssum = bsums[s];
      if (!ssum.valid) {
        continue;
      }
      if (ssum.is_sequence) {
        if (ssum.is_call_seq) {
          cur_l = cur_l.AndNot(ssum.head.defs).Or(ssum.head.uses);
          cur_l = cur_l.AndNot(ssum.slot.defs).Or(ssum.slot.uses);
        } else {
          cur_l = cur_l.AndNot(ssum.slot.defs).Or(ssum.slot.uses);
          cur_l = cur_l.AndNot(ssum.head.defs).Or(ssum.head.uses);
        }
      } else {
        cur_l = cur_l.AndNot(ssum.single.defs).Or(ssum.single.uses);
      }
    }
    const size_t j_begin = (b == start_b) ? (start_i + 1) : 0;
    for (size_t j = j_begin; j < bsums.size(); ++j) {
      const InsnSummary& jsum = bsums[j];
      if (!jsum.valid || jsum.is_sequence) {
        continue;
      }
      const RtlExpr& jpat = jsum.top_pn.pattern;
      if (jpat.op == RtlOp::kNote || jpat.op == RtlOp::kAddrVec || jpat.op == RtlOp::kAddrDiffVec) {
        continue;
      }
      if (jsum.single.is_call) {
        if (jsum.top_pn.has_explicit_call_fusage) {
          for (const RtlExpr& fu : jsum.top_pn.call_fusage) {
            if (fu.op == RtlOp::kUse && !fu.children.empty() && fu.children[0].IsHardReg() &&
                !fu.children[0].IsArgPointerReg() &&
                MakeSpanBitSet(fu.children[0].RegNo(), fu.children[0].mode, df.gp64, df.fp64)
                    .Intersects(reg_mask)) {
              return false;
            }
          }
        } else if (jsum.single.uses.Intersects(reg_mask)) {
          return false;
        }
        redefined_by_cross_bank_mtc1 = false;
        continue;
      }
      for (const RtlRegNote& n : jsum.top_pn.reg_notes) {
        if (n.kind == RtlMachineMode::kRegDead && n.datum.IsHardReg() &&
            !n.datum.IsArgPointerReg() && n.datum.RegNo() < kMaxTrackedHardReg &&
            MakeSpanBitSet(n.datum.RegNo(), n.datum.mode, df.gp64, df.fp64).Intersects(reg_mask)) {
          return false;
        }
      }
      if (!IsControlTransferPattern(jpat) && jpat.IsSet() && jpat.children.size() == 2) {
        const int dreg = TrueRegnum(jpat.SetDest());
        const int sreg = TrueRegnum(jpat.SetSrc());
        if (dreg >= 0 && dreg < kFirstHardPseudoReg && sreg >= 0 && sreg < kFirstHardPseudoReg &&
            dreg != sreg && dreg >= regno && dreg < regno + nregs) {
          if (intervening_shields > 0) {
            --intervening_shields;
          } else {
            return true;
          }
        }
      }
      if (jpat.op != RtlOp::kUse && jpat.op != RtlOp::kClobber && !redefined_by_cross_bank_mtc1 &&
          jsum.single.uses.Intersects(reg_mask) && !jsum.single.defs.Intersects(reg_mask) &&
          !live_after_b[j].Intersects(reg_mask)) {
        ++intervening_shields;
      }
      if (regno >= 32 && jpat.IsSet() && jpat.children.size() == 2 && jpat.SetDest().IsHardReg() &&
          !jpat.SetDest().IsArgPointerReg() && jpat.SetSrc().IsHardReg() &&
          !jpat.SetSrc().IsArgPointerReg() && jpat.SetDest().RegNo() >= regno &&
          jpat.SetDest().RegNo() < regno + nregs && jpat.SetSrc().RegNo() < 32) {
        redefined_by_cross_bank_mtc1 = true;
      } else if (jsum.single.defs.Intersects(reg_mask)) {
        redefined_by_cross_bank_mtc1 = false;
      }
    }
  }
  return false;
}

RtlExpr FindUsedRegExpr(const RtlExpr& root, int target_regno, RtlMachineMode fallback_mode) {
  const RtlExpr* found = nullptr;
  auto visit = [&](const auto& self, const RtlExpr& e, bool is_set_lhs) -> void {
    if (found != nullptr) {
      return;
    }
    if (e.IsSet()) {
      self(self, e.SetSrc(), false);
      self(self, e.SetDest(), true);
      return;
    }
    if (e.op == RtlOp::kClobber) {
      return;
    }
    if (e.IsReg()) {
      if (!is_set_lhs && !e.IsArgPointerReg() && e.RegNo() == target_regno) {
        found = &e;
      }
      return;
    }
    for (const RtlExpr& child : e.children) {
      self(self, child, false);
    }
  };
  visit(visit, root, false);
  return (found != nullptr) ? *found : MakeGccHardReg(fallback_mode, target_regno);
}

// Collects cross-bank `"f"` FPR input reload proxy candidates (`reload1.c:5640-6679`)
// where `reload` left `REG_DEAD src_gpr` on `<fp_op(fpr)>` instead of `fpr`.
void CollectCrossBankFprProxyCandidates(const RtlControlFlowGraph& cfg, const ConstZeroDataflow& df,
                                        size_t b, size_t i,
                                        const std::vector<InsnSummary>& block_sums,
                                        const HardRegBitSet& cur_live, HardRegBitSet* picked,
                                        std::vector<RtlExpr>* candidates,
                                        std::vector<std::pair<int, int>>* cand_proxy_regs) {
  const InsnSummary& isum = block_sums[i];
  const ElemSummary& esum = isum.single;
  const RtlExpr& ipat = isum.top_pn.pattern;
  const bool eligible_fp_cons =
      !esum.is_call && !IsControlTransferPattern(ipat) && ipat.op != RtlOp::kUse &&
      ipat.op != RtlOp::kClobber &&
      (!ipat.IsSet() || (!ipat.SetSrc().IsReg() && ipat.SetSrc().op != RtlOp::kMem));
  if (!eligible_fp_cons || i == 0) {
    return;
  }
  const HardRegBitSet pure_dying = esum.uses.AndNot(esum.defs).AndNot(cur_live);
  for (int fpr_r = 32; fpr_r < 64; ++fpr_r) {
    if (!pure_dying.Test(fpr_r)) {
      continue;
    }
    const RtlMachineMode fmode = esum.use_modes[static_cast<size_t>(fpr_r)];
    if (fmode != RtlMachineMode::kSf && fmode != RtlMachineMode::kDf) {
      continue;
    }
    const HardRegBitSet fpr_m = MakeSpanBitSet(fpr_r, fmode, df.gp64, df.fp64);
    if (cur_live.Intersects(fpr_m)) {
      continue;
    }
    for (size_t prev = i; prev > 0; --prev) {
      const size_t pi = prev - 1;
      const InsnSummary& psum = block_sums[pi];
      if (!psum.valid || psum.is_sequence) {
        break;
      }
      const RtlExpr& ppat = psum.top_pn.pattern;
      if (ppat.IsSet() && ppat.SetDest().IsReg() && !ppat.SetDest().flags.integrated &&
          ppat.SetDest().mode == fmode && ppat.SetDest().RegNo() == fpr_r &&
          ppat.SetSrc().IsReg() && ppat.SetSrc().mode == fmode && ppat.SetSrc().RegNo() >= 2 &&
          ppat.SetSrc().RegNo() < 32) {
        const int gpr_r = ppat.SetSrc().RegNo();
        const HardRegBitSet gpr_m = MakeSpanBitSet(gpr_r, fmode, df.gp64, df.fp64);
        bool gpr_intervening = false;
        for (size_t k = pi + 1; k < i; ++k) {
          if (block_sums[k].single.uses.Or(block_sums[k].single.defs).Intersects(gpr_m)) {
            gpr_intervening = true;
            break;
          }
        }
        const bool gpr_consumed_by_jump2 =
            IsConstZeroDeadConsumedByLaterJump2Move(cfg, df, b, i, gpr_r, fmode);
        if (!gpr_intervening && !gpr_consumed_by_jump2 && !esum.defs.Intersects(gpr_m) &&
            !cur_live.Intersects(gpr_m) &&
            !HasRegNote(psum.top_pn.reg_notes, RtlMachineMode::kRegDead, gpr_r) &&
            !HasRegNote(isum.top_pn.reg_notes, RtlMachineMode::kRegDead, gpr_r)) {
          candidates->push_back(ppat.SetSrc());
          cand_proxy_regs->emplace_back(gpr_r, fpr_r);
          picked->OrWith(fpr_m);
          picked->OrWith(gpr_m);
        } else if (!gpr_intervening &&
                   !HasRegNote(psum.top_pn.reg_notes, RtlMachineMode::kRegDead, gpr_r)) {
          // Cross-bank `"f"` input reload (`reload1.c:5640-6679`) from a still-live
          // `gpr_r` (or one whose `REG_DEAD` was consumed by `jump.c:452-458`):
          // `reload` never attaches `REG_DEAD fpr_r` on the FP consumer.
          picked->OrWith(fpr_m);
          if (gpr_consumed_by_jump2) {
            picked->OrWith(gpr_m);
          }
        }
        break;
      }
      if (psum.single.is_call || IsControlTransferPattern(ppat) ||
          psum.single.uses.Or(psum.single.defs).Intersects(fpr_m)) {
        break;
      }
    }
  }
}

// Collects single-MD (`hi`/`lo`) reload proxy candidates where `reload` left
// `REG_DEAD hi/lo` on the consumer of `mflo`/`mfhi`.
void CollectSingleMdProxyCandidates(size_t i, const std::vector<InsnSummary>& block_sums,
                                    const HardRegBitSet& cur_live, HardRegBitSet* picked,
                                    std::vector<RtlExpr>* candidates,
                                    std::vector<std::pair<int, int>>* cand_proxy_regs,
                                    std::optional<RtlExpr>* deferred_store_md_dead) {
  const InsnSummary& isum = block_sums[i];
  const ElemSummary& esum = isum.single;
  const RtlExpr& ipat = isum.top_pn.pattern;
  if (i == 0 || !ipat.IsSet() || esum.is_call || IsControlTransferPattern(ipat)) {
    return;
  }
  const RtlOp uop = ipat.SetSrc().op;
  const bool non_fp =
      ipat.SetDest().mode != RtlMachineMode::kSf && ipat.SetDest().mode != RtlMachineMode::kDf &&
      ipat.SetSrc().mode != RtlMachineMode::kSf && ipat.SetSrc().mode != RtlMachineMode::kDf;
  const bool is_mem_store_md = (uop == RtlOp::kReg && non_fp && ipat.SetDest().op == RtlOp::kMem);
  const bool elig_md_cons =
      (uop == RtlOp::kFloat && ipat.SetDest().IsReg()) || is_mem_store_md ||
      (non_fp && uop != RtlOp::kReg && uop != RtlOp::kMem && uop != RtlOp::kDiv &&
       uop != RtlOp::kUdiv && uop != RtlOp::kMod && uop != RtlOp::kUmod && uop != RtlOp::kMult &&
       uop != RtlOp::kFloat && uop != RtlOp::kUnsignedFloat);
  if (!elig_md_cons) {
    return;
  }
  HardRegBitSet hi_lo_mask;
  hi_lo_mask.Set(64);
  hi_lo_mask.Set(65);
  const HardRegBitSet pure_unpicked = esum.uses.AndNot(esum.defs).AndNot(cur_live).AndNot(*picked);
  for (int gpr_r = 2; gpr_r <= 25; ++gpr_r) {
    if (!pure_unpicked.Test(gpr_r) ||
        esum.use_modes[static_cast<size_t>(gpr_r)] != RtlMachineMode::kSi) {
      continue;
    }
    HardRegBitSet gpr_m;
    gpr_m.Set(gpr_r);
    for (size_t prev = i; prev > 0; --prev) {
      const size_t pi = prev - 1;
      const InsnSummary& psum = block_sums[pi];
      if (!psum.valid || psum.is_sequence) {
        break;
      }
      const RtlExpr& ppat = psum.top_pn.pattern;
      if (ppat.IsSet() && ppat.SetDest().IsReg() && !ppat.SetDest().flags.integrated &&
          ppat.SetDest().mode == RtlMachineMode::kSi && ppat.SetDest().RegNo() == gpr_r &&
          ppat.SetSrc().IsReg() && ppat.SetSrc().mode == RtlMachineMode::kSi &&
          (ppat.SetSrc().RegNo() == 64 || ppat.SetSrc().RegNo() == 65)) {
        const int md_r = ppat.SetSrc().RegNo();
        HardRegBitSet md_m;
        md_m.Set(md_r);
        const HardRegBitSet inter_mask = gpr_m.Or(hi_lo_mask);
        bool md_intervening = false;
        for (size_t k = pi + 1; k < i; ++k) {
          if (block_sums[k].single.uses.Or(block_sums[k].single.defs).Intersects(inter_mask)) {
            md_intervening = true;
            break;
          }
        }
        bool saw_md_prod = false;
        size_t md_prod_idx = i;
        for (size_t pre2 = pi; !md_intervening && pre2 > 0; --pre2) {
          const size_t qi = pre2 - 1;
          const InsnSummary& qsum = block_sums[qi];
          if (!qsum.valid || qsum.is_sequence) {
            break;
          }
          const RtlExpr& qpat = qsum.top_pn.pattern;
          if (qpat.op == RtlOp::kParallel && qpat.children.size() == 3 &&
              qpat.children[0].IsSet() && qpat.children[1].op == RtlOp::kClobber &&
              qpat.children[2].op == RtlOp::kClobber && qpat.children[0].SetDest().IsReg() &&
              qpat.children[0].SetDest().mode == RtlMachineMode::kSi &&
              qpat.children[0].SetDest().RegNo() == md_r &&
              ((md_r == 64 && qpat.children[0].SetSrc().op == RtlOp::kTruncate) ||
               (md_r == 65 && qpat.children[0].SetSrc().op == RtlOp::kMult))) {
            saw_md_prod = true;
            md_prod_idx = qi;
            break;
          }
          if (qsum.single.is_call || IsControlTransferPattern(qpat) ||
              qsum.single.uses.Or(qsum.single.defs).Intersects(md_m)) {
            break;
          }
        }
        bool other_md = false;
        for (size_t m = 0; saw_md_prod && m < block_sums.size(); ++m) {
          if (m == md_prod_idx || m == pi || !block_sums[m].valid) {
            continue;
          }
          HardRegBitSet m_touch;
          if (block_sums[m].is_sequence) {
            if (!block_sums[m].is_call_seq) {
              m_touch.OrWith(block_sums[m].head.uses);
              m_touch.OrWith(block_sums[m].head.defs);
            }
            m_touch.OrWith(block_sums[m].slot.uses);
            m_touch.OrWith(block_sums[m].slot.defs);
          } else if (!block_sums[m].single.is_call) {
            m_touch.OrWith(block_sums[m].single.uses);
            m_touch.OrWith(block_sums[m].single.defs);
          }
          if (m_touch.Intersects(hi_lo_mask)) {
            other_md = true;
            break;
          }
        }
        if (saw_md_prod && !other_md && !esum.defs.Intersects(md_m) && !cur_live.Intersects(md_m) &&
            !HasRegNote(psum.top_pn.reg_notes, RtlMachineMode::kRegDead, md_r) &&
            !HasRegNote(isum.top_pn.reg_notes, RtlMachineMode::kRegDead, md_r)) {
          if (is_mem_store_md) {
            *deferred_store_md_dead = MakeGccHardReg(RtlMachineMode::kSi, md_r);
          } else {
            candidates->push_back(MakeGccHardReg(RtlMachineMode::kSi, md_r));
          }
          cand_proxy_regs->emplace_back(md_r, gpr_r);
          picked->OrWith(gpr_m);
          picked->OrWith(md_m);
        }
        break;
      }
      if (psum.single.is_call || IsControlTransferPattern(ppat) ||
          psum.single.uses.Or(psum.single.defs).Intersects(gpr_m)) {
        break;
      }
    }
  }
}

// Orders selected delay-slot `REG_DEAD` candidates to match either `sched1`
// `attach_deaths_insn` (`sched.c:2779-3018`, `sched_note_order == true`) or
// `flow.c:2589-2603` `mark_used_regs` (`sched_note_order == false`).
void SortCandidatesInReadOrder(const RtlExpr& ipat,
                               const std::vector<std::pair<int, int>>& cand_proxy_regs,
                               size_t sort_count, bool sched_note_order,
                               std::vector<RtlExpr>* candidates) {
  auto read_rank = [&](const RtlExpr& cand) -> int {
    if (!cand.IsReg() || cand.IsArgPointerReg()) {
      return 1000000;
    }
    int target_reg = cand.RegNo();
    for (const auto& [src_r, dst_r] : cand_proxy_regs) {
      if (src_r == target_reg) {
        target_reg = dst_r;
        break;
      }
    }
    int ord = 0;
    int found = 1000000;
    auto walk = [&](const auto& self, const RtlExpr& e, bool set_p) -> void {
      if (found < 1000000 || e.op == RtlOp::kClobber) {
        return;
      }
      if (e.IsSet() && e.children.size() >= 2) {
        // `attach_deaths_insn` (`sched.c:2978-2986`) visits `SET_SRC` then
        // `SET_DEST` and prepends (`SET_DEST` `MEM` address first), whereas
        // `flow.c:2589-2603` (`mark_used_regs`) visits `SET_DEST` then
        // `SET_SRC` right-to-left and prepends (`SET_SRC` left-to-right first).
        if (sched_note_order) {
          self(self, e.SetDest(), true);
          self(self, e.SetSrc(), false);
        } else {
          self(self, e.SetSrc(), false);
          self(self, e.SetDest(), true);
        }
        return;
      }
      if (e.IsMem() && !e.children.empty()) {
        self(self, e.children[0], false);
        return;
      }
      if (e.IsReg() && !e.IsArgPointerReg()) {
        if (!set_p) {
          if (e.RegNo() == target_reg) {
            found = ord;
            return;
          }
          ++ord;
        }
        return;
      }
      for (const RtlExpr& ch : e.children) {
        self(self, ch, set_p);
      }
    };
    walk(walk, ipat, false);
    return found;
  };
  std::stable_sort(
      candidates->begin(), candidates->begin() + static_cast<ptrdiff_t>(sort_count),
      [&](const RtlExpr& a, const RtlExpr& b_expr) { return read_rank(a) < read_rank(b_expr); });
}

// Resolves `(REG_DEAD (const_int 0))` notes on instruction `i` in block `b`
// (`reorg.c:918-920`) and restores notes shifted by `reorg.c:2282-2306`
// (`update_reg_dead_notes`) onto intervening shared readers `j > i`.
void ResolveSingleInsnConstZeroDeadNotes(
    const RtlControlFlowGraph& cfg, const ConstZeroDataflow& df, const ParsedCompilerFlags& flags,
    const HardRegBitSet& fixed_mask, size_t b, size_t i,
    const std::vector<HardRegBitSet>& live_after, std::vector<InsnSummary>* block_sums,
    RtlBasicBlock* blk, bool* block_changed, absl::btree_set<uint64_t>* resolved_locs) {
  InsnSummary& isum = (*block_sums)[i];
  const ElemSummary& esum = isum.single;
  const HardRegBitSet& cur_live = live_after[i];
  const size_t num_const_zero = CountConstZeroRegDeadNotes(isum.top_pn.reg_notes);
  if (num_const_zero == 0) {
    return;
  }

  std::vector<RtlExpr> candidates;
  std::vector<std::pair<int, int>> cand_proxy_regs;
  HardRegBitSet picked;
  auto collect_tier = [&](const HardRegBitSet& cand_mask) {
    for (int r = 1; r < kMaxTrackedHardReg;) {
      if (cand_mask.Test(r) && !picked.Test(r)) {
        const RtlMachineMode mode = esum.use_modes[static_cast<size_t>(r)];
        if (!HasRegNote(isum.top_pn.reg_notes, RtlMachineMode::kRegDead, r)) {
          candidates.push_back(FindUsedRegExpr(isum.top_pn.pattern, r, mode));
        }
        const int nregs = HardRegModeSpan(r, mode, df.gp64, df.fp64);
        picked.SetSpan(r, mode, df.gp64, df.fp64);
        r += nregs;
      } else {
        ++r;
      }
    }
  };

  CollectCrossBankFprProxyCandidates(cfg, df, b, i, *block_sums, cur_live, &picked, &candidates,
                                     &cand_proxy_regs);
  std::optional<RtlExpr> deferred_store_md_dead;
  CollectSingleMdProxyCandidates(i, *block_sums, cur_live, &picked, &candidates, &cand_proxy_regs,
                                 &deferred_store_md_dead);

  // Resolve 2-word uses (`DFmode`/`DImode`) whose low word is overwritten by a
  // 1-word destination and whose high word dies at instruction `i`.
  for (int r = 1; r + 1 < kMaxTrackedHardReg; ++r) {
    if (!esum.uses.Test(r) || picked.Test(r) || fixed_mask.Test(r)) {
      continue;
    }
    const RtlMachineMode mode = esum.use_modes[static_cast<size_t>(r)];
    if (HardRegModeSpan(r, mode, df.gp64, df.fp64) != 2) {
      continue;
    }
    if (esum.defs.Test(r) && esum.uses.Test(r + 1) && !esum.defs.Test(r + 1) &&
        !cur_live.Test(r + 1) && !fixed_mask.Test(r + 1)) {
      if (!HasRegNote(isum.top_pn.reg_notes, RtlMachineMode::kRegDead, r)) {
        candidates.push_back(FindUsedRegExpr(isum.top_pn.pattern, r, mode));
      }
      picked.Set(r);
      picked.Set(r + 1);
    }
  }

  // Exclude registers whose death in this same live range is already attributed
  // to an earlier pure reader (`flow.c:2510-2554`).
  HardRegBitSet already_dead_earlier;
  const HardRegBitSet raw_pure_dying =
      esum.uses.AndNot(esum.defs).AndNot(cur_live).AndNot(fixed_mask);
  for (int r = 1; r < kMaxTrackedHardReg; ++r) {
    if (!raw_pure_dying.Test(r)) {
      continue;
    }
    HardRegBitSet rm;
    rm.Set(r);
    for (size_t prev = i; prev > 0; --prev) {
      const InsnSummary& psum = (*block_sums)[prev - 1];
      if (!psum.valid || psum.is_sequence || psum.single.is_call ||
          IsControlTransferPattern(psum.top_pn.pattern)) {
        break;
      }
      if (psum.single.defs.Test(r)) {
        break;
      }
      const bool killed_in_prev = std::any_of(
          psum.top_pn.reg_notes.begin(), psum.top_pn.reg_notes.end(), [&](const RtlRegNote& n) {
            if (n.kind != RtlMachineMode::kRegDead || !n.datum.IsHardReg() ||
                n.datum.IsArgPointerReg() || n.datum.RegNo() >= kMaxTrackedHardReg) {
              return false;
            }
            return MakeSpanBitSet(n.datum.RegNo(), n.datum.mode, df.gp64, df.fp64).Intersects(rm);
          });
      if (killed_in_prev) {
        already_dead_earlier.Set(r);
        break;
      }
    }
  }

  HardRegBitSet jump2_consumed_pure;
  const HardRegBitSet eligible_pure = raw_pure_dying.AndNot(already_dead_earlier).AndNot(picked);
  for (int r = 1; r < kMaxTrackedHardReg; ++r) {
    if (eligible_pure.Test(r) && IsConstZeroDeadConsumedByLaterJump2Move(
                                     cfg, df, b, i, r, esum.use_modes[static_cast<size_t>(r)])) {
      jump2_consumed_pure.Set(r);
    }
  }
  collect_tier(raw_pure_dying.AndNot(already_dead_earlier).AndNot(jump2_consumed_pure));
  if (deferred_store_md_dead.has_value()) {
    candidates.push_back(*std::move(deferred_store_md_dead));
  }

  // Invert `reorg.c:2283-2306` (`update_reg_dead_notes`) on function-return
  // `(use (reg/i:M ret_reg))` before attributing self notes: at `-O1+`, a
  // terminal `(use (reg/i:M ret_reg))` ALWAYS carries `(REG_DEAD (reg/i:M ret_reg))`
  // in `.11.jump2` (`flow.c:2505-2534`), whereas `reorg` `split_insns` drops
  // dead notes from split pieces, so a stolen `(const_int 0)` on an unpacked
  // delay-slot insn referencing `ret_reg` belongs to that bare `USE` first.
  size_t restored_to_return_use = 0;
  if (flags.opt_level > 0 && num_const_zero > 0) {
    size_t remaining_budget = num_const_zero;
    HardRegBitSet redefined_since_i;
    for (size_t j = i + 1; remaining_budget > 0 && j < block_sums->size(); ++j) {
      InsnSummary& jsum = (*block_sums)[j];
      if (!jsum.valid) continue;
      if (jsum.is_sequence) {
        if (jsum.is_call_seq) break;
        if (!jsum.top_pn.pattern.children.empty()) {
          const RtlExpr& head_wrap = jsum.top_pn.pattern.children[0];
          if (head_wrap.op == RtlOp::kJumpInsn) break;
          auto head_pn = RtlPatternAndNotes::FromSequenceSubInsn(head_wrap);
          if (head_pn.ok() && IsControlTransferPattern(head_pn->pattern)) break;
        }
        redefined_since_i.OrWith(jsum.head.defs);
        redefined_since_i.OrWith(jsum.slot.defs);
        continue;
      }
      if (jsum.top_pn.pattern.op == RtlOp::kUse && jsum.top_pn.pattern.children.size() == 1 &&
          jsum.top_pn.pattern.children[0].IsHardReg() &&
          jsum.top_pn.pattern.children[0].flags.integrated) {
        const RtlExpr& ret_reg = jsum.top_pn.pattern.children[0];
        const HardRegBitSet ret_mask =
            MakeSpanBitSet(ret_reg.RegNo(), ret_reg.mode, df.gp64, df.fp64);
        if (!redefined_since_i.Intersects(ret_mask) &&
            !HasRegNote(jsum.top_pn.reg_notes, RtlMachineMode::kRegDead, ret_reg.RegNo()) &&
            HardRegReferencedInBody(ret_reg, isum.top_pn.pattern, df.gp64, df.fp64)) {
          jsum.top_pn.reg_notes.push_back(RtlRegNote{
              .kind = RtlMachineMode::kRegDead,
              .list_op = RtlOp::kExprList,
              .datum = ret_reg,
          });
          blk->instructions[j] = FormatInsnWithoutCallFusage(jsum.top_pn);
          if (blk->rtl_insns.size() == blk->instructions.size()) {
            blk->rtl_insns[j].canonical_pattern = blk->instructions[j];
          } else {
            *block_changed = true;
          }
          resolved_locs->insert((static_cast<uint64_t>(b) << 32) | static_cast<uint64_t>(j));
          ++restored_to_return_use;
          --remaining_budget;
        }
      }
      if (jsum.single.is_call || IsControlTransferPattern(jsum.top_pn.pattern)) {
        break;
      }
      redefined_since_i.OrWith(jsum.single.defs);
    }
  }

  collect_tier(esum.uses.And(esum.defs).AndNot(fixed_mask));
  collect_tier(raw_pure_dying.AndNot(already_dead_earlier).And(jump2_consumed_pure));

  // Invert `reorg.c:2282-2306` (`update_reg_dead_notes`): any excess
  // `(REG_DEAD (const_int 0))` notes were moved onto `trial` from an
  // intervening instruction `j > i` between `trial` and `delayed_insn`.
  // Never cross past a `CALL_INSN` or control-transfer instruction into
  // subsequent instructions beyond `delayed_insn`.
  const size_t effective_self_const_zero = num_const_zero - restored_to_return_use;
  size_t excess = (effective_self_const_zero > candidates.size())
                      ? (effective_self_const_zero - candidates.size())
                      : 0;
  for (size_t j = i + 1; excess > 0 && j + 1 < block_sums->size(); ++j) {
    InsnSummary& jsum = (*block_sums)[j];
    if (!jsum.valid) {
      continue;
    }
    if (jsum.is_sequence) {
      if (jsum.is_call_seq) {
        break;
      }
      if (!jsum.top_pn.pattern.children.empty()) {
        const RtlExpr& head_wrap = jsum.top_pn.pattern.children[0];
        if (head_wrap.op == RtlOp::kJumpInsn) {
          break;
        }
        auto head_pn = RtlPatternAndNotes::FromSequenceSubInsn(head_wrap);
        if (head_pn.ok() && IsControlTransferPattern(head_pn->pattern)) {
          break;
        }
      }
      continue;
    }
    const bool is_use_insn = (jsum.top_pn.pattern.op == RtlOp::kUse);
    const HardRegBitSet shared_uses = jsum.single.uses.And(esum.uses).AndNot(fixed_mask);
    for (int r = 1; excess > 0 && r < kMaxTrackedHardReg;) {
      if (shared_uses.Test(r)) {
        const RtlMachineMode jmode = jsum.single.use_modes[static_cast<size_t>(r)];
        const int nregs = HardRegModeSpan(r, jmode, df.gp64, df.fp64);
        const bool dies_at_j = is_use_insn || !live_after[j].Test(r) || jsum.single.defs.Test(r);
        if (dies_at_j && !HasRegNote(jsum.top_pn.reg_notes, RtlMachineMode::kRegDead, r)) {
          RtlRegNote restored_note;
          restored_note.kind = RtlMachineMode::kRegDead;
          restored_note.datum = FindUsedRegExpr(jsum.top_pn.pattern, r, jmode);
          jsum.top_pn.reg_notes.push_back(std::move(restored_note));
          blk->instructions[j] = FormatInsnWithoutCallFusage(jsum.top_pn);
          if (blk->rtl_insns.size() == blk->instructions.size()) {
            blk->rtl_insns[j].canonical_pattern = blk->instructions[j];
          } else {
            *block_changed = true;
          }
          resolved_locs->insert((static_cast<uint64_t>(b) << 32) | static_cast<uint64_t>(j));
          --excess;
        }
        r += nregs;
      } else {
        ++r;
      }
    }
    if (jsum.single.is_call || IsControlTransferPattern(jsum.top_pn.pattern)) {
      break;
    }
  }

  if (excess > 0) {
    collect_tier(esum.uses.AndNot(fixed_mask));
  }

  const size_t sort_count = std::min(effective_self_const_zero, candidates.size());
  if (sort_count >= 2) {
    SortCandidatesInReadOrder(isum.top_pn.pattern, cand_proxy_regs, sort_count, flags.RunsSched1(),
                              &candidates);
  }

  size_t cand_idx = 0;
  size_t emitted_self_notes = 0;
  std::vector<RtlRegNote> updated_notes;
  updated_notes.reserve(isum.top_pn.reg_notes.size());
  auto already_has_dead_reg = [&](int regno) {
    return HasRegNote(isum.top_pn.reg_notes, RtlMachineMode::kRegDead, regno) ||
           HasRegNote(updated_notes, RtlMachineMode::kRegDead, regno);
  };
  for (RtlRegNote& note : isum.top_pn.reg_notes) {
    if (note.kind == RtlMachineMode::kRegDead && note.datum.IsConstInt() &&
        note.datum.int_val == 0) {
      while (cand_idx < candidates.size() && candidates[cand_idx].IsReg() &&
             !candidates[cand_idx].IsArgPointerReg() &&
             already_has_dead_reg(candidates[cand_idx].RegNo())) {
        ++cand_idx;
      }
      if (emitted_self_notes < effective_self_const_zero && cand_idx < candidates.size()) {
        note.datum = candidates[cand_idx++];
        updated_notes.push_back(std::move(note));
        ++emitted_self_notes;
      }
    } else {
      updated_notes.push_back(std::move(note));
    }
  }
  isum.top_pn.reg_notes = std::move(updated_notes);
  blk->instructions[i] = FormatInsnWithoutCallFusage(isum.top_pn);
  if (blk->rtl_insns.size() == blk->instructions.size()) {
    blk->rtl_insns[i].canonical_pattern = blk->instructions[i];
  } else {
    *block_changed = true;
  }
  resolved_locs->insert((static_cast<uint64_t>(b) << 32) | static_cast<uint64_t>(i));
}

std::optional<int64_t> ExtractSimpleSpSlotOffset(const RtlExpr& expr) {
  if (!expr.IsMem() || expr.flags.volatil || expr.children.size() != 1) {
    return std::nullopt;
  }
  const int sz = StackSlotModeByteSize(expr.mode);
  if (sz <= 0) {
    return std::nullopt;
  }
  const std::optional<int64_t> off = ExtractStackBaseOffset(expr.children[0], /*base_regno=*/29);
  if (!off.has_value() || *off < 0) {
    return std::nullopt;
  }
  return off;
}

// Upgrades resolved `(REG_DEAD (reg scr))` notes on `resolved_locs` to
// `(REG_DEAD (mem [sp+off]))` (or strips if the spill slot remains live) using
// `stack_frame_slot_classifier::ClassifyPostReloadFrameSlots`
// (`reload1.c:2352-2384`, `reorg.c:918-920`).
void UpgradeResolvedSpillSlotDeadNotes(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                                       const absl::btree_set<uint64_t>& resolved_locs) {
  const ConstZeroDataflow post_df = ComputeConstZeroDataflow(*cfg, profile);
  const size_t nb = cfg->rpo_blocks.size();
  std::vector<std::vector<RtlPatternAndNotes>> parsed_blocks(nb);
  for (size_t b = 0; b < nb; ++b) {
    parsed_blocks[b].reserve(post_df.block_summaries[b].size());
    for (const InsnSummary& isum : post_df.block_summaries[b]) {
      parsed_blocks[b].push_back(isum.top_pn);
    }
  }
  const PostReloadFrameSlotClassification frame_slots =
      ClassifyPostReloadFrameSlots(*cfg, parsed_blocks, post_df.gp64, post_df.fp64,
                                   PostReloadFrameSlotOptions{
                                       .allow_write_only_inherited_output_reloads =
                                           (ParseProfileForConstZero(profile).opt_level > 0),
                                   });
  if (frame_slots.proven_reload_spill_offsets.empty()) {
    return;
  }

  // Backward spill-slot liveness across RPO blocks for each proven reload slot.
  absl::btree_map<int64_t, std::vector<bool>> spill_live_out;
  for (int64_t off : frame_slots.proven_reload_spill_offsets) {
    std::vector<bool> lin(nb, false);
    std::vector<bool> lout(nb, false);
    bool chg = true;
    while (chg) {
      chg = false;
      for (size_t rev_b = nb; rev_b > 0; --rev_b) {
        const size_t b = rev_b - 1;
        bool out_val = false;
        for (size_t succ : cfg->rpo_blocks[b].successors) {
          if (succ < nb && lin[succ]) {
            out_val = true;
          }
        }
        lout[b] = out_val;
        bool cur = out_val;
        for (size_t rev_i = parsed_blocks[b].size(); rev_i > 0; --rev_i) {
          const RtlExpr& pat = parsed_blocks[b][rev_i - 1].pattern;
          if (!pat.IsSet()) {
            continue;
          }
          if (const auto d_off = ExtractSimpleSpSlotOffset(pat.SetDest());
              d_off.has_value() && *d_off == off) {
            cur = false;
          } else if (const auto s_off = ExtractSimpleSpSlotOffset(pat.SetSrc());
                     s_off.has_value() && *s_off == off) {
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

  for (size_t b = 0; b < nb; ++b) {
    RtlBasicBlock& blk = cfg->rpo_blocks[b];
    const auto& bsums = post_df.block_summaries[b];
    const size_t ns = bsums.size();
    std::vector<HardRegBitSet> live_after(ns);
    HardRegBitSet cur_l = post_df.live_out[b];
    for (size_t rev = ns; rev > 0; --rev) {
      const size_t s = rev - 1;
      live_after[s] = cur_l;
      if (bsums[s].valid && !bsums[s].is_sequence) {
        cur_l = cur_l.AndNot(bsums[s].single.defs).Or(bsums[s].single.uses);
      }
    }
    absl::btree_map<int64_t, std::vector<bool>> slot_live_after;
    for (int64_t off : frame_slots.proven_reload_spill_offsets) {
      std::vector<bool> la(ns, false);
      bool cur = spill_live_out[off][b];
      for (size_t rev = ns; rev > 0; --rev) {
        const size_t idx = rev - 1;
        la[idx] = cur;
        const RtlExpr& pat = parsed_blocks[b][idx].pattern;
        if (!pat.IsSet()) {
          continue;
        }
        if (const auto d_off = ExtractSimpleSpSlotOffset(pat.SetDest());
            d_off.has_value() && *d_off == off) {
          cur = false;
        } else if (const auto s_off = ExtractSimpleSpSlotOffset(pat.SetSrc());
                   s_off.has_value() && *s_off == off) {
          cur = true;
        }
      }
      slot_live_after[off] = std::move(la);
    }

    auto apply_to_resolved_last_u = [&](size_t s, int64_t off, int scr, const HardRegBitSet& scr_m,
                                        const RtlExpr& slot_mem) {
      size_t last_u = ns;
      bool slot_reloaded_between = false;
      for (size_t k = s + 1; k < ns; ++k) {
        const RtlExpr& kpat = parsed_blocks[b][k].pattern;
        if (kpat.IsSet()) {
          if (const auto k_off = ExtractSimpleSpSlotOffset(kpat.SetSrc());
              k_off.has_value() && *k_off == off) {
            slot_reloaded_between = true;
          }
        }
        if (bsums[k].single.uses.Intersects(scr_m)) {
          last_u = k;
          if (!live_after[k].Intersects(scr_m)) {
            break;
          }
        }
        if (bsums[k].single.defs.Intersects(scr_m) || bsums[k].single.is_call ||
            IsControlTransferPattern(kpat)) {
          break;
        }
      }
      if (last_u >= ns || live_after[last_u].Intersects(scr_m)) {
        return;
      }
      const uint64_t loc_key = (static_cast<uint64_t>(b) << 32) | static_cast<uint64_t>(last_u);
      if (!resolved_locs.contains(loc_key)) {
        return;
      }
      const bool slot_dies = !slot_reloaded_between && !slot_live_after[off][s];
      auto& notes = parsed_blocks[b][last_u].reg_notes;
      bool dirty = false;
      if (slot_dies) {
        for (RtlRegNote& n : notes) {
          if (n.kind == RtlMachineMode::kRegDead && n.datum.IsReg() && n.datum.RegNo() == scr) {
            n.datum = slot_mem;
            dirty = true;
            break;
          }
        }
      } else {
        const size_t before = notes.size();
        notes.erase(std::remove_if(notes.begin(), notes.end(),
                                   [scr](const RtlRegNote& n) {
                                     return n.kind == RtlMachineMode::kRegDead && n.datum.IsReg() &&
                                            n.datum.RegNo() == scr;
                                   }),
                    notes.end());
        dirty = (notes.size() != before);
      }
      if (dirty) {
        blk.instructions[last_u] = FormatInsnWithoutCallFusage(parsed_blocks[b][last_u]);
        if (blk.rtl_insns.size() == blk.instructions.size()) {
          blk.rtl_insns[last_u].canonical_pattern = blk.instructions[last_u];
        }
      }
    };

    for (size_t s = 0; s < ns; ++s) {
      const RtlExpr& pat = parsed_blocks[b][s].pattern;
      if (!pat.IsSet()) {
        continue;
      }
      if (const auto d_off = ExtractSimpleSpSlotOffset(pat.SetDest());
          d_off.has_value() && pat.SetSrc().IsReg() &&
          frame_slots.proven_reload_spill_offsets.contains(*d_off)) {
        const int scr = pat.SetSrc().RegNo();
        const HardRegBitSet scr_m =
            MakeSpanBitSet(scr, pat.SetSrc().mode, post_df.gp64, post_df.fp64);
        bool pure_output_reload_scratch = false;
        for (size_t prev = s; prev > 0; --prev) {
          const size_t pi = prev - 1;
          if (bsums[pi].single.defs.Intersects(scr_m)) {
            const RtlExpr& pdef = parsed_blocks[b][pi].pattern;
            pure_output_reload_scratch = pdef.IsSet() && !pdef.SetSrc().IsReg();
            break;
          }
          if (bsums[pi].single.is_call || IsControlTransferPattern(parsed_blocks[b][pi].pattern)) {
            break;
          }
        }
        if (pure_output_reload_scratch && live_after[s].Intersects(scr_m)) {
          apply_to_resolved_last_u(s, *d_off, scr, scr_m, pat.SetDest());
        }
      } else if (const auto s_off = ExtractSimpleSpSlotOffset(pat.SetSrc());
                 s_off.has_value() && pat.SetDest().IsReg() &&
                 frame_slots.proven_reload_spill_offsets.contains(*s_off)) {
        const int scr = pat.SetDest().RegNo();
        const HardRegBitSet scr_m =
            MakeSpanBitSet(scr, pat.SetDest().mode, post_df.gp64, post_df.fp64);
        apply_to_resolved_last_u(s, *s_off, scr, scr_m, pat.SetSrc());
      }
    }
  }
}

}  // namespace

void ResolvePostReloadConstZeroRegDeadNotes(RtlControlFlowGraph* cfg,
                                            const CompilationProfile& profile) {
  if (cfg == nullptr || cfg->rpo_blocks.empty()) {
    return;
  }
  const ParsedCompilerFlags flags = ParseProfileForConstZero(profile);
  if (flags.opt_level <= 0) {
    return;
  }
  bool has_const_zero_dead = false;
  for (const auto& blk : cfg->rpo_blocks) {
    for (const std::string& pat : blk.instructions) {
      auto parsed = ParsePatternAndNotes(pat);
      if (parsed.ok() && CountConstZeroRegDeadNotes(parsed->reg_notes) > 0) {
        has_const_zero_dead = true;
        break;
      }
    }
    if (has_const_zero_dead) {
      break;
    }
  }
  if (!has_const_zero_dead) {
    return;
  }

  const ConstZeroDataflow df = ComputeConstZeroDataflow(*cfg, profile);
  HardRegBitSet fixed_mask;
  fixed_mask.Set(0);
  fixed_mask.Set(28);
  fixed_mask.Set(29);
  if (cfg->sideband.frame_pointer_needed) {
    fixed_mask.Set(30);
  }

  absl::btree_set<uint64_t> resolved_locs;
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    RtlBasicBlock& blk = cfg->rpo_blocks[b];
    std::vector<InsnSummary> block_sums = df.block_summaries[b];
    std::vector<HardRegBitSet> live_after(block_sums.size());
    HardRegBitSet cur_live = df.live_out[b];
    bool block_changed = false;
    for (size_t rev_i = block_sums.size(); rev_i > 0; --rev_i) {
      const size_t i = rev_i - 1;
      live_after[i] = cur_live;
      const InsnSummary& isum = block_sums[i];
      if (!isum.valid) {
        continue;
      }
      if (isum.is_sequence) {
        if (isum.is_call_seq) {
          cur_live = cur_live.AndNot(isum.head.defs).Or(isum.head.uses);
          cur_live = cur_live.AndNot(isum.slot.defs).Or(isum.slot.uses);
        } else {
          cur_live = cur_live.AndNot(isum.slot.defs).Or(isum.slot.uses);
          cur_live = cur_live.AndNot(isum.head.defs).Or(isum.head.uses);
        }
        continue;
      }
      ResolveSingleInsnConstZeroDeadNotes(*cfg, df, flags, fixed_mask, b, i, live_after,
                                          &block_sums, &blk, &block_changed, &resolved_locs);
      cur_live = cur_live.AndNot(block_sums[i].single.defs).Or(block_sums[i].single.uses);
    }
    if (block_changed) {
      blk.SyncRtlInsnsFromInstructions();
    }
  }

  if (!resolved_locs.empty()) {
    UpgradeResolvedSpillSlotDeadNotes(cfg, profile, resolved_locs);
  }
}

void ResolvePostReloadConstZeroRegDeadNotes(RtlControlFlowGraph* cfg) {
  const CompilationProfile default_profile{.optimize_level = 2};
  ResolvePostReloadConstZeroRegDeadNotes(cfg, default_profile);
}

void RepairPostStage1ChangedLivenessDeadNotes(const RtlControlFlowGraph& pre_cfg,
                                              const CompilationProfile& profile,
                                              const BlockProvenance& prov,
                                              RtlControlFlowGraph* post_cfg) {
  auto has_seq_or_epil = [](const RtlControlFlowGraph& cfg) {
    if (cfg.sideband.epilogue_delay_pattern.has_value() &&
        !cfg.sideband.epilogue_delay_pattern->empty()) {
      return true;
    }
    return std::any_of(cfg.rpo_blocks.begin(), cfg.rpo_blocks.end(), [](const RtlBasicBlock& b) {
      return std::any_of(b.instructions.begin(), b.instructions.end(), [](const std::string& s) {
        const auto pn = ParsePatternAndNotes(s);
        return pn.ok() && pn->pattern.op == RtlOp::kSequence;
      });
    });
  };
  if (post_cfg == nullptr || pre_cfg.pass != RtlPassKind::kDbr || post_cfg->rpo_blocks.empty()) {
    return;
  }
  const ParsedCompilerFlags flags = ParseCompilationProfileFlags(profile);
  if (!flags.RunsOptimizerPasses() || has_seq_or_epil(*post_cfg) ||
      post_cfg->CompareAgainst(pre_cfg).MatchesExactly()) {
    return;
  }
  const HardRegDataflowResult pre_df = RunHardRegDataflow(pre_cfg, &profile);
  const HardRegDataflowResult post_df = RunHardRegDataflow(*post_cfg, &profile);
  const bool gp64 = post_df.gp64;
  const bool fp64 = post_df.fp64;
  const HardRegMask fixed_mask =
      (HardRegMask{1} << 0) | (HardRegMask{1} << 28) | (HardRegMask{1} << 29) |
      (post_cfg->sideband.frame_pointer_needed ? (HardRegMask{1} << 30) : HardRegMask{0});

  auto normalize_pat = [&](RtlExpr e) -> std::string {
    auto walk = [&](const auto& self, RtlExpr& n) -> void {
      if (!gp64 && n.op == RtlOp::kSubreg && !n.children.empty() && n.children[0].IsHardReg() &&
          n.children[0].mode == RtlMachineMode::kDi && n.children[0].RegNo() < 32 &&
          n.mode == RtlMachineMode::kSi && (n.int_val == 0 || n.int_val == 1)) {
        n = lifter::MakeGccHardReg(RtlMachineMode::kSi, n.children[0].RegNo() + n.int_val);
        return;
      }
      if (n.IsReg()) n.flags = {};
      for (RtlExpr& ch : n.children) self(self, ch);
    };
    walk(walk, e);
    return e.ToGccPrintRtlString();
  };

  const size_t npre = pre_cfg.rpo_blocks.size();
  std::vector<absl::btree_set<std::string>> pre_standalone_pats(npre);
  std::vector<absl::btree_map<std::string, HardRegMask>> pre_slot_live_after(npre);
  std::vector<absl::btree_set<HardRegMask>> pre_bare_branch_uses(npre);
  std::vector<bool> pre_block_has_const_zero_slot(npre, false);
  std::vector<bool> pre_block_has_annulled_target_seq(npre, false);
  for (size_t pb = 0; pb < npre; ++pb) {
    HardRegMask pre_cur_live = pre_df.live_out[pb];
    const auto& psums = pre_df.block_summaries[pb];
    for (size_t rev = psums.size(); rev > 0; --rev) {
      const HardRegInsnSummary& isum = psums[rev - 1];
      if (!isum.valid) continue;
      if (isum.is_sequence) {
        if (!isum.head.is_note_or_pseudo) {
          pre_standalone_pats[pb].insert(normalize_pat(isum.head_pn.pattern));
        }
        pre_block_has_const_zero_slot[pb] =
            pre_block_has_const_zero_slot[pb] || HasRegDeadConstZeroNote(isum.slot_pn);
        pre_block_has_annulled_target_seq[pb] =
            pre_block_has_annulled_target_seq[pb] || isum.is_annulled_target_seq;
        if (isum.is_call_seq) {
          const HardRegMask after_slot = (pre_cur_live & ~isum.head.defs) | isum.head.uses;
          if (!isum.slot.is_note_or_pseudo) {
            pre_slot_live_after[pb][normalize_pat(isum.slot_pn.pattern)] |= after_slot;
          }
          pre_cur_live = (after_slot & ~isum.slot.defs) | isum.slot.uses;
        } else {
          if (!isum.slot.is_note_or_pseudo) {
            pre_slot_live_after[pb][normalize_pat(isum.slot_pn.pattern)] |= pre_cur_live;
          }
          const HardRegMask before_slot = (pre_cur_live & ~isum.slot.defs) | isum.slot.uses;
          pre_cur_live = isum.is_annulled_target_seq ? (pre_cur_live | before_slot) : before_slot;
          pre_cur_live = (pre_cur_live & ~isum.head.defs) | isum.head.uses;
        }
      } else {
        if (!isum.single.is_note_or_pseudo) {
          pre_standalone_pats[pb].insert(normalize_pat(isum.top_pn.pattern));
          if (IsControlTransferPattern(isum.top_pn.pattern)) {
            pre_bare_branch_uses[pb].insert(isum.single.uses);
          }
        }
        pre_cur_live = (pre_cur_live & ~isum.single.defs) | isum.single.uses;
      }
    }
  }

  auto prev_block_falls_through = [&](size_t b) -> bool {
    if (b == 0 || post_cfg->rpo_blocks[b].has_label) {
      return false;
    }
    const RtlBasicBlock& prev_blk = post_cfg->rpo_blocks[b - 1];
    if (prev_blk.has_trailing_barrier) {
      return false;
    }
    if (std::find(prev_blk.successors.begin(), prev_blk.successors.end(), b) ==
        prev_blk.successors.end()) {
      return false;
    }
    const auto& prev_sums = post_df.block_summaries[b - 1];
    for (size_t rev = prev_sums.size(); rev > 0; --rev) {
      const HardRegInsnSummary& ps = prev_sums[rev - 1];
      if (!ps.valid) {
        continue;
      }
      if (ps.is_sequence) {
        return false;
      }
      if (ps.single.is_note_or_pseudo) {
        continue;
      }
      const RtlExpr& ppat = ps.top_pn.pattern;
      if (IsTableJumpExpr(ppat) || ppat.op == RtlOp::kReturn ||
          (ppat.IsParallel() && !ppat.children.empty() && ppat.children[0].op == RtlOp::kReturn) ||
          (ppat.IsSet() && ppat.children.size() == 2 && ppat.SetDest().op == RtlOp::kPc &&
           ppat.SetSrc().op != RtlOp::kIfThenElse)) {
        return false;
      }
      break;
    }
    return true;
  };

  HardRegMask prev_block_end_scratch = 0;
  for (size_t b = 0; b < post_cfg->rpo_blocks.size(); ++b) {
    RtlBasicBlock& blk = post_cfg->rpo_blocks[b];
    const auto& sums = post_df.block_summaries[b];
    const size_t n = sums.size();
    if (!prev_block_falls_through(b)) prev_block_end_scratch = 0;
    if (n == 0) continue;

    HardRegMask pre_live_out_inter = ~HardRegMask{0};
    HardRegMask pre_live_out_union = 0;
    HardRegMask pre_live_in_inter = ~HardRegMask{0};
    bool have_pre = false;
    bool prov_had_const_zero_slot = false;
    bool prov_had_annulled_target_seq = false;
    if (b < prov.size()) {
      for (size_t pb : prov[b]) {
        if (pb < pre_df.live_out.size()) {
          pre_live_out_inter &= pre_df.live_out[pb];
          pre_live_out_union |= pre_df.live_out[pb];
          pre_live_in_inter &= pre_df.live_in[pb];
          prov_had_const_zero_slot = prov_had_const_zero_slot || pre_block_has_const_zero_slot[pb];
          prov_had_annulled_target_seq =
              prov_had_annulled_target_seq || pre_block_has_annulled_target_seq[pb];
          have_pre = true;
        }
      }
    }
    if (!have_pre) {
      pre_live_out_inter = 0;
      pre_live_in_inter = 0;
    }
    const HardRegMask post_lo = post_df.live_out[b];
    const HardRegMask newly_dead_at_exit = pre_live_out_inter & ~post_lo;
    const HardRegMask newly_live_at_exit =
        prov_had_const_zero_slot ? HardRegMask{0} : (post_lo & ~pre_live_out_union);
    const HardRegMask newly_live_at_entry = post_df.live_in[b] & ~pre_live_in_inter;

    std::vector<HardRegMask> live_after(n, 0);
    HardRegMask cur_live = post_lo;
    for (size_t rev = n; rev > 0; --rev) {
      const size_t i = rev - 1;
      live_after[i] = cur_live;
      if (sums[i].valid && !sums[i].is_sequence) {
        cur_live = (cur_live & ~sums[i].single.defs) | sums[i].single.uses;
      }
    }

    auto compute_restored_newly_dead_mask = [&](const RtlExpr& pat, HardRegMask pat_uses,
                                                HardRegMask const_int_mask) -> HardRegMask {
      if (!have_pre || b >= prov.size()) return ~HardRegMask{0};
      const bool is_branch = IsControlTransferPattern(pat);
      const std::string pat_str = normalize_pat(pat);
      std::string refolded_hi_half;
      std::string refolded_lo_half;
      if (!gp64 && pat.IsSet() && pat.children.size() == 2 && pat.SetSrc().IsHardReg() &&
          pat.SetSrc().mode == RtlMachineMode::kDi && pat.SetSrc().RegNo() < 32) {
        if (pat.SetDest().IsHardReg() && pat.SetDest().mode == RtlMachineMode::kDi &&
            pat.SetDest().RegNo() < 32) {
          refolded_hi_half = normalize_pat(
              RtlExpr::MakeSet(lifter::MakeGccHardReg(RtlMachineMode::kSi, pat.SetDest().RegNo()),
                               lifter::MakeGccHardReg(RtlMachineMode::kSi, pat.SetSrc().RegNo())));
          refolded_lo_half = normalize_pat(RtlExpr::MakeSet(
              lifter::MakeGccHardReg(RtlMachineMode::kSi, pat.SetDest().RegNo() + 1),
              lifter::MakeGccHardReg(RtlMachineMode::kSi, pat.SetSrc().RegNo() + 1)));
        } else if (pat.SetDest().IsMem() && pat.SetDest().mode == RtlMachineMode::kDi) {
          RtlExpr hi_mem = pat.SetDest();
          hi_mem.mode = RtlMachineMode::kSi;
          refolded_hi_half = normalize_pat(
              RtlExpr::MakeSet(std::move(hi_mem),
                               lifter::MakeGccHardReg(RtlMachineMode::kSi, pat.SetSrc().RegNo())));
        }
      }
      bool found_slot = false;
      bool pre_had_bare_branch = false;
      HardRegMask slot_pre_live = 0;
      for (size_t pb : prov[b]) {
        if (pb < pre_standalone_pats.size() &&
            (pre_standalone_pats[pb].contains(pat_str) ||
             (!refolded_hi_half.empty() && pre_standalone_pats[pb].contains(refolded_hi_half)) ||
             (!refolded_lo_half.empty() && pre_standalone_pats[pb].contains(refolded_lo_half)))) {
          return 0;
        }
        if (is_branch && pb < pre_bare_branch_uses.size() &&
            pre_bare_branch_uses[pb].contains(pat_uses)) {
          pre_had_bare_branch = true;
        }
        if (pb < pre_slot_live_after.size()) {
          if (const auto it = pre_slot_live_after[pb].find(pat_str);
              it != pre_slot_live_after[pb].end()) {
            found_slot = true;
            slot_pre_live |= it->second;
          }
        }
      }
      if (pre_had_bare_branch && !found_slot) return ~const_int_mask;
      return found_slot ? (slot_pre_live | newly_live_at_entry) : ~HardRegMask{0};
    };

    // Mirrors `reload1.c:4558, 5595-5640`: track stack-load, cross-bank, and
    // `const_double` reload scratches across label-free fallthrough blocks.
    std::vector<HardRegMask> reload_scratch_before(n, 0);
    std::vector<HardRegMask> const_int_before(n, 0);
    {
      HardRegMask cur_scratch = prev_block_end_scratch;
      HardRegMask cur_const_int = 0;
      for (size_t i = 0; i < n; ++i) {
        reload_scratch_before[i] = cur_scratch;
        const_int_before[i] = cur_const_int;
        if (!sums[i].valid || sums[i].is_sequence) {
          cur_scratch = 0;
          cur_const_int = 0;
          continue;
        }
        const HardRegElemSummary& esum = sums[i].single;
        if (esum.is_call) {
          cur_scratch = 0;
          cur_const_int = 0;
          continue;
        }
        cur_scratch &= ~esum.defs;
        cur_const_int &= ~esum.defs;
        const RtlExpr& pat = sums[i].top_pn.pattern;
        if (pat.IsSet() && pat.children.size() == 2 && pat.SetDest().IsHardReg() &&
            !pat.SetDest().IsArgPointerReg()) {
          const int dr = pat.SetDest().RegNo();
          const HardRegMask dm = HardRegBitMask(dr, pat.SetDest().mode, gp64, fp64);
          const bool is_stack_load =
              pat.SetSrc().IsMem() && !pat.SetSrc().flags.volatil &&
              (ExtractSimpleSpSlotOffset(pat.SetSrc()).has_value() ||
               (post_cfg->sideband.frame_pointer_needed && !pat.SetSrc().children.empty() &&
                ((pat.SetSrc().children[0].IsHardReg() && pat.SetSrc().children[0].RegNo() == 30) ||
                 (pat.SetSrc().children[0].op == RtlOp::kPlus &&
                  pat.SetSrc().children[0].children.size() == 2 &&
                  pat.SetSrc().children[0].children[0].IsHardReg() &&
                  pat.SetSrc().children[0].children[0].RegNo() == 30 &&
                  pat.SetSrc().children[0].children[1].IsConstInt()))));
          const bool is_cross_bank_move = pat.SetSrc().IsHardReg() &&
                                          !pat.SetSrc().IsArgPointerReg() &&
                                          ((dr >= 32) != (pat.SetSrc().RegNo() >= 32));
          if (is_stack_load || is_cross_bank_move || pat.SetSrc().op == RtlOp::kConstDouble) {
            cur_scratch |= dm;
          }
          if (pat.SetSrc().IsConstInt()) cur_const_int |= dm;
        }
      }
      prev_block_end_scratch = cur_scratch;
    }

    bool block_changed = false;
    HardRegMask killed_after_in_block = 0;
    for (size_t rev = n; rev > 0; --rev) {
      const size_t i = rev - 1;
      if (!sums[i].valid || sums[i].is_sequence) continue;
      const HardRegElemSummary& esum = sums[i].single;
      if (esum.is_note_or_pseudo || esum.is_call) {
        killed_after_in_block |= esum.defs;
        continue;
      }
      RtlPatternAndNotes pn = sums[i].top_pn;
      if (pn.pattern.op == RtlOp::kReturn || pn.pattern.op == RtlOp::kClobber ||
          (pn.pattern.IsParallel() && !pn.pattern.children.empty() &&
           pn.pattern.children[0].op == RtlOp::kReturn)) {
        killed_after_in_block |= esum.defs;
        continue;
      }

      const HardRegMask restored_newly_dead =
          compute_restored_newly_dead_mask(pn.pattern, esum.uses, const_int_before[i]);
      const HardRegMask exit_newly_dead_here = newly_dead_at_exit & ~killed_after_in_block;
      const bool skip_strip_on_annulled_jump =
          prov_had_annulled_target_seq && IsControlTransferPattern(pn.pattern);
      const HardRegMask exit_newly_live_here = skip_strip_on_annulled_jump
                                                   ? HardRegMask{0}
                                                   : (newly_live_at_exit & ~killed_after_in_block);
      const HardRegMask la = live_after[i];
      bool insn_changed = false;

      // 1. Strip provably stale `REG_DEAD` notes on registers made live-out by
      //    Stage 1 restoring a downstream reader (preserving `REG_DEAD` on
      //    annulled target-steal jumps and const-zero-handled blocks).
      if (exit_newly_live_here != 0) {
        const size_t before_sz = pn.reg_notes.size();
        pn.reg_notes.erase(
            std::remove_if(pn.reg_notes.begin(), pn.reg_notes.end(),
                           [&](const RtlRegNote& note) {
                             if (note.kind != RtlMachineMode::kRegDead || !note.datum.IsHardReg() ||
                                 note.datum.IsArgPointerReg()) {
                               return false;
                             }
                             const HardRegMask nm =
                                 HardRegBitMask(note.datum.RegNo(), note.datum.mode, gp64, fp64);
                             if (nm == 0 || (nm & esum.defs) != 0) return false;
                             return (nm & exit_newly_live_here) != 0 && (nm & la) == nm;
                           }),
            pn.reg_notes.end());
        if (pn.reg_notes.size() != before_sz) {
          insn_changed = true;
        }
      }

      // 2. Attach missing `REG_DEAD` notes on instructions newly restored or
      //    moved by Stage 1 (`restored_newly_dead`) and on registers whose
      //    block-exit liveness flipped from live-out to dead-out
      //    (`exit_newly_dead_here`), never fabricating notes on cross-bank
      //    `mtc1`/`mfc1` input reload copies.
      const HardRegMask pure_dying =
          esum.uses & ~esum.defs & ~la & ~fixed_mask & ~reload_scratch_before[i];
      const bool has_mem_dead =
          std::any_of(pn.reg_notes.begin(), pn.reg_notes.end(), [](const RtlRegNote& n) {
            return n.kind == RtlMachineMode::kRegDead && n.datum.IsMem();
          });
      // Skip cross-bank `mtc1`/`mfc1` input reload copies whose `REG_DEAD` on
      // the source register lives on the immediately following consumer.
      const bool is_cross_bank_reg_copy =
          pn.pattern.IsSet() && pn.pattern.children.size() == 2 &&
          pn.pattern.SetDest().IsHardReg() && pn.pattern.SetSrc().IsHardReg() &&
          ((pn.pattern.SetDest().RegNo() >= 32) != (pn.pattern.SetSrc().RegNo() >= 32));
      const HardRegMask eligible_mask = restored_newly_dead | exit_newly_dead_here;
      if (pure_dying != 0 && !has_mem_dead && !is_cross_bank_reg_copy && eligible_mask != 0) {
        HardRegMask existing_dead_mask = 0;
        for (const RtlRegNote& note : pn.reg_notes) {
          if (note.kind == RtlMachineMode::kRegDead && note.datum.IsHardReg() &&
              !note.datum.IsArgPointerReg()) {
            existing_dead_mask |= HardRegBitMask(note.datum.RegNo(), note.datum.mode, gp64, fp64);
          }
        }
        const HardRegMask eligible_missing = (pure_dying & ~existing_dead_mask) & eligible_mask;
        if (eligible_missing != 0) {
          for (int r = 1; r < kMipsFirstPseudoRegister;) {
            if ((eligible_missing & (HardRegMask{1} << r)) == 0) {
              ++r;
              continue;
            }
            const RtlMachineMode mode = esum.use_modes[r];
            const int span = std::max(1, MipsHardRegNregs(r, mode, gp64, fp64));
            const HardRegMask full_m = HardRegBitMask(r, mode, gp64, fp64);
            const bool full_dying = (full_m != 0) && ((full_m & pure_dying) == full_m);
            const RtlMachineMode note_mode =
                full_dying ? mode : ((gp64 && r < 32) ? RtlMachineMode::kDi : RtlMachineMode::kSi);
            const int note_span = full_dying ? span : 1;
            const HardRegMask note_m = HardRegBitMask(r, note_mode, gp64, fp64);
            if (full_dying && (existing_dead_mask & full_m) != 0) {
              // Upgrade a partial subword `REG_DEAD` (e.g. `(reg:SI 3 v1)`) to
              // the full multi-word read `(reg:DI 2 v0)`.
              pn.reg_notes.erase(
                  std::remove_if(pn.reg_notes.begin(), pn.reg_notes.end(),
                                 [&](const RtlRegNote& note) {
                                   if (note.kind != RtlMachineMode::kRegDead ||
                                       !note.datum.IsHardReg() || note.datum.IsArgPointerReg()) {
                                     return false;
                                   }
                                   const HardRegMask nm = HardRegBitMask(
                                       note.datum.RegNo(), note.datum.mode, gp64, fp64);
                                   return (nm & full_m) == nm;
                                 }),
                  pn.reg_notes.end());
            }
            RtlExpr datum = lifter::MakeGccHardReg(note_mode, r);
            if (full_dying && !esum.use_raw_modes[r].empty()) {
              datum.raw_mode = esum.use_raw_modes[r];
            }
            pn.reg_notes.insert(pn.reg_notes.begin(), RtlRegNote{
                                                          .kind = RtlMachineMode::kRegDead,
                                                          .list_op = RtlOp::kExprList,
                                                          .datum = std::move(datum),
                                                      });
            existing_dead_mask |= note_m;
            insn_changed = true;
            r += note_span;
          }
        }
      }

      if (insn_changed) {
        CanonicalizeInsnLivenessNoteOrder(&pn, /*sched_note_order=*/flags.RunsSched1(), gp64, fp64,
                                          /*reload_completed=*/true);
        blk.instructions[i] = FormatGccPrintRtlPatternAndNotes(
            pn.pattern, pn.reg_notes, pn.bracketed_notes, /*call_fusage=*/{});
        if (blk.rtl_insns.size() == blk.instructions.size()) {
          blk.rtl_insns[i].canonical_pattern = blk.instructions[i];
        }
        block_changed = true;
      }
      killed_after_in_block |= esum.defs;
    }
    if (block_changed && blk.rtl_insns.size() != blk.instructions.size()) {
      blk.SyncRtlInsnsFromInstructions();
    }
  }
}

}  // namespace rom_nom_nom::lifter
