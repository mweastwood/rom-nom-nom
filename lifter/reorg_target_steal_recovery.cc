#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/mips_idiom_utils.h"
#include "lifter/mips_reg_alloc_common.h"
#include "lifter/reorg_model.h"
#include "lifter/stack_frame_slot_classifier.h"

namespace rom_nom_nom::lifter {
namespace {

using RegMask = unsigned __int128;

struct TargetStealElem {
  RegMask uses = 0;
  RegMask defs = 0;
  RegMask explicit_sets = 0;
  bool is_call = false;
  bool is_note_or_pseudo = false;
};

struct TargetStealInsn {
  bool valid = false;
  bool is_sequence = false;
  bool is_call_seq = false;
  RtlExpr seq_head_wrap;
  RtlExpr seq_slot_wrap;
  RtlPatternAndNotes top_pn;
  RtlPatternAndNotes head_pn;
  RtlPatternAndNotes slot_pn;
  TargetStealElem single;
  TargetStealElem head;
  TargetStealElem slot;
};

RegMask HardRegBitMask(int regno, RtlMachineMode mode, bool gp64, bool fp64) {
  if (regno < 0 || regno >= kMipsFirstPseudoRegister) {
    return 0;
  }
  const int nregs = std::max(1, StackSlotHardRegNregs(regno, mode, gp64, fp64));
  RegMask mask = 0;
  for (int i = 0; i < nregs && regno + i < kMipsFirstPseudoRegister; ++i) {
    mask |= (RegMask{1} << (regno + i));
  }
  return mask;
}

bool PatternContainsCallOp(const RtlExpr& expr) {
  bool found = false;
  expr.Visit([&](const RtlExpr& n) {
    if (n.op == RtlOp::kCall || n.op == RtlOp::kCallInsn) {
      found = true;
    }
  });
  return found;
}

// Mirrors `rtl.h:499, 538` and `reorg_model.cc:37-40`: `/v` (`flags.volatil`)
// means volatile ONLY on `MEM` and `ASM_OPERANDS` (on `SYMBOL_REF` it is
// `SYMBOL_REF_FLAG` for `-G 8` small data, and on `REG` it is `REG_USERVAR_P`).
bool ExprHasMemOrVolatile(const RtlExpr& expr) {
  bool bad = false;
  expr.Visit([&](const RtlExpr& n) {
    if (n.op == RtlOp::kMem || n.op == RtlOp::kUnknown || n.op == RtlOp::kUnspecVolatile ||
        (n.op == RtlOp::kAsmOperands && n.flags.volatil)) {
      bad = true;
    }
  });
  return bad;
}

void AnalyzeTargetStealElem(const RtlExpr& pat, bool gp64, bool fp64, TargetStealElem* out) {
  *out = TargetStealElem{};
  if (pat.op == RtlOp::kNote || pat.op == RtlOp::kAddrVec || pat.op == RtlOp::kAddrDiffVec) {
    out->is_note_or_pseudo = true;
    return;
  }
  out->is_call = PatternContainsCallOp(pat);

  auto collect_reads = [&](const auto& self, const RtlExpr& e) -> void {
    if (e.IsHardReg() && !e.IsArgPointerReg()) {
      out->uses |= HardRegBitMask(e.RegNo(), e.mode, gp64, fp64);
      return;
    }
    if (e.op == RtlOp::kSubreg && e.children.size() == 1 && e.children[0].IsHardReg() &&
        !e.children[0].IsArgPointerReg()) {
      const int base = e.children[0].RegNo();
      const int word_off = static_cast<int>(e.int_val);
      out->uses |= HardRegBitMask(base + word_off, e.mode, gp64, fp64);
      return;
    }
    for (const RtlExpr& ch : e.children) {
      self(self, ch);
    }
  };

  auto analyze_top = [&](const RtlExpr& e) {
    if (e.IsSet() && e.children.size() == 2) {
      const RtlExpr& dst = e.SetDest();
      const RtlExpr& src = e.SetSrc();
      collect_reads(collect_reads, src);
      if (dst.IsHardReg() && !dst.IsArgPointerReg()) {
        const RegMask m = HardRegBitMask(dst.RegNo(), dst.mode, gp64, fp64);
        out->defs |= m;
        out->explicit_sets |= m;
      } else if (dst.op == RtlOp::kSubreg && dst.children.size() == 1 &&
                 dst.children[0].IsHardReg() && !dst.children[0].IsArgPointerReg()) {
        const int base = dst.children[0].RegNo();
        const int word_off = static_cast<int>(dst.int_val);
        const RegMask m = HardRegBitMask(base + word_off, dst.mode, gp64, fp64);
        out->defs |= m;
        out->explicit_sets |= m;
      } else if (dst.op == RtlOp::kZeroExtract || dst.op == RtlOp::kStrictLowPart) {
        if (!dst.children.empty() && dst.children[0].IsHardReg() &&
            !dst.children[0].IsArgPointerReg()) {
          const RegMask m =
              HardRegBitMask(dst.children[0].RegNo(), dst.children[0].mode, gp64, fp64);
          out->defs |= m;
          out->explicit_sets |= m;
          out->uses |= m;
        }
        for (size_t ci = 1; ci < dst.children.size(); ++ci) {
          collect_reads(collect_reads, dst.children[ci]);
        }
      } else if (dst.op == RtlOp::kMem) {
        collect_reads(collect_reads, dst);
      }
      return;
    }
    if (e.op == RtlOp::kClobber && !e.children.empty()) {
      const RtlExpr& tgt = e.children[0];
      if (tgt.IsHardReg() && !tgt.IsArgPointerReg()) {
        out->defs |= HardRegBitMask(tgt.RegNo(), tgt.mode, gp64, fp64);
      }
      return;
    }
    if (e.op == RtlOp::kUse) {
      collect_reads(collect_reads, e);
      return;
    }
    collect_reads(collect_reads, e);
  };

  if (pat.op == RtlOp::kParallel) {
    for (const RtlExpr& ch : pat.children) {
      analyze_top(ch);
    }
  } else {
    analyze_top(pat);
  }
}

std::vector<std::vector<TargetStealInsn>> BuildBlockSummaries(const RtlControlFlowGraph& cfg,
                                                              bool gp64, bool fp64) {
  const size_t n_blocks = cfg.rpo_blocks.size();
  std::vector<std::vector<TargetStealInsn>> out(n_blocks);
  for (size_t b = 0; b < n_blocks; ++b) {
    const auto& insns = cfg.rpo_blocks[b].instructions;
    out[b].resize(insns.size());
    for (size_t i = 0; i < insns.size(); ++i) {
      auto parsed = ParsePatternAndNotes(insns[i]);
      if (!parsed.ok()) {
        continue;
      }
      TargetStealInsn& ts = out[b][i];
      ts.valid = true;
      if (parsed->pattern.op == RtlOp::kSequence && parsed->pattern.children.size() == 2 &&
          !parsed->pattern.children[0].children.empty() &&
          !parsed->pattern.children[1].children.empty()) {
        auto h_pn = RtlPatternAndNotes::FromSequenceSubInsn(parsed->pattern.children[0]);
        auto s_pn = RtlPatternAndNotes::FromSequenceSubInsn(parsed->pattern.children[1]);
        if (h_pn.ok() && s_pn.ok()) {
          ts.is_sequence = true;
          ts.seq_head_wrap = parsed->pattern.children[0];
          ts.seq_slot_wrap = parsed->pattern.children[1];
          ts.is_call_seq = (ts.seq_head_wrap.op == RtlOp::kCallInsn);
          ts.head_pn = std::move(*h_pn);
          ts.slot_pn = std::move(*s_pn);
          if (i < cfg.rpo_blocks[b].rtl_insns.size() &&
              cfg.rpo_blocks[b].rtl_insns[i].has_explicit_call_fusage) {
            ts.head_pn.has_explicit_call_fusage = true;
            ts.head_pn.call_fusage = cfg.rpo_blocks[b].rtl_insns[i].call_fusage;
          }
          AnalyzeTargetStealElem(ts.head_pn.pattern, gp64, fp64, &ts.head);
          AnalyzeTargetStealElem(ts.slot_pn.pattern, gp64, fp64, &ts.slot);
          continue;
        }
      }
      ts.top_pn = std::move(*parsed);
      AnalyzeTargetStealElem(ts.top_pn.pattern, gp64, fp64, &ts.single);
    }
  }
  return out;
}

bool HasFallthroughEdge(const RtlControlFlowGraph& cfg, size_t b) {
  if (b + 1 >= cfg.rpo_blocks.size()) {
    return false;
  }
  const auto& succs = cfg.rpo_blocks[b].successors;
  return std::find(succs.begin(), succs.end(), b + 1) != succs.end();
}

bool IsSimpleUncondJumpPattern(const RtlExpr& pat) {
  return pat.IsSet() && pat.SetDest().op == RtlOp::kPc && pat.SetSrc().op == RtlOp::kLabelRef;
}

bool IsOppositeArithSelfPair(const RtlExpr& slot_pat, const RtlExpr& ft_pat) {
  if (!slot_pat.IsSet() || !slot_pat.SetDest().IsReg() || !ft_pat.IsSet() ||
      !ft_pat.SetDest().IsReg()) {
    return false;
  }
  const int dst_r = slot_pat.SetDest().RegNo();
  if (dst_r <= 0 || ft_pat.SetDest().RegNo() != dst_r) {
    return false;
  }
  const RtlExpr& s_src = slot_pat.SetSrc();
  const RtlExpr& f_src = ft_pat.SetSrc();
  if ((s_src.op != RtlOp::kPlus && s_src.op != RtlOp::kMinus) ||
      (f_src.op != RtlOp::kPlus && f_src.op != RtlOp::kMinus) || s_src.children.size() != 2 ||
      f_src.children.size() != 2 || !s_src.children[0].IsReg() ||
      s_src.children[0].RegNo() != dst_r || !f_src.children[0].IsReg() ||
      f_src.children[0].RegNo() != dst_r) {
    return false;
  }
  if (s_src.children[1].IsConstInt() && f_src.children[1].IsConstInt()) {
    const int64_t s_delta =
        (s_src.op == RtlOp::kMinus) ? -s_src.children[1].int_val : s_src.children[1].int_val;
    const int64_t f_delta =
        (f_src.op == RtlOp::kMinus) ? -f_src.children[1].int_val : f_src.children[1].int_val;
    return s_delta != 0 && f_delta == -s_delta;
  }
  if (s_src.children[1].IsReg() && f_src.children[1].IsReg()) {
    const int rhs_r = s_src.children[1].RegNo();
    return rhs_r > 0 && rhs_r != dst_r && f_src.children[1].RegNo() == rhs_r &&
           s_src.op != f_src.op;
  }
  return false;
}

const TargetStealInsn* FindLastRealActiveInsn(const std::vector<TargetStealInsn>& sums) {
  for (size_t rev = sums.size(); rev > 0; --rev) {
    const TargetStealInsn& s = sums[rev - 1];
    if (!s.valid || (!s.is_sequence && s.single.is_note_or_pseudo)) {
      continue;
    }
    return &s;
  }
  return nullptr;
}

void MarkSequenceSlotInStruct(RtlControlFlowGraph* cfg,
                              std::vector<std::vector<TargetStealInsn>>* sums_ptr, size_t blk_idx,
                              std::vector<size_t>* marked_blocks) {
  TargetStealInsn& isum = (*sums_ptr)[blk_idx].back();
  if (isum.seq_slot_wrap.flags.in_struct) {
    return;
  }
  isum.seq_slot_wrap.flags.in_struct = true;
  RtlPatternAndNotes seq_head_pn = isum.head_pn;
  if (isum.seq_head_wrap.op == RtlOp::kCallInsn) {
    seq_head_pn.reg_notes.clear();
    seq_head_pn.has_explicit_call_fusage = false;
    seq_head_pn.call_fusage.clear();
  }
  cfg->rpo_blocks[blk_idx].instructions.back() =
      RtlExpr::MakeSequence({
                                RtlExpr::MakeInsnWrapper(isum.seq_head_wrap.op,
                                                         isum.seq_head_wrap.flags, seq_head_pn),
                                RtlExpr::MakeInsnWrapper(isum.seq_slot_wrap.op,
                                                         isum.seq_slot_wrap.flags, isum.slot_pn),
                            })
          .ToGccPrintRtlString();
  cfg->rpo_blocks[blk_idx].SyncRtlInsnsFromInstructions();
  if (isum.head_pn.has_explicit_call_fusage && !cfg->rpo_blocks[blk_idx].rtl_insns.empty()) {
    cfg->rpo_blocks[blk_idx].rtl_insns.back().has_explicit_call_fusage = true;
    cfg->rpo_blocks[blk_idx].rtl_insns.back().call_fusage = isum.head_pn.call_fusage;
  }
  marked_blocks->push_back(blk_idx);
}

int ExtractGp32SiRegno(const RtlExpr& e) {
  if (e.IsHardReg() && !e.IsArgPointerReg() && e.mode == RtlMachineMode::kSi) {
    return (e.RegNo() >= 1 && e.RegNo() < 32) ? e.RegNo() : -1;
  }
  if (e.IsSubreg() && e.mode == RtlMachineMode::kSi && e.children.size() == 1 &&
      e.children[0].IsHardReg() && !e.children[0].IsArgPointerReg() &&
      (e.children[0].mode == RtlMachineMode::kDi || e.children[0].mode == RtlMachineMode::kDf) &&
      (e.int_val == 0 || e.int_val == 1)) {
    const int r = e.children[0].RegNo() + static_cast<int>(e.int_val);
    return (r >= 1 && r < 32) ? r : -1;
  }
  return -1;
}

// Mirrors `reorg.c:3300, 3380` (`try_split`) + `config/mips/mips.md` GP32
// big-endian `DI`/`DF` `define_split` family: returns true iff `s_pat` (#0 in
// `b`'s slot) and `t_pat` (#1 at `target_b[0]`) match a valid split pair
// (`one_cmpldi2` `1781`, `nordi3` `1824`, `anddi3` `1876`, `iordi3` `1934`,
// `xordi3` `1979`, `movdi_internal` `3050`, `movdf_internal2` `3540`,
// `ashldi3_internal2/3` `3789, 3862`, `ashrdi3_internal2/3` `4015, 4087`,
// `lshrdi3_internal2/3` `4241, 4313`, `adddi3_internal_1/2` `453, 519`,
// `subdi3_internal/_2` `679, 743`).
bool IsGp32SplitDiTargetPair(const RtlExpr& s_pat, const RtlExpr& t_pat) {
  if (!s_pat.IsSet() || !t_pat.IsSet()) return false;
  const int s_dst = ExtractGp32SiRegno(s_pat.SetDest());
  const int t_dst = ExtractGp32SiRegno(t_pat.SetDest());
  if (s_dst < 1 || t_dst < 1) return false;
  const RtlExpr& s_src = s_pat.SetSrc();
  const RtlExpr& t_src = t_pat.SetSrc();
  auto is_pair = [](const RtlExpr& hi, const RtlExpr& lo) {
    const int r = ExtractGp32SiRegno(hi);
    return IsValidGp32DiPair(r) && ExtractGp32SiRegno(lo) == r + 1;
  };
  auto lo_gpr = [](const RtlExpr& e) {
    const int r = ExtractGp32SiRegno(e);
    return (r >= 3 && IsValidGp32DiPair(r - 1)) ? r : -1;
  };
  auto imm_in = [](const RtlExpr& e, int64_t lo, int64_t hi) {
    return e.IsConstInt() && e.int_val >= lo && e.int_val < hi;
  };

  if (IsValidGp32DiPair(s_dst) && t_dst == s_dst + 1) {
    if (is_pair(s_src, t_src) && ExtractGp32SiRegno(s_src) != s_dst) return true;  // movdi/movdf
    if (s_src.op == RtlOp::kNot && t_src.op == RtlOp::kNot && s_src.children.size() == 1 &&
        t_src.children.size() == 1) {
      const RtlExpr& sc = s_src.children[0];
      const RtlExpr& tc = t_src.children[0];
      if (is_pair(sc, tc)) return true;  // one_cmpldi2
      if (sc.op == RtlOp::kIor && tc.op == RtlOp::kIor && sc.children.size() == 2 &&
          tc.children.size() == 2 && is_pair(sc.children[0], tc.children[0]) &&
          is_pair(sc.children[1], tc.children[1])) {
        return true;  // nordi3
      }
    }
    if ((s_src.op == RtlOp::kAnd || s_src.op == RtlOp::kIor || s_src.op == RtlOp::kXor) &&
        t_src.op == s_src.op && s_src.children.size() == 2 && t_src.children.size() == 2 &&
        is_pair(s_src.children[0], t_src.children[0]) &&
        is_pair(s_src.children[1], t_src.children[1])) {
      return true;  // anddi3/iordi3/xordi3
    }
    if (s_src.op == RtlOp::kAshift && s_src.children.size() == 2 && lo_gpr(s_src.children[0]) > 0 &&
        imm_in(s_src.children[1], 0, 32) && t_src.IsConstInt() && t_src.int_val == 0) {
      return true;  // ashldi3_internal2
    }
  }
  if (IsValidGp32DiPair(t_dst) && s_dst == t_dst + 1 && s_src.children.size() == 2) {
    const int s_hi = ExtractGp32SiRegno(s_src.children[0]);
    if (IsValidGp32DiPair(s_hi) && imm_in(s_src.children[1], 0, 32)) {
      if (s_src.op == RtlOp::kAshiftrt && t_src.op == RtlOp::kAshiftrt &&
          t_src.children.size() == 2 && ExtractGp32SiRegno(t_src.children[0]) == s_hi &&
          t_src.children[1].IsConstInt() && t_src.children[1].int_val == 31) {
        return true;  // ashrdi3_internal2
      }
      if (s_src.op == RtlOp::kLshiftrt && t_src.IsConstInt() && t_src.int_val == 0) {
        return true;  // lshrdi3_internal2
      }
    }
  }
  if (s_src.children.size() == 2 && t_src.children.size() == 2) {
    if (IsValidGp32DiPair(s_dst) && t_dst != s_dst && t_dst != s_dst + 1 &&
        s_src.op == RtlOp::kAshift && t_src.op == RtlOp::kLshiftrt &&
        is_pair(s_src.children[0], t_src.children[0]) && imm_in(s_src.children[1], 1, 32) &&
        t_src.children[1].IsConstInt() &&
        t_src.children[1].int_val == 32 - s_src.children[1].int_val) {
      return true;  // ashldi3_internal3
    }
    if (lo_gpr(s_pat.SetDest()) > 0 && t_dst != s_dst && t_dst != s_dst - 1) {
      if (s_src.op == RtlOp::kLshiftrt && t_src.op == RtlOp::kAshift &&
          is_pair(t_src.children[0], s_src.children[0]) && imm_in(s_src.children[1], 1, 32) &&
          t_src.children[1].IsConstInt() &&
          t_src.children[1].int_val == 32 - s_src.children[1].int_val) {
        return true;  // ashrdi3_internal3 / lshrdi3_internal3
      }
      if (s_src.op == RtlOp::kPlus && t_src.op == RtlOp::kLtu &&
          ExtractGp32SiRegno(t_src.children[0]) == s_dst && lo_gpr(s_src.children[0]) > 0) {
        const int s1_lo = lo_gpr(s_src.children[0]);
        const int s2_lo = lo_gpr(s_src.children[1]);
        if ((s2_lo > 0 && (ExtractGp32SiRegno(t_src.children[1]) == s2_lo ||
                           ExtractGp32SiRegno(t_src.children[1]) == s1_lo)) ||
            (s_src.children[1].IsConstInt() && s_src.children[1].int_val > 0 &&
             t_src.children[1].IsConstInt() &&
             t_src.children[1].int_val == s_src.children[1].int_val)) {
          return true;  // adddi3_internal_1 / adddi3_internal_2
        }
      }
    }
    if (lo_gpr(t_pat.SetDest()) > 0 && s_dst != t_dst && s_dst != t_dst - 1 &&
        s_src.op == RtlOp::kLtu && t_src.op == RtlOp::kMinus) {
      const int s1_lo = lo_gpr(s_src.children[0]);
      const int s2_lo = lo_gpr(s_src.children[1]);
      if (s1_lo > 0 && ExtractGp32SiRegno(t_src.children[0]) == s1_lo &&
          ((s2_lo > 0 && ExtractGp32SiRegno(t_src.children[1]) == s2_lo) ||
           (s_src.children[1].IsConstInt() && s_src.children[1].int_val > 0 &&
            t_src.children[1].IsConstInt() &&
            t_src.children[1].int_val == s_src.children[1].int_val))) {
        return true;  // subdi3_internal / subdi3_internal_2
      }
    }
  }
  return false;
}

// (I3) & (I3c): dead-on-fallthrough, live-on-taken delay slot corroborated by
// sibling target predecessors, fallthrough merge/overwrite, diamond join, or
// single-predecessor `steal_delay_list_from_target` (`reorg.c:1796-1848,
// 3508-3586, 4039-4041`).
bool CheckConditionalTargetStealI3(const RtlControlFlowGraph& cfg,
                                   const std::vector<std::vector<TargetStealInsn>>& sums,
                                   const std::vector<std::vector<size_t>>& preds,
                                   const MipsDelaySlotOptions& branch_opts,
                                   const HardRegSet& call_used_non_fixed, size_t b, size_t ft_b,
                                   size_t target_b, RegMask taken_live, RegMask ft_live,
                                   const TargetStealInsn& isum, RegMask slot_defs) {
  const size_t n_blocks = cfg.rpo_blocks.size();
  if ((isum.head.uses & slot_defs) != 0 || (ft_live & slot_defs) != 0 ||
      (taken_live & slot_defs) == 0) {
    return false;
  }

  auto inline_slot_blocked_pred_ft_steal = [&]() -> bool {
    if (b < 2 || !cfg.rpo_blocks[b].has_label) {
      return false;
    }
    const size_t q = b - 2;
    const size_t u = b - 1;
    const auto& q_succs = cfg.rpo_blocks[q].successors;
    if (q_succs.size() != 2 || !HasFallthroughEdge(cfg, q) || sums[q].empty() ||
        ((q_succs[0] == u) ? q_succs[1] : q_succs[0]) != b) {
      return false;
    }
    if (cfg.rpo_blocks[u].has_label || preds[u].size() != 1 || preds[u][0] != q ||
        cfg.rpo_blocks[u].successors.size() != 1 || sums[u].size() != 1) {
      return false;
    }
    const TargetStealInsn& q_last = sums[q].back();
    const TargetStealInsn& u_last = sums[u].back();
    return q_last.valid && q_last.is_sequence && !q_last.is_call_seq &&
           !q_last.seq_head_wrap.flags.unchanging && q_last.seq_slot_wrap.flags.in_struct &&
           MostlyTrueJumpScore(cfg, q, q_last.head_pn.pattern, b) <= 0 &&
           (q_last.slot.explicit_sets & slot_defs) == 0 && u_last.valid && u_last.is_sequence &&
           !u_last.is_call_seq && IsSimpleUncondJumpPattern(u_last.head_pn.pattern) &&
           (u_last.slot.explicit_sets & slot_defs) == slot_defs;
  };

  if (target_b < n_blocks) {
    const bool blocked_by_pred_ft = inline_slot_blocked_pred_ft_steal();
    for (size_t p : preds[target_b]) {
      if (p == b || sums[p].empty()) {
        continue;
      }
      const TargetStealInsn& p_last = sums[p].back();
      if (!p_last.valid) {
        continue;
      }
      if (p_last.is_sequence && !p_last.is_call_seq &&
          p_last.slot_pn.pattern == isum.slot_pn.pattern) {
        return true;
      }
      if (p + 1 == target_b && !blocked_by_pred_ft) {
        const TargetStealInsn* cand_last = FindLastRealActiveInsn(sums[p]);
        if (cand_last == nullptr && p > 0 && p - 1 != b && preds[p].size() == 1 &&
            preds[p][0] == p - 1 && HasFallthroughEdge(cfg, p - 1)) {
          cand_last = FindLastRealActiveInsn(sums[p - 1]);
        }
        if (cand_last != nullptr && !cand_last->is_sequence &&
            cand_last->top_pn.pattern == isum.slot_pn.pattern) {
          return true;
        }
      }
    }
  }

  const bool has_competing_simple =
      HasBackwardSimpleDelaySlotCandidate(cfg.rpo_blocks[b], isum.head_pn.pattern, branch_opts);
  if (!has_competing_simple) {
    for (const TargetStealInsn& ft_sum : sums[ft_b]) {
      if (!ft_sum.valid || (!ft_sum.is_sequence && ft_sum.single.is_note_or_pseudo)) {
        continue;
      }
      // `reorg.c:1796-1848, 4039-4041`: for a non-annulled `insn/s` slot whose
      // fallthrough `ft_b` is `own_thread_p` (`preds[ft_b] == {b}`),
      // `try_merge_delay_insns` deletes a matching standalone `ft_b[0]` and
      // clears `INSN_FROM_TARGET_P` (`reorg.c:1842-1843`).
      const bool standalone_survives_try_merge = preds[ft_b].size() > 1;
      if ((!ft_sum.is_sequence && standalone_survives_try_merge &&
           ft_sum.top_pn.pattern == isum.slot_pn.pattern) ||
          (ft_sum.is_sequence && ft_sum.slot_pn.pattern == isum.slot_pn.pattern)) {
        return true;
      }
      break;
    }
  }

  if (target_b == b + 2 && !cfg.rpo_blocks[ft_b].has_label && !sums[ft_b].empty()) {
    bool prefix_clean = true;
    for (size_t fi = 0; fi + 1 < sums[ft_b].size(); ++fi) {
      const TargetStealInsn& fs = sums[ft_b][fi];
      if (!fs.valid || fs.is_sequence || fs.single.is_call ||
          ((fs.single.uses | fs.single.defs) & slot_defs) != 0) {
        prefix_clean = false;
        break;
      }
    }
    const TargetStealInsn& ft_last = sums[ft_b].back();
    if (prefix_clean && ft_last.valid && ft_last.is_sequence && !ft_last.is_call_seq &&
        !ft_last.seq_head_wrap.flags.unchanging &&
        ((ft_last.head.uses | ft_last.slot.uses) & slot_defs) == 0 &&
        (ft_last.slot.explicit_sets & slot_defs) == slot_defs) {
      return true;
    }
    // Mirrors `reorg.c:3508-3586, 3989-4035` (`steal_delay_list_from_fallthrough`
    // + `relax_delay_slots` `invert_jump` flipping `INSN_FROM_TARGET_P = 1`):
    // when an unlabeled single-pred diamond fallthrough `ft_b -> target_b`
    // immediately overwrites `slot_defs` with a distinct value, a self-RMW delay
    // slot whose prior definition in `b` was a same-bank register copy could not
    // have originated in `b` (where `cse`/`combine` would have folded the copy
    // into the RMW operand) and therefore came from the absorbed opposite arm.
    auto extract_copy_hard_reg = [](const RtlExpr& e) -> int {
      if (e.IsHardReg() && !e.IsArgPointerReg()) return e.RegNo();
      if (e.IsSubreg() && e.children.size() == 1 && e.children[0].IsHardReg() &&
          !e.children[0].IsArgPointerReg()) {
        return e.children[0].RegNo();
      }
      return -1;
    };
    if (!has_competing_simple && preds[ft_b].size() == 1 && preds[ft_b][0] == b &&
        cfg.rpo_blocks[ft_b].successors.size() == 1 &&
        cfg.rpo_blocks[ft_b].successors[0] == target_b &&
        cfg.rpo_blocks[ft_b].addr_vec_targets.empty() && isum.slot_pn.pattern.IsSet() &&
        !isum.slot_pn.pattern.SetSrc().IsReg() && (isum.slot.uses & slot_defs) == slot_defs) {
      bool ft_overwrites_distinct = false;
      for (const TargetStealInsn& fs : sums[ft_b]) {
        if (!fs.valid || (!fs.is_sequence && fs.single.is_note_or_pseudo)) continue;
        if (fs.is_sequence || fs.single.is_call || (fs.single.uses & slot_defs) != 0) break;
        if ((fs.single.explicit_sets & slot_defs) == slot_defs) {
          ft_overwrites_distinct = !(fs.top_pn.pattern == isum.slot_pn.pattern);
          break;
        }
        if ((fs.single.defs & slot_defs) != 0) break;
      }
      if (ft_overwrites_distinct) {
        for (size_t bi = sums[b].size() - 1; bi-- > 0;) {
          const TargetStealInsn& bs = sums[b][bi];
          if (!bs.valid || (!bs.is_sequence && bs.single.is_note_or_pseudo)) continue;
          const RegMask bdefs = bs.is_sequence ? (bs.head.defs | bs.slot.defs) : bs.single.defs;
          if ((bdefs & slot_defs) == 0) continue;
          if (!bs.is_sequence && !bs.single.is_call && bs.top_pn.pattern.IsSet() &&
              (bs.single.explicit_sets & slot_defs) == slot_defs &&
              (bs.single.uses & slot_defs) == 0) {
            const int dst_r = extract_copy_hard_reg(bs.top_pn.pattern.SetDest());
            const int src_r = extract_copy_hard_reg(bs.top_pn.pattern.SetSrc());
            const bool same_gpr = dst_r >= 1 && dst_r < 32 && src_r >= 1 && src_r < 32;
            const bool same_fpr = dst_r >= 32 && dst_r < 64 && src_r >= 32 && src_r < 64;
            if ((same_gpr || same_fpr) && dst_r != src_r) {
              return true;
            }
          }
          break;
        }
      }
    }
  }

  // Diamond join `target_b == b + 3` where unlabeled single-pred `ft_b` falls
  // through to `b + 2`, and `b + 2` starts with the identical pattern.
  if (target_b == b + 3 && target_b < n_blocks && !cfg.rpo_blocks[ft_b].has_label &&
      preds[ft_b].size() == 1 && preds[ft_b][0] == b &&
      cfg.rpo_blocks[ft_b].successors.size() == 1 && cfg.rpo_blocks[ft_b].successors[0] == b + 2 &&
      HasFallthroughEdge(cfg, b + 2)) {
    bool ft_reads_slot_defs = false;
    for (const TargetStealInsn& fs : sums[ft_b]) {
      if (!fs.valid) {
        continue;
      }
      const RegMask fuses = fs.is_sequence ? (fs.head.uses | fs.slot.uses) : fs.single.uses;
      if ((fuses & slot_defs) != 0) {
        ft_reads_slot_defs = true;
        break;
      }
    }
    if (!ft_reads_slot_defs) {
      for (const TargetStealInsn& jsum : sums[b + 2]) {
        if (!jsum.valid || (!jsum.is_sequence && jsum.single.is_note_or_pseudo)) {
          continue;
        }
        if ((!jsum.is_sequence && jsum.top_pn.pattern == isum.slot_pn.pattern) ||
            (jsum.is_sequence && !jsum.is_call_seq &&
             jsum.slot_pn.pattern == isum.slot_pn.pattern)) {
          return true;
        }
        break;
      }
    }
  }

  // (I3c) Single-predecessor `target_b` (`preds[target_b] == {b}`).
  if (target_b < n_blocks && preds[target_b].size() == 1 && preds[target_b][0] == b &&
      !has_competing_simple && isum.slot_pn.pattern.IsSet()) {
    // `reorg.c:3300, 3380` (`try_split`) + `config/mips/mips.md`: on GP32,
    // splitting a `DI`/`DF` op at `target_b[0]` moves sub-insn #0 into `b`'s
    // delay slot with `INSN_FROM_TARGET_P = 1` and leaves sub-insn #1 at
    // `target_b[0]` (or inside `target_b[0]`'s non-annulled, non-`/s` delay
    // slot if `fill_simple_delay_slots` placed sub-insn #1 in `target_b`'s
    // trailing jump/call/return slot first).
    if (!branch_opts.gp64) {
      for (const TargetStealInsn& tsum : sums[target_b]) {
        if (!tsum.valid || (!tsum.is_sequence && tsum.single.is_note_or_pseudo)) {
          continue;
        }
        const RtlExpr* target_first_pat = nullptr;
        if (!tsum.is_sequence) {
          target_first_pat = &tsum.top_pn.pattern;
        } else if (!tsum.seq_head_wrap.flags.unchanging && !tsum.seq_slot_wrap.flags.in_struct) {
          target_first_pat = &tsum.slot_pn.pattern;
        }
        if (target_first_pat != nullptr &&
            IsGp32SplitDiTargetPair(isum.slot_pn.pattern, *target_first_pat)) {
          return true;
        }
        break;
      }
    }
    const RtlExpr& slot_src = isum.slot_pn.pattern.SetSrc();
    const bool slot_is_reg_copy =
        slot_src.IsReg() ||
        (slot_src.IsSubreg() && slot_src.children.size() == 1 && slot_src.children[0].IsReg());
    if (!cfg.rpo_blocks[target_b].successors.empty() && isum.slot_pn.pattern.SetDest().IsReg() &&
        !slot_src.IsConstInt() && !slot_is_reg_copy) {
      bool prior_or_ft_defs = false;
      for (size_t bi = 0; bi + 1 < sums[b].size(); ++bi) {
        const TargetStealInsn& bs = sums[b][bi];
        if (!bs.valid) {
          continue;
        }
        const RegMask bdefs = bs.is_sequence ? (bs.head.defs | bs.slot.defs) : bs.single.defs;
        if ((bdefs & slot_defs) != 0) {
          prior_or_ft_defs = true;
          break;
        }
        if (!bs.is_sequence && bs.top_pn.pattern.IsSet() && bs.top_pn.pattern.SetDest().IsReg() &&
            bs.top_pn.pattern.SetSrc().IsReg() && (bs.single.defs & isum.head.uses) != 0 &&
            (bs.single.uses & slot_defs) != 0) {
          bool overwritten_later = false;
          for (size_t bj = bi + 1; bj + 1 < sums[b].size(); ++bj) {
            const TargetStealInsn& lsum = sums[b][bj];
            if (!lsum.valid) {
              continue;
            }
            const RegMask ldefs =
                lsum.is_sequence ? (lsum.head.defs | lsum.slot.defs) : lsum.single.defs;
            if ((ldefs & bs.single.defs) != 0) {
              overwritten_later = true;
              break;
            }
          }
          if (!overwritten_later) {
            prior_or_ft_defs = true;
            break;
          }
        }
      }
      for (size_t fi = 0; !prior_or_ft_defs && fi < sums[ft_b].size(); ++fi) {
        const TargetStealInsn& fs = sums[ft_b][fi];
        if (!fs.valid) {
          continue;
        }
        const RegMask fdefs = fs.is_sequence ? (fs.head.defs | fs.slot.defs) : fs.single.defs;
        if ((fdefs & slot_defs) != 0) {
          prior_or_ft_defs = true;
          break;
        }
      }
      bool dying_mismatched_src_reg = false;
      if (prior_or_ft_defs && (isum.slot.uses & slot_defs) == 0) {
        const int dst_r = isum.slot_pn.pattern.SetDest().RegNo();
        const RtlExpr& src = isum.slot_pn.pattern.SetSrc();
        if (!src.children.empty() && src.children[0].IsHardReg()) {
          const int src_r = src.children[0].RegNo();
          if (call_used_non_fixed.TestBit(src_r) && src_r != dst_r) {
            const RegMask src_mask =
                HardRegBitMask(src_r, src.children[0].mode, branch_opts.gp64, branch_opts.fp64);
            if (src_mask != 0 && ((isum.head.uses | taken_live | ft_live) & src_mask) == 0) {
              dying_mismatched_src_reg = true;
            }
          }
        }
      }
      if (!prior_or_ft_defs || dying_mismatched_src_reg) {
        return true;
      }
    }
  }
  return false;
}

// (I3b) Dominated `ft_b` `redundant_insn` skip / shared-target steal
// (`reorg.c:1802-1803, 3349-3368`).
bool CheckConditionalTargetStealI3b(
    const RtlControlFlowGraph& cfg, const std::vector<std::vector<TargetStealInsn>>& sums,
    const std::vector<std::vector<size_t>>& preds, const MipsDelaySlotOptions& branch_opts,
    const HardRegSet& call_used_non_fixed, absl::Span<const RegMask> live_in, size_t b, size_t ft_b,
    size_t target_b, RegMask taken_live, const TargetStealInsn& isum, RegMask slot_defs) {
  const size_t n_blocks = cfg.rpo_blocks.size();
  if ((isum.head.uses & slot_defs) != 0 || (taken_live & slot_defs) == 0 || target_b >= n_blocks ||
      ft_b + 1 >= n_blocks || cfg.rpo_blocks[ft_b].has_label || preds[ft_b].size() != 1 ||
      preds[ft_b][0] != b || !HasFallthroughEdge(cfg, ft_b) ||
      (live_in[ft_b + 1] & slot_defs) != 0 || sums[ft_b].empty()) {
    return false;
  }
  for (size_t fi = 0; fi + 1 < sums[ft_b].size(); ++fi) {
    const TargetStealInsn& fs = sums[ft_b][fi];
    if (!fs.valid || fs.is_sequence || fs.single.is_call ||
        ((fs.single.uses | fs.single.defs) & slot_defs) != 0) {
      return false;
    }
  }
  const TargetStealInsn& ft_last = sums[ft_b].back();
  const auto& ft_succs = cfg.rpo_blocks[ft_b].successors;
  const size_t ft_target =
      (ft_succs.size() == 2) ? ((ft_succs[0] == ft_b + 1) ? ft_succs[1] : ft_succs[0]) : n_blocks;
  if (target_b + 1 < n_blocks && preds[target_b].size() == 1 && preds[target_b][0] == b &&
      cfg.rpo_blocks[target_b].successors.size() == 1 &&
      cfg.rpo_blocks[target_b].successors[0] == target_b + 1 && ft_target == target_b + 1 &&
      ft_last.valid && ft_last.is_sequence && !ft_last.is_call_seq &&
      (ft_last.slot.uses & slot_defs) != 0 && (ft_last.head.uses & slot_defs) == 0) {
    RtlExpr tgt_sole_pat;
    int tgt_active = 0;
    for (const TargetStealInsn& ts : sums[target_b]) {
      if (!ts.valid || (!ts.is_sequence && ts.single.is_note_or_pseudo)) {
        continue;
      }
      ++tgt_active;
      if (!ts.is_sequence) {
        tgt_sole_pat = ts.top_pn.pattern;
      }
    }
    return tgt_active == 1 && tgt_sole_pat == ft_last.slot_pn.pattern;
  }

  if (ft_target == target_b && preds[target_b].size() == 2 &&
      ((preds[target_b][0] == b && preds[target_b][1] == ft_b) ||
       (preds[target_b][0] == ft_b && preds[target_b][1] == b)) &&
      ft_last.valid && !ft_last.is_call_seq && (isum.slot.uses & slot_defs) == 0 &&
      isum.slot_pn.pattern.IsSet() && isum.slot_pn.pattern.SetDest().IsReg()) {
    const RegMask ft_last_touches =
        ft_last.is_sequence
            ? (ft_last.head.uses | ft_last.head.defs | ft_last.slot.uses | ft_last.slot.defs)
            : (ft_last.single.uses | ft_last.single.defs);
    for (size_t bi = 0; bi + 1 < sums[b].size(); ++bi) {
      const TargetStealInsn& bs = sums[b][bi];
      if (bs.valid && !bs.is_sequence && ((bs.single.uses | bs.single.defs) & slot_defs) != 0) {
        return false;
      }
    }
    if ((ft_last_touches & slot_defs) != 0) {
      return false;
    }
    const int dst_r = isum.slot_pn.pattern.SetDest().RegNo();
    const RtlExpr& src = isum.slot_pn.pattern.SetSrc();
    if (!src.children.empty() && src.children[0].IsHardReg()) {
      const int src_r = src.children[0].RegNo();
      if (!call_used_non_fixed.TestBit(src_r) || src_r == dst_r) {
        return false;
      }
      const RegMask src_mask =
          HardRegBitMask(src_r, src.children[0].mode, branch_opts.gp64, branch_opts.fp64);
      bool ft_touches_src = (ft_last_touches & src_mask) != 0;
      for (size_t fi = 0; !ft_touches_src && fi + 1 < sums[ft_b].size(); ++fi) {
        const TargetStealInsn& fs = sums[ft_b][fi];
        if (fs.valid && ((fs.single.uses | fs.single.defs) & src_mask) != 0) {
          ft_touches_src = true;
        }
      }
      return src_mask != 0 && !ft_touches_src &&
             ((isum.head.uses | taken_live | live_in[ft_b + 1]) & src_mask) == 0;
    }
  }
  return false;
}

// (I4) / (I4b) Unconditional jump `SEQUENCE` target-steal recovery
// (`reorg.c:3508-3586`).
void RecoverUnconditionalTargetSteals(RtlControlFlowGraph* cfg,
                                      std::vector<std::vector<TargetStealInsn>>* sums_ptr,
                                      const std::vector<std::vector<size_t>>& preds,
                                      const MipsDelaySlotOptions& jump_opts,
                                      absl::Span<const RegMask> live_in,
                                      std::vector<size_t>* marked_blocks) {
  auto& sums = *sums_ptr;
  const size_t n_blocks = cfg->rpo_blocks.size();
  struct UncondTargetStealWitness {
    size_t target_b;
    RtlExpr slot_pat;
    RegMask slot_uses;
  };
  std::vector<UncondTargetStealWitness> uncond_witnesses;

  for (size_t u = 1; u < n_blocks; ++u) {
    if (cfg->rpo_blocks[u].has_label || preds[u].size() != 1 || preds[u][0] != u - 1 ||
        cfg->rpo_blocks[u].successors.size() != 1 || !cfg->rpo_blocks[u].addr_vec_targets.empty() ||
        sums[u].size() != 1) {
      continue;
    }
    const TargetStealInsn& u_last = sums[u].back();
    if (!u_last.valid || !u_last.is_sequence || u_last.is_call_seq ||
        u_last.seq_slot_wrap.flags.in_struct ||
        !IsSimpleUncondJumpPattern(u_last.head_pn.pattern)) {
      continue;
    }
    const RegMask u_slot_defs = u_last.slot.explicit_sets;
    if (u_slot_defs == 0 || ExprHasMemOrVolatile(u_last.slot_pn.pattern) ||
        PatternMayTrapForReorg(u_last.slot_pn.pattern) ||
        !IsEligibleForMipsDelaySlot(u_last.slot_pn.pattern, jump_opts)) {
      continue;
    }
    const size_t b = u - 1;
    const auto& b_succs = cfg->rpo_blocks[b].successors;
    if (b_succs.size() != 2 || !HasFallthroughEdge(*cfg, b) || sums[b].empty()) {
      continue;
    }
    const size_t b_target = (b_succs[0] == u) ? b_succs[1] : b_succs[0];
    if (b_target <= u + 1 || b_target >= n_blocks) {
      continue;
    }
    const TargetStealInsn& b_last = sums[b].back();
    if (!b_last.valid || !b_last.is_sequence || b_last.is_call_seq ||
        b_last.seq_head_wrap.flags.unchanging || !b_last.seq_slot_wrap.flags.in_struct ||
        b_last.slot_pn.pattern == u_last.slot_pn.pattern ||
        MostlyTrueJumpScore(*cfg, b, b_last.head_pn.pattern, b_target) > 0) {
      continue;
    }
    const RegMask live_at_b_orig_target =
        (live_in[b_target] & ~b_last.slot.explicit_sets) | b_last.slot.uses;
    if ((live_at_b_orig_target & u_slot_defs) != 0) {
      continue;
    }
    MarkSequenceSlotInStruct(cfg, sums_ptr, u, marked_blocks);
    uncond_witnesses.push_back(UncondTargetStealWitness{
        .target_b = cfg->rpo_blocks[u].successors[0],
        .slot_pat = sums[u].back().slot_pn.pattern,
        .slot_uses = sums[u].back().slot.uses,
    });
  }

  if (!uncond_witnesses.empty()) {
    for (size_t u2 = 0; u2 < n_blocks; ++u2) {
      if (cfg->rpo_blocks[u2].successors.size() != 1 ||
          !cfg->rpo_blocks[u2].addr_vec_targets.empty() || sums[u2].empty()) {
        continue;
      }
      const TargetStealInsn& u2_last = sums[u2].back();
      if (!u2_last.valid || !u2_last.is_sequence || u2_last.is_call_seq ||
          u2_last.seq_slot_wrap.flags.in_struct ||
          !IsSimpleUncondJumpPattern(u2_last.head_pn.pattern)) {
        continue;
      }
      const size_t u2_target = cfg->rpo_blocks[u2].successors[0];
      for (const auto& w : uncond_witnesses) {
        if (w.target_b != u2_target || !(w.slot_pat == u2_last.slot_pn.pattern)) {
          continue;
        }
        bool prior_defs_slot_use = false;
        for (size_t k = 0; k + 1 < sums[u2].size(); ++k) {
          const TargetStealInsn& ks = sums[u2][k];
          if (!ks.valid) {
            continue;
          }
          const RegMask kdefs = ks.is_sequence ? (ks.head.defs | ks.slot.defs) : ks.single.defs;
          if ((kdefs & w.slot_uses) != 0) {
            prior_defs_slot_use = true;
            break;
          }
        }
        if (!prior_defs_slot_use) {
          MarkSequenceSlotInStruct(cfg, sums_ptr, u2, marked_blocks);
        }
        break;
      }
    }
  }

  for (size_t target_b = 0; target_b < n_blocks; ++target_b) {
    if (preds[target_b].size() < 2) {
      continue;
    }
    const RtlExpr* shared_slot = nullptr;
    std::vector<size_t> uncond_cands;
    bool all_preds_match = true;
    for (size_t q : preds[target_b]) {
      const TargetStealInsn* q_last_active = FindLastRealActiveInsn(sums[q]);
      if (q_last_active == nullptr) {
        all_preds_match = false;
        break;
      }
      if (q_last_active->is_sequence && !q_last_active->is_call_seq &&
          q_last_active->seq_slot_wrap.flags.in_struct && q_last_active->slot.explicit_sets != 0 &&
          !ExprHasMemOrVolatile(q_last_active->slot_pn.pattern)) {
        if (shared_slot == nullptr) {
          shared_slot = &q_last_active->slot_pn.pattern;
        } else if (!(*shared_slot == q_last_active->slot_pn.pattern)) {
          all_preds_match = false;
          break;
        }
      } else if (q + 1 == target_b && HasFallthroughEdge(*cfg, q) && !q_last_active->is_sequence) {
        if (shared_slot != nullptr && !(*shared_slot == q_last_active->top_pn.pattern)) {
          all_preds_match = false;
          break;
        }
      } else if (q_last_active->is_sequence && !q_last_active->is_call_seq &&
                 !q_last_active->seq_slot_wrap.flags.in_struct &&
                 cfg->rpo_blocks[q].successors.size() == 1 &&
                 cfg->rpo_blocks[q].successors[0] == target_b &&
                 IsSimpleUncondJumpPattern(q_last_active->head_pn.pattern) &&
                 q_last_active->slot.explicit_sets != 0 &&
                 !ExprHasMemOrVolatile(q_last_active->slot_pn.pattern)) {
        uncond_cands.push_back(q);
      } else {
        all_preds_match = false;
        break;
      }
    }
    if (!all_preds_match || shared_slot == nullptr || uncond_cands.empty()) {
      continue;
    }
    for (size_t q : preds[target_b]) {
      const TargetStealInsn* q_last_active = FindLastRealActiveInsn(sums[q]);
      const RtlExpr& q_pat = q_last_active->is_sequence ? q_last_active->slot_pn.pattern
                                                        : q_last_active->top_pn.pattern;
      if (!(*shared_slot == q_pat)) {
        all_preds_match = false;
        break;
      }
    }
    if (all_preds_match) {
      for (size_t u_q : uncond_cands) {
        MarkSequenceSlotInStruct(cfg, sums_ptr, u_q, marked_blocks);
      }
    }
  }
}

}  // namespace

std::vector<size_t> RecoverStage0TargetStealInStructFlags(
    RtlControlFlowGraph* cfg, absl::Span<const unsigned __int128> live_in,
    absl::Span<const unsigned __int128> exit_live, bool gp64, bool fp64) {
  std::vector<size_t> marked_blocks;
  if (cfg == nullptr) {
    return marked_blocks;
  }
  const size_t n_blocks = cfg->rpo_blocks.size();
  if (n_blocks == 0 || live_in.size() != n_blocks || exit_live.size() != n_blocks) {
    return marked_blocks;
  }

  MipsTargetConfig target_cfg;
  target_cfg.gp_64bit = gp64;
  target_cfg.float_64bit = fp64;
  HardRegSet call_used_non_fixed = CallUsedRegSet(target_cfg);
  call_used_non_fixed.AndCompl(FixedRegSet(target_cfg));
  const MipsDelaySlotOptions branch_opts{.gp64 = gp64,
                                         .fp64 = fp64,
                                         .kind = MipsDelaySlotKind::kBranch,
                                         .annul_mode = MipsDelaySlotAnnulMode::kNormal};
  const MipsDelaySlotOptions jump_opts{.gp64 = gp64,
                                       .fp64 = fp64,
                                       .kind = MipsDelaySlotKind::kJump,
                                       .annul_mode = MipsDelaySlotAnnulMode::kNormal};

  std::vector<std::vector<TargetStealInsn>> sums = BuildBlockSummaries(*cfg, gp64, fp64);
  std::vector<std::vector<size_t>> preds(n_blocks);
  for (size_t b = 0; b < n_blocks; ++b) {
    for (size_t sb : cfg->rpo_blocks[b].successors) {
      if (sb < n_blocks) {
        preds[sb].push_back(b);
      }
    }
  }

  for (size_t b = 0; b + 1 < n_blocks; ++b) {
    const auto& succs = cfg->rpo_blocks[b].successors;
    if (succs.size() != 2 || !HasFallthroughEdge(*cfg, b) || sums[b].empty()) {
      continue;
    }
    const size_t ft_b = b + 1;
    const size_t target_b = (succs[0] == ft_b) ? succs[1] : succs[0];
    if (target_b == ft_b) {
      continue;
    }
    const TargetStealInsn& isum = sums[b].back();
    if (!isum.valid || !isum.is_sequence || isum.is_call_seq ||
        isum.seq_head_wrap.flags.unchanging || isum.seq_slot_wrap.flags.in_struct) {
      continue;
    }
    const RegMask slot_defs = isum.slot.explicit_sets;
    if (slot_defs == 0 || ExprHasMemOrVolatile(isum.slot_pn.pattern) ||
        PatternMayTrapForReorg(isum.slot_pn.pattern) ||
        !IsEligibleForMipsDelaySlot(isum.slot_pn.pattern, branch_opts)) {
      continue;
    }
    const RegMask taken_live = (target_b < n_blocks) ? live_in[target_b] : exit_live[b];
    const RegMask ft_live = live_in[ft_b];

    // (I1) Branch condition reads a register defined by the delay slot while
    // that register is dead on fallthrough and live on the taken target.
    bool mark_in_struct = ((isum.head.uses & slot_defs) != 0 && (ft_live & slot_defs) == 0 &&
                           (taken_live & slot_defs) != 0);

    // (I2) Opposite-arithmetic fallthrough compensation (`reorg.c:3525-3586`).
    if (!mark_in_struct && !cfg->rpo_blocks[ft_b].has_label && preds[ft_b].size() == 1 &&
        preds[ft_b][0] == b) {
      for (const TargetStealInsn& ft_sum : sums[ft_b]) {
        if (!ft_sum.valid || (!ft_sum.is_sequence && ft_sum.single.is_note_or_pseudo)) {
          continue;
        }
        if ((!ft_sum.is_sequence &&
             IsOppositeArithSelfPair(isum.slot_pn.pattern, ft_sum.top_pn.pattern)) ||
            (ft_sum.is_sequence && !ft_sum.is_call_seq && !ft_sum.seq_head_wrap.flags.unchanging &&
             (ft_sum.head.uses & slot_defs) == 0 &&
             IsOppositeArithSelfPair(isum.slot_pn.pattern, ft_sum.slot_pn.pattern))) {
          mark_in_struct = true;
        }
        break;
      }
    }

    if (!mark_in_struct) {
      mark_in_struct =
          CheckConditionalTargetStealI3(*cfg, sums, preds, branch_opts, call_used_non_fixed, b,
                                        ft_b, target_b, taken_live, ft_live, isum, slot_defs);
    }
    if (!mark_in_struct) {
      mark_in_struct =
          CheckConditionalTargetStealI3b(*cfg, sums, preds, branch_opts, call_used_non_fixed,
                                         live_in, b, ft_b, target_b, taken_live, isum, slot_defs);
    }
    if (mark_in_struct) {
      MarkSequenceSlotInStruct(cfg, &sums, b, &marked_blocks);
    }
  }

  RecoverUnconditionalTargetSteals(cfg, &sums, preds, jump_opts, live_in, &marked_blocks);
  std::sort(marked_blocks.begin(), marked_blocks.end());
  marked_blocks.erase(std::unique(marked_blocks.begin(), marked_blocks.end()), marked_blocks.end());
  return marked_blocks;
}

}  // namespace rom_nom_nom::lifter
